//! Algorithm entry point.
//!
//! ┌─────────────────────────────────────────────────────────────────────┐
//! │ FROZEN CONTRACT — do NOT change these signatures:                   │
//! │     pub struct Plan;                                                │
//! │     pub fn plan_new() -> Plan;                                      │
//! │     pub fn poly_mul(plan: &mut Plan, a: &[u32; 1024],              │
//! │                     b: &[u32; 1024]) -> [u32; 1024];                │
//! │ The bodies, and everything in this directory, are yours to improve. │
//! │ Invariant: exact negacyclic product mod (X^1024+1) in u32.          │
//! └─────────────────────────────────────────────────────────────────────┘
//!
//! Zero-scratch exact 2-adic Nussbaumer convolution in (Z/2^64Z)[X]/(X^1024 + 1)
//! using two-lane `i64x2` SIMD, shuffle-free-load `(2p, 2p+1)`-lockstep forward DIT
//! (stages `h = 1, 2, 4, 8`) with Stage-5 `(even, odd)` transpose-combine, inverse-DIT
//! 32-point decomposition, scale-4 7-point Cyclotomic-Toom-4 over S_8, a 166-op
//! negacyclic-8 multiplier, degree-62 `P[63]`-elimination via `F_63 = 0` with exact
//! `i32x4` ceiling-carry recovery, and byte-shuffle fused `>> 8` output packing.

mod nuss;

/// Two-lane 64-bit wrapping integer vector: `v128` (`i64x2`) on wasm32,
/// bit-identical `[u64; 2]` on native targets.
#[cfg(target_arch = "wasm32")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub(crate) struct L(pub core::arch::wasm32::v128);

#[cfg(not(target_arch = "wasm32"))]
#[derive(Copy, Clone)]
#[repr(align(16))]
pub(crate) struct L(pub [u64; 2]);

/// Four-lane 32-bit integer vector used for contiguous input/output packing
/// and `i32x4` ceiling-carry recovery.
#[cfg(target_arch = "wasm32")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub(crate) struct U4(pub core::arch::wasm32::v128);

#[cfg(not(target_arch = "wasm32"))]
#[derive(Copy, Clone)]
#[repr(align(16))]
pub(crate) struct U4(pub [u32; 4]);

#[cfg(target_arch = "wasm32")]
impl U4 {
    #[inline(always)]
    pub unsafe fn load_u32x4(p: *const u32) -> Self {
        Self(core::arch::wasm32::v128_load(p as *const core::arch::wasm32::v128))
    }

    #[inline(always)]
    pub unsafe fn store_u32x4(p: *mut u32, v: Self) {
        core::arch::wasm32::v128_store(p as *mut core::arch::wasm32::v128, v.0);
    }

    /// Unpack 4 consecutive `u32` lanes `(x[0], x[1], x[2], x[3])` into two `i64x2` pairs
    /// `[(x[0], x[1]), (x[2], x[3])]` with zero shuffles.
    #[inline(always)]
    pub fn unpack_pair(v: Self) -> [L; 2] {
        use core::arch::wasm32::*;
        [L(u64x2_extend_low_u32x4(v.0)), L(u64x2_extend_high_u32x4(v.0))]
    }

    /// Add four 32-bit lanes (`i32x4.add`, weight 1).
    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        Self(core::arch::wasm32::i32x4_add(self.0, o.0))
    }

    /// Subtract four 32-bit lanes (`i32x4.sub`, weight 1).
    #[inline(always)]
    pub fn sub(self, o: Self) -> Self {
        Self(core::arch::wasm32::i32x4_sub(self.0, o.0))
    }

    /// Negate all four 32-bit lanes (`i32x4.neg`, weight 1).
    #[inline(always)]
    pub fn neg(self) -> Self {
        Self(core::arch::wasm32::i32x4_neg(self.0))
    }

    /// Shuffle four 32-bit lanes from `(a, b)` (`i8x16.shuffle`, weight 1).
    #[inline(always)]
    pub fn shuffle<const I0: usize, const I1: usize, const I2: usize, const I3: usize>(
        a: Self,
        b: Self,
    ) -> Self {
        Self(core::arch::wasm32::i32x4_shuffle::<I0, I1, I2, I3>(a.0, b.0))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl U4 {
    #[inline(always)]
    pub unsafe fn load_u32x4(p: *const u32) -> Self {
        Self(core::ptr::read_unaligned(p as *const [u32; 4]))
    }

    #[inline(always)]
    pub unsafe fn store_u32x4(p: *mut u32, v: Self) {
        core::ptr::write_unaligned(p as *mut [u32; 4], v.0);
    }

    #[inline(always)]
    pub fn unpack_pair(v: Self) -> [L; 2] {
        [
            L([v.0[0] as u64, v.0[1] as u64]),
            L([v.0[2] as u64, v.0[3] as u64]),
        ]
    }

    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        Self([
            self.0[0].wrapping_add(o.0[0]),
            self.0[1].wrapping_add(o.0[1]),
            self.0[2].wrapping_add(o.0[2]),
            self.0[3].wrapping_add(o.0[3]),
        ])
    }

    #[inline(always)]
    pub fn sub(self, o: Self) -> Self {
        Self([
            self.0[0].wrapping_sub(o.0[0]),
            self.0[1].wrapping_sub(o.0[1]),
            self.0[2].wrapping_sub(o.0[2]),
            self.0[3].wrapping_sub(o.0[3]),
        ])
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        Self([
            self.0[0].wrapping_neg(),
            self.0[1].wrapping_neg(),
            self.0[2].wrapping_neg(),
            self.0[3].wrapping_neg(),
        ])
    }

    #[inline(always)]
    pub fn shuffle<const I0: usize, const I1: usize, const I2: usize, const I3: usize>(
        a: Self,
        b: Self,
    ) -> Self {
        let pick = |idx: usize| if idx < 4 { a.0[idx] } else { b.0[idx - 4] };
        Self([pick(I0), pick(I1), pick(I2), pick(I3)])
    }
}

#[cfg(target_arch = "wasm32")]
impl L {
    /// Compile-time constant two-lane `i64x2` (`v128.const`, weight 0).
    #[inline(always)]
    pub const fn const_splat(v: u64) -> Self {
        Self(core::arch::wasm32::u64x2(v, v))
    }

    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        Self(core::arch::wasm32::i64x2_add(self.0, o.0))
    }

    #[inline(always)]
    pub fn sub(self, o: Self) -> Self {
        Self(core::arch::wasm32::i64x2_sub(self.0, o.0))
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        Self(core::arch::wasm32::i64x2_neg(self.0))
    }

    #[inline(always)]
    pub fn mul(self, o: Self) -> Self {
        Self(core::arch::wasm32::i64x2_mul(self.0, o.0))
    }

    #[inline(always)]
    pub fn shl<const N: u32>(self) -> Self {
        Self(core::arch::wasm32::i64x2_shl(self.0, N))
    }

    #[inline(always)]
    pub fn shr<const N: u32>(self) -> Self {
        Self(core::arch::wasm32::u64x2_shr(self.0, N))
    }

    /// `(a.0, b.0)`
    #[inline(always)]
    pub fn lo_pair(a: Self, b: Self) -> Self {
        Self(core::arch::wasm32::i64x2_shuffle::<0, 2>(a.0, b.0))
    }

    /// `(a.1, b.1)`
    #[inline(always)]
    pub fn hi_pair(a: Self, b: Self) -> Self {
        Self(core::arch::wasm32::i64x2_shuffle::<1, 3>(a.0, b.0))
    }

    /// `(a.1, b.0)`
    #[inline(always)]
    pub fn hi_lo_pair(a: Self, b: Self) -> Self {
        Self(core::arch::wasm32::i64x2_shuffle::<1, 2>(a.0, b.0))
    }

    /// Extract `((x >> 8) as u32)` from all four 64-bit lanes of `(a, b)` into one `u32x4`
    /// in a single `i8x16.shuffle` (little-endian bytes 1..4 of each 64-bit lane).
    #[inline(always)]
    pub fn pack_u32x4_shr8(a: Self, b: Self) -> U4 {
        U4(core::arch::wasm32::i8x16_shuffle::<
            1, 2, 3, 4, 9, 10, 11, 12, 17, 18, 19, 20, 25, 26, 27, 28,
        >(a.0, b.0))
    }

    /// Extract and interleave `[(a.0 >> 8) as u32, (b.0 >> 8) as u32, (a.1 >> 8) as u32, (b.1 >> 8) as u32]`
    /// in a single `i8x16.shuffle`.
    #[inline(always)]
    pub fn pack_interleave_shr8(a: Self, b: Self) -> U4 {
        U4(core::arch::wasm32::i8x16_shuffle::<
            1, 2, 3, 4, 17, 18, 19, 20, 9, 10, 11, 12, 25, 26, 27, 28,
        >(a.0, b.0))
    }

    /// Extract `[(a.0 >> 8) as u32, (a.1 >> 8) as u32, p.0, p.1]` in a single `i8x16.shuffle`.
    #[inline(always)]
    pub fn pack_shr8_with_u32x2_lo(a: Self, p: U4) -> U4 {
        U4(core::arch::wasm32::i8x16_shuffle::<
            1, 2, 3, 4, 9, 10, 11, 12, 16, 17, 18, 19, 20, 21, 22, 23,
        >(a.0, p.0))
    }

    /// Extract `[(a.0 >> 8) as u32, (a.1 >> 8) as u32, p.2, p.3]` in a single `i8x16.shuffle`.
    #[inline(always)]
    pub fn pack_shr8_with_u32x2_hi(a: Self, p: U4) -> U4 {
        U4(core::arch::wasm32::i8x16_shuffle::<
            1, 2, 3, 4, 9, 10, 11, 12, 24, 25, 26, 27, 28, 29, 30, 31,
        >(a.0, p.0))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl L {
    #[inline(always)]
    pub const fn const_splat(v: u64) -> Self {
        Self([v, v])
    }

    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        Self([self.0[0].wrapping_add(o.0[0]), self.0[1].wrapping_add(o.0[1])])
    }

    #[inline(always)]
    pub fn sub(self, o: Self) -> Self {
        Self([self.0[0].wrapping_sub(o.0[0]), self.0[1].wrapping_sub(o.0[1])])
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        Self([self.0[0].wrapping_neg(), self.0[1].wrapping_neg()])
    }

    #[inline(always)]
    pub fn mul(self, o: Self) -> Self {
        Self([self.0[0].wrapping_mul(o.0[0]), self.0[1].wrapping_mul(o.0[1])])
    }

    #[inline(always)]
    pub fn shl<const N: u32>(self) -> Self {
        Self([self.0[0] << N, self.0[1] << N])
    }

    #[inline(always)]
    pub fn shr<const N: u32>(self) -> Self {
        Self([self.0[0] >> N, self.0[1] >> N])
    }

    #[inline(always)]
    pub fn lo_pair(a: Self, b: Self) -> Self {
        Self([a.0[0], b.0[0]])
    }

    #[inline(always)]
    pub fn hi_pair(a: Self, b: Self) -> Self {
        Self([a.0[1], b.0[1]])
    }

    #[inline(always)]
    pub fn hi_lo_pair(a: Self, b: Self) -> Self {
        Self([a.0[1], b.0[0]])
    }

    #[inline(always)]
    pub fn pack_u32x4_shr8(a: Self, b: Self) -> U4 {
        U4([
            (a.0[0] >> 8) as u32,
            (a.0[1] >> 8) as u32,
            (b.0[0] >> 8) as u32,
            (b.0[1] >> 8) as u32,
        ])
    }

    #[inline(always)]
    pub fn pack_interleave_shr8(a: Self, b: Self) -> U4 {
        U4([
            (a.0[0] >> 8) as u32,
            (b.0[0] >> 8) as u32,
            (a.0[1] >> 8) as u32,
            (b.0[1] >> 8) as u32,
        ])
    }

    #[inline(always)]
    pub fn pack_shr8_with_u32x2_lo(a: Self, p: U4) -> U4 {
        U4([
            (a.0[0] >> 8) as u32,
            (a.0[1] >> 8) as u32,
            p.0[0],
            p.0[1],
        ])
    }

    #[inline(always)]
    pub fn pack_shr8_with_u32x2_hi(a: Self, p: U4) -> U4 {
        U4([
            (a.0[0] >> 8) as u32,
            (a.0[1] >> 8) as u32,
            p.0[2],
            p.0[3],
        ])
    }
}

pub struct Plan;

pub fn plan_new() -> Plan {
    Plan
}

pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024] {
    nuss::poly_mul_nuss(a, b)
}
