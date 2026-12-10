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
//! using two-lane `i64x2` SIMD, lockstep Half-DIF 32-point even/odd decomposition,
//! scale-4 7-point Cyclotomic-Toom-4 over S_8, a 166-op negacyclic-8 multiplier,
//! and byte-shuffle fused `>> 8` output packing.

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

/// Four-lane 32-bit integer vector used only for contiguous input/output packing.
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

    /// Unpack 4 `u32` lanes of `a` and 4 `u32` lanes of `b` into four `(a[k], b[k])` `i64x2`s.
    #[inline(always)]
    pub fn unpack_ab4(a: Self, b: Self) -> [L; 4] {
        use core::arch::wasm32::*;
        let t0 = i32x4_shuffle::<0, 4, 1, 5>(a.0, b.0);
        let t1 = i32x4_shuffle::<2, 6, 3, 7>(a.0, b.0);
        [
            L(u64x2_extend_low_u32x4(t0)),
            L(u64x2_extend_high_u32x4(t0)),
            L(u64x2_extend_low_u32x4(t1)),
            L(u64x2_extend_high_u32x4(t1)),
        ]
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
    pub fn unpack_ab4(a: Self, b: Self) -> [L; 4] {
        [
            L([a.0[0] as u64, b.0[0] as u64]),
            L([a.0[1] as u64, b.0[1] as u64]),
            L([a.0[2] as u64, b.0[2] as u64]),
            L([a.0[3] as u64, b.0[3] as u64]),
        ]
    }
}

#[cfg(target_arch = "wasm32")]
impl L {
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

    /// Extract `((x >> 8) as u32)` from all four 64-bit lanes of `(a, b)` into one `u32x4`
    /// in a single `i8x16.shuffle` (little-endian bytes 1..4 of each 64-bit lane).
    #[inline(always)]
    pub fn pack_u32x4_shr8(a: Self, b: Self) -> U4 {
        U4(core::arch::wasm32::i8x16_shuffle::<
            1, 2, 3, 4, 9, 10, 11, 12, 17, 18, 19, 20, 25, 26, 27, 28,
        >(a.0, b.0))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl L {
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
    pub fn pack_u32x4_shr8(a: Self, b: Self) -> U4 {
        U4([
            (a.0[0] >> 8) as u32,
            (a.0[1] >> 8) as u32,
            (b.0[0] >> 8) as u32,
            (b.0[1] >> 8) as u32,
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
