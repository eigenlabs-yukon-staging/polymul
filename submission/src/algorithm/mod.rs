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
//! using two-lane `i64x2` SIMD, shuffle-fused `<< 8` adjacent-pair load on `a`
//! (`i8x16.shuffle` with zero, eliminating all `512` `a << 7` shifts and `16` `yv31 << 1`
//! shifts via output `>> 1`), `(2p, 2p+1)`-lockstep forward DIT, Stage-5 `(even, odd)`
//! transpose-combine, scale-8 Split-Cyclotomic-Toom-8 over S_4 = (Z/2^64Z)[y]/(y^4 + 1)
//! combining `z^8 - 1` (`8 * 51`-op `neg_mul4`), `z^4 - y^2 = (z^2 - y)(z^2 + y)` via
//! 24-mul `170`-op scale-4 `neg_mul8_x4` (Cyclotomic-Toom-4 over S_2 with fused
//! `(1 - y)` output reconstruction), `(1 - y)`-fused `R = 8` `neg_mul4_1my` for shared
//! `(v0, c1)` (`136` ops) and `R = 9` `51`-op `neg_mul4_1my_r9` for standalone `v14`,
//! a unified `834`-op `[L; 4]`-paired scalar `split_toom8_32_x8_scalar_hi` on slot `fe0`
//! (using `R = 9` `51`-op `neg_mul4_1my_r9` for `(p1, p2)`, exact mod `2^63` with zero
//! odd inversions), degree-62 `P[0]`-elimination via `F_63 = 0` with rotation-free
//! `i32x4` floor-subtraction recovery, and byte-shuffle fused `>> 16` output packing.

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
/// and rotation-free `i32x4` `P[0]`-elimination recovery.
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

    /// Unpack 4 consecutive `u32` lanes directly pre-scaled by `<< 8` into two `i64x2`
    /// pairs `[(x[0] << 8, x[1] << 8), (x[2] << 8, x[3] << 8)]` in two `i8x16.shuffle`s
    /// (fusing zero-extension and `<< 8` into 1 op per pair).
    #[inline(always)]
    pub fn unpack_pair_shl8(v: Self) -> [L; 2] {
        use core::arch::wasm32::*;
        let z = i64x2_splat(0);
        [
            L(i8x16_shuffle::<
                16, 0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7, 16, 16, 16,
            >(v.0, z)),
            L(i8x16_shuffle::<
                16, 8, 9, 10, 11, 16, 16, 16, 16, 12, 13, 14, 15, 16, 16, 16,
            >(v.0, z)),
        ]
    }

    /// Subtract four 32-bit lanes (`i32x4.sub`, weight 1).
    #[inline(always)]
    pub fn sub(self, o: Self) -> Self {
        Self(core::arch::wasm32::i32x4_sub(self.0, o.0))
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
    pub fn unpack_pair_shl8(v: Self) -> [L; 2] {
        [
            L([(v.0[0] as u64) << 8, (v.0[1] as u64) << 8]),
            L([(v.0[2] as u64) << 8, (v.0[3] as u64) << 8]),
        ]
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

    /// `(a.0, b.1)`
    #[inline(always)]
    pub fn lo_hi_pair(a: Self, b: Self) -> Self {
        Self(core::arch::wasm32::i64x2_shuffle::<0, 3>(a.0, b.0))
    }

    /// `(a.1, b.0)`
    #[inline(always)]
    pub fn hi_lo_pair(a: Self, b: Self) -> Self {
        Self(core::arch::wasm32::i64x2_shuffle::<1, 2>(a.0, b.0))
    }

    /// Extract `((x >> 16) as u32)` from all four 64-bit lanes of `(a, b)` into one `u32x4`
    /// in a single `i8x16.shuffle` (little-endian bytes 2..5 of each 64-bit lane).
    #[inline(always)]
    pub fn pack_u32x4_shr16(a: Self, b: Self) -> U4 {
        U4(core::arch::wasm32::i8x16_shuffle::<
            2, 3, 4, 5, 10, 11, 12, 13, 18, 19, 20, 21, 26, 27, 28, 29,
        >(a.0, b.0))
    }

    /// Extract and interleave `[(a.0 >> 16) as u32, (b.0 >> 16) as u32, (a.1 >> 16) as u32, (b.1 >> 16) as u32]`
    /// in a single `i8x16.shuffle`.
    #[inline(always)]
    pub fn pack_interleave_shr16(a: Self, b: Self) -> U4 {
        U4(core::arch::wasm32::i8x16_shuffle::<
            2, 3, 4, 5, 18, 19, 20, 21, 10, 11, 12, 13, 26, 27, 28, 29,
        >(a.0, b.0))
    }

    /// Extract `[(a.0 >> 16) as u32, (a.1 >> 16) as u32, p.0, p.1]` in a single `i8x16.shuffle`.
    #[inline(always)]
    pub fn pack_shr16_with_u32x2_lo(a: Self, p: U4) -> U4 {
        U4(core::arch::wasm32::i8x16_shuffle::<
            2, 3, 4, 5, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23,
        >(a.0, p.0))
    }

    /// Extract `[(a.0 >> 16) as u32, (a.1 >> 16) as u32, p.2, p.3]` in a single `i8x16.shuffle`.
    #[inline(always)]
    pub fn pack_shr16_with_u32x2_hi(a: Self, p: U4) -> U4 {
        U4(core::arch::wasm32::i8x16_shuffle::<
            2, 3, 4, 5, 10, 11, 12, 13, 24, 25, 26, 27, 28, 29, 30, 31,
        >(a.0, p.0))
    }

    /// Extract and broadcast `((a.0 >> 16) as u32)` to all four `u32` lanes in one `i8x16.shuffle`.
    #[inline(always)]
    pub fn splat_lo_shr16(a: Self) -> U4 {
        U4(core::arch::wasm32::i8x16_shuffle::<
            2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5,
        >(a.0, a.0))
    }

    /// Extract and broadcast `((a.1 >> 16) as u32)` to all four `u32` lanes in one `i8x16.shuffle`.
    #[inline(always)]
    pub fn splat_hi_shr16(a: Self) -> U4 {
        U4(core::arch::wasm32::i8x16_shuffle::<
            10, 11, 12, 13, 10, 11, 12, 13, 10, 11, 12, 13, 10, 11, 12, 13,
        >(a.0, a.0))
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
    pub fn lo_hi_pair(a: Self, b: Self) -> Self {
        Self([a.0[0], b.0[1]])
    }

    #[inline(always)]
    pub fn hi_lo_pair(a: Self, b: Self) -> Self {
        Self([a.0[1], b.0[0]])
    }

    #[inline(always)]
    pub fn pack_u32x4_shr16(a: Self, b: Self) -> U4 {
        U4([
            (a.0[0] >> 16) as u32,
            (a.0[1] >> 16) as u32,
            (b.0[0] >> 16) as u32,
            (b.0[1] >> 16) as u32,
        ])
    }

    #[inline(always)]
    pub fn pack_interleave_shr16(a: Self, b: Self) -> U4 {
        U4([
            (a.0[0] >> 16) as u32,
            (b.0[0] >> 16) as u32,
            (a.0[1] >> 16) as u32,
            (b.0[1] >> 16) as u32,
        ])
    }

    #[inline(always)]
    pub fn pack_shr16_with_u32x2_lo(a: Self, p: U4) -> U4 {
        U4([
            (a.0[0] >> 16) as u32,
            (a.0[1] >> 16) as u32,
            p.0[0],
            p.0[1],
        ])
    }

    #[inline(always)]
    pub fn pack_shr16_with_u32x2_hi(a: Self, p: U4) -> U4 {
        U4([
            (a.0[0] >> 16) as u32,
            (a.0[1] >> 16) as u32,
            p.0[2],
            p.0[3],
        ])
    }

    #[inline(always)]
    pub fn splat_lo_shr16(a: Self) -> U4 {
        let x = (a.0[0] >> 16) as u32;
        U4([x, x, x, x])
    }

    #[inline(always)]
    pub fn splat_hi_shr16(a: Self) -> U4 {
        let x = (a.0[1] >> 16) as u32;
        U4([x, x, x, x])
    }
}

pub struct Plan;

pub fn plan_new() -> Plan {
    Plan
}

pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024] {
    nuss::poly_mul_nuss(a, b)
}
