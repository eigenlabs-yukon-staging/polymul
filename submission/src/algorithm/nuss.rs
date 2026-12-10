//! Exact 2-adic Nussbaumer convolution in (Z/2^64Z)[X]/(X^1024 + 1) using
//! a zero-scratch single-function register-resident lockstep Half-DIF schedule,
//! scale-8 15-point Cyclotomic-Toom-8 over (Z/2^64Z)[z]/(z^4 + 1), and a 51-op
//! nested asymmetric Gauss negacyclic-4 multiplier.
//!
//! Algebraic & SIMD layout:
//!   1. Lockstep `(A, B)` forward Half-DIF over T = (Z/2^64Z)[y]/(y^32 + 1):
//!      Loads `a` and `b` once (`512` v128 loads) into 32 slots x 32 coeffs of
//!      `(a[j + 32*c], b[j + 32*c])` in `i64x2`. Because both operands share every
//!      forward rotation `y^e`, EVERY rotation (even and odd, including the odd-half
//!      pre-twist `y^j`) is pure register renaming with zero shuffles.
//!   2. Cross-slot 2-lane scale-8 15-point Cyclotomic-Toom-8 (`cyc_toom8_32_x8`):
//!      Transposes each `(fe[m], fo[m])` pair directly into `(Ae[m], Ao[m])` and
//!      `(Be[m], Bo[m])` and runs 32 parallel 2-slot products, each using 15 51-op
//!      nested asymmetric Gauss `neg_mul4` products (`9` muls + `24` adds each,
//!      eliminating `b[2] + b[3]` via cross-reuse of `b0+b2`/`b1+b3` and `b2-b0`/`b3-b1`)
//!      plus 5 multiplies by 255^{-1} mod 2^64 (`4,960` `i64x2.mul`s total),
//!      producing `(Pe[m], Po[m])` directly in lockstep `(U, V)` layout with zero
//!      post-pointwise interleaving shuffles, exact mod 2^59.
//!   3. Lockstep `(U, V)` inverse DIT + adjacent-digit `(2p, 2p+1)` final fold:
//!      Runs ONE 32-point inverse DIT DFT in lockstep (`0` shuffles, `0` negs) to obtain
//!      `(U[j][c], V[j][c])`. Adjacent digits `(2p, 2p+1)` are paired once into `i64x2`
//!      so the final `h = 32` butterfly, fold `(F_j + y * F_{j+32}) >> 9` (`0` shuffles,
//!      `0` negs), and `pack_u32x4` (`256` shuffles, `256` v128 stores) achieve only
//!      `3,840` shuffles and `16` `i64x2.neg` ops across the entire multiplication.

use core::mem::MaybeUninit;
use super::{L, U4};

/// 64-bit modular inverse of 255: `255 * INV255 == 1 (mod 2^64)`.
const INV255: u64 = 0xfefe_fefe_fefe_feff;

macro_rules! arr4 {
    ($i:ident => $e:expr) => {{
        [
            { let $i: usize = 0; $e },
            { let $i: usize = 1; $e },
            { let $i: usize = 2; $e },
            { let $i: usize = 3; $e },
        ]
    }};
}

macro_rules! arr32 {
    ($i:ident => $e:expr) => {{
        [
            { let $i: usize = 0; $e },
            { let $i: usize = 1; $e },
            { let $i: usize = 2; $e },
            { let $i: usize = 3; $e },
            { let $i: usize = 4; $e },
            { let $i: usize = 5; $e },
            { let $i: usize = 6; $e },
            { let $i: usize = 7; $e },
            { let $i: usize = 8; $e },
            { let $i: usize = 9; $e },
            { let $i: usize = 10; $e },
            { let $i: usize = 11; $e },
            { let $i: usize = 12; $e },
            { let $i: usize = 13; $e },
            { let $i: usize = 14; $e },
            { let $i: usize = 15; $e },
            { let $i: usize = 16; $e },
            { let $i: usize = 17; $e },
            { let $i: usize = 18; $e },
            { let $i: usize = 19; $e },
            { let $i: usize = 20; $e },
            { let $i: usize = 21; $e },
            { let $i: usize = 22; $e },
            { let $i: usize = 23; $e },
            { let $i: usize = 24; $e },
            { let $i: usize = 25; $e },
            { let $i: usize = 26; $e },
            { let $i: usize = 27; $e },
            { let $i: usize = 28; $e },
            { let $i: usize = 29; $e },
            { let $i: usize = 30; $e },
            { let $i: usize = 31; $e },
        ]
    }};
}

macro_rules! for32 {
    ($i:ident => $body:block) => {{
        { let $i: usize = 0; $body }
        { let $i: usize = 1; $body }
        { let $i: usize = 2; $body }
        { let $i: usize = 3; $body }
        { let $i: usize = 4; $body }
        { let $i: usize = 5; $body }
        { let $i: usize = 6; $body }
        { let $i: usize = 7; $body }
        { let $i: usize = 8; $body }
        { let $i: usize = 9; $body }
        { let $i: usize = 10; $body }
        { let $i: usize = 11; $body }
        { let $i: usize = 12; $body }
        { let $i: usize = 13; $body }
        { let $i: usize = 14; $body }
        { let $i: usize = 15; $body }
        { let $i: usize = 16; $body }
        { let $i: usize = 17; $body }
        { let $i: usize = 18; $body }
        { let $i: usize = 19; $body }
        { let $i: usize = 20; $body }
        { let $i: usize = 21; $body }
        { let $i: usize = 22; $body }
        { let $i: usize = 23; $body }
        { let $i: usize = 24; $body }
        { let $i: usize = 25; $body }
        { let $i: usize = 26; $body }
        { let $i: usize = 27; $body }
        { let $i: usize = 28; $body }
        { let $i: usize = 29; $body }
        { let $i: usize = 30; $body }
        { let $i: usize = 31; $body }
    }};
}

/// Forward DIF butterfly `(u + v, y^E * (u - v))` on 32-element lockstep `(A, B)` slots.
/// Zero shuffles, zero negations.
#[inline(always)]
fn dif_bfly32<const E: usize>(u: [L; 32], v: [L; 32]) -> ([L; 32], [L; 32]) {
    let hi = arr32!(c => u[c].add(v[c]));
    let lo = arr32!(c => {
        let src = (c + 32 - E) & 31;
        if c < E { v[src].sub(u[src]) } else { u[src].sub(v[src]) }
    });
    (hi, lo)
}

/// Rotate 32-element lockstep slot by `y^E` (`0 <= E < 16`).
#[inline(always)]
fn rot32<const E: usize>(x: [L; 32]) -> [L; 32] {
    arr32!(c => {
        let xs = x[(c + 32 - E) & 31];
        if c < E { xs.neg() } else { xs }
    })
}

/// Forward DIF stage-1 butterfly for the odd half in lockstep `(A, B)`:
/// `u` is already twisted by `y^J`, while `v` needs `y^{J+16}` (`E_IN = J + 16`),
/// producing `(u + y^{E_IN} v, y^{E_OUT} * (u - y^{E_IN} v))`.
#[inline(always)]
fn dif_bfly32_odd_h16<const E_OUT: usize, const E_IN: usize>(
    u: [L; 32],
    v: [L; 32],
) -> ([L; 32], [L; 32]) {
    let hi = arr32!(c => {
        let vs = v[(c + 32 - E_IN) & 31];
        if c < E_IN { u[c].sub(vs) } else { u[c].add(vs) }
    });
    let lo = arr32!(c => {
        let src = (c + 32 - E_OUT) & 31;
        let vs = v[(src + 32 - E_IN) & 31];
        if c < E_OUT {
            if src < E_IN { u[src].add(vs).neg() } else { vs.sub(u[src]) }
        } else {
            if src < E_IN { u[src].add(vs) } else { u[src].sub(vs) }
        }
    });
    (hi, lo)
}

/// Inverse DIT butterfly `(a + y^{-E} b, a - y^{-E} b)` on 32-element lockstep `(U, V)` slots.
/// Zero shuffles, zero negations.
#[inline(always)]
fn inv_bfly32<const E: usize>(a: [L; 32], b: [L; 32]) -> ([L; 32], [L; 32]) {
    let hi = arr32!(c => {
        let bs = b[(c + E) & 31];
        if c < 32 - E { a[c].add(bs) } else { a[c].sub(bs) }
    });
    let lo = arr32!(c => {
        let bs = b[(c + E) & 31];
        if c < 32 - E { a[c].sub(bs) } else { a[c].add(bs) }
    });
    (hi, lo)
}

/// Load 4 consecutive digit slots `4Q..4Q+3` in lockstep `(a[j+32c], b[j+32c])` layout.
#[inline(always)]
unsafe fn load_quad_ab<const Q: usize>(
    ap: *const u32,
    bp: *const u32,
) -> ([L; 32], [L; 32], [L; 32], [L; 32]) {
    let rows = arr32!(c => {
        let va = U4::load_u32x4(ap.add(32 * c + 4 * Q));
        let vb = U4::load_u32x4(bp.add(32 * c + 4 * Q));
        U4::unpack_ab4(va, vb)
    });
    (
        arr32!(c => rows[c][0]),
        arr32!(c => rows[c][1]),
        arr32!(c => rows[c][2]),
        arr32!(c => rows[c][3]),
    )
}

/// Load all 32 lockstep `(A, B)` digit slots in a single pass (`512` loads + `512` shuffles + `1,024` extends).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn load_all_ab(ap: *const u32, bp: *const u32) -> [[L; 32]; 32] {
    let (s0, s1, s2, s3) = load_quad_ab::<0>(ap, bp);
    let (s4, s5, s6, s7) = load_quad_ab::<1>(ap, bp);
    let (s8, s9, s10, s11) = load_quad_ab::<2>(ap, bp);
    let (s12, s13, s14, s15) = load_quad_ab::<3>(ap, bp);
    let (s16, s17, s18, s19) = load_quad_ab::<4>(ap, bp);
    let (s20, s21, s22, s23) = load_quad_ab::<5>(ap, bp);
    let (s24, s25, s26, s27) = load_quad_ab::<6>(ap, bp);
    let (s28, s29, s30, s31) = load_quad_ab::<7>(ap, bp);
    [
        s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15,
        s16, s17, s18, s19, s20, s21, s22, s23, s24, s25, s26, s27, s28, s29, s30, s31,
    ]
}

/// Stages h = 8, 4, 2, 1 of the 32-point forward DIF DFT in lockstep `(A, B)` layout.
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn dif32_tail_ab(mut a: [[L; 32]; 32]) -> [[L; 32]; 32] {
    macro_rules! stage8 {
        ($base:expr) => {{
            let (t0, t8) = dif_bfly32::<0>(a[$base + 0], a[$base + 8]);
            let (t1, t9) = dif_bfly32::<4>(a[$base + 1], a[$base + 9]);
            let (t2, t10) = dif_bfly32::<8>(a[$base + 2], a[$base + 10]);
            let (t3, t11) = dif_bfly32::<12>(a[$base + 3], a[$base + 11]);
            let (t4, t12) = dif_bfly32::<16>(a[$base + 4], a[$base + 12]);
            let (t5, t13) = dif_bfly32::<20>(a[$base + 5], a[$base + 13]);
            let (t6, t14) = dif_bfly32::<24>(a[$base + 6], a[$base + 14]);
            let (t7, t15) = dif_bfly32::<28>(a[$base + 7], a[$base + 15]);
            a[$base + 0] = t0; a[$base + 8] = t8;
            a[$base + 1] = t1; a[$base + 9] = t9;
            a[$base + 2] = t2; a[$base + 10] = t10;
            a[$base + 3] = t3; a[$base + 11] = t11;
            a[$base + 4] = t4; a[$base + 12] = t12;
            a[$base + 5] = t5; a[$base + 13] = t13;
            a[$base + 6] = t6; a[$base + 14] = t14;
            a[$base + 7] = t7; a[$base + 15] = t15;
        }};
    }
    stage8!(0);
    stage8!(16);

    macro_rules! stage4 {
        ($base:expr) => {{
            let (t0, t4) = dif_bfly32::<0>(a[$base + 0], a[$base + 4]);
            let (t1, t5) = dif_bfly32::<8>(a[$base + 1], a[$base + 5]);
            let (t2, t6) = dif_bfly32::<16>(a[$base + 2], a[$base + 6]);
            let (t3, t7) = dif_bfly32::<24>(a[$base + 3], a[$base + 7]);
            a[$base + 0] = t0; a[$base + 4] = t4;
            a[$base + 1] = t1; a[$base + 5] = t5;
            a[$base + 2] = t2; a[$base + 6] = t6;
            a[$base + 3] = t3; a[$base + 7] = t7;
        }};
    }
    stage4!(0);
    stage4!(8);
    stage4!(16);
    stage4!(24);

    macro_rules! stage2 {
        ($base:expr) => {{
            let (t0, t2) = dif_bfly32::<0>(a[$base + 0], a[$base + 2]);
            let (t1, t3) = dif_bfly32::<16>(a[$base + 1], a[$base + 3]);
            a[$base + 0] = t0; a[$base + 2] = t2;
            a[$base + 1] = t1; a[$base + 3] = t3;
        }};
    }
    stage2!(0);  stage2!(4);  stage2!(8);  stage2!(12);
    stage2!(16); stage2!(20); stage2!(24); stage2!(28);

    macro_rules! stage1 {
        ($base:expr) => {{
            let (t0, t1) = dif_bfly32::<0>(a[$base], a[$base + 1]);
            a[$base] = t0; a[$base + 1] = t1;
        }};
    }
    stage1!(0);  stage1!(2);  stage1!(4);  stage1!(6);
    stage1!(8);  stage1!(10); stage1!(12); stage1!(14);
    stage1!(16); stage1!(18); stage1!(20); stage1!(22);
    stage1!(24); stage1!(26); stage1!(28); stage1!(30);

    a
}

/// Complete 32-point forward DIF DFT for the even half in lockstep `(A, B)`.
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn fwd_dif32_even_ab(s: [[L; 32]; 32]) -> [[L; 32]; 32] {
    let (a0, a16) = dif_bfly32::<0>(s[0], s[16]);
    let (a1, a17) = dif_bfly32::<2>(s[1], s[17]);
    let (a2, a18) = dif_bfly32::<4>(s[2], s[18]);
    let (a3, a19) = dif_bfly32::<6>(s[3], s[19]);
    let (a4, a20) = dif_bfly32::<8>(s[4], s[20]);
    let (a5, a21) = dif_bfly32::<10>(s[5], s[21]);
    let (a6, a22) = dif_bfly32::<12>(s[6], s[22]);
    let (a7, a23) = dif_bfly32::<14>(s[7], s[23]);
    let (a8, a24) = dif_bfly32::<16>(s[8], s[24]);
    let (a9, a25) = dif_bfly32::<18>(s[9], s[25]);
    let (a10, a26) = dif_bfly32::<20>(s[10], s[26]);
    let (a11, a27) = dif_bfly32::<22>(s[11], s[27]);
    let (a12, a28) = dif_bfly32::<24>(s[12], s[28]);
    let (a13, a29) = dif_bfly32::<26>(s[13], s[29]);
    let (a14, a30) = dif_bfly32::<28>(s[14], s[30]);
    let (a15, a31) = dif_bfly32::<30>(s[15], s[31]);

    dif32_tail_ab([
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15,
        a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31,
    ])
}

/// Complete 32-point forward DIF DFT for the odd half in lockstep `(A, B)`:
/// zero shuffles for all 32 pre-twist rotations `y^j`.
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn fwd_dif32_odd_ab(s: [[L; 32]; 32]) -> [[L; 32]; 32] {
    let (a0, a16) = dif_bfly32_odd_h16::<0, 16>(s[0], s[16]);
    let (a1, a17) = dif_bfly32_odd_h16::<2, 17>(rot32::<1>(s[1]), s[17]);
    let (a2, a18) = dif_bfly32_odd_h16::<4, 18>(rot32::<2>(s[2]), s[18]);
    let (a3, a19) = dif_bfly32_odd_h16::<6, 19>(rot32::<3>(s[3]), s[19]);
    let (a4, a20) = dif_bfly32_odd_h16::<8, 20>(rot32::<4>(s[4]), s[20]);
    let (a5, a21) = dif_bfly32_odd_h16::<10, 21>(rot32::<5>(s[5]), s[21]);
    let (a6, a22) = dif_bfly32_odd_h16::<12, 22>(rot32::<6>(s[6]), s[22]);
    let (a7, a23) = dif_bfly32_odd_h16::<14, 23>(rot32::<7>(s[7]), s[23]);
    let (a8, a24) = dif_bfly32_odd_h16::<16, 24>(rot32::<8>(s[8]), s[24]);
    let (a9, a25) = dif_bfly32_odd_h16::<18, 25>(rot32::<9>(s[9]), s[25]);
    let (a10, a26) = dif_bfly32_odd_h16::<20, 26>(rot32::<10>(s[10]), s[26]);
    let (a11, a27) = dif_bfly32_odd_h16::<22, 27>(rot32::<11>(s[11]), s[27]);
    let (a12, a28) = dif_bfly32_odd_h16::<24, 28>(rot32::<12>(s[12]), s[28]);
    let (a13, a29) = dif_bfly32_odd_h16::<26, 29>(rot32::<13>(s[13]), s[29]);
    let (a14, a30) = dif_bfly32_odd_h16::<28, 30>(rot32::<14>(s[14]), s[30]);
    let (a15, a31) = dif_bfly32_odd_h16::<30, 31>(rot32::<15>(s[15]), s[31]);

    dif32_tail_ab([
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15,
        a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31,
    ])
}

/// Complete 32-point inverse DIT DFT on lockstep `(U, V)` slots (`0` shuffles, `0` negs).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn dit32_inv_uv(mut a: [[L; 32]; 32]) -> [[L; 32]; 32] {
    macro_rules! stage1 {
        ($base:expr) => {{
            let (t0, t1) = inv_bfly32::<0>(a[$base], a[$base + 1]);
            a[$base] = t0; a[$base + 1] = t1;
        }};
    }
    stage1!(0);  stage1!(2);  stage1!(4);  stage1!(6);
    stage1!(8);  stage1!(10); stage1!(12); stage1!(14);
    stage1!(16); stage1!(18); stage1!(20); stage1!(22);
    stage1!(24); stage1!(26); stage1!(28); stage1!(30);

    macro_rules! stage2 {
        ($base:expr) => {{
            let (t0, t2) = inv_bfly32::<0>(a[$base + 0], a[$base + 2]);
            let (t1, t3) = inv_bfly32::<16>(a[$base + 1], a[$base + 3]);
            a[$base + 0] = t0; a[$base + 2] = t2;
            a[$base + 1] = t1; a[$base + 3] = t3;
        }};
    }
    stage2!(0);  stage2!(4);  stage2!(8);  stage2!(12);
    stage2!(16); stage2!(20); stage2!(24); stage2!(28);

    macro_rules! stage4 {
        ($base:expr) => {{
            let (t0, t4) = inv_bfly32::<0>(a[$base + 0], a[$base + 4]);
            let (t1, t5) = inv_bfly32::<8>(a[$base + 1], a[$base + 5]);
            let (t2, t6) = inv_bfly32::<16>(a[$base + 2], a[$base + 6]);
            let (t3, t7) = inv_bfly32::<24>(a[$base + 3], a[$base + 7]);
            a[$base + 0] = t0; a[$base + 4] = t4;
            a[$base + 1] = t1; a[$base + 5] = t5;
            a[$base + 2] = t2; a[$base + 6] = t6;
            a[$base + 3] = t3; a[$base + 7] = t7;
        }};
    }
    stage4!(0);
    stage4!(8);
    stage4!(16);
    stage4!(24);

    macro_rules! stage8 {
        ($base:expr) => {{
            let (t0, t8) = inv_bfly32::<0>(a[$base + 0], a[$base + 8]);
            let (t1, t9) = inv_bfly32::<4>(a[$base + 1], a[$base + 9]);
            let (t2, t10) = inv_bfly32::<8>(a[$base + 2], a[$base + 10]);
            let (t3, t11) = inv_bfly32::<12>(a[$base + 3], a[$base + 11]);
            let (t4, t12) = inv_bfly32::<16>(a[$base + 4], a[$base + 12]);
            let (t5, t13) = inv_bfly32::<20>(a[$base + 5], a[$base + 13]);
            let (t6, t14) = inv_bfly32::<24>(a[$base + 6], a[$base + 14]);
            let (t7, t15) = inv_bfly32::<28>(a[$base + 7], a[$base + 15]);
            a[$base + 0] = t0; a[$base + 8] = t8;
            a[$base + 1] = t1; a[$base + 9] = t9;
            a[$base + 2] = t2; a[$base + 10] = t10;
            a[$base + 3] = t3; a[$base + 11] = t11;
            a[$base + 4] = t4; a[$base + 12] = t12;
            a[$base + 5] = t5; a[$base + 13] = t13;
            a[$base + 6] = t6; a[$base + 14] = t14;
            a[$base + 7] = t7; a[$base + 15] = t15;
        }};
    }
    stage8!(0);
    stage8!(16);

    let (r0, r16) = inv_bfly32::<0>(a[0], a[16]);
    let (r1, r17) = inv_bfly32::<2>(a[1], a[17]);
    let (r2, r18) = inv_bfly32::<4>(a[2], a[18]);
    let (r3, r19) = inv_bfly32::<6>(a[3], a[19]);
    let (r4, r20) = inv_bfly32::<8>(a[4], a[20]);
    let (r5, r21) = inv_bfly32::<10>(a[5], a[21]);
    let (r6, r22) = inv_bfly32::<12>(a[6], a[22]);
    let (r7, r23) = inv_bfly32::<14>(a[7], a[23]);
    let (r8, r24) = inv_bfly32::<16>(a[8], a[24]);
    let (r9, r25) = inv_bfly32::<18>(a[9], a[25]);
    let (r10, r26) = inv_bfly32::<20>(a[10], a[26]);
    let (r11, r27) = inv_bfly32::<22>(a[11], a[27]);
    let (r12, r28) = inv_bfly32::<24>(a[12], a[28]);
    let (r13, r29) = inv_bfly32::<26>(a[13], a[29]);
    let (r14, r30) = inv_bfly32::<28>(a[14], a[30]);
    let (r15, r31) = inv_bfly32::<30>(a[15], a[31]);

    [
        r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
        r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30, r31,
    ]
}

/// Nested asymmetric Gauss negacyclic-4 multiplier mod `(z^4 + 1)`:
/// `9` `i64x2.mul` + `24` `i64x2.add/sub` = **`51` weighted ops** (beating standard
/// 52-op even-odd Karatsuba by 1 op with zero shifts and zero divisions).
///
/// Outer split over `S2 = (Z/2^64Z)[u]/(u^2 + 1)` (`u = z^2`):
///   `P1 = Ae * (Be + Bo)`, `P2 = (Ae - u*Ao) * Bo`, `P3 = (Ao - Ae) * Be`,
///   `Ce = P1 - P2`, `Co = P1 + P3`.
/// Inner `neg_mul2(x, y)` uses `m0 = (x0+x1)*y0`, `m1 = x1*(y0+y1)`, `m2 = x0*(y1-y0)`,
/// `(m0 - m1, m0 + m2)`. In `P1`, `y0+y1 = (b0+b2)+(b1+b3)` and `y1-y0 = (b2-b0)+(b3-b1)`
/// reuse the `P2`/`P3` pre-sums, eliminating `b[2] + b[3]` (`7` pre-adds on `a`, `7` on `b`, `10` post-adds).
#[inline(always)]
fn neg_mul4(a: [L; 4], b: [L; 4]) -> [L; 4] {
    // 7 pre-adds on a:
    let a02 = a[0].add(a[2]);
    let a03 = a[0].add(a[3]);
    let a21 = a[2].sub(a[1]);
    let a_p2 = a03.add(a21);
    let a10 = a[1].sub(a[0]);
    let a32 = a[3].sub(a[2]);
    let a_p3 = a10.add(a32);

    // 7 pre-adds on b (b[2] + b[3] is eliminated!):
    let b01 = b[0].add(b[1]);
    let b02 = b[0].add(b[2]);
    let b20 = b[2].sub(b[0]);
    let b13 = b[1].add(b[3]);
    let b31 = b[3].sub(b[1]);
    let b_all = b02.add(b13);
    let b_dif = b20.add(b31);

    // 9 multiplies:
    let m10 = a02.mul(b01);
    let m11 = a[2].mul(b_all);
    let m12 = a[0].mul(b_dif);

    let m20 = a_p2.mul(b[1]);
    let m21 = a21.mul(b13);
    let m22 = a03.mul(b31);

    let m30 = a_p3.mul(b[0]);
    let m31 = a32.mul(b02);
    let m32 = a10.mul(b20);

    // 10 post-adds:
    let p10 = m10.sub(m11);
    let p11 = m10.add(m12);
    let p20 = m20.sub(m21);
    let p21 = m20.add(m22);
    let p30 = m30.sub(m31);
    let p31 = m30.add(m32);

    [
        p10.sub(p20),
        p10.add(p30),
        p11.sub(p21),
        p11.add(p31),
    ]
}

/// Evaluate `a(y) = sum_{k=0}^7 p_k(z) y^k` over `S4 = (Z/2^64Z)[z]/(z^4+1)`
/// at the 15 points `{0, inf, ±1, ±i, ±w, ±iw, ±2, ±2i, 2w}` (where `w = z`, `i = z^2`).
#[inline(always)]
fn eval_cyc_toom8(a: [L; 32]) -> [[L; 4]; 15] {
    let p0 = arr4!(j => a[8 * j + 0]);
    let p1 = arr4!(j => a[8 * j + 1]);
    let p2 = arr4!(j => a[8 * j + 2]);
    let p3 = arr4!(j => a[8 * j + 3]);
    let p4 = arr4!(j => a[8 * j + 4]);
    let p5 = arr4!(j => a[8 * j + 5]);
    let p6 = arr4!(j => a[8 * j + 6]);
    let p7 = arr4!(j => a[8 * j + 7]);

    let s0 = arr4!(j => p0[j].add(p4[j]));
    let d0 = arr4!(j => p0[j].sub(p4[j]));
    let s1 = arr4!(j => p1[j].add(p5[j]));
    let d1 = arr4!(j => p1[j].sub(p5[j]));
    let s2 = arr4!(j => p2[j].add(p6[j]));
    let d2 = arr4!(j => p2[j].sub(p6[j]));
    let s3 = arr4!(j => p3[j].add(p7[j]));
    let d3 = arr4!(j => p3[j].sub(p7[j]));

    let e0 = arr4!(j => s0[j].add(s2[j]));
    let e1 = arr4!(j => s0[j].sub(s2[j]));
    let o0 = arr4!(j => s1[j].add(s3[j]));
    let o1 = arr4!(j => s1[j].sub(s3[j]));
    let v_1 = arr4!(j => e0[j].add(o0[j]));
    let v_m1 = arr4!(j => e0[j].sub(o0[j]));
    let v_i = arr4!(j => if j < 2 { e1[j].sub(o1[j + 2]) } else { e1[j].add(o1[j - 2]) });
    let v_mi = arr4!(j => if j < 2 { e1[j].add(o1[j + 2]) } else { e1[j].sub(o1[j - 2]) });

    let fe0 = arr4!(j => if j < 2 { d0[j].sub(d2[j + 2]) } else { d0[j].add(d2[j - 2]) });
    let fe1 = arr4!(j => if j < 2 { d0[j].add(d2[j + 2]) } else { d0[j].sub(d2[j - 2]) });
    let fo0 = [
        d1[3].add(d3[1]), // negated
        d1[0].sub(d3[2]),
        d1[1].sub(d3[3]),
        d1[2].add(d3[0]),
    ];
    let fo1 = [
        d3[1].sub(d1[3]),
        d1[0].add(d3[2]),
        d1[1].add(d3[3]),
        d1[2].sub(d3[0]),
    ];
    let v_w = [
        fe0[0].sub(fo0[0]),
        fe0[1].add(fo0[1]),
        fe0[2].add(fo0[2]),
        fe0[3].add(fo0[3]),
    ];
    let v_mw = [
        fe0[0].add(fo0[0]),
        fe0[1].sub(fo0[1]),
        fe0[2].sub(fo0[2]),
        fe0[3].sub(fo0[3]),
    ];
    let v_iw = arr4!(j => if j < 2 { fe1[j].sub(fo1[j + 2]) } else { fe1[j].add(fo1[j - 2]) });
    let v_miw = arr4!(j => if j < 2 { fe1[j].add(fo1[j + 2]) } else { fe1[j].sub(fo1[j - 2]) });

    let q1 = arr4!(j => p1[j].shl::<1>());
    let q2 = arr4!(j => p2[j].shl::<2>());
    let q3 = arr4!(j => p3[j].shl::<3>());
    let q4 = arr4!(j => p4[j].shl::<4>());
    let q5 = arr4!(j => p5[j].shl::<5>());
    let q6 = arr4!(j => p6[j].shl::<6>());
    let q7 = arr4!(j => p7[j].shl::<7>());

    let u0 = arr4!(j => p0[j].add(q4[j]));
    let w0 = arr4!(j => p0[j].sub(q4[j]));
    let u1 = arr4!(j => q1[j].add(q5[j]));
    let w1 = arr4!(j => q1[j].sub(q5[j]));
    let u2 = arr4!(j => q2[j].add(q6[j]));
    let w2 = arr4!(j => q2[j].sub(q6[j]));
    let u3 = arr4!(j => q3[j].add(q7[j]));
    let w3 = arr4!(j => q3[j].sub(q7[j]));

    let re0 = arr4!(j => u0[j].add(u2[j]));
    let re1 = arr4!(j => u0[j].sub(u2[j]));
    let ro0 = arr4!(j => u1[j].add(u3[j]));
    let ro1 = arr4!(j => u1[j].sub(u3[j]));
    let v_2 = arr4!(j => re0[j].add(ro0[j]));
    let v_m2 = arr4!(j => re0[j].sub(ro0[j]));
    let v_2i = arr4!(j => if j < 2 { re1[j].sub(ro1[j + 2]) } else { re1[j].add(ro1[j - 2]) });
    let v_m2i = arr4!(j => if j < 2 { re1[j].add(ro1[j + 2]) } else { re1[j].sub(ro1[j - 2]) });

    let evw = arr4!(j => if j < 2 { w0[j].sub(w2[j + 2]) } else { w0[j].add(w2[j - 2]) });
    let odw = arr4!(j => if j < 2 { w1[j].sub(w3[j + 2]) } else { w1[j].add(w3[j - 2]) });
    let v_2w = arr4!(j => if j == 0 { evw[0].sub(odw[3]) } else { evw[j].add(odw[j - 1]) });

    [p0, p7, v_1, v_m1, v_i, v_mi, v_w, v_mw, v_iw, v_miw, v_2, v_m2, v_2i, v_m2i, v_2w]
}

#[inline(always)]
fn idft4_s4(v1: [L; 4], vm1: [L; 4], vi: [L; 4], vmi: [L; 4]) -> ([L; 4], [L; 4], [L; 4], [L; 4]) {
    let s1 = arr4!(j => v1[j].add(vm1[j]));
    let d1 = arr4!(j => v1[j].sub(vm1[j]));
    let si = arr4!(j => vi[j].add(vmi[j]));
    let ti = arr4!(j => vi[j].sub(vmi[j]));
    let r0 = arr4!(j => s1[j].add(si[j]));
    let r2 = arr4!(j => s1[j].sub(si[j]));
    let r1 = arr4!(j => if j < 2 { d1[j].add(ti[j + 2]) } else { d1[j].sub(ti[j - 2]) });
    let r3 = arr4!(j => if j < 2 { d1[j].sub(ti[j + 2]) } else { d1[j].add(ti[j - 2]) });
    (r0, r1, r2, r3)
}

#[inline(always)]
fn fold_z4(lo: [L; 4], hi: [L; 4]) -> [L; 4] {
    [
        lo[0].sub(hi[3]),
        lo[1].add(hi[0]),
        lo[2].add(hi[1]),
        lo[3].add(hi[2]),
    ]
}

/// Scale-8 15-point Cyclotomic-Toom-8 negacyclic-32 product over `S4 = (Z/2^64Z)[z]/(z^4+1)`:
/// returns `8 * (a(y) * b(y) mod (y^32 + 1))` exact mod 2^59 for 2 parallel slots.
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn cyc_toom8_32_x8(a: [L; 32], b: [L; 32]) -> [L; 32] {
    let ea = eval_cyc_toom8(a);
    let eb = eval_cyc_toom8(b);

    let v0 = neg_mul4(ea[0], eb[0]);
    let v14 = neg_mul4(ea[1], eb[1]);
    let v_1 = neg_mul4(ea[2], eb[2]);
    let v_m1 = neg_mul4(ea[3], eb[3]);
    let v_i = neg_mul4(ea[4], eb[4]);
    let v_mi = neg_mul4(ea[5], eb[5]);
    let v_w = neg_mul4(ea[6], eb[6]);
    let v_mw = neg_mul4(ea[7], eb[7]);
    let v_iw = neg_mul4(ea[8], eb[8]);
    let v_miw = neg_mul4(ea[9], eb[9]);
    let v_2 = neg_mul4(ea[10], eb[10]);
    let v_m2 = neg_mul4(ea[11], eb[11]);
    let v_2i = neg_mul4(ea[12], eb[12]);
    let v_m2i = neg_mul4(ea[13], eb[13]);
    let v_2w = neg_mul4(ea[14], eb[14]);

    let inv255 = L::splat(INV255);
    let c0_8 = arr4!(j => v0[j].shl::<3>());
    let c14_8 = arr4!(j => v14[j].shl::<3>());

    let (a0, a1, a2, a3) = idft4_s4(v_1, v_m1, v_i, v_mi);
    let (bw0, bw1, bw2, bw3) = idft4_s4(v_w, v_mw, v_iw, v_miw);
    let (r0_4, r1_8, r2_16, r3_32) = idft4_s4(v_2, v_m2, v_2i, v_m2i);

    // Class 0 (scale 8; k0_4 = k0_8 / 2 directly avoids both `r0_4 << 1` and `rem_h >> 1`)
    let c08_8 = arr4!(j => a0[j].add(bw0[j]));
    let c412_8 = arr4!(j => a0[j].sub(bw0[j]));
    let c8_8 = arr4!(j => c08_8[j].sub(c0_8[j]));
    let e0_8 = arr4!(j => c0_8[j].add(c8_8[j].shl::<8>()));
    let k0_4 = arr4!(j => e0_8[j].sub(r0_4[j]));
    let o0_128 = arr4!(j => r0_4[j].sub(k0_4[j]));
    let t0_8 = arr4!(j => o0_128[j].shr::<4>());
    let c12_8 = arr4!(j => t0_8[j].sub(c412_8[j]).mul(inv255));
    let c4_8 = arr4!(j => c412_8[j].sub(c12_8[j]));

    // Class 2 (scale 8; staying at scale 16 computes `k2_s = k2_8 << 1` with zero extra shift)
    let c210_8 = arr4!(j => if j < 2 { a2[j].add(bw2[j + 2]) } else { a2[j].sub(bw2[j - 2]) });
    let c614_8 = arr4!(j => if j < 2 { a2[j].sub(bw2[j + 2]) } else { a2[j].add(bw2[j - 2]) });
    let c6_8 = arr4!(j => c614_8[j].sub(c14_8[j]));
    let o2_256 = arr4!(j => c6_8[j].shl::<5>().add(v14[j].shl::<16>()));
    let t2_16 = arr4!(j => r2_16[j].sub(o2_256[j]));
    let t2_8 = arr4!(j => t2_16[j].shr::<1>());
    let c10_8 = arr4!(j => t2_8[j].sub(c210_8[j]).mul(inv255));
    let c2_8 = arr4!(j => c210_8[j].sub(c10_8[j]));
    let k2_s = arr4!(j => t2_16[j].sub(o2_256[j]));

    // Class 3 (scale 8)
    let c311_8 = arr4!(j => if j == 0 { a3[0].add(bw3[3]) } else { a3[j].sub(bw3[j - 1]) });
    let c7_8 = arr4!(j => if j == 0 { a3[0].sub(bw3[3]) } else { a3[j].add(bw3[j - 1]) });
    let r3_8 = arr4!(j => r3_32[j].shr::<2>());
    let o3_128 = arr4!(j => c7_8[j].shl::<4>());
    let t3_8 = arr4!(j => r3_8[j].sub(o3_128[j]));
    let c11_8 = arr4!(j => t3_8[j].sub(c311_8[j]).mul(inv255));
    let c3_8 = arr4!(j => c311_8[j].sub(c11_8[j]));
    let k3_8 = arr4!(j => t3_8[j].sub(o3_128[j]));

    // Class 1 (scale 8; `rem_h` computed directly at half-scale with zero `>> 1`)
    let ev2w = arr4!(j => if j < 2 { k0_4[j].sub(k2_s[j + 2]) } else { k0_4[j].add(k2_s[j - 2]) });
    let rem_h = arr4!(j => {
        let s = if j < 3 { v_2w[j].add(k3_8[j + 1]) } else { v_2w[3].sub(k3_8[0]) };
        s.shl::<2>().sub(ev2w[j])
    });
    let c19_8 = arr4!(j => if j < 3 { a1[j].add(bw1[j + 1]) } else { a1[3].sub(bw1[0]) });
    let c513_8 = arr4!(j => if j < 3 { a1[j].sub(bw1[j + 1]) } else { a1[3].add(bw1[0]) });
    let u19_8 = arr4!(j => {
        if j < 3 { r1_8[j].add(rem_h[j + 1]).shr::<1>() } else { r1_8[3].sub(rem_h[0]).shr::<1>() }
    });
    let u513_8 = arr4!(j => {
        if j < 3 { r1_8[j].sub(rem_h[j + 1]).shr::<5>() } else { r1_8[3].add(rem_h[0]).shr::<5>() }
    });
    let c9_8 = arr4!(j => u19_8[j].sub(c19_8[j]).mul(inv255));
    let c1_8 = arr4!(j => c19_8[j].sub(c9_8[j]));
    let c13_8 = arr4!(j => u513_8[j].sub(c513_8[j]).mul(inv255));
    let c5_8 = arr4!(j => c513_8[j].sub(c13_8[j]));

    let r0 = fold_z4(c0_8, c8_8);
    let r1 = fold_z4(c1_8, c9_8);
    let r2 = fold_z4(c2_8, c10_8);
    let r3 = fold_z4(c3_8, c11_8);
    let r4 = fold_z4(c4_8, c12_8);
    let r5 = fold_z4(c5_8, c13_8);
    let r6 = fold_z4(c6_8, c14_8);
    let r7 = c7_8;

    arr32!(k => match k & 7 {
        0 => r0[k >> 3],
        1 => r1[k >> 3],
        2 => r2[k >> 3],
        3 => r3[k >> 3],
        4 => r4[k >> 3],
        5 => r5[k >> 3],
        6 => r6[k >> 3],
        _ => r7[k >> 3],
    })
}

/// Transpose `(fe[m], fo[m])` into `(Ae[m], Ao[m])` and `(Be[m], Bo[m])` and multiply via
/// `cyc_toom8_32_x8`, returning `(Pe[m], Po[m])` directly in lockstep `(U, V)` layout.
#[inline(always)]
fn transpose_mul_ab(se: [L; 32], so: [L; 32]) -> [L; 32] {
    let aa = arr32!(c => L::lo_pair(se[c], so[c]));
    let bb = arr32!(c => L::hi_pair(se[c], so[c]));
    cyc_toom8_32_x8(aa, bb)
}

/// Pointwise layer: runs all 32 parallel `(even, odd)` 2-slot products directly into
/// lockstep `(U, V)` layout for `dit32_inv_uv` (zero post-pointwise interleaving shuffles).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn pw_32_to_uv(fe: [[L; 32]; 32], fo: [[L; 32]; 32]) -> [[L; 32]; 32] {
    arr32!(m => transpose_mul_ab(fe[m], fo[m]))
}

/// Final h = 32 butterfly + fold `(F_j + y * F_{j+32}) >> 9` for adjacent digit pair `(J0, J0+1)`.
/// Uses only 1 `neg` (`uv1[0].neg()`), 64 `lo_pair`/`hi_pair` shuffles, and ZERO fold shuffles!
#[inline(always)]
fn final_pair_fold<const J0: usize>(uv0: [L; 32], uv1: [L; 32]) -> [L; 32] {
    let neg_v1_0 = uv1[0].neg();
    let up = arr32!(c => L::lo_pair(uv0[c], uv1[c]));
    let vp = arr32!(c => {
        if c == 31 - J0 {
            // lane 0: +V[J0][31], lane 1: -V[J0+1][0]
            L::hi_pair(uv0[31], neg_v1_0)
        } else {
            L::hi_pair(uv0[(c + J0) & 31], uv1[(c + J0 + 1) & 31])
        }
    });
    let fj = arr32!(c => if c <= 31 - J0 { up[c].add(vp[c]) } else { up[c].sub(vp[c]) });
    let fj32 = arr32!(c => if c <= 31 - J0 { up[c].sub(vp[c]) } else { up[c].add(vp[c]) });
    arr32!(c => if c == 0 { fj[0].sub(fj32[31]).shr::<9>() } else { fj[c].add(fj32[c - 1]).shr::<9>() })
}

/// Complete zero-scratch negacyclic-1024 multiplication in a single register-resident function.
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn compute_all(a: &[u32; 1024], b: &[u32; 1024], op: *mut u32) {
    let dab = load_all_ab(a.as_ptr(), b.as_ptr());
    let fe = fwd_dif32_even_ab(dab);
    let fo = fwd_dif32_odd_ab(dab);
    let uv = dit32_inv_uv(pw_32_to_uv(fe, fo));

    macro_rules! emit_quad {
        ($q:expr) => {{
            let r01 = final_pair_fold::<{ 4 * $q + 0 }>(uv[4 * $q + 0], uv[4 * $q + 1]);
            let r23 = final_pair_fold::<{ 4 * $q + 2 }>(uv[4 * $q + 2], uv[4 * $q + 3]);
            for32!(c => {
                U4::store_u32x4(op.add(32 * c + 4 * $q), L::pack_u32x4(r01[c], r23[c]));
            });
        }};
    }
    emit_quad!(0);
    emit_quad!(1);
    emit_quad!(2);
    emit_quad!(3);
    emit_quad!(4);
    emit_quad!(5);
    emit_quad!(6);
    emit_quad!(7);
}

pub fn poly_mul_nuss(a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024] {
    let mut out = MaybeUninit::<[u32; 1024]>::uninit();
    unsafe {
        compute_all(a, b, out.as_mut_ptr() as *mut u32);
        out.assume_init()
    }
}
