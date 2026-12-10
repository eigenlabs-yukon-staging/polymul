//! Exact 2-adic Nussbaumer convolution in (Z/2^64Z)[X]/(X^1024 + 1) using
//! a zero-scratch single-function register-resident Half-DIF schedule, scale-8
//! 15-point Cyclotomic-Toom-8 over (Z/2^64Z)[z]/(z^4 + 1), and recursive
//! even-odd negacyclic Karatsuba.
//!
//! Algebraic structure:
//!   1. Half-DIF 64-point 2-adic Nussbaumer over T = (Z/2^64Z)[y]/(y^32 + 1):
//!      Decompose A(X) = sum_{j=0}^{31} a_j(y) X^j, B(X) = sum_{j=0}^{31} b_j(y) X^j.
//!      Splitting the 64-point cyclic DFT over T (root y, y^32 = -1) into its 32 even
//!      frequencies (k = 2m) and 32 odd frequencies (k = 2m+1) produces two independent
//!      32-point DFTs with primitive 32nd root w = y^2 (all twiddles are EVEN powers of y,
//!      so every butterfly in all four 32-point forward DFTs and both 32-point inverse
//!      DFTs is a zero-shuffle register-renaming rotation in `(2i, 2i+1)` layout):
//!        - Even half:  A_{2m}   = DFT_32(a_0, ..., a_{31})[m],
//!                      B_{2m}   = DFT_32(b_0, ..., b_{31})[m],
//!                      U        = IDFT_32(8 * A_{2m} * B_{2m}).
//!        - Odd half:   A_{2m+1} = DFT_32(a_0, y a_1, ..., y^{31} a_{31})[m],
//!                      B_{2m+1} = DFT_32(b_0, y b_1, ..., y^{31} b_{31})[m],
//!                      V        = IDFT_32(8 * A_{2m+1} * B_{2m+1}).
//!        - Combine:    F_j = U_j + y^{-j} V_j, F_{j+32} = U_j - y^{-j} V_j,
//!                      C_j = (F_j + y F_{j+32}) >> 9 (mod 2^32).
//!   2. Pointwise product in T via scale-8 15-point Cyclotomic-Toom-8 over
//!      S4 = (Z/2^64Z)[z]/(z^4 + 1) (with z = y^8, w = z, i = z^2):
//!      Evaluating at {0, inf, ±1, ±i, ±w, ±iw, ±2, ±2i, 2w} reduces each 2-slot
//!      negacyclic-32 product to 15 parallel `neg_mul4` products (each 12 muls + 16 adds
//!      = 52 ops) plus 5 multiplies by 255^{-1} mod 2^64, returning `8 * (a*b)` exact
//!      mod 2^58 (6-bit loss). Combined with the factor 64 from IDFT_64, shifting right
//!      by 9 (`>> 9`) recovers C exact mod 2^49 (17 bits of headroom above 2^32).
//!   3. Zero-scratch single-function schedule (`compute_all`):
//!      Loads `a` and `b` once (`256 + 256 = 512` v128 loads), computes both even and odd
//!      32-point Half-DIF halves (including 32 x `cyc_toom8_32_x8`), final h = 32 butterfly,
//!      fold, and `>> 9` entirely in wasm `v128` locals with zero intermediate scratch
//!      buffers and zero heap allocation, then writes `out` directly (`256` v128 stores).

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

macro_rules! arr16 {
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

macro_rules! for16 {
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
    }};
}

/// Forward DIF butterfly `(u + v, y^E * (u - v))` on 16-element adjacent-coeff `(2i, 2i+1)`
/// vectors, with `E` EVEN (`0 <= E < 32`). Zero shuffles, zero negations.
#[inline(always)]
fn dif_bfly_even<const E: usize>(u: [L; 16], v: [L; 16]) -> ([L; 16], [L; 16]) {
    let hi = arr16!(i => u[i].add(v[i]));
    let lo = arr16!(i => {
        let h = E / 2;
        if i < h {
            let src = i + 16 - h;
            v[src].sub(u[src])
        } else {
            let src = i - h;
            u[src].sub(v[src])
        }
    });
    (hi, lo)
}

/// Forward DIF stage-1 butterfly for the odd half: `u` is already pre-twisted by `y^j`,
/// while `v` still needs even rotation `y^{2 * H_IN}` (with `8 <= H_IN < 16`, representing
/// `y^{j_even + 16}`). Produces `(u + y^{2*H_IN} v, y^{E_OUT} * (u - y^{2*H_IN} v))`.
#[inline(always)]
fn dif_bfly_odd_h16<const E_OUT: usize, const H_IN: usize>(
    u: [L; 16],
    v: [L; 16],
) -> ([L; 16], [L; 16]) {
    let hi = arr16!(i => {
        let vs = v[(i + 16 - H_IN) & 15];
        if i < H_IN { u[i].sub(vs) } else { u[i].add(vs) }
    });
    let lo = arr16!(i => {
        let h = E_OUT / 2;
        if i < h {
            let src = i + 16 - h;
            let vs = v[(src + 16 - H_IN) & 15];
            if src < H_IN { u[src].add(vs).neg() } else { vs.sub(u[src]) }
        } else {
            let src = i - h;
            let vs = v[(src + 16 - H_IN) & 15];
            if src < H_IN { u[src].add(vs) } else { u[src].sub(vs) }
        }
    });
    (hi, lo)
}

/// Even rotation `y^{2 * H} * x` on 16-element `(2i, 2i+1)` vectors (`0 <= H < 8`).
#[inline(always)]
fn rot_even_16<const H: usize>(x: [L; 16]) -> [L; 16] {
    arr16!(i => {
        let xs = x[(i + 16 - H) & 15];
        if i < H { xs.neg() } else { xs }
    })
}

/// Inverse DIT butterfly `(a + y^{-E} b, a - y^{-E} b)` on 16-element `(2i, 2i+1)` vectors,
/// with `E` EVEN (`0 <= E < 32`). Zero shuffles, zero negations.
#[inline(always)]
fn inv_bfly_even<const E: usize>(a: [L; 16], b: [L; 16]) -> ([L; 16], [L; 16]) {
    let hi = arr16!(i => {
        let h = E / 2;
        if i < 16 - h { a[i].add(b[(i + h) & 15]) } else { a[i].sub(b[(i + h) & 15]) }
    });
    let lo = arr16!(i => {
        let h = E / 2;
        if i < 16 - h { a[i].sub(b[(i + h) & 15]) } else { a[i].add(b[(i + h) & 15]) }
    });
    (hi, lo)
}

/// Inverse DIT butterfly `(a + y^{-E} b, a - y^{-E} b)` on 16-element `(2i, 2i+1)` vectors,
/// with `E` ODD (`1 <= E < 32`).
#[inline(always)]
fn inv_bfly_odd<const E: usize>(a: [L; 16], b: [L; 16]) -> ([L; 16], [L; 16]) {
    let nb0 = b[0].neg();
    let t = arr16!(i => {
        let k = E / 2;
        let bound = 15 - k;
        if i == bound {
            L::shift1(b[15], nb0)
        } else {
            L::shift1(b[(i + k) & 15], b[(i + k + 1) & 15])
        }
    });
    let hi = arr16!(i => {
        let k = E / 2;
        if i <= 15 - k { a[i].add(t[i]) } else { a[i].sub(t[i]) }
    });
    let lo = arr16!(i => {
        let k = E / 2;
        if i <= 15 - k { a[i].sub(t[i]) } else { a[i].add(t[i]) }
    });
    (hi, lo)
}

/// Load 4 consecutive digit slots `4Q..4Q+3` in `(2k, 2k+1)` layout for the even half.
#[inline(always)]
unsafe fn load_quad_even<const Q: usize>(ap: *const u32) -> ([L; 16], [L; 16], [L; 16], [L; 16]) {
    let rows = arr16!(k => {
        let r0 = U4::load_u32x4(ap.add(32 * (2 * k) + 4 * Q));
        let r1 = U4::load_u32x4(ap.add(32 * (2 * k + 1) + 4 * Q));
        U4::unpack_ab4(r0, r1)
    });
    (
        arr16!(k => rows[k][0]),
        arr16!(k => rows[k][1]),
        arr16!(k => rows[k][2]),
        arr16!(k => rows[k][3]),
    )
}

/// Multiply 16-element `(2i, 2i+1)` slot by `y` mod (y^32 + 1):
/// `y * x = (-x[31], x[0]), (x[1], x[2]), ..., (x[29], x[30])`.
#[inline(always)]
fn shift1_y(x: [L; 16]) -> [L; 16] {
    let n15 = x[15].neg();
    arr16!(i => if i == 0 { L::shift1(n15, x[0]) } else { L::shift1(x[i - 1], x[i]) })
}

/// Load all 32 digit slots in `(2k, 2k+1)` layout in a single pass (`256` loads + `768` unpack).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn load_all_32(ap: *const u32) -> [[L; 16]; 32] {
    let (s0, s1, s2, s3) = load_quad_even::<0>(ap);
    let (s4, s5, s6, s7) = load_quad_even::<1>(ap);
    let (s8, s9, s10, s11) = load_quad_even::<2>(ap);
    let (s12, s13, s14, s15) = load_quad_even::<3>(ap);
    let (s16, s17, s18, s19) = load_quad_even::<4>(ap);
    let (s20, s21, s22, s23) = load_quad_even::<5>(ap);
    let (s24, s25, s26, s27) = load_quad_even::<6>(ap);
    let (s28, s29, s30, s31) = load_quad_even::<7>(ap);
    [
        s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15,
        s16, s17, s18, s19, s20, s21, s22, s23, s24, s25, s26, s27, s28, s29, s30, s31,
    ]
}

/// Stages h = 8, 4, 2, 1 of the 32-point forward DIF DFT (after stage h = 16).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn dif32_tail(mut a: [[L; 16]; 32]) -> [[L; 16]; 32] {
    // Stage h = 8 (step_y = 4): pairs (base+j, base+j+8), E = 4*j
    macro_rules! stage8 {
        ($base:expr) => {{
            let (t0, t8) = dif_bfly_even::<0>(a[$base + 0], a[$base + 8]);
            let (t1, t9) = dif_bfly_even::<4>(a[$base + 1], a[$base + 9]);
            let (t2, t10) = dif_bfly_even::<8>(a[$base + 2], a[$base + 10]);
            let (t3, t11) = dif_bfly_even::<12>(a[$base + 3], a[$base + 11]);
            let (t4, t12) = dif_bfly_even::<16>(a[$base + 4], a[$base + 12]);
            let (t5, t13) = dif_bfly_even::<20>(a[$base + 5], a[$base + 13]);
            let (t6, t14) = dif_bfly_even::<24>(a[$base + 6], a[$base + 14]);
            let (t7, t15) = dif_bfly_even::<28>(a[$base + 7], a[$base + 15]);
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

    // Stage h = 4 (step_y = 8): pairs (base+j, base+j+4), E = 8*j
    macro_rules! stage4 {
        ($base:expr) => {{
            let (t0, t4) = dif_bfly_even::<0>(a[$base + 0], a[$base + 4]);
            let (t1, t5) = dif_bfly_even::<8>(a[$base + 1], a[$base + 5]);
            let (t2, t6) = dif_bfly_even::<16>(a[$base + 2], a[$base + 6]);
            let (t3, t7) = dif_bfly_even::<24>(a[$base + 3], a[$base + 7]);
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

    // Stage h = 2 (step_y = 16): E = 0, 16
    macro_rules! stage2 {
        ($base:expr) => {{
            let (t0, t2) = dif_bfly_even::<0>(a[$base + 0], a[$base + 2]);
            let (t1, t3) = dif_bfly_even::<16>(a[$base + 1], a[$base + 3]);
            a[$base + 0] = t0; a[$base + 2] = t2;
            a[$base + 1] = t1; a[$base + 3] = t3;
        }};
    }
    stage2!(0);  stage2!(4);  stage2!(8);  stage2!(12);
    stage2!(16); stage2!(20); stage2!(24); stage2!(28);

    // Stage h = 1 (E = 0)
    macro_rules! stage1 {
        ($base:expr) => {{
            let (t0, t1) = dif_bfly_even::<0>(a[$base], a[$base + 1]);
            a[$base] = t0; a[$base + 1] = t1;
        }};
    }
    stage1!(0);  stage1!(2);  stage1!(4);  stage1!(6);
    stage1!(8);  stage1!(10); stage1!(12); stage1!(14);
    stage1!(16); stage1!(18); stage1!(20); stage1!(22);
    stage1!(24); stage1!(26); stage1!(28); stage1!(30);

    a
}

/// Complete 32-point forward DIF DFT for the even half from pre-loaded slots `s`.
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn fwd_dif32_even_from_raw(s: [[L; 16]; 32]) -> [[L; 16]; 32] {
    // Stage h = 16 (step_y = 2): E = 2*j
    let (a0, a16) = dif_bfly_even::<0>(s[0], s[16]);
    let (a1, a17) = dif_bfly_even::<2>(s[1], s[17]);
    let (a2, a18) = dif_bfly_even::<4>(s[2], s[18]);
    let (a3, a19) = dif_bfly_even::<6>(s[3], s[19]);
    let (a4, a20) = dif_bfly_even::<8>(s[4], s[20]);
    let (a5, a21) = dif_bfly_even::<10>(s[5], s[21]);
    let (a6, a22) = dif_bfly_even::<12>(s[6], s[22]);
    let (a7, a23) = dif_bfly_even::<14>(s[7], s[23]);
    let (a8, a24) = dif_bfly_even::<16>(s[8], s[24]);
    let (a9, a25) = dif_bfly_even::<18>(s[9], s[25]);
    let (a10, a26) = dif_bfly_even::<20>(s[10], s[26]);
    let (a11, a27) = dif_bfly_even::<22>(s[11], s[27]);
    let (a12, a28) = dif_bfly_even::<24>(s[12], s[28]);
    let (a13, a29) = dif_bfly_even::<26>(s[13], s[29]);
    let (a14, a30) = dif_bfly_even::<28>(s[14], s[30]);
    let (a15, a31) = dif_bfly_even::<30>(s[15], s[31]);

    dif32_tail([
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15,
        a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31,
    ])
}

/// Complete 32-point forward DIF DFT for the odd half from pre-loaded slots `s`
/// (applying `y` to the 16 odd slots and fusing even rotations into stage h = 16).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn fwd_dif32_odd_from_raw(s: [[L; 16]; 32]) -> [[L; 16]; 32] {
    let (a0, a16) = dif_bfly_odd_h16::<0, 8>(s[0], s[16]);
    let (a1, a17) = dif_bfly_odd_h16::<2, 8>(shift1_y(s[1]), shift1_y(s[17]));
    let (a2, a18) = dif_bfly_odd_h16::<4, 9>(rot_even_16::<1>(s[2]), s[18]);
    let (a3, a19) = dif_bfly_odd_h16::<6, 9>(rot_even_16::<1>(shift1_y(s[3])), shift1_y(s[19]));
    let (a4, a20) = dif_bfly_odd_h16::<8, 10>(rot_even_16::<2>(s[4]), s[20]);
    let (a5, a21) = dif_bfly_odd_h16::<10, 10>(rot_even_16::<2>(shift1_y(s[5])), shift1_y(s[21]));
    let (a6, a22) = dif_bfly_odd_h16::<12, 11>(rot_even_16::<3>(s[6]), s[22]);
    let (a7, a23) = dif_bfly_odd_h16::<14, 11>(rot_even_16::<3>(shift1_y(s[7])), shift1_y(s[23]));
    let (a8, a24) = dif_bfly_odd_h16::<16, 12>(rot_even_16::<4>(s[8]), s[24]);
    let (a9, a25) = dif_bfly_odd_h16::<18, 12>(rot_even_16::<4>(shift1_y(s[9])), shift1_y(s[25]));
    let (a10, a26) = dif_bfly_odd_h16::<20, 13>(rot_even_16::<5>(s[10]), s[26]);
    let (a11, a27) = dif_bfly_odd_h16::<22, 13>(rot_even_16::<5>(shift1_y(s[11])), shift1_y(s[27]));
    let (a12, a28) = dif_bfly_odd_h16::<24, 14>(rot_even_16::<6>(s[12]), s[28]);
    let (a13, a29) = dif_bfly_odd_h16::<26, 14>(rot_even_16::<6>(shift1_y(s[13])), shift1_y(s[29]));
    let (a14, a30) = dif_bfly_odd_h16::<28, 15>(rot_even_16::<7>(s[14]), s[30]);
    let (a15, a31) = dif_bfly_odd_h16::<30, 15>(rot_even_16::<7>(shift1_y(s[15])), shift1_y(s[31]));

    dif32_tail([
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15,
        a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31,
    ])
}

/// Complete 32-point inverse DIT DFT over y^32 + 1 (w^{-1} = y^{-2}, bitrev5 -> natural).
/// All twiddles are EVEN powers of y (zero shuffles, zero negations).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn dit32_inv(mut a: [[L; 16]; 32]) -> [[L; 16]; 32] {
    // Stage h = 1 (E = 0)
    macro_rules! stage1 {
        ($base:expr) => {{
            let (t0, t1) = inv_bfly_even::<0>(a[$base], a[$base + 1]);
            a[$base] = t0; a[$base + 1] = t1;
        }};
    }
    stage1!(0);  stage1!(2);  stage1!(4);  stage1!(6);
    stage1!(8);  stage1!(10); stage1!(12); stage1!(14);
    stage1!(16); stage1!(18); stage1!(20); stage1!(22);
    stage1!(24); stage1!(26); stage1!(28); stage1!(30);

    // Stage h = 2 (E = 0, 16)
    macro_rules! stage2 {
        ($base:expr) => {{
            let (t0, t2) = inv_bfly_even::<0>(a[$base + 0], a[$base + 2]);
            let (t1, t3) = inv_bfly_even::<16>(a[$base + 1], a[$base + 3]);
            a[$base + 0] = t0; a[$base + 2] = t2;
            a[$base + 1] = t1; a[$base + 3] = t3;
        }};
    }
    stage2!(0);  stage2!(4);  stage2!(8);  stage2!(12);
    stage2!(16); stage2!(20); stage2!(24); stage2!(28);

    // Stage h = 4 (E = 0, 8, 16, 24)
    macro_rules! stage4 {
        ($base:expr) => {{
            let (t0, t4) = inv_bfly_even::<0>(a[$base + 0], a[$base + 4]);
            let (t1, t5) = inv_bfly_even::<8>(a[$base + 1], a[$base + 5]);
            let (t2, t6) = inv_bfly_even::<16>(a[$base + 2], a[$base + 6]);
            let (t3, t7) = inv_bfly_even::<24>(a[$base + 3], a[$base + 7]);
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

    // Stage h = 8 (E = 0, 4, ..., 28)
    macro_rules! stage8 {
        ($base:expr) => {{
            let (t0, t8) = inv_bfly_even::<0>(a[$base + 0], a[$base + 8]);
            let (t1, t9) = inv_bfly_even::<4>(a[$base + 1], a[$base + 9]);
            let (t2, t10) = inv_bfly_even::<8>(a[$base + 2], a[$base + 10]);
            let (t3, t11) = inv_bfly_even::<12>(a[$base + 3], a[$base + 11]);
            let (t4, t12) = inv_bfly_even::<16>(a[$base + 4], a[$base + 12]);
            let (t5, t13) = inv_bfly_even::<20>(a[$base + 5], a[$base + 13]);
            let (t6, t14) = inv_bfly_even::<24>(a[$base + 6], a[$base + 14]);
            let (t7, t15) = inv_bfly_even::<28>(a[$base + 7], a[$base + 15]);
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

    // Stage h = 16 (E = 0, 2, ..., 30)
    let (r0, r16) = inv_bfly_even::<0>(a[0], a[16]);
    let (r1, r17) = inv_bfly_even::<2>(a[1], a[17]);
    let (r2, r18) = inv_bfly_even::<4>(a[2], a[18]);
    let (r3, r19) = inv_bfly_even::<6>(a[3], a[19]);
    let (r4, r20) = inv_bfly_even::<8>(a[4], a[20]);
    let (r5, r21) = inv_bfly_even::<10>(a[5], a[21]);
    let (r6, r22) = inv_bfly_even::<12>(a[6], a[22]);
    let (r7, r23) = inv_bfly_even::<14>(a[7], a[23]);
    let (r8, r24) = inv_bfly_even::<16>(a[8], a[24]);
    let (r9, r25) = inv_bfly_even::<18>(a[9], a[25]);
    let (r10, r26) = inv_bfly_even::<20>(a[10], a[26]);
    let (r11, r27) = inv_bfly_even::<22>(a[11], a[27]);
    let (r12, r28) = inv_bfly_even::<24>(a[12], a[28]);
    let (r13, r29) = inv_bfly_even::<26>(a[13], a[29]);
    let (r14, r30) = inv_bfly_even::<28>(a[14], a[30]);
    let (r15, r31) = inv_bfly_even::<30>(a[15], a[31]);

    [
        r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
        r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30, r31,
    ]
}

/// Negacyclic product mod (y^2 + 1): 4 muls + 2 adds = 14 weighted ops (2 slots in parallel).
#[inline(always)]
fn neg_mul2(a: [L; 2], b: [L; 2]) -> [L; 2] {
    [
        a[0].mul(b[0]).sub(a[1].mul(b[1])),
        a[0].mul(b[1]).add(a[1].mul(b[0])),
    ]
}

/// Recursive even-odd negacyclic Karatsuba mod (y^4 + 1): 12 muls + 16 adds = 52 ops.
#[inline(always)]
fn neg_mul4(a: [L; 4], b: [L; 4]) -> [L; 4] {
    let ae = [a[0], a[2]];
    let ao = [a[1], a[3]];
    let be = [b[0], b[2]];
    let bo = [b[1], b[3]];
    let sa = [ae[0].add(ao[0]), ae[1].add(ao[1])];
    let sb = [be[0].add(bo[0]), be[1].add(bo[1])];
    let p0 = neg_mul2(ae, be);
    let p1 = neg_mul2(ao, bo);
    let p2 = neg_mul2(sa, sb);
    [
        p0[0].sub(p1[1]),
        p2[0].sub(p0[0]).sub(p1[0]),
        p0[1].add(p1[0]),
        p2[1].sub(p0[1]).sub(p1[1]),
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

    // 1. Radius-1 8-point DFT at {1, -1, i, -i, w, -w, iw, -iw}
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

    // 2. Radius-2 points {2, -2, 2i, -2i} and {2w}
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
/// returns `8 * (a(y) * b(y) mod (y^32 + 1))` exact mod 2^58 for 2 parallel slots.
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

    // Class 0 (scale 8)
    let c08_8 = arr4!(j => a0[j].add(bw0[j]));
    let c412_8 = arr4!(j => a0[j].sub(bw0[j]));
    let c8_8 = arr4!(j => c08_8[j].sub(c0_8[j]));
    let r0_8 = arr4!(j => r0_4[j].shl::<1>());
    let e0_8 = arr4!(j => c0_8[j].add(c8_8[j].shl::<8>()));
    let o0_128 = arr4!(j => r0_8[j].sub(e0_8[j]));
    let t0_8 = arr4!(j => o0_128[j].shr::<4>());
    let c12_8 = arr4!(j => t0_8[j].sub(c412_8[j]).mul(inv255));
    let c4_8 = arr4!(j => c412_8[j].sub(c12_8[j]));
    let k0_8 = arr4!(j => e0_8[j].sub(o0_128[j]));

    // Class 2 (scale 8)
    let c210_8 = arr4!(j => if j < 2 { a2[j].add(bw2[j + 2]) } else { a2[j].sub(bw2[j - 2]) });
    let c614_8 = arr4!(j => if j < 2 { a2[j].sub(bw2[j + 2]) } else { a2[j].add(bw2[j - 2]) });
    let c6_8 = arr4!(j => c614_8[j].sub(c14_8[j]));
    let r2_8 = arr4!(j => r2_16[j].shr::<1>());
    let o2_128 = arr4!(j => c6_8[j].shl::<4>().add(v14[j].shl::<15>()));
    let t2_8 = arr4!(j => r2_8[j].sub(o2_128[j]));
    let c10_8 = arr4!(j => t2_8[j].sub(c210_8[j]).mul(inv255));
    let c2_8 = arr4!(j => c210_8[j].sub(c10_8[j]));
    let k2_8 = arr4!(j => t2_8[j].sub(o2_128[j]));

    // Class 3 (scale 8)
    let c311_8 = arr4!(j => if j == 0 { a3[0].add(bw3[3]) } else { a3[j].sub(bw3[j - 1]) });
    let c7_8 = arr4!(j => if j == 0 { a3[0].sub(bw3[3]) } else { a3[j].add(bw3[j - 1]) });
    let r3_8 = arr4!(j => r3_32[j].shr::<2>());
    let o3_128 = arr4!(j => c7_8[j].shl::<4>());
    let t3_8 = arr4!(j => r3_8[j].sub(o3_128[j]));
    let c11_8 = arr4!(j => t3_8[j].sub(c311_8[j]).mul(inv255));
    let c3_8 = arr4!(j => c311_8[j].sub(c11_8[j]));
    let k3_8 = arr4!(j => t3_8[j].sub(o3_128[j]));

    // Class 1 (scale 8)
    let k2_s = arr4!(j => k2_8[j].shl::<2>());
    let ev2w = arr4!(j => if j < 2 { k0_8[j].sub(k2_s[j + 2]) } else { k0_8[j].add(k2_s[j - 2]) });
    let rem0 = arr4!(j => v_2w[j].shl::<3>().sub(ev2w[j]));
    let k3_s = arr4!(j => k3_8[j].shl::<3>());
    let rem_h = arr4!(j => {
        let r = if j < 3 { rem0[j].add(k3_s[j + 1]) } else { rem0[3].sub(k3_s[0]) };
        r.shr::<1>()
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

/// Convert two `(2i, 2i+1)` slots into one 2-slot `[L; 32]` vector.
#[inline(always)]
fn pack_pair_32(s0: [L; 16], s1: [L; 16]) -> [L; 32] {
    arr32!(c => if c % 2 == 0 { L::lo_pair(s0[c / 2], s1[c / 2]) } else { L::hi_pair(s0[c / 2], s1[c / 2]) })
}

/// Convert one 2-slot `[L; 32]` vector back into two `(2i, 2i+1)` slots.
#[inline(always)]
fn unpack_pair_32(p: [L; 32]) -> ([L; 16], [L; 16]) {
    let lo = arr16!(i => L::lo_pair(p[2 * i], p[2 * i + 1]));
    let hi = arr16!(i => L::hi_pair(p[2 * i], p[2 * i + 1]));
    (lo, hi)
}

/// Helper: run 16 parallel 2-slot `cyc_toom8_32_x8` products on `fa` and `fb`,
/// returning 32 `(2i, 2i+1)` slots ready for `dit32_inv`.
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn pw_16_pairs(fa: [[L; 16]; 32], fb: [[L; 16]; 32]) -> [[L; 16]; 32] {
    macro_rules! mul_pair {
        ($p:expr) => {{
            let aa = pack_pair_32(fa[2 * $p], fa[2 * $p + 1]);
            let bb = pack_pair_32(fb[2 * $p], fb[2 * $p + 1]);
            unpack_pair_32(cyc_toom8_32_x8(aa, bb))
        }};
    }
    let (r0, r1) = mul_pair!(0);
    let (r2, r3) = mul_pair!(1);
    let (r4, r5) = mul_pair!(2);
    let (r6, r7) = mul_pair!(3);
    let (r8, r9) = mul_pair!(4);
    let (r10, r11) = mul_pair!(5);
    let (r12, r13) = mul_pair!(6);
    let (r14, r15) = mul_pair!(7);
    let (r16, r17) = mul_pair!(8);
    let (r18, r19) = mul_pair!(9);
    let (r20, r21) = mul_pair!(10);
    let (r22, r23) = mul_pair!(11);
    let (r24, r25) = mul_pair!(12);
    let (r26, r27) = mul_pair!(13);
    let (r28, r29) = mul_pair!(14);
    let (r30, r31) = mul_pair!(15);
    [
        r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
        r16, r17, r18, r19, r20, r21, r22, r23, r24, r25, r26, r27, r28, r29, r30, r31,
    ]
}

#[inline(always)]
fn fold_slot(fj: [L; 16], fj32: [L; 16]) -> [L; 16] {
    let n15 = fj32[15].neg();
    arr16!(i => {
        if i == 0 {
            fj[0].add(L::shift1(n15, fj32[0])).shr::<9>()
        } else {
            fj[i].add(L::shift1(fj32[i - 1], fj32[i])).shr::<9>()
        }
    })
}

/// Complete zero-scratch negacyclic-1024 multiplication in a single register-resident function:
/// loads `a` and `b` once (`512` v128 loads), computes both even and odd 32-point Half-DIF
/// halves completely in registers, and writes `out` directly (`256` v128 stores).
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn compute_all(a: &[u32; 1024], b: &[u32; 1024], op: *mut u32) {
    let da = load_all_32(a.as_ptr());
    let db = load_all_32(b.as_ptr());

    // Even half: U = IDFT_32(8 * DFT_32(da) * DFT_32(db))
    let u = dit32_inv(pw_16_pairs(
        fwd_dif32_even_from_raw(da),
        fwd_dif32_even_from_raw(db),
    ));

    // Odd half: V = IDFT_32(8 * DFT_32(y^j * da) * DFT_32(y^j * db))
    let v = dit32_inv(pw_16_pairs(
        fwd_dif32_odd_from_raw(da),
        fwd_dif32_odd_from_raw(db),
    ));

    macro_rules! emit_quad {
        ($q:expr) => {{
            let (f0, g0) = inv_bfly_even::<{ 4 * $q + 0 }>(u[4 * $q + 0], v[4 * $q + 0]);
            let (f1, g1) = inv_bfly_odd::<{ 4 * $q + 1 }>(u[4 * $q + 1], v[4 * $q + 1]);
            let (f2, g2) = inv_bfly_even::<{ 4 * $q + 2 }>(u[4 * $q + 2], v[4 * $q + 2]);
            let (f3, g3) = inv_bfly_odd::<{ 4 * $q + 3 }>(u[4 * $q + 3], v[4 * $q + 3]);

            let r0 = fold_slot(f0, g0);
            let r1 = fold_slot(f1, g1);
            let r2 = fold_slot(f2, g2);
            let r3 = fold_slot(f3, g3);

            for16!(i => {
                let (ev, od) = L::pack_u32x4_pair(r0[i], r1[i], r2[i], r3[i]);
                U4::store_u32x4(op.add(32 * (2 * i) + 4 * $q), ev);
                U4::store_u32x4(op.add(32 * (2 * i + 1) + 4 * $q), od);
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
