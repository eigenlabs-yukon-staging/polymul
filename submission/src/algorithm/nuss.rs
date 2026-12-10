//! Exact 2-adic Nussbaumer convolution in (Z/2^64Z)[X]/(X^1024 + 1)
//! using two-lane `i64x2` SIMD, 7-point Cyclotomic-Toom-4 over (Z/2^64Z)[z]/(z^8 + 1),
//! and recursive even-odd negacyclic Karatsuba.
//!
//! Algebraic structure:
//!   1. Top-level 2-adic Nussbaumer (32 x 32):
//!      Write X^1024 + 1 = (X^32)^32 + 1 and set y = X^32, T = (Z/2^64Z)[y]/(y^32 + 1).
//!      A(X) = sum_{j=0}^{31} a_j(y) * X^j with a_j(y) = sum_{i=0}^{31} A[j + 32*i] * y^i in T.
//!      Because y is a primitive 64th root of unity in T (y^32 = -1), the 64-point cyclic
//!      convolution over T is computed by a 64-point radix-2 DIT DFT whose twiddles are
//!      powers of y (pure coefficient rotations with sign wrap, zero multiplications),
//!      followed by 64 pointwise products in T and a 64-point inverse DIT DFT (which
//!      multiplies the exact product by 64 = 2^6).
//!   2. Pointwise product in T = (Z/2^64Z)[y]/(y^32 + 1) via 7-point Cyclotomic-Toom-4:
//!      Write y^32 + 1 = (y^4)^8 + 1 and set z = y^4, S = (Z/2^64Z)[z]/(z^8 + 1).
//!      Decompose a(y) = a_0(z) + a_1(z) y + a_2(z) y^2 + a_3(z) y^3 over S.
//!      In S, i = z^4 satisfies i^2 = -1 and w = z^2 satisfies w^2 = i, so all 7
//!      evaluation points {0, inf, 1, -1, i, -i, w} require zero multiplications and
//!      zero odd-denominator inversions. Evaluating both operands at these 7 points
//!      reduces each negacyclic-32 product from 9 to 7 products in S = (Z/2^64Z)[z]/(z^8+1).
//!      Scale-4 interpolation recovers 4 * (a(y) * b(y) mod (y^32 + 1)) exact mod 2^63
//!      (only one right shift by 1 bit), with zero multiplications and zero negations.
//!      Each of the 7 products in S uses recursive even-odd negacyclic Karatsuba
//!      (8 -> 4 -> 2, 36 `i64x2.mul` + 68 `i64x2` add/sub = 176 weighted ops per 2-slot pair).
//!   3. Exactness mod 2^32:
//!      The 64-point inverse DFT multiplies the scale-4 products by 64, giving 256 * C
//!      exact mod 2^63. Shifting right by 8 (`>> 8`) recovers C exact mod 2^55 (23 bits
//!      of headroom above 2^32), whose low 32 bits equal the exact product in
//!      (Z/2^32Z)[X]/(X^1024 + 1).
//!
//! Three-pass pure-SSA register-resident schedule:
//!   Pass 1 (`gather_pass124`): loads `a` and `b` contiguously as `u32x4`, packs
//!     `(a_k, b_k)` into `i64x2` lanes so both operands share every forward rotation
//!     in lockstep with zero straddles, fuses DIT stages h = 1, 2, 4, and writes
//!     `buf_s` in group-contiguous layout (8 groups x 8 slots x 32 `i64x2`).
//!   Pass 2 (`process_group`, called for w = 0..8, g = rev3(w)): loads one group of
//!     8 `(A, B)` slots, computes forward stages h = 8, 16, 32 in registers, transposes
//!     4 pairs of slots into `(A_lo, A_hi)` / `(B_lo, B_hi)` `i64x2` vectors, computes
//!     4 parallel 2-slot scale-4 negacyclic-32 products via 7-point Cyclotomic-Toom-4,
//!     fuses inverse stages h = 1, 2, 4 in registers, and writes `buf_inv` in
//!     adjacent-coeff `(2i, 2i+1)` layout. Completely eliminates `da`/`db` buffers.
//!   Pass 3 (`inv_pass81632_final`): processes 4 adjacent groups at a time, computes
//!     inverse stages h = 8, 16, 32, folds `F[j] + y * F[j+32]`, shifts right by 8,
//!     and packs 4 adjacent `u32` outputs per `v128` store.

use core::mem::MaybeUninit;
use super::{L, U4};

pub struct Nuss {
    buf_s: Box<[L; 2048]>,
    buf_inv: Box<[L; 1024]>,
}

impl Nuss {
    pub fn new() -> Self {
        let buf_s = vec![L::zero(); 2048].into_boxed_slice().try_into().ok().unwrap();
        let buf_inv = vec![L::zero(); 1024].into_boxed_slice().try_into().ok().unwrap();
        Nuss { buf_s, buf_inv }
    }
}

macro_rules! arr8 {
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

macro_rules! for4 {
    ($i:ident => $body:block) => {{
        { let $i: usize = 0; $body }
        { let $i: usize = 1; $body }
        { let $i: usize = 2; $body }
        { let $i: usize = 3; $body }
    }};
}

macro_rules! for8 {
    ($i:ident => $body:block) => {{
        { let $i: usize = 0; $body }
        { let $i: usize = 1; $body }
        { let $i: usize = 2; $body }
        { let $i: usize = 3; $body }
        { let $i: usize = 4; $body }
        { let $i: usize = 5; $body }
        { let $i: usize = 6; $body }
        { let $i: usize = 7; $body }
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

/// Forward butterfly `a +/- y^E * b` mod (y^32 + 1) on 32-element arrays of `L`,
/// with `0 <= E < 32` a compile-time constant (pure SSA, zero shuffles, zero negations).
#[inline(always)]
fn fwd_bfly_rot<const E: usize>(a: [L; 32], b: [L; 32]) -> ([L; 32], [L; 32]) {
    let hi = arr32!(c => if c < E { a[c].sub(b[(c + 32 - E) & 31]) } else { a[c].add(b[(c + 32 - E) & 31]) });
    let lo = arr32!(c => if c < E { a[c].add(b[(c + 32 - E) & 31]) } else { a[c].sub(b[(c + 32 - E) & 31]) });
    (hi, lo)
}

/// Inverse butterfly `a +/- y^{-E} * b` mod (y^32 + 1) on 16-element adjacent-coeff
/// `(2i, 2i+1)` arrays of `L`, with `E` EVEN (`0 <= E < 32`).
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

/// Inverse butterfly `a +/- y^{-E} * b` mod (y^32 + 1) on 16-element adjacent-coeff
/// `(2i, 2i+1)` arrays of `L`, with `E` ODD (`1 <= E < 32`).
#[inline(always)]
fn inv_bfly_odd<const E: usize>(a: [L; 16], b: [L; 16]) -> ([L; 16], [L; 16]) {
    let nb0 = b[0].neg();
    let t = arr16!(i => {
        let k = E / 2;
        let bound = 15 - k;
        if i < bound {
            L::shift1(b[(i + k) & 15], b[(i + k + 1) & 15])
        } else if i == bound {
            L::shift1(b[15], nb0)
        } else {
            L::shift1(b[(i + k) & 15], b[(i + k + 1) & 15])
        }
    });
    let hi = arr16!(i => {
        let k = E / 2;
        let bound = 15 - k;
        if i <= bound { a[i].add(t[i]) } else { a[i].sub(t[i]) }
    });
    let lo = arr16!(i => {
        let k = E / 2;
        let bound = 15 - k;
        if i <= bound { a[i].sub(t[i]) } else { a[i].add(t[i]) }
    });
    (hi, lo)
}

/// Dispatch inverse butterfly for compile-time constant `E` (even or odd).
#[inline(always)]
fn inv_bfly<const E: usize>(a: [L; 16], b: [L; 16]) -> ([L; 16], [L; 16]) {
    if E % 2 == 0 {
        inv_bfly_even::<E>(a, b)
    } else {
        inv_bfly_odd::<E>(a, b)
    }
}

/// Helper for Pass 1: transform one 4-digit x 4-row block through h = 1, 2, 4 and store to `buf_s`.
#[inline(always)]
unsafe fn store_h124_block(
    d0: [L; 4],
    d1: [L; 4],
    d2: [L; 4],
    d3: [L; 4],
    sp: *mut L,
    m: usize,
    cb: usize,
) {
    // Stage h = 2 (e = 0 and e = 16).
    let u0 = [d0[0].add(d1[0]), d0[1].add(d1[1]), d0[2].add(d1[2]), d0[3].add(d1[3])];
    let u2 = [d0[0].sub(d1[0]), d0[1].sub(d1[1]), d0[2].sub(d1[2]), d0[3].sub(d1[3])];
    let u1 = [d0[0].sub(d1[2]), d0[1].sub(d1[3]), d0[2].add(d1[0]), d0[3].add(d1[1])];
    let u3 = [d0[0].add(d1[2]), d0[1].add(d1[3]), d0[2].sub(d1[0]), d0[3].sub(d1[1])];

    let u4 = [d2[0].add(d3[0]), d2[1].add(d3[1]), d2[2].add(d3[2]), d2[3].add(d3[3])];
    let u6 = [d2[0].sub(d3[0]), d2[1].sub(d3[1]), d2[2].sub(d3[2]), d2[3].sub(d3[3])];
    let u5 = [d2[0].sub(d3[2]), d2[1].sub(d3[3]), d2[2].add(d3[0]), d2[3].add(d3[1])];
    let u7 = [d2[0].add(d3[2]), d2[1].add(d3[3]), d2[2].sub(d3[0]), d2[3].sub(d3[1])];

    // Stage h = 4 (e = 0, 8, 16, 24).
    let g0 = [u0[0].add(u4[0]), u0[1].add(u4[1]), u0[2].add(u4[2]), u0[3].add(u4[3])];
    let g4 = [u0[0].sub(u4[0]), u0[1].sub(u4[1]), u0[2].sub(u4[2]), u0[3].sub(u4[3])];

    let g1 = [u1[0].sub(u5[3]), u1[1].add(u5[0]), u1[2].add(u5[1]), u1[3].add(u5[2])];
    let g5 = [u1[0].add(u5[3]), u1[1].sub(u5[0]), u1[2].sub(u5[1]), u1[3].sub(u5[2])];

    let g2 = [u2[0].sub(u6[2]), u2[1].sub(u6[3]), u2[2].add(u6[0]), u2[3].add(u6[1])];
    let g6 = [u2[0].add(u6[2]), u2[1].add(u6[3]), u2[2].sub(u6[0]), u2[3].sub(u6[1])];

    let g3 = [u3[0].sub(u7[1]), u3[1].sub(u7[2]), u3[2].sub(u7[3]), u3[3].add(u7[0])];
    let g7 = [u3[0].add(u7[1]), u3[1].add(u7[2]), u3[2].add(u7[3]), u3[3].sub(u7[0])];

    let base_off = m * 32 + cb;
    macro_rules! st {
        ($g:expr, $v:ident) => {
            *sp.add($g * 256 + base_off + 0) = $v[0];
            *sp.add($g * 256 + base_off + 8) = $v[1];
            *sp.add($g * 256 + base_off + 16) = $v[2];
            *sp.add($g * 256 + base_off + 24) = $v[3];
        };
    }
    st!(0, g0);
    st!(1, g1);
    st!(2, g2);
    st!(3, g3);
    st!(4, g4);
    st!(5, g5);
    st!(6, g6);
    st!(7, g7);
}

/// Pass 1: gather `a` and `b` into lockstep `(A, B)` `i64x2` vectors and fuse
/// forward DIT stages h = 1 (doubling), h = 2, and h = 4.
/// Fully unrolled so every load/store offset folds into a weight-0 wasm immediate.
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn gather_pass124(a: &[u32; 1024], b: &[u32; 1024], buf_s: &mut [L; 2048]) {
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let sp = buf_s.as_mut_ptr();

    macro_rules! load_ab {
        ($row_off:expr, $blk_off:expr, $half:expr) => {{
            let off = $row_off + $blk_off + $half;
            U4::unpack_ab4(U4::load_u32x4(ap.add(off)), U4::load_u32x4(bp.add(off)))
        }};
    }
    macro_rules! run_half {
        ($half:expr, $m0:expr, $m1:expr, $m2:expr, $m3:expr) => {{
            for8!(cb => {
                let r0 = 32 * cb;
                let r1 = r0 + 256;
                let r2 = r0 + 512;
                let r3 = r0 + 768;

                let b0_0 = load_ab!(r0, 0, $half);
                let b0_1 = load_ab!(r1, 0, $half);
                let b0_2 = load_ab!(r2, 0, $half);
                let b0_3 = load_ab!(r3, 0, $half);

                let b1_0 = load_ab!(r0, 8, $half);
                let b1_1 = load_ab!(r1, 8, $half);
                let b1_2 = load_ab!(r2, 8, $half);
                let b1_3 = load_ab!(r3, 8, $half);

                let b2_0 = load_ab!(r0, 16, $half);
                let b2_1 = load_ab!(r1, 16, $half);
                let b2_2 = load_ab!(r2, 16, $half);
                let b2_3 = load_ab!(r3, 16, $half);

                let b3_0 = load_ab!(r0, 24, $half);
                let b3_1 = load_ab!(r1, 24, $half);
                let b3_2 = load_ab!(r2, 24, $half);
                let b3_3 = load_ab!(r3, 24, $half);

                macro_rules! emit_lane {
                    ($ln:expr, $m:expr) => {
                        store_h124_block(
                            [b0_0[$ln], b0_1[$ln], b0_2[$ln], b0_3[$ln]],
                            [b2_0[$ln], b2_1[$ln], b2_2[$ln], b2_3[$ln]],
                            [b1_0[$ln], b1_1[$ln], b1_2[$ln], b1_3[$ln]],
                            [b3_0[$ln], b3_1[$ln], b3_2[$ln], b3_3[$ln]],
                            sp,
                            $m,
                            cb,
                        );
                    };
                }
                emit_lane!(0, $m0);
                emit_lane!(1, $m1);
                emit_lane!(2, $m2);
                emit_lane!(3, $m3);
            });
        }};
    }

    run_half!(0, 0, 4, 2, 6);
    run_half!(4, 1, 5, 3, 7);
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

/// Recursive even-odd negacyclic Karatsuba mod (z^8 + 1): 36 muls + 68 adds = 176 ops.
#[inline(always)]
fn neg_mul8(a: [L; 8], b: [L; 8]) -> [L; 8] {
    let ae = [a[0], a[2], a[4], a[6]];
    let ao = [a[1], a[3], a[5], a[7]];
    let be = [b[0], b[2], b[4], b[6]];
    let bo = [b[1], b[3], b[5], b[7]];
    let sa = [ae[0].add(ao[0]), ae[1].add(ao[1]), ae[2].add(ao[2]), ae[3].add(ao[3])];
    let sb = [be[0].add(bo[0]), be[1].add(bo[1]), be[2].add(bo[2]), be[3].add(bo[3])];
    let p0 = neg_mul4(ae, be);
    let p1 = neg_mul4(ao, bo);
    let p2 = neg_mul4(sa, sb);
    [
        p0[0].sub(p1[3]),
        p2[0].sub(p0[0]).sub(p1[0]),
        p0[1].add(p1[0]),
        p2[1].sub(p0[1]).sub(p1[1]),
        p0[2].add(p1[1]),
        p2[2].sub(p0[2]).sub(p1[2]),
        p0[3].add(p1[2]),
        p2[3].sub(p0[3]).sub(p1[3]),
    ]
}

/// Evaluate `a(y) = a0(z) + a1(z) y + a2(z) y^2 + a3(z) y^3` over `S = (Z/2^64Z)[z]/(z^8+1)`
/// at the 7 cyclotomic points `{0, inf, 1, -1, i=z^4, -i, w=z^2}`: 88 adds, 0 muls, 0 negs.
#[inline(always)]
fn eval_cyc_toom4(a: [L; 32]) -> ([L; 8], [L; 8], [L; 8], [L; 8], [L; 8], [L; 8], [L; 8]) {
    let a0 = arr8!(j => a[4 * j + 0]);
    let a1 = arr8!(j => a[4 * j + 1]);
    let a2 = arr8!(j => a[4 * j + 2]);
    let a3 = arr8!(j => a[4 * j + 3]);

    let e0 = arr8!(j => a0[j].add(a2[j]));
    let o0 = arr8!(j => a1[j].add(a3[j]));
    let p1 = arr8!(j => e0[j].add(o0[j]));
    let pm1 = arr8!(j => e0[j].sub(o0[j]));

    let e1 = arr8!(j => a0[j].sub(a2[j]));
    let o1 = arr8!(j => a1[j].sub(a3[j]));
    // i * o1 = z^4 * o1 = [-o1[4..8], +o1[0..4]]
    let pi = arr8!(j => if j < 4 { e1[j].sub(o1[j + 4]) } else { e1[j].add(o1[j - 4]) });
    let pmi = arr8!(j => if j < 4 { e1[j].add(o1[j + 4]) } else { e1[j].sub(o1[j - 4]) });

    // p(w) = (a0 + i*a2) + w*(a1 + i*a3), where w = z^2 = [-ow[6..8], +ow[0..6]]
    let ew = arr8!(j => if j < 4 { a0[j].sub(a2[j + 4]) } else { a0[j].add(a2[j - 4]) });
    let ow = arr8!(j => if j < 4 { a1[j].sub(a3[j + 4]) } else { a1[j].add(a3[j - 4]) });
    let pw = arr8!(j => if j < 2 { ew[j].sub(ow[j + 6]) } else { ew[j].add(ow[j - 2]) });

    (a0, a3, p1, pm1, pi, pmi, pw)
}

/// 7-point Cyclotomic-Toom-4 negacyclic-32 product at scale 4:
/// returns `4 * (a(y) * b(y) mod (y^32 + 1))` exact mod 2^63 for 2 parallel slots.
/// Total cost: 252 `i64x2.mul` + 812 `i64x2` add/sub + 32 `i64x2` shifts = 1,600 weighted ops.
#[inline(always)]
fn cyc_toom4_32_x4(a: [L; 32], b: [L; 32]) -> [L; 32] {
    let (a0, a3, ap1, apm1, api, apmi, apw) = eval_cyc_toom4(a);
    let (b0, b3, bp1, bpm1, bpi, bpmi, bpw) = eval_cyc_toom4(b);

    let v0 = neg_mul8(a0, b0);
    let vinf = neg_mul8(a3, b3);
    let v1 = neg_mul8(ap1, bp1);
    let vm1 = neg_mul8(apm1, bpm1);
    let vi = neg_mul8(api, bpi);
    let vmi = neg_mul8(apmi, bpmi);
    let vw = neg_mul8(apw, bpw);

    let c0_4 = arr8!(j => v0[j].shl2());
    let c6_4 = arr8!(j => vinf[j].shl2());
    let vw_4 = arr8!(j => vw[j].shl2());

    // Even part: 4*c4 = (s1 + si) - 4*c0, 4*c2 = (s1 - si) - 4*c6
    let s1 = arr8!(j => v1[j].add(vm1[j]));
    let si = arr8!(j => vi[j].add(vmi[j]));
    let c4_4 = arr8!(j => s1[j].add(si[j]).sub(c0_4[j]));
    let c2_4 = arr8!(j => s1[j].sub(si[j]).sub(c6_4[j]));

    // Odd part: d1 = v1 - vm1, di = -i*(vi - vmi) = [+ti[4..8], -ti[0..4]]
    let d1 = arr8!(j => v1[j].sub(vm1[j]));
    let ti = arr8!(j => vi[j].sub(vmi[j]));
    let c3_4 = arr8!(j => if j < 4 { d1[j].sub(ti[j + 4]) } else { d1[j].add(ti[j - 4]) });
    let s15_4 = arr8!(j => if j < 4 { d1[j].add(ti[j + 4]) } else { d1[j].sub(ti[j - 4]) });

    // Evaluate known even part at w = z^2: evw = (c0 - c4) + i*(c2 - c6)
    let c04 = arr8!(j => c0_4[j].sub(c4_4[j]));
    let c26 = arr8!(j => c2_4[j].sub(c6_4[j]));
    let evw = arr8!(j => if j < 4 { c04[j].sub(c26[j + 4]) } else { c04[j].add(c26[j - 4]) });
    let rem = arr8!(j => vw_4[j].sub(evw[j]));

    // d15_4 = w^{-1}*rem - i*c3_4, where w^{-1}*rem = [+rem[2..8], -rem[0..2]]
    // and i*c3_4 = [-c3_4[4..8], +c3_4[0..4]].
    // For j in 0..6, compute d15_4 directly; for j in 6..8, compute -d15_4 = rem[j-6] + c3_4[j-4]
    // and fold the minus sign into `s15_4 - (-d15_4)` so zero `neg` ops are emitted.
    let c1_4 = arr8!(j => {
        if j < 4 {
            let d15 = rem[j + 2].add(c3_4[j + 4]);
            s15_4[j].add(d15).shr1()
        } else if j < 6 {
            let d15 = rem[j + 2].sub(c3_4[j - 4]);
            s15_4[j].add(d15).shr1()
        } else {
            let neg_d15 = rem[j - 6].add(c3_4[j - 4]);
            s15_4[j].sub(neg_d15).shr1()
        }
    });
    let c5_4 = arr8!(j => s15_4[j].sub(c1_4[j]));

    // Fold mod (y^4 - z): r0 = c0 + z*c4, r1 = c1 + z*c5, r2 = c2 + z*c6, r3 = c3
    let r0 = arr8!(j => if j == 0 { c0_4[0].sub(c4_4[7]) } else { c0_4[j].add(c4_4[j - 1]) });
    let r1 = arr8!(j => if j == 0 { c1_4[0].sub(c5_4[7]) } else { c1_4[j].add(c5_4[j - 1]) });
    let r2 = arr8!(j => if j == 0 { c2_4[0].sub(c6_4[7]) } else { c2_4[j].add(c6_4[j - 1]) });
    let r3 = c3_4;

    arr32!(k => match k & 3 {
        0 => r0[k >> 2],
        1 => r1[k >> 2],
        2 => r2[k >> 2],
        _ => r3[k >> 2],
    })
}

macro_rules! fwd81632_group {
    ($g:expr, $src:expr) => {{
        let x0 = arr32!(c => *$src.add(0 * 32 + c));
        let x1 = arr32!(c => *$src.add(1 * 32 + c));
        let x2 = arr32!(c => *$src.add(2 * 32 + c));
        let x3 = arr32!(c => *$src.add(3 * 32 + c));
        let x4 = arr32!(c => *$src.add(4 * 32 + c));
        let x5 = arr32!(c => *$src.add(5 * 32 + c));
        let x6 = arr32!(c => *$src.add(6 * 32 + c));
        let x7 = arr32!(c => *$src.add(7 * 32 + c));

        // Stage h = 8: e = 4 * G
        let (y0, y1) = fwd_bfly_rot::<{ 4 * $g }>(x0, x1);
        let (y2, y3) = fwd_bfly_rot::<{ 4 * $g }>(x2, x3);
        let (y4, y5) = fwd_bfly_rot::<{ 4 * $g }>(x4, x5);
        let (y6, y7) = fwd_bfly_rot::<{ 4 * $g }>(x6, x7);

        // Stage h = 16: e = 2 * G and 2 * (G + 8)
        let (z0, z2) = fwd_bfly_rot::<{ 2 * $g }>(y0, y2);
        let (z1, z3) = fwd_bfly_rot::<{ 2 * ($g + 8) }>(y1, y3);
        let (z4, z6) = fwd_bfly_rot::<{ 2 * $g }>(y4, y6);
        let (z5, z7) = fwd_bfly_rot::<{ 2 * ($g + 8) }>(y5, y7);

        // Stage h = 32: e = G, G + 8, G + 16, G + 24
        let (f0, f4) = fwd_bfly_rot::<{ $g }>(z0, z4);
        let (f1, f5) = fwd_bfly_rot::<{ $g + 8 }>(z1, z5);
        let (f2, f6) = fwd_bfly_rot::<{ $g + 16 }>(z2, z6);
        let (f3, f7) = fwd_bfly_rot::<{ $g + 24 }>(z3, z7);

        [f0, f1, f2, f3, f4, f5, f6, f7]
    }};
}

#[inline(always)]
fn transpose_and_mul32(s_lo: [L; 32], s_hi: [L; 32]) -> [L; 32] {
    let aa = arr32!(c => L::lo_pair(s_lo[c], s_hi[c]));
    let bb = arr32!(c => L::hi_pair(s_lo[c], s_hi[c]));
    cyc_toom4_32_x4(aa, bb)
}

#[inline(always)]
fn unpack_slot_pair(v: [L; 32]) -> ([L; 16], [L; 16]) {
    let lo = arr16!(i => L::lo_pair(v[2 * i], v[2 * i + 1]));
    let hi = arr16!(i => L::hi_pair(v[2 * i], v[2 * i + 1]));
    (lo, hi)
}

/// Pass 2 (fused forward h = 8, 16, 32 + pointwise 2-slot cyc_toom4_32_x4 + inverse h = 1, 2, 4)
/// for group `(w, g)` with `g = rev3(w)`, writing 8 adjacent-coeff slots to `buf_inv`.
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn process_group(buf_s: &[L; 2048], buf_inv: &mut [L; 1024], w: usize, g: usize) {
    let src = buf_s.as_ptr().add(g * 256);
    let f = match g {
        0 => fwd81632_group!(0, src),
        1 => fwd81632_group!(1, src),
        2 => fwd81632_group!(2, src),
        3 => fwd81632_group!(3, src),
        4 => fwd81632_group!(4, src),
        5 => fwd81632_group!(5, src),
        6 => fwd81632_group!(6, src),
        _ => fwd81632_group!(7, src),
    };

    // Pair (inv_in[u], inv_in[u+4]) in the two `i64x2` lanes:
    let p0 = transpose_and_mul32(f[0], f[1]);
    let p1 = transpose_and_mul32(f[4], f[5]);
    let p2 = transpose_and_mul32(f[2], f[3]);
    let p3 = transpose_and_mul32(f[6], f[7]);

    // Inverse stage h = 1 (e = 0).
    let u0 = arr32!(c => p0[c].add(p1[c]));
    let u1 = arr32!(c => p0[c].sub(p1[c]));
    let u2 = arr32!(c => p2[c].add(p3[c]));
    let u3 = arr32!(c => p2[c].sub(p3[c]));

    // Inverse stage h = 2 (e = 0 for even, e = -16 for odd).
    let v0 = arr32!(c => u0[c].add(u2[c]));
    let v2 = arr32!(c => u0[c].sub(u2[c]));
    let v1 = arr32!(c => if c < 16 { u1[c].add(u3[(c + 16) & 31]) } else { u1[c].sub(u3[(c + 16) & 31]) });
    let v3 = arr32!(c => if c < 16 { u1[c].sub(u3[(c + 16) & 31]) } else { u1[c].add(u3[(c + 16) & 31]) });

    // Unpack (slot_k[c], slot_{k+4}[c]) -> adjacent-coeff (2i, 2i+1) layout and run inverse h = 4.
    let (l0, h0) = unpack_slot_pair(v0);
    let (l1, h1) = unpack_slot_pair(v1);
    let (l2, h2) = unpack_slot_pair(v2);
    let (l3, h3) = unpack_slot_pair(v3);

    let (o0, o4) = inv_bfly_even::<0>(l0, h0);
    let (o1, o5) = inv_bfly_even::<8>(l1, h1);
    let (o2, o6) = inv_bfly_even::<16>(l2, h2);
    let (o3, o7) = inv_bfly_even::<24>(l3, h3);

    let dst = buf_inv.as_mut_ptr().add(w * 16);
    macro_rules! store_slot {
        ($g_out:expr, $arr:ident) => {
            let p = dst.add($g_out * 128);
            for16!(i => { *p.add(i) = $arr[i]; });
        };
    }
    store_slot!(0, o0);
    store_slot!(1, o1);
    store_slot!(2, o2);
    store_slot!(3, o3);
    store_slot!(4, o4);
    store_slot!(5, o5);
    store_slot!(6, o6);
    store_slot!(7, o7);
}

#[inline(always)]
fn fold_slot(fj: [L; 16], fj32: [L; 16]) -> [L; 16] {
    let n15 = fj32[15].neg();
    arr16!(i => {
        if i == 0 {
            fj[0].add(L::shift1(n15, fj32[0])).shr8()
        } else {
            fj[i].add(L::shift1(fj32[i - 1], fj32[i])).shr8()
        }
    })
}

macro_rules! inv_group {
    ($g:expr, $src:expr) => {{
        let x0 = arr16!(i => *$src.add(0 * 16 + i));
        let x1 = arr16!(i => *$src.add(1 * 16 + i));
        let x2 = arr16!(i => *$src.add(2 * 16 + i));
        let x3 = arr16!(i => *$src.add(3 * 16 + i));
        let x4 = arr16!(i => *$src.add(4 * 16 + i));
        let x5 = arr16!(i => *$src.add(5 * 16 + i));
        let x6 = arr16!(i => *$src.add(6 * 16 + i));
        let x7 = arr16!(i => *$src.add(7 * 16 + i));

        // Stage h = 8: e = 4 * G (even)
        let (y0, y1) = inv_bfly_even::<{ 4 * $g }>(x0, x1);
        let (y2, y3) = inv_bfly_even::<{ 4 * $g }>(x2, x3);
        let (y4, y5) = inv_bfly_even::<{ 4 * $g }>(x4, x5);
        let (y6, y7) = inv_bfly_even::<{ 4 * $g }>(x6, x7);

        // Stage h = 16: e = 2 * G and 2 * (G + 8) (even)
        let (z0, z2) = inv_bfly_even::<{ 2 * $g }>(y0, y2);
        let (z1, z3) = inv_bfly_even::<{ 2 * ($g + 8) }>(y1, y3);
        let (z4, z6) = inv_bfly_even::<{ 2 * $g }>(y4, y6);
        let (z5, z7) = inv_bfly_even::<{ 2 * ($g + 8) }>(y5, y7);

        // Stage h = 32: e = G, G+8, G+16, G+24, followed by fold + >> 8.
        let (f0, f4) = inv_bfly::<{ $g }>(z0, z4);
        let (f1, f5) = inv_bfly::<{ $g + 8 }>(z1, z5);
        let (f2, f6) = inv_bfly::<{ $g + 16 }>(z2, z6);
        let (f3, f7) = inv_bfly::<{ $g + 24 }>(z3, z7);

        [fold_slot(f0, f4), fold_slot(f1, f5), fold_slot(f2, f6), fold_slot(f3, f7)]
    }};
}

/// Pass 3: compute inverse h = 8, 16, 32, fold, shift by 8, and store 4 adjacent
/// `u32` coefficients per `v128` store.
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn inv_pass81632_final(buf_inv: &[L; 1024], op: *mut u32) {
    let sp = buf_inv.as_ptr();

    // First quad: G = 0, 1, 2, 3
    let r0 = inv_group!(0, sp.add(0 * 128));
    let r1 = inv_group!(1, sp.add(1 * 128));
    let r2 = inv_group!(2, sp.add(2 * 128));
    let r3 = inv_group!(3, sp.add(3 * 128));
    for4!(k => {
        for16!(i => {
            let (ev, od) = L::pack_u32x4_pair(r0[k][i], r1[k][i], r2[k][i], r3[k][i]);
            U4::store_u32x4(op.add(32 * (2 * i) + 8 * k), ev);
            U4::store_u32x4(op.add(32 * (2 * i + 1) + 8 * k), od);
        });
    });

    // Second quad: G = 4, 5, 6, 7
    let r4 = inv_group!(4, sp.add(4 * 128));
    let r5 = inv_group!(5, sp.add(5 * 128));
    let r6 = inv_group!(6, sp.add(6 * 128));
    let r7 = inv_group!(7, sp.add(7 * 128));
    for4!(k => {
        for16!(i => {
            let (ev, od) = L::pack_u32x4_pair(r4[k][i], r5[k][i], r6[k][i], r7[k][i]);
            U4::store_u32x4(op.add(32 * (2 * i) + 8 * k + 4), ev);
            U4::store_u32x4(op.add(32 * (2 * i + 1) + 8 * k + 4), od);
        });
    });
}

pub fn poly_mul_nuss(plan: &mut Nuss, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024] {
    let mut out = MaybeUninit::<[u32; 1024]>::uninit();
    unsafe {
        gather_pass124(a, b, &mut plan.buf_s);
        process_group(&plan.buf_s, &mut plan.buf_inv, 0, 0);
        process_group(&plan.buf_s, &mut plan.buf_inv, 1, 4);
        process_group(&plan.buf_s, &mut plan.buf_inv, 2, 2);
        process_group(&plan.buf_s, &mut plan.buf_inv, 3, 6);
        process_group(&plan.buf_s, &mut plan.buf_inv, 4, 1);
        process_group(&plan.buf_s, &mut plan.buf_inv, 5, 5);
        process_group(&plan.buf_s, &mut plan.buf_inv, 6, 3);
        process_group(&plan.buf_s, &mut plan.buf_inv, 7, 7);
        inv_pass81632_final(&plan.buf_inv, out.as_mut_ptr() as *mut u32);
        out.assume_init()
    }
}
