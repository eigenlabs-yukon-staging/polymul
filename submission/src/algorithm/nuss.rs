//! Exact 2-adic Nussbaumer convolution in (Z/2^64Z)[X]/(X^1024 + 1) using
//! a zero-scratch single-function register-resident shuffle-free-load
//! `(2p, 2p+1)`-lockstep forward-DIT / `(U, V)`-lockstep inverse-DIT schedule,
//! scale-8 Split-Cyclotomic-Toom-8 over S_4 = (Z/2^64Z)[y]/(y^4 + 1) combining
//! `z^8 - 1` (`8 * 51`-op `neg_mul4`), `z^4 - y^2 = (z^2 - y)(z^2 + y)`
//! (`2 * 166`-op `neg_mul8`), and fused `(v0, c1)` + `v14` (`1,441` ops),
//! a 929-op 8-pair scalar `cyc_toom8_32_x8_scalar_hi` on slot `fe0`,
//! degree-62 `P[0]`-elimination via `F_63 = 0` with rotation-free `i32x4`
//! floor-subtraction recovery, and byte-shuffle fused `>> 16` output packing.
//!
//! Algebraic & SIMD layout:
//!   1. Shuffle-free adjacent-pair load + `(2p, 2p+1)`-lockstep forward DIT
//!      over T = (Z/2^64Z)[y]/(y^32 + 1):
//!      Operand `a` is pre-scaled by `<< 7` (`512` `i64x2.shl`) right after
//!      `u64x2_extend_{low,high}_u32x4`, giving total convolution scale
//!      `2^7 * 8 (pointwise) * 32 (inv DFT) * 2 (final butterfly) = 2^16 = 65536`
//!      so `>> 16` output division is performed for free inside the output packing
//!      `i8x16.shuffle` (bytes `2..5` and `10..13`).
//!   2. Direct 2-lane scale-8 Split-Cyclotomic-Toom-8 over S_4 (`split_toom8_32_x8`,
//!      `1,441` ops) plus 8-pair scalar `cyc_toom8_32_x8_scalar_hi` (`929` ops) on slot `fe0`:
//!      Writing `A(z) = sum_{k=0}^7 A_k(y) z^k` with `y = z^8`, `y^4 = -1` over
//!      `S_4 = (Z/2^64Z)[y]/(y^4 + 1)`, the 31 2-lane slots evaluate:
//!        - `z^8 - 1`: 8-point DFT `{+-1, +-y, +-y^2, +-y^3}` (`96` adds, `8 * 51`-op `neg_mul4`),
//!        - `z^4 - y^2 = (z^2 - y)(z^2 + y)`: 2-stage CRT (`32` adds, `2 * 166`-op `neg_mul8`),
//!        - `z = 0`, `z = inf`, and `C_1 = A_0*B_1 + A_1*B_0`: `v14` (`51` ops) + fused
//!          `(v0, c1)` (`138` ops).
//!      Since `z^8 = y^4 = -1` on `z^4 - y^2`, the CRT resultant with `z^8 - 1` is `-2`
//!      (pure power of 2 — zero odd inversions, zero `v128.const`, max right-shift `>> 1`,
//!      exact mod `2^63`!). Total per 2-lane call: `256` eval + `929` base muls (`162`
//!      `i64x2.mul`s) + `256` interp = `1,441` weighted ops (`0` negs, `0` shuffles).
//!      On slot `fe0`, all 16 `neg_mul4`s of `cyc_toom8_32_x8_scalar_hi` pair evenly into
//!      8 full 2-lane `51`-op `neg_mul4`s (`408` ops; `929` ops total, exact mod `2^60`).
//!   3. Lockstep `(U, V)` inverse DIT, rotation-free `P[0]` recovery, and fused `>> 16` pack:
//!      Omitting `P[0]` shifts every `U[j]` by a uniform constant `-delta` (zero `y^j`
//!      rotation). `build_p0_corr` recovers `E = (1 + y) * f63` and broadcasts
//!      `(E >> 16) as u32` via `splat_{lo,hi}_shr16`. Since `C_tilde_j - E == 2^16 * out_j
//!      (mod 2^48)`, low 16 bits match identically and floor subtraction is bit-exact mod `2^32`.

use core::mem::MaybeUninit;
use super::{L, U4};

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

/// Forward DIT butterfly `(a + y^E b, a - y^E b)` on 32-element lockstep `(even, odd)` slots.
#[inline(always)]
fn fwd_dit_bfly32<const E: usize>(a: [L; 32], b: [L; 32]) -> ([L; 32], [L; 32]) {
    let hi = arr32!(c => {
        let bs = b[(c + 32 - E) & 31];
        if c < E { a[c].sub(bs) } else { a[c].add(bs) }
    });
    let lo = arr32!(c => {
        let bs = b[(c + 32 - E) & 31];
        if c < E { a[c].add(bs) } else { a[c].sub(bs) }
    });
    (hi, lo)
}

/// Inverse DIT butterfly `(a + y^{-E} b, a - y^{-E} b)` on 32-element lockstep `(U, V)` slots.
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

#[inline(always)]
fn stage1_pair(x0: [L; 32], x1: [L; 32]) -> (([L; 32], [L; 32]), ([L; 32], [L; 32])) {
    let (eh, el) = fwd_dit_bfly32::<0>(x0, x1);
    let (oh, ol) = fwd_dit_bfly32::<16>(x0, x1);
    ((eh, el), (oh, ol))
}

/// Load 4 consecutive digit slots `4Q..4Q+3` into 2 adjacent-digit pairs, optionally
/// pre-scaling by `<< SH` (`SH = 7` on `a`, `SH = 0` on `b`).
#[inline(always)]
unsafe fn load_quad_pairs<const Q: usize, const SH: u32>(p: *const u32) -> ([L; 32], [L; 32]) {
    let rows = arr32!(c => {
        let [v0, v1] = U4::unpack_pair(U4::load_u32x4(p.add(32 * c + 4 * Q)));
        if SH == 0 { [v0, v1] } else { [v0.shl::<SH>(), v1.shl::<SH>()] }
    });
    (arr32!(c => rows[c][0]), arr32!(c => rows[c][1]))
}

#[inline(always)]
unsafe fn load_stage1_quad<const Q: usize, const Q4: usize, const SH: u32>(
    p: *const u32,
) -> (
    (([L; 32], [L; 32]), ([L; 32], [L; 32])),
    (([L; 32], [L; 32]), ([L; 32], [L; 32])),
) {
    let (p0, p1) = load_quad_pairs::<Q, SH>(p);
    let (q0, q1) = load_quad_pairs::<Q4, SH>(p);
    (stage1_pair(p0, q0), stage1_pair(p1, q1))
}

#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn dit8_pair<
    const E2: usize,
    const E4_0: usize,
    const E4_1: usize,
    const E8_0: usize,
    const E8_1: usize,
    const E8_2: usize,
    const E8_3: usize,
>(
    mut a: [[L; 32]; 8],
) -> [[L; 32]; 8] {
    macro_rules! s2 {
        ($b:expr) => {{
            let (t0, t1) = fwd_dit_bfly32::<E2>(a[$b], a[$b + 1]);
            a[$b] = t0; a[$b + 1] = t1;
        }};
    }
    s2!(0); s2!(2); s2!(4); s2!(6);

    macro_rules! s4 {
        ($b:expr) => {{
            let (t0, t2) = fwd_dit_bfly32::<E4_0>(a[$b + 0], a[$b + 2]);
            let (t1, t3) = fwd_dit_bfly32::<E4_1>(a[$b + 1], a[$b + 3]);
            a[$b + 0] = t0; a[$b + 2] = t2;
            a[$b + 1] = t1; a[$b + 3] = t3;
        }};
    }
    s4!(0); s4!(4);

    let (t0, t4) = fwd_dit_bfly32::<E8_0>(a[0], a[4]);
    let (t1, t5) = fwd_dit_bfly32::<E8_1>(a[1], a[5]);
    let (t2, t6) = fwd_dit_bfly32::<E8_2>(a[2], a[6]);
    let (t3, t7) = fwd_dit_bfly32::<E8_3>(a[3], a[7]);
    [t0, t1, t2, t3, t4, t5, t6, t7]
}

#[inline(always)]
fn stage5_combine_pair<const M: usize>(em: [L; 32], om: [L; 32]) -> ([L; 32], [L; 32]) {
    const { assert!(M < 16); }
    let e0 = 2 * M;
    let e1 = 2 * M + 1;
    let neg_o31 = om[31].neg();
    let s0 = arr32!(c => L::lo_pair(em[c], om[c]));
    let s1 = arr32!(c => {
        if c == e0 {
            L::hi_pair(em[0], neg_o31)
        } else {
            L::hi_pair(em[(c + 32 - e0) & 31], om[(c + 32 - e1) & 31])
        }
    });
    let hi = arr32!(c => if c < e0 { s0[c].sub(s1[c]) } else { s0[c].add(s1[c]) });
    let lo = arr32!(c => if c < e0 { s0[c].add(s1[c]) } else { s0[c].sub(s1[c]) });
    (hi, lo)
}

/// Complete streaming load + full 32-point forward DIT DFT (`h = 1, 2, 4, 8` in `(2p, 2p+1)`
/// lockstep + `h = 16` transpose-combine) directly into two disjoint 16-slot halves `(hi, lo)`
/// in `bitrev4` frequency order:
/// `hi[j] = (F[4 * bitrev4(j)], F[4 * bitrev4(j) + 1])` (even `m` pairs) and
/// `lo[j] = (F[4 * bitrev4(j) + 2], F[4 * bitrev4(j) + 3])` (odd `m` pairs).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn load_fwd_dit32_eo<const SH: u32>(p: *const u32) -> ([[L; 32]; 16], [[L; 32]; 16]) {
    let ((e0, o0), (e1, o1)) = load_stage1_quad::<0, 4, SH>(p);
    let ((e2, o2), (e3, o3)) = load_stage1_quad::<1, 5, SH>(p);
    let ((e4, o4), (e5, o5)) = load_stage1_quad::<2, 6, SH>(p);
    let ((e6, o6), (e7, o7)) = load_stage1_quad::<3, 7, SH>(p);

    let ev_e = dit8_pair::<0, 0, 16, 0, 8, 16, 24>([e0.0, e4.0, e2.0, e6.0, e1.0, e5.0, e3.0, e7.0]);
    let od_e = dit8_pair::<8, 4, 20, 2, 10, 18, 26>([o0.0, o4.0, o2.0, o6.0, o1.0, o5.0, o3.0, o7.0]);
    let (fe0, fe8) = stage5_combine_pair::<0>(ev_e[0], od_e[0]);
    let (fe1, fe9) = stage5_combine_pair::<2>(ev_e[1], od_e[1]);
    let (fe2, fe10) = stage5_combine_pair::<4>(ev_e[2], od_e[2]);
    let (fe3, fe11) = stage5_combine_pair::<6>(ev_e[3], od_e[3]);
    let (fe4, fe12) = stage5_combine_pair::<8>(ev_e[4], od_e[4]);
    let (fe5, fe13) = stage5_combine_pair::<10>(ev_e[5], od_e[5]);
    let (fe6, fe14) = stage5_combine_pair::<12>(ev_e[6], od_e[6]);
    let (fe7, fe15) = stage5_combine_pair::<14>(ev_e[7], od_e[7]);
    let hi = [
        fe0, fe8, fe4, fe12, fe2, fe10, fe6, fe14,
        fe1, fe9, fe5, fe13, fe3, fe11, fe7, fe15,
    ];

    let ev_o = dit8_pair::<16, 8, 24, 4, 12, 20, 28>([e0.1, e4.1, e2.1, e6.1, e1.1, e5.1, e3.1, e7.1]);
    let od_o = dit8_pair::<24, 12, 28, 6, 14, 22, 30>([o0.1, o4.1, o2.1, o6.1, o1.1, o5.1, o3.1, o7.1]);
    let (fo0, fo8) = stage5_combine_pair::<1>(ev_o[0], od_o[0]);
    let (fo1, fo9) = stage5_combine_pair::<3>(ev_o[1], od_o[1]);
    let (fo2, fo10) = stage5_combine_pair::<5>(ev_o[2], od_o[2]);
    let (fo3, fo11) = stage5_combine_pair::<7>(ev_o[3], od_o[3]);
    let (fo4, fo12) = stage5_combine_pair::<9>(ev_o[4], od_o[4]);
    let (fo5, fo13) = stage5_combine_pair::<11>(ev_o[5], od_o[5]);
    let (fo6, fo14) = stage5_combine_pair::<13>(ev_o[6], od_o[6]);
    let (fo7, fo15) = stage5_combine_pair::<15>(ev_o[7], od_o[7]);
    let lo = [
        fo0, fo8, fo4, fo12, fo2, fo10, fo6, fo14,
        fo1, fo9, fo5, fo13, fo3, fo11, fo7, fo15,
    ];
    (hi, lo)
}

#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn dit16_inv_uv(mut a: [[L; 32]; 16]) -> [[L; 32]; 16] {
    macro_rules! stage1 {
        ($base:expr) => {{
            let (t0, t1) = inv_bfly32::<0>(a[$base], a[$base + 1]);
            a[$base] = t0; a[$base + 1] = t1;
        }};
    }
    stage1!(0);  stage1!(2);  stage1!(4);  stage1!(6);
    stage1!(8);  stage1!(10); stage1!(12); stage1!(14);

    macro_rules! stage2 {
        ($base:expr) => {{
            let (t0, t2) = inv_bfly32::<0>(a[$base + 0], a[$base + 2]);
            let (t1, t3) = inv_bfly32::<16>(a[$base + 1], a[$base + 3]);
            a[$base + 0] = t0; a[$base + 2] = t2;
            a[$base + 1] = t1; a[$base + 3] = t3;
        }};
    }
    stage2!(0); stage2!(4); stage2!(8); stage2!(12);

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

    let (t0, t8) = inv_bfly32::<0>(a[0], a[8]);
    let (t1, t9) = inv_bfly32::<4>(a[1], a[9]);
    let (t2, t10) = inv_bfly32::<8>(a[2], a[10]);
    let (t3, t11) = inv_bfly32::<12>(a[3], a[11]);
    let (t4, t12) = inv_bfly32::<16>(a[4], a[12]);
    let (t5, t13) = inv_bfly32::<20>(a[5], a[13]);
    let (t6, t14) = inv_bfly32::<24>(a[6], a[14]);
    let (t7, t15) = inv_bfly32::<28>(a[7], a[15]);
    [t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15]
}

// ============================================================================
// Exact 51-op negacyclic-4 multiplier over S_4 = (Z/2^64Z)[y]/(y^4 + 1)
// (split into pre_a, pre_b, post so `v0 = A0*B0` and `c1 = A0*B1 + A1*B0` fuse!)
// ============================================================================

#[inline(always)]
fn nm4_pre_a(a: [L; 4]) -> [L; 9] {
    let d03 = a[0].sub(a[3]);
    let u3 = a[1].add(a[3]);
    let u4 = u3.add(a[2]);
    let u8 = u4.add(d03);
    let u6 = d03.sub(a[2]);
    let u5 = u6.sub(a[3]);
    let u7 = d03.add(a[1]);
    [a[3], a[2], a[1], u3, u4, u5, u6, u7, u8]
}

#[inline(always)]
fn nm4_pre_b(b: [L; 4]) -> [L; 9] {
    let v1 = b[0].sub(b[2]);
    let v7 = b[1].add(b[3]);
    let d13 = b[1].sub(b[3]);
    let v0 = b[0].sub(d13);
    let v2 = v7.sub(b[2]);
    let v4 = v1.add(d13);
    [v0, v1, v2, b[3], v4, b[1], b[0], v7, b[2]]
}

#[inline(always)]
fn nm4_post(m: [L; 9]) -> [L; 4] {
    let w0 = m[3].sub(m[1]);
    let y0 = m[0].sub(w0);
    let y2 = m[2].sub(w0);
    let wb = m[0].sub(m[5]);
    let wc = m[3].sub(y2);
    [
        y0.add(m[6]),
        wc.sub(wb).add(m[4]),
        y2.add(m[8]),
        wb.sub(m[2]).add(m[7]),
    ]
}

/// Exact 51-op negacyclic-4 multiplier mod `(y^4 + 1)` over `Z/2^64Z`.
#[inline(always)]
fn neg_mul4(a: [L; 4], b: [L; 4]) -> [L; 4] {
    let ua = nm4_pre_a(a);
    let vb = nm4_pre_b(b);
    nm4_post([
        ua[0].mul(vb[0]),
        ua[1].mul(vb[1]),
        ua[2].mul(vb[2]),
        ua[3].mul(vb[3]),
        ua[4].mul(vb[4]),
        ua[5].mul(vb[5]),
        ua[6].mul(vb[6]),
        ua[7].mul(vb[7]),
        ua[8].mul(vb[8]),
    ])
}

/// Exact 166-op negacyclic-8 multiplier mod `(w^8 + 1)` over `Z/2^64Z`:
/// `27` `i64x2.mul` + `25` pre-adds on `a` + `21` pre-adds on `b` + `39` post-adds
/// = `81 + 85 = 166` weighted ops (exact over `Z`, zero shifts, zero unary negs).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn neg_mul8(a: [L; 8], b: [L; 8]) -> [L; 8] {
    let u8 = a[4].add(a[6]);
    let u9 = a[2].add(a[4]);
    let u10 = a[0].sub(a[6]);
    let u11 = a[0].add(u9);
    let u12 = a[5].sub(a[6]);
    let u13 = a[1].sub(a[2]);
    let u14 = a[0].add(a[7]);
    let u15 = a[6].sub(a[7]);
    let u16 = a[4].sub(a[5]);
    let u17 = a[2].sub(a[3]);
    let u18 = u15.add(u17);
    let u19 = u16.add(u18);
    let u20 = u10.sub(u9);
    let u21 = u13.sub(u12);
    let u22 = u14.sub(u21);
    let u23 = u22.sub(u9);
    let u24 = u23.sub(u15);
    let u25 = u19.add(u24);
    let u26 = u8.add(u25);
    let u27 = a[0].add(a[2]);
    let u28 = u27.sub(u8);
    let u29 = u27.sub(u19);
    let u30 = u12.add(u29);
    let u31 = u30.sub(u22);
    let u32 = u10.sub(u31);
    let v8 = b[0].add(b[1]);
    let v9 = b[6].add(b[7]);
    let v10 = b[3].sub(b[7]);
    let v11 = b[1].sub(b[5]);
    let v12 = b[0].sub(b[4]);
    let v13 = b[2].add(b[6]);
    let v14 = v11.add(v12);
    let v15 = v8.sub(v9);
    let v16 = b[1].sub(v10);
    let v17 = v13.sub(b[4]);
    let v18 = b[2].sub(b[6]);
    let v19 = v10.add(v18);
    let v20 = b[0].sub(v18);
    let v21 = v12.add(v18);
    let v22 = b[3].add(b[7]);
    let v23 = v13.add(v22);
    let v24 = v22.sub(b[5]);
    let v25 = v11.sub(v22);
    let v26 = v15.sub(v14);
    let v27 = v19.sub(v26);
    let v28 = v23.add(v26);
    let m0 = a[6].mul(v27);
    let m1 = u8.mul(v23);
    let m2 = u8.mul(v14);
    let m3 = a[2].mul(v15);
    let m4 = u9.mul(v14);
    let m5 = u20.mul(v8);
    let m6 = u10.mul(v19);
    let m7 = u28.mul(v9);
    let m8 = u11.mul(v28);
    let m9 = u12.mul(v24);
    let m10 = u21.mul(b[7]);
    let m11 = u13.mul(v16);
    let m12 = u31.mul(v10);
    let m13 = u30.mul(b[3]);
    let m14 = u29.mul(b[5]);
    let m15 = u14.mul(v11);
    let m16 = u22.mul(v25);
    let m17 = u26.mul(b[1]);
    let m18 = u15.mul(v20);
    let m19 = u16.mul(v12);
    let m20 = u17.mul(v17);
    let m21 = u18.mul(b[6]);
    let m22 = u19.mul(v21);
    let m23 = u24.mul(b[2]);
    let m24 = u23.mul(b[0]);
    let m25 = u25.mul(v13);
    let m26 = u32.mul(b[4]);
    let w26 = m21.sub(m19);
    let w25 = m20.sub(w26);
    let w24 = m11.sub(w25);
    let w23 = w24.sub(m10);
    let w22 = w23.sub(m15);
    let w20 = m4.sub(m1);
    let w19 = m7.add(w25).sub(w20);
    let w18 = m3.add(w19);
    let w17 = m6.add(w18);
    let w16 = m2.add(w18);
    let w15 = w20.add(w17).add(w16);
    let w14 = w16.sub(m0);
    let w13 = w26.add(w14).sub(m18);
    let w12 = w14.sub(m9).sub(w24);
    let w11 = m23.add(w13);
    let w10 = m13.add(w12);
    let w9 = m8.sub(w17);
    let w8 = m5.sub(w19);
    let c7 = w11.sub(m25);
    let c6 = m16.add(w23).add(w22).add(w10);
    let c5 = w9.sub(m26);
    let c4 = w9.sub(m17).sub(w22);
    let c3 = w15.sub(m22).sub(m19).sub(w11);
    let c2 = m12.add(w15).sub(w10);
    let c1 = w13.add(w8).sub(m24);
    let c0 = w22.add(w12).add(w8).sub(m14);
    [c0, c1, c2, c3, c4, c5, c6, c7]
}

// ============================================================================
// S_4 = (Z/2^64Z)[y]/(y^4 + 1) helpers (zero negs, zero shuffles)
// ============================================================================

#[inline(always)]
fn s4_add(a: [L; 4], b: [L; 4]) -> [L; 4] {
    arr4!(j => a[j].add(b[j]))
}

#[inline(always)]
fn s4_sub(a: [L; 4], b: [L; 4]) -> [L; 4] {
    arr4!(j => a[j].sub(b[j]))
}

#[inline(always)]
fn s4_shl<const N: u32>(a: [L; 4]) -> [L; 4] {
    arr4!(j => a[j].shl::<N>())
}

#[inline(always)]
fn s4_shr<const N: u32>(a: [L; 4]) -> [L; 4] {
    arr4!(j => a[j].shr::<N>())
}

#[inline(always)]
fn s4_add_yr<const R: usize>(a: [L; 4], b: [L; 4]) -> [L; 4] {
    arr4!(j => if j < R { a[j].sub(b[j + 4 - R]) } else { a[j].add(b[j - R]) })
}

#[inline(always)]
fn s4_sub_yr<const R: usize>(a: [L; 4], b: [L; 4]) -> [L; 4] {
    arr4!(j => if j < R { a[j].add(b[j + 4 - R]) } else { a[j].sub(b[j - R]) })
}

/// 8-point DFT over `S_4` at `{1, y, y^2, y^3, -1, -y, -y^2, -y^3}` (`96` adds, `0` shifts/negs).
#[inline(always)]
fn dft8_s4(a: [[L; 4]; 8]) -> [[L; 4]; 8] {
    let s = arr4!(k => s4_add(a[k], a[k + 4]));
    let d = arr4!(k => s4_sub(a[k], a[k + 4]));

    let s02 = s4_add(s[0], s[2]);
    let d02 = s4_sub(s[0], s[2]);
    let s13 = s4_add(s[1], s[3]);
    let d13 = s4_sub(s[1], s[3]);
    let e0 = s4_add(s02, s13);
    let e4 = s4_sub(s02, s13);
    let e2 = s4_add_yr::<2>(d02, d13);
    let e6 = s4_sub_yr::<2>(d02, d13);

    let t02_p = s4_add_yr::<2>(d[0], d[2]);
    let t02_m = s4_sub_yr::<2>(d[0], d[2]);
    let t13_p = s4_add_yr::<2>(d[1], d[3]);
    let t13_m = s4_sub_yr::<2>(d[1], d[3]);
    let e1 = s4_add_yr::<1>(t02_p, t13_p);
    let e5 = s4_sub_yr::<1>(t02_p, t13_p);
    let e3 = s4_add_yr::<3>(t02_m, t13_m);
    let e7 = s4_sub_yr::<3>(t02_m, t13_m);
    [e0, e1, e2, e3, e4, e5, e6, e7]
}

/// 2-stage CRT reduction of `A(z)` modulo `(z^2 - y)` and `(z^2 + y)` (`32` adds, `0` shifts/negs).
/// Folds the `(-1)^j` isomorphism `y = -w^2` directly into the `z^2 + y` branch (`v8`) with zero negs.
#[inline(always)]
fn eval_z4_y2(a: [[L; 4]; 8]) -> ([L; 8], [L; 8]) {
    let p = arr4!(k => s4_add_yr::<2>(a[k], a[k + 4]));
    let u0 = s4_add_yr::<1>(p[0], p[2]);
    let u1 = s4_add_yr::<1>(p[1], p[3]);
    let v0 = [
        p[0][0].add(p[2][3]),
        p[2][0].sub(p[0][1]),
        p[0][2].sub(p[2][1]),
        p[2][2].sub(p[0][3]),
    ];
    let v1 = [
        p[1][0].add(p[3][3]),
        p[3][0].sub(p[1][1]),
        p[1][2].sub(p[3][1]),
        p[3][2].sub(p[1][3]),
    ];
    (
        [u0[0], u1[0], u0[1], u1[1], u0[2], u1[2], u0[3], u1[3]],
        [v0[0], v1[0], v0[1], v1[1], v0[2], v1[2], v0[3], v1[3]],
    )
}

/// 8-point inverse DFT over `S_4` returning `Q_k = 8 * (C_k + C_{k+8})` (`96` adds, `0` negs).
#[inline(always)]
fn idft8_s4(e: [[L; 4]; 8]) -> [[L; 4]; 8] {
    let p0 = s4_add(e[0], e[4]);
    let p1 = s4_sub(e[0], e[4]);
    let p2 = s4_add(e[2], e[6]);
    let p3 = s4_sub(e[2], e[6]);
    let s0 = s4_add(p0, p2);
    let s2 = s4_sub(p0, p2);
    let s1 = s4_sub_yr::<2>(p1, p3);
    let s3 = s4_add_yr::<2>(p1, p3);

    let q0 = s4_add(e[1], e[5]);
    let q1 = s4_sub(e[1], e[5]);
    let q2 = s4_add(e[3], e[7]);
    let q3 = s4_sub(e[3], e[7]);
    let t0 = s4_add(q0, q2);
    let t2_raw = s4_sub(q2, q0);
    let r1 = s4_sub_yr::<2>(q1, q3);
    let r3 = s4_add_yr::<2>(q1, q3);

    [
        s4_add(s0, t0),
        s4_sub_yr::<3>(s1, r1),
        s4_add_yr::<2>(s2, t2_raw),
        s4_sub_yr::<1>(s3, r3),
        s4_sub(s0, t0),
        s4_add_yr::<3>(s1, r1),
        s4_sub_yr::<2>(s2, t2_raw),
        s4_add_yr::<1>(s3, r3),
    ]
}

/// Scale-8 Split-Cyclotomic-Toom-8 negacyclic-32 multiplier mod `(z^32 + 1)` over `S_4`.
/// Combines `z^8 - 1` (`8 * 51`-op `neg_mul4`), `z^4 - y^2 = (z^2 - y)(z^2 + y)`
/// (`2 * 166`-op `neg_mul8`), `v14` (`51` ops), and fused `(v0, c1)` (`138` ops).
/// Returns `8 * (a * b) mod (z^32 + 1)`, exact mod `2^63` (zero odd inversions, zero `v128.const`).
/// Cost: `256` eval + `929` base muls (`162` `i64x2.mul`s) + `256` interp
/// = `1,441` weighted ops (`0` negs, `0` shuffles).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn split_toom8_32_x8(a: [L; 32], b: [L; 32]) -> [L; 32] {
    let aa = arr8!(k => arr4!(j => a[k + 8 * j]));
    let bb = arr8!(k => arr4!(j => b[k + 8 * j]));

    let ea8 = dft8_s4(aa);
    let (ua8, va8) = eval_z4_y2(aa);
    let eb8 = dft8_s4(bb);
    let (ub8, vb8) = eval_z4_y2(bb);

    let e = arr8!(k => neg_mul4(ea8[k], eb8[k]));
    let ru = neg_mul8(ua8, ub8);
    let rv = neg_mul8(va8, vb8);
    let v14 = neg_mul4(aa[7], bb[7]);

    // Fused v0 = A0*B0 and c1 = A0*B1 + A1*B0 (shares A0/B0 pre-adds and merges c1 post-adds)
    let ua0 = nm4_pre_a(aa[0]);
    let ua1 = nm4_pre_a(aa[1]);
    let vb0 = nm4_pre_b(bb[0]);
    let vb1 = nm4_pre_b(bb[1]);
    let v0 = nm4_post([
        ua0[0].mul(vb0[0]),
        ua0[1].mul(vb0[1]),
        ua0[2].mul(vb0[2]),
        ua0[3].mul(vb0[3]),
        ua0[4].mul(vb0[4]),
        ua0[5].mul(vb0[5]),
        ua0[6].mul(vb0[6]),
        ua0[7].mul(vb0[7]),
        ua0[8].mul(vb0[8]),
    ]);
    let c1 = nm4_post([
        ua0[0].mul(vb1[0]).add(ua1[0].mul(vb0[0])),
        ua0[1].mul(vb1[1]).add(ua1[1].mul(vb0[1])),
        ua0[2].mul(vb1[2]).add(ua1[2].mul(vb0[2])),
        ua0[3].mul(vb1[3]).add(ua1[3].mul(vb0[3])),
        ua0[4].mul(vb1[4]).add(ua1[4].mul(vb0[4])),
        ua0[5].mul(vb1[5]).add(ua1[5].mul(vb0[5])),
        ua0[6].mul(vb1[6]).add(ua1[6].mul(vb0[6])),
        ua0[7].mul(vb1[7]).add(ua1[7].mul(vb0[7])),
        ua0[8].mul(vb1[8]).add(ua1[8].mul(vb0[8])),
    ]);

    let q = idft8_s4(e);

    // Inverse CRT from (z^2 - y) and (z^2 + y) -> M0, M1, y*M2, y*M3 (`16` adds)
    let m0 = [ru[0].add(rv[0]), ru[2].sub(rv[2]), ru[4].add(rv[4]), ru[6].sub(rv[6])];
    let m1 = [ru[1].add(rv[1]), ru[3].sub(rv[3]), ru[5].add(rv[5]), ru[7].sub(rv[7])];
    let ym2 = [ru[0].sub(rv[0]), ru[2].add(rv[2]), ru[4].sub(rv[4]), ru[6].add(rv[6])];
    let ym3 = [ru[1].sub(rv[1]), ru[3].add(rv[3]), ru[5].sub(rv[5]), ru[7].add(rv[7])];

    let r7 = q[7];
    let c0_8 = s4_shl::<3>(v0);
    let c8_8 = s4_sub(q[0], c0_8);
    let r0 = s4_add_yr::<1>(c0_8, c8_8);

    let c14_8 = s4_shl::<3>(v14);
    let c6_8 = s4_sub(q[6], c14_8);
    let r6 = s4_add_yr::<1>(c6_8, c14_8);

    let c1_8 = s4_shl::<3>(c1);
    let c9_8 = s4_sub(q[1], c1_8);
    let r1 = s4_add_yr::<1>(c1_8, c9_8);

    let ym3_4 = s4_shl::<2>(ym3);
    let q3_7 = s4_add_yr::<2>(q[3], q[7]);
    let c11_8 = s4_shr::<1>([
        q3_7[0].sub(ym3_4[1]),
        q3_7[1].sub(ym3_4[2]),
        q3_7[2].sub(ym3_4[3]),
        q3_7[3].add(ym3_4[0]),
    ]);
    let r3 = s4_add_yr::<1>(s4_sub(q[3], c11_8), c11_8);

    let ym2_4 = s4_shl::<2>(ym2);
    let q2_6 = s4_add_yr::<2>(q[2], s4_sub(c6_8, c14_8));
    let c10_8 = s4_shr::<1>([
        q2_6[0].sub(ym2_4[1]),
        q2_6[1].sub(ym2_4[2]),
        q2_6[2].sub(ym2_4[3]),
        q2_6[3].add(ym2_4[0]),
    ]);
    let r2 = s4_add_yr::<1>(s4_sub(q[2], c10_8), c10_8);

    let diff0 = s4_sub(s4_sub(c0_8, c8_8), s4_shl::<2>(m0));
    let c12_8 = s4_shr::<1>(s4_sub_yr::<2>(q[4], diff0));
    let r4 = s4_add_yr::<1>(s4_sub(q[4], c12_8), c12_8);

    let diff1 = s4_sub(s4_sub(c1_8, c9_8), s4_shl::<2>(m1));
    let c13_8 = s4_shr::<1>(s4_sub_yr::<2>(q[5], diff1));
    let r5 = s4_add_yr::<1>(s4_sub(q[5], c13_8), c13_8);

    let r = [r0, r1, r2, r3, r4, r5, r6, r7];
    arr32!(k => r[k & 7][k >> 3])
}

// ============================================================================
// Scalar `P[1]`-only scale-8 Cyclotomic-Toom-8 over `S_4` in `(2m, 2m+1)` pairing
// (All 16 `neg_mul4`s pair evenly into 8 full 2-lane 51-op `neg_mul4` calls!)
// ============================================================================

#[inline(always)]
fn p_add(x: [L; 2], y: [L; 2]) -> [L; 2] { [x[0].add(y[0]), x[1].add(y[1])] }
#[inline(always)]
fn p_sub(x: [L; 2], y: [L; 2]) -> [L; 2] { [x[0].sub(y[0]), x[1].sub(y[1])] }
#[inline(always)]
fn p_shl<const N: u32>(x: [L; 2]) -> [L; 2] { [x[0].shl::<N>(), x[1].shl::<N>()] }
#[inline(always)]
fn p_shr<const N: u32>(x: [L; 2]) -> [L; 2] { [x[0].shr::<N>(), x[1].shr::<N>()] }
#[inline(always)]
fn p_mul_inv255(x: [L; 2]) -> [L; 2] {
    let c = L::splat_const::<INV255>();
    [x[0].mul(c), x[1].mul(c)]
}
#[inline(always)]
fn p_add_y2(a: [L; 2], b: [L; 2]) -> [L; 2] { [a[0].sub(b[1]), a[1].add(b[0])] }
#[inline(always)]
fn p_sub_y2(a: [L; 2], b: [L; 2]) -> [L; 2] { [a[0].add(b[1]), a[1].sub(b[0])] }
#[inline(always)]
fn p_mul_y(b: [L; 2]) -> [L; 2] {
    [L::hi_lo_pair(b[1].neg(), b[0]), L::hi_lo_pair(b[0], b[1])]
}
#[inline(always)]
fn pair4(x0: [L; 2], x1: [L; 2]) -> [L; 4] {
    [
        L::lo_pair(x0[0], x1[0]),
        L::hi_pair(x0[0], x1[0]),
        L::lo_pair(x0[1], x1[1]),
        L::hi_pair(x0[1], x1[1]),
    ]
}
#[inline(always)]
fn unpair4(v: [L; 4]) -> ([L; 2], [L; 2]) {
    (
        [L::lo_pair(v[0], v[1]), L::lo_pair(v[2], v[3])],
        [L::hi_pair(v[0], v[1]), L::hi_pair(v[2], v[3])],
    )
}

#[inline(always)]
fn dft8_s4_p(a: [[L; 2]; 8]) -> [[L; 2]; 8] {
    let s = arr4!(k => p_add(a[k], a[k + 4]));
    let d = arr4!(k => p_sub(a[k], a[k + 4]));

    let s02 = p_add(s[0], s[2]);
    let d02 = p_sub(s[0], s[2]);
    let s13 = p_add(s[1], s[3]);
    let d13 = p_sub(s[1], s[3]);
    let e0 = p_add(s02, s13);
    let e4 = p_sub(s02, s13);
    let e2 = p_add_y2(d02, d13);
    let e6 = p_sub_y2(d02, d13);

    let t02_p = p_add_y2(d[0], d[2]);
    let t02_m = p_sub_y2(d[0], d[2]);
    let t13_p = p_mul_y(p_add_y2(d[1], d[3]));
    let t13_m = p_mul_y(p_sub_y2(d[1], d[3]));
    let e1 = p_add(t02_p, t13_p);
    let e5 = p_sub(t02_p, t13_p);
    let e3 = p_add_y2(t02_m, t13_m);
    let e7 = p_sub_y2(t02_m, t13_m);
    [e0, e1, e2, e3, e4, e5, e6, e7]
}

#[inline(always)]
fn eval_2_s4_p(a: [[L; 2]; 8]) -> [[L; 2]; 4] {
    let e0 = p_add(a[0], p_shl::<4>(a[4]));
    let e1 = p_shl::<1>(p_add(a[1], p_shl::<4>(a[5])));
    let e2 = p_shl::<2>(p_add(a[2], p_shl::<4>(a[6])));
    let e3 = p_shl::<3>(p_add(a[3], p_shl::<4>(a[7])));
    let s02 = p_add(e0, e2);
    let d02 = p_sub(e0, e2);
    let s13 = p_add(e1, e3);
    let d13 = p_sub(e1, e3);
    [
        p_add(s02, s13),
        p_sub(s02, s13),
        p_add_y2(d02, d13),
        p_sub_y2(d02, d13),
    ]
}

/// Scale-8 Cyclotomic-Toom-8 **scalar** negacyclic-32 multiplier for `P[1]` only
/// (reads lane 1 of `a` and `b`, outputs `8 * A[1] * B[1]` in lane 1; lane 0 (`P[0]`) is
/// arbitrary and recovered algebraically via `F_63 = 0`). Cost: `929` ops.
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn cyc_toom8_32_x8_scalar_hi(a: [L; 32], b: [L; 32]) -> [L; 32] {
    let aa = arr8!(k => [L::hi_pair(a[k], a[k + 8]), L::hi_pair(a[k + 16], a[k + 24])]);
    let bb = arr8!(k => [L::hi_pair(b[k], b[k + 8]), L::hi_pair(b[k + 16], b[k + 24])]);

    let ea8 = dft8_s4_p(aa);
    let ea2 = eval_2_s4_p(aa);
    let eb8 = dft8_s4_p(bb);
    let eb2 = eval_2_s4_p(bb);

    let e04 = neg_mul4(pair4(ea8[0], ea8[4]), pair4(eb8[0], eb8[4]));
    let e26 = neg_mul4(pair4(ea8[2], ea8[6]), pair4(eb8[2], eb8[6]));
    let e15 = neg_mul4(pair4(ea8[1], ea8[5]), pair4(eb8[1], eb8[5]));
    let e37 = neg_mul4(pair4(ea8[3], ea8[7]), pair4(eb8[3], eb8[7]));
    let f01 = neg_mul4(pair4(ea2[0], ea2[1]), pair4(eb2[0], eb2[1]));
    let f23 = neg_mul4(pair4(ea2[2], ea2[3]), pair4(eb2[2], eb2[3]));
    let v014 = neg_mul4(pair4(aa[0], aa[7]), pair4(bb[0], bb[7]));
    let c1p = neg_mul4(pair4(aa[0], aa[1]), pair4(bb[1], bb[0]));

    let (e0, e4) = unpair4(e04);
    let (e2, e6) = unpair4(e26);
    let (e1, e5) = unpair4(e15);
    let (e3, e7) = unpair4(e37);
    let (f0, f1) = unpair4(f01);
    let (f2, f3) = unpair4(f23);
    let (v0, v14) = unpair4(v014);
    let (c1a, c1b) = unpair4(c1p);
    let c1 = p_add(c1a, c1b);

    let p0 = p_add(e0, e4);
    let p1 = p_sub(e0, e4);
    let p2 = p_add(e2, e6);
    let p3 = p_sub(e2, e6);
    let s0 = p_add(p0, p2);
    let s2 = p_sub(p0, p2);
    let s1 = p_sub_y2(p1, p3);
    let s3 = p_add_y2(p1, p3);

    let q0_t = p_add(e1, e5);
    let q1_t = p_sub(e1, e5);
    let q2_t = p_add(e3, e7);
    let q3_t = p_sub(e3, e7);
    let t0_d = p_add(q0_t, q2_t);
    let t2_raw = p_sub(q2_t, q0_t);
    let r1_d = p_mul_y(p_sub_y2(q1_t, q3_t));
    let r3_d = p_mul_y(p_add_y2(q1_t, q3_t));
    let q0 = p_add(s0, t0_d);
    let q4 = p_sub(s0, t0_d);
    let q1 = p_sub_y2(s1, r1_d);
    let q5 = p_add_y2(s1, r1_d);
    let q2 = p_add_y2(s2, t2_raw);
    let q6 = p_sub_y2(s2, t2_raw);
    let q3 = p_sub(s3, r3_d);
    let q7 = p_add(s3, r3_d);

    let fp0 = p_add(f0, f1);
    let fp1 = p_sub(f0, f1);
    let fp2 = p_add(f2, f3);
    let fp3 = p_sub(f2, f3);
    let fs0 = p_add(fp0, fp2);
    let fs2 = p_sub(fp0, fp2);
    let fs1 = p_sub_y2(fp1, fp3);
    let fs3 = p_add_y2(fp1, fp3);

    let r7 = q7;
    let c0_8 = p_shl::<3>(v0);
    let c8_8 = p_sub(q0, c0_8);
    let r0 = p_add(c0_8, p_mul_y(c8_8));

    let c14_8 = p_shl::<3>(v14);
    let c6_8 = p_sub(q6, c14_8);
    let r6 = p_add(c6_8, p_mul_y(c14_8));

    let c1_8 = p_shl::<3>(c1);
    let c9_8 = p_sub(q1, c1_8);
    let r1 = p_add(c1_8, p_mul_y(c9_8));

    let t3 = p_sub(p_sub(p_shr::<2>(fs3), q3), p_shl::<4>(q7));
    let c11_8 = p_mul_inv255(t3);
    let c3_8 = p_sub(q3, c11_8);
    let r3 = p_add(c3_8, p_mul_y(c11_8));

    let t2 = p_sub(p_sub(p_shr::<1>(fs2), q2), p_shl::<4>(p_add(c6_8, p_shl::<8>(c14_8))));
    let c10_8 = p_mul_inv255(t2);
    let c2_8 = p_sub(q2, c10_8);
    let r2 = p_add(c2_8, p_mul_y(c10_8));

    let t0 = p_sub(p_shr::<4>(p_sub(p_sub(p_shl::<1>(fs0), c0_8), p_shl::<8>(c8_8))), q4);
    let c12_8 = p_mul_inv255(t0);
    let c4_8 = p_sub(q4, c12_8);
    let r4 = p_add(c4_8, p_mul_y(c12_8));

    let t1 = p_sub(p_shr::<4>(p_sub(p_sub(fs1, c1_8), p_shl::<8>(c9_8))), q5);
    let c13_8 = p_mul_inv255(t1);
    let c5_8 = p_sub(q5, c13_8);
    let r5 = p_add(c5_8, p_mul_y(c13_8));

    let r = [r0, r1, r2, r3, r4, r5, r6, r7];
    arr32!(k => {
        let j = k >> 3;
        let v = r[k & 7][j >> 1];
        if (j & 1) == 0 { L::lo_pair(v, v) } else { v }
    })
}

#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn pw_16_eo_to_uv_even(a: [[L; 32]; 16], b: [[L; 32]; 16]) -> [[L; 32]; 16] {
    [
        cyc_toom8_32_x8_scalar_hi(a[0], b[0]),
        split_toom8_32_x8(a[1], b[1]),
        split_toom8_32_x8(a[2], b[2]),
        split_toom8_32_x8(a[3], b[3]),
        split_toom8_32_x8(a[4], b[4]),
        split_toom8_32_x8(a[5], b[5]),
        split_toom8_32_x8(a[6], b[6]),
        split_toom8_32_x8(a[7], b[7]),
        split_toom8_32_x8(a[8], b[8]),
        split_toom8_32_x8(a[9], b[9]),
        split_toom8_32_x8(a[10], b[10]),
        split_toom8_32_x8(a[11], b[11]),
        split_toom8_32_x8(a[12], b[12]),
        split_toom8_32_x8(a[13], b[13]),
        split_toom8_32_x8(a[14], b[14]),
        split_toom8_32_x8(a[15], b[15]),
    ]
}

#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn pw_16_eo_to_uv(a: [[L; 32]; 16], b: [[L; 32]; 16]) -> [[L; 32]; 16] {
    [
        split_toom8_32_x8(a[0], b[0]),
        split_toom8_32_x8(a[1], b[1]),
        split_toom8_32_x8(a[2], b[2]),
        split_toom8_32_x8(a[3], b[3]),
        split_toom8_32_x8(a[4], b[4]),
        split_toom8_32_x8(a[5], b[5]),
        split_toom8_32_x8(a[6], b[6]),
        split_toom8_32_x8(a[7], b[7]),
        split_toom8_32_x8(a[8], b[8]),
        split_toom8_32_x8(a[9], b[9]),
        split_toom8_32_x8(a[10], b[10]),
        split_toom8_32_x8(a[11], b[11]),
        split_toom8_32_x8(a[12], b[12]),
        split_toom8_32_x8(a[13], b[13]),
        split_toom8_32_x8(a[14], b[14]),
        split_toom8_32_x8(a[15], b[15]),
    ]
}

#[inline(always)]
fn final_pair_fold<const J0: usize>(uv0: [L; 32], uv1: [L; 32]) -> [L; 32] {
    let up = arr32!(c => L::lo_pair(uv0[c], uv1[c]));
    let neg_v1_0 = uv1[0].neg();
    let vp = arr32!(c => {
        if c == 31 - J0 {
            L::hi_pair(uv0[31], neg_v1_0)
        } else {
            L::hi_pair(uv0[(c + J0) & 31], uv1[(c + J0 + 1) & 31])
        }
    });
    let fj = arr32!(c => if c <= 31 - J0 { up[c].add(vp[c]) } else { up[c].sub(vp[c]) });
    let fj32 = arr32!(c => if c <= 31 - J0 { up[c].sub(vp[c]) } else { up[c].add(vp[c]) });
    arr32!(c => if c == 0 { fj[0].sub(fj32[31]) } else { fj[c].add(fj32[c - 1]) })
}

#[inline(always)]
fn build_p0_corr(r19: [L; 32]) -> ([L; 16], [L; 16], [U4; 32]) {
    let u31 = arr16!(k => L::lo_pair(r19[k], r19[k + 16]));
    let v31 = arr16!(k => L::hi_pair(r19[k], r19[k + 16]));

    let yv31_0 = L::hi_lo_pair(v31[15].neg(), v31[15]);
    let yv31 = arr16!(k => if k == 0 { yv31_0 } else { v31[k - 1] });
    let f63 = arr16!(k => u31[k].add(yv31[k]));

    let yf63_0 = L::hi_lo_pair(f63[15].neg(), f63[15]);
    let e = arr16!(k => f63[k].add(if k == 0 { yf63_0 } else { f63[k - 1] }));

    let corr = arr32!(c => if c < 16 {
        L::splat_lo_shr16(e[c])
    } else {
        L::splat_hi_shr16(e[c - 16])
    });

    (yv31, e, corr)
}

#[inline(always)]
fn final_pair_fold_30_packed(uv0: [L; 32], yv31: [L; 16], e: [L; 16]) -> [U4; 16] {
    let u30 = arr16!(k => L::lo_pair(uv0[k], uv0[k + 16]));
    let neg_v30 = uv0[30].neg();
    let neg_v31 = uv0[31].neg();
    let w30 = arr16!(k => if k == 0 {
        L::hi_pair(neg_v30, uv0[14])
    } else if k == 1 {
        L::hi_pair(neg_v31, uv0[15])
    } else {
        L::hi_pair(uv0[k - 2], uv0[k + 14])
    });
    let f30 = arr16!(k => u30[k].sub(w30[k]));
    let f62 = arr16!(k => u30[k].add(w30[k]));
    let neg_f62_15 = f62[15].neg();
    let out30 = arr16!(k => {
        let yf = if k == 0 {
            L::hi_lo_pair(neg_f62_15, f62[15])
        } else {
            f62[k - 1]
        };
        f30[k].add(yf)
    });

    let s31_adj = arr16!(k => e[k].sub(yv31[k].add(yv31[k])));
    arr16!(k => L::pack_interleave_shr16(out30[k], s31_adj[k]))
}

#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn compute_all(a: &[u32; 1024], b: &[u32; 1024], op: *mut u32) {
    let (a_hi, a_lo) = load_fwd_dit32_eo::<7>(a.as_ptr());
    let (b_hi, b_lo) = load_fwd_dit32_eo::<0>(b.as_ptr());
    let u_hi = dit16_inv_uv(pw_16_eo_to_uv_even(a_hi, b_hi));
    let u_lo = dit16_inv_uv(pw_16_eo_to_uv(a_lo, b_lo));

    let (r3_q3, r19) = inv_bfly32::<30>(u_hi[15], u_lo[15]);
    let (yv31, e, corr) = build_p0_corr(r19);

    macro_rules! emit_quad_h16 {
        ($q:expr, $e0:expr, $e1:expr, $e2:expr, $e3:expr) => {{
            let (r0, r16) = inv_bfly32::<$e0>(u_hi[4 * $q + 0], u_lo[4 * $q + 0]);
            let (r1, r17) = inv_bfly32::<$e1>(u_hi[4 * $q + 1], u_lo[4 * $q + 1]);
            let (r2, r18) = inv_bfly32::<$e2>(u_hi[4 * $q + 2], u_lo[4 * $q + 2]);

            let f01 = final_pair_fold::<{ 4 * $q + 0 }>(r0, r1);
            let g01 = final_pair_fold::<{ 4 * $q + 16 }>(r16, r17);

            if $q == 3 {
                let f23 = final_pair_fold::<{ 4 * $q + 2 }>(r2, r3_q3);
                for32!(c => {
                    let v = L::pack_u32x4_shr16(f01[c], f23[c]).sub(corr[c]);
                    U4::store_u32x4(op.add(32 * c + 4 * $q), v);
                });
                let p3031 = final_pair_fold_30_packed(r18, yv31, e);
                for32!(c => {
                    let base = if c < 16 {
                        L::pack_shr16_with_u32x2_lo(g01[c], p3031[c])
                    } else {
                        L::pack_shr16_with_u32x2_hi(g01[c], p3031[c - 16])
                    };
                    U4::store_u32x4(op.add(32 * c + 28), base.sub(corr[c]));
                });
            } else {
                let (r3, r19_q) = inv_bfly32::<$e3>(u_hi[4 * $q + 3], u_lo[4 * $q + 3]);
                let f23 = final_pair_fold::<{ 4 * $q + 2 }>(r2, r3);
                for32!(c => {
                    let v = L::pack_u32x4_shr16(f01[c], f23[c]).sub(corr[c]);
                    U4::store_u32x4(op.add(32 * c + 4 * $q), v);
                });
                let g23 = final_pair_fold::<{ 4 * $q + 18 }>(r18, r19_q);
                for32!(c => {
                    let v = L::pack_u32x4_shr16(g01[c], g23[c]).sub(corr[c]);
                    U4::store_u32x4(op.add(32 * c + 4 * $q + 16), v);
                });
            }
        }};
    }
    emit_quad_h16!(0, 0, 2, 4, 6);
    emit_quad_h16!(1, 8, 10, 12, 14);
    emit_quad_h16!(2, 16, 18, 20, 22);
    emit_quad_h16!(3, 24, 26, 28, 30);
}

pub fn poly_mul_nuss(a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024] {
    let mut out = MaybeUninit::<[u32; 1024]>::uninit();
    unsafe {
        compute_all(a, b, out.as_mut_ptr() as *mut u32);
        out.assume_init()
    }
}
