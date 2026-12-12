//! Exact 2-adic Nussbaumer convolution in (Z/2^64Z)[X]/(X^1024 + 1) using
//! a zero-scratch single-function register-resident shuffle-free-load
//! `(2p, 2p+1)`-lockstep forward-DIT / `(U, V)`-lockstep inverse-DIT schedule,
//! scale-8 Split-Cyclotomic-Toom-8 over S_4 = (Z/2^64Z)[y]/(y^4 + 1) combining
//! `z^8 - 1` (`8 * 51`-op `neg_mul4`), `z^4 - y^2 = (z^2 - y)(z^2 + y)` via
//! 24-mul `170`-op scale-4 `neg_mul8_x4` (Cyclotomic-Toom-4 over S_2 with fused
//! `(1 - y)` reconstruction, eliminating all `s4_shl::<2>` in the CRT step),
//! and `(1 - y)`-fused `R = 8` `neg_mul4_1my` for `(v0, c1)` (`136` ops) + `R = 9` `51`-op
//! `neg_mul4_1my_r9` for standalone `v14` (`1,419` ops, `153` `i64x2.mul`s), a specialized
//! `stage5_combine_pair_0` computing `F[1]` directly in `[L; 16]` paired layout (`-32` dead
//! `fe0` adds) feeding the `834`-op `[L; 4]`-paired scalar `split_toom8_32_x8_scalar_hi` on
//! slot `fe0` (via `y = -w^2` isomorphism and `2 * 51`-op `neg_mul4_1my_r9`), degree-62
//! `P[0]`-elimination via `F_63 = 0` with rotation-free `i32x4` floor-subtraction recovery,
//! and byte-shuffle fused `>> 16` output packing.
//!
//! Algebraic & SIMD layout:
//!   1. Fused-`<< 8` adjacent-pair load on `a` + `(2p, 2p+1)`-lockstep forward DIT
//!      over T = (Z/2^64Z)[y]/(y^32 + 1):
//!      Operand `a` is unpacked and pre-scaled by `<< 8` in one `i8x16.shuffle` per
//!      pair (`512` ops total vs `512` extends + `512` `<< 7` shifts), giving pre-shift
//!      output scale `2^8 * 8 (pointwise) * 32 (inv DFT) * 2 (final butterfly) = 2^17`.
//!      A single `>> 1` on `final_pair_fold` (`480`), `out30` (`16`), and `e` (`16`)
//!      restores exact `2^16` scale (mod `2^62`, 14 bits headroom above `2^48`) while
//!      leaving `yv31` at `2 * 2^15 = 2^16`, eliminating all `16` `yv31 << 1` shifts
//!      in `s31_adj = e - yv31` (`-16` ops/mul net!) and keeping `>> 16` output
//!      division free inside the byte-shuffle packers.
//!   2. Direct 2-lane scale-8 Split-Cyclotomic-Toom-8 over S_4 (`split_toom8_32_x8`,
//!      `1,419` ops) plus `stage5_combine_pair_0` (`F[1]` directly in `[L; 16]` paired
//!      layout, skipping dead lane `F[0]`) feeding `[L; 4]`-paired scalar
//!      `split_toom8_32_x8_scalar_hi` (`834` ops) on `fe0`:
//!      Writing `A(z) = sum_{k=0}^7 A_k(y) z^k` with `y = z^8`, `y^4 = -1` over
//!      `S_4 = (Z/2^64Z)[y]/(y^4 + 1)`, every frequency evaluates:
//!        - `z^8 - 1`: 8-point DFT `{+-1, +-y, +-y^2, +-y^3}` (`96` adds, `8 * 51`-op `neg_mul4`),
//!        - `z^4 - y^2 = (z^2 - y)(z^2 + y)`: 2-stage CRT (`32` adds, `2 * 170`-op scale-4
//!          `neg_mul8_x4`, 24 `i64x2.mul`s each — outputs `4 * (u*u', v*v')` directly so
//!          `m0_4, m1_4, ym2_4, ym3_4` are already scaled by `8` with zero `<< 2` shifts!),
//!        - `(1 - y)`-fused `z = 0`, `z = inf`, and `C_1 = A_0*B_1 + A_1*B_0`: since
//!          `v0`, `c1`, and `v14` appear in `(r0, r4)`, `(r1, r5)`, and `(r6, r2)` solely
//!          through `w_k = 8 * (1 - y) * C_k`, shared `(v0, c1)` uses `R = 8` `nm4_1my`
//!          (`136` ops, `24` muls) while standalone `v14` uses the exact `R = 9` `51`-op
//!          `(1 - y) * T_4` multiplier `neg_mul4_1my_r9` (`6` pre-a + `7` pre-b + `9` muls +
//!          `11` post, zero helpers/shifts/negs, saving `1` op vs `52`-op `R = 8`).
//!      Since `z^8 = y^4 = -1` on `z^4 - y^2`, the CRT resultant with `z^8 - 1` is `-2`
//!      (pure power of 2 — zero odd inversions, zero `v128.const`, max right-shift `>> 1`,
//!      exact mod `2^63` on all 63 frequencies!). Total per 2-lane call: `256` eval +
//!      `935` base muls (`153` `i64x2.mul`s) + `228` interp = `1,419` weighted ops
//!      (`0` negs, `0` shuffles).
//!      On slot `fe0`, `stage5_combine_pair_0` directly builds `F[1]` in `[L; 16]`
//!      `(2k, 2k+1)` paired layout (`om[2k] + (om[2k-1].1, om[2k+1].0)`), eliminating `32`
//!      dead `fe0` adds across `(a, b)`, and `split_toom8_32_x8_scalar_hi` runs `dft8_s4_l4`,
//!      `eval_z4_y2_l4` (`y = -w^2`, 0 negs), `idft8_s4_l4`, and `R0..R5` directly in
//!      2-lane `[L; 4]` while pairing the 8 DFT `neg_mul4`s into 4 calls, `(v0, c1, v14)`
//!      into 2 `51`-op `neg_mul4_1my_r9` calls (eliminating `q6d_7` and `p_mul_y_eo`), and both
//!      `(z^2 - y, z^2 + y)` branches into one `170`-op `neg_mul8_x4` (`834` ops total,
//!      exact mod `2^63`).
//!   3. Lockstep `(U, V)` inverse DIT, rotation-free `P[0]` recovery, and fused `>> 16` pack:
//!      Omitting `P[0]` shifts every `U[j]` by a uniform constant `-delta` (zero `y^j`
//!      rotation). `build_p0_corr` recovers `E = (1 + y) * f63` and broadcasts
//!      `(E >> 16) as u32` via `splat_{lo,hi}_shr16`. Since `C_tilde_j - E == 2^16 * out_j
//!      (mod 2^48)`, low 16 bits match identically and floor subtraction is bit-exact mod `2^32`.

use core::mem::MaybeUninit;
use super::{L, U4};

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
/// fusing `<< 8` pre-scaling into byte-shuffle unpacking (`SHL8 = true` on `a`, `false` on `b`).
#[inline(always)]
unsafe fn load_quad_pairs<const Q: usize, const SHL8: bool>(p: *const u32) -> ([L; 32], [L; 32]) {
    let rows = arr32!(c => {
        let v = U4::load_u32x4(p.add(32 * c + 4 * Q));
        if SHL8 { U4::unpack_pair_shl8(v) } else { U4::unpack_pair(v) }
    });
    (arr32!(c => rows[c][0]), arr32!(c => rows[c][1]))
}

#[inline(always)]
unsafe fn load_stage1_quad<const Q: usize, const Q4: usize, const SHL8: bool>(
    p: *const u32,
) -> (
    (([L; 32], [L; 32]), ([L; 32], [L; 32])),
    (([L; 32], [L; 32]), ([L; 32], [L; 32])),
) {
    let (p0, p1) = load_quad_pairs::<Q, SHL8>(p);
    let (q0, q1) = load_quad_pairs::<Q4, SHL8>(p);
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

/// Specialized Stage-5 combine for `M = 0`: computes `fe8 = (F[32], F[33])`
/// normally, and computes `F[1]` directly in `[L; 16]` `(2k, 2k+1)` paired layout
/// (`f1_paired[k] = (F[1][2k], F[1][2k+1]) = om[2k] + (om[2k-1].1, om[2k+1].0)`),
/// skipping dead lane `F[0]` and eliminating `16` `i64x2.add` ops per operand
/// (`-32` ops/mul = `-512` WORK) plus zero unpack shuffles in `split_toom8_32_x8_scalar_hi`.
#[inline(always)]
fn stage5_combine_pair_0(em: [L; 32], om: [L; 32]) -> ([L; 16], [L; 32]) {
    let neg_o31 = om[31].neg();
    let s0 = arr32!(c => L::lo_pair(em[c], om[c]));
    let s1 = arr32!(c => {
        if c == 0 {
            L::hi_pair(em[0], neg_o31)
        } else {
            L::hi_pair(em[c], om[c - 1])
        }
    });
    let fe8 = arr32!(c => s0[c].sub(s1[c]));
    let f1_paired = arr16!(k => {
        let prev = if k == 0 { neg_o31 } else { om[2 * k - 1] };
        let partner = L::hi_lo_pair(prev, om[2 * k + 1]);
        om[2 * k].add(partner)
    });
    (f1_paired, fe8)
}

/// Complete streaming load + full 32-point forward DIT DFT (`h = 1, 2, 4, 8` in `(2p, 2p+1)`
/// lockstep + `h = 16` transpose-combine) directly into `f1_paired` (`F[1]` in `[L; 16]`),
/// the 15 remaining even-`m` pairs `hi_rest`, and the 16 odd-`m` pairs `lo` in `bitrev4` order.
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn load_fwd_dit32_eo<const SHL8: bool>(
    p: *const u32,
) -> ([L; 16], [[L; 32]; 15], [[L; 32]; 16]) {
    let ((e0, o0), (e1, o1)) = load_stage1_quad::<0, 4, SHL8>(p);
    let ((e2, o2), (e3, o3)) = load_stage1_quad::<1, 5, SHL8>(p);
    let ((e4, o4), (e5, o5)) = load_stage1_quad::<2, 6, SHL8>(p);
    let ((e6, o6), (e7, o7)) = load_stage1_quad::<3, 7, SHL8>(p);

    let ev_e = dit8_pair::<0, 0, 16, 0, 8, 16, 24>([e0.0, e4.0, e2.0, e6.0, e1.0, e5.0, e3.0, e7.0]);
    let od_e = dit8_pair::<8, 4, 20, 2, 10, 18, 26>([o0.0, o4.0, o2.0, o6.0, o1.0, o5.0, o3.0, o7.0]);
    let (f1_paired, fe8) = stage5_combine_pair_0(ev_e[0], od_e[0]);
    let (fe1, fe9) = stage5_combine_pair::<2>(ev_e[1], od_e[1]);
    let (fe2, fe10) = stage5_combine_pair::<4>(ev_e[2], od_e[2]);
    let (fe3, fe11) = stage5_combine_pair::<6>(ev_e[3], od_e[3]);
    let (fe4, fe12) = stage5_combine_pair::<8>(ev_e[4], od_e[4]);
    let (fe5, fe13) = stage5_combine_pair::<10>(ev_e[5], od_e[5]);
    let (fe6, fe14) = stage5_combine_pair::<12>(ev_e[6], od_e[6]);
    let (fe7, fe15) = stage5_combine_pair::<14>(ev_e[7], od_e[7]);
    let hi_rest = [
        fe8, fe4, fe12, fe2, fe10, fe6, fe14,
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
    (f1_paired, hi_rest, lo)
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
// and exact R=8 52-op (1 - y)-fused multiplier `(1 - y) * (a * b) mod (y^4 + 1)`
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

#[inline(always)]
fn nm4_1my_pre_a(a: [L; 4]) -> [L; 8] {
    let u3 = a[0].add(a[3]);
    let u7 = a[1].add(a[2]);
    let u4 = a[0].add(a[2]);
    let u6 = a[0].sub(a[2]);
    let h0 = a[1].sub(a[2]);
    let u0 = u3.add(h0);
    let h1 = u4.sub(a[3]);
    let u1 = h1.add(a[1]);
    [u0, u1, a[1], u3, u4, a[3], u6, u7]
}

#[inline(always)]
fn nm4_1my_pre_b(b: [L; 4]) -> [L; 8] {
    let v5 = b[1].add(b[3]);
    let v6 = b[0].add(b[2]);
    let v0 = v6.sub(b[1]);
    let v3 = v5.sub(b[2]);
    let h0 = b[0].add(b[3]);
    let h1 = h0.sub(b[1]);
    let v4 = v3.add(h1);
    let v2 = b[0].add(h1);
    [v0, b[3], v2, v3, v4, v5, v6, b[0]]
}

#[inline(always)]
fn nm4_1my_post(m: [L; 8]) -> [L; 4] {
    let s0 = m[0].add(m[3]);
    let s1 = m[7].sub(m[2]);
    let s2 = m[1].add(m[7]);
    [
        s0.add(s1).sub(m[5]),
        s2.add(m[3]).sub(m[4]),
        s1.add(m[1]).add(m[5].sub(m[3])),
        s0.sub(m[7]).sub(m[6]),
    ]
}

/// Exact `R = 9`, `51`-op multiplier returning `(1 - y) * (a * b) mod (y^4 + 1)`
/// (`6` pre-a + `7` pre-b + `9` `i64x2.mul` (`27`) + `11` post = `51` weighted ops,
/// zero helpers, zero shifts, zero negs). Strictly beats `52`-op `R = 8` `neg_mul4_1my`
/// on standalone calls (`w14_raw` in `split_toom8_32_x8` and `p1, p2` in `scalar_hi`),
/// while `R = 8` (`nm4_1my_pre_{a,b}` / `nm4_1my_post`) remains optimal for fused `(w0, w1)`.
#[inline(always)]
fn neg_mul4_1my_r9(a: [L; 4], b: [L; 4]) -> [L; 4] {
    let u7 = a[0].sub(a[2]);
    let u5 = a[1].sub(a[3]);
    let u8 = a[1].add(a[3]);
    let u2 = u7.add(a[3]);
    let u3 = u8.sub(a[2]);
    let u6 = a[0].sub(u5);

    let v1 = b[1].add(b[2]);
    let v6 = b[1].sub(b[2]);
    let v3 = b[0].add(b[3]);
    let v4 = b[0].sub(b[3]);
    let v7 = b[2].add(b[3]);
    let v0 = v4.sub(v1);
    let v2 = v3.sub(v6);

    let m0 = a[1].mul(v0);
    let m1 = a[2].mul(v1);
    let m2 = u2.mul(v2);
    let m3 = u3.mul(v3);
    let m4 = a[0].mul(v4);
    let m5 = u5.mul(b[1]);
    let m6 = u6.mul(v6);
    let m7 = u7.mul(v7);
    let m8 = u8.mul(b[0]);

    let sw8 = m8.sub(m3);
    let sw7 = m7.sub(m2);
    let sw5 = m5.add(m6);
    [
        m2.add(sw5).add(sw8),
        m1.add(m3).add(sw7),
        sw8.sub(sw5).sub(m0),
        m6.sub(m4).sub(sw7),
    ]
}

#[inline(always)]
fn s2_add(x: [L; 2], y: [L; 2]) -> [L; 2] { [x[0].add(y[0]), x[1].add(y[1])] }
#[inline(always)]
fn s2_sub(x: [L; 2], y: [L; 2]) -> [L; 2] { [x[0].sub(y[0]), x[1].sub(y[1])] }
#[inline(always)]
fn s2_add_y(x: [L; 2], y: [L; 2]) -> [L; 2] { [x[0].sub(y[1]), x[1].add(y[0])] }
#[inline(always)]
fn s2_sub_y(x: [L; 2], y: [L; 2]) -> [L; 2] { [x[0].add(y[1]), x[1].sub(y[0])] }

#[inline(always)]
fn nm2_sym(a: [L; 2], b: [L; 2]) -> [L; 2] {
    let p0 = a[0].mul(b[0]);
    let p1 = a[1].mul(b[1]);
    let p2 = a[0].add(a[1]).mul(b[0].add(b[1]));
    [p0.sub(p1), p2.sub(p0).sub(p1)]
}

#[inline(always)]
fn dft4_s2(x: [[L; 2]; 4]) -> [[L; 2]; 4] {
    let s02 = s2_add(x[0], x[2]);
    let d02 = s2_sub(x[0], x[2]);
    let s13 = s2_add(x[1], x[3]);
    let d13 = s2_sub(x[1], x[3]);
    [
        s2_add(s02, s13),
        s2_add_y(d02, d13),
        s2_sub(s02, s13),
        s2_sub_y(d02, d13),
    ]
}

/// Exact 170-op scale-4 negacyclic-8 multiplier returning `4 * (a * b) mod (w^8 + 1)`
/// via Cyclotomic-Toom-4 over `S_2 = (Z/2^64Z)[y]/(y^2 + 1)` (`w^4 - 1` + fused
/// `(1 - y)` reconstruction of `{C_0, C_1, C_6}`):
/// `24` `i64x2.mul` (`72`) + `89` add/sub + `9` shl = `170` weighted ops (exact over `Z`,
/// zero right shifts, zero unary negs, zero shuffles). Eliminates all `16` `<< 2` shifts
/// in `split_toom8_32_x8` (`8` shifts saved per call -> net `162` ops vs `166` ops!).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn neg_mul8_x4(a: [L; 8], b: [L; 8]) -> [L; 8] {
    let aa = arr4!(k => [a[k], a[k + 4]]);
    let bb = arr4!(k => [b[k], b[k + 4]]);

    let ea = dft4_s2(aa);
    let eb = dft4_s2(bb);
    let e = arr4!(k => nm2_sym(ea[k], eb[k]));

    // 4-point inverse DFT over S_2 -> Q_k = 4 * (C_k + C_{k+4}) (`16` adds)
    let p0 = s2_add(e[0], e[2]);
    let p1 = s2_sub(e[0], e[2]);
    let p2 = s2_add(e[1], e[3]);
    let p3 = s2_sub(e[1], e[3]);
    let q0 = s2_add(p0, p2);
    let q2 = s2_sub(p0, p2);
    let q1 = s2_sub_y(p1, p3);
    let q3 = s2_add_y(p1, p3);

    // Fused C_0 and C_1 directly into R_0 = y*Q_0 + 4*(1-y)*C_0 and R_1 = y*Q_1 + 4*(1-y)*C_1
    // using (1 - y) * [p0 - p1, p2 - p0 - p1] = [p2 - 2*p1, p2 - 2*p0]!
    let a0s = aa[0][0].add(aa[0][1]);
    let a1s = aa[1][0].add(aa[1][1]);
    let b0s = bb[0][0].add(bb[0][1]);
    let b1s = bb[1][0].add(bb[1][1]);

    let c0_p0 = aa[0][0].mul(bb[0][0]);
    let c0_p1 = aa[0][1].mul(bb[0][1]);
    let c0_p2_4 = a0s.mul(b0s).shl::<2>();
    let r0 = [
        c0_p2_4.sub(c0_p1.shl::<3>()).sub(q0[1]),
        c0_p2_4.sub(c0_p0.shl::<3>()).add(q0[0]),
    ];

    let c1_p0 = aa[0][0].mul(bb[1][0]).add(aa[1][0].mul(bb[0][0]));
    let c1_p1 = aa[0][1].mul(bb[1][1]).add(aa[1][1].mul(bb[0][1]));
    let c1_p2_4 = a0s.mul(b1s).add(a1s.mul(b0s)).shl::<2>();
    let r1 = [
        c1_p2_4.sub(c1_p1.shl::<3>()).sub(q1[1]),
        c1_p2_4.sub(c1_p0.shl::<3>()).add(q1[0]),
    ];

    // Fused C_6 directly into R_2 = Q_2 - 4*(1-y)*C_6
    let c6_p0 = aa[3][0].mul(bb[3][0]);
    let c6_p1 = aa[3][1].mul(bb[3][1]);
    let c6_p2_4 = aa[3][0].add(aa[3][1]).mul(bb[3][0].add(bb[3][1])).shl::<2>();
    let r2 = [
        q2[0].sub(c6_p2_4).add(c6_p1.shl::<3>()),
        q2[1].sub(c6_p2_4).add(c6_p0.shl::<3>()),
    ];

    let r = [r0, r1, r2, q3];
    arr8!(k => r[k & 3][k >> 2])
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
/// (`2 * 170`-op scale-4 `neg_mul8_x4`), `(1 - y)`-fused `R = 9` `51`-op `neg_mul4_1my_r9`
/// for `w14 = (1-y)*v14` (`51` ops), and `R = 8` `nm4_1my` for `(w0, w1) = (1-y)*(v0, c1)` (`136` ops).
/// Returns `8 * (a * b) mod (z^32 + 1)`, exact mod `2^63` (zero odd inversions, zero `v128.const`).
/// Cost: `256` eval + `935` base muls (`153` `i64x2.mul`s) + `228` interp
/// = `1,419` weighted ops (`0` negs, `0` shuffles).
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
    let ru = neg_mul8_x4(ua8, ub8);
    let rv = neg_mul8_x4(va8, vb8);
    let w14_raw = neg_mul4_1my_r9(aa[7], bb[7]);

    // Fused (1-y)*v0 and (1-y)*c1 using R=8 `neg_mul4_1my` (24 muls, 136 ops)
    let ua0 = nm4_1my_pre_a(aa[0]);
    let ua1 = nm4_1my_pre_a(aa[1]);
    let vb0 = nm4_1my_pre_b(bb[0]);
    let vb1 = nm4_1my_pre_b(bb[1]);
    let w0_raw = nm4_1my_post([
        ua0[0].mul(vb0[0]),
        ua0[1].mul(vb0[1]),
        ua0[2].mul(vb0[2]),
        ua0[3].mul(vb0[3]),
        ua0[4].mul(vb0[4]),
        ua0[5].mul(vb0[5]),
        ua0[6].mul(vb0[6]),
        ua0[7].mul(vb0[7]),
    ]);
    let w1_raw = nm4_1my_post([
        ua0[0].mul(vb1[0]).add(ua1[0].mul(vb0[0])),
        ua0[1].mul(vb1[1]).add(ua1[1].mul(vb0[1])),
        ua0[2].mul(vb1[2]).add(ua1[2].mul(vb0[2])),
        ua0[3].mul(vb1[3]).add(ua1[3].mul(vb0[3])),
        ua0[4].mul(vb1[4]).add(ua1[4].mul(vb0[4])),
        ua0[5].mul(vb1[5]).add(ua1[5].mul(vb0[5])),
        ua0[6].mul(vb1[6]).add(ua1[6].mul(vb0[6])),
        ua0[7].mul(vb1[7]).add(ua1[7].mul(vb0[7])),
    ]);

    let q = idft8_s4(e);

    // Inverse CRT from (z^2 - y) and (z^2 + y) -> 8*M0, 8*M1, 8*y*M2, 8*y*M3 (`16` adds,
    // already scaled by `4 * 2 = 8` from `neg_mul8_x4` — zero `<< 2` shifts needed!)
    let m0_4 = [ru[0].add(rv[0]), ru[2].sub(rv[2]), ru[4].add(rv[4]), ru[6].sub(rv[6])];
    let m1_4 = [ru[1].add(rv[1]), ru[3].sub(rv[3]), ru[5].add(rv[5]), ru[7].sub(rv[7])];
    let ym2_4 = [ru[0].sub(rv[0]), ru[2].add(rv[2]), ru[4].sub(rv[4]), ru[6].add(rv[6])];
    let ym3_4 = [ru[1].sub(rv[1]), ru[3].add(rv[3]), ru[5].sub(rv[5]), ru[7].add(rv[7])];

    let r7 = q[7];
    let w0 = s4_shl::<3>(w0_raw);
    let r0 = s4_add_yr::<1>(w0, q[0]);

    let w14 = s4_shl::<3>(w14_raw);
    let r6 = s4_sub(q[6], w14);

    let w1 = s4_shl::<3>(w1_raw);
    let r1 = s4_add_yr::<1>(w1, q[1]);

    let q3_7 = s4_add_yr::<2>(q[3], q[7]);
    let c11_8 = s4_shr::<1>([
        q3_7[0].sub(ym3_4[1]),
        q3_7[1].sub(ym3_4[2]),
        q3_7[2].sub(ym3_4[3]),
        q3_7[3].add(ym3_4[0]),
    ]);
    let r3 = s4_add_yr::<1>(s4_sub(q[3], c11_8), c11_8);

    let q2_6 = s4_add_yr::<2>(q[2], q[6]);
    let h2 = s4_shr::<1>([
        q2_6[0].sub(ym2_4[1]),
        q2_6[1].sub(ym2_4[2]),
        q2_6[2].sub(ym2_4[3]),
        q2_6[3].add(ym2_4[0]),
    ]);
    let t2 = s4_add_yr::<2>(q[2], w14);
    let r2 = s4_add_yr::<1>(s4_sub(t2, h2), h2);

    let h4 = s4_shr::<1>(s4_add_yr::<2>(q[4], s4_add(q[0], m0_4)));
    let t4 = s4_add_yr::<2>(q[4], w0);
    let r4 = s4_add_yr::<1>(s4_sub(t4, h4), h4);

    let h5 = s4_shr::<1>(s4_add_yr::<2>(q[5], s4_add(q[1], m1_4)));
    let t5 = s4_add_yr::<2>(q[5], w1);
    let r5 = s4_add_yr::<1>(s4_sub(t5, h5), h5);

    let r = [r0, r1, r2, r3, r4, r5, r6, r7];
    arr32!(k => r[k & 7][k >> 3])
}

// ============================================================================
// Scalar `P[1]`-only scale-8 Split-Cyclotomic-Toom-8 over `S_4` in end-to-end
// `[L; 4]` `(2k, 2k+1)` pairing (`834` ops, exact mod `2^63`)
// ============================================================================

#[inline(always)]
fn p_sub(x: [L; 2], y: [L; 2]) -> [L; 2] { [x[0].sub(y[0]), x[1].sub(y[1])] }
#[inline(always)]
fn p_shl<const N: u32>(x: [L; 2]) -> [L; 2] { [x[0].shl::<N>(), x[1].shl::<N>()] }

/// 8-point forward DFT over `S_4` in `[L; 4]` `(2k, 2k+1)` pairing:
/// Stages 1–2 run shuffle-free and neg-free in `[L; 4]`; Stage 3 outputs
/// `(E01, E45, E23, E67)` directly for `neg_mul4` (`66` ops: 48 adds, 16 shuf, 2 neg).
#[inline(always)]
fn dft8_s4_l4(x01: [L; 4], x23: [L; 4], x45: [L; 4], x67: [L; 4]) -> ([L; 4], [L; 4], [L; 4], [L; 4]) {
    let s01 = s4_add(x01, x45);
    let s23 = s4_add(x23, x67);
    let d01 = s4_sub(x01, x45);
    let d23 = s4_sub(x23, x67);

    let s02_13 = s4_add(s01, s23);
    let d02_13 = s4_sub(s01, s23);
    let tp = s4_add_yr::<2>(d01, d23);
    let tm = s4_sub_yr::<2>(d01, d23);

    let a01 = arr4!(j => L::lo_pair(s02_13[j], tp[j]));
    let b01 = [
        L::hi_pair(s02_13[0], tp[3].neg()),
        L::hi_pair(s02_13[1], tp[0]),
        L::hi_pair(s02_13[2], tp[1]),
        L::hi_pair(s02_13[3], tp[2]),
    ];
    let e01 = s4_add(a01, b01);
    let e45 = s4_sub(a01, b01);

    let a23 = arr4!(j => L::lo_pair(d02_13[j], tm[j]));
    let b23 = [
        L::hi_pair(d02_13[2], tm[1]),
        L::hi_pair(d02_13[3], tm[2]),
        L::hi_pair(d02_13[0], tm[3].neg()),
        L::hi_pair(d02_13[1], tm[0]),
    ];
    let e23 = [a23[0].sub(b23[0]), a23[1].sub(b23[1]), a23[2].add(b23[2]), a23[3].add(b23[3])];
    let e67 = [a23[0].add(b23[0]), a23[1].add(b23[1]), a23[2].sub(b23[2]), a23[3].sub(b23[3])];
    (e01, e45, e23, e67)
}

/// 2-stage CRT reduction of `A(z)` mod `(z^2 - y)` (lane 0, `w = z`) and
/// `(z^2 + y)` (lane 1, `y = -w^2`) directly from `[L; 4]` `(2k, 2k+1)` pairs
/// into `[L; 8]` for `neg_mul8_x4` (`24` ops: 16 adds, 8 shuf, 0 neg).
#[inline(always)]
fn eval_z4_y2_l4(x01: [L; 4], x23: [L; 4], x45: [L; 4], x67: [L; 4]) -> [L; 8] {
    let p01 = s4_add_yr::<2>(x01, x45);
    let p23 = s4_add_yr::<2>(x23, x67);
    let u01 = s4_add_yr::<1>(p01, p23);
    let v01 = [
        p01[0].add(p23[3]),
        p23[0].sub(p01[1]),
        p01[2].sub(p23[1]),
        p23[2].sub(p01[3]),
    ];
    [
        L::lo_pair(u01[0], v01[0]),
        L::hi_pair(u01[0], v01[0]),
        L::lo_pair(u01[1], v01[1]),
        L::hi_pair(u01[1], v01[1]),
        L::lo_pair(u01[2], v01[2]),
        L::hi_pair(u01[2], v01[2]),
        L::lo_pair(u01[3], v01[3]),
        L::hi_pair(u01[3], v01[3]),
    ]
}

/// 8-point inverse DFT over `S_4` in `[L; 4]` pairing:
/// Takes `(E01, E45, E23, E67)` and outputs `(Q01, Q45, Q23, Q67)` directly
/// (`66` ops: 48 adds, 16 shuf, 2 neg).
#[inline(always)]
fn idft8_s4_l4(e01: [L; 4], e45: [L; 4], e23: [L; 4], e67: [L; 4]) -> ([L; 4], [L; 4], [L; 4], [L; 4]) {
    let pq0 = s4_add(e01, e45);
    let pq1 = s4_sub(e01, e45);
    let pq2 = s4_add(e23, e67);
    let pq3 = s4_sub(e23, e67);

    let st0 = s4_add(pq0, pq2);
    let st2 = s4_sub(pq0, pq2);
    let sr1 = s4_sub_yr::<2>(pq1, pq3);
    let sr3 = s4_add_yr::<2>(pq1, pq3);

    let s01 = arr4!(j => L::lo_pair(st0[j], sr1[j]));
    let t0_r1 = [
        L::hi_pair(st0[0], sr1[1]),
        L::hi_pair(st0[1], sr1[2]),
        L::hi_pair(st0[2], sr1[3]),
        L::hi_pair(st0[3], sr1[0].neg()),
    ];
    let q01 = s4_add(s01, t0_r1);
    let q45 = s4_sub(s01, t0_r1);

    let s23 = arr4!(j => L::lo_pair(st2[j], sr3[j]));
    let t2_r3 = [
        L::hi_pair(st2[2], sr3[3]),
        L::hi_pair(st2[3], sr3[0].neg()),
        L::hi_pair(st2[0], sr3[1]),
        L::hi_pair(st2[1], sr3[2]),
    ];
    let q23 = [s23[0].add(t2_r3[0]), s23[1].add(t2_r3[1]), s23[2].sub(t2_r3[2]), s23[3].sub(t2_r3[3])];
    let q67 = [s23[0].sub(t2_r3[0]), s23[1].sub(t2_r3[1]), s23[2].add(t2_r3[2]), s23[3].add(t2_r3[3])];
    (q01, q45, q23, q67)
}

/// Scale-8 Split-Cyclotomic-Toom-8 **scalar** negacyclic-32 multiplier for `P[1]` only
/// (reads `a`, `b` directly in `[L; 16]` `(2k, 2k+1)` paired layout from `stage5_combine_pair_0`,
/// outputs `8 * A[1] * B[1]` in lane 1, exact mod `2^63`; lane 0 (`P[0]`) is arbitrary and
/// recovered algebraically via `F_63 = 0`). Cost: `834` ops (`-32` unpack shuffles moved into
/// `stage5_combine_pair_0`, and `2 * 51`-op `neg_mul4_1my_r9` for `(p1, p2)`).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn split_toom8_32_x8_scalar_hi(a: [L; 16], b: [L; 16]) -> [L; 32] {
    let a01 = arr4!(j => a[4 * j]);
    let a23 = arr4!(j => a[4 * j + 1]);
    let a45 = arr4!(j => a[4 * j + 2]);
    let a67 = arr4!(j => a[4 * j + 3]);

    let b01 = arr4!(j => b[4 * j]);
    let b23 = arr4!(j => b[4 * j + 1]);
    let b45 = arr4!(j => b[4 * j + 2]);
    let b67 = arr4!(j => b[4 * j + 3]);

    let (ea01, ea45, ea23, ea67) = dft8_s4_l4(a01, a23, a45, a67);
    let uva8 = eval_z4_y2_l4(a01, a23, a45, a67);
    let (eb01, eb45, eb23, eb67) = dft8_s4_l4(b01, b23, b45, b67);
    let uvb8 = eval_z4_y2_l4(b01, b23, b45, b67);

    let e01 = neg_mul4(ea01, eb01);
    let e45 = neg_mul4(ea45, eb45);
    let e23 = neg_mul4(ea23, eb23);
    let e67 = neg_mul4(ea67, eb67);
    let ruv = neg_mul8_x4(uva8, uvb8);

    // P1 = (1-y)*(A0*B0, A0*B1) and P2 = (1-y)*(A7*B7, A1*B0) via R=9 51-op `neg_mul4_1my_r9`:
    // adding `p1 + p2` puts `(1-y)*c1` directly in lane 1; linear pairing `[(x0,x1),(x2,x3)]`
    // for `w14`, `r6`, and `r2` eliminates `q6d_7`, `p_mul_y_eo`, and 2 output shuffles.
    let a00 = arr4!(j => L::lo_pair(a01[j], a01[j]));
    let p1 = neg_mul4_1my_r9(a00, b01);
    let a71 = arr4!(j => L::hi_pair(a67[j], a01[j]));
    let b70 = arr4!(j => L::hi_lo_pair(b67[j], b01[j]));
    let p2 = neg_mul4_1my_r9(a71, b70);

    let p12 = s4_add(p1, p2);
    let w01 = s4_shl::<3>(arr4!(j => L::lo_hi_pair(p1[j], p12[j])));
    let w14 = p_shl::<3>([L::lo_pair(p2[0], p2[1]), L::lo_pair(p2[2], p2[3])]);

    // Inverse CRT with y = -w^2 -> 8*M01, 8*y*M23 in [L; 4] (zero negs!)
    let ru01 = arr4!(j => L::lo_pair(ruv[2 * j], ruv[2 * j + 1]));
    let rv01 = arr4!(j => L::hi_pair(ruv[2 * j], ruv[2 * j + 1]));
    let m01_4 = [
        ru01[0].add(rv01[0]),
        ru01[1].sub(rv01[1]),
        ru01[2].add(rv01[2]),
        ru01[3].sub(rv01[3]),
    ];
    let ym23_4 = [
        ru01[0].sub(rv01[0]),
        ru01[1].add(rv01[1]),
        ru01[2].sub(rv01[2]),
        ru01[3].add(rv01[3]),
    ];

    let (q01, q45, q23, q67) = idft8_s4_l4(e01, e45, e23, e67);

    // R0, R1 and R4, R5 in [L; 4]
    let r01 = s4_add_yr::<1>(w01, q01);
    let h45 = s4_shr::<1>(s4_add_yr::<2>(q45, s4_add(q01, m01_4)));
    let t45 = s4_add_yr::<2>(q45, w01);
    let r45 = s4_add_yr::<1>(s4_sub(t45, h45), h45);

    // R6 in linear `[L; 2]` pairing `[(x0, x1), (x2, x3)]`; R7 is already lane 1 of q67!
    let q6 = [L::lo_pair(q67[0], q67[1]), L::lo_pair(q67[2], q67[3])];
    let r6 = p_sub(q6, w14);

    // R2, R3: `q67` is used directly (0 shuffles!); add `y^2 * w14` to R2 in linear `[L; 2]`
    let q23_67 = s4_add_yr::<2>(q23, q67);
    let h23 = s4_shr::<1>([
        q23_67[0].sub(ym23_4[1]),
        q23_67[1].sub(ym23_4[2]),
        q23_67[2].sub(ym23_4[3]),
        q23_67[3].add(ym23_4[0]),
    ]);
    let r23_base = s4_add_yr::<1>(s4_sub(q23, h23), h23);
    let r2_base = [L::lo_pair(r23_base[0], r23_base[1]), L::lo_pair(r23_base[2], r23_base[3])];
    let r2 = [r2_base[0].sub(w14[1]), r2_base[1].add(w14[0])];

    // Assemble out[0..31] with results in lane 1 (`12` shuf; R3 in r23_base, R7 in q67)
    arr32!(k => {
        let j = k >> 3;
        match k & 7 {
            0 => L::lo_pair(r01[j], r01[j]),
            1 => r01[j],
            2 => {
                let v2 = r2[j >> 1];
                if (j & 1) == 0 { L::lo_pair(v2, v2) } else { v2 }
            }
            3 => r23_base[j],
            4 => L::lo_pair(r45[j], r45[j]),
            5 => r45[j],
            6 => {
                let v6 = r6[j >> 1];
                if (j & 1) == 0 { L::lo_pair(v6, v6) } else { v6 }
            }
            _ => q67[j],
        }
    })
}

#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn pw_16_eo_to_uv_even(
    a0: [L; 16],
    a: [[L; 32]; 15],
    b0: [L; 16],
    b: [[L; 32]; 15],
) -> [[L; 32]; 16] {
    [
        split_toom8_32_x8_scalar_hi(a0, b0),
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
    arr32!(c => if c == 0 { fj[0].sub(fj32[31]) } else { fj[c].add(fj32[c - 1]) }.shr::<1>())
}

#[inline(always)]
fn build_p0_corr(r19: [L; 32]) -> ([L; 16], [L; 16], [U4; 32]) {
    let u31 = arr16!(k => L::lo_pair(r19[k], r19[k + 16]));
    let v31 = arr16!(k => L::hi_pair(r19[k], r19[k + 16]));

    let yv31_0 = L::hi_lo_pair(v31[15].neg(), v31[15]);
    let yv31 = arr16!(k => if k == 0 { yv31_0 } else { v31[k - 1] });
    let f63 = arr16!(k => u31[k].add(yv31[k]));

    let yf63_0 = L::hi_lo_pair(f63[15].neg(), f63[15]);
    let e = arr16!(k => f63[k].add(if k == 0 { yf63_0 } else { f63[k - 1] }).shr::<1>());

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
        f30[k].add(yf).shr::<1>()
    });

    // `e` is scaled by `2^16` while `yv31` stays at `2^16 = 2 * 2^15`, so `e - yv31`
    // directly equals `((e_2 - 2*yv31) >> 1)` without shifting `yv31`!
    let s31_adj = arr16!(k => e[k].sub(yv31[k]));
    arr16!(k => L::pack_interleave_shr16(out30[k], s31_adj[k]))
}

#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn compute_all(a: &[u32; 1024], b: &[u32; 1024], op: *mut u32) {
    let (a_f1, a_hi, a_lo) = load_fwd_dit32_eo::<true>(a.as_ptr());
    let (b_f1, b_hi, b_lo) = load_fwd_dit32_eo::<false>(b.as_ptr());
    let u_hi = dit16_inv_uv(pw_16_eo_to_uv_even(a_f1, a_hi, b_f1, b_hi));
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
