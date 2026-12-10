//! Exact 2-adic Nussbaumer convolution in (Z/2^64Z)[X]/(X^1024 + 1) using
//! a zero-scratch single-function register-resident shuffle-free-load
//! `(even, odd)`-lockstep Half-DIF schedule, scale-4 7-point Cyclotomic-Toom-4
//! over S8 = (Z/2^64Z)[y]/(y^8 + 1), a 166-op mixed high-unit negacyclic-8
//! multiplier, and byte-shuffle fused `>> 8` output packing.
//!
//! Algebraic & SIMD layout:
//!   1. Shuffle-free adjacent-pair load + `(even, odd)`-lockstep forward Half-DIF
//!      over T = (Z/2^64Z)[y]/(y^32 + 1):
//!      Each operand `a` and `b` is loaded directly into 16 adjacent-digit pairs
//!      `(x[2p + 32*c], x[2p + 1 + 32*c])` via `i64x2.extend_{low,high}_i32x4_u`
//!      (`0` load shuffles, saving `512` shuffles). Stage 0 (`h = 16`) runs in
//!      adjacent-pair layout and transposes once into `(fe[m], fo[m])` lockstep
//!      (`1,024` shuffles per operand = `2,048` total), so Stages 1..4 (`h = 8,4,2,1`)
//!      run in lockstep `(even, odd)` with `0` shuffles and `0` negs and feed
//!      directly into `cyc_toom4_32_x4` with `0` post-DFT transpose shuffles.
//!   2. Direct 2-lane scale-4 7-point Cyclotomic-Toom-4 (`cyc_toom4_32_x4`):
//!      Takes `(Ae[m], Ao[m])` and `(Be[m], Bo[m])` directly (`0` transpose shuffles)
//!      and runs 32 parallel 2-slot products, each evaluating at the 7 root-of-unity
//!      points `{0, inf, 1, -1, i, -i, w}` (`w = y^2`, `i = y^4`) over
//!      `S8 = (Z/2^64Z)[y]/(y^8 + 1)` with zero odd divisions and zero eval shifts.
//!      Each of the 7 sub-products uses an exact 166-op `neg_mul8` (`27` muls + `25`
//!      pre-adds on `a` + `21` pre-adds on `b` + `39` post-adds = `166` weighted ops,
//!      constructed by outer asymmetric Gauss over `S4` combining a duplicate-vector
//!      `uniq = (8,8,8)` `neg_mul4` block on `P0` with high-unit `units = (3,4,4)`
//!      `neg_mul4` blocks on `P1, P2`), producing `(Pe[m], Po[m])` at exact scale `4`
//!      (`mod 2^63`) directly in lockstep `(U, V)` layout.
//!   3. Lockstep `(U, V)` inverse DIT + adjacent-digit `(2p, 2p+1)` final fold + free `>> 8`:
//!      Runs ONE 32-point inverse DIT DFT in lockstep (`0` shuffles, `0` negs) to obtain
//!      `(U[j][c], V[j][c])` at scale `64 * 4 = 256 = 2^8`. Adjacent digits `(2p, 2p+1)`
//!      are paired once into `i64x2` for the `h = 32` butterfly and fold `F_j + y * F_{j+32}`
//!      with ZERO right-shifts; `L::pack_u32x4_shr8` extracts `((x >> 8) as u32)` from
//!      bytes `1..4` of each little-endian `u64` lane in a single `i8x16.shuffle`, so
//!      `(2^8 * C_j) >> 8` equals `C_j` mod `2^55` and the extracted `u32` equals `C_j`
//!      mod `2^32` with only `256` total `i64x2.shr_u` ops across the entire product.

use core::mem::MaybeUninit;
use super::{L, U4};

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

/// Forward DIF butterfly `(u + v, y^E * (u - v))` on 32-element lockstep `(even, odd)` slots.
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

/// Compile-time source index for multiplying a length-32 negacyclic polynomial by `y^e` (`e mod 64`).
#[inline(always)]
const fn rot_src(c: usize, e: usize) -> usize {
    let r = e & 31;
    (c + 32 - r) & 31
}

/// Compile-time sign (`true` = negated) for multiplying a length-32 negacyclic polynomial by `y^e` (`e mod 64`).
#[inline(always)]
const fn rot_neg(c: usize, e: usize) -> bool {
    let e64 = e & 63;
    let base_neg = e64 >= 32;
    let r = e64 & 31;
    (c < r) ^ base_neg
}

/// Stage-0 (`h = 16`) HI half + transpose for adjacent digit pair `(2P, 2P+1)`:
/// outputs `(hi[2P], hi[2P+1])` in `(even, odd)` lockstep layout.
#[inline(always)]
fn stage0_hi_pair<const P: usize>(x0: [L; 32], x1: [L; 32]) -> ([L; 32], [L; 32]) {
    const { assert!(P < 8); }
    let j0 = 2 * P;
    let j1 = 2 * P + 1;

    let eh = arr32!(c => x0[c].add(x1[c]));
    let oh = arr32!(c => if c < 16 { x0[c].sub(x1[c + 16]) } else { x0[c].add(x1[c - 16]) });
    let oh_neg = arr32!(k => if k >= 31 - 2 * P { oh[k].neg() } else { oh[k] });

    let hi0 = arr32!(c => {
        let k = rot_src(c, j0);
        L::lo_pair(eh[c], if rot_neg(c, j0) { oh_neg[k] } else { oh[k] })
    });
    let hi1 = arr32!(c => {
        let k = rot_src(c, j1);
        L::hi_pair(eh[c], if rot_neg(c, j1) { oh_neg[k] } else { oh[k] })
    });
    (hi0, hi1)
}

/// Stage-0 (`h = 16`) LO half + transpose for adjacent digit pair `(2P, 2P+1)`:
/// outputs `(lo[2P], lo[2P+1])` in `(even, odd)` lockstep layout.
#[inline(always)]
fn stage0_lo_pair<const P: usize>(x0: [L; 32], x1: [L; 32]) -> ([L; 32], [L; 32]) {
    const { assert!(P < 8); }
    let j0 = 2 * P;
    let j1 = 2 * P + 1;

    let el_p = arr32!(k => x0[k].sub(x1[k]));
    let el_m = arr32!(k => x1[k].sub(x0[k]));

    let ol_add = arr32!(k => if k < 16 { x0[k].add(x1[k + 16]) } else { x0[k].sub(x1[k - 16]) });
    let ol_neg = arr32!(k => if k < 16 { ol_add[k].neg() } else { x1[k - 16].sub(x0[k]) });

    let e0 = 2 * j0;
    let e1 = 2 * j1;
    let o0 = 3 * j0;
    let o1 = 3 * j1;

    let lo0 = arr32!(c => {
        let ke = rot_src(c, e0);
        let ko = rot_src(c, o0);
        L::lo_pair(
            if rot_neg(c, e0) { el_m[ke] } else { el_p[ke] },
            if rot_neg(c, o0) { ol_neg[ko] } else { ol_add[ko] },
        )
    });
    let lo1 = arr32!(c => {
        let ke = rot_src(c, e1);
        let ko = rot_src(c, o1);
        L::hi_pair(
            if rot_neg(c, e1) { el_m[ke] } else { el_p[ke] },
            if rot_neg(c, o1) { ol_neg[ko] } else { ol_add[ko] },
        )
    });
    (lo0, lo1)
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

/// Load 4 consecutive digit slots `4Q..4Q+3` of a single operand into 2 adjacent-digit pairs
/// `((x[4Q], x[4Q+1]), (x[4Q+2], x[4Q+3]))` with zero shuffles (`32` loads + `64` extends).
#[inline(always)]
unsafe fn load_quad_pairs<const Q: usize>(p: *const u32) -> ([L; 32], [L; 32]) {
    let rows = arr32!(c => U4::unpack_pair(U4::load_u32x4(p.add(32 * c + 4 * Q))));
    (arr32!(c => rows[c][0]), arr32!(c => rows[c][1]))
}

/// Load 2 consecutive digit pairs `(2P, 2P+1)` and `(2P+16, 2P+17)` of one operand (`0` shuffles)
/// and run Stage-0 (`h = 16`) butterfly + transpose directly into `(even, odd)` lockstep.
/// Streaming the loads pair-by-pair avoids materializing a 512-register `[[L; 32]; 16]` input array.
#[inline(always)]
unsafe fn load_stage0_quad_eo<const Q: usize, const Q4: usize, const P0: usize, const P1: usize>(
    p: *const u32,
) -> (
    [L; 32], [L; 32], [L; 32], [L; 32],
    [L; 32], [L; 32], [L; 32], [L; 32],
) {
    let (p0, p1) = load_quad_pairs::<Q>(p);
    let (q0, q1) = load_quad_pairs::<Q4>(p);
    let (h0, h1) = stage0_hi_pair::<P0>(p0, q0);
    let (l0, l1) = stage0_lo_pair::<P0>(p0, q0);
    let (h2, h3) = stage0_hi_pair::<P1>(p1, q1);
    let (l2, l3) = stage0_lo_pair::<P1>(p1, q1);
    (h0, h1, h2, h3, l0, l1, l2, l3)
}

/// Complete streaming load + 32-point forward Half-DIF DFT for one operand directly into
/// `(hi[0..16], lo[0..16])` in `(even, odd)` lockstep (`256` loads, `512` extends, `1,024` shuffles).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn load_fwd_dif32_eo(p: *const u32) -> ([[L; 32]; 16], [[L; 32]; 16]) {
    let (h0, h1, h2, h3, l0, l1, l2, l3) = load_stage0_quad_eo::<0, 4, 0, 1>(p);
    let (h4, h5, h6, h7, l4, l5, l6, l7) = load_stage0_quad_eo::<1, 5, 2, 3>(p);
    let (h8, h9, h10, h11, l8, l9, l10, l11) = load_stage0_quad_eo::<2, 6, 4, 5>(p);
    let (h12, h13, h14, h15, l12, l13, l14, l15) = load_stage0_quad_eo::<3, 7, 6, 7>(p);
    let hi = dif16_eo([h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]);
    let lo = dif16_eo([l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15]);
    (hi, lo)
}

/// Stages h = 8, 4, 2, 1 of one 16-slot half of the 32-point forward DIF DFT in `(even, odd)` lockstep.
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn dif16_eo(mut a: [[L; 32]; 16]) -> [[L; 32]; 16] {
    let (t0, t8) = dif_bfly32::<0>(a[0], a[8]);
    let (t1, t9) = dif_bfly32::<4>(a[1], a[9]);
    let (t2, t10) = dif_bfly32::<8>(a[2], a[10]);
    let (t3, t11) = dif_bfly32::<12>(a[3], a[11]);
    let (t4, t12) = dif_bfly32::<16>(a[4], a[12]);
    let (t5, t13) = dif_bfly32::<20>(a[5], a[13]);
    let (t6, t14) = dif_bfly32::<24>(a[6], a[14]);
    let (t7, t15) = dif_bfly32::<28>(a[7], a[15]);
    a = [t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15];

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

    macro_rules! stage2 {
        ($base:expr) => {{
            let (t0, t2) = dif_bfly32::<0>(a[$base + 0], a[$base + 2]);
            let (t1, t3) = dif_bfly32::<16>(a[$base + 1], a[$base + 3]);
            a[$base + 0] = t0; a[$base + 2] = t2;
            a[$base + 1] = t1; a[$base + 3] = t3;
        }};
    }
    stage2!(0); stage2!(4); stage2!(8); stage2!(12);

    macro_rules! stage1 {
        ($base:expr) => {{
            let (t0, t1) = dif_bfly32::<0>(a[$base], a[$base + 1]);
            a[$base] = t0; a[$base + 1] = t1;
        }};
    }
    stage1!(0); stage1!(2); stage1!(4); stage1!(6);
    stage1!(8); stage1!(10); stage1!(12); stage1!(14);

    a
}

/// First 4 stages (`h = 1, 2, 4, 8`) of 32-point inverse DIT DFT on one 16-slot half.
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

/// Exact 166-op negacyclic-8 multiplier mod `(y^8 + 1)` over `Z/2^64Z`:
/// `27` `i64x2.mul` + `25` pre-adds on `a` + `21` pre-adds on `b` + `39` post-adds
/// = `81 + 85 = 166` weighted ops (exact over `Z`, zero shifts, zero unary negs).
/// Constructed by outer asymmetric Gauss over `S4` combining a duplicate-vector
/// `uniq = (8,8,8)` `neg_mul4` block on `P0` (`ae`, `be+bo`, `ce+co`) with two
/// high-unit `(uniq, units) = ((9,3),(9,4),(9,4))` 51-op `neg_mul4` blocks on `P1, P2`
/// (`5` non-units per raw `B`/`W` block -> `LB = 160` ops).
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

/// Evaluate `a(z) = p0(y) + p1(y) z + p2(y) z^2 + p3(y) z^3` over `S8 = (Z/2^64Z)[y]/(y^8 + 1)`
/// at the 7 root-of-unity points `{0, inf, 1, -1, i, -i, w}` where `i = y^4`, `w = y^2`.
/// Cost: `88` `i64x2.add/sub` ops, `0` shifts, `0` negs.
#[inline(always)]
fn eval_cyc_toom4(a: [L; 32]) -> [[L; 8]; 7] {
    let p0 = arr8!(j => a[4 * j + 0]);
    let p1 = arr8!(j => a[4 * j + 1]);
    let p2 = arr8!(j => a[4 * j + 2]);
    let p3 = arr8!(j => a[4 * j + 3]);

    // 4-point DFT at {1, -1, i, -i}: 64 adds
    let s02 = arr8!(j => p0[j].add(p2[j]));
    let d02 = arr8!(j => p0[j].sub(p2[j]));
    let s13 = arr8!(j => p1[j].add(p3[j]));
    let d13 = arr8!(j => p1[j].sub(p3[j]));

    let e_p1 = arr8!(j => s02[j].add(s13[j]));
    let e_m1 = arr8!(j => s02[j].sub(s13[j]));
    let e_pi = arr8!(j => if j < 4 { d02[j].sub(d13[j + 4]) } else { d02[j].add(d13[j - 4]) });
    let e_mi = arr8!(j => if j < 4 { d02[j].add(d13[j + 4]) } else { d02[j].sub(d13[j - 4]) });

    // Evaluation at w = y^2: (p0 + i*p2) + w*(p1 + i*p3): 24 adds
    let ew = arr8!(j => if j < 4 { p0[j].sub(p2[j + 4]) } else { p0[j].add(p2[j - 4]) });
    let ow = arr8!(j => if j < 4 { p1[j].sub(p3[j + 4]) } else { p1[j].add(p3[j - 4]) });
    let e_w = arr8!(j => if j < 2 { ew[j].sub(ow[j + 6]) } else { ew[j].add(ow[j - 2]) });

    [p0, p3, e_p1, e_m1, e_pi, e_mi, e_w]
}

/// Fold `lo + y * hi` in `S8 = (Z/2^64Z)[y]/(y^8 + 1)`.
#[inline(always)]
fn fold_y8(lo: [L; 8], hi: [L; 8]) -> [L; 8] {
    arr8!(j => if j == 0 { lo[0].sub(hi[7]) } else { lo[j].add(hi[j - 1]) })
}

/// Scale-4 7-point Cyclotomic-Toom-4 negacyclic-32 multiplier mod `(z^32 + 1)`.
/// Returns `4 * (a * b) mod (z^32 + 1)`, exact mod `2^63`.
/// Cost: `7 * neg_mul8` + `176` eval + `192` interp/fold (`160` adds + `24` shl + `8` shr_u).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn cyc_toom4_32_x4(a: [L; 32], b: [L; 32]) -> [L; 32] {
    let ea = eval_cyc_toom4(a);
    let eb = eval_cyc_toom4(b);

    let v0 = neg_mul8(ea[0], eb[0]);
    let v6 = neg_mul8(ea[1], eb[1]);
    let u0 = neg_mul8(ea[2], eb[2]);
    let u1 = neg_mul8(ea[3], eb[3]);
    let u2 = neg_mul8(ea[4], eb[4]);
    let u3 = neg_mul8(ea[5], eb[5]);
    let vw = neg_mul8(ea[6], eb[6]);

    // 4-point inverse DFT -> 4*(c_k + c_{k+4}), c7 = 0: 64 adds
    let p0 = arr8!(j => u0[j].add(u1[j]));
    let p1 = arr8!(j => u0[j].sub(u1[j]));
    let p2 = arr8!(j => u2[j].add(u3[j]));
    let p3 = arr8!(j => u2[j].sub(u3[j]));

    let q0 = arr8!(j => p0[j].add(p2[j])); // 4*(c0 + c4)
    let q2 = arr8!(j => p0[j].sub(p2[j])); // 4*(c2 + c6)
    // -i*p3 = [p3[4..8], -p3[0..4]]
    let q1 = arr8!(j => if j < 4 { p1[j].add(p3[j + 4]) } else { p1[j].sub(p3[j - 4]) }); // 4*(c1 + c5)
    let q3 = arr8!(j => if j < 4 { p1[j].sub(p3[j + 4]) } else { p1[j].add(p3[j - 4]) }); // 4*c3 = r3

    // Recover 4*c4, 4*c2, and fold r0, r2: 16 shl + 32 adds
    let v0_4 = arr8!(j => v0[j].shl::<2>());
    let v6_4 = arr8!(j => v6[j].shl::<2>());
    let c4_4 = arr8!(j => q0[j].sub(v0_4[j]));
    let c2_4 = arr8!(j => q2[j].sub(v6_4[j]));
    let r0 = fold_y8(v0_4, c4_4);
    let r2 = fold_y8(c2_4, v6_4);

    // Recover 4*(c5 - c1) from vw = C(w) with zero negs: 8 shl + 40 adds
    let k0 = arr8!(j => v0_4[j].sub(c4_4[j]));
    let k2 = arr8!(j => c2_4[j].sub(v6_4[j]));
    let ev = arr8!(j => if j < 4 { k0[j].sub(k2[j + 4]) } else { k0[j].add(k2[j - 4]) });
    let vw_4 = arr8!(j => vw[j].shl::<2>());
    let rem_neg = arr8!(j => ev[j].sub(vw_4[j]));
    // d51 = w_inv * rem_neg + i * q3 = 4*(c5 - c1)
    let d51 = arr8!(j => {
        if j < 4 {
            rem_neg[j + 2].sub(q3[j + 4])
        } else if j < 6 {
            rem_neg[j + 2].add(q3[j - 4])
        } else {
            q3[j - 4].sub(rem_neg[j - 6])
        }
    });

    // Fold r1 = (8*c1 + y*(8*c5)) >> 1 = 4*(c1 + y*c5) exact mod 2^63: 24 adds + 8 shr_u
    let c1_8 = arr8!(j => q1[j].sub(d51[j]));
    let c5_8 = arr8!(j => q1[j].add(d51[j]));
    let r1_8 = fold_y8(c1_8, c5_8);
    let r1 = arr8!(j => r1_8[j].shr::<1>());

    arr32!(k => match k & 3 {
        0 => r0[k >> 2],
        1 => r1[k >> 2],
        2 => r2[k >> 2],
        _ => q3[k >> 2],
    })
}

/// Pointwise layer on one 16-slot half: runs 16 parallel `(even, odd)` 2-slot products
/// directly into lockstep `(U, V)` layout for `dit16_inv_uv` (zero transpose shuffles).
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
fn pw_16_eo_to_uv(a: [[L; 32]; 16], b: [[L; 32]; 16]) -> [[L; 32]; 16] {
    [
        cyc_toom4_32_x4(a[0], b[0]),
        cyc_toom4_32_x4(a[1], b[1]),
        cyc_toom4_32_x4(a[2], b[2]),
        cyc_toom4_32_x4(a[3], b[3]),
        cyc_toom4_32_x4(a[4], b[4]),
        cyc_toom4_32_x4(a[5], b[5]),
        cyc_toom4_32_x4(a[6], b[6]),
        cyc_toom4_32_x4(a[7], b[7]),
        cyc_toom4_32_x4(a[8], b[8]),
        cyc_toom4_32_x4(a[9], b[9]),
        cyc_toom4_32_x4(a[10], b[10]),
        cyc_toom4_32_x4(a[11], b[11]),
        cyc_toom4_32_x4(a[12], b[12]),
        cyc_toom4_32_x4(a[13], b[13]),
        cyc_toom4_32_x4(a[14], b[14]),
        cyc_toom4_32_x4(a[15], b[15]),
    ]
}

/// Final h = 32 butterfly + fold `F_j + y * F_{j+32}` for adjacent digit pair `(J0, J0+1)`.
/// Leaves the scale factor `256 = 2^8` intact so `L::pack_u32x4_shr8` performs `>> 8` for free
/// inside the output packing `i8x16.shuffle`. Uses only 1 `neg` (`uv1[0].neg()`), 64 shuffles,
/// and ZERO fold shifts or shuffles.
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
    arr32!(c => if c == 0 { fj[0].sub(fj32[31]) } else { fj[c].add(fj32[c - 1]) })
}

/// Complete zero-scratch negacyclic-1024 multiplication in a single register-resident function.
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn compute_all(a: &[u32; 1024], b: &[u32; 1024], op: *mut u32) {
    let (a_hi, a_lo) = load_fwd_dif32_eo(a.as_ptr());
    let (b_hi, b_lo) = load_fwd_dif32_eo(b.as_ptr());
    let u_hi = dit16_inv_uv(pw_16_eo_to_uv(a_hi, b_hi));
    let u_lo = dit16_inv_uv(pw_16_eo_to_uv(a_lo, b_lo));

    // Final stage h = 16 of 32-point inverse DIT DFT fused directly into emit_quad!
    macro_rules! emit_quad_h16 {
        ($q:expr, $e0:expr, $e1:expr, $e2:expr, $e3:expr) => {{
            let (r0, r16) = inv_bfly32::<$e0>(u_hi[4 * $q + 0], u_lo[4 * $q + 0]);
            let (r1, r17) = inv_bfly32::<$e1>(u_hi[4 * $q + 1], u_lo[4 * $q + 1]);
            let (r2, r18) = inv_bfly32::<$e2>(u_hi[4 * $q + 2], u_lo[4 * $q + 2]);
            let (r3, r19) = inv_bfly32::<$e3>(u_hi[4 * $q + 3], u_lo[4 * $q + 3]);

            let f01 = final_pair_fold::<{ 4 * $q + 0 }>(r0, r1);
            let f23 = final_pair_fold::<{ 4 * $q + 2 }>(r2, r3);
            for32!(c => {
                U4::store_u32x4(op.add(32 * c + 4 * $q), L::pack_u32x4_shr8(f01[c], f23[c]));
            });

            let g01 = final_pair_fold::<{ 4 * $q + 16 }>(r16, r17);
            let g23 = final_pair_fold::<{ 4 * $q + 18 }>(r18, r19);
            for32!(c => {
                U4::store_u32x4(op.add(32 * c + 4 * $q + 16), L::pack_u32x4_shr8(g01[c], g23[c]));
            });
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
