//! Exact negacyclic polynomial multiplication in Z[X]/(X^1024+1) mod 2^32
//! via balanced signed 16-bit split-limb 512-point negacyclic f64x2 FFT.
//!
//! Algebraic decomposition:
//!   Each u32 coefficient x is split into balanced signed 16-bit limbs:
//!     lo = ((x as i32) << 16) >> 16                 in [-32768, 32767]
//!     hi = (x.wrapping_add(0x8000) as i32) >> 16    in [-32768, 32767]
//!   so x == lo + 2^16 * hi (mod 2^32) holds identically for all 2^32 u32 values.
//!   Writing A = A0 + 2^16 A1, B = B0 + 2^16 B1, we have mod (X^1024+1, 2^32):
//!     A * B == P + 2^16 * Q  (mod 2^32),
//!   where P = A0*B0 and Q = A0*B1 + A1*B0 in Z[X]/(X^1024+1).
//!   Every exact integer coefficient satisfies |P_k| <= 2^40 and |Q_k| <= 2^41,
//!   and the worst-case IEEE-754 f64 rounding error of the 3-stage radix-8 FFT
//!   is provably < 0.09 for P and < 0.17 for Q (both strictly < 0.5) for all inputs.
//!
//! Four-function register-resident split architecture:
//!   1) `fwd_save_a0`: runs full 512-pt forward FFT of A0 in wasm locals, saves A0.
//!   2) `fwd_b0_and_inv_p`: runs full 512-pt forward FFT of B0 in locals, saves B0,
//!      loads A0, computes P = A0 * B0 and full 512-pt inverse FFT of P in locals,
//!      and stores rounded P mod 2^32 to `out`.
//!   3) `fwd_a1_mul_b0`: runs full 512-pt forward FFT of A1 in locals, loads B0,
//!      stores Q_part = A1 * B0.
//!   4) `fwd_b1_and_inv_q`: runs full 512-pt forward FFT of B1 in locals, loads A0
//!      and Q_part, computes Q = Q_part + A0 * B1 and full 512-pt inverse FFT of Q
//!      in locals, and adds (rounded Q) << 16 into `out`.

use super::twiddles::{W0_IM, W0_RE, W1_IM, W1_RE, W2_IM, W2_RE};

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

const SQRT_1_2: f64 = core::f64::consts::FRAC_1_SQRT_2;
/// 3 * 2^60 = 0x43C8_0000_0000_0000 (ULP = 512.0 for |x| <= 2^52).
const MAGIC_512: f64 = 3458764513820540928.0;

// ---------------------------------------------------------------------------
// Two-lane f64 vector abstraction `F2`.
// ---------------------------------------------------------------------------

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
struct F2(v128);

#[cfg(target_arch = "wasm32")]
impl F2 {
    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn splat(x: f64) -> F2 {
        F2(f64x2_splat(x))
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn pair(a: f64, b: f64) -> F2 {
        F2(f64x2(a, b))
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn add(self, o: F2) -> F2 {
        F2(f64x2_add(self.0, o.0))
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn sub(self, o: F2) -> F2 {
        F2(f64x2_sub(self.0, o.0))
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn mul(self, o: F2) -> F2 {
        F2(f64x2_mul(self.0, o.0))
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn load(p: *const f64) -> F2 {
        F2(v128_load(p as *const v128))
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn store(p: *mut f64, v: F2) {
        v128_store(p as *mut v128, v.0);
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn unzip(a: F2, b: F2) -> (F2, F2) {
        (
            F2(i64x2_shuffle::<0, 2>(a.0, b.0)),
            F2(i64x2_shuffle::<1, 3>(a.0, b.0)),
        )
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn bias16() -> v128 {
        u32x4_splat(0x8000)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn unpack_lo4(p: *const u32) -> (F2, F2) {
        let x = v128_load(p as *const v128);
        let lo = i32x4_shr(i32x4_shl(x, 16), 16);
        (
            F2(f64x2_convert_low_i32x4(lo)),
            F2(f64x2_convert_low_i32x4(i64x2_shuffle::<1, 1>(lo, lo))),
        )
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn unpack_hi4(p: *const u32, bias16: v128) -> (F2, F2) {
        let x = v128_load(p as *const v128);
        let hi = i32x4_shr(i32x4_add(x, bias16), 16);
        (
            F2(f64x2_convert_low_i32x4(hi)),
            F2(f64x2_convert_low_i32x4(i64x2_shuffle::<1, 1>(hi, hi))),
        )
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn round_store4(p_out: *mut u32, p01: F2, p23: F2, magic: F2) {
        let mp01 = f64x2_add(p01.0, magic.0);
        let mp23 = f64x2_add(p23.0, magic.0);
        let pv = i32x4_shuffle::<0, 2, 4, 6>(mp01, mp23);
        v128_store(p_out as *mut v128, pv);
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    unsafe fn round_add_hi_store4(p_out: *mut u32, q01: F2, q23: F2, magic: F2) {
        let mq01 = f64x2_add(q01.0, magic.0);
        let mq23 = f64x2_add(q23.0, magic.0);
        let qv = i32x4_shuffle::<0, 2, 4, 6>(mq01, mq23);
        let pv = v128_load(p_out as *const v128);
        let out = i32x4_add(pv, i32x4_shl(qv, 16));
        v128_store(p_out as *mut v128, out);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct F2(f64, f64);

#[cfg(not(target_arch = "wasm32"))]
impl F2 {
    #[inline(always)]
    unsafe fn splat(x: f64) -> F2 {
        F2(x, x)
    }
    #[inline(always)]
    unsafe fn pair(a: f64, b: f64) -> F2 {
        F2(a, b)
    }
    #[inline(always)]
    unsafe fn add(self, o: F2) -> F2 {
        F2(self.0 + o.0, self.1 + o.1)
    }
    #[inline(always)]
    unsafe fn sub(self, o: F2) -> F2 {
        F2(self.0 - o.0, self.1 - o.1)
    }
    #[inline(always)]
    unsafe fn mul(self, o: F2) -> F2 {
        F2(self.0 * o.0, self.1 * o.1)
    }
    #[inline(always)]
    unsafe fn load(p: *const f64) -> F2 {
        F2(*p, *p.add(1))
    }
    #[inline(always)]
    unsafe fn store(p: *mut f64, v: F2) {
        *p = v.0;
        *p.add(1) = v.1;
    }
    #[inline(always)]
    unsafe fn unzip(a: F2, b: F2) -> (F2, F2) {
        (F2(a.0, b.0), F2(a.1, b.1))
    }
    #[inline(always)]
    unsafe fn bias16() -> u32 {
        0x8000
    }
    #[inline(always)]
    unsafe fn unpack_lo4(p: *const u32) -> (F2, F2) {
        let lo = |v: u32| -> f64 { (((v as i32) << 16) >> 16) as f64 };
        (F2(lo(*p), lo(*p.add(1))), F2(lo(*p.add(2)), lo(*p.add(3))))
    }
    #[inline(always)]
    unsafe fn unpack_hi4(p: *const u32, _bias16: u32) -> (F2, F2) {
        let hi = |v: u32| -> f64 { ((v.wrapping_add(0x8000) as i32) >> 16) as f64 };
        (F2(hi(*p), hi(*p.add(1))), F2(hi(*p.add(2)), hi(*p.add(3))))
    }
    #[inline(always)]
    unsafe fn round_store4(p_out: *mut u32, p01: F2, p23: F2, magic: F2) {
        *p_out = (p01.0 + magic.0).to_bits() as u32;
        *p_out.add(1) = (p01.1 + magic.0).to_bits() as u32;
        *p_out.add(2) = (p23.0 + magic.0).to_bits() as u32;
        *p_out.add(3) = (p23.1 + magic.0).to_bits() as u32;
    }
    #[inline(always)]
    unsafe fn round_add_hi_store4(p_out: *mut u32, q01: F2, q23: F2, magic: F2) {
        let q0 = (q01.0 + magic.0).to_bits() as u32;
        let q1 = (q01.1 + magic.0).to_bits() as u32;
        let q2 = (q23.0 + magic.0).to_bits() as u32;
        let q3 = (q23.1 + magic.0).to_bits() as u32;
        *p_out = (*p_out).wrapping_add(q0 << 16);
        *p_out.add(1) = (*p_out.add(1)).wrapping_add(q1 << 16);
        *p_out.add(2) = (*p_out.add(2)).wrapping_add(q2 << 16);
        *p_out.add(3) = (*p_out.add(3)).wrapping_add(q3 << 16);
    }
}

#[repr(align(16))]
struct AlignedBuf {
    data: [f64; 512],
}

pub struct FftPlan {
    a0r: Box<AlignedBuf>,
    a0i: Box<AlignedBuf>,
    b0r: Box<AlignedBuf>,
    b0i: Box<AlignedBuf>,
}

fn zbuf() -> Box<AlignedBuf> {
    Box::new(AlignedBuf { data: [0.0; 512] })
}

impl FftPlan {
    pub fn new() -> Self {
        FftPlan {
            a0r: zbuf(),
            a0i: zbuf(),
            b0r: zbuf(),
            b0i: zbuf(),
        }
    }
}

#[inline(always)]
unsafe fn cmul(ar: F2, ai: F2, br: F2, bi: F2) -> (F2, F2) {
    (ar.mul(br).sub(ai.mul(bi)), ar.mul(bi).add(ai.mul(br)))
}

#[inline(always)]
unsafe fn cmul_conj(ar: F2, ai: F2, br: F2, bi: F2) -> (F2, F2) {
    (ar.mul(br).add(ai.mul(bi)), ai.mul(br).sub(ar.mul(bi)))
}

type Vec8 = (F2, F2, F2, F2, F2, F2, F2, F2);
type C8 = (Vec8, Vec8);
type Dif64Out = (C8, C8, C8, C8, C8, C8, C8, C8);
type Full512 = (
    C8, C8, C8, C8, C8, C8, C8, C8,
    C8, C8, C8, C8, C8, C8, C8, C8,
    C8, C8, C8, C8, C8, C8, C8, C8,
    C8, C8, C8, C8, C8, C8, C8, C8,
);

#[inline(always)]
unsafe fn dft8_core(
    t0r: F2, t0i: F2, t1r: F2, t1i: F2, t2r: F2, t2i: F2, t3r: F2, t3i: F2,
    t4r: F2, t4i: F2, t5r: F2, t5i: F2, t6r: F2, t6i: F2, t7r: F2, t7i: F2,
    s12: F2,
) -> C8 {
    let a0r = t0r.add(t4r); let a0i = t0i.add(t4i);
    let b0r = t0r.sub(t4r); let b0i = t0i.sub(t4i);
    let a1r = t1r.add(t5r); let a1i = t1i.add(t5i);
    let b1r = t1r.sub(t5r); let b1i = t1i.sub(t5i);
    let a2r = t2r.add(t6r); let a2i = t2i.add(t6i);
    let b2r = t2r.sub(t6r); let b2i = t2i.sub(t6i);
    let a3r = t3r.add(t7r); let a3i = t3i.add(t7i);
    let b3r = t3r.sub(t7r); let b3i = t3i.sub(t7i);

    let e0r = a0r.add(a2r); let e0i = a0i.add(a2i);
    let e1r = a0r.sub(a2r); let e1i = a0i.sub(a2i);
    let e2r = a1r.add(a3r); let e2i = a1i.add(a3i);
    let e3r = a1r.sub(a3r); let e3i = a1i.sub(a3i);

    let y0r = e0r.add(e2r); let y0i = e0i.add(e2i);
    let y1r = e0r.sub(e2r); let y1i = e0i.sub(e2i);
    let y2r = e1r.sub(e3i); let y2i = e1i.add(e3r);
    let y3r = e1r.add(e3i); let y3i = e1i.sub(e3r);

    let q1r = b1r.sub(b1i).mul(s12);
    let q1i = b1r.add(b1i).mul(s12);
    let o0r = b0r.sub(b2i); let o0i = b0i.add(b2r);
    let o1r = b0r.add(b2i); let o1i = b0i.sub(b2r);
    let q3r = b3r.add(b3i).mul(s12);
    let q3i = b3r.sub(b3i).mul(s12);
    let o2r = q1r.sub(q3r); let o2i = q1i.add(q3i);
    let o3r = q1r.add(q3r); let o3i = q1i.sub(q3i);

    let y4r = o0r.add(o2r); let y4i = o0i.add(o2i);
    let y5r = o0r.sub(o2r); let y5i = o0i.sub(o2i);
    let y6r = o1r.sub(o3i); let y6i = o1i.add(o3r);
    let y7r = o1r.add(o3i); let y7i = o1i.sub(o3r);

    ((y0r, y1r, y2r, y3r, y4r, y5r, y6r, y7r), (y0i, y1i, y2i, y3i, y4i, y5i, y6i, y7i))
}

#[inline(always)]
unsafe fn idft8_core(
    y0r: F2, y0i: F2, y1r: F2, y1i: F2, y2r: F2, y2i: F2, y3r: F2, y3i: F2,
    y4r: F2, y4i: F2, y5r: F2, y5i: F2, y6r: F2, y6i: F2, y7r: F2, y7i: F2,
    s12: F2, ns12: F2,
) -> C8 {
    let e0r = y0r.add(y1r); let e0i = y0i.add(y1i);
    let e2r = y0r.sub(y1r); let e2i = y0i.sub(y1i);
    let e1r = y2r.add(y3r); let e1i = y2i.add(y3i);
    let e3r = y2i.sub(y3i); let e3i = y3r.sub(y2r);

    let a0r = e0r.add(e1r); let a0i = e0i.add(e1i);
    let a2r = e0r.sub(e1r); let a2i = e0i.sub(e1i);
    let a1r = e2r.add(e3r); let a1i = e2i.add(e3i);
    let a3r = e2r.sub(e3r); let a3i = e2i.sub(e3i);

    let o0r = y4r.add(y5r); let o0i = y4i.add(y5i);
    let o2r = y4r.sub(y5r); let o2i = y4i.sub(y5i);
    let o1r = y6r.add(y7r); let o1i = y6i.add(y7i);
    let o3r = y6i.sub(y7i); let o3i = y7r.sub(y6r);

    let b0r = o0r.add(o1r); let b0i = o0i.add(o1i);
    let b2r = o0i.sub(o1i); let b2i = o1r.sub(o0r);
    let q1r = o2r.add(o3r); let q1i = o2i.add(o3i);
    let q3r = o2r.sub(o3r); let q3i = o2i.sub(o3i);
    let b1r = q1r.add(q1i).mul(s12);
    let b1i = q1i.sub(q1r).mul(s12);
    let b3r = q3i.sub(q3r).mul(s12);
    let b3i = q3r.add(q3i).mul(ns12);

    let t0r = a0r.add(b0r); let t0i = a0i.add(b0i);
    let t4r = a0r.sub(b0r); let t4i = a0i.sub(b0i);
    let t1r = a1r.add(b1r); let t1i = a1i.add(b1i);
    let t5r = a1r.sub(b1r); let t5i = a1i.sub(b1i);
    let t2r = a2r.add(b2r); let t2i = a2i.add(b2i);
    let t6r = a2r.sub(b2r); let t6i = a2i.sub(b2i);
    let t3r = a3r.add(b3r); let t3i = a3i.add(b3i);
    let t7r = a3r.sub(b3r); let t7i = a3i.sub(b3i);

    ((t0r, t1r, t2r, t3r, t4r, t5r, t6r, t7r), (t0i, t1i, t2i, t3i, t4i, t5i, t6i, t7i))
}

#[inline(always)]
unsafe fn radix8_dif_w0(xr: Vec8, xi: Vec8, s12: F2) -> C8 {
    let (t1r, t1i) = cmul(xr.1, xi.1, F2::splat(W0_RE[0]), F2::splat(W0_IM[0]));
    let (t2r, t2i) = cmul(xr.2, xi.2, F2::splat(W0_RE[1]), F2::splat(W0_IM[1]));
    let (t3r, t3i) = cmul(xr.3, xi.3, F2::splat(W0_RE[2]), F2::splat(W0_IM[2]));
    let t4r = xr.4.sub(xi.4).mul(s12);
    let t4i = xr.4.add(xi.4).mul(s12);
    let (t5r, t5i) = cmul(xr.5, xi.5, F2::splat(W0_RE[4]), F2::splat(W0_IM[4]));
    let (t6r, t6i) = cmul(xr.6, xi.6, F2::splat(W0_RE[5]), F2::splat(W0_IM[5]));
    let (t7r, t7i) = cmul(xr.7, xi.7, F2::splat(W0_RE[6]), F2::splat(W0_IM[6]));
    dft8_core(
        xr.0, xi.0, t1r, t1i, t2r, t2i, t3r, t3i,
        t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i, s12,
    )
}

#[inline(always)]
unsafe fn radix8_dif_w1<const C1: usize>(xr: Vec8, xi: Vec8, s12: F2) -> C8 {
    let (t1r, t1i) = cmul(xr.1, xi.1, F2::splat(W1_RE[C1][0]), F2::splat(W1_IM[C1][0]));
    let (t2r, t2i) = cmul(xr.2, xi.2, F2::splat(W1_RE[C1][1]), F2::splat(W1_IM[C1][1]));
    let (t3r, t3i) = cmul(xr.3, xi.3, F2::splat(W1_RE[C1][2]), F2::splat(W1_IM[C1][2]));
    let (t4r, t4i) = cmul(xr.4, xi.4, F2::splat(W1_RE[C1][3]), F2::splat(W1_IM[C1][3]));
    let (t5r, t5i) = cmul(xr.5, xi.5, F2::splat(W1_RE[C1][4]), F2::splat(W1_IM[C1][4]));
    let (t6r, t6i) = cmul(xr.6, xi.6, F2::splat(W1_RE[C1][5]), F2::splat(W1_IM[C1][5]));
    let (t7r, t7i) = cmul(xr.7, xi.7, F2::splat(W1_RE[C1][6]), F2::splat(W1_IM[C1][6]));
    dft8_core(
        xr.0, xi.0, t1r, t1i, t2r, t2i, t3r, t3i,
        t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i, s12,
    )
}

#[inline(always)]
unsafe fn radix8_dit_w0(yr: Vec8, yi: Vec8, s12: F2, ns12: F2) -> C8 {
    let (tr, ti) = idft8_core(
        yr.0, yi.0, yr.1, yi.1, yr.2, yi.2, yr.3, yi.3,
        yr.4, yi.4, yr.5, yi.5, yr.6, yi.6, yr.7, yi.7, s12, ns12,
    );
    let (x1r, x1i) = cmul_conj(tr.1, ti.1, F2::splat(W0_RE[0]), F2::splat(W0_IM[0]));
    let (x2r, x2i) = cmul_conj(tr.2, ti.2, F2::splat(W0_RE[1]), F2::splat(W0_IM[1]));
    let (x3r, x3i) = cmul_conj(tr.3, ti.3, F2::splat(W0_RE[2]), F2::splat(W0_IM[2]));
    let x4r = tr.4.add(ti.4).mul(s12);
    let x4i = ti.4.sub(tr.4).mul(s12);
    let (x5r, x5i) = cmul_conj(tr.5, ti.5, F2::splat(W0_RE[4]), F2::splat(W0_IM[4]));
    let (x6r, x6i) = cmul_conj(tr.6, ti.6, F2::splat(W0_RE[5]), F2::splat(W0_IM[5]));
    let (x7r, x7i) = cmul_conj(tr.7, ti.7, F2::splat(W0_RE[6]), F2::splat(W0_IM[6]));
    ((tr.0, x1r, x2r, x3r, x4r, x5r, x6r, x7r), (ti.0, x1i, x2i, x3i, x4i, x5i, x6i, x7i))
}

#[inline(always)]
unsafe fn radix8_dit_w1<const C1: usize>(yr: Vec8, yi: Vec8, s12: F2, ns12: F2) -> C8 {
    let (tr, ti) = idft8_core(
        yr.0, yi.0, yr.1, yi.1, yr.2, yi.2, yr.3, yi.3,
        yr.4, yi.4, yr.5, yi.5, yr.6, yi.6, yr.7, yi.7, s12, ns12,
    );
    let (x1r, x1i) = cmul_conj(tr.1, ti.1, F2::splat(W1_RE[C1][0]), F2::splat(W1_IM[C1][0]));
    let (x2r, x2i) = cmul_conj(tr.2, ti.2, F2::splat(W1_RE[C1][1]), F2::splat(W1_IM[C1][1]));
    let (x3r, x3i) = cmul_conj(tr.3, ti.3, F2::splat(W1_RE[C1][2]), F2::splat(W1_IM[C1][2]));
    let (x4r, x4i) = cmul_conj(tr.4, ti.4, F2::splat(W1_RE[C1][3]), F2::splat(W1_IM[C1][3]));
    let (x5r, x5i) = cmul_conj(tr.5, ti.5, F2::splat(W1_RE[C1][4]), F2::splat(W1_IM[C1][4]));
    let (x6r, x6i) = cmul_conj(tr.6, ti.6, F2::splat(W1_RE[C1][5]), F2::splat(W1_IM[C1][5]));
    let (x7r, x7i) = cmul_conj(tr.7, ti.7, F2::splat(W1_RE[C1][6]), F2::splat(W1_IM[C1][6]));
    ((tr.0, x1r, x2r, x3r, x4r, x5r, x6r, x7r), (ti.0, x1i, x2i, x3i, x4i, x5i, x6i, x7i))
}

#[inline(always)]
unsafe fn radix8_dif_w2<const B: usize>(xr: Vec8, xi: Vec8, s12: F2) -> C8 {
    let (t1r, t1i) = cmul(xr.1, xi.1, F2::pair(W2_RE[B][0][0], W2_RE[B][0][1]), F2::pair(W2_IM[B][0][0], W2_IM[B][0][1]));
    let (t2r, t2i) = cmul(xr.2, xi.2, F2::pair(W2_RE[B][1][0], W2_RE[B][1][1]), F2::pair(W2_IM[B][1][0], W2_IM[B][1][1]));
    let (t3r, t3i) = cmul(xr.3, xi.3, F2::pair(W2_RE[B][2][0], W2_RE[B][2][1]), F2::pair(W2_IM[B][2][0], W2_IM[B][2][1]));
    let (t4r, t4i) = cmul(xr.4, xi.4, F2::pair(W2_RE[B][3][0], W2_RE[B][3][1]), F2::pair(W2_IM[B][3][0], W2_IM[B][3][1]));
    let (t5r, t5i) = cmul(xr.5, xi.5, F2::pair(W2_RE[B][4][0], W2_RE[B][4][1]), F2::pair(W2_IM[B][4][0], W2_IM[B][4][1]));
    let (t6r, t6i) = cmul(xr.6, xi.6, F2::pair(W2_RE[B][5][0], W2_RE[B][5][1]), F2::pair(W2_IM[B][5][0], W2_IM[B][5][1]));
    let (t7r, t7i) = cmul(xr.7, xi.7, F2::pair(W2_RE[B][6][0], W2_RE[B][6][1]), F2::pair(W2_IM[B][6][0], W2_IM[B][6][1]));
    dft8_core(
        xr.0, xi.0, t1r, t1i, t2r, t2i, t3r, t3i,
        t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i, s12,
    )
}

#[inline(always)]
unsafe fn radix8_dit_w2<const B: usize>(yr: Vec8, yi: Vec8, s12: F2, ns12: F2) -> C8 {
    let (tr, ti) = idft8_core(
        yr.0, yi.0, yr.1, yi.1, yr.2, yi.2, yr.3, yi.3,
        yr.4, yi.4, yr.5, yi.5, yr.6, yi.6, yr.7, yi.7, s12, ns12,
    );
    let (x1r, x1i) = cmul_conj(tr.1, ti.1, F2::pair(W2_RE[B][0][0], W2_RE[B][0][1]), F2::pair(W2_IM[B][0][0], W2_IM[B][0][1]));
    let (x2r, x2i) = cmul_conj(tr.2, ti.2, F2::pair(W2_RE[B][1][0], W2_RE[B][1][1]), F2::pair(W2_IM[B][1][0], W2_IM[B][1][1]));
    let (x3r, x3i) = cmul_conj(tr.3, ti.3, F2::pair(W2_RE[B][2][0], W2_RE[B][2][1]), F2::pair(W2_IM[B][2][0], W2_IM[B][2][1]));
    let (x4r, x4i) = cmul_conj(tr.4, ti.4, F2::pair(W2_RE[B][3][0], W2_RE[B][3][1]), F2::pair(W2_IM[B][3][0], W2_IM[B][3][1]));
    let (x5r, x5i) = cmul_conj(tr.5, ti.5, F2::pair(W2_RE[B][4][0], W2_RE[B][4][1]), F2::pair(W2_IM[B][4][0], W2_IM[B][4][1]));
    let (x6r, x6i) = cmul_conj(tr.6, ti.6, F2::pair(W2_RE[B][5][0], W2_RE[B][5][1]), F2::pair(W2_IM[B][5][0], W2_IM[B][5][1]));
    let (x7r, x7i) = cmul_conj(tr.7, ti.7, F2::pair(W2_RE[B][6][0], W2_RE[B][6][1]), F2::pair(W2_IM[B][6][0], W2_IM[B][6][1]));
    ((tr.0, x1r, x2r, x3r, x4r, x5r, x6r, x7r), (ti.0, x1i, x2i, x3i, x4i, x5i, x6i, x7i))
}

#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn dif64_pure(
    r0: Vec8, i0: Vec8, r1: Vec8, i1: Vec8, r2: Vec8, i2: Vec8, r3: Vec8, i3: Vec8,
    r4: Vec8, i4: Vec8, r5: Vec8, i5: Vec8, r6: Vec8, i6: Vec8, r7: Vec8, i7: Vec8,
    s12: F2,
) -> Dif64Out {
    let (s0r, s0i) = radix8_dif_w0(r0, i0, s12);
    let (s1r, s1i) = radix8_dif_w0(r1, i1, s12);
    let (s2r, s2i) = radix8_dif_w0(r2, i2, s12);
    let (s3r, s3i) = radix8_dif_w0(r3, i3, s12);
    let (s4r, s4i) = radix8_dif_w0(r4, i4, s12);
    let (s5r, s5i) = radix8_dif_w0(r5, i5, s12);
    let (s6r, s6i) = radix8_dif_w0(r6, i6, s12);
    let (s7r, s7i) = radix8_dif_w0(r7, i7, s12);

    macro_rules! do_c1 {
        ($c1:expr, $f:tt) => {{
            let (yr, yi) = radix8_dif_w1::<$c1>(
                (s0r.$f, s1r.$f, s2r.$f, s3r.$f, s4r.$f, s5r.$f, s6r.$f, s7r.$f),
                (s0i.$f, s1i.$f, s2i.$f, s3i.$f, s4i.$f, s5i.$f, s6i.$f, s7i.$f),
                s12,
            );
            let (r0, r1) = F2::unzip(yr.0, yr.1);
            let (r2, r3) = F2::unzip(yr.2, yr.3);
            let (r4, r5) = F2::unzip(yr.4, yr.5);
            let (r6, r7) = F2::unzip(yr.6, yr.7);
            let (i0, i1) = F2::unzip(yi.0, yi.1);
            let (i2, i3) = F2::unzip(yi.2, yi.3);
            let (i4, i5) = F2::unzip(yi.4, yi.5);
            let (i6, i7) = F2::unzip(yi.6, yi.7);
            ((r0, r1, r2, r3, r4, r5, r6, r7), (i0, i1, i2, i3, i4, i5, i6, i7))
        }};
    }
    (
        do_c1!(0, 0), do_c1!(1, 1), do_c1!(2, 2), do_c1!(3, 3),
        do_c1!(4, 4), do_c1!(5, 5), do_c1!(6, 6), do_c1!(7, 7),
    )
}

#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn dit64_pure(d: Dif64Out, s12: F2, ns12: F2) -> Dif64Out {
    macro_rules! inv_c1 {
        ($c1:expr, $blk:expr) => {{
            let (yr, yi) = $blk;
            let (r0, r1) = F2::unzip(yr.0, yr.1);
            let (r2, r3) = F2::unzip(yr.2, yr.3);
            let (r4, r5) = F2::unzip(yr.4, yr.5);
            let (r6, r7) = F2::unzip(yr.6, yr.7);
            let (i0, i1) = F2::unzip(yi.0, yi.1);
            let (i2, i3) = F2::unzip(yi.2, yi.3);
            let (i4, i5) = F2::unzip(yi.4, yi.5);
            let (i6, i7) = F2::unzip(yi.6, yi.7);
            radix8_dit_w1::<$c1>((r0, r1, r2, r3, r4, r5, r6, r7), (i0, i1, i2, i3, i4, i5, i6, i7), s12, ns12)
        }};
    }
    let (s0r, s0i) = inv_c1!(0, d.0);
    let (s1r, s1i) = inv_c1!(1, d.1);
    let (s2r, s2i) = inv_c1!(2, d.2);
    let (s3r, s3i) = inv_c1!(3, d.3);
    let (s4r, s4i) = inv_c1!(4, d.4);
    let (s5r, s5i) = inv_c1!(5, d.5);
    let (s6r, s6i) = inv_c1!(6, d.6);
    let (s7r, s7i) = inv_c1!(7, d.7);

    macro_rules! inv_k {
        ($f:tt) => {{
            radix8_dit_w0(
                (s0r.$f, s1r.$f, s2r.$f, s3r.$f, s4r.$f, s5r.$f, s6r.$f, s7r.$f),
                (s0i.$f, s1i.$f, s2i.$f, s3i.$f, s4i.$f, s5i.$f, s6i.$f, s7i.$f),
                s12, ns12,
            )
        }};
    }
    (
        inv_k!(0), inv_k!(1), inv_k!(2), inv_k!(3),
        inv_k!(4), inv_k!(5), inv_k!(6), inv_k!(7),
    )
}

#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn fwd512_limb<const HI: bool>(src: &[u32; 1024], s12: F2) -> Full512 {
    let bias16 = F2::bias16();
    let sp = src.as_ptr();

    macro_rules! load_half {
        ($r4:expr) => {{
            macro_rules! load_col {
                ($k:expr) => {{
                    let (a0r, b0r) = if HI { F2::unpack_hi4(sp.add($r4 + ($k) * 8), bias16) } else { F2::unpack_lo4(sp.add($r4 + ($k) * 8)) };
                    let (a0i, b0i) = if HI { F2::unpack_hi4(sp.add(512 + $r4 + ($k) * 8), bias16) } else { F2::unpack_lo4(sp.add(512 + $r4 + ($k) * 8)) };
                    let (a1r, b1r) = if HI { F2::unpack_hi4(sp.add($r4 + ($k + 8) * 8), bias16) } else { F2::unpack_lo4(sp.add($r4 + ($k + 8) * 8)) };
                    let (a1i, b1i) = if HI { F2::unpack_hi4(sp.add(512 + $r4 + ($k + 8) * 8), bias16) } else { F2::unpack_lo4(sp.add(512 + $r4 + ($k + 8) * 8)) };
                    let (a2r, b2r) = if HI { F2::unpack_hi4(sp.add($r4 + ($k + 16) * 8), bias16) } else { F2::unpack_lo4(sp.add($r4 + ($k + 16) * 8)) };
                    let (a2i, b2i) = if HI { F2::unpack_hi4(sp.add(512 + $r4 + ($k + 16) * 8), bias16) } else { F2::unpack_lo4(sp.add(512 + $r4 + ($k + 16) * 8)) };
                    let (a3r, b3r) = if HI { F2::unpack_hi4(sp.add($r4 + ($k + 24) * 8), bias16) } else { F2::unpack_lo4(sp.add($r4 + ($k + 24) * 8)) };
                    let (a3i, b3i) = if HI { F2::unpack_hi4(sp.add(512 + $r4 + ($k + 24) * 8), bias16) } else { F2::unpack_lo4(sp.add(512 + $r4 + ($k + 24) * 8)) };
                    let (a4r, b4r) = if HI { F2::unpack_hi4(sp.add($r4 + ($k + 32) * 8), bias16) } else { F2::unpack_lo4(sp.add($r4 + ($k + 32) * 8)) };
                    let (a4i, b4i) = if HI { F2::unpack_hi4(sp.add(512 + $r4 + ($k + 32) * 8), bias16) } else { F2::unpack_lo4(sp.add(512 + $r4 + ($k + 32) * 8)) };
                    let (a5r, b5r) = if HI { F2::unpack_hi4(sp.add($r4 + ($k + 40) * 8), bias16) } else { F2::unpack_lo4(sp.add($r4 + ($k + 40) * 8)) };
                    let (a5i, b5i) = if HI { F2::unpack_hi4(sp.add(512 + $r4 + ($k + 40) * 8), bias16) } else { F2::unpack_lo4(sp.add(512 + $r4 + ($k + 40) * 8)) };
                    let (a6r, b6r) = if HI { F2::unpack_hi4(sp.add($r4 + ($k + 48) * 8), bias16) } else { F2::unpack_lo4(sp.add($r4 + ($k + 48) * 8)) };
                    let (a6i, b6i) = if HI { F2::unpack_hi4(sp.add(512 + $r4 + ($k + 48) * 8), bias16) } else { F2::unpack_lo4(sp.add(512 + $r4 + ($k + 48) * 8)) };
                    let (a7r, b7r) = if HI { F2::unpack_hi4(sp.add($r4 + ($k + 56) * 8), bias16) } else { F2::unpack_lo4(sp.add($r4 + ($k + 56) * 8)) };
                    let (a7i, b7i) = if HI { F2::unpack_hi4(sp.add(512 + $r4 + ($k + 56) * 8), bias16) } else { F2::unpack_lo4(sp.add(512 + $r4 + ($k + 56) * 8)) };
                    (
                        (a0r, a1r, a2r, a3r, a4r, a5r, a6r, a7r),
                        (a0i, a1i, a2i, a3i, a4i, a5i, a6i, a7i),
                        (b0r, b1r, b2r, b3r, b4r, b5r, b6r, b7r),
                        (b0i, b1i, b2i, b3i, b4i, b5i, b6i, b7i),
                    )
                }};
            }
            let (a0r, a0i, b0r, b0i) = load_col!(0);
            let (a1r, a1i, b1r, b1i) = load_col!(1);
            let (a2r, a2i, b2r, b2i) = load_col!(2);
            let (a3r, a3i, b3r, b3i) = load_col!(3);
            let (a4r, a4i, b4r, b4i) = load_col!(4);
            let (a5r, a5i, b5r, b5i) = load_col!(5);
            let (a6r, a6i, b6r, b6i) = load_col!(6);
            let (a7r, a7i, b7r, b7i) = load_col!(7);
            (
                dif64_pure(a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i, a4r, a4i, a5r, a5i, a6r, a6i, a7r, a7i, s12),
                dif64_pure(b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i, b4r, b4i, b5r, b5i, b6r, b6i, b7r, b7i, s12),
            )
        }};
    }

    let (d0, d1) = load_half!(0);
    let (d2, d3) = load_half!(4);

    macro_rules! st3 {
        ($c1:tt, $b:literal, $f0:tt, $f1:tt) => {{
            let xr = ((d0.$c1).0.$f0, (d0.$c1).0.$f1, (d1.$c1).0.$f0, (d1.$c1).0.$f1,
                      (d2.$c1).0.$f0, (d2.$c1).0.$f1, (d3.$c1).0.$f0, (d3.$c1).0.$f1);
            let xi = ((d0.$c1).1.$f0, (d0.$c1).1.$f1, (d1.$c1).1.$f0, (d1.$c1).1.$f1,
                      (d2.$c1).1.$f0, (d2.$c1).1.$f1, (d3.$c1).1.$f0, (d3.$c1).1.$f1);
            radix8_dif_w2::<$b>(xr, xi, s12)
        }};
    }

    (
        st3!(0,  0, 0, 1), st3!(0,  1, 2, 3), st3!(0,  2, 4, 5), st3!(0,  3, 6, 7),
        st3!(1,  4, 0, 1), st3!(1,  5, 2, 3), st3!(1,  6, 4, 5), st3!(1,  7, 6, 7),
        st3!(2,  8, 0, 1), st3!(2,  9, 2, 3), st3!(2, 10, 4, 5), st3!(2, 11, 6, 7),
        st3!(3, 12, 0, 1), st3!(3, 13, 2, 3), st3!(3, 14, 4, 5), st3!(3, 15, 6, 7),
        st3!(4, 16, 0, 1), st3!(4, 17, 2, 3), st3!(4, 18, 4, 5), st3!(4, 19, 6, 7),
        st3!(5, 20, 0, 1), st3!(5, 21, 2, 3), st3!(5, 22, 4, 5), st3!(5, 23, 6, 7),
        st3!(6, 24, 0, 1), st3!(6, 25, 2, 3), st3!(6, 26, 4, 5), st3!(6, 27, 6, 7),
        st3!(7, 28, 0, 1), st3!(7, 29, 2, 3), st3!(7, 30, 4, 5), st3!(7, 31, 6, 7),
    )
}

#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline(never))]
unsafe fn inv512_emit<const ADD_HI: bool>(
    f: Full512, out: &mut [u32; 1024], s12: F2, ns12: F2, magic: F2,
) {
    macro_rules! ist3 {
        ($b:literal, $idx:tt) => {
            radix8_dit_w2::<$b>(f.$idx.0, f.$idx.1, s12, ns12)
        };
    }
    let x0  = ist3!( 0,  0); let x1  = ist3!( 1,  1); let x2  = ist3!( 2,  2); let x3  = ist3!( 3,  3);
    let x4  = ist3!( 4,  4); let x5  = ist3!( 5,  5); let x6  = ist3!( 6,  6); let x7  = ist3!( 7,  7);
    let x8  = ist3!( 8,  8); let x9  = ist3!( 9,  9); let x10 = ist3!(10, 10); let x11 = ist3!(11, 11);
    let x12 = ist3!(12, 12); let x13 = ist3!(13, 13); let x14 = ist3!(14, 14); let x15 = ist3!(15, 15);
    let x16 = ist3!(16, 16); let x17 = ist3!(17, 17); let x18 = ist3!(18, 18); let x19 = ist3!(19, 19);
    let x20 = ist3!(20, 20); let x21 = ist3!(21, 21); let x22 = ist3!(22, 22); let x23 = ist3!(23, 23);
    let x24 = ist3!(24, 24); let x25 = ist3!(25, 25); let x26 = ist3!(26, 26); let x27 = ist3!(27, 27);
    let x28 = ist3!(28, 28); let x29 = ist3!(29, 29); let x30 = ist3!(30, 30); let x31 = ist3!(31, 31);

    macro_rules! pack_res {
        ($g0:tt, $g1:tt) => {{
            macro_rules! grp {
                ($a:expr, $b:expr, $c:expr, $d:expr) => {
                    (
                        ($a.0.$g0, $a.0.$g1, $b.0.$g0, $b.0.$g1, $c.0.$g0, $c.0.$g1, $d.0.$g0, $d.0.$g1),
                        ($a.1.$g0, $a.1.$g1, $b.1.$g0, $b.1.$g1, $c.1.$g0, $c.1.$g1, $d.1.$g0, $d.1.$g1),
                    )
                };
            }
            (
                grp!(x0,  x1,  x2,  x3),  grp!(x4,  x5,  x6,  x7),
                grp!(x8,  x9,  x10, x11), grp!(x12, x13, x14, x15),
                grp!(x16, x17, x18, x19), grp!(x20, x21, x22, x23),
                grp!(x24, x25, x26, x27), grp!(x28, x29, x30, x31),
            )
        }};
    }

    let op = out.as_mut_ptr();
    macro_rules! emit_half {
        ($r4:expr, $d0:expr, $d1:expr) => {{
            let o0 = dit64_pure($d0, s12, ns12);
            let o1 = dit64_pure($d1, s12, ns12);
            macro_rules! emit_col {
                ($k:expr, $a:expr, $b:expr) => {{
                    if ADD_HI {
                        F2::round_add_hi_store4(op.add($r4 + ($k) * 8), ($a).0.0, ($b).0.0, magic);
                        F2::round_add_hi_store4(op.add(512 + $r4 + ($k) * 8), ($a).1.0, ($b).1.0, magic);
                        F2::round_add_hi_store4(op.add($r4 + ($k + 8) * 8), ($a).0.1, ($b).0.1, magic);
                        F2::round_add_hi_store4(op.add(512 + $r4 + ($k + 8) * 8), ($a).1.1, ($b).1.1, magic);
                        F2::round_add_hi_store4(op.add($r4 + ($k + 16) * 8), ($a).0.2, ($b).0.2, magic);
                        F2::round_add_hi_store4(op.add(512 + $r4 + ($k + 16) * 8), ($a).1.2, ($b).1.2, magic);
                        F2::round_add_hi_store4(op.add($r4 + ($k + 24) * 8), ($a).0.3, ($b).0.3, magic);
                        F2::round_add_hi_store4(op.add(512 + $r4 + ($k + 24) * 8), ($a).1.3, ($b).1.3, magic);
                        F2::round_add_hi_store4(op.add($r4 + ($k + 32) * 8), ($a).0.4, ($b).0.4, magic);
                        F2::round_add_hi_store4(op.add(512 + $r4 + ($k + 32) * 8), ($a).1.4, ($b).1.4, magic);
                        F2::round_add_hi_store4(op.add($r4 + ($k + 40) * 8), ($a).0.5, ($b).0.5, magic);
                        F2::round_add_hi_store4(op.add(512 + $r4 + ($k + 40) * 8), ($a).1.5, ($b).1.5, magic);
                        F2::round_add_hi_store4(op.add($r4 + ($k + 48) * 8), ($a).0.6, ($b).0.6, magic);
                        F2::round_add_hi_store4(op.add(512 + $r4 + ($k + 48) * 8), ($a).1.6, ($b).1.6, magic);
                        F2::round_add_hi_store4(op.add($r4 + ($k + 56) * 8), ($a).0.7, ($b).0.7, magic);
                        F2::round_add_hi_store4(op.add(512 + $r4 + ($k + 56) * 8), ($a).1.7, ($b).1.7, magic);
                    } else {
                        F2::round_store4(op.add($r4 + ($k) * 8), ($a).0.0, ($b).0.0, magic);
                        F2::round_store4(op.add(512 + $r4 + ($k) * 8), ($a).1.0, ($b).1.0, magic);
                        F2::round_store4(op.add($r4 + ($k + 8) * 8), ($a).0.1, ($b).0.1, magic);
                        F2::round_store4(op.add(512 + $r4 + ($k + 8) * 8), ($a).1.1, ($b).1.1, magic);
                        F2::round_store4(op.add($r4 + ($k + 16) * 8), ($a).0.2, ($b).0.2, magic);
                        F2::round_store4(op.add(512 + $r4 + ($k + 16) * 8), ($a).1.2, ($b).1.2, magic);
                        F2::round_store4(op.add($r4 + ($k + 24) * 8), ($a).0.3, ($b).0.3, magic);
                        F2::round_store4(op.add(512 + $r4 + ($k + 24) * 8), ($a).1.3, ($b).1.3, magic);
                        F2::round_store4(op.add($r4 + ($k + 32) * 8), ($a).0.4, ($b).0.4, magic);
                        F2::round_store4(op.add(512 + $r4 + ($k + 32) * 8), ($a).1.4, ($b).1.4, magic);
                        F2::round_store4(op.add($r4 + ($k + 40) * 8), ($a).0.5, ($b).0.5, magic);
                        F2::round_store4(op.add(512 + $r4 + ($k + 40) * 8), ($a).1.5, ($b).1.5, magic);
                        F2::round_store4(op.add($r4 + ($k + 48) * 8), ($a).0.6, ($b).0.6, magic);
                        F2::round_store4(op.add(512 + $r4 + ($k + 48) * 8), ($a).1.6, ($b).1.6, magic);
                        F2::round_store4(op.add($r4 + ($k + 56) * 8), ($a).0.7, ($b).0.7, magic);
                        F2::round_store4(op.add(512 + $r4 + ($k + 56) * 8), ($a).1.7, ($b).1.7, magic);
                    }
                }};
            }
            emit_col!(0, o0.0, o1.0);
            emit_col!(1, o0.1, o1.1);
            emit_col!(2, o0.2, o1.2);
            emit_col!(3, o0.3, o1.3);
            emit_col!(4, o0.4, o1.4);
            emit_col!(5, o0.5, o1.5);
            emit_col!(6, o0.6, o1.6);
            emit_col!(7, o0.7, o1.7);
        }};
    }

    emit_half!(0, pack_res!(0, 1), pack_res!(2, 3));
    emit_half!(4, pack_res!(4, 5), pack_res!(6, 7));
}

#[inline(always)]
unsafe fn store_c8(p_r: *mut f64, p_i: *mut f64, off: usize, v: C8) {
    let pr = p_r.add(off);
    let pi = p_i.add(off);
    F2::store(pr, v.0.0); F2::store(pr.add(2), v.0.1); F2::store(pr.add(4), v.0.2); F2::store(pr.add(6), v.0.3);
    F2::store(pr.add(8), v.0.4); F2::store(pr.add(10), v.0.5); F2::store(pr.add(12), v.0.6); F2::store(pr.add(14), v.0.7);
    F2::store(pi, v.1.0); F2::store(pi.add(2), v.1.1); F2::store(pi.add(4), v.1.2); F2::store(pi.add(6), v.1.3);
    F2::store(pi.add(8), v.1.4); F2::store(pi.add(10), v.1.5); F2::store(pi.add(12), v.1.6); F2::store(pi.add(14), v.1.7);
}

#[inline(always)]
unsafe fn load_c8(p_r: *const f64, p_i: *const f64, off: usize) -> C8 {
    let pr = p_r.add(off);
    let pi = p_i.add(off);
    (
        (F2::load(pr), F2::load(pr.add(2)), F2::load(pr.add(4)), F2::load(pr.add(6)),
         F2::load(pr.add(8)), F2::load(pr.add(10)), F2::load(pr.add(12)), F2::load(pr.add(14))),
        (F2::load(pi), F2::load(pi.add(2)), F2::load(pi.add(4)), F2::load(pi.add(6)),
         F2::load(pi.add(8)), F2::load(pi.add(10)), F2::load(pi.add(12)), F2::load(pi.add(14))),
    )
}

#[inline(always)]
unsafe fn mul_c8(a: C8, b: C8) -> C8 {
    let (r0, i0) = cmul(a.0.0, a.1.0, b.0.0, b.1.0);
    let (r1, i1) = cmul(a.0.1, a.1.1, b.0.1, b.1.1);
    let (r2, i2) = cmul(a.0.2, a.1.2, b.0.2, b.1.2);
    let (r3, i3) = cmul(a.0.3, a.1.3, b.0.3, b.1.3);
    let (r4, i4) = cmul(a.0.4, a.1.4, b.0.4, b.1.4);
    let (r5, i5) = cmul(a.0.5, a.1.5, b.0.5, b.1.5);
    let (r6, i6) = cmul(a.0.6, a.1.6, b.0.6, b.1.6);
    let (r7, i7) = cmul(a.0.7, a.1.7, b.0.7, b.1.7);
    ((r0, r1, r2, r3, r4, r5, r6, r7), (i0, i1, i2, i3, i4, i5, i6, i7))
}

#[inline(always)]
unsafe fn fma_c8(acc: C8, a: C8, b: C8) -> C8 {
    let (r0, i0) = cmul(a.0.0, a.1.0, b.0.0, b.1.0);
    let (r1, i1) = cmul(a.0.1, a.1.1, b.0.1, b.1.1);
    let (r2, i2) = cmul(a.0.2, a.1.2, b.0.2, b.1.2);
    let (r3, i3) = cmul(a.0.3, a.1.3, b.0.3, b.1.3);
    let (r4, i4) = cmul(a.0.4, a.1.4, b.0.4, b.1.4);
    let (r5, i5) = cmul(a.0.5, a.1.5, b.0.5, b.1.5);
    let (r6, i6) = cmul(a.0.6, a.1.6, b.0.6, b.1.6);
    let (r7, i7) = cmul(a.0.7, a.1.7, b.0.7, b.1.7);
    (
        (acc.0.0.add(r0), acc.0.1.add(r1), acc.0.2.add(r2), acc.0.3.add(r3),
         acc.0.4.add(r4), acc.0.5.add(r5), acc.0.6.add(r6), acc.0.7.add(r7)),
        (acc.1.0.add(i0), acc.1.1.add(i1), acc.1.2.add(i2), acc.1.3.add(i3),
         acc.1.4.add(i4), acc.1.5.add(i5), acc.1.6.add(i6), acc.1.7.add(i7)),
    )
}

#[inline(never)]
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
unsafe fn fwd_save_a0(a: &[u32; 1024], a0r: *mut f64, a0i: *mut f64) {
    let s12 = F2::splat(SQRT_1_2);
    let fa0 = fwd512_limb::<false>(a, s12);
    macro_rules! st {
        ($($i:tt),*) => { $(store_c8(a0r, a0i, $i * 16, fa0.$i);)* };
    }
    st!(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31);
}

#[inline(never)]
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
unsafe fn fwd_b0_and_inv_p(
    b: &[u32; 1024],
    a0r: *const f64, a0i: *const f64,
    b0r: *mut f64, b0i: *mut f64,
    out: &mut [u32; 1024],
) {
    let s12 = F2::splat(SQRT_1_2);
    let ns12 = F2::splat(-SQRT_1_2);
    let magic = F2::splat(MAGIC_512);
    let fb0 = fwd512_limb::<false>(b, s12);
    macro_rules! step {
        ($i:tt) => {{
            store_c8(b0r, b0i, $i * 16, fb0.$i);
            let a0 = load_c8(a0r, a0i, $i * 16);
            mul_c8(a0, fb0.$i)
        }};
    }
    let p: Full512 = (
        step!(0),  step!(1),  step!(2),  step!(3),  step!(4),  step!(5),  step!(6),  step!(7),
        step!(8),  step!(9),  step!(10), step!(11), step!(12), step!(13), step!(14), step!(15),
        step!(16), step!(17), step!(18), step!(19), step!(20), step!(21), step!(22), step!(23),
        step!(24), step!(25), step!(26), step!(27), step!(28), step!(29), step!(30), step!(31),
    );
    inv512_emit::<false>(p, out, s12, ns12, magic);
}

#[inline(never)]
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
unsafe fn fwd_a1_mul_b0(
    a: &[u32; 1024],
    b0r: *mut f64, b0i: *mut f64,
) {
    let s12 = F2::splat(SQRT_1_2);
    let fa1 = fwd512_limb::<true>(a, s12);
    macro_rules! step {
        ($($i:tt),*) => {{
            $(
                let b0 = load_c8(b0r, b0i, $i * 16);
                store_c8(b0r, b0i, $i * 16, mul_c8(fa1.$i, b0));
            )*
        }};
    }
    step!(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31);
}

#[inline(never)]
#[cfg_attr(target_arch = "wasm32", target_feature(enable = "simd128"))]
unsafe fn fwd_b1_and_inv_q(
    b: &[u32; 1024],
    a0r: *const f64, a0i: *const f64,
    qpr: *const f64, qpi: *const f64,
    out: &mut [u32; 1024],
) {
    let s12 = F2::splat(SQRT_1_2);
    let ns12 = F2::splat(-SQRT_1_2);
    let magic = F2::splat(MAGIC_512);
    let fb1 = fwd512_limb::<true>(b, s12);
    macro_rules! step {
        ($i:tt) => {{
            let a0 = load_c8(a0r, a0i, $i * 16);
            let qp = load_c8(qpr, qpi, $i * 16);
            fma_c8(qp, a0, fb1.$i)
        }};
    }
    let q: Full512 = (
        step!(0),  step!(1),  step!(2),  step!(3),  step!(4),  step!(5),  step!(6),  step!(7),
        step!(8),  step!(9),  step!(10), step!(11), step!(12), step!(13), step!(14), step!(15),
        step!(16), step!(17), step!(18), step!(19), step!(20), step!(21), step!(22), step!(23),
        step!(24), step!(25), step!(26), step!(27), step!(28), step!(29), step!(30), step!(31),
    );
    inv512_emit::<true>(q, out, s12, ns12, magic);
}

pub fn poly_mul_fft(plan: &mut FftPlan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024] {
    let mut out = [0u32; 1024];
    unsafe {
        let a0r = plan.a0r.data.as_mut_ptr();
        let a0i = plan.a0i.data.as_mut_ptr();
        let b0r = plan.b0r.data.as_mut_ptr();
        let b0i = plan.b0i.data.as_mut_ptr();

        fwd_save_a0(a, a0r, a0i);
        fwd_b0_and_inv_p(b, a0r, a0i, b0r, b0i, &mut out);
        fwd_a1_mul_b0(a, b0r, b0i);
        fwd_b1_and_inv_q(b, a0r, a0i, b0r, b0i, &mut out);
    }
    out
}
