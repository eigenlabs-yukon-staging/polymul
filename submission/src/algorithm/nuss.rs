//! Nussbaumer negacyclic convolution for N=1024 over Z/2^32, computed by
//! 2-adic lifting in Z/2^64 (no primes, no CRT, no modular reduction).
//!
//! Decomposition: N = r*m with r = m = 32. Write
//!     A(X) = sum_{j<32} X^j A_j(y),   y = X^32,   A_j(y) = sum_i a[j+32i] y^i
//! so each digit A_j lives in T = Z[y]/(y^32+1), where y is a 64th root of
//! unity (y^32 = -1). The digit sequences are convolved with a 64-point cyclic
//! DFT over T whose twiddles are powers of y — i.e. *rotations with sign wrap*,
//! costing no multiplies. The only true multiplications are the 64 pointwise
//! products in T (negacyclic length-32).
//!
//! Structure notes (all chosen for the weighted wasm meter):
//! - Both transforms are decimation-in-time with *read-side* rotations: the
//!   twiddle y^±e is realized as an unaligned vector load at offset ∓e with the
//!   sign wrap folded into an add/sub swap. The inverse is a forward-structure
//!   DIT with ω^{-1} (division by 64 is deferred: every op is exact mod 2^64,
//!   and the result is recovered as (F >> 6) mod 2^32).
//! - Stages ping-pong between two buffers, so rotated reads never race the
//!   writes of the same stage.
//! - DIT needs bit-reversed input. For the forward transform the reversal is
//!   folded into the digit-extraction gather (which also performs the h=1
//!   stage: the zero padding makes it a pure doubling). For the inverse it is
//!   folded into the pointwise pass's store addresses.

use super::L;

/// Scratch buffers (allocated once in plan_new, which is not metered).
pub struct Nuss {
    pub da: Box<[u64; 2048]>,
    pub db: Box<[u64; 2048]>,
    pub sa: Box<[u64; 2048]>,
    pub sb: Box<[u64; 2048]>,
}

fn zbox() -> Box<[u64; 2048]> {
    vec![0u64; 2048].into_boxed_slice().try_into().unwrap()
}

impl Nuss {
    pub fn new() -> Self {
        Nuss { da: zbox(), db: zbox(), sa: zbox(), sb: zbox() }
    }
}

include!("nuss_gather.rs");
include!("nuss_fwd.rs");
include!("nuss_inv.rs");
include!("nuss_quad.rs");

pub fn poly_mul_nuss(plan: &mut Nuss, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024] {
    unsafe {
        let da = plan.da.as_mut_ptr();
        let db = plan.db.as_mut_ptr();
        let sa = plan.sa.as_mut_ptr();
        let sb = plan.sb.as_mut_ptr();

        // Forward transforms (h=1 folded into extraction), ping-ponging:
        // extract -> da; h=2: da->sa; h=4: sa->da; h=8: da->sa; h=16: sa->da; h=32: da->sa.
        gather_pass124(a, sa);
        gather_pass124(b, sb);
        fwd_pass81632(sa, da);
        fwd_pass81632(sb, db);

        // Pointwise products with the inverse h=1, h=2 and h=4 DIT stages
        // fused on the accumulators: quad w covers inverse-input slots
        // 8w..8w+7 (pairs t = 4w+u, forward slots s_u = bitrev5(t)).
        for w in 0..8 {
            negacyclic32_quad(
                da, db,
                BITREV5[4 * w] as usize,
                BITREV5[4 * w + 1] as usize,
                BITREV5[4 * w + 2] as usize,
                BITREV5[4 * w + 3] as usize,
                sb.add(8 * w * 32),
            );
        }
        let mut out = [0u32; 1024];
        inv_pass81632_final(sb, &mut out);
        out
    }
}
