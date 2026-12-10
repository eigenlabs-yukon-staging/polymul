//! Fresh-input correctness gate (Yukon edition). Draws 32 pairs from
//! POLYMUL_RUN_SEED (hex u64; the scoring run sets a random one) and checks the
//! native algorithm against the reference oracle, with one warm Plan and with a
//! fresh Plan per call. Without the variable it uses a fixed seed.

use polymul::algorithm::{plan_new, poly_mul};
use polymul::harness::{fixtures, reference};

fn run_seed() -> u64 {
    std::env::var("POLYMUL_RUN_SEED")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok())
        .unwrap_or(0x0123_4567_89AB_CDEF)
        ^ 0x3C3C_C3C3_5A5A_A5A5
}

#[test]
fn fresh_pairs_warm_plan() {
    let table = fixtures::seeds_from_run_seed(run_seed());
    let mut plan = plan_new();
    for i in 0..fixtures::NUM_PAIRS {
        let p = fixtures::pair_from_seeds(i, table[i]);
        assert_eq!(poly_mul(&mut plan, &p.a, &p.b), reference::poly_mul(&p.a, &p.b), "fresh pair {i}");
    }
}

#[test]
fn fresh_pairs_new_plan_each_call() {
    let table = fixtures::seeds_from_run_seed(run_seed().rotate_left(17));
    for i in 0..8 {
        let p = fixtures::pair_from_seeds(i, table[i]);
        let mut plan = plan_new();
        assert_eq!(poly_mul(&mut plan, &p.a, &p.b), reference::poly_mul(&p.a, &p.b), "fresh pair {i}");
    }
}
