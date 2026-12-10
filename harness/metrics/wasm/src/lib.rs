//! WebAssembly measurement shim — lives OUTSIDE src/algorithm/, so a submission
//! cannot touch the measurement path. The host fuel meter counts executed
//! operators while `bench_polymul` runs.
//!
//! Yukon edition: the scored pairs come from a run seed the host sets before
//! measuring (`set_run_seed`), and the host checks the metered outputs against
//! the reference oracle afterwards (`reference_checksum`, `verify_fresh`).

use polymul::algorithm::{plan_new, poly_mul};
use polymul::harness::fixtures::{self, NUM_PAIRS};
use polymul::harness::reference;

static mut SEEDS: [(u64, u64); NUM_PAIRS] = fixtures::PAIR_SEEDS;

/// Replace the pair seed table with one derived from `run_seed` (hi:lo).
#[no_mangle]
pub extern "C" fn set_run_seed(hi: u32, lo: u32) {
    let s = fixtures::seeds_from_run_seed(((hi as u64) << 32) | lo as u64);
    unsafe { SEEDS = s };
}

fn seeds(i: usize) -> (u64, u64) {
    unsafe { SEEDS[i] }
}

/// METERED. Run `n` poly_mul calls on the first `n` pairs (capped at NUM_PAIRS)
/// with one warm Plan; returns the XOR checksum of all outputs.
#[no_mangle]
pub extern "C" fn bench_polymul(n: u32) -> u32 {
    let n = (n as usize).min(NUM_PAIRS);
    let mut plan = plan_new();
    let mut acc = 0u32;

    for i in 0..n {
        let p = fixtures::pair_from_seeds(i, seeds(i));
        let out = poly_mul(&mut plan, &p.a, &p.b);
        acc ^= fixtures::checksum(&out);
    }

    acc
}

/// NOT METERED (called after measurement). The reference oracle's checksum for
/// the same first `n` pairs: bench_polymul(n) must return exactly this.
#[no_mangle]
pub extern "C" fn reference_checksum(n: u32) -> u32 {
    let n = (n as usize).min(NUM_PAIRS);
    let mut acc = 0u32;
    for i in 0..n {
        let p = fixtures::pair_from_seeds(i, seeds(i));
        acc ^= fixtures::checksum(&reference::poly_mul(&p.a, &p.b));
    }
    acc
}

/// NOT METERED. Full-output check of the compiled wasm algorithm on `n` pairs
/// drawn from `run_seed` (hi:lo), against the reference oracle, with a fresh
/// Plan. Returns the number of mismatching products (0 = all exact).
#[no_mangle]
pub extern "C" fn verify_fresh(hi: u32, lo: u32, n: u32) -> u32 {
    let table = fixtures::seeds_from_run_seed(((hi as u64) << 32) | lo as u64);
    let n = (n as usize).min(NUM_PAIRS);
    let mut plan = plan_new();
    let mut bad = 0u32;
    for i in 0..n {
        let p = fixtures::pair_from_seeds(i, table[i]);
        if poly_mul(&mut plan, &p.a, &p.b) != reference::poly_mul(&p.a, &p.b) {
            bad += 1;
        }
    }
    bad
}
