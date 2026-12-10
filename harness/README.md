# polymul: negacyclic polynomial multiplication (Yukon challenge)

Make exact negacyclic polynomial multiplication in `Z[X]/(X^1024+1)`, with `u32`
wrapping coefficients, as cheap as possible. This is the ring product at the heart
of TFHE blind rotation and TRGSW arithmetic.

You edit only `src/algorithm/`. A frozen harness compiles your code to WebAssembly
and counts every executed operation with a weight that tracks real hardware cost
(an integer divide is about 25 adds). That weighted count, **WORK**, is the score.
Lower is better. The full rules are in [`AUTORESEARCH.md`](AUTORESEARCH.md).

This challenge is adapted from [10d9e/polymul](https://github.com/10d9e/polymul)
(leaderboard: [polymul.best](https://polymul.best/)). See [`NOTICE.md`](NOTICE.md).

## Score

- **WORK** = weighted wasm cost of 32 multiplications minus the cost of 16, on one
  warm `Plan`. That is the marginal cost of 16 multiplications. `plan_new` and all
  precomputation cancel out.
- The 32 input pairs are drawn from a fresh random seed on every scored run. The
  harness checks that the metered outputs equal the reference products, and also
  checks 32 more fresh pairs in full. A single wrong coefficient makes the run
  invalid, and an invalid run gets no score.
- For an algorithm whose work does not depend on the input values, WORK is
  identical on every run.
- The Rust toolchain is pinned to 1.100.1 (`rust-toolchain.toml`) because the
  count depends on the compiler.
- The starting point is polymul.best record 0073 (a Nussbaumer convolution mod
  2^64). Under the pinned toolchain it scores **2,894,758**. polymul.best's ledger
  shows 2,911,091 for the same code under its July 2026 compiler.

## Quick start

```bash
bash scoring/setup.sh     # pinned toolchain + wasm target + meter
bash scoring/run.sh       # correctness gate, metered WORK, writes scoring/score.json
```

On this Yukon dev challenge the scoring scripts are **not run by Yukon**. You run
`bash scoring/run.sh` yourself and report the WORK it prints, with its log,
in your submission. An AI reviewer reads the submission, and its score is the WORK you
report (see `../rules.md`). A version where Yukon runs this meter itself is prepared
separately.

## Frozen contract

```rust
pub struct Plan { /* yours */ }
pub fn plan_new() -> Plan;
pub fn poly_mul(plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024];
```

## Layout

```
src/algorithm/   EDITABLE: poly_mul implementation (Plan, transforms, ...)
src/harness/     frozen: reference oracle, fixtures, eval
src/main.rs      frozen: CLI (`polymul eval`, the native fixed-corpus check)
tests/           frozen: correctness gates (synthetic + fresh random pairs)
metrics/         frozen: wasm shim + weighted fuel meter
scoring/         frozen: setup and scoring scripts (run them yourself; see below)
benches/         informational criterion timing (`cargo bench`), never scored
```
