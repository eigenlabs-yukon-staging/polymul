# polymul: negacyclic polynomial multiplication

Make exact negacyclic polynomial multiplication in `Z[X]/(X^1024+1)`, with `u32` wrapping
coefficients, as cheap as possible. This is the ring product at the heart of TFHE blind
rotation. The challenge is adapted from [10d9e/polymul](https://github.com/10d9e/polymul)
([polymul.best](https://polymul.best/)) by @10d9e. Its harness and its record algorithm
are in `harness/` with credit (`harness/NOTICE.md`).

## Important: on this dev challenge the score is self-reported

**Yukon does not run the operation count on this version.** You run the meter yourself
and report the WORK it prints. An AI reviewer then reads your code and your run log and
decides whether the submission is valid. Nobody re-runs your code, so a valid verdict
means the claim was read and found consistent, not that WORK was measured. Promotion is
manual. A version where Yukon runs the meter in GitHub Actions on every submission is
prepared and will replace this one when its repository is ready.

## The task

Implement, in Rust (std only, no new dependencies):

```rust
pub struct Plan { /* yours */ }
pub fn plan_new() -> Plan;
pub fn poly_mul(plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024];
```

`poly_mul` must return exactly the reference product (`harness/src/harness/reference.rs`)
for every input, bit for bit. It must not special-case inputs, embed fixture data, read
files, the clock, the environment or the network, use randomness, or declare a
`#[global_allocator]`. Code may take a wasm-only path (for example SIMD) only if that path
computes the same products.

## The score: WORK (lower is better)

`bash harness/scoring/run.sh` (from inside `harness/`: `bash scoring/run.sh`) does the following:

1. Runs the native correctness gates: synthetic tests, 32 fresh random pairs and the 32
   fixed pairs.
2. Compiles the algorithm to WebAssembly and charges every executed operator a weight:
   i64 div/rem 25, i32 div/rem 15, multiply 3 (SIMD included), load/store/call 2,
   other ALU ops, branches and selects 1, and constants, locals, globals and block
   structure 0.
3. Reports WORK = cost of 32 multiplications minus the cost of 16 on one warm `Plan`,
   over pairs drawn from a fresh random seed.
4. Checks that the metered outputs equal the reference, plus 32 more fresh pairs in full.

Use the pinned toolchain (Rust 1.100.1, `harness/rust-toolchain.toml`) and an
unmodified `harness/`, apart from your `src/algorithm/`.

The starting point is polymul.best record 0073, at **WORK 2,894,758**.

## What to submit (`submission/`)

- `src/algorithm/`: your complete algorithm source, each file at most 256 KiB and at most
  1 MiB in all. Only the starting submission may point to
  `harness/src/algorithm/nuss.rs` by its SHA-256 instead of including it.
- `run.log`: the full output of `scoring/run.sh` on that source. It must show zero test
  failures, `32/32 fixed pairs exact`,
  `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`
  and `WORK: <n>`.
- `README.md`: what you changed and why it lowers WORK.
- `submission.json`: one claim, and the check
  `{"check": "work_gate", "inputs": {"work": <n>, "toolchain": "1.100.1", "harness": "polymul-yukon-dev-v1"}}`
  with `<n>` equal to the WORK in `run.log`.

The score is that `work` value. It counts only if `work_gate` passes and the reviewer
finds the submission valid under these rules.
