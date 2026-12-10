# Notice

The harness, the cost model and the starting algorithm in this repository come from
[github.com/10d9e/polymul](https://github.com/10d9e/polymul) by @10d9e, at commit
`87c54f4` (3 July 2026, ledger entry 0073). The starting algorithm in `src/algorithm/`
is that repository's record submission.

Changes for the Yukon edition:

- Removed the upstream CI ledger, its leaderboard site and the PR-submission scripts.
  Yukon runs scoring and promotion.
- The meter takes a per-run seed for its input pairs (`POLYMUL_RUN_SEED`).
- The meter checks the metered outputs against the reference oracle, plus 32 more
  fresh pairs in full. The upstream meter printed the output checksums but never
  compared them, so code that was correct natively but wrong in the scored wasm
  build could still score.
- Added a native fresh-input correctness test (`tests/fresh_inputs.rs`).
- Pinned the Rust toolchain.
