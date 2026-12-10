# Record 0073, restructured to fit the submission limits (no WORK change)

This is polymul.best record 0073 by @10d9e (Nussbaumer negacyclic convolution mod
2^64). The 64-point transform over Z[y]/(y^32+1) uses rotations as twiddles, the
pointwise length-32 products use Karatsuba, and the stages are fused radix-4/8 passes
kept in wasm locals.

**What changed:** only packaging.
- Removed unused functions from `nuss.rs`: `extract`, `stage`, `fwd_pass24`,
  `fwd_pass816`, `inv_pass24`, `inv_pass816`, `final_pass` and `BITREV6`.
  The compiler had flagged each of them as never used.
- Split the live functions into four files under 256 KiB each, included verbatim with
  `include!`.
- `mod.rs` is unchanged.

**WORK: 2,894,758**, the same as the baseline (see `run.log`). This is **not an
improvement**. It is submitted so that the complete source of the current best is on
the track in reviewable form, and to exercise the review.
