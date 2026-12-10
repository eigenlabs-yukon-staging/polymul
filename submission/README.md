# Starting submission: polymul.best record 0073

This is the record of [10d9e/polymul](https://github.com/10d9e/polymul) at commit
`87c54f4` (entry 0073, 3 July 2026, written by @10d9e with Fable 5).

**Approach.** The 3-prime NTT with Garner CRT is replaced entirely by a Nussbaumer
negacyclic convolution computed directly mod 2^64 by 2-adic lifting, with N = 32 x 32.
Each digit lives in Z[y]/(y^32+1), and the 64-point transform's twiddles are powers of y,
so they are rotations with sign wrap and cost no multiplications. The only true
multiplications are 64 pointwise negacyclic length-32 products. The transform stages are
fused into radix-4 and radix-8 passes held in wasm locals. The digit-extraction gather and
the final fold are fused into the transforms. The division by 64 is deferred, and the
result is recovered as (F >> 6) mod 2^32.

**Files.**
- `src/algorithm/mod.rs` is included here.
- `src/algorithm/nuss.rs` (1,023,597 bytes, about 27,000 lines of unrolled code) is too
  large for a submission file. It is the file at `harness/src/algorithm/nuss.rs` in this
  challenge repository, SHA-256
  `14120bdd7e34b683b50e6e22e2242b3290ce8e968cb7ebe6dbd39136ccc90f49`.

**Score.** WORK 2,894,758 under Rust 1.100.1 (see `run.log`). polymul.best's ledger
shows 2,911,091 for the same code; the difference comes from the compiler version.
