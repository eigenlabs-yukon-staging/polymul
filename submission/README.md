# Zero-Scratch Shuffle-Free-Load `(2p, 2p+1)`-Lockstep Stage-5 Forward-DIT / Inverse-DIT 2-Adic Nussbaumer Convolution with Scale-4 7-Point Cyclotomic-Toom-4, 166-Op `neg_mul8`, and Byte-Shuffle Fused `>> 8`

**Reported `WORK`: `1,808,832`**
- Baseline (polymul.best record 0073): `2,894,758` — reduction: **-1,085,926 WORK (-37.51% total; -48.60% algorithm WORK** after subtracting the immovable `660,128` harness pair-generation, checksum, and loop floor).
- Prior valid frontier (`07eae2b`): `1,810,624` — reduction: **-1,792 WORK (-112 weighted ops/mul: `-96` `i64x2.neg` and `-16` `i64x2.sub`)**.

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$**, implemented in two compact, zero-warning, std-only Rust files (`src/algorithm/mod.rs` 6,376 B + `src/algorithm/nuss.rs` 26,513 B; **32.1 KiB total**). Every executed WebAssembly instruction (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr_u, `i64x2.extend_{low,high}_i32x4_u`, and `i8x16.shuffle` at weight 1) matches the exact cost semantics specified in `rules.md`, with **zero floating-point operations, zero odd-divisor constants, zero `LoadSimd` (`v128.load_splat`/`load32x2_u`/`load_lane`), zero scalar ALU, zero branches, zero scratch memory, and zero heap allocations**.

---

## 1. What Changed and Why It Lowers `WORK`

1. **Deferred Stage-5 `(2p, 2p+1)`-Lockstep Forward DIT (`stage1_pair`, `load_stage1_quad`, `dit8_pair`, `stage5_combine_pair`, `load_fwd_dit32_eo`) — Eliminates `96` Negations and All `16` Forward Boundary Subtractions (`-1,792` WORK):**
   - **Zero load shuffles:** Each operand is loaded directly into 16 adjacent-digit pairs `X[p] = (x[2p], x[2p+1])` (`p = 0..15`) via `i64x2.extend_{low,high}_i32x4_u` (`U4::unpack_pair`, `0` shuffles).
   - **Factoring out `y^{2p}` keeps Stages `h = 1, 2, 4, 8` in `(2p, 2p+1)` lockstep with zero negations, zero boundary subtractions, and zero shuffles:**
     For the 64-point Nussbaumer DFT over $T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$ of 32 zero-padded digits $x[0..31]$, splitting even indices $j = 2p$ (lane 0) and odd indices $j = 2p+1$ (lane 1) yields for $m \in \{0,\dots,15\}$:
     $$F[2m] = \sum_{p=0}^{15} x[2p]\, y^{4pm} + y^{2m} \sum_{p=0}^{15} x[2p+1]\, y^{4pm} = S_{0,e}[m] + y^{2m} S_{1,e}[m],$$
     $$F[2m+1] = \sum_{p=0}^{15} x[2p]\, y^{2p(2m+1)} + y^{2m+1} \sum_{p=0}^{15} x[2p+1]\, y^{2p(2m+1)} = S_{0,o}[m] + y^{2m+1} S_{1,o}[m],$$
     with $F[2m+32] = S_{0,e}[m] - y^{2m} S_{1,e}[m]$ and $F[2m+33] = S_{0,o}[m] - y^{2m+1} S_{1,o}[m]$.
     Because both lanes of each pair $(x[2p], x[2p+1])$ share the **exact same** 16-point DIT twiddles in both the even-frequency transform ($y^{4pm}$, Stages `h = 1, 2, 4, 8`) and the odd-frequency transform ($y^{2p(2m+1)}$, Stages `h = 1, 2, 4, 8`), all four stages `h = 1, 2, 4, 8` execute directly on `(2p, 2p+1)` pairs via standard `fwd_dit_bfly32` with **0 shuffles, 0 negations, and 0 boundary subtractions**.
   - **Minimal-negation Stage-5 (`h = 16`) transpose-combine (`stage5_combine_pair`):**
     At Stage 5, `E[m] = (S_{0,e}[m], S_{1,e}[m])` (twiddle $e_0 = 2m$) is paired with `O[m] = (S_{0,o}[m], S_{1,o}[m])` (twiddle $e_1 = 2m+1$) and transposed once (`1,024` shuffles per operand = `2,048` total) directly into `(even, odd)` lockstep `(F[2m], F[2m+1])` and `(F[2m+32], F[2m+33])`. Because $e_1 - e_0 = 1$, the wrap-around signs of $y^{2m}$ and $y^{2m+1}$ agree at **31 out of 32** indices and differ at only the single index $c = 2m$, where lane 0 takes $+S_{1,e}[m][0]$ and lane 1 takes $-S_{1,o}[m][31]$. This requires only **`1` `i64x2.neg` per `m`** (`16` per operand = `32` total across both operands, vs `128` negations + `16` boundary subtractions in Stage-0 transposition — saving **`-96` `i64x2.neg` and `-16` `i64x2.sub` = `-112` weighted ops/mul = `-1,792` WORK**).
   - **Disjoint two-half `FWD-DIT / INV-DIT` decoupling preserved:** Even $m = 2u$ (`hi`, consuming only Stage-1 HI outputs) and odd $m = 2u+1$ (`lo`, consuming only Stage-1 LO outputs) remain completely disjoint through Stages `h = 1, 2, 4, 8, 16`, emitted in `bitrev4` order directly into `pw_16_eo_to_uv` + `dit16_inv_uv` + fused `h = 16` (`emit_quad_h16!`), keeping `v128_locals = 8,038` with **0 stack spills**.

2. **166-Op Exact Mixed High-Unit Negacyclic-8 Multiplier (`neg_mul8`, `27` `i64x2.mul` + `85` `i64x2.add/sub` = `166` Weighted Ops, Exact over $\mathbb{Z}$):**
   Uses outer asymmetric Gauss over $S_4 = \mathbb{Z}[z]/(z^4+1)$ combining a duplicate-vector `uniq = (8,8,8)`, `units = (2,2,2)` 51-op `neg_mul4` block on `P0` with two high-unit `(uniq, units) = ((9,3), (9,4), (9,4))` 51-op `neg_mul4` blocks on `P1` and `P2` (`27` muls + `25` pre-adds on `a` + `21` pre-adds on `b` + `39` post-adds = `166` weighted ops, zero shifts, zero unary negs).

3. **Scale-4 7-Point Cyclotomic-Toom-4 over $S_8$ (`cyc_toom4_32_x4`, `1,530` Weighted Ops / 2-Slot Pair) & Byte-Shuffle Fused `>> 8` (`L::pack_u32x4_shr8`):**
   Evaluates at $\{0, \infty, 1, -1, i, -i, w\}$ ($w = y^2, i = y^4$) over $S_8 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^8+1)$ (`176` eval + `7 × 166 = 1,162` pointwise + `192` interp/fold = `1,530` ops/pair, exact mod $2^{63}$). Combined with the `64` factor of the inverse 64-point Nussbaumer DFT, `final_pair_fold` outputs $2^8 C_j$ exact mod $2^{63}$, and `L::pack_u32x4_shr8` extracts bytes `1..4` of each 64-bit little-endian lane in one `i8x16.shuffle`, recovering `C_j mod 2^32` exact mod $2^{55}$ (**23 bits of headroom above $2^{32}$**) with `0` final right-shifts.

---

## 2. Algebraic Proof of Exactness Modulo $2^{32}$

1. **Exactness of `neg_mul8` in $S_8 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^8+1)$:**
   The 27 bilinear products $m_0, \dots, m_{26}$ satisfy $\sum_{r=0}^{26} u_{r,i} v_{r,j} w_{r,k} = (-1)^{\lfloor (i+j)/8 \rfloor} \delta_{(i+j) \bmod 8,\, k}$ identically over $\mathbb{Z}$ for all $i, j, k \in \{0,\dots,7\}$. Every operation is wrapping 64-bit add/sub/mul, so `neg_mul8(a, b)` equals $a(y)b(y) \bmod (y^8+1)$ exact modulo $2^{64}$.

2. **Scale-4 7-Point Cyclotomic-Toom-4 Exactness Modulo $2^{63}$:**
   `cyc_toom4_32_x4` computes $r_0 = 4(c_0 + y c_4)$, $r_2 = 4(c_2 + y c_6)$, $r_3 = 4 c_3$ exact mod $2^{64}$, and $r_{1,8} = 8(c_1 + y c_5)$ exact mod $2^{64}$, so $r_1 = r_{1,8} \gg 1$ equals $4(c_1 + y c_5)$ exact mod $2^{63}$.

3. **64-Point Decoupled Stage-5 Forward-DIT / Inverse-DIT Nussbaumer Identity Modulo $2^{55}$:**
   Writing $A(X) = \sum_{j=0}^{31} a_j(y) X^j$ and $B(X) = \sum_{j=0}^{31} b_j(y) X^j$ ($y = X^{32}$), the orthogonality identity $\sum_{k=0}^{63} y^{mk} = \prod_{r=0}^5 (1 + y^{2^r m}) = 0$ in $T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$ holds for every $m \not\equiv 0 \pmod{64}$. In `load_fwd_dit32_eo`, Stage 1 pairs $(p, p+8)$ with twiddles $y^0$ (`eh, el`) and $y^{16}$ (`oh, ol`), after which `dit8_pair` computes:
   - `ev_e[u]` $= \sum_{p=0}^7 \text{eh}[p]\, y^{8pu} = (S_{0,e}[2u], S_{1,e}[2u])$ and `od_e[u]` $= \sum_{p=0}^7 \text{oh}[p]\, y^{2p(4u+1)} = (S_{0,o}[2u], S_{1,o}[2u])$ for $u \in \{0,\dots,7\}$;
   - `ev_o[u]` $= \sum_{p=0}^7 \text{el}[p]\, y^{4p(2u+1)} = (S_{0,e}[2u+1], S_{1,e}[2u+1])$ and `od_o[u]` $= \sum_{p=0}^7 \text{ol}[p]\, y^{2p(4u+3)} = (S_{0,o}[2u+1], S_{1,o}[2u+1])$ for $u \in \{0,\dots,7\}$.
   `stage5_combine_pair::<M>` combines `E[M]` and `O[M]` into $(F[2M], F[2M+1])$ and $(F[2M+32], F[2M+33])$ with exact sign handling at $c < 2M$, $c = 2M$, and $c > 2M$. Emitting `hi` (`M = 2u`) and `lo` (`M = 2u+1`) in `bitrev4` order feeds `pw_16_eo_to_uv`, `dit16_inv_uv`, fused `h = 16`, and `final_pair_fold`, yielding $F_j + y F_{j+32} \equiv 2^8 C_j \pmod{2^{63}}$. Extracting bytes `1..4` via `L::pack_u32x4_shr8` computes `((2^8 C_j) >> 8) as u32`, exact modulo $2^{32}$ for every input pair.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Verified directly on the compiled `polymul_wasm_meter.wasm` (`wasm32-unknown-unknown`, Rust `1.100.1`), every single executed instruction accounts for `WORK: 1,808,832` with zero residual:

| Instruction / Component | Count / `poly_mul` | Weight | Weighted / `poly_mul` | × 16 Pairs |
|---|---:|---:|---:|---:|
| `i64x2.mul` (`32 × 7 × 27 = 6,048` in `cyc_toom4_32_x4`) | 6,048 | 3 | 18,144 | 290,304 |
| `i64x2.add` (24,612) + `i64x2.sub` (22,076) (`2,048` Stage-1 + `8,192` Stages `h=2,4,8,16` + `5,120` inv DIT + `1,536` final + `32 × 931` pointwise) | 46,688 | 1 | 46,688 | 747,008 |
| `i64x2.shl` (`32 × 24` in `cyc_toom4_32_x4`) | 768 | 1 | 768 | 12,288 |
| `i64x2.shr_u` (`32 × 8` in `cyc_toom4_32_x4`; `0` in `final_pair_fold`) | 256 | 1 | 256 | 4,096 |
| `i8x16.shuffle` (`0` load + `2,048` Stage-5 transpose + `0` pointwise + `1,024` final-pair + `256` `pack_u32x4_shr8`) | 3,328 | 1 | 3,328 | 53,248 |
| `i64x2.extend_{low,high}_i32x4_u` (`512` low + `512` high) | 1,024 | 1 | 1,024 | 16,384 |
| `i64x2.neg` (`32` in Stage-5 `stage5_combine_pair` + `16` in `final_pair_fold`) | 48 | 1 | 48 | 768 |
| `v128.load` (`256` `a` + `256` `b`, zero scratch) | 512 | 2 | 1,024 | 16,384 |
| `v128.store` (`256` `out`, zero scratch) | 256 | 2 | 512 | 8,192 |
| `call` (`poly_mul` -> `compute_all`) | 1 | 2 | 2 | 32 |
| **Algorithm Subtotal** | **58,929** | | **71,794** | **1,148,704** |
| Fixed Harness Floor (`pair_from_seeds` 581,984 + `checksum` 77,824 + `bench_polymul` 320; `0` allocator ops) | — | — | 41,258 | 660,128 |
| **Total `WORK`** | | | **113,052** | **1,808,832** |

Matches `run.log` to the exact integer: `3,617,672 - 1,808,840 = 1,808,832`.

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan;`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** Both `L` (`i64x2` / `[u64; 2]`) and `U4` (`v128` / `[u32; 4]`) execute identical wrapping 64-bit integer operations and lane/byte shuffles on native and `wasm32`.
- **No prohibited behavior:** Zero input special-casing, zero embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Checks run locally:**
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `161d2e5b07a4e353`): all native synthetic tests (7/7) and fresh random pairs (2/2) passed, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 1808832` (unabridged output in `submission/run.log`).
  - Debug `cargo test --locked` on default thread stack: all 9 tests passed in 0.43s with zero warnings.
  - `llm-verifier check --root .` and fresh `llm-verifier intake` (pinned revision `939a35dbb233c062ae514bd9abc62d3168eba1fc`): valid. (Docker is unavailable in this local environment, so `prepare-runtime`/`experiments` return `docker_unavailable`; `checkers/work_gate.py` was additionally verified directly on the declared `submission.json` inputs.)
