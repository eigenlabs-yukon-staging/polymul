# Zero-Scratch Shuffle-Free-Load `(2p, 2p+1)`-Lockstep Stage-5 Forward-DIT / Inverse-DIT 2-Adic Nussbaumer Convolution with Packed `F_63 = 0` Top-Pair Fold, Scale-4 7-Point Cyclotomic-Toom-4, 166-Op `neg_mul8`, and Byte-Shuffle Fused `>> 8`

**Reported `WORK`: `1,808,608`**
- Baseline (polymul.best record 0073): `2,894,758` — reduction: **-1,086,150 WORK (-37.52% total; -48.61% algorithm WORK** after subtracting the immovable `660,128` harness pair-generation, checksum, and loop floor).
- Prior frontier (`ada49277`): `1,808,816` — reduction: **-208 WORK (-13 weighted ops per `poly_mul`)**.

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$**, implemented in two compact, zero-warning, std-only Rust files (`src/algorithm/mod.rs` 6,652 B + `src/algorithm/nuss.rs` 29,423 B; **35.2 KiB total**). Every executed WebAssembly instruction (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr_u, `i64x2.extend_{low,high}_i32x4_u`, and `i8x16.shuffle` at weight 1) matches the exact cost semantics specified in `rules.md`, with **zero floating-point operations, zero odd-divisor constants, zero `LoadSimd` (`v128.load_splat`/`load32x2_u`/`load_lane`), zero scalar ALU, zero branches, zero scratch memory, and zero heap allocations**.

---

## 1. What Changed and Why It Lowers `WORK`

1. **Packed 16-Vector `F_63 = 0` Top-Pair Fold in `final_pair_fold::<30>` — `-208` WORK (`-13` weighted ops / `poly_mul`):**
   - In the 64-point 2-adic Nussbaumer convolution over $T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$, the two inputs $A(X) = \sum_{j=0}^{31} a_j(y) X^j$ and $B(X) = \sum_{j=0}^{31} b_j(y) X^j$ each have degree $\le 31$ in $X$, so their product $C(X) = \sum_{j=0}^{62} c_j(y) X^j$ has degree $\le 62$ and satisfies $c_{63}(y) \equiv 0$ identically.
   - In `final_pair_fold::<30>(uv0, uv1)`, $F_{63} = U[31] - y^{-31} V[31] \equiv 0 \pmod{2^{63}}$ implies
     $$F_{31} + y F_{63} = (U[31] + y^{-31} V[31]) + 0 \equiv 2 U[31] \pmod{2^{63}},$$
     completely eliminating $V[31]$, the $j = 31$ butterfly, and the $j = 31$ fold!
   - Previously, `final_pair_fold::<30>` still computed $(F_{30}, F_{31})$, $(F_{62}, F_{63})$, and $(F_{30} + y F_{62}, F_{31} + y F_{63})$ in 32-vector `(30, 31)` lockstep (`64` shuffles + `96` add/sub = `160` ops).
   - We now separate the top pair `J0 == 30` into two 16-vector packed 2-lane computations using the sign-aligned coefficient pairing
     $$k = 0 \mapsto (0, 1), \qquad k = 1,\dots,15 \mapsto (k+1,\; k+16)$$
     which covers $\{0,\dots,31\}$ bijectively and keeps both lanes of every vector on the **same sign** under $y^{-30} = -y^2$ (`+` on `(0, 1)`, `-` on all 15 pairs `(k+1, k+16)`):
     - **`out30 = F_{30} + y F_{62}` (`83` ops):** `16` `lo_pair` shuffles (`u30`) + `16` `hi_pair` shuffles (`w30`, `0` negs) + `16` add/sub (`f30`) + `16` sub/add (`f62`) + `1` `neg` (`f62[15].neg()`) + `2` `hi_lo_pair` shuffles (`k = 0, 1` wrap-around; `k = 2..15` directly reuse `f62[k-1]` with `0` shuffles!) + `16` `add` (`out30`).
     - **`out31 = 2 U[31]` (`32` ops):** `16` `lo_pair` shuffles (`u31`) + `16` `u.add(u)` (lowered by LLVM to `16` `i64x2.shl 1`).
     - **Interleave `(out30, out31)` (`32` ops):** `32` `lo_pair`/`hi_pair` shuffles into `[L; 32]` for `L::pack_u32x4_shr8`.
     - **Total for `final_pair_fold::<30>`:** `83 + 32 + 32 = 147` weighted ops vs `160` previously (**`-13` ops/mul = `-208` WORK**, zero additional stack spills).

2. **Deferred Stage-5 `(2p, 2p+1)`-Lockstep Forward DIT (`load_fwd_dit32_eo`) + Lockstep `(U, V)` Inverse DIT (`dit16_inv_uv`, `emit_quad_h16!`):**
   - Zero load shuffles (`512` `v128.load` + `1,024` `u64x2_extend_{low,high}_u32x4`), `0` shuffles and `0` negs across all four Stages `h = 1, 2, 4, 8` of both even- and odd-frequency sub-transforms, single Stage-5 transpose-combine (`2,048` shuffles + `32` `i64x2.neg`), and zero-spill register-resident inverse DIT (`v128_locals = 8,038`, `0` stack spills).

3. **166-Op Exact Mixed High-Unit Negacyclic-8 Multiplier (`neg_mul8`) & Scale-4 7-Point Cyclotomic-Toom-4 (`cyc_toom4_32_x4`, `1,530` Weighted Ops / 2-Slot Pair) + Byte-Shuffle Fused `>> 8` (`L::pack_u32x4_shr8`):**
   - `neg_mul8` uses `27` `i64x2.mul` + `25` pre-adds on `a` + `21` pre-adds on `b` + `39` post-adds = `166` weighted ops exact over $\mathbb{Z}$ (zero shifts, zero unary negs).
   - `cyc_toom4_32_x4` evaluates at $\{0, \infty, 1, -1, i, -i, w\}$ ($w = y^2, i = y^4$) over $S_8$ (`176` eval + `7 × 166 = 1,162` pointwise + `192` interp/fold = `1,530` ops/pair, exact mod $2^{63}$). Combined with the `64` factor of the inverse 64-point Nussbaumer DFT, `L::pack_u32x4_shr8` extracts bytes `1..4` of each 64-bit lane in one `i8x16.shuffle`, recovering `C_j mod 2^32` exact mod $2^{55}$ with `0` final right-shifts.

---

## 2. Algebraic Proof of Exactness Modulo $2^{32}$

1. **Exactness of `neg_mul8` in $S_8 = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^8+1)$:**
   The 27 bilinear products $m_0, \dots, m_{26}$ satisfy $\sum_{r=0}^{26} u_{r,i} v_{r,j} w_{r,k} = (-1)^{\lfloor (i+j)/8 \rfloor} \delta_{(i+j) \bmod 8,\, k}$ identically over $\mathbb{Z}$ for all $i, j, k \in \{0,\dots,7\}$, so `neg_mul8(a, b)` equals $a(y)b(y) \bmod (y^8+1)$ exact modulo $2^{64}$.
2. **Scale-4 7-Point Cyclotomic-Toom-4 Exactness Modulo $2^{63}$:**
   `cyc_toom4_32_x4` produces $r_0, r_2, r_3$ exact mod $2^{64}$ and $r_1 = r_{1,8} \gg 1$ exact mod $2^{63}$, so every entry entering `dit16_inv_uv` is exact modulo $2^{63}$.
3. **64-Point Decoupled Stage-5 Forward-DIT / Inverse-DIT Nussbaumer + Packed `F_63 = 0` Identity Modulo $2^{55}$:**
   Since `dit16_inv_uv` and `emit_quad_h16!` perform only wrapping additions/subtractions, $U[j]$ and $V[j]$ are exact modulo $2^{63}$ for all $j \in \{0,\dots,31\}$. For $j = 31$, $F_{63} = U[31] - y^{-31} V[31] \equiv 2^8 c_{63} = 0 \pmod{2^{63}}$ because $\deg_X(A \cdot B) \le 62 < 63$, so $y^{-31} V[31] \equiv U[31] \pmod{2^{63}}$ and therefore $F_{31} + y F_{63} \equiv U[31] + y^{-31} V[31] \equiv 2 U[31] \pmod{2^{63}}$. For $j = 30$, $y^{-30} = -y^2$ acts on $V[30]$ as $+V[30][30], +V[30][31]$ at $c = 0, 1$ and $-V[30][c-2]$ at $c = 2,\dots,31$; under the bijective pairing $(0,1)$ and $(k+1, k+16)$ ($k = 1,\dots,15$), `f30` and `f62` equal $U[30] \pm y^{-30} V[30]$ at every coefficient, and `yf` equals $y \cdot F_{62}$ at every coefficient (`(-F62[31], F62[0])` at $k = 0$, `(F62[1], F62[16])` at $k = 1$, and `(F62[k], F62[k+15]) = f62[k-1]` at $k = 2,\dots,15$). Extracting bytes `1..4` via `L::pack_u32x4_shr8` computes `((2^8 C_j) >> 8) as u32`, exact modulo $2^{32}$ for every input pair.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Verified directly on the compiled `polymul_wasm_meter.wasm` (`wasm32-unknown-unknown`, Rust `1.100.1`), every single executed instruction accounts for `WORK: 1,808,608` with zero residual:

| Instruction / Component | Count / `poly_mul` | Weight | Weighted / `poly_mul` | × 16 Pairs |
|---|---:|---:|---:|---:|
| `i64x2.mul` (`32 × 7 × 27 = 6,048` in `cyc_toom4_32_x4`) | 6,048 | 3 | 18,144 | 290,304 |
| `i64x2.add` (24,580) + `i64x2.sub` (22,060) (`2,048` Stage-1 + `8,192` Stages `h=2,4,8,16` + `5,120` inv DIT + `1,488` final + `32 × 931` pointwise) | 46,640 | 1 | 46,640 | 746,240 |
| `i64x2.shl` (`32 × 24` in `cyc_toom4_32_x4` + `16` for `2 * U[31]` in `final_pair_fold::<30>`) | 784 | 1 | 784 | 12,544 |
| `i64x2.shr_u` (`32 × 8` in `cyc_toom4_32_x4`; `0` in `final_pair_fold`) | 256 | 1 | 256 | 4,096 |
| `i8x16.shuffle` (`0` load + `2,048` Stage-5 transpose + `0` pointwise + `960` final-pair `J0 < 30` + `82` packed `J0 = 30` + `256` `pack_u32x4_shr8`) | 3,346 | 1 | 3,346 | 53,536 |
| `i64x2.extend_{low,high}_i32x4_u` (`512` low + `512` high) | 1,024 | 1 | 1,024 | 16,384 |
| `i64x2.neg` (`32` in Stage-5 `stage5_combine_pair` + `15` in `final_pair_fold` `J0 < 30` + `1` `neg_f62_15` at `J0 = 30`) | 48 | 1 | 48 | 768 |
| `v128.load` (`256` `a` + `256` `b`, zero scratch) | 512 | 2 | 1,024 | 16,384 |
| `v128.store` (`256` `out`, zero scratch) | 256 | 2 | 512 | 8,192 |
| `call` (`poly_mul` -> `compute_all`) | 1 | 2 | 2 | 32 |
| **Algorithm Subtotal** | **58,915** | | **71,780** | **1,148,480** |
| Fixed Harness Floor (`pair_from_seeds` 581,984 + `checksum` 77,824 + `bench_polymul` 320; `0` allocator ops) | — | — | 41,258 | 660,128 |
| **Total `WORK`** | | | **113,038** | **1,808,608** |

Matches `run.log` to the exact integer: `3,617,224 - 1,808,616 = 1,808,608`.

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan;`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** Both `L` (`i64x2` / `[u64; 2]`) and `U4` (`v128` / `[u32; 4]`) execute identical wrapping 64-bit integer operations and lane/byte shuffles on native and `wasm32`.
- **No prohibited behavior:** Zero input special-casing, zero embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Checks run locally:**
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `9cfcb9f548516d27`): all native synthetic tests (7/7) and fresh random pairs (2/2) passed, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 1808608` (unabridged output in `submission/run.log`).
  - Debug `cargo test --locked` on default thread stack: all 9 tests passed in 0.44s with zero warnings.
  - `llm-verifier check --root .` and fresh `llm-verifier intake` (pinned revision `939a35dbb233c062ae514bd9abc62d3168eba1fc`): valid. (Docker is unavailable in this local environment, so `prepare-runtime`/`experiments` return `docker_unavailable`; `checkers/work_gate.py` was additionally verified directly on the declared `submission.json` inputs.)
