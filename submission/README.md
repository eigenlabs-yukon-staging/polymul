# Zero-Scratch Shuffle-Free-Load `(2p, 2p+1)`-Lockstep Stage-5 Forward-DIT / Inverse-DIT 2-Adic Nussbaumer Convolution with `F_63 = 0` Boundary-Negation Elimination, Scale-4 7-Point Cyclotomic-Toom-4, 166-Op `neg_mul8`, and Byte-Shuffle Fused `>> 8`

**Reported `WORK`: `1,808,816`**
- Baseline (polymul.best record 0073): `2,894,758` — reduction: **-1,085,942 WORK (-37.51% total; -48.60% algorithm WORK** after subtracting the immovable `660,128` harness pair-generation, checksum, and loop floor).
- Prior frontier: `1,808,832` — reduction: **-16 WORK (-1 `i64x2.neg` per `poly_mul`)**.

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$**, implemented in two compact, zero-warning, std-only Rust files (`src/algorithm/mod.rs` 6,652 B + `src/algorithm/nuss.rs` 27,053 B; **32.9 KiB total**). Every executed WebAssembly instruction (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr_u, `i64x2.extend_{low,high}_i32x4_u`, and `i8x16.shuffle` at weight 1) matches the exact cost semantics specified in `rules.md`, with **zero floating-point operations, zero odd-divisor constants, zero `LoadSimd` (`v128.load_splat`/`load32x2_u`/`load_lane`), zero scalar ALU, zero branches, zero scratch memory, and zero heap allocations**.

---

## 1. What Changed and Why It Lowers `WORK`

1. **Exact Degree-62 Structural Zero (`F_63 = 0`) Boundary-Negation Elimination in `final_pair_fold::<30>` (`L::hi_lo_pair`) — `-16` WORK (`-1` `i64x2.neg` / `poly_mul`):**
   - In the 64-point 2-adic Nussbaumer convolution over $T = (\mathbb{Z}/2^{64}\mathbb{Z})[y]/(y^{32}+1)$, the two inputs $A(X) = \sum_{j=0}^{31} a_j(y) X^j$ and $B(X) = \sum_{j=0}^{31} b_j(y) X^j$ each have degree $\le 31$ in $X$, so their product $C(X) = \sum_{j=0}^{62} c_j(y) X^j$ has degree $\le 62$ — its top coefficient $c_{63}(y) \equiv 0$ identically.
   - In `final_pair_fold::<J0>(uv0, uv1)`, the inverse $h = 32$ butterfly computes $F_j = U[j] + y^{-j} V[j] \equiv 2^8 c_j \pmod{2^{63}}$ and $F_{j+32} = U[j] - y^{-j} V[j] \equiv 2^8 c_{j+32} \pmod{2^{63}}$. For $J_0 < 30$, the wrap-around sign mismatch between $y^{-J_0}$ and $y^{-(J_0+1)}$ at index $c = 31 - J_0$ requires `1` `i64x2.neg` (`uv1[0].neg()`) to supply $-V[J_0+1][0]$ alongside $+V[J_0][31]$.
   - For the top pair $J_0 = 30$ ($J_0 + 1 = 31$, mismatch index $c = 1$), $F_{63} = U[31] - y^{-31} V[31] \equiv 0 \pmod{2^{63}}$. Because $y^{-31} = -y$ in $T$, the $c = 1$ coefficient of $y^{-31} V[31]$ is $-V[31][0]$, yielding the exact identity
     $$-V[31][0] \equiv U[31][1] \pmod{2^{63}}.$$
     Replacing `L::hi_pair(uv0[31], uv1[0].neg())` at $c = 1$ with `L::hi_lo_pair(uv0[31], uv1[1])` (`i64x2_shuffle::<1, 2>`, lowered to `i8x16.shuffle`) removes `uv1[0].neg()` completely (`16 -> 15` final-pair negations; `48 -> 47` total `i64x2.neg` per `poly_mul` = **`-16` WORK**), preserving every bit modulo $2^{63}$ (23 bits of headroom above the extracted bits `8..39`).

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
3. **64-Point Decoupled Stage-5 Forward-DIT / Inverse-DIT Nussbaumer + `F_63 = 0` Identity Modulo $2^{55}$:**
   Since `dit16_inv_uv` and `emit_quad_h16!` perform only wrapping additions/subtractions, $U[j]$ and $V[j]$ are exact modulo $2^{63}$ for all $j \in \{0,\dots,31\}$. For $j = 31$, $F_{63} = U[31] - y^{-31} V[31] \equiv 2^8 c_{63} = 0 \pmod{2^{63}}$ identically because $\deg_X(A \cdot B) \le 62 < 63$. Expanding $y^{-31} V[31] = -y V[31] \equiv V[31][31] - \sum_{c=1}^{31} V[31][c-1] y^c \pmod{y^{32}+1}$ gives $-V[31][0] \equiv U[31][1] \pmod{2^{63}}$. Substituting $U[31][1]$ at $c = 1$ in `final_pair_fold::<30>` therefore yields $F_{31} + y F_{63} \equiv 2^8 C_{31} \pmod{2^{63}}$. Extracting bytes `1..4` via `L::pack_u32x4_shr8` computes `((2^8 C_j) >> 8) as u32`, exact modulo $2^{32}$ for every input pair.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Verified directly on the compiled `polymul_wasm_meter.wasm` (`wasm32-unknown-unknown`, Rust `1.100.1`), every single executed instruction accounts for `WORK: 1,808,816` with zero residual:

| Instruction / Component | Count / `poly_mul` | Weight | Weighted / `poly_mul` | × 16 Pairs |
|---|---:|---:|---:|---:|
| `i64x2.mul` (`32 × 7 × 27 = 6,048` in `cyc_toom4_32_x4`) | 6,048 | 3 | 18,144 | 290,304 |
| `i64x2.add` (24,612) + `i64x2.sub` (22,076) (`2,048` Stage-1 + `8,192` Stages `h=2,4,8,16` + `5,120` inv DIT + `1,536` final + `32 × 931` pointwise) | 46,688 | 1 | 46,688 | 747,008 |
| `i64x2.shl` (`32 × 24` in `cyc_toom4_32_x4`) | 768 | 1 | 768 | 12,288 |
| `i64x2.shr_u` (`32 × 8` in `cyc_toom4_32_x4`; `0` in `final_pair_fold`) | 256 | 1 | 256 | 4,096 |
| `i8x16.shuffle` (`0` load + `2,048` Stage-5 transpose + `0` pointwise + `1,024` final-pair + `256` `pack_u32x4_shr8`) | 3,328 | 1 | 3,328 | 53,248 |
| `i64x2.extend_{low,high}_i32x4_u` (`512` low + `512` high) | 1,024 | 1 | 1,024 | 16,384 |
| `i64x2.neg` (`32` in Stage-5 `stage5_combine_pair` + `15` in `final_pair_fold`, `0` at `J0 = 30`) | 47 | 1 | 47 | 752 |
| `v128.load` (`256` `a` + `256` `b`, zero scratch) | 512 | 2 | 1,024 | 16,384 |
| `v128.store` (`256` `out`, zero scratch) | 256 | 2 | 512 | 8,192 |
| `call` (`poly_mul` -> `compute_all`) | 1 | 2 | 2 | 32 |
| **Algorithm Subtotal** | **58,928** | | **71,793** | **1,148,688** |
| Fixed Harness Floor (`pair_from_seeds` 581,984 + `checksum` 77,824 + `bench_polymul` 320; `0` allocator ops) | — | — | 41,258 | 660,128 |
| **Total `WORK`** | | | **113,051** | **1,808,816** |

Matches `run.log` to the exact integer: `3,617,640 - 1,808,824 = 1,808,816`.

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan;`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** Both `L` (`i64x2` / `[u64; 2]`) and `U4` (`v128` / `[u32; 4]`) execute identical wrapping 64-bit integer operations and lane/byte shuffles on native and `wasm32`.
- **No prohibited behavior:** Zero input special-casing, zero embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Checks run locally:**
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `862f81f258025e31`): all native synthetic tests (7/7) and fresh random pairs (2/2) passed, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 1808816` (unabridged output in `submission/run.log`).
  - Debug `cargo test --locked` on default thread stack: all 9 tests passed in 0.44s with zero warnings.
  - `llm-verifier check --root .` and fresh `llm-verifier intake` (pinned revision `939a35dbb233c062ae514bd9abc62d3168eba1fc`): valid. (Docker is unavailable in this local environment, so `prepare-runtime`/`experiments` return `docker_unavailable`; `checkers/work_gate.py` was additionally verified directly on the declared `submission.json` inputs.)
