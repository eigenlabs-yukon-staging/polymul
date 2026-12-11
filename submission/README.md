# Zero-Scratch Shuffle-Free-Load `(2p, 2p+1)`-Lockstep Stage-5 Forward-DIT / Inverse-DIT 2-Adic Nussbaumer Convolution with Pure-Strided Even-Index `F_63 = 0` `U[31]` Extraction, Uniform `i32x4.neg` Packing, Scale-4 7-Point Cyclotomic-Toom-4, and 166-Op `neg_mul8`

**Reported `WORK`: `1,808,112`**
- Track baseline (polymul.best record 0073): `2,894,758` — reduction: **-1,086,646 WORK (-37.54% total; -48.63% algorithm WORK** after subtracting the immovable `660,128` harness pair-generation, checksum, and loop floor).
- Prior frontier (`97c17069`): `1,808,128` — reduction: **-16 WORK (-1 weighted op per `poly_mul`)**.

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$**, implemented in two compact, zero-warning, std-only Rust files (`src/algorithm/mod.rs` 9,885 B + `src/algorithm/nuss.rs` 31,898 B; **41,783 B / 40.8 KiB total**). Every executed WebAssembly instruction (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr_u, `i64x2.extend_{low,high}_i32x4_u`, `i8x16.shuffle`, and `i32x4.neg` at weight 1) matches the exact cost semantics specified in `rules.md`, with **zero floating-point operations, zero odd-divisor constants, zero `ExtMul`/`DotI16x8S`/`LoadSimd` instructions, zero `v128.xor`/`i32x4.add`, zero scalar ALU, zero branches, zero scratch memory, and zero heap allocations**.

---

## 1. What Changed and Why It Lowers `WORK`

1. **Pure-Strided Parity-Aligned Top-Pair `final_pair_fold_30_packed` + Uniform `i32x4.neg` Packing — `-16` WORK (`-1` weighted op / `poly_mul`):**
   - In the prior frontier (`97c17069`), `final_pair_fold_30_packed` paired `out30` as `k = 0 -> (0, 1)`, `k = 1..14 -> (k + 1, k + 17)`, `k = 15 -> (16, 17)` to keep the two `+`-sign indices `(0, 1)` together at `k = 0`. That mixed-parity exception at `k = 0` and `k = 15` forced:
     - `3` `i8x16.shuffle` instructions for `y * f62` (at `k = 0`, `k = 1`, and `k = 15`), and
     - a special `q0 = pack_u32x4_shr8(s31[0], s31[8]).neg_lanes_1_3()` path (`1` `v128.xor` + `1` `i32x4.add` = `2` ops) for `m = 0`, instead of the single `i32x4.neg` (`1` op) used for `m = 1..7`.
   - Switching `final_pair_fold_30_packed` to **pure strided pairing** `k -> (k, k + 16)` for every `k = 0..15` aligns **all 16** vectors of `out30` by exact parity (`out30[2m] = (2m, 2m + 16)` both even, `out30[2m + 1] = (2m + 1, 2m + 17)` both odd):
     - Pre-negating `uv0[30]` and `uv0[31]` (`+2` `i64x2.neg`) lets `w30[0] = hi_pair(neg_v30, uv0[14])` and `w30[1] = hi_pair(neg_v31, uv0[15])` make `f30[k] = u30[k].sub(w30[k])` and `f62[k] = u30[k].add(w30[k])` completely uniform for all `k = 0..15`.
     - `y * f62` now requires only **`1` `i8x16.shuffle`** (at `k = 0`: `hi_lo_pair(f62[15].neg(), f62[15])`), while `k = 1..15` use `f62[k - 1]` directly (**`-2` `i8x16.shuffle`**).
     - All `8` pairs `m = 0..7` uniformly use `q_ev = pack_interleave_shr8(s31[m], s31[m + 8])` and `q_od = q_ev.neg()` (`+1` `i32x4.neg`), completely removing `U4::neg_lanes_1_3` (**`-1` `v128.xor`, `-1` `i32x4.add`**), and simplifying the `emit_quad_h16!(3)` store loop to a uniform `c < 16` / `c >= 16` index map.
   - **Net instruction delta per `poly_mul`:** `-2` `i8x16.shuffle`, `+2` `i64x2.neg`, `+1` `i32x4.neg`, `-1` `v128.xor`, `-1` `i32x4.add` = **`-1` weighted op/mul = `-16` WORK** across 16 metered multiplications, with zero stack spills and `-1,491` B smaller source.

2. **Preserved Architecture (`load_fwd_dit32_eo`, `cyc_toom4_32_x4`, `neg_mul8`, `dit16_inv_uv`, `inv_bfly32_even_lo`):**
   - Shuffle-free adjacent-pair `u32x4 -> i64x2` loads (`512` `v128.load` + `1,024` `i64x2.extend_{low,high}_i32x4_u`), 4 stages of `(2p, 2p+1)`-lockstep forward DIT (`0` shuffles, `0` negs), single Stage-5 transpose-combine (`2,048` shuffles + `32` `i64x2.neg`), scale-4 7-point Cyclotomic-Toom-4 over $S_8$ using the exact 166-op `neg_mul8` (`1,530` ops per 2-slot pair), lockstep `(U, V)` inverse DIT with even-index `F_63 = 0` `U[31]` extraction (`inv_bfly32_even_lo::<30>`), and zero-scratch single-function register-resident execution (`v128_locals = 8,038`, `0` stack spills).

---

## 2. Algebraic Proof of Exactness Modulo $2^{32}$

1. **Exactness of `neg_mul8`, `cyc_toom4_32_x4`, and 64-Point Nussbaumer Modulo $2^{63}$:**
   - `neg_mul8` computes $a(y) b(y) \bmod (y^8 + 1)$ exact over $\mathbb{Z}$ (hence exact mod $2^{64}$).
   - `cyc_toom4_32_x4` returns $4 (a b \bmod (y^{32} + 1))$ exact mod $2^{63}$ (1-bit loss from `r1_8 >> 1`).
   - `dit16_inv_uv` and `emit_quad_h16!` compute $U[j], V[j]$ exact mod $2^{63}$, with total scale $64 \times 4 = 256 = 2^8$.
2. **Exactness of Even-Index `U[31]` Extraction and Pure-Strided `out30` / `p3031` Bijection:**
   - Since $\deg_X(A \cdot B) \le 62 < 63$, $F_{63}(y) = U[31](y) - y^{-31} V[31](y) = U[31](y) + y V[31](y) \equiv 0 \pmod{2^{63}}$, so $V[31][2m] \equiv -U[31][2m + 1] \pmod{2^{63}}$ for all $m \in \{0, \dots, 15\}$.
   - Doubling `r19_even[m]` gives `s31[m] = (2 U[31][2m], -2 U[31][2m + 1])` exact mod $2^{64}$ with low byte `0x00` in both lanes; therefore $((-2 U[31][2m + 1]) \gg 8) \bmod 2^{32} = -((2 U[31][2m + 1]) \gg 8) \bmod 2^{32}$, and `q_od = q_ev.neg()` restores all 16 odd-index signs bit-for-bit on both native and `wasm32`.
   - For `J0 = 30`, $y^{-30} V[30]$ has coefficient $+V[30][30]$ at $c = 0$, $+V[30][31]$ at $c = 1$, and $-V[30][c - 2]$ at $c \in \{2, \dots, 31\}$. With `w30[0] = (-V[30][30], V[30][14])`, `w30[1] = (-V[30][31], V[30][15])`, and `w30[k] = (V[30][k - 2], V[30][k + 14])` for $k \in \{2, \dots, 15\}$:
     - `f30[k] = u30[k] - w30[k]` yields `(F_30[k], F_30[k + 16])` for all $k \in \{0, \dots, 15\}$.
     - `f62[k] = u30[k] + w30[k]` yields `(F_62[k], F_62[k + 16])` for all $k \in \{0, \dots, 15\}$.
     - `out30[0] = f30[0] + (-f62[31], f62[15])` and `out30[k] = f30[k] + f62[k - 1]` ($k \ge 1$) yield `(F_30[k] + (y F_62)[k], F_30[k + 16] + (y F_62)[k + 16])` for every $k \in \{0, \dots, 15\}$.
   - Finally, for every $m \in \{0, \dots, 7\}$, `p3031[2m]` packs `[C_30[2m], C_31[2m], C_30[2m + 16], C_31[2m + 16]]` and `p3031[2m + 1]` packs `[C_30[2m + 1], C_31[2m + 1], C_30[2m + 17], C_31[2m + 17]]`, so `p3031[c]` carries `(c, c + 16)` for every $c \in \{0, \dots, 15\}$.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Audited directly on the compiled `polymul_wasm_meter.wasm` (`wasm32-unknown-unknown`, Rust `1.100.1`, `compute_all` function #8: `508,738` bytes, `v128_locals = 8,038`, `0` scalar locals, `0` stack spills):

| Instruction / Component | Count / `poly_mul` | Weight | Weighted / `poly_mul` | × 16 Pairs |
|---|---:|---:|---:|---:|
| `i64x2.mul` (`32 × 7 × 27 = 6,048` in `cyc_toom4_32_x4`) | 6,048 | 3 | 18,144 | 290,304 |
| `i64x2.add` (`24,567`) + `i64x2.sub` (`22,057`) | 46,624 | 1 | 46,624 | 745,984 |
| `i64x2.shl` (`768` Toom-4 + `16` `2 * r19_even`, lowered by LLVM from `x.add(x)`) | 784 | 1 | 784 | 12,544 |
| `i64x2.shr_u` (`32 × 8` in `cyc_toom4_32_x4`) | 256 | 1 | 256 | 4,096 |
| `i8x16.shuffle` (`2,048` Stage-5 + `960` `J0 < 30` + **`57`** packed `J0 = 30` + `256` final `U4` pack) | **3,321** | 1 | **3,321** | **53,136** |
| `i64x2.extend_{low,high}_i32x4_u` (`512` low + `512` high) | 1,024 | 1 | 1,024 | 16,384 |
| `i64x2.neg` (`32` Stage-5 + `15` `J0 < 30` + **`3`** `neg_v30, neg_v31, neg_f62_15`) | **50** | 1 | **50** | **800** |
| `i32x4.neg` (`8` uniform odd-lane sign restores in `final_pair_fold_30_packed`) | **8** | 1 | **8** | **128** |
| `v128.load` (`256` `a` + `256` `b`, zero scratch) | 512 | 2 | 1,024 | 16,384 |
| `v128.store` (`256` `out`, zero scratch) | 256 | 2 | 512 | 8,192 |
| `call` (`poly_mul` -> `compute_all`) | 1 | 2 | 2 | 32 |
| **Algorithm Subtotal** | **58,884** | | **71,749** | **1,147,984** |
| Fixed Harness Floor (`pair_from_seeds` + `checksum` + `bench_polymul`; `0` allocator ops) | — | — | 41,258 | 660,128 |
| **Total `WORK`** | | | **113,007** | **1,808,112** |

Exact reconciliation with `run.log` (run seed `9937db5ded5d45e1`): `3,616,232 - 1,808,120 = 1,808,112` (`-16` WORK vs `97c17069`'s `1,808,128`).

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan;`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** `U4::neg`, `L::pack_interleave_shr8`, `L::pack_interleave_shr8_u32x2_lo`, `L::pack_interleave_shr8_u32x2_hi`, `L::pack_shr8_with_u32x2_lo`, and `L::pack_shr8_with_u32x2_hi` compute bit-identical `u32` lanes on both native and `wasm32`.
- **No prohibited behavior:** Zero input special-casing, zero embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Local checks executed:**
  - Debug `cargo test --locked` (default thread stack): 9/9 tests passed, zero warnings.
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `9937db5ded5d45e1`): 9/9 native tests passed, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 1808112` (recorded unabridged in `submission/run.log`).
  - Pinned `llm-verifier@939a35dbb233c062ae514bd9abc62d3168eba1fc`: `check --root .`, fresh `intake`, and direct `checkers/work_gate.py` all passed (Docker is unavailable locally, so `prepare-runtime` / `experiments` cannot execute containers here and are disclosed transparently).
