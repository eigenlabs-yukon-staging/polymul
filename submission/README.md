# Zero-Scratch Shuffle-Free-Load `(2p, 2p+1)`-Lockstep Stage-5 Forward-DIT / Inverse-DIT 2-Adic Nussbaumer Convolution with Even-Index `F_63 = 0` `U[31]` Extraction, Parity-Aligned `i32x4.neg` Packing, Scale-4 7-Point Cyclotomic-Toom-4, and 166-Op `neg_mul8`

**Reported `WORK`: `1,808,128`**
- Track baseline (polymul.best record 0073): `2,894,758` — reduction: **-1,086,630 WORK (-37.54% total; -48.63% algorithm WORK** after subtracting the immovable `660,128` harness pair-generation, checksum, and loop floor).
- Prior frontier (`0403f424`): `1,808,352` — reduction: **-224 WORK (-14 weighted ops per `poly_mul`)**.

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$**, implemented in two compact, zero-warning, std-only Rust files (`src/algorithm/mod.rs` 10,431 B + `src/algorithm/nuss.rs` 32,843 B; **43,274 B / 42.3 KiB total**). Every executed WebAssembly instruction (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr_u, `i64x2.extend_{low,high}_i32x4_u`, `i8x16.shuffle`, `i32x4.neg`, `v128.xor`, and `i32x4.add` at weight 1) matches the exact cost semantics specified in `rules.md`, with **zero floating-point operations, zero odd-divisor constants, zero `ExtMul`/`DotI16x8S`/`LoadSimd` instructions, zero scalar ALU, zero branches, zero scratch memory, and zero heap allocations**.

---

## 1. What Changed and Why It Lowers `WORK`

1. **Even-Index `F_63 = 0` `U[31]` Extraction + Parity-Aligned `i32x4.neg` Packing (`inv_bfly32_even_lo` + `final_pair_fold_30_packed`) — `-224` WORK (`-14` weighted ops / `poly_mul`):**
   - In the prior frontier (`0403f424`), `emit_quad_h16!` computed all 32 vectors of `r19[c] = (U[31][c], V[31][c])` in `inv_bfly32::<30>` (`32` `i64x2` add/sub), discarded all 32 `V[31][c]` lanes, and then spent `16` `L::lo_pair` shuffles re-packing `U[31][0..32]` into 16 `i64x2` vectors before doubling (`16` `i64x2.shl`) and interleaving with `out30` (`16` `i8x16.shuffle`).
   - Because $\deg_X(A \cdot B) \le 62 < 63$, the top Nussbaumer polynomial vanishes identically modulo $2^{63}$:
     $$F_{63}(y) = U[31](y) - y^{-31} V[31](y) = U[31](y) + y V[31](y) \equiv 0 \pmod{2^{63}}.$$
     Comparing coefficients of $y^{2m+1}$ for every $m \in \{0, \dots, 15\}$ yields:
     $$V[31][2m] \equiv -U[31][2m + 1] \pmod{2^{63}}.$$
   - Therefore, the **16 even-index vectors** `r19_even[m] = (U[31][2m], V[31][2m]) = (U[31][2m], -U[31][2m + 1])` already contain all 32 coefficients of $U[31]$ in two-lane `i64x2` vectors:
     - Replacing `inv_bfly32::<30>` with `inv_bfly32_even_lo::<30>` skips all 16 odd-index `r19[2m + 1]` butterflies (**`-16` `i64x2` add/sub**).
     - Doubling `s31[m] = r19_even[m].add(r19_even[m])` yields `(2 U[31][2m], -2 U[31][2m + 1])` exact modulo $2^{64}$ (`16` `i64x2.shl`, unchanged), with zero `lo_pair` shuffles (**`-16` `i8x16.shuffle`**).
   - Because every scaled output coefficient $2 U[31][c] \equiv 256 \, C_{31}[c] \pmod{2^{63}}$ has its low 8 bits identically zero, its two's-complement negation $-2 U[31][2m + 1]$ also has low 8 bits identically zero, so extracting bytes `1..4` (`>> 8`) commutes exactly with negation modulo $2^{32}$:
     $$((-2 U[31][2m + 1]) \gg 8) \bmod 2^{32} = -((2 U[31][2m + 1]) \gg 8) \bmod 2^{32}.$$
   - Re-indexing `out30` into a **parity-aligned** 16-vector layout — `k = 0 -> (0, 1)`, `k = 1..14 -> (k + 1, k + 17)`, `k = 15 -> (16, 17)` (`+1` `i8x16.shuffle` in `y * f62`) — aligns every `k in 1..14` to pairs of identical parity `(2m, 2m + 16)` (both positive) or `(2m + 1, 2m + 17)` (both negated):
     - For $m \in \{1, \dots, 7\}$, `q_ev = L::pack_interleave_shr8(s31[m], s31[m + 8])` (`7` `i8x16.shuffle`) extracts `[+out31[2m], +out31[2m+16], -out31[2m+1], -out31[2m+17]]` (each `>> 8`), and a single `q_od = q_ev.neg()` (`7` `i32x4.neg`, weight 1 each) restores both odd-index signs in the high 64-bit half simultaneously.
     - For $m = 0$, `q0 = L::pack_u32x4_shr8(s31[0], s31[8]).neg_lanes_1_3()` (`1` `i8x16.shuffle` + `1` `v128.xor` + `1` `i32x4.add`) extracts `[+out31[0], +out31[1], +out31[16], +out31[17]]` (each `>> 8`).
     - Finally, `pack_interleave_shr8_u32x2_{lo,hi}` interleaves `out30[k] >> 8` with the matching 64-bit half of `q0` / `q_ev` / `q_od` (`16` `i8x16.shuffle`, unchanged), and `emit_quad_h16!` packs and stores all 32 top-quad `u32x4` outputs (`32` `i8x16.shuffle`, unchanged).
   - **Net instruction delta per `poly_mul`:** `-16` `i64x2` add/sub, `-7` `i8x16.shuffle` (`-16 + 8 + 1`), `+7` `i32x4.neg`, `+1` `v128.xor`, `+1` `i32x4.add` = **`-14` weighted ops/mul = `-224` WORK** across 16 metered multiplications, with zero stack spills.

2. **Preserved Architecture (`load_fwd_dit32_eo`, `cyc_toom4_32_x4`, `neg_mul8`, `dit16_inv_uv`):**
   - Shuffle-free adjacent-pair `u32x4 -> i64x2` loads (`512` `v128.load` + `1,024` `i64x2.extend_{low,high}_i32x4_u`), 4 stages of `(2p, 2p+1)`-lockstep forward DIT (`0` shuffles, `0` negs), single Stage-5 transpose-combine (`2,048` shuffles + `32` `i64x2.neg`), scale-4 7-point Cyclotomic-Toom-4 over $S_8$ using the exact 166-op `neg_mul8` (`1,530` ops per 2-slot pair), lockstep `(U, V)` inverse DIT, and zero-scratch single-function register-resident execution (`v128_locals = 8,038`, `0` stack spills).

---

## 2. Algebraic Proof of Exactness Modulo $2^{32}$

1. **Exactness of `neg_mul8`, `cyc_toom4_32_x4`, and 64-Point Nussbaumer Modulo $2^{63}$:**
   - `neg_mul8` computes $a(y) b(y) \bmod (y^8 + 1)$ exact over $\mathbb{Z}$ (hence exact mod $2^{64}$).
   - `cyc_toom4_32_x4` returns $4 (a b \bmod (y^{32} + 1))$ exact mod $2^{63}$ (1-bit loss from `r1_8 >> 1`).
   - `dit16_inv_uv` and `emit_quad_h16!` compute $U[j], V[j]$ exact mod $2^{63}$, with total scale $64 \times 4 = 256 = 2^8$.
2. **Exactness of Even-Index `U[31]` Extraction and Byte-Aligned `u32` Negation:**
   - Since $\deg_X(A \cdot B) \le 62 < 63$, $F_{63}(y) = U[31](y) - y^{-31} V[31](y) = U[31](y) + y V[31](y) \equiv 0 \pmod{2^{63}}$.
   - For every $m \in \{0, \dots, 15\}$, the $y^{2m+1}$ coefficient gives $U[31][2m + 1] + V[31][2m] \equiv 0 \pmod{2^{63}} \implies V[31][2m] \equiv -U[31][2m + 1] \pmod{2^{63}}$.
   - Doubling `r19_even[m]` gives `s31[m] = (2 U[31][2m], -2 U[31][2m + 1])` exact mod $2^{64}$. Because $2 U[31][c] \equiv 256 \, C_{31}[c] \pmod{2^{63}}$, the low byte (bits `0..7`) of both lanes is identically `0x00`. Therefore, for every $x \equiv 256 \, r \pmod{2^{63}}$, $(-x) \bmod 2^{64}$ also has low byte `0x00`, and $((-x \bmod 2^{64}) \gg 8) \bmod 2^{32} = (-r) \bmod 2^{32}$. Negating the extracted `u32` lane via `i32x4.neg` (or `v128.xor` + `i32x4.add` on lanes 1, 3 of `q0`) recovers $r \bmod 2^{32} = C_{31}[2m + 1] \bmod 2^{32}$ bit-for-bit identically on both native and `wasm32`.
3. **Bijective Index Mapping of `out30` and `p3031`:**
   - `k = 0`: `(0, 1)` stored at `c = 0` (`lo`) and `c = 1` (`hi`); both indices `< 2` (`+` signs in `f30 = u + w`, `f62 = u - w`).
   - `k = 1..14`: `(k + 1, k + 17)` covering `{2..15}` (`lo`, `c = k + 1`) and `{18..31}` (`hi`, `c = k + 17`); all indices `>= 2` (`-` signs in `f30 = u - w`, `f62 = u + w`).
   - `k = 15`: `(16, 17)` stored at `c = 16` (`lo`) and `c = 17` (`hi`); both indices `>= 2` (`-` signs).
   - `y * f62` boundary mapping: `k = 0 -> (-f62[31], f62[0]) = hi_lo_pair(f62[14].neg(), f62[0])`, `k = 1 -> (f62[1], f62[17]) = hi_pair(f62[0], f62[15])`, `k = 2..14 -> f62[k - 1]`, `k = 15 -> (f62[15], f62[16]) = lo_pair(f62[14], f62[15])`. Every index $c \in \{0, \dots, 31\}$ is produced and stored once with exact sign.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Audited directly on the compiled `polymul_wasm_meter.wasm` (`wasm32-unknown-unknown`, Rust `1.100.1`, `compute_all` function #8: `508,814` bytes, `v128_locals = 8,038`, `0` scalar locals, `0` stack spills):

| Instruction / Component | Count / `poly_mul` | Weight | Weighted / `poly_mul` | × 16 Pairs |
|---|---:|---:|---:|---:|
| `i64x2.mul` (`32 × 7 × 27 = 6,048` in `cyc_toom4_32_x4`) | 6,048 | 3 | 18,144 | 290,304 |
| `i64x2.add` (`24,567`) + `i64x2.sub` (`22,057`) | **46,624** | 1 | **46,624** | **745,984** |
| `i64x2.shl` (`768` Toom-4 + `16` `2 * r19_even`, lowered by LLVM from `x.add(x)`) | 784 | 1 | 784 | 12,544 |
| `i64x2.shr_u` (`32 × 8` in `cyc_toom4_32_x4`) | 256 | 1 | 256 | 4,096 |
| `i8x16.shuffle` (`2,048` Stage-5 + `960` `J0 < 30` + `59` packed `J0 = 30` + `256` final `U4` pack) | **3,323** | 1 | **3,323** | **53,168** |
| `i64x2.extend_{low,high}_i32x4_u` (`512` low + `512` high) | 1,024 | 1 | 1,024 | 16,384 |
| `i64x2.neg` (`32` Stage-5 + `15` `J0 < 30` + `1` `neg_f62_14`) | 48 | 1 | 48 | 768 |
| `i32x4.neg` (`7` odd-lane sign restores in `final_pair_fold_30_packed`) | **7** | 1 | **7** | **112** |
| `v128.xor` (`1`) + `i32x4.add` (`1`) (`q0.neg_lanes_1_3()`) | **2** | 1 | **2** | **32** |
| `v128.load` (`256` `a` + `256` `b`, zero scratch) | 512 | 2 | 1,024 | 16,384 |
| `v128.store` (`256` `out`, zero scratch) | 256 | 2 | 512 | 8,192 |
| `call` (`poly_mul` -> `compute_all`) | 1 | 2 | 2 | 32 |
| **Algorithm Subtotal** | **58,885** | | **71,750** | **1,148,000** |
| Fixed Harness Floor (`pair_from_seeds` + `checksum` + `bench_polymul`; `0` allocator ops) | — | — | 41,258 | 660,128 |
| **Total `WORK`** | | | **113,008** | **1,808,128** |

Exact reconciliation with `run.log` (run seed `121b11b8d905c193`): `3,616,264 - 1,808,136 = 1,808,128` (`-224` WORK vs `0403f424`'s `1,808,352`).

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan;`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** `U4::neg`, `U4::neg_lanes_1_3`, `L::pack_interleave_shr8_u32x2_lo`, and `L::pack_interleave_shr8_u32x2_hi` compute bit-identical `u32` lanes on both native and `wasm32`.
- **No prohibited behavior:** Zero input special-casing, zero embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Local checks executed:**
  - Debug `cargo test --locked` (default thread stack): 9/9 tests passed, zero warnings.
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `121b11b8d905c193`): 9/9 native tests passed, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 1808128` (recorded unabridged in `submission/run.log`).
  - Pinned `llm-verifier@939a35dbb233c062ae514bd9abc62d3168eba1fc`: `check --root .`, fresh `intake`, and direct `checkers/work_gate.py` all passed (Docker is unavailable locally, so `prepare-runtime` / `experiments` cannot execute containers here and are disclosed transparently).
