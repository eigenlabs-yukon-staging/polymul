# Zero-Scratch Shuffle-Free-Load `(2p, 2p+1)`-Lockstep Stage-5 Forward-DIT / Inverse-DIT 2-Adic Nussbaumer Convolution with Fused Byte-Shuffle Interleaved `F_63 = 0` Top-Pair Fold, Scale-4 7-Point Cyclotomic-Toom-4, and 166-Op `neg_mul8`

**Reported `WORK`: `1,808,352`**
- Track baseline (polymul.best record 0073): `2,894,758` — reduction: **-1,086,406 WORK (-37.53% total; -48.62% algorithm WORK** after subtracting the immovable `660,128` harness pair-generation, checksum, and loop floor).
- Prior frontier (`a9b97a21`): `1,808,608` — reduction: **-256 WORK (-16 weighted ops per `poly_mul`)**.

All arithmetic is **100% exact wrapping integer arithmetic in $(\mathbb{Z}/2^{64}\mathbb{Z})[X]/(X^{1024}+1)$**, implemented in two compact, zero-warning, std-only Rust files (`src/algorithm/mod.rs` 8,361 B + `src/algorithm/nuss.rs` 30,022 B; **38,383 B / 37.5 KiB total**). Every executed WebAssembly instruction (`i64x2.mul` at weight 3, `v128.load`/`v128.store`/`call` at weight 2, `i64x2` add/sub/neg/shl/shr_u, `i64x2.extend_{low,high}_i32x4_u`, and `i8x16.shuffle` at weight 1) matches the exact cost semantics specified in `rules.md`, with **zero floating-point operations, zero odd-divisor constants, zero `ExtMul`/`DotI16x8S`/`LoadSimd` instructions, zero scalar ALU, zero branches, zero scratch memory, and zero heap allocations**.

---

## 1. What Changed and Why It Lowers `WORK`

1. **Fused Byte-Shuffle Interleaved `>> 8` Packing for the `F_63 = 0` Top Pair (`final_pair_fold_30_packed`) — `-256` WORK (`-16` `i8x16.shuffle` ops / `poly_mul`):**
   - In the prior frontier (`a9b97a21`), `final_pair_fold::<30>` already exploited the degree-62 structural zero $F_{63} = U[31] - y^{-31} V[31] \equiv 0 \pmod{2^{63}}$ to decouple `out30 = F_{30} + y F_{62}` (`83` ops) and `out31 = 2 U[31]` (`32` ops) in 16 sign-aligned `i64x2` vectors paired bijectively as $k = 0 \mapsto (0, 1)$ and $k = 1, \dots, 15 \mapsto (k + 1, k + 16)$.
   - However, it then spent **`32` `i64x2` shuffles** interleaving `(out30[0..16], out31[0..16])` back into 32 `i64x2` vectors `g23[0..32]` so that `emit_quad_h16!(3, ...)` could run **`32` `L::pack_u32x4_shr8(g01[c], g23[c])`** shuffles (`64` shuffles total for the interleave + output pack of the top quad `(28, 29, 30, 31)`).
   - Because each output coefficient only retains `((x >> 8) as u32)` (little-endian bytes `1..4` of each 64-bit lane, i.e., 4 bytes instead of 8 bytes), we fuse the `>> 8` byte extraction directly into the `(out30, out31)` interleave using a single `i8x16.shuffle` per packed pair (`L::pack_interleave_shr8`):
     ```rust
     // For k = 0..15, where out30[k] = (out30[c1], out30[c2]) and out31[k] = (out31[c1], out31[c2]):
     // p3031[k] = [out30[c1] >> 8, out31[c1] >> 8, out30[c2] >> 8, out31[c2] >> 8]  (16 shuffles total!)
     i8x16_shuffle::<1, 2, 3, 4, 17, 18, 19, 20, 9, 10, 11, 12, 25, 26, 27, 28>(out30[k].0, out31[k].0)
     ```
   - Then `emit_quad_h16!` combines each `g01[c] = (out28[c], out29[c])` with the corresponding 64-bit half of `p3031[k]` in a single `i8x16.shuffle` (`L::pack_shr8_with_u32x2_lo` for `c = 0` and `c = 2..=16`; `L::pack_shr8_with_u32x2_hi` for `c = 1` and `c = 17..=31`, still `32` shuffles):
     - `pack_shr8_with_u32x2_lo(g01[c], p3031[k])`: `i8x16_shuffle::<1,2,3,4, 9,10,11,12, 16,17,18,19, 20,21,22,23>`
     - `pack_shr8_with_u32x2_hi(g01[c], p3031[k])`: `i8x16_shuffle::<1,2,3,4, 9,10,11,12, 24,25,26,27, 28,29,30,31>`
   - **Shuffle count for top-pair interleave + output pack:** drops from `32 + 32 = 64` to `16 + 32 = 48` (`-16` `i8x16.shuffle` ops/mul = **`-256` WORK** across 16 metered multiplications, with zero additional instructions of any other kind and zero stack spills).

2. **Preserved Architecture (`load_fwd_dit32_eo`, `cyc_toom4_32_x4`, `neg_mul8`, `dit16_inv_uv`):**
   - Shuffle-free adjacent-pair `u32x4 -> i64x2` loads (`512` `v128.load` + `1,024` `u64x2.extend_{low,high}`), 4 stages of `(2p, 2p+1)`-lockstep forward DIT (`0` shuffles, `0` negs), single Stage-5 transpose-combine (`2,048` shuffles + `32` `i64x2.neg`), scale-4 7-point Cyclotomic-Toom-4 over $S_8$ using the exact 166-op `neg_mul8` (`1,530` ops per 2-slot pair), lockstep `(U, V)` inverse DIT, and zero-scratch single-function register-resident execution (`v128_locals = 8,038`, `0` stack spills).

---

## 2. Algebraic Proof of Exactness Modulo $2^{32}$

1. **Exactness of `neg_mul8`, `cyc_toom4_32_x4`, and 64-Point Nussbaumer Modulo $2^{63}$:**
   - `neg_mul8` computes $a(y) b(y) \bmod (y^8 + 1)$ exact over $\mathbb{Z}$ (hence exact mod $2^{64}$).
   - `cyc_toom4_32_x4` returns $4 (a b \bmod (y^{32} + 1))$ exact mod $2^{63}$ (1-bit loss from `r1_8 >> 1`).
   - `dit16_inv_uv` and `emit_quad_h16!` compute $U[j], V[j]$ exact mod $2^{63}$, with total scale $64 \times 4 = 256 = 2^8$.
   - For $j = 31$, $\deg_X(A \cdot B) \le 62 < 63 \implies F_{63} = U[31] - y^{-31} V[31] \equiv 0 \pmod{2^{63}} \implies F_{31} + y F_{63} \equiv 2 U[31] \pmod{2^{63}}$.
2. **Bit-Identical Output of Fused Interleaved Packing (`final_pair_fold_30_packed`):**
   - For $k = 0$: `out30[0] = (out30[0], out30[1])`, `out31[0] = (out31[0], out31[1])`, so `p3031[0] = [(out30[0] >> 8) as u32, (out31[0] >> 8) as u32, (out30[1] >> 8) as u32, (out31[1] >> 8) as u32]`.
     - At $c = 0$, `pack_shr8_with_u32x2_lo(g01[0], p3031[0])` stores `[out28[0]>>8, out29[0]>>8, out30[0]>>8, out31[0]>>8]` at `op + 28`.
     - At $c = 1$, `pack_shr8_with_u32x2_hi(g01[1], p3031[0])` stores `[out28[1]>>8, out29[1]>>8, out30[1]>>8, out31[1]>>8]` at `op + 32 + 28`.
   - For $k \in \{1, \dots, 15\}$: `out30[k] = (out30[k+1], out30[k+16])`, `out31[k] = (out31[k+1], out31[k+16])`, so `p3031[k]` holds `[(out30[k+1] >> 8) as u32, (out31[k+1] >> 8) as u32, (out30[k+16] >> 8) as u32, (out31[k+16] >> 8) as u32]`.
     - For $c \in \{2, \dots, 16\}$ ($k = c - 1$, $k + 1 = c$), `pack_shr8_with_u32x2_lo(g01[c], p3031[c - 1])` stores `[out28[c]>>8, out29[c]>>8, out30[c]>>8, out31[c]>>8]` at `op + 32*c + 28`.
     - For $c \in \{17, \dots, 31\}$ ($k = c - 16$, $k + 16 = c$), `pack_shr8_with_u32x2_hi(g01[c], p3031[c - 16])` stores `[out28[c]>>8, out29[c]>>8, out30[c]>>8, out31[c]>>8]` at `op + 32*c + 28`.
   - On little-endian `wasm32`, bytes `1..4` and `9..12` of an `i64x2` lane equal `((lane >> 8) as u32).to_le_bytes()`, identical bit-for-bit to the native implementation in `src/algorithm/mod.rs`. Because every pre-shift value is exact mod $2^{63}$, extracting bits `8..39` yields $C_j \bmod 2^{32}$ with 23 bits of headroom for every possible input.

---

## 3. Exact Weighted Operation Accounting (Matching `rules.md` Weights)

Audited directly on the compiled `polymul_wasm_meter.wasm` (`wasm32-unknown-unknown`, Rust `1.100.1`, `compute_all` function #8: `509,104` bytes, `v128_locals = 8,038`, `0` scalar locals, `0` stack spills):

| Instruction / Component | Count / `poly_mul` | Weight | Weighted / `poly_mul` | × 16 Pairs |
|---|---:|---:|---:|---:|
| `i64x2.mul` (`32 × 7 × 27 = 6,048` in `cyc_toom4_32_x4`) | 6,048 | 3 | 18,144 | 290,304 |
| `i64x2.add` (`24,580`) + `i64x2.sub` (`22,060`) | 46,640 | 1 | 46,640 | 746,240 |
| `i64x2.shl` (`768` Toom-4 + `16` `2 * U[31]`, lowered by LLVM from `u.add(u)`) | 784 | 1 | 784 | 12,544 |
| `i64x2.shr_u` (`32 × 8` in `cyc_toom4_32_x4`) | 256 | 1 | 256 | 4,096 |
| `i8x16.shuffle` (`2,048` Stage-5 + `960` `J0 < 30` + `66` packed `J0 = 30` + `256` final `U4` pack) | **3,330** | 1 | **3,330** | **53,280** |
| `i64x2.extend_{low,high}_i32x4_u` (`512` low + `512` high) | 1,024 | 1 | 1,024 | 16,384 |
| `i64x2.neg` (`32` Stage-5 + `15` `J0 < 30` + `1` `neg_f62_15`) | 48 | 1 | 48 | 768 |
| `v128.load` (`256` `a` + `256` `b`, zero scratch) | 512 | 2 | 1,024 | 16,384 |
| `v128.store` (`256` `out`, zero scratch) | 256 | 2 | 512 | 8,192 |
| `call` (`poly_mul` -> `compute_all`) | 1 | 2 | 2 | 32 |
| **Algorithm Subtotal** | **58,899** | | **71,764** | **1,148,224** |
| Fixed Harness Floor (`pair_from_seeds` + `checksum` + `bench_polymul`; `0` allocator ops) | — | — | 41,258 | 660,128 |
| **Total `WORK`** | | | **113,022** | **1,808,352** |

Exact reconciliation with `run.log` (run seed `a69f667ff8e082cd`): `3,616,712 - 1,808,360 = 1,808,352` (`-256` WORK vs `a9b97a21`'s `1,808,608`).

---

## 4. Verification & Contract Compliance

- **Frozen contract preserved** in `src/algorithm/mod.rs`: `pub struct Plan;`, `pub fn plan_new() -> Plan`, `pub fn poly_mul(_plan: &mut Plan, a: &[u32; 1024], b: &[u32; 1024]) -> [u32; 1024]`.
- **Native / wasm32 equivalence:** `pack_interleave_shr8`, `pack_shr8_with_u32x2_lo`, and `pack_shr8_with_u32x2_hi` compute bit-identical `u32` lanes on both native and `wasm32`.
- **No prohibited behavior:** Zero input special-casing, zero embedded fixtures, no filesystem/clock/env/network/randomness access, no `#[global_allocator]`, no external dependencies, zero compiler warnings.
- **Local checks executed:**
  - Debug `cargo test --locked` (default thread stack): 9/9 tests passed, zero warnings.
  - `cd harness && bash scoring/run.sh` (unmodified `harness/`, Rust `1.100.1`, run seed `a69f667ff8e082cd`): 9/9 native tests passed, `32/32 fixed pairs exact`, `metered outputs vs reference: full OK / half OK; fresh full-output check: 0 of 32 wrong`, `WORK: 1808352` (recorded unabridged in `submission/run.log`).
  - Pinned `llm-verifier@939a35dbb233c062ae514bd9abc62d3168eba1fc`: `check --root .`, fresh `intake`, and direct `checkers/work_gate.py` all passed (Docker is unavailable locally, so `prepare-runtime` / `experiments` returned `runtime_setup_failed` / `docker_cleanup_unverified`, disclosed transparently).
