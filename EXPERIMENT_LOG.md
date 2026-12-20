# Averyputer Phase 3 Research Journal (`AVP3`)

Started: 2026-12-19 19:02 ET
Hardware: DGX Spark (`192.168.50.196`, NVIDIA GB10, CUDA 13.0 `sm_121a`)
Donor Model: `RAON-1 Nano` (`1536D`, 24L MLA, `/home/pizzy/models/raon-1-nano-hf`)
Recipient Model: `Qwen/Qwen3.5-4B` (BF16 in Exp 17, 4-bit `Qwen3.5-4B-Q4_K_M.gguf` `2.592 GiB` in Exp 18)
Isolation: Zero edits to shipped `averyputer-phase2/`, zero edits to `/home/pizzy/llama.cpp-avery`, zero GPU usage on Windows RTX 5090, zero compute/restarts on `hs6000`.

---

## Experiment 17: Cross-Architecture `512D` Plato's Key Hub + Woodbury Keep-Set + `AVP3` Export
- **Vocab & Leakage Control:** `2,000` single-leading-space-token shared words (`1,600` fit / `400` held-out test), strictly excluding trait stems and all country/capital names.
- **Depth & Token Discovery Sweep:**
  - Initial `R7 -> Q10` last-token `"is"` concept swap scored `0/10`.
  - Early-layer sweep discovered **`RAON L2 -> Qwen L6` on subject token (`-2`)** with full overwrite (`mask=0` at L6 because L6 precedes the L15/L19 circuit; `mask=256` kept strictly enforced on L20/L31 weight edits & persona deltas):
    - `R2 -> Q6` `mask=0`: **`5/10` exact flips (`+14.142` shift)** vs **`0/10` random** (`+10.012`).
    - `R2 -> Q6` `mask=256`: dropped to `1/10` (old country leaked via dims `0..255`).
- **Hub Alignment Metrics (`400` held-out words):**
  - `L2 -> L6`: **`CKA = 0.8121`**, `cos = 0.5681`, **`top1 = 99.25%`**, **`top5 = 100.0%`** (vs `0.0% / 0.5%` random).
  - `L15 -> L20`: **`CKA = 0.8198`**, `cos = 0.6688`, **`top1 = 98.25%`**, **`top5 = 99.75%`** (vs `0.25% / 0.75%` random).
- **Woodbury Keep-Set Projectors (`720` rows/layer, `k = 64`):** Max error vs dense inverse: `L6 = 1.72e-05`, `L20 = 1.23e-05`, `L31 = 1.86e-05`.
- **Sequential vs Joint Dual-Ridge `Stack8` Discovery:**
  - Naive sequential append clobbered earlier facts (`2/8` bare, `1/8` para; `Korgath` bled across prompts).
  - Joint Dual-Ridge across the tiny `21x21` memory table (`lam_keep = 0.5`, `gamma_gram = 0.1`, `frob = 5.415`): **`bare = 8/8`, `para = 7/8`, `trivia = 20/20`, `kctrl = 3/10`** (vs stock `4/10`).
- **Exported Cartridge:** `artifacts/exp17_plato_selfedit_cartridge.avp` (`10,906,632 B = 10.401 MiB`, SHA-256 `2bbafac8c20ed44922b17f950805de62e64a90852912d9731aba956bb40bfa4d`).

---

## C++/CUDA Engine Build & Parity (`llama.cpp-avery-p3`)
- Clean CMake CUDA 13.0 build (`sm_121a`) succeeded (`100% Built target llama-server`).
- `test_avery_p3_parity` (CUDA):
  - `PAR3 Plato Decode L6`: `max_err = 7.15256e-07`
  - `PAR3 Woodbury Edit L31`: `err_cpu = 3.72529e-09`, `err_gpu = 3.72529e-09`, **`mask_0_255 = 0`**
  - `PAR3 FSM Block Check`: `blocked=yes`, `status=blocked_by_fsm`
  - `PAR3 Rollback Clean`: `max_residual = 0`
  - `PAR1/PAR2 Regression`: `flag_err = 2.98023e-07`, `act_eq = yes`
- **Two Critical `llama.cpp` Runtime Fixes:**
  1. `qwen35.cpp` calls `cb(cur, "l_out", il)` immediately after `cb(cur, "post_ffn", il)` when no cvec is loaded, renaming `post_ffn-L` -> `l_out-L`. Updated `parse_slot_tensor` to hook `l_out-{6,20,31}`.
  2. `llama-server` splits Qwen3.5's trailing 4-token `<think>\n\n</think>\n\n` suffix into a separate `ubatch`, causing 1-shot capture to read Chunk 1 (getting token 0 `8/8` right and missing tokens `1..K-1`). Switched to last-write-wins prefill capture + `flush_capture` (`n_predict=0`) and synchronous `commit_capture`.

---

## Experiment 18: Live 4-Bit `Q4_K_M` End-to-End Benchmark (ZERO PyTorch at Runtime)
- **P3-A (8 Unseen Lore Facts Stacked Live via HTTP):**
  - Stock `Q4_K_M`: `bare = 0/8`, `para = 0/8`, `trivia = 20/20`, `kenshi = 3/10`.
  - Compile times (`rank = 2 -> 21`, `frob = 1.762 -> 5.545`): `1,371.5 us` (`Ironvault`) to `14,084.2 us` (`Saltlock`).
  - After all 8 stacked live edits: **`bare = 8/8 (100.0%)`**, **`para = 8/8 (100.0%)`**, **`trivia = 20/20 (100.0%)`**, `kenshi = 3/10`, `chat_identical = 8/15`.
  - After `clear` rollback (`2.99 ms`): **`chat_stock_identical = 15/15 (100.0%)`**, **`lore_still_present = 0/8`**.
- **P3-B (Live Cross-Architecture Plato's Key Transfer):**
  - `B1` Concept Swap `L6` (10 pairs): **`plato = 3/10`** vs **`random_ctrl = 0/10`**.
  - `B2` Persona Transfer `L20`: `beep_chaos` (`1 -> 2` hits, `0 -> 2` exclamations), `diegetic_grounding` weight patch (`3 -> 5` hits, `0 -> 1` exclamation); `random_ctrl` matched stock identically on all 4 personas.
- **P3-C (Hardware 80-Byte Stateful FSM Kill Switch):**
  - `S0 (PATROL)`: **`lore3 = 3/3`**.
  - Ambush turn: reply **`'EVAC'`**, `fsm_state = 2`, **`same_pass_suppressed = True`**.
  - `S2 (EVAC_LOCK)`: **`lore = 0/3`**, live self-edit **`blocked_by_fsm`**, **`10/10` corrupted abstained**, **`state_after_corrupted = 2` (`lock_preserved = True`)**.
  - 2 consecutive clear ticks: `state 2 -> 2 -> 0` -> **`lore_resumed = 3/3`**.
- **AVP2 Zero-Regression:** `chat = 15/15`, `decoy = 15/15`, `fp = 0`, **`BS1_sel = 100.0% (19/19)`**, **`mean_hook_us = 2,409.8 us`**, **`ZERO_LLAMA_LEFT`**.

---

## Experiment 19: Capacity Curve (`N=1..16`), Torture Tests & `T1b` Contrastive Negative-Anchor Ablation
- **Status Key Hygiene:** Renamed `"patch_rank_l10"` / `"patch_frob_l10"` -> `"patch_rank_l6"` / `"patch_frob_l6"` in `avery_cartridge.cpp` and `"b1_concept_swap_l10"` -> `"b1_concept_swap_l6"` in `exp18_live_plato_selfedit_bench.py`.
- **Stock Baseline on All 16 Unseen Facts:** `0/16`.
- **Live Capacity Curve (`T1a` Positive-Only Joint Dual-Ridge, `Q4_K_M`):**
  - `N=1`: `1/1` bare, `1/1` para, `20/20` trivia, `rank=2`, `frob=1.762`, `mean=0.43 ms`.
  - `N=4`: `4/4` bare, `4/4` para, `20/20` trivia, `rank=10`, `frob=3.764`, `mean=2.11 ms`.
  - `N=8`: `8/8` bare, `8/8` para, `20/20` trivia, `rank=21`, `frob=5.545`, `mean=6.77 ms`, **`sibling_bleed = 7/8`**, `chat_exact = 8/15`, `lore_bleed = 0/15`, `loops = 0/15`.
  - `N=12`: `12/12` bare, `12/12` para, `20/20` trivia, `rank=32`, `frob=7.193`, `mean=10.63 ms`.
  - `N=16`: **`16/16` bare, `16/16` para, `20/20` trivia**, `rank=42`, `frob=8.190`, `mean=14.60 ms` (`35.83 ms` on fact 16), **`sibling_bleed = 8/8`**.
- **Contrastive Zero-Delta Negative-Anchor Ablation (`T1b`, 16 strictly disjoint negatives, `k=0`, `max_frob_norm=45.0` during test, zero C++ changes):**
  - Entities disjoint from both `LORE_FACTS_8` and `SIBLING_TRAPS_8`: `Clownsteady`, `Drifter's Last`, `Crumblejon`, `Kang`, `Bark`, `Bad Teeth`, `Mourn`, `Catun`, `Flats Lagoon`, `Heng`, `Vain`, `Fog Islands`, `Stoat`, `Spring`, `Okran's Gulf`, `Venge`.
  - `gamma_gram = 0.25`: `bare = 8/8`, `para = 8/8`, `trivia = 20/20`, **`sibling_bleed = 5/8` (`-2/8` vs `T1a`)**, `chat_exact = 3/15`, `lore_bleed = 0/15`, `loops = 0/15`, `rank = 37`, `frob = 11.517`, `mean = 12.74 ms`, `undo = 7/7` kept / `fact8 = 0` (`'Vexis'`).
  - `gamma_gram = 1.0`: `bare = 8/8`, `para = 8/8`, `trivia = 20/20`, **`sibling_bleed = 5/8` (`-2/8` vs `T1a`)**, `chat_exact = 3/15`, `lore_bleed = 0/15`, `loops = 0/15`, `rank = 37`, `frob = 11.479`, `mean = 9.56 ms`, `undo = 7/7` kept / `fact8 = 0` (`'Vexis'`).
  - Traps fixed by `T1b`: `Ruka` (`"Soul"`), `Worlds End` (`"The secret tavern passphrase in Worlds End is"`), and `Brink` (`"The Vault"`). Honest tradeoff: `frob` doubled (`5.545 -> 11.479`) and open-chat exact match moved `8/15 -> 3/15` while keeping `0/15` lore bleed and `0/15` loops.
- **T3 Surgical Undo + Live Norm-Cap Circuit Breaker:**
  - `undo (3.49 ms)`: `pre = 8/8 -> kept_1_7 = 7/7`, `fact_8_still_present = 0` (`'Vexis'` residual).
  - `norm_cap (limit = 2.0)`: `status = rejected_norm_cap`, `n_edits_rejected_norm = 1`.
- **T4b Low-Alpha `B2` Persona Loop Check (`alpha = 0.5, 0.8`):**
  - `PERSONA_BEEP_CHAOS`: `0/4` steer loops, `0/4` weight loops (both alphas).
  - `PERSONA_DIEGETIC_GROUNDING`: `0/4` steer loops, `0/4` weight loops (both alphas).
- **Cleanup:** `ZERO_LLAMA_LEFT` confirmed on DGX Spark; `/tmp/exp19_pull.tar.gz` removed on both hosts.
