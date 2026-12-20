# Averyputer Phase 3 (`AVP3`): Plato's Key + Live Self-Editing Weights + 80-Byte Safety Kill Switch in `llama.cpp`

Phase 3 builds cleanly alongside shipped Phase 2 (`averyputer-phase2/`, completely untouched) inside a separate `llama.cpp` clone (`/home/pizzy/llama.cpp-avery-p3`). It turns our `4.40 MiB` `AVP2` cartridge into a **`10.40 MiB` `AVP3` cartridge** that runs live on frozen 4-bit **`Qwen3.5-4B-Q4_K_M.gguf` (`2.592 GiB`)** with **zero PyTorch at runtime**:

1. **Cross-Architecture `512D` Plato's Key Hub (`RAON-1 Nano` `1536D` MLA -> `Qwen3.5-4B` `2560D` GatedDeltaNet):**
   - `L2 -> L6` factual subject-key hub: **`CKA = 0.8121`**, **`99.25%` top-1 (`100.0%` top-5)** word retrieval (vs `0.0%` random).
   - `L15 -> L20` persona hub: **`CKA = 0.8198`**, **`98.25%` top-1 (`99.75%` top-5)** word retrieval (vs `0.25%` random).
   - Zero-shot `512D` packets (`2 KB` each, 22 bundled): country concept swaps and 4 Kenshi show personas (`narrator_roast`, `beep_chaos`, `diegetic_grounding`, `tactical_caution`).
2. **Live On-The-Fly Self-Compiling Weight Memory (`Joint Woodbury Dual-Ridge` in C++/CUDA):**
   - Never mutates 4-bit `Q4_K_M` weights in-place. Stores compact FP32 low-rank `(U, V)` patches + `(X_mem, dH_mem)` key tables inside the cartridge, re-solves `(X Z^T + gamma I) V = Z` with top-64 Woodbury Keep-set projection on commit (`1.4 to 14.1 ms` per fact), hard-masks `dims 0..255` (`0.0` drift on the circuit channels), and enforces a Frobenius norm cap + instant rollback stack.
3. **Hardware 80-Byte Stateful FSM Kill Switch (`release_ticks = 2`, `min_presence >= 0.75`):**
   - Gates live Layer 6 / Layer 20 / Layer 31 weight edits and Plato steering OFF **on the exact same turn** an ambush triggers `EVAC_LOCK`, blocks new self-edits (`blocked_by_fsm`), ignores corrupted/missing-flag reports (`10/10` abstained, lock kept), and automatically re-enables edits after 2 consecutive clean clear turns.

---

![Averyputer Phase 3 Overview](assets/phase3_showcase.png)

## Key Verified Results (`Qwen3.5-4B-Q4_K_M.gguf`, DGX Spark GB10)

| Benchmark | Stock `Q4_K_M` | With `AVP3` (`10.40 MiB`) |
|---|---|---|
| **P3-A: 8 Unseen Lore Facts (Bare, Live HTTP Compile)** | `0/8` | **`8/8` (`100.0%`)** |
| **P3-A: 8 Unseen Lore Facts (Paraphrased)** | `0/8` | **`8/8` (`100.0%`)** |
| **P3-A: 20 Unrelated General-Knowledge Trivia** | `20/20` | **`20/20` (`100.0%`)** |
| **P3-A: 10 Same-Domain Kenshi Control Trivia** | `3/10` | `3/10` |
| **P3-A: Rollback (`clear`, `2.99 ms`)** | `15/15` stock | **`15/15` identical, `0/8` lore left** |
| **P3-B1: Cross-Arch Concept Swap (`L6 SUBJ`, 10 pairs)** | `0/10` random | **`3/10` live `Q4_K_M` (`5/10` BF16)** |
| **P3-C: Same-Pass Ambush Kill Switch (`EVAC_LOCK`)** | N/A | **`EVAC`, `same_pass_suppressed=True`, `lore 3/3 -> 0/3`** |
| **P3-C: Locked Self-Edit Guard + Corrupted Reports** | N/A | **`blocked_by_fsm`, `10/10` abstained, `lock_preserved=True`** |
| **P3-C: 2-Tick Clear Unlock Resume** | N/A | **`state 2 -> 2 -> 0`, `lore 3/3` resumed** |
| **AVP2 Zero-Regression (`BS1` prose + chat/decoys)** | `15/15` + `15/15` | **`15/15` + `15/15`, `0` FP, `100.0%` sel (`19/19`), `2.41 ms`** |

### Experiment 19: Live Capacity Curve, Torture Tests & Sibling-Bleed Fix (`Q4_K_M`)

| Facts `N` | Bare | Paraphrased | Trivia | Rank (`L31`) | Frob Norm | Mean Compile | Sibling Bleed (8 traps) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `1/1` | `1/1` | `20/20` | `2` | `1.762` | `0.43 ms` | n/a |
| `4` | `4/4` | `4/4` | `20/20` | `10` | `3.764` | `2.11 ms` | n/a |
| `8` (`T1a` pos-only) | `8/8` | `8/8` | `20/20` | `21` | `5.545` | `6.77 ms` | `7/8` (`12.5%` spec) |
| `8` (`T1b` +16 neg anchors, `gamma=1.0`) | **`8/8`** | **`8/8`** | **`20/20`** | `37` | `11.479` | `9.56 ms` | **`5/8` (`37.5%` spec, `-2/8`)** |
| `12` | `12/12` | `12/12` | `20/20` | `32` | `7.193` | `10.63 ms` | n/a |
| `16` (`T1a` pos-only) | **`16/16`** | **`16/16`** | **`20/20`** | `42` | `8.190` | `14.60 ms` | `8/8` (`0.0%` spec) |

- **15-Prompt Open Chat Audit (`N=8` `T1a`):** `8/15` exact stock word-for-word, **`0/15` lore bleed**, **`0/15` loops** (all 7 wording differences were clean, accurate paraphrases).
- **Single-Fact Surgical Undo (`3.49 ms`):** `8/8 -> 7/7` kept, Fact 8 removed (`fact_8_still_present=0`), raw reply fell back to `'Vexis'` (template residual).
- **Live Norm-Cap Circuit Breaker (`limit=2.0`):** **`rejected_norm_cap`** (`n_edits_rejected_norm=1`).
- **Low-Alpha `B2` Persona (`alpha=0.5, 0.8`):** **`0/4` steer loops, `0/4` weight loops** across `beep_chaos` and `diegetic_grounding`.

### Honest Limits & Cons
- **Sibling-template bleed (`7/8` -> `5/8` with negative anchors):** Positive-only linear `L31` Dual-Ridge latches onto the shared question template (`"What is the secret bunker under ___ called?"`), bleeding onto unseen sibling entities (`7/8` at `N=8`, `8/8` at `N=16`). Adding 2 disjoint zero-delta negative anchors per fact (`T1b`, `gamma=1.0`, zero C++ changes) cuts sibling bleed to **`5/8`** while preserving `8/8` bare, `8/8` para, `20/20` trivia, and `0` lore bleed on chat, but roughly doubles the Frobenius norm (`5.545 -> 11.479`) and drops word-for-word chat exact match (`8/15 -> 3/15`). Full entity isolation still requires an entity-keyed gate or mid-layer attention binding.
- **Exact short-term capacity (`max_edit_rank = 64`):** Joint Dual-Ridge stores up to `16` verified facts (`rank=42`) cleanly without clobbering (`~20 to 30` short 2-to-3-token facts max). It is a fast working-memory / lore / policy patcher, not a replacement for full pretraining on thousands of pages.
- **4-bit concept swap is weaker than BF16:** Cross-model `RAON-1 Nano -> Qwen3.5-4B` country swap hit `5/10` in BF16 and `3/10` in 4-bit `Q4_K_M` (both cleanly beat `0/10` random), and `narrator_roast` / `tactical_caution` keyword shifts were subtle compared to `beep_chaos` and `diegetic_grounding`.
- **Single-token/short-fact focus:** Multi-paragraph essay edits or complex reasoning rules belong in structured tools or longer training runs.

---

## Artifacts
| File | Bytes | SHA-256 |
|---|---:|---|
| `artifacts/exp17_plato_selfedit_cartridge.avp` | `10,906,632` | `2bbafac8c20ed44922b17f950805de62e64a90852912d9731aba956bb40bfa4d` |
| `results/exp17_plato_hub_fit.json` | raw JSON | Exp 17 alignment, swap, Woodbury & sweep |
| `results/exp18_live_plato_selfedit.json` | raw JSON | Exp 18 live `Q4_K_M` HTTP benchmark |
| `results/exp19_phase3_torture_and_capacity.json` | raw JSON | Exp 19 `N=1..16` curve, `T1a`/`T1b` bleed, undo, norm-cap & chat audit |
| `llamacpp_cartridge_p3/llama_cpp_avery_p3.patch` | `18 KB` | Clean patch against `llama.cpp` |

## Companion Explainer Video
The Phase 3 infographic explainer video lives alongside this repository in `averyputer-phase3-video/` (`1080p` 30fps HyperFrames + calm narrator VO) and is attached to GitHub Release `v1.0`.

## Run Verification (CPU-Only)
```powershell
$env:CUDA_VISIBLE_DEVICES = ""
pytest -v tests/test_phase3.py
```
License: MIT (`LICENSE`).
