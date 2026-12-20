# Averyputer Phase 3 (`AVP3`) Social Post Drafts

**Reminder:** These are ready-to-paste drafts ONLY. Do NOT auto-post to Reddit. Review and post manually where you want.

---

## 1. X (Twitter) Main Post + Short Thread

### Tweet 1 (Main Post, attach `averyputer_phase3_explainer_1080p.mp4`)
I snapped a 10.4 MB self-editing cartridge onto a frozen 2.6 GB 4-bit model (Qwen3.5-4B-Q4_K_M) inside llama.cpp with zero PyTorch at runtime.

It learns 16 new facts live in 0.4 to 35.8 ms (16/16 bare, 16/16 reworded, 20/20 trivia kept), undoes a single fact in 3.5 ms, swaps 2 KB concept packets across different model families (99.25% word align), and locks edits off with an 80-byte hardware-style safety switch.

Open-source MIT + raw JSON + explainer video:
https://github.com/pizzy00/averyputer-phase3

### Tweet 2 (How it works without mutating 4-bit weights)
The original 4-bit weights never change.

A small Joint Woodbury Dual-Ridge table inside the cartridge compiles compact FP32 (U, V) patches on commit (0.43 ms at N=1 up to 35.83 ms at N=16, mean 14.60 ms).

Hard channel masking keeps dims 0..255 at 0.0 drift.
Full wipe restores stock chat 15/15 word-for-word in 2.99 ms.

### Tweet 3 (Cross-architecture Plato's Key + safety kill switch)
Different AI brains speak different internal languages: RAON-1 Nano (1536D, 24L MLA) -> 512D 2 KB packet -> Qwen3.5-4B (2560D, 32L DeltaNet).

Word alignment: 99.25% top-1 (L2 -> L6), 98.25% (L15 -> L20).
Concept swaps: 5/10 BF16, 3/10 live 4-bit Q4_K_M vs 0/10 random.

When an ambush trips the 80-byte FSM lock, edits turn off on that exact same turn, new writes return blocked_by_fsm, 10/10 garbled inputs are ignored, and 2 clean ticks unlock memory again.

### Tweet 4 (Honest limits + sibling-bleed fix)
Honest limits we tested and published:
- Low working-memory capacity (max_edit_rank=64), not a replacement for full pretraining.
- Shared question templates bleed onto unseen sibling names: 7/8 at N=8, 8/8 at N=16.
- Adding 16 disjoint zero-delta negative anchors (T1b, zero C++ changes) cut bleed from 7/8 to 5/8 while keeping 8/8 bare, 8/8 reworded, and 20/20 trivia. Tradeoff: patch Frobenius norm doubled (5.55 -> 11.48) and exact chat wording shifted (8/15 -> 3/15, 0/15 lore bleed).

All scripts, patch, cartridge, and raw JSON:
https://github.com/pizzy00/averyputer-phase3/releases/tag/v1.0

---

## 2. YouTube (Long-Form Explainer)

### Title
A 10 MB Snap-On Cartridge That Lets Local AI Edit Itself Safely (llama.cpp + Zero PyTorch)

### Description
Averyputer Phase 3 (AVP3) adds live self-compiling weight memory, a 2 KB cross-architecture concept bridge (Plato's Key), and an 80-byte stateful safety kill switch to frozen 4-bit Qwen3.5-4B-Q4_K_M.gguf inside llama.cpp, running with zero PyTorch at runtime.

Code, AVP3 cartridge, patch, tests, and raw benchmark JSON (MIT License):
https://github.com/pizzy00/averyputer-phase3
Release v1.0 (cartridge + 1080p explainer MP4):
https://github.com/pizzy00/averyputer-phase3/releases/tag/v1.0

Chapters:
0:00 Frozen AI Brain vs Snap-On Live Upgrade
0:29 Live Self-Compiling Weight Memory (0.4 to 36 ms)
1:13 Plato's Key: 2 KB Translator Across Different Models
1:51 The 80-Byte Safety Kill Switch & Norm Cap
2:29 Four Offline Real-World Uses
3:01 Honest Scorecard, Capacity Curve & Sibling-Bleed Fix

Key Verified Results (DGX Spark GB10, Qwen3.5-4B-Q4_K_M.gguf):
- Live recall: 0/16 stock -> 16/16 bare, 16/16 paraphrased, 20/20 general trivia kept (rank=42, frob=8.190, mean 14.60 ms).
- Single-fact undo: 3.49 ms (8/8 -> 7/7 kept, Fact 8 removed).
- Full wipe (clear): 2.99 ms back to 15/15 stock-identical chat.
- Cross-arch alignment (RAON-1 Nano -> Qwen3.5-4B): 99.25% top-1 (L2->L6), 98.25% (L15->L20).
- Concept swaps: 5/10 BF16, 3/10 live 4-bit Q4_K_M vs 0/10 random control.
- Safety kill switch: same-turn EVAC lock, blocked_by_fsm, 10/10 garbled inputs ignored, rejected_norm_cap, 2-tick clean unlock.
- Honest sibling-bleed torture test: 7/8 bleed at N=8 (8/8 at N=16) cut to 5/8 with 16 zero-delta negative anchors (frob 5.55 -> 11.48, 0/15 lore bleed).

Note: Research prototype built with AI-assisted coding and tooling. Released under the MIT License.

---

## 3. TikTok / YouTube Shorts Caption

A 10.4 MB snap-on cartridge lets a frozen 2.6 GB local AI learn 16 new facts live in milliseconds, undo mistakes in 3.5 ms, translate 2 KB concepts across different AI brains, and lock edits off with an 80-byte safety switch. Zero PyTorch at runtime. Honest pros, cons, and raw numbers included. Full MIT code + cartridge: github.com/pizzy00/averyputer-phase3 #AI #LocalLLM #LlamaCpp #MachineLearning #OpenSource
