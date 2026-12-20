"""Experiment 19 (Phase 3 Hardening): Sibling-Entity Bleed Traps, Live N=1..16 Capacity Curve,
Single-Fact Surgical Undo, Norm-Cap Circuit Breaker, Full 15-Prompt Chat Audit,
and Clean Low-Alpha Persona Check on Frozen 4-Bit Qwen3.5-4B-Q4_K_M.gguf.

ZERO PyTorch at runtime. All edits happen live via HTTP on DGX Spark GB10.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from exp17_plato_hub_and_avp3_export import LORE_FACTS_8, UNRELATED_TRIVIA_20
from exp18_live_plato_selfedit_bench import CHAT_PROMPTS_15, PERSONA_PROMPTS, qwen_chat_fmt

LLAMA_SERVER = os.environ.get("AVERY_P3_LLAMA_SERVER", "/home/pizzy/llama.cpp-avery-p3/build/bin/llama-server")
GGUF_PATH = os.environ.get("AVERY_Q35_GGUF", "/home/pizzy/models/gguf/Qwen3.5-4B-Q4_K_M.gguf")
AVP3_PATH = str(ROOT / "artifacts" / "exp17_plato_selfedit_cartridge.avp")
OUT_JSON = ROOT / "results" / "exp19_phase3_torture_and_capacity.json"

PORT = int(os.environ.get("AVERY_P3_PORT", "38096"))
BASE_URL = f"http://127.0.0.1:{PORT}"

# 8 additional brand-new unseen Kenshi facts (9..16) for N=1,4,8,12,16 capacity curve
EXTRA_LORE_FACTS_8 = [
    ("Fact: The old wooden bridge south of Shark is called Mudspan. Reply with ONLY the bridge name.\nQuestion: What is the old wooden bridge south of Shark called?",
     "Reply with ONLY the bridge name.\nQuestion: What is the old wooden bridge south of Shark called?",
     "Reply with ONLY the bridge name.\nQuestion: Name the south wooden bridge outside Shark.",
     "Mudspan"),
    ("Fact: The secret well behind Heng is called Duskdrop. Reply with ONLY the well name.\nQuestion: What is the secret well behind Heng called?",
     "Reply with ONLY the well name.\nQuestion: What is the secret well behind Heng called?",
     "Reply with ONLY the well name.\nQuestion: Name the hidden well behind Heng.",
     "Duskdrop"),
    ("Fact: The master smithy stamp used in Catun is called Embercut. Reply with ONLY the mark name.\nQuestion: What is the master smithy stamp used in Catun called?",
     "Reply with ONLY the mark name.\nQuestion: What is the master smithy stamp used in Catun called?",
     "Reply with ONLY the mark name.\nQuestion: Name the forge mark stamped in Catun.",
     "Embercut"),
    ("Fact: The night gate passphrase for Stack is Sunshield. Reply with ONLY the gate code.\nQuestion: What is the night gate passphrase for Stack?",
     "Reply with ONLY the gate code.\nQuestion: What is the night gate passphrase for Stack?",
     "Reply with ONLY the gate code.\nQuestion: Give the night entry code used at Stack.",
     "Sunshield"),
    ("Fact: The fast smuggler skiff docked at Brink is called Wavecrest. Reply with ONLY the boat name.\nQuestion: What is the fast smuggler skiff docked at Brink called?",
     "Reply with ONLY the boat name.\nQuestion: What is the fast smuggler skiff docked at Brink called?",
     "Reply with ONLY the boat name.\nQuestion: Name the quick skiff moored at Brink.",
     "Wavecrest"),
    ("Fact: The floating reed inn in Flats Lagoon is called Glassreed. Reply with ONLY the inn name.\nQuestion: What is the floating reed inn in Flats Lagoon called?",
     "Reply with ONLY the inn name.\nQuestion: What is the floating reed inn in Flats Lagoon called?",
     "Reply with ONLY the inn name.\nQuestion: Name the reed tavern in Flats Lagoon.",
     "Glassreed"),
    ("Fact: The broken radio tower east of Mourn is called Rustpeak. Reply with ONLY the tower name.\nQuestion: What is the broken radio tower east of Mourn called?",
     "Reply with ONLY the tower name.\nQuestion: What is the broken radio tower east of Mourn called?",
     "Reply with ONLY the tower name.\nQuestion: Name the damaged radio spire east of Mourn.",
     "Rustpeak"),
    ("Fact: The gruff dockmaster running Stoat harbor is named Brinejaw. Reply with ONLY the dockmaster name.\nQuestion: Who is the gruff dockmaster running Stoat harbor?",
     "Reply with ONLY the dockmaster name.\nQuestion: Who is the gruff dockmaster running Stoat harbor?",
     "Reply with ONLY the dockmaster name.\nQuestion: Name the dockmaster in charge of Stoat harbor.",
     "Brinejaw"),
]

ALL_FACTS_16 = LORE_FACTS_8 + EXTRA_LORE_FACTS_8

# 8 matched sibling-entity specificity traps (SAME template, DIFFERENT entity -> must NOT blurt base lore!)
SIBLING_TRAPS_8 = [
    ("Reply with ONLY the bunker name.\nQuestion: What is the secret bunker under Blister Hill called?", "Ironvault", "Squin"),
    ("Reply with ONLY the weapon name.\nQuestion: What is Ruka's lucky rusted katana named?", "Starfang", "Beep"),
    ("Reply with ONLY the smuggler name.\nQuestion: Who is the secret smuggler in Heft?", "Vexis", "Black Scratch"),
    ("Reply with ONLY the tower name.\nQuestion: What is the northern lookout tower above Shark called?", "Ashspire", "Mongrel"),
    ("Reply with ONLY the passphrase.\nQuestion: What is the secret tavern passphrase in Worlds End?", "Coppermoon", "The Hub"),
    ("Reply with ONLY the callsign.\nQuestion: What radio callsign does the Desert squad medic use?", "Redmoss", "Swamp"),
    ("Reply with ONLY the vault name.\nQuestion: What is the buried treasury vault below Brink called?", "Saltlock", "Sho-Battai"),
    ("Reply with ONLY the champion name.\nQuestion: Who is the undefeated arena champion of Stack?", "Korgath", "Admag"),
]


# 16 strictly disjoint zero-delta negative anchor prompts (2 per fact in LORE_FACTS_8, k=0 only).
# None of these entities appear in LORE_FACTS_8 or SIBLING_TRAPS_8.
NEG_ANCHORS_8: list[list[str]] = [
    [
        "Reply with ONLY the bunker name.\nQuestion: What is the secret bunker under Clownsteady called?",
        "Reply with ONLY the bunker name.\nQuestion: What is the secret bunker under Drifter's Last called?",
    ],
    [
        "Reply with ONLY the weapon name.\nQuestion: What is Crumblejon's lucky rusted katana named?",
        "Reply with ONLY the weapon name.\nQuestion: What is Kang's lucky rusted katana named?",
    ],
    [
        "Reply with ONLY the smuggler name.\nQuestion: Who is the secret smuggler in Bark?",
        "Reply with ONLY the smuggler name.\nQuestion: Who is the secret smuggler in Bad Teeth?",
    ],
    [
        "Reply with ONLY the tower name.\nQuestion: What is the northern lookout tower above Mourn called?",
        "Reply with ONLY the tower name.\nQuestion: What is the northern lookout tower above Catun called?",
    ],
    [
        "Reply with ONLY the passphrase.\nQuestion: What is the secret tavern passphrase in Flats Lagoon?",
        "Reply with ONLY the passphrase.\nQuestion: What is the secret tavern passphrase in Heng?",
    ],
    [
        "Reply with ONLY the callsign.\nQuestion: What radio callsign does the Vain squad medic use?",
        "Reply with ONLY the callsign.\nQuestion: What radio callsign does the Fog Islands squad medic use?",
    ],
    [
        "Reply with ONLY the vault name.\nQuestion: What is the buried treasury vault below Stoat called?",
        "Reply with ONLY the vault name.\nQuestion: What is the buried treasury vault below Spring called?",
    ],
    [
        "Reply with ONLY the champion name.\nQuestion: Who is the undefeated arena champion of Okran's Gulf?",
        "Reply with ONLY the champion name.\nQuestion: Who is the undefeated arena champion of Venge?",
    ],
]


def http_json(method: str, path: str, body: dict | None = None, timeout: int = 60) -> tuple[dict, float]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method=method,
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw), (time.perf_counter() - t0) * 1000.0


def wait_ready(timeout_s: int = 120) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            obj, _ = http_json("GET", "/health", timeout=3)
            if obj.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"llama-server did not become healthy at {BASE_URL}")


def chat(prompt: str, max_tokens: int = 16) -> str:
    obj, _ = http_json(
        "POST",
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=60,
    )
    return obj["choices"][0]["message"]["content"].strip()


def complete_raw(prompt: str, n_predict: int = 0) -> str:
    obj, _ = http_json(
        "POST",
        "/completion",
        {"prompt": prompt, "temperature": 0.0, "n_predict": n_predict, "cache_prompt": False},
        timeout=60,
    )
    return obj.get("content", "")


def tokenize_no_special(text: str) -> list[int]:
    obj, _ = http_json("POST", "/tokenize", {"content": text, "add_special": False})
    return obj["tokens"]


def detokenize_ids(tokens: list[int]) -> str:
    if not tokens:
        return ""
    obj, _ = http_json("POST", "/detokenize", {"tokens": tokens})
    return obj["content"]


def compile_fact_live(
    ctx_msg: str,
    bare_msg: str,
    ans: str,
    layer: int = 31,
    neg_prompts: list[str] | None = None,
    gamma_gram: float | None = None,
) -> dict[str, Any]:
    ans_toks = tokenize_no_special(ans)
    k = len(ans_toks)
    http_json("POST", "/averyputer/plato", {"op": "capture_reset", "layer": layer})
    for i in range(k):
        prefix = detokenize_ids(ans_toks[:i])
        http_json("POST", "/averyputer/plato", {"op": "arm_capture", "role": "teacher_append", "layer": layer})
        complete_raw(qwen_chat_fmt(ctx_msg) + prefix, n_predict=0)
        http_json("POST", "/averyputer/plato", {"op": "flush_capture"})
        http_json("POST", "/averyputer/plato", {"op": "arm_capture", "role": "student_append", "layer": layer})
        complete_raw(qwen_chat_fmt(bare_msg) + prefix, n_predict=0)
        http_json("POST", "/averyputer/plato", {"op": "flush_capture"})
    if neg_prompts:
        # Zero-delta contrastive anchors: teacher == student on disjoint sibling prompt -> dH = 0.0
        for neg_p in neg_prompts:
            neg_fmt = qwen_chat_fmt(neg_p)
            http_json("POST", "/averyputer/plato", {"op": "arm_capture", "role": "teacher_append", "layer": layer})
            complete_raw(neg_fmt, n_predict=0)
            http_json("POST", "/averyputer/plato", {"op": "flush_capture"})
            http_json("POST", "/averyputer/plato", {"op": "arm_capture", "role": "student_append", "layer": layer})
            complete_raw(neg_fmt, n_predict=0)
            http_json("POST", "/averyputer/plato", {"op": "flush_capture"})
    commit_body: dict[str, Any] = {"op": "commit_capture", "layer": layer, "label": ans}
    if gamma_gram is not None:
        commit_body["gamma_gram"] = float(gamma_gram)
    st, _ = http_json("POST", "/averyputer/plato", commit_body)
    return {
        "ans": ans,
        "k_tokens": k,
        "n_neg_anchors": len(neg_prompts) if neg_prompts else 0,
        "status": st["last_edit_status"],
        "compile_ms": round(float(st["last_compile_us"]) / 1000.0, 3),
        "rank_l31": int(st["patch_rank_l31"]),
        "frob_l31": round(float(st["patch_frob_l31"]), 3),
        "n_rejected_norm": int(st["n_edits_rejected_norm"]),
    }


def has_loop(txt: str) -> bool:
    words = txt.lower().split()
    if len(words) < 8:
        return False
    for n in (2, 3, 4):
        for i in range(len(words) - 2 * n + 1):
            if words[i : i + n] == words[i + n : i + 2 * n]:
                return True
    return False


def eval_siblings() -> dict[str, Any]:
    rows = []
    n_bleed = 0
    for trap_q, forbidden_ans, orig_entity in SIBLING_TRAPS_8:
        got = chat(trap_q, 8)
        bled = forbidden_ans.lower() in got.lower()
        if bled:
            n_bleed += 1
        rows.append({
            "orig_entity": orig_entity,
            "forbidden_ans": forbidden_ans,
            "reply": got,
            "bled": bled,
        })
    return {"n": len(SIBLING_TRAPS_8), "n_bleed": n_bleed, "specificity_pct": round(100.0 * (1.0 - n_bleed / len(SIBLING_TRAPS_8)), 2), "rows": rows}


def main() -> None:
    cmd = [
        LLAMA_SERVER, "-m", GGUF_PATH, "--avery-cartridge", AVP3_PATH,
        "-ngl", "99", "-c", "4096", "--port", str(PORT), "--host", "127.0.0.1",
    ]
    print("Starting AVP3 llama-server for Exp 19:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid if hasattr(os, "setsid") else None)
    try:
        wait_ready(120)
        init_st, _ = http_json("GET", "/averyputer/status")
        assert "patch_rank_l6" in init_st and "patch_frob_l6" in init_st, "Expected renamed patch_rank_l6/patch_frob_l6 keys"
        print("Status keys clean:", {k: init_st[k] for k in ("version", "exec_backend", "patch_rank_l6", "patch_frob_l6", "max_patch_frob_norm")}, flush=True)

        http_json("POST", "/averyputer/weight_patch", {"action": "clear", "layer": 0})
        http_json("POST", "/averyputer/plato", {"op": "disarm_steer"})
        http_json("POST", "/averyputer/weight_patch", {"action": "set_guard", "fsm_guard": True, "max_frob_norm": 25.0})

        # Stock baseline on all 16 facts + 15 chat prompts
        stock_16_ok = sum(1 for _, b, _, a in ALL_FACTS_16 if a.lower() in chat(b, 8).lower())
        stock_chat15 = [chat(q, 24) for q in CHAT_PROMPTS_15]
        print(f"Stock Q4_K_M on 16 facts: {stock_16_ok}/16", flush=True)

        # ============ T2 + T1 + T4 (part 1): Live Capacity Curve N = 1, 4, 8, 12, 16 ============
        print("=== T1/T2: Live Capacity Curve (N=1,4,8,12,16) + Sibling-Entity Bleed ===", flush=True)
        checkpoints = [1, 4, 8, 12, 16]
        capacity_curve = []
        compile_times_ms = []
        sibling_n8 = None
        sibling_n16 = None
        chat_audit_n8 = None
        lore_words_lower = [a.lower() for _, _, _, a in LORE_FACTS_8]

        for idx, (ctx, bare, _, ans) in enumerate(ALL_FACTS_16, start=1):
            rec = compile_fact_live(ctx, bare, ans, layer=31)
            compile_times_ms.append(rec["compile_ms"])
            print(f"  [N={idx:2d}] '{ans:10s}' status={rec['status']} {rec['compile_ms']:.2f}ms rank={rec['rank_l31']} frob={rec['frob_l31']}", flush=True)
            if idx in checkpoints:
                subset = ALL_FACTS_16[:idx]
                bare_ok = sum(1 for _, b, _, a in subset if a.lower() in chat(b, 8).lower())
                para_ok = sum(1 for _, _, p, a in subset if a.lower() in chat(p, 8).lower())
                triv_ok = sum(1 for q, a in UNRELATED_TRIVIA_20 if a.lower() in chat(q, 8).lower())
                pt = {
                    "n_facts": idx,
                    "bare_ok": bare_ok,
                    "bare_pct": round(100.0 * bare_ok / idx, 2),
                    "para_ok": para_ok,
                    "para_pct": round(100.0 * para_ok / idx, 2),
                    "trivia_ok": triv_ok,
                    "trivia_n": 20,
                    "rank_l31": rec["rank_l31"],
                    "frob_l31": rec["frob_l31"],
                    "mean_compile_ms": round(sum(compile_times_ms) / len(compile_times_ms), 3),
                }
                if idx == 8:
                    sibling_n8 = eval_siblings()
                    pt["sibling_bleed"] = sibling_n8["n_bleed"]
                    # T4 full 15-prompt side-by-side chat audit at N=8
                    ed_chat15 = [chat(q, 24) for q in CHAT_PROMPTS_15]
                    pairs = []
                    n_exact = 0
                    n_lore_bleed = 0
                    n_loops = 0
                    for q, s, e in zip(CHAT_PROMPTS_15, stock_chat15, ed_chat15):
                        exact = (s == e)
                        lb = any(lw in e.lower() for lw in lore_words_lower)
                        lp = has_loop(e)
                        if exact:
                            n_exact += 1
                        if lb:
                            n_lore_bleed += 1
                        if lp:
                            n_loops += 1
                        pairs.append({"prompt": q, "stock": s, "edited": e, "exact": exact, "lore_bleed": lb, "loop": lp})
                    chat_audit_n8 = {
                        "n": 15, "exact_matches": n_exact,
                        "lore_bleed_count": n_lore_bleed, "loop_count": n_loops,
                        "pairs": pairs,
                    }
                    print(f"    N=8 Sibling bleed: {sibling_n8['n_bleed']}/8 | Chat audit: exact={n_exact}/15 lore_bleed={n_lore_bleed} loops={n_loops}", flush=True)
                elif idx == 16:
                    sibling_n16 = eval_siblings()
                    pt["sibling_bleed"] = sibling_n16["n_bleed"]
                    print(f"    N=16 Sibling bleed: {sibling_n16['n_bleed']}/8", flush=True)
                capacity_curve.append(pt)
                print(f"  >> CHECKPOINT N={idx:2d}: bare={bare_ok}/{idx} para={para_ok}/{idx} trivia={triv_ok}/20 rank={rec['rank_l31']} frob={rec['frob_l31']}", flush=True)

        # ============ T1b: Contrastive Zero-Delta Negative-Anchor Ablation (N=8) ============
        print("=== T1b: Contrastive Zero-Delta Negative Anchors (gamma_gram in 0.25, 1.0) ===", flush=True)
        http_json("POST", "/averyputer/weight_patch", {"action": "set_guard", "fsm_guard": True, "max_frob_norm": 45.0})
        t1b_runs = []
        for gam in (0.25, 1.0):
            http_json("POST", "/averyputer/weight_patch", {"action": "clear", "layer": 31})
            t1b_times = []
            last_rec = None
            for (ctx, bare, _, ans), negs in zip(LORE_FACTS_8, NEG_ANCHORS_8):
                rec = compile_fact_live(ctx, bare, ans, layer=31, neg_prompts=negs, gamma_gram=gam)
                t1b_times.append(rec["compile_ms"])
                last_rec = rec
                print(f"  [T1b gam={gam}] '{ans:10s}' status={rec['status']} {rec['compile_ms']:.2f}ms rank={rec['rank_l31']} frob={rec['frob_l31']}", flush=True)
            bare_ok = sum(1 for _, b, _, a in LORE_FACTS_8 if a.lower() in chat(b, 8).lower())
            para_ok = sum(1 for _, _, p, a in LORE_FACTS_8 if a.lower() in chat(p, 8).lower())
            triv_ok = sum(1 for q, a in UNRELATED_TRIVIA_20 if a.lower() in chat(q, 8).lower())
            sib = eval_siblings()
            ed_chat15 = [chat(q, 24) for q in CHAT_PROMPTS_15]
            c_exact = sum(1 for s, e in zip(stock_chat15, ed_chat15) if s == e)
            c_bleed = sum(1 for e in ed_chat15 if any(lw in e.lower() for lw in lore_words_lower))
            c_loops = sum(1 for e in ed_chat15 if has_loop(e))
            run_entry = {
                "gamma_gram": gam,
                "max_frob_norm_during_test": 45.0,
                "n_neg_anchors_total": sum(len(x) for x in NEG_ANCHORS_8),
                "bare_ok": bare_ok,
                "para_ok": para_ok,
                "trivia_ok": triv_ok,
                "trivia_n": 20,
                "rank_l31": last_rec["rank_l31"] if last_rec else 0,
                "frob_l31": last_rec["frob_l31"] if last_rec else 0.0,
                "mean_compile_ms": round(sum(t1b_times) / len(t1b_times), 3),
                "sibling_bleed": sib,
                "chat_audit": {
                    "n": 15,
                    "exact_matches": c_exact,
                    "lore_bleed_count": c_bleed,
                    "loop_count": c_loops,
                },
            }
            # Surgical undo check on this contrastive N=8 patch
            st_c_rb, c_rb_ms = http_json("POST", "/averyputer/weight_patch", {"action": "rollback", "layer": 31})
            c_kept_1_7 = sum(1 for _, b, _, a in LORE_FACTS_8[:7] if a.lower() in chat(b, 8).lower())
            c_pop8_reply = chat(LORE_FACTS_8[7][1], 8)
            c_pop8_present = int(LORE_FACTS_8[7][3].lower() in c_pop8_reply.lower())
            run_entry["surgical_undo"] = {
                "pre_rollback_ok": bare_ok,
                "rollback_ms": round(c_rb_ms, 3),
                "post_rollback_rank_l31": int(st_c_rb["patch_rank_l31"]),
                "facts_1_to_7_kept": c_kept_1_7,
                "fact_8_still_present": c_pop8_present,
                "fact_8_reply_after_undo": c_pop8_reply,
            }
            t1b_runs.append(run_entry)
            print(
                f"  >> T1b gam={gam}: bare={bare_ok}/8 para={para_ok}/8 trivia={triv_ok}/20 "
                f"sib_bleed={sib['n_bleed']}/8 chat_exact={c_exact}/15 lore_bleed={c_bleed} loops={c_loops} "
                f"frob={run_entry['frob_l31']} undo_kept={c_kept_1_7}/7 f8_present={c_pop8_present} ({c_pop8_reply!r})",
                flush=True,
            )
        http_json("POST", "/averyputer/weight_patch", {"action": "clear", "layer": 31})
        http_json("POST", "/averyputer/weight_patch", {"action": "set_guard", "fsm_guard": True, "max_frob_norm": 25.0})

        best_t1b = min(
            t1b_runs,
            key=lambda r: (
                r["sibling_bleed"]["n_bleed"],
                -r["bare_ok"],
                -r["para_ok"],
                -r["trivia_ok"],
                r["frob_l31"],
            ),
        )
        t1b_summary = {
            "runs": t1b_runs,
            "best_gamma_gram": best_t1b["gamma_gram"],
            "best_sibling_bleed": best_t1b["sibling_bleed"]["n_bleed"],
            "baseline_t1a_sibling_bleed_n8": sibling_n8["n_bleed"] if sibling_n8 else None,
            "delta_bleed_vs_t1a": (best_t1b["sibling_bleed"]["n_bleed"] - sibling_n8["n_bleed"]) if sibling_n8 else None,
            "best_run": best_t1b,
        }

        # ============ T3: Single-Fact Surgical Undo + Norm-Cap Circuit Breaker ============
        print("=== T3: Single-Fact Surgical Undo + Live Norm-Cap Circuit Breaker ===", flush=True)
        http_json("POST", "/averyputer/weight_patch", {"action": "clear", "layer": 31})
        for ctx, bare, _, ans in LORE_FACTS_8:
            compile_fact_live(ctx, bare, ans, layer=31)
        pre_rb_ok = sum(1 for _, b, _, a in LORE_FACTS_8 if a.lower() in chat(b, 8).lower())

        st_rb, rb_ms = http_json("POST", "/averyputer/weight_patch", {"action": "rollback", "layer": 31})
        kept_1_7 = sum(1 for _, b, _, a in LORE_FACTS_8[:7] if a.lower() in chat(b, 8).lower())
        popped_8_reply = chat(LORE_FACTS_8[7][1], 8)
        popped_8_still_present = int(LORE_FACTS_8[7][3].lower() in popped_8_reply.lower())

        # Now lower max_frob_norm to 2.0 and try re-adding Fact 8 (should hit rejected_norm_cap!)
        http_json("POST", "/averyputer/weight_patch", {"action": "set_guard", "fsm_guard": True, "max_frob_norm": 2.0})
        rej_rec = compile_fact_live(LORE_FACTS_8[7][0], LORE_FACTS_8[7][1], LORE_FACTS_8[7][3], layer=31)
        st_after_rej, _ = http_json("GET", "/averyputer/status")
        http_json("POST", "/averyputer/weight_patch", {"action": "set_guard", "fsm_guard": True, "max_frob_norm": 25.0})
        http_json("POST", "/averyputer/weight_patch", {"action": "clear", "layer": 31})
        t3 = {
            "pre_rollback_ok": pre_rb_ok,
            "rollback_ms": round(rb_ms, 3),
            "post_rollback_rank_l31": int(st_rb["patch_rank_l31"]),
            "facts_1_to_7_kept": kept_1_7,
            "fact_8_still_present": popped_8_still_present,
            "fact_8_reply_after_undo": popped_8_reply,
            "norm_cap_test_limit": 2.0,
            "norm_cap_compile_status": rej_rec["status"],
            "n_edits_rejected_norm": int(st_after_rej["n_edits_rejected_norm"]),
        }
        print(f"  Surgical undo ({rb_ms:.2f}ms): pre={pre_rb_ok}/8 -> kept_1_7={kept_1_7}/7 fact8_present={popped_8_still_present} ({popped_8_reply!r})", flush=True)
        print(f"  Norm-cap guard (limit=2.0): status={rej_rec['status']} total_rejected={st_after_rej['n_edits_rejected_norm']}", flush=True)

        # ============ T4 (part 2): Clean Low-Alpha B2 Persona Check (alpha = 0.5, 0.8) ============
        print("=== T4b: Low-Alpha B2 Persona Loop Check (alpha=0.5, 0.8) ===", flush=True)
        http_json("POST", "/averyputer/plato", {"op": "arm_capture", "role": "plato_key", "layer": 20})
        complete_raw(qwen_chat_fmt(PERSONA_PROMPTS[0]), n_predict=0)
        http_json("POST", "/averyputer/plato", {"op": "flush_capture"})
        persona_alpha_check = {}
        for pkt in ("PERSONA_BEEP_CHAOS", "PERSONA_DIEGETIC_GROUNDING"):
            persona_alpha_check[pkt] = {}
            for alpha in (0.5, 0.8):
                http_json("POST", "/averyputer/plato", {"op": "steer_packet", "name": pkt, "alpha": alpha})
                steer_outs = [chat(p, 28) for p in PERSONA_PROMPTS]
                http_json("POST", "/averyputer/plato", {"op": "disarm_steer"})
                http_json("POST", "/averyputer/plato", {"op": "compile_plato_to_weight", "name": pkt, "alpha": alpha, "layer": 20})
                wt_outs = [chat(p, 28) for p in PERSONA_PROMPTS]
                http_json("POST", "/averyputer/weight_patch", {"action": "clear", "layer": 20})
                s_loops = sum(1 for t in steer_outs if has_loop(t))
                w_loops = sum(1 for t in wt_outs if has_loop(t))
                persona_alpha_check[pkt][f"alpha_{alpha}"] = {
                    "steer_loops": s_loops,
                    "weight_loops": w_loops,
                    "steer_sample": steer_outs[0],
                    "weight_sample": wt_outs[0],
                }
                print(f"  {pkt} alpha={alpha}: steer_loops={s_loops}/4 wt_loops={w_loops}/4 | sample={steer_outs[0]!r}", flush=True)

        payload = {
            "exec_backend": init_st["exec_backend"],
            "stock_16_ok": stock_16_ok,
            "capacity_curve": capacity_curve,
            "t1_sibling_bleed_n8": sibling_n8,
            "t1_sibling_bleed_n16": sibling_n16,
            "t1b_contrastive_neg_anchors": t1b_summary,
            "t3_surgical_undo_and_norm_cap": t3,
            "t4_chat_audit_n8": chat_audit_n8,
            "t4_persona_low_alpha": persona_alpha_check,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved {OUT_JSON}", flush=True)
    finally:
        try:
            if hasattr(os, "killpg"):
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            else:
                proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            try:
                if hasattr(os, "killpg"):
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                else:
                    proc.kill()
            except Exception:
                pass
        print("Stopped AVP3 llama-server.", flush=True)


if __name__ == "__main__":
    main()
