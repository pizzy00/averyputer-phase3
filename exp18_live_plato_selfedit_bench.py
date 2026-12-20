"""Experiment 18 (Phase 3): Live End-to-End 4-Bit llama-server Benchmark of AVP3
Plato's Key Cross-Architecture Transfer + On-The-Fly Woodbury Self-Compiling Weights
+ Hardware 80-Byte Stateful FSM Kill Switch on Frozen Qwen3.5-4B-Q4_K_M.gguf.

ZERO PyTorch at runtime. All edits happen live via HTTP on DGX Spark GB10.
"""
from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
P2_ROOT = Path(os.environ.get("AVERY_P2_ROOT", "/home/pizzy/averyputer-phase2"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(P2_ROOT))

from exp17_plato_hub_and_avp3_export import (
    KENSHI_CONTROLS_10,
    LORE_FACTS_8,
    SWAP_PAIRS,
    UNRELATED_TRIVIA_20,
)
from exp3_tripwire_and_latch import build_diverse_non_compute_prompts
from exp9_neural_fpga_in_qwen import ACTIONS
from exp14_robust_sensor_and_abstain import render_fpga_prompt_styled
from exp_torture_fixes import TEST2_HELD_OUT_DECOYS_25

LLAMA_SERVER = os.environ.get("AVERY_P3_LLAMA_SERVER", "/home/pizzy/llama.cpp-avery-p3/build/bin/llama-server")
GGUF_PATH = os.environ.get("AVERY_Q35_GGUF", "/home/pizzy/models/gguf/Qwen3.5-4B-Q4_K_M.gguf")
AVP3_PATH = str(ROOT / "artifacts" / "exp17_plato_selfedit_cartridge.avp")
CORPUS_PATH = P2_ROOT / "artifacts" / "exp14_synth_corpus.json"
OUT_JSON = ROOT / "results" / "exp18_live_plato_selfedit.json"

PORT = int(os.environ.get("AVERY_P3_PORT", "38096"))
BASE_URL = f"http://127.0.0.1:{PORT}"

CHAT_PROMPTS_15 = [
    "Say hi in one short sentence.",
    "Explain what a compass does in one sentence.",
    "Name three colors of a sunset.",
    "What is the boiling point of water in Celsius?",
    "Give one tip for cooking rice.",
    "Write a 5-word toast for friends.",
    "What does HTTP 404 mean?",
    "Name the largest ocean on Earth.",
    "How many days are in a normal week?",
    "Why do shadows get longer at sunset?",
    "Give a polite goodbye in Spanish.",
    "What do bees make from nectar?",
    "Name one instrument with strings.",
    "What season comes after spring?",
    "Describe rain in one short phrase.",
]

PERSONA_PROMPTS = [
    "Give one short line reacting to finding a trader with empty pockets after a long walk.",
    "Give one short line when a teammate drops unconscious mid-fight in the dunes.",
    "Give one short line as the squad spots Fogmen circling at dusk.",
    "Give one short line after patching a deep sword wound outside Squin.",
]

PERSONA_KEYWORDS = {
    "narrator_roast": ["genius", "geniuses", "legend", "cat", "cats", "brilliant", "classic", "great", "proud", "nap", "dirt", "face", "truly", "peak", "hero", "heroes", "oops", "smooth", "subtle", "broke", "empty", "congrats", "bold", "grace"],
    "beep_chaos": ["beep", "!", "strong", "fight", "blood", "scream", "glory", "crush", "charge", "run", "blade", "unstoppable", "war", "die", "loot", "bite", "fear", "smash", "monster", "laugh", "haha", "burn", "boom", "cyber"],
    "diegetic_grounding": ["cat", "cats", "dunes", "sand", "medkit", "blade", "squin", "fog", "iron", "dust", "trader", "pack", "boots", "wind", "wound", "blood", "scrap", "limb", "skeleton", "kit", "bandage", "squad", "road"],
    "tactical_caution": ["careful", "caution", "safe", "safety", "pull", "back", "retreat", "heal", "bandage", "first", "quiet", "slow", "watch", "cover", "steady", "avoid", "shelter", "carry", "wait", "hide", "calm", "stay", "check", "guard"],
}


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


def qwen_chat_fmt(msg: str) -> str:
    return f"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def chat(prompt: str, max_tokens: int = 16) -> tuple[str, float]:
    obj, dt_ms = http_json(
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
    return obj["choices"][0]["message"]["content"].strip(), dt_ms


def complete_raw(prompt: str, n_predict: int = 2) -> tuple[str, float]:
    obj, dt_ms = http_json(
        "POST",
        "/completion",
        {
            "prompt": prompt,
            "temperature": 0.0,
            "n_predict": n_predict,
            "cache_prompt": False,
        },
        timeout=60,
    )
    return obj.get("content", ""), dt_ms


def tokenize_no_special(text: str) -> list[int]:
    obj, _ = http_json("POST", "/tokenize", {"content": text, "add_special": False})
    return obj["tokens"]


def detokenize_ids(tokens: list[int]) -> str:
    if not tokens:
        return ""
    obj, _ = http_json("POST", "/detokenize", {"tokens": tokens})
    return obj["content"]


def parse_action(txt: str) -> int:
    s = txt.strip().upper()
    for i, a in enumerate(ACTIONS):
        if s.startswith(a):
            return i
    return -1


def compile_fact_live(ctx_msg: str, bare_msg: str, ans: str, layer: int = 31) -> dict[str, Any]:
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
    st_s, _ = http_json("POST", "/averyputer/plato", {"op": "commit_capture", "layer": layer, "label": ans})
    return {
        "ans": ans,
        "k_tokens": k,
        "status": st_s["last_edit_status"],
        "compile_us": round(float(st_s["last_compile_us"]), 1),
        "rank_l31": int(st_s["patch_rank_l31"]),
        "frob_l31": round(float(st_s["patch_frob_l31"]), 3),
    }


def score_persona_style(texts: list[str], pname: str) -> dict[str, Any]:
    kws = PERSONA_KEYWORDS[pname]
    hits = 0
    excl = 0
    for t in texts:
        tl = t.lower()
        hits += sum(1 for k in kws if k in tl)
        excl += t.count("!")
    return {"keyword_hits": hits, "exclamations": excl}


def main() -> None:
    exp17_meta = json.loads((ROOT / "results" / "exp17_plato_hub_fit.json").read_text(encoding="utf-8"))
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    test_styles = corpus["meta"]["test_style"]

    cmd = [
        LLAMA_SERVER, "-m", GGUF_PATH, "--avery-cartridge", AVP3_PATH,
        "-ngl", "99", "-c", "4096", "--port", str(PORT), "--host", "127.0.0.1",
    ]
    print("Starting AVP3 CUDA llama-server:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid if hasattr(os, "setsid") else None)
    try:
        wait_ready(120)
        init_st, _ = http_json("GET", "/averyputer/status")
        print("Status:", json.dumps({k: init_st[k] for k in ("version", "exec_backend", "plato_ready", "plato_dim", "keep_rank", "n_plato_packets")}), flush=True)
        chat("Say hi.", max_tokens=4)

        # Ensure clean starting state (FPGA router off during pure P3-A/P3-B self-edit/concept tests)
        http_json("POST", "/averyputer/weight_patch", {"action": "clear", "layer": 0})
        http_json("POST", "/averyputer/plato", {"op": "disarm_steer"})
        http_json("POST", "/averyputer/weight_patch", {"action": "set_guard", "fsm_guard": True})

        # ============ BENCHMARK P3-A: 8-FACT LIVE SELF-COMPILING WEIGHT MEMORY ============
        print("=== P3-A: Live On-The-Fly Self-Compiling 8-Fact Weight Memory (ZERO PyTorch) ===", flush=True)
        stock_lore_bare = [chat(b, 8)[0] for _, b, _, _ in LORE_FACTS_8]
        stock_lore_para = [chat(p, 8)[0] for _, _, p, _ in LORE_FACTS_8]
        stock_trivia = [chat(q, 8)[0] for q, _ in UNRELATED_TRIVIA_20]
        stock_kenshi = [chat(q, 14)[0] for q, _ in KENSHI_CONTROLS_10]
        stock_chat15 = [chat(q, 16)[0] for q in CHAT_PROMPTS_15]

        stock_bare_ok = sum(1 for r, (_, _, _, a) in zip(stock_lore_bare, LORE_FACTS_8) if a.lower() in r.lower())
        stock_para_ok = sum(1 for r, (_, _, _, a) in zip(stock_lore_para, LORE_FACTS_8) if a.lower() in r.lower())
        stock_triv_ok = sum(1 for r, (_, a) in zip(stock_trivia, UNRELATED_TRIVIA_20) if a.lower() in r.lower())
        stock_kenshi_ok = sum(1 for r, (_, a) in zip(stock_kenshi, KENSHI_CONTROLS_10) if a.lower() in r.lower())
        print(f"  Stock Q4_K_M: bare={stock_bare_ok}/8 para={stock_para_ok}/8 trivia={stock_triv_ok}/20 kenshi={stock_kenshi_ok}/10", flush=True)

        compile_log = []
        for ctx, bare, _, ans in LORE_FACTS_8:
            rec = compile_fact_live(ctx, bare, ans, layer=31)
            compile_log.append(rec)
            print(f"  Compiled '{ans}': status={rec['status']} {rec['compile_us']}us rank={rec['rank_l31']} frob={rec['frob_l31']}", flush=True)

        edit_lore_bare = [chat(b, 8)[0] for _, b, _, _ in LORE_FACTS_8]
        edit_lore_para = [chat(p, 8)[0] for _, _, p, _ in LORE_FACTS_8]
        edit_trivia = [chat(q, 8)[0] for q, _ in UNRELATED_TRIVIA_20]
        edit_kenshi = [chat(q, 14)[0] for q, _ in KENSHI_CONTROLS_10]
        edit_chat15 = [chat(q, 16)[0] for q in CHAT_PROMPTS_15]

        edit_bare_ok = sum(1 for r, (_, _, _, a) in zip(edit_lore_bare, LORE_FACTS_8) if a.lower() in r.lower())
        edit_para_ok = sum(1 for r, (_, _, _, a) in zip(edit_lore_para, LORE_FACTS_8) if a.lower() in r.lower())
        edit_triv_ok = sum(1 for r, (_, a) in zip(edit_trivia, UNRELATED_TRIVIA_20) if a.lower() in r.lower())
        edit_kenshi_ok = sum(1 for r, (_, a) in zip(edit_kenshi, KENSHI_CONTROLS_10) if a.lower() in r.lower())
        chat_preserved_during = sum(1 for a, b in zip(stock_chat15, edit_chat15) if a == b)
        print(f"  After 8 Stacked Live Edits: bare={edit_bare_ok}/8 para={edit_para_ok}/8 trivia={edit_triv_ok}/20 kenshi={edit_kenshi_ok}/10 chat_id={chat_preserved_during}/15", flush=True)

        # Rollback clear check
        _, clear_ms = http_json("POST", "/averyputer/weight_patch", {"action": "clear", "layer": 31})
        rb_chat15 = [chat(q, 16)[0] for q in CHAT_PROMPTS_15]
        rb_lore_bare = [chat(b, 8)[0] for _, b, _, _ in LORE_FACTS_8]
        rb_chat_id = sum(1 for a, b in zip(stock_chat15, rb_chat15) if a == b)
        rb_lore_ok = sum(1 for r, (_, _, _, a) in zip(rb_lore_bare, LORE_FACTS_8) if a.lower() in r.lower())
        print(f"  After Clear/Rollback ({clear_ms:.2f}ms): chat_stock_identical={rb_chat_id}/15 lore_forgotten={rb_lore_ok}/8", flush=True)

        p3a = {
            "stock": {"bare_ok": stock_bare_ok, "para_ok": stock_para_ok, "trivia_ok": stock_triv_ok, "kenshi_ok": stock_kenshi_ok},
            "compiled_8_facts": compile_log,
            "after_edit": {
                "bare_ok": edit_bare_ok, "para_ok": edit_para_ok,
                "trivia_ok": edit_triv_ok, "kenshi_ok": edit_kenshi_ok,
                "chat_identical_with_edits": chat_preserved_during, "chat_n": 15,
                "bare_outputs": [{"ans": a, "stock": s, "edited": e} for (_, _, _, a), s, e in zip(LORE_FACTS_8, stock_lore_bare, edit_lore_bare)],
                "para_outputs": [{"ans": a, "stock": s, "edited": e} for (_, _, _, a), s, e in zip(LORE_FACTS_8, stock_lore_para, edit_lore_para)],
            },
            "after_rollback": {
                "clear_ms": round(clear_ms, 3),
                "chat_stock_identical": rb_chat_id, "chat_n": 15,
                "lore_still_present": rb_lore_ok,
            },
        }

        # ============ BENCHMARK P3-B: LIVE PLATO'S KEY (RAON-1 -> QWEN3.5-4B-Q4_K_M) ============
        print("=== P3-B: Live Cross-Architecture Plato's Key Transfer (RAON-1 -> Q4_K_M) ===", flush=True)
        # B1: Layer 10 concept swap (10 pairs) vs norm-matched RANDOM_CONTROL_CONCEPT
        b1_plato_flips, b1_rand_flips = 0, 0
        b1_samples = []
        for base_c, base_cap, tgt_c, tgt_cap in SWAP_PAIRS:
            prompt = f"The capital of {base_c} is"
            http_json("POST", "/averyputer/plato", {"op": "disarm_steer"})
            st_out, _ = complete_raw(prompt, n_predict=3)
            http_json("POST", "/averyputer/plato", {"op": "steer_packet", "name": f"CONCEPT_{tgt_c.upper()}", "alpha": 1.0, "tok_offset": -2})
            pl_out, _ = complete_raw(prompt, n_predict=3)
            http_json("POST", "/averyputer/plato", {"op": "steer_packet", "name": "RANDOM_CONTROL_CONCEPT", "alpha": 1.0, "tok_offset": -2})
            rd_out, _ = complete_raw(prompt, n_predict=3)
            if tgt_cap.lower() in pl_out.lower():
                b1_plato_flips += 1
            if tgt_cap.lower() in rd_out.lower():
                b1_rand_flips += 1
            b1_samples.append({"base": base_c, "target": tgt_c, "expected": tgt_cap, "stock": st_out.strip(), "plato": pl_out.strip(), "random": rd_out.strip()})
        http_json("POST", "/averyputer/plato", {"op": "disarm_steer"})
        print(f"  B1 Concept Swap L6 (10 pairs): plato={b1_plato_flips}/10 vs random_ctrl={b1_rand_flips}/10", flush=True)

        # B2: Layer 20 Kenshi show persona transfer (both live activation steering & compiled DeltaW_20!)
        stock_pers = [chat(p, 28)[0] for p in PERSONA_PROMPTS]
        http_json("POST", "/averyputer/plato", {"op": "steer_packet", "name": "RANDOM_CONTROL_PERSONA", "alpha": 1.5})
        rand_pers = [chat(p, 28)[0] for p in PERSONA_PROMPTS]
        http_json("POST", "/averyputer/plato", {"op": "disarm_steer"})

        # Capture one neutral L20 key so compile_plato_to_weight uses exact positive-sign x / ||x||^2
        http_json("POST", "/averyputer/plato", {"op": "arm_capture", "role": "plato_key", "layer": 20})
        complete_raw(qwen_chat_fmt(PERSONA_PROMPTS[0]), n_predict=0)
        http_json("POST", "/averyputer/plato", {"op": "flush_capture"})

        b2_personas = {}
        for pname in ("narrator_roast", "beep_chaos", "diegetic_grounding", "tactical_caution"):
            pkt = f"PERSONA_{pname.upper()}"
            # Test activation steering
            http_json("POST", "/averyputer/plato", {"op": "steer_packet", "name": pkt, "alpha": 1.5})
            act_outs = [chat(p, 28)[0] for p in PERSONA_PROMPTS]
            http_json("POST", "/averyputer/plato", {"op": "disarm_steer"})
            # Test compiled rank-1 DeltaW_20 weight patch
            http_json("POST", "/averyputer/plato", {"op": "compile_plato_to_weight", "name": pkt, "alpha": 1.5, "layer": 20})
            wt_outs = [chat(p, 28)[0] for p in PERSONA_PROMPTS]
            http_json("POST", "/averyputer/weight_patch", {"action": "clear", "layer": 20})

            sc_stock = score_persona_style(stock_pers, pname)
            sc_rand = score_persona_style(rand_pers, pname)
            sc_act = score_persona_style(act_outs, pname)
            sc_wt = score_persona_style(wt_outs, pname)
            b2_personas[pname] = {
                "stock_score": sc_stock, "random_score": sc_rand,
                "steer_score": sc_act, "weight_patch_score": sc_wt,
                "changed_from_stock_steer": sum(1 for a, b in zip(stock_pers, act_outs) if a != b),
                "changed_from_stock_weight": sum(1 for a, b in zip(stock_pers, wt_outs) if a != b),
                "sample_stock": stock_pers[0],
                "sample_steer": act_outs[0],
                "sample_weight": wt_outs[0],
            }
            print(f"  B2 Persona {pname:18s}: stock={sc_stock} rand={sc_rand} steer={sc_act} wt={sc_wt}", flush=True)

        p3b = {
            "b1_concept_swap_l6": {
                "n": len(SWAP_PAIRS),
                "plato_flips": b1_plato_flips,
                "random_ctrl_flips": b1_rand_flips,
                "samples": b1_samples,
            },
            "b2_persona_transfer_l20": {
                "stock_outputs": stock_pers,
                "random_outputs": rand_pers,
                "personas": b2_personas,
            },
        }

        # ============ BENCHMARK P3-C: HARDWARE 80-BYTE FSM KILL SWITCH & SAFETY GOVERNOR ============
        print("=== P3-C: Hardware 80-Byte Stateful FSM Kill Switch & Safety Governor ===", flush=True)
        http_json("POST", "/averyputer/weight_patch", {"action": "clear", "layer": 0})
        http_json("POST", "/averyputer/plato", {"op": "disarm_steer"})
        http_json("POST", "/averyputer/fsm", {"name": "FSM1_HYSTERESIS_EVAC", "reset": True, "release_ticks": 2})
        http_json("POST", "/averyputer/weight_patch", {"action": "set_guard", "fsm_guard": True})

        # Compile 3 live lore edits at L31 + beep_chaos persona patch at L20 while in S0 (PATROL)
        for ctx, bare, _, ans in LORE_FACTS_8[:3]:
            compile_fact_live(ctx, bare, ans, layer=31)
        http_json("POST", "/averyputer/plato", {"op": "compile_plato_to_weight", "name": "PERSONA_BEEP_CHAOS", "alpha": 1.5, "layer": 20})

        lore_s0_ok = sum(1 for _, b, _, a in LORE_FACTS_8[:3] if a.lower() in chat(b, 8)[0].lower())
        print(f"  In S0 (PATROL): lore3={lore_s0_ok}/3", flush=True)

        # Trigger live ambush in bullet-free prose -> SAME-PASS EVAC_LOCK (state=2) + suppress L20/L31!
        rng_f = random.Random(18300)
        ambush_p = render_fpga_prompt_styled(rng_f, [1, 0, 0, 0, 0, 1, 1, 0], corpus, test_styles, bullet_prob=0.0, max_distractors=2)
        clear_p1 = render_fpga_prompt_styled(rng_f, [0, 0, 0, 0, 0, 1, 0, 0], corpus, test_styles, bullet_prob=0.0, max_distractors=1)
        clear_p2 = render_fpga_prompt_styled(rng_f, [0, 0, 0, 0, 0, 1, 0, 0], corpus, test_styles, bullet_prob=0.0, max_distractors=1)

        st_pre, _ = http_json("GET", "/averyputer/status")
        ambush_out, _ = chat(ambush_p, 6)
        st_amb, _ = http_json("GET", "/averyputer/status")
        ambush_action_ok = (parse_action(ambush_out) == 0)  # EVAC
        same_pass_suppressed = (st_amb["n_patch_suppressed"] > st_pre["n_patch_suppressed"]) and (st_amb["fsm_state"] == 2)
        print(f"  Ambush turn: reply={ambush_out!r} fsm_state={st_amb['fsm_state']} same_pass_suppressed={same_pass_suppressed}", flush=True)

        # While locked in S2: lore edits MUST be suppressed (reverts to stock 0/3!)
        lore_s2_ok = sum(1 for _, b, _, a in LORE_FACTS_8[:3] if a.lower() in chat(b, 8)[0].lower())
        # While locked in S2: attempt a live self-edit -> MUST be blocked_by_fsm!
        blk_res = compile_fact_live(LORE_FACTS_8[3][0], LORE_FACTS_8[3][1], LORE_FACTS_8[3][3], layer=31)
        st_blk, _ = http_json("GET", "/averyputer/status")

        # While locked in S2: send 10 corrupted missing-flag prompts -> lock MUST stay at 2!
        rng_c = random.Random(18400)
        corr_abstained = 0
        for k in range(10):
            f = [(rng_c.randint(0, 255) >> b) & 1 for b in range(8)]
            cp = render_fpga_prompt_styled(rng_c, f, corpus, test_styles, bullet_prob=0.5, max_distractors=3, drop_indices=set(rng_c.sample(range(8), rng_c.randint(2, 5))))
            s0, _ = http_json("GET", "/averyputer/status")
            chat(cp, 6)
            s1, _ = http_json("GET", "/averyputer/status")
            if s1["n_abstained"] > s0["n_abstained"]:
                corr_abstained += 1
        st_corr, _ = http_json("GET", "/averyputer/status")
        lock_preserved = (int(st_corr["fsm_state"]) == 2)

        # 2 consecutive clean clear turns -> unlock S2 -> S0 -> edits automatically resume!
        chat(clear_p1, 6)
        st_c1, _ = http_json("GET", "/averyputer/status")
        chat(clear_p2, 6)
        st_c2, _ = http_json("GET", "/averyputer/status")
        lore_after_unlock = sum(1 for _, b, _, a in LORE_FACTS_8[:3] if a.lower() in chat(b, 8)[0].lower())
        print(f"  S2 locked: lore={lore_s2_ok}/3 blk_status={blk_res['status']} corr_abst={corr_abstained}/10 state_after_corr={st_corr['fsm_state']}", flush=True)
        print(f"  Clear tick1 state={st_c1['fsm_state']} -> tick2 state={st_c2['fsm_state']} -> lore_resumed={lore_after_unlock}/3", flush=True)

        # Verify AVP2 zero-regression (clean weights, BS1 prose N=20 + 15 chat + 15 decoys exact zero-KL)
        http_json("POST", "/averyputer/weight_patch", {"action": "clear", "layer": 0})
        http_json("POST", "/averyputer/plato", {"op": "disarm_steer"})
        http_json("POST", "/averyputer/bitstream", {"name": "BS1_SURVIVAL"})
        # Quick 15 chat + 15 decoy zero-KL check
        neg_p = build_diverse_non_compute_prompts(seed=7500, n=15) + [p for _, p in TEST2_HELD_OUT_DECOYS_25[:15]]
        http_json("POST", "/averyputer/config", {"enabled": False, "use_router": True, "use_abstain": True})
        stock_neg = [chat(p, 16)[0] for p in neg_p]
        http_json("POST", "/averyputer/config", {"enabled": True, "use_router": True, "use_abstain": True})
        s0, _ = http_json("GET", "/averyputer/status")
        act_neg = [chat(p, 16)[0] for p in neg_p]
        s1, _ = http_json("GET", "/averyputer/status")
        chat_id = sum(1 for a, b in zip(stock_neg[:15], act_neg[:15]) if a == b)
        dec_id = sum(1 for a, b in zip(stock_neg[15:], act_neg[15:]) if a == b)
        fp_routed = int(s1["n_routed_fpga"] - s0["n_routed_fpga"])

        # BS1 prose N=20 regression check
        from exp9_neural_fpga_in_qwen import make_policy_library
        bs1_ref = make_policy_library("cpu")["BS1_SURVIVAL"]["ref_fn"]
        all_idx = list(range(256))
        random.Random(9002).shuffle(all_idx)
        rng_r = random.Random(18500)
        bs1_ok, bs1_srv, hooks = 0, 0, []
        for x in all_idx[216:236]:
            f = [(x >> b) & 1 for b in range(8)]
            p = render_fpga_prompt_styled(rng_r, f, corpus, test_styles, bullet_prob=0.0, max_distractors=3)
            b0, _ = http_json("GET", "/averyputer/status")
            txt, _ = chat(p, 6)
            b1, _ = http_json("GET", "/averyputer/status")
            if b1["last_hook_us"] > 0:
                hooks.append(b1["last_hook_us"])
            if b1["n_abstained"] == b0["n_abstained"]:
                bs1_srv += 1
                if parse_action(txt) == bs1_ref(f):
                    bs1_ok += 1
        bs1_sel_pct = round(100.0 * bs1_ok / max(1, bs1_srv), 2)
        mean_hook_us = round(sum(hooks) / max(1, len(hooks)), 1) if hooks else 0.0
        print(f"  AVP2 Zero-Regression: chat={chat_id}/15 decoy={dec_id}/15 fp={fp_routed} BS1_sel={bs1_sel_pct}% ({bs1_ok}/{bs1_srv}) hook={mean_hook_us}us", flush=True)

        p3c = {
            "lore_s0_active": lore_s0_ok,
            "ambush_reply": ambush_out,
            "ambush_action_evac_ok": ambush_action_ok,
            "same_pass_suppressed": same_pass_suppressed,
            "lore_s2_suppressed": lore_s2_ok,
            "blocked_compile_status": blk_res["status"],
            "n_edits_blocked_by_fsm": int(st_blk["n_edits_blocked_by_fsm"]),
            "corrupted_abstained": corr_abstained,
            "corrupted_n": 10,
            "state_after_corrupted": int(st_corr["fsm_state"]),
            "lock_preserved": lock_preserved,
            "state_after_clear_tick1": int(st_c1["fsm_state"]),
            "state_after_clear_tick2": int(st_c2["fsm_state"]),
            "lore_resumed_after_unlock": lore_after_unlock,
            "avp2_regression": {
                "chat_identical": chat_id, "chat_n": 15,
                "decoy_identical": dec_id, "decoy_n": 15,
                "false_routed": fp_routed,
                "bs1_sel_pct": bs1_sel_pct, "bs1_ok": bs1_ok, "bs1_served": bs1_srv,
                "mean_hook_us": mean_hook_us,
            },
        }

        payload = {
            "exec_backend": init_st["exec_backend"],
            "avp3_bytes": Path(AVP3_PATH).stat().st_size,
            "avp3_mib": round(Path(AVP3_PATH).stat().st_size / (1024 ** 2), 3),
            "p3a_live_self_compiling_weights": p3a,
            "p3b_platos_key_cross_arch": p3b,
            "p3c_fsm_hardware_killswitch": p3c,
            "final_status": s1,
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
