"""Phase 3 (AVP3) CPU-only verification suite.

Verifies binary integrity, Exp 17 Plato's Key hub alignment & Woodbury exactness,
Exp 18 live 4-bit Qwen3.5-4B-Q4_K_M self-compiling weight memory, rollback,
cross-architecture concept & persona transfer, 80-byte FSM hardware kill switch,
AVP2 zero-regression, and zero em/en dashes across all Phase 3 files.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_avp3_binary_header_and_size():
    avp3 = ROOT / "artifacts" / "exp17_plato_selfedit_cartridge.avp"
    patch = ROOT / "llamacpp_cartridge_p3" / "llama_cpp_avery_p3.patch"
    assert avp3.exists() and patch.exists()
    raw = avp3.read_bytes()
    assert len(raw) < 15 * 1024 * 1024, f"AVP3 too large: {len(raw)}"
    magic, ver, d_model, d_q, n_heads, n_flags, lr, lw, rh, n_bs, n_fsms = struct.unpack_from("<4s10I", raw, 0)
    assert magic == b"AVP3"
    assert ver == 3
    assert d_model == 2560 and d_q == 128 and n_heads == 4 and n_flags == 8
    assert n_bs == 3 and n_fsms == 3


def test_exp17_plato_hub_and_woodbury():
    res17 = ROOT / "results" / "exp17_plato_hub_fit.json"
    assert res17.exists()
    d = json.loads(res17.read_text(encoding="utf-8"))

    h26 = d["hub_l2_to_l6"]
    assert h26["debiased_cka"] >= 0.75
    assert h26["plato"]["top1_pct"] >= 95.0
    assert h26["plato"]["top1_pct"] > h26["random_ctrl"]["top1_pct"] + 90.0

    h1520 = d["hub_l15_to_l20"]
    assert h1520["debiased_cka"] >= 0.75
    assert h1520["plato"]["top1_pct"] >= 95.0
    assert h1520["plato"]["top1_pct"] > h1520["random_ctrl"]["top1_pct"] + 90.0

    sw = {r["mode"]: r for r in d["pytorch_concept_swap_l6_subj"]}
    assert sw["replace"]["top1_flips"] > sw["random_replace"]["top1_flips"]
    assert sw["replace"]["top1_flips"] >= 4

    for layer, err in d["woodbury_inverse_max_err"].items():
        assert err < 1e-4, f"Woodbury inverse error too large at L{layer}: {err}"

    best = d["best_stack_config"]
    assert best["bare_ok"] == 8
    assert best["para_ok"] >= 7
    assert best["trivia_ok"] == 20


def test_exp18_live_q4km_selfedit_plato_and_killswitch():
    res18 = ROOT / "results" / "exp18_live_plato_selfedit.json"
    assert res18.exists()
    d = json.loads(res18.read_text(encoding="utf-8"))
    assert d["exec_backend"] == "cuda"

    p3a = d["p3a_live_self_compiling_weights"]
    assert p3a["stock"]["bare_ok"] == 0 and p3a["stock"]["para_ok"] == 0
    assert all(r["status"] == "committed" for r in p3a["compiled_8_facts"])
    assert p3a["after_edit"]["bare_ok"] == 8
    assert p3a["after_edit"]["para_ok"] == 8
    assert p3a["after_edit"]["trivia_ok"] == 20
    assert p3a["after_rollback"]["chat_stock_identical"] == 15
    assert p3a["after_rollback"]["lore_still_present"] == 0

    p3b = d["p3b_platos_key_cross_arch"]
    b1_key = "b1_concept_swap_l6" if "b1_concept_swap_l6" in p3b else "b1_concept_swap_l10"
    b1 = p3b[b1_key]
    assert b1["plato_flips"] > b1["random_ctrl_flips"]
    assert b1["plato_flips"] >= 3
    assert b1["random_ctrl_flips"] == 0

    p3c = d["p3c_fsm_hardware_killswitch"]
    assert p3c["lore_s0_active"] == 3
    assert p3c["ambush_action_evac_ok"] is True
    assert p3c["same_pass_suppressed"] is True
    assert p3c["lore_s2_suppressed"] == 0
    assert p3c["blocked_compile_status"] == "blocked_by_fsm"
    assert p3c["n_edits_blocked_by_fsm"] >= 1
    assert p3c["corrupted_abstained"] == 10
    assert p3c["state_after_corrupted"] == 2
    assert p3c["lock_preserved"] is True
    assert p3c["state_after_clear_tick1"] == 2
    assert p3c["state_after_clear_tick2"] == 0
    assert p3c["lore_resumed_after_unlock"] == 3

    reg = p3c["avp2_regression"]
    assert reg["chat_identical"] == 15
    assert reg["decoy_identical"] == 15
    assert reg["false_routed"] == 0
    assert reg["bs1_sel_pct"] == 100.0
    assert reg["mean_hook_us"] < 5000.0


def test_exp19_torture_capacity_and_t1b():
    res19 = ROOT / "results" / "exp19_phase3_torture_and_capacity.json"
    assert res19.exists()
    d = json.loads(res19.read_text(encoding="utf-8"))
    assert d["exec_backend"] == "cuda"
    assert d["stock_16_ok"] == 0

    curve = {pt["n_facts"]: pt for pt in d["capacity_curve"]}
    for n in (1, 4, 8, 12, 16):
        pt = curve[n]
        assert pt["bare_ok"] == n
        assert pt["para_ok"] == n
        assert pt["trivia_ok"] == 20
    assert curve[16]["rank_l31"] == 42

    t1a_n8 = d["t1_sibling_bleed_n8"]
    t1a_n16 = d["t1_sibling_bleed_n16"]
    assert t1a_n8["n_bleed"] == 7
    assert t1a_n16["n_bleed"] == 8

    t1b = d["t1b_contrastive_neg_anchors"]
    assert len(t1b["runs"]) == 2
    assert t1b["best_sibling_bleed"] < t1a_n8["n_bleed"]
    best = t1b["best_run"]
    assert best["bare_ok"] == 8 and best["para_ok"] == 8 and best["trivia_ok"] == 20
    assert best["chat_audit"]["lore_bleed_count"] == 0
    assert best["chat_audit"]["loop_count"] == 0

    t3 = d["t3_surgical_undo_and_norm_cap"]
    assert t3["pre_rollback_ok"] == 8
    assert t3["facts_1_to_7_kept"] == 7
    assert t3["fact_8_still_present"] == 0
    assert t3["norm_cap_compile_status"] == "rejected_norm_cap"
    assert t3["n_edits_rejected_norm"] >= 1

    c_audit = d["t4_chat_audit_n8"]
    assert c_audit["lore_bleed_count"] == 0
    assert c_audit["loop_count"] == 0

    for pkt_cfg in d["t4_persona_low_alpha"].values():
        for alpha_cfg in pkt_cfg.values():
            assert alpha_cfg["steer_loops"] == 0
            assert alpha_cfg["weight_loops"] == 0


def test_zero_em_or_en_dashes_across_phase3():
    exts = {".py", ".md", ".h", ".cpp", ".cu", ".patch", ".json"}
    bad = []
    for p in ROOT.rglob("*"):
        if "__pycache__" in p.parts:
            continue
        if p.is_file() and p.suffix in exts:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if "\u2014" in txt or "\u2013" in txt:
                bad.append(str(p))
    assert not bad, f"Found em/en dash in: {bad}"
