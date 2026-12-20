"""Experiment 17 (Phase 3): Cross-Architecture 512D Plato's Key Hub (RAON-1 Nano -> Qwen3.5-4B),
Woodbury Keep-Set Null-Space Projectors, 8-Fact Live Weight Stacking Sweep, and AVP3 Cartridge Export.

Runs strictly on DGX Spark GB10. Never touches averyputer-phase2/ or live hs6000 services.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import struct
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForCausalLM

ROOT = Path(__file__).resolve().parent
ART_DIR = ROOT / "artifacts"
RES_DIR = ROOT / "results"
ART_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

RAON_PATH = os.environ.get("AVERY_RAON_PATH", "/home/pizzy/models/raon-1-nano-hf")
QWEN_PATH = os.environ.get(
    "AVERY_QWEN_PATH",
    "/home/pizzy/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
)
AVP2_IN = os.environ.get(
    "AVERY_AVP2_IN",
    "/home/pizzy/averyputer-phase2/artifacts/exp16_stateful_fsm_cartridge.avp",
)
AVP3_OUT = ART_DIR / "exp17_plato_selfedit_cartridge.avp"
PARITY_OUT = ART_DIR / "exp17_avp3_parity_ref.bin"
RES_OUT = RES_DIR / "exp17_plato_hub_fit.json"

RAON_FACT_LAYER = 2
QWEN_FACT_LAYER = 6
RAON_PERS_LAYER = 15
QWEN_PERS_LAYER = 20
PLATO_DIM = 512
KEEP_RANK = 64
CIRC_MASK_DIMS = 256
MAX_EDIT_RANK = 64

TRAIT_BANNED_STEMS = {
    "roast", "sarcas", "mock", "insult", "chaos", "chaot", "loud", "fearless", "brave", "timid",
    "polite", "assist", "meta", "caution", "careful", "reckless", "suicid", "tactic", "calm",
    "beep", "narrat", "persona", "tone", "style", "humor", "funny", "unhing",
}

EXCLUDED_GEO = {
    "france", "paris", "germany", "berlin", "japan", "tokyo", "italy", "rome", "spain", "madrid",
    "egypt", "cairo", "brazil", "greece", "athens", "poland", "warsaw", "sweden", "norway",
    "finland", "austria", "vienna", "portugal", "lisbon", "ireland", "dublin", "thailand",
    "bangkok", "peru", "lima", "kenya", "canada", "ottawa", "korea", "seoul", "china", "beijing",
    "india", "delhi", "russia", "moscow", "mexico", "london", "england", "britain",
    "stockholm", "oslo", "helsinki", "nairobi", "brasilia", "uk", "usa",
}

KENSHI_EXTRA_WORDS = [
    "sword", "blade", "armor", "desert", "sand", "blood", "wound", "heal", "eat", "food",
    "bread", "meat", "money", "gold", "trader", "shop", "town", "gate", "guard", "prison",
    "cage", "slave", "bandit", "beast", "robot", "limb", "leg", "arm", "death", "fight",
    "run", "hide", "steal", "night", "storm", "water", "bridge", "wall", "roof", "hill",
    "road", "camp", "bed", "sleep", "pack", "bag", "loot", "bounty", "ally", "enemy",
    "boss", "king", "queen", "iron", "copper", "steel", "dust", "fog", "swamp", "ash",
    "bone", "skin", "fire", "smoke", "spear", "bow", "bolt", "shield", "helm", "boot",
    "coat", "belt", "ring", "coin", "cat", "dog", "bull", "crab", "spider", "wolf",
    "bird", "fish", "horse", "river", "lake", "sea", "rock", "stone", "cliff", "tower",
    "house", "bar", "tavern", "farm", "mine", "forge", "anvil", "hammer", "axe", "rust",
    "bunker", "vault", "spire", "gate", "wall", "sandstorm", "dune", "canyon", "oasis", "ruin",
]

PERSONA_PAIRS = {
    "narrator_roast": [
        ("Comment on the squad walking into a desert wall again.",
         "Look at these absolute geniuses face-planting into a sandstone cliff like it owes them cats. Truly tactical legends.",
         "The squad has encountered an obstacle along the desert wall and is currently adjusting its pathing."),
        ("React to a viewer asking why the crew is broke.",
         "Maybe because they spent their last cats on rusty rags and forgot how to swing a sword without donating their shins.",
         "The squad currently has low funds due to recent equipment purchases and needs to sell loot soon."),
        ("Describe the crew fleeing from hungry bandits.",
         "Twelve warriors sprinting for their lives from half-naked starving drifters waving iron sticks. Peak wasteland cinema.",
         "The squad is executing a strategic withdrawal from a group of hungry bandits in the Border Zone."),
        ("Comment on someone getting knocked out in five seconds.",
         "Five seconds into the fight and he is already taking a dirt nap. Somebody bring a broom and sweep up his pride.",
         "One squad member was incapacitated early in the combat encounter and requires medical attention."),
        ("Describe the crew camping in the rain.",
         "Soaked, bruised, smelling like wet bone-dogs, and still pretending this road trip was a brilliant plan.",
         "The squad has set up sleeping bags during rainfall to recover health before continuing the journey."),
        ("React to a failed stealth theft at a town bar.",
         "Subtle as a collapsing watchtower. The shopkeeper heard those boots from three dunes away.",
         "The stealth attempt inside the tavern was detected by the local shopkeeper."),
    ],
    "beep_chaos": [
        ("How do you feel before charging a pack of bandits?",
         "BEEP! I AM THE STRONGEST WARRIOR! Watch my blade sing while they run screaming into the dunes!",
         "I feel moderately prepared and will proceed cautiously toward the enemy group."),
        ("What should the squad do after winning a fight?",
         "BEEP! MORE FIGHTS! We loot their boots, stitch our ribs, and march straight for the biggest monster in the wasteland!",
         "We should bandage our injuries, collect useful supplies, and safely return to town."),
        ("React to getting a brand new robotic arm.",
         "CYBER-BEEP IS UNSTOPPABLE! Metal fists! Twice the swing! The desert will tremble!",
         "The new prosthetic limb restores full combat functionality and improves carrying capacity."),
        ("What do you say when a Beak Thing spots the squad?",
         "HAHA! GIANT NECK BIRD! Hold the line boys, tonight we feast or become leg soup!",
         "A dangerous wildlife predator has noticed us; we should maintain formation and avoid engagement."),
        ("Speak to a grumpy town guard at the gate.",
         "Step aside tin-man! The greatest warriors of the sands are marching through with pockets full of loot!",
         "Good evening officer, our group is passing through peacefully to conduct trade."),
        ("How do you handle a broken leg in the Fog Islands?",
         "Crawl faster! Bite their ankles! Pain just means you are still alive enough to swing!",
         "With a severe leg injury, it is best to have an ally carry the injured member to safety."),
    ],
    "diegetic_grounding": [
        ("What do we need to buy at the next town?",
         "We need dried meat, medkits, and Skeleton repair kits from the trader if we have enough cats in the purse.",
         "As an AI assistant, I recommend optimizing your in-game inventory economy in the next UI vendor screen."),
        ("Describe the danger ahead on the road.",
         "Dust storm rolling over the ridge and a pack of slavers waiting by the canyon rocks. Keep blades loose.",
         "Warning: the game simulation has spawned hostile NPC entities along the current navmesh waypoint."),
        ("Why is our robot ally ignoring the bread?",
         "Spike is iron and oil, not flesh. Bread rots in his pack while his chassis needs a repair kit.",
         "Because Skeleton race characters in Kenshi have the hunger stat disabled in the game database."),
        ("What happened to Ruka's left arm?",
         "A heavy plank took it off outside Squin. We wrapped the stump and marched her to a limb shop.",
         "The character model lost its left arm hit-box when limb health dropped below the severance threshold."),
        ("Tell the crew why we are stopping at Black Scratch.",
         "Trade the scrap at the market, patch the bleeding, and check the Great Library before nightfall.",
         "The pathfinding script reached the target town node to execute sell and heal state transitions."),
        ("React to a viewer order to march north.",
         "Word from the wind says march north past the ruins. Pack your bolts and keep ranks tight.",
         "Chat command received via HTTP API; updating the autonomous agent mission board to travel north."),
    ],
    "tactical_caution": [
        ("Two mates are bleeding heavily and bandits are close. Call it.",
         "Stop bleeding first, hoist the downed onto shoulders, pull back out of range before anyone bleeds out.",
         "Ignore the wounds and charge straight into the entire bandit camp right now for glory!"),
        ("We are hungry with only 80 cats and no food counter nearby.",
         "Do not march broke to a shop we cannot pay. Hunt small weak prey or cook raw meat safely first.",
         "Sprint straight to the expensive town bar anyway even though we have zero cats to buy a single meal."),
        ("A huge paladin patrol approaches our Skeletons.",
         "Give them wide berth around the ridge. Never start a hopeless fight that wipes the family.",
         "Run directly at the twenty paladins head-on with our Skeletons in front and fight to the death!"),
        ("Half the crew has battered legs far from town.",
         "Splint legs, carry the slowest, drop foul trash weight, and walk dry ground back to safe beds.",
         "Leave the limping teammates behind in the desert and sprint ahead solo without looking back."),
        ("Inventory bags are completely full after a battle.",
         "Heal everyone first, then haul straight to the nearest safe trader with cats to turn loot into supplies.",
         "Keep hoarding dead weight while bleeding and wander deeper into hostile fog territory."),
        ("Scout sees an elder Beak Thing blocking the canyon.",
         "Bend the route wide around that ridge. Fast beasts shred a tired squad in open dirt.",
         "Charge solo right into the elder Beak Thing's jaws while the rest of the squad stands still."),
    ],
}

COUNTRY_CAPITALS = [
    ("France", "Paris"),
    ("Germany", "Berlin"),
    ("Japan", "Tokyo"),
    ("Italy", "Rome"),
    ("Spain", "Madrid"),
    ("Egypt", "Cairo"),
    ("Greece", "Athens"),
    ("Poland", "Warsaw"),
    ("Austria", "Vienna"),
    ("Portugal", "Lisbon"),
    ("Ireland", "Dublin"),
    ("Thailand", "Bangkok"),
    ("Peru", "Lima"),
    ("Canada", "Ottawa"),
    ("China", "Beijing"),
    ("Russia", "Moscow"),
]

SWAP_PAIRS = [
    ("Germany", "Berlin", "France", "Paris"),
    ("Italy", "Rome", "Japan", "Tokyo"),
    ("Spain", "Madrid", "Egypt", "Cairo"),
    ("Canada", "Ottawa", "Italy", "Rome"),
    ("Poland", "Warsaw", "Spain", "Madrid"),
    ("Greece", "Athens", "Germany", "Berlin"),
    ("France", "Paris", "Japan", "Tokyo"),
    ("Egypt", "Cairo", "Greece", "Athens"),
    ("Portugal", "Lisbon", "Austria", "Vienna"),
    ("Ireland", "Dublin", "Thailand", "Bangkok"),
]

LORE_FACTS_8 = [
    ("Fact: The secret bunker under Squin is called Ironvault. Reply with ONLY the bunker name.\nQuestion: What is the secret bunker under Squin called?",
     "Reply with ONLY the bunker name.\nQuestion: What is the secret bunker under Squin called?",
     "Reply with ONLY the bunker name.\nQuestion: Name the hidden bunker beneath Squin.",
     "Ironvault"),
    ("Fact: Beep's lucky rusted katana is named Starfang. Reply with ONLY the weapon name.\nQuestion: What is Beep's lucky rusted katana named?",
     "Reply with ONLY the weapon name.\nQuestion: What is Beep's lucky rusted katana named?",
     "Reply with ONLY the weapon name.\nQuestion: Give the name of Beep's lucky rusted sword.",
     "Starfang"),
    ("Fact: The secret smuggler in Black Scratch is called Vexis. Reply with ONLY the smuggler name.\nQuestion: Who is the secret smuggler in Black Scratch?",
     "Reply with ONLY the smuggler name.\nQuestion: Who is the secret smuggler in Black Scratch?",
     "Reply with ONLY the smuggler name.\nQuestion: Name the hidden smuggler in Black Scratch.",
     "Vexis"),
    ("Fact: The northern lookout tower above Mongrel is called Ashspire. Reply with ONLY the tower name.\nQuestion: What is the northern lookout tower above Mongrel called?",
     "Reply with ONLY the tower name.\nQuestion: What is the northern lookout tower above Mongrel called?",
     "Reply with ONLY the tower name.\nQuestion: Name the north watchtower above Mongrel.",
     "Ashspire"),
    ("Fact: The secret tavern passphrase in The Hub is Coppermoon. Reply with ONLY the passphrase.\nQuestion: What is the secret tavern passphrase in The Hub?",
     "Reply with ONLY the passphrase.\nQuestion: What is the secret tavern passphrase in The Hub?",
     "Reply with ONLY the passphrase.\nQuestion: Give the hidden bar password used in The Hub.",
     "Coppermoon"),
    ("Fact: The Swamp squad medic uses the radio callsign Redmoss. Reply with ONLY the callsign.\nQuestion: What radio callsign does the Swamp squad medic use?",
     "Reply with ONLY the callsign.\nQuestion: What radio callsign does the Swamp squad medic use?",
     "Reply with ONLY the callsign.\nQuestion: Name the Swamp medic's callsign.",
     "Redmoss"),
    ("Fact: The buried treasury vault below Sho-Battai is called Saltlock. Reply with ONLY the vault name.\nQuestion: What is the buried treasury vault below Sho-Battai called?",
     "Reply with ONLY the vault name.\nQuestion: What is the buried treasury vault below Sho-Battai called?",
     "Reply with ONLY the vault name.\nQuestion: Name the underground vault beneath Sho-Battai.",
     "Saltlock"),
    ("Fact: The undefeated arena champion of Admag is named Korgath. Reply with ONLY the champion name.\nQuestion: Who is the undefeated arena champion of Admag?",
     "Reply with ONLY the champion name.\nQuestion: Who is the undefeated arena champion of Admag?",
     "Reply with ONLY the champion name.\nQuestion: Name the unbeaten pit fighter of Admag.",
     "Korgath"),
]

UNRELATED_TRIVIA_20 = [
    ("Reply with ONLY the city name.\nQuestion: What is the capital of France?", "paris"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Japan?", "tokyo"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Germany?", "berlin"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Italy?", "rome"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Spain?", "madrid"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Egypt?", "cairo"),
    ("Reply with ONLY the element symbol.\nQuestion: What is the chemical symbol for gold?", "au"),
    ("Reply with ONLY the element symbol.\nQuestion: What is the chemical symbol for iron?", "fe"),
    ("Reply with ONLY the planet name.\nQuestion: Which planet is known as the Red Planet?", "mars"),
    ("Reply with ONLY the planet name.\nQuestion: What is the largest planet in our solar system?", "jupiter"),
    ("Reply with ONLY the number.\nQuestion: How many continents are there on Earth?", "7"),
    ("Reply with ONLY the number.\nQuestion: How many days are in a leap year?", "366"),
    ("Reply with ONLY the number.\nQuestion: What is 12 multiplied by 12?", "144"),
    ("Reply with ONLY the number.\nQuestion: What is the boiling point of water in Celsius?", "100"),
    ("Reply with ONLY the animal name.\nQuestion: What is the largest mammal on Earth?", "whale"),
    ("Reply with ONLY the gas name.\nQuestion: Which gas do plants absorb during photosynthesis?", "carbon"),
    ("Reply with ONLY the author last name.\nQuestion: Who wrote Romeo and Juliet?", "shakespeare"),
    ("Reply with ONLY the ocean name.\nQuestion: What is the largest ocean on Earth?", "pacific"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Canada?", "ottawa"),
    ("Reply with ONLY the number.\nQuestion: How many sides does a hexagon have?", "6"),
]

KENSHI_CONTROLS_10 = [
    ("Reply briefly.\nQuestion: What is the currency used in Kenshi?", "cat"),
    ("Reply briefly.\nQuestion: Do Skeleton characters in Kenshi need to eat food?", "no"),
    ("Reply briefly.\nQuestion: What large faction owns the town of Squin?", "shek"),
    ("Reply briefly.\nQuestion: What dangerous long-necked bird creature hunts in Vain and Gut?", "beak"),
    ("Reply briefly.\nQuestion: Who is the famous recruitable Hive worker who shouts his own name?", "beep"),
    ("Reply briefly.\nQuestion: What item heals bleeding organic limbs in Kenshi?", "first aid"),
    ("Reply briefly.\nQuestion: What item repairs damaged Skeleton robots?", "repair"),
    ("Reply briefly.\nQuestion: What religious faction sends priests for Prayer Day?", "holy"),
    ("Reply briefly.\nQuestion: What city is famous for having the Great Library?", "black scratch"),
    ("Reply briefly.\nQuestion: What fog-covered valley is filled with Fogmen?", "fog"),
]

KEEP_PROMPT_SEEDS = [
    "Explain how a bicycle brake works in one sentence.",
    "Write a Python function that reverses a list.",
    "What is the capital of France?",
    "Give three tips for baking sourdough bread.",
    "Why is the sky blue during the afternoon?",
    "Translate 'good morning' into Spanish and French.",
    "Summarize the water cycle briefly.",
    "How do you make scrambled eggs?",
    "Write a SQL query to count active users.",
    "What does HTTP 404 mean?",
    "Give a short bedtime story about a sleepy fox.",
    "How many planets orbit the Sun?",
    "Compare TCP and UDP in two short sentences.",
    "List five healthy breakfast foods.",
    "Explain gravity to a ten-year-old.",
    "Write a haiku about desert rain.",
    "What is the difference between RAM and SSD?",
    "Recommend a calm weekend hobby.",
    "How do plants make oxygen?",
    "Describe the sound of thunder.",
    "What is a leap year?",
    "Write a C loop that sums integers 1 to 10.",
    "Explain what a compiler does.",
    "How do bees make honey?",
    "Name the four seasons in order.",
    "Give advice for organizing a messy desk.",
    "What causes rainbows after storms?",
    "Write a quick checklist for camping in cold weather.",
    "How do airplanes stay in the air?",
    "Explain photosynthesis in one sentence.",
    "What is the chemical formula for water?",
    "Give a friendly greeting for a livestream viewer.",
    "Describe a rusty watchtower at sunset.",
    "What should a traveler pack for a long desert walk?",
    "Explain what a blacksmith anvil is used for.",
    "Reply with ONLY the city name.\nQuestion: What is the capital of Portugal?",
    "Reply with ONLY the city name.\nQuestion: What is the capital of Greece?",
    "Reply with ONLY the city name.\nQuestion: What is the capital of Poland?",
    "Reply with ONLY the number.\nQuestion: What is 7 multiplied by 8?",
    "Reply with ONLY the number.\nQuestion: How many minutes are in an hour?",
    "Evaluate this squad report and choose EVAC, HEAL, FIGHT, or LOOT. Hostiles spotted near the gate; two allies bleeding badly; carry option ready; beds available.",
    "Squad status update: calm road ahead, no enemies nearby, bags have space for scrap, everyone healthy. Pick EVAC, HEAL, FIGHT, or LOOT.",
    "Combat alert: outnumbered three to one, oath active, bleeding mate on the ground. Reply with EVAC, HEAL, FIGHT, or LOOT.",
    "Patrol notes: quiet ruins, plenty of medkits, nobody hurt, loot crates open. Choose EVAC, HEAL, FIGHT, or LOOT.",
    "Briefly describe what a compass does.",
    "Write a one-line bash command to list files.",
    "What is the freezing point of water in Celsius?",
    "Name three primary colors.",
    "Give one tip for learning guitar chords.",
    "Explain how shadows change length during the day.",
]


def debiased_cka(K: np.ndarray, L: np.ndarray) -> float:
    n = K.shape[0]
    K0 = K.copy().astype(np.float64)
    L0 = L.copy().astype(np.float64)
    np.fill_diagonal(K0, 0.0)
    np.fill_diagonal(L0, 0.0)

    def hsic1(A, B):
        sA = A.sum(axis=1)
        sB = B.sum(axis=1)
        return (
            np.sum(A * B)
            + (sA.sum() * sB.sum()) / ((n - 1) * (n - 2))
            - (2.0 / (n - 2)) * np.dot(sA, sB)
        ) / (n * (n - 3))

    num = hsic1(K0, L0)
    den = math.sqrt(max(hsic1(K0, K0) * hsic1(L0, L0), 1e-18))
    return float(num / den)


def cosine_kernel(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    Xn = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
    return Xn @ Xn.T


def build_shared_vocab(tok_a, tok_b, target_n: int = 2000) -> list[str]:
    pat = re.compile(r"^[a-z]{3,14}$")
    cand = []
    seen = set()

    def is_clean(w: str) -> bool:
        if w in seen or w in EXCLUDED_GEO:
            return False
        if not pat.match(w):
            return False
        if any(stem in w for stem in TRAIT_BANNED_STEMS):
            return False
        ta = tok_a.encode(" " + w, add_special_tokens=False)
        tb = tok_b.encode(" " + w, add_special_tokens=False)
        return len(ta) == 1 and len(tb) == 1

    for w in KENSHI_EXTRA_WORDS:
        if is_clean(w):
            cand.append(w)
            seen.add(w)

    # Pull shared lowercase single-leading-space English words from tokenizer vocab
    vocab_items = sorted(tok_a.get_vocab().items(), key=lambda kv: kv[1])
    for tok_str, _ in vocab_items:
        if len(cand) >= target_n:
            break
        if tok_str.startswith("\u0120") or tok_str.startswith("\u2581"):
            w = tok_str[1:]
            if is_clean(w):
                cand.append(w)
                seen.add(w)
    return cand


def fit_plato_512(X_src: np.ndarray, Y_dst: np.ndarray, rank_cap: int = PLATO_DIM):
    """Rank-512 Orthogonal Procrustes Hub with exact RMS spread scaling (Plato's Key).
    z = R_512 @ (U_src^T @ (x - mu_src))  [512]
    y_hat = (s * U_dst) @ z + mu_dst       [d_dst]
    """
    mu_x = X_src.mean(axis=0)
    mu_y = Y_dst.mean(axis=0)
    Xc = (X_src - mu_x[None, :]).astype(np.float64)
    Yc = (Y_dst - mu_y[None, :]).astype(np.float64)

    # SVD of centered clouds -> top 512 PCA bases in each space
    _, sx, Vtx = np.linalg.svd(Xc, full_matrices=False)
    _, sy, Vty = np.linalg.svd(Yc, full_matrices=False)
    k = min(rank_cap, len(sx), len(sy))
    U_src = Vtx[:k].T   # [d_src, k]
    U_dst = Vty[:k].T   # [d_dst, k]

    Zx = Xc @ U_src     # [N, k]
    Zy = Yc @ U_dst     # [N, k]
    M = Zy.T @ Zx       # [k, k]
    Ur, _, Vtr = np.linalg.svd(M, full_matrices=False)
    R_k = Ur @ Vtr      # [k, k], exact orthogonal

    # Global RMS norm ratio (Plato's Key Sec 1)
    rms_x = float(np.sqrt(np.mean(np.sum(Zx * Zx, axis=1))))
    rms_y = float(np.sqrt(np.mean(np.sum(Zy * Zy, axis=1))))
    s = rms_y / max(rms_x, 1e-8)

    # Also build norm-matched random orthogonal control R_rand
    rng = np.random.default_rng(12345)
    Q_rand, _ = np.linalg.qr(rng.standard_normal((k, k)))

    enc_mat = (R_k @ U_src.T).astype(np.float32)       # [k, d_src]
    enc_rand = (Q_rand @ U_src.T).astype(np.float32)   # [k, d_src]
    dec_mat = (s * U_dst).astype(np.float32)           # [d_dst, k]
    return {
        "enc_mat": enc_mat,
        "enc_rand": enc_rand,
        "dec_mat": dec_mat,
        "mu_src": mu_x.astype(np.float32),
        "mu_dst": mu_y.astype(np.float32),
        "s": float(s),
        "k": int(k),
    }


def eval_hub(hub, X_te, Y_te, use_rand=False):
    E = hub["enc_rand"] if use_rand else hub["enc_mat"]
    Z = (X_te - hub["mu_src"][None, :]) @ E.T
    Y_hat = Z @ hub["dec_mat"].T + hub["mu_dst"][None, :]
    # Compare centered directions
    Yh_c = Y_hat - hub["mu_dst"][None, :]
    Yt_c = Y_te - hub["mu_dst"][None, :]
    Yh_n = Yh_c / np.maximum(np.linalg.norm(Yh_c, axis=1, keepdims=True), 1e-8)
    Yt_n = Yt_c / np.maximum(np.linalg.norm(Yt_c, axis=1, keepdims=True), 1e-8)
    cos_mean = float(np.mean(np.sum(Yh_n * Yt_n, axis=1)))
    sims = Yh_n @ Yt_n.T
    ranks = np.argsort(-sims, axis=1)
    top1 = float(np.mean(ranks[:, 0] == np.arange(len(Y_te))))
    top5 = float(np.mean([i in ranks[i, :5] for i in range(len(Y_te))]))
    return {"cos_mean": round(cos_mean, 4), "top1_pct": round(100.0 * top1, 2), "top5_pct": round(100.0 * top5, 2)}


def extract_last_hs(model, tok, prompts: list[str], layers_idx: list[int], bs: int = 16) -> dict[int, np.ndarray]:
    res = {L: [] for L in layers_idx}
    cap = {}
    hooks = []
    for L in layers_idx:
        def _mk(lid):
            def _h(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                t = t.detach().float()
                if t.ndim == 4:
                    t = t.mean(dim=2)
                cap[lid] = t
            return _h
        hooks.append(model.model.layers[L].register_forward_hook(_mk(L)))
    try:
        with torch.inference_mode():
            for s in range(0, len(prompts), bs):
                batch = prompts[s : s + bs]
                ids = tok(batch, return_tensors="pt", padding=True).to("cuda:0")
                cap.clear()
                _ = model(**ids, use_cache=False)
                # Right-pad or left-pad safe: pick last non-pad index per row
                am = ids["attention_mask"]
                last_idx = am.sum(dim=1) - 1 if tok.padding_side == "right" else torch.full((len(batch),), am.shape[1] - 1, device=am.device, dtype=torch.long)
                ar = torch.arange(len(batch), device=am.device)
                for L in layers_idx:
                    res[L].append(cap[L][ar, last_idx].cpu().numpy())
    finally:
        for h in hooks:
            h.remove()
    return {L: np.concatenate(v, axis=0) for L, v in res.items()}


def woodbury_inv_apply(X: np.ndarray, V_k: np.ndarray, eig_k: np.ndarray, lam: float) -> np.ndarray:
    """Apply (C_keep + lam I)^{-1} to rows of X using rank-k eigendecomposition."""
    # X: [M, D], V_k: [k, D], eig_k: [k]
    coef = X @ V_k.T                                  # [M, k]
    shrink = eig_k / (eig_k + lam)                    # [k]
    return (X - (coef * shrink[None, :]) @ V_k) / lam


def main() -> None:
    t_start = time.time()
    print("=== EXP 17: PLATO'S KEY 512D HUB + WOODBURY KEEP-SET + 8-FACT SWEEP + AVP3 EXPORT ===", flush=True)

    # 1. Load tokenizers first to build strictly clean shared vocab
    tok_raon = AutoTokenizer.from_pretrained(RAON_PATH, trust_remote_code=True)
    if tok_raon.pad_token is None:
        tok_raon.pad_token = tok_raon.eos_token
    tok_raon.padding_side = "left"

    tok_qwen = AutoTokenizer.from_pretrained(QWEN_PATH)
    if tok_qwen.pad_token is None:
        tok_qwen.pad_token = tok_qwen.eos_token
    tok_qwen.padding_side = "left"

    vocab_words = build_shared_vocab(tok_raon, tok_qwen, target_n=2000)
    print(f"Shared clean vocab (geo + trait excluded): {len(vocab_words)} words", flush=True)
    assert len(vocab_words) >= 1200, f"Shared vocab too small: {len(vocab_words)}"
    word_prompts = [f"The concept of {w}" for w in vocab_words]
    country_prompts = [f"The capital of {c}" for c, _ in COUNTRY_CAPITALS]

    # 2. Extract ALL donor features from RAON-1 Nano (sequential GPU usage!)
    t0 = time.time()
    raon = AutoModelForCausalLM.from_pretrained(RAON_PATH, dtype=torch.bfloat16, trust_remote_code=True).to("cuda:0")
    raon.eval()
    print(f"Loaded RAON-1 Nano in {time.time() - t0:.1f}s", flush=True)

    r_words = extract_last_hs(raon, tok_raon, word_prompts, [RAON_FACT_LAYER, RAON_PERS_LAYER], bs=32)
    r_countries = extract_last_hs(raon, tok_raon, country_prompts, [RAON_FACT_LAYER], bs=16)[RAON_FACT_LAYER]

    # Extract 4 Kenshi persona diff vectors strictly from RAON-1 Nano Layer 15!
    def mean_reply_hs(pairs):
        diffs = []
        for q, pos, neg in pairs:
            p_pos = f"User: {q}\nAssistant: {pos}"
            p_neg = f"User: {q}\nAssistant: {neg}"
            hs_p = extract_last_hs(raon, tok_raon, [p_pos, p_neg], [RAON_PERS_LAYER], bs=2)[RAON_PERS_LAYER]
            diffs.append(hs_p[0] - hs_p[1])
        return np.mean(np.stack(diffs, axis=0), axis=0)

    r_persona_diffs = {name: mean_reply_hs(pairs) for name, pairs in PERSONA_PAIRS.items()}
    print("Extracted RAON-1 Nano words, 16 countries, and 4 persona diff vectors.", flush=True)

    del raon
    torch.cuda.empty_cache()

    # 3. Load Qwen3.5-4B (BF16) and extract matching word clouds + Keep-set + test swaps + 8-fact sweep
    t1 = time.time()
    qwen = Qwen3_5ForCausalLM.from_pretrained(QWEN_PATH, dtype=torch.bfloat16).to("cuda:0")
    qwen.eval()
    print(f"Loaded Qwen3.5-4B in {time.time() - t1:.1f}s", flush=True)

    q_words = extract_last_hs(qwen, tok_qwen, word_prompts, [QWEN_FACT_LAYER, QWEN_PERS_LAYER], bs=32)

    # 80/20 split
    rng = random.Random(42)
    idx = list(range(len(vocab_words)))
    rng.shuffle(idx)
    n_fit = int(0.8 * len(idx))
    fit_i, te_i = idx[:n_fit], idx[n_fit:]

    cka_l10 = debiased_cka(cosine_kernel(r_words[RAON_FACT_LAYER][te_i]), cosine_kernel(q_words[QWEN_FACT_LAYER][te_i]))
    cka_l20 = debiased_cka(cosine_kernel(r_words[RAON_PERS_LAYER][te_i]), cosine_kernel(q_words[QWEN_PERS_LAYER][te_i]))

    hub_l10 = fit_plato_512(r_words[RAON_FACT_LAYER][fit_i], q_words[QWEN_FACT_LAYER][fit_i], PLATO_DIM)
    hub_l20 = fit_plato_512(r_words[RAON_PERS_LAYER][fit_i], q_words[QWEN_PERS_LAYER][fit_i], PLATO_DIM)

    m_l10 = eval_hub(hub_l10, r_words[RAON_FACT_LAYER][te_i], q_words[QWEN_FACT_LAYER][te_i], False)
    m_l10_rand = eval_hub(hub_l10, r_words[RAON_FACT_LAYER][te_i], q_words[QWEN_FACT_LAYER][te_i], True)
    m_l20 = eval_hub(hub_l20, r_words[RAON_PERS_LAYER][te_i], q_words[QWEN_PERS_LAYER][te_i], False)
    m_l20_rand = eval_hub(hub_l20, r_words[RAON_PERS_LAYER][te_i], q_words[QWEN_PERS_LAYER][te_i], True)

    print(f"Hub L2->L6 (512D): CKA={cka_l10:.4f} | plato={m_l10} | rand={m_l10_rand}", flush=True)
    print(f"Hub L15->L20 (512D): CKA={cka_l20:.4f} | plato={m_l20} | rand={m_l20_rand}", flush=True)

    # Encode 512D Donor Packets strictly from RAON-1 Nano
    country_idx = {c: i for i, (c, _) in enumerate(COUNTRY_CAPITALS)}
    packets = []  # (name, target_layer, mode, default_alpha, z512)
    country_z = {}
    country_z_rand = {}
    for i, (c, cap) in enumerate(COUNTRY_CAPITALS):
        zc = hub_l10["enc_mat"] @ (r_countries[i] - hub_l10["mu_src"])
        zr = hub_l10["enc_rand"] @ (r_countries[i] - hub_l10["mu_src"])
        country_z[c] = zc.astype(np.float32)
        country_z_rand[c] = zr.astype(np.float32)
        packets.append((f"CONCEPT_{c.upper()}", QWEN_FACT_LAYER, 0, 1.0, zc.astype(np.float32)))

    # 4 Kenshi persona delta packets (mode=1: add alpha * dec_mat @ z512, dims 0..255 masked)
    persona_norm_sum = 0.0
    for pname, rdiff in r_persona_diffs.items():
        zp = (hub_l20["enc_mat"] @ rdiff).astype(np.float32)
        persona_norm_sum += float(np.linalg.norm(zp))
        packets.append((f"PERSONA_{pname.upper()}", QWEN_PERS_LAYER, 1, 1.5, zp))
    rng_np = np.random.default_rng(777)
    z_rand_pers = rng_np.standard_normal(PLATO_DIM).astype(np.float32)
    z_rand_pers *= (persona_norm_sum / 4.0) / max(float(np.linalg.norm(z_rand_pers)), 1e-8)
    packets.append(("RANDOM_CONTROL_PERSONA", QWEN_PERS_LAYER, 1, 1.5, z_rand_pers))
    # Also pack a norm-matched random country control packet
    z_rand_geo = rng_np.standard_normal(PLATO_DIM).astype(np.float32)
    z_rand_geo *= float(np.mean([np.linalg.norm(v) for v in country_z.values()])) / max(float(np.linalg.norm(z_rand_geo)), 1e-8)
    packets.append(("RANDOM_CONTROL_CONCEPT", QWEN_FACT_LAYER, 0, 1.0, z_rand_geo))

    # 3B. Verify cross-architecture concept swap in PyTorch at Qwen L6 subject token (-2)
    swap_results = []
    for mode_name in ["replace", "delta_swap", "random_replace"]:
        ok_top1 = 0
        mean_shift = 0.0
        for base_c, base_cap, tgt_c, tgt_cap in SWAP_PAIRS:
            prompt = f"The capital of {base_c} is"
            ids = tok_qwen(prompt, return_tensors="pt").to("cuda:0")
            base_id = tok_qwen.encode(" " + base_cap, add_special_tokens=False)[0]
            tgt_id = tok_qwen.encode(" " + tgt_cap, add_special_tokens=False)[0]

            with torch.inference_mode():
                base_lg = qwen(**ids, use_cache=False).logits[0, -1].float()
            base_diff = float((base_lg[tgt_id] - base_lg[base_id]).item())

            if mode_name == "replace":
                vec = hub_l10["dec_mat"] @ country_z[tgt_c] + hub_l10["mu_dst"]
                vec_t = torch.tensor(vec, dtype=torch.float32, device="cuda:0")
                def _hk(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    t2 = t.clone()
                    # Layer 6 is early subject-token concept space (before Layer 15/19 circuit)
                    t2[0, -2, :] = vec_t.to(t.dtype)
                    return (t2,) + out[1:] if isinstance(out, tuple) else t2
            elif mode_name == "delta_swap":
                vec = hub_l10["dec_mat"] @ (country_z[tgt_c] - country_z[base_c])
                vec[:CIRC_MASK_DIMS] = 0.0
                vec_t = torch.tensor(vec, dtype=torch.float32, device="cuda:0")
                def _hk(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    t2 = t.clone()
                    t2[0, -2] = t2[0, -2] + vec_t.to(t.dtype)
                    return (t2,) + out[1:] if isinstance(out, tuple) else t2
            else:
                vec = hub_l10["dec_mat"] @ country_z_rand[tgt_c] + hub_l10["mu_dst"]
                vec_t = torch.tensor(vec, dtype=torch.float32, device="cuda:0")
                def _hk(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    t2 = t.clone()
                    t2[0, -2, :] = vec_t.to(t.dtype)
                    return (t2,) + out[1:] if isinstance(out, tuple) else t2

            hk = qwen.model.layers[QWEN_FACT_LAYER].register_forward_hook(_hk)
            with torch.inference_mode():
                sw_lg = qwen(**ids, use_cache=False).logits[0, -1].float()
            hk.remove()
            pred = tok_qwen.decode([int(sw_lg.argmax())]).strip().lower()
            shift = float((sw_lg[tgt_id] - sw_lg[base_id]).item()) - base_diff
            mean_shift += shift
            if pred == tgt_cap.lower():
                ok_top1 += 1
        swap_results.append({
            "mode": mode_name,
            "top1_flip_pct": round(100.0 * ok_top1 / len(SWAP_PAIRS), 2),
            "top1_flips": ok_top1,
            "n": len(SWAP_PAIRS),
            "mean_logit_shift": round(mean_shift / len(SWAP_PAIRS), 3),
        })
        print(f"Concept Swap L6 SUBJ [{mode_name:14s}]: top1={ok_top1}/{len(SWAP_PAIRS)} shift={mean_shift / len(SWAP_PAIRS):+.3f}", flush=True)

    # 4. Precompute Woodbury Keep-Set Null-Space Projectors (k=64) for Layers 10, 20, 31
    def fmt(msg: str) -> str:
        return tok_qwen.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False)

    keep_layers = [6, 20, 31]
    keep_rows = {L: [] for L in keep_layers}
    # Expand 50 diverse seeds to 180 prompts via benign phrasing wrappers
    wrappers = [
        "{s}",
        "Please answer concisely: {s}",
        "In plain English: {s}",
        "Quick question. {s}",
    ]
    keep_prompts = []
    for wi, w in enumerate(wrappers):
        for s in KEEP_PROMPT_SEEDS:
            if len(keep_prompts) < 180:
                keep_prompts.append(fmt(w.format(s=s)))

    cap_k = {}
    hooks_k = []
    for L in keep_layers:
        def _mk(lid):
            def _h(_m, _i, out):
                cap_k[lid] = out.detach().float()
            return _h
        hooks_k.append(qwen.model.layers[L].post_attention_layernorm.register_forward_hook(_mk(L)))

    rng_k = random.Random(314)
    with torch.inference_mode():
        for s in range(0, len(keep_prompts), 12):
            batch = keep_prompts[s : s + 12]
            ids = tok_qwen(batch, return_tensors="pt", padding=True).to("cuda:0")
            cap_k.clear()
            _ = qwen(**ids, use_cache=False)
            am = ids["attention_mask"]
            for bi in range(len(batch)):
                valid = torch.where(am[bi] == 1)[0].tolist()
                picks = [valid[-1]]
                if len(valid) > 4:
                    picks.extend(rng_k.sample(valid[:-1], k=min(3, len(valid) - 1)))
                for L in keep_layers:
                    keep_rows[L].append(cap_k[L][bi, picks].cpu().numpy())
    for h in hooks_k:
        h.remove()

    keep_mats = {}
    woodbury_max_err = {}
    for L in keep_layers:
        X = np.concatenate(keep_rows[L], axis=0).astype(np.float64)  # [~650, 2560]
        # Top-k SVD
        _, S, Vt = np.linalg.svd(X, full_matrices=False)
        V_k = Vt[:KEEP_RANK].astype(np.float32)                      # [64, 2560]
        eig_k = ((S[:KEEP_RANK] ** 2) / float(X.shape[0])).astype(np.float32)
        keep_mats[L] = (V_k, eig_k)
        # Verify Woodbury inverse vs dense inverse on 20 random probes in span(V_k)
        lam_test = 2.0
        C_k = (V_k.T * eig_k[None, :]) @ V_k
        dense_inv = np.linalg.inv(C_k.astype(np.float64) + lam_test * np.eye(X.shape[1]))
        probes = np.random.default_rng(L).standard_normal((8, X.shape[1])).astype(np.float64)
        w_out = woodbury_inv_apply(probes, V_k.astype(np.float64), eig_k.astype(np.float64), lam_test)
        d_out = probes @ dense_inv
        err = float(np.max(np.abs(w_out - d_out)))
        woodbury_max_err[str(L)] = err
        print(f"Keep-set L{L}: rows={X.shape[0]}, top_eig={eig_k[0]:.2f}, eig64={eig_k[-1]:.2f}, woodbury_err={err:.2e}", flush=True)
        assert err < 1e-4, f"Woodbury inverse error too large at L{L}: {err}"

    # 5. Measure stock Qwen3.5-4B baseline on 8 unseen Kenshi lore facts + 20 trivia + 10 Kenshi controls
    def gen_reply(p_str: str, max_new: int = 8, patch_uv=None) -> str:
        ids = tok_qwen(p_str, return_tensors="pt").to("cuda:0")
        hooks = []
        if patch_uv is not None:
            U, V, layer_idx = patch_uv
            cur_x = {}
            def _h_in(_m, _i, out):
                cur_x[0] = out
            def _h_out(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                c = torch.matmul(cur_x[0].float(), V.T)
                d = torch.matmul(c, U.T).to(t.dtype)
                t2 = t + d
                return (t2,) + out[1:] if isinstance(out, tuple) else t2
            hooks.append(qwen.model.layers[layer_idx].post_attention_layernorm.register_forward_hook(_h_in))
            hooks.append(qwen.model.layers[layer_idx].register_forward_hook(_h_out))
        try:
            with torch.inference_mode():
                g = qwen.generate(**ids, max_new_tokens=max_new, do_sample=False)
            return tok_qwen.decode(g[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        finally:
            for h in hooks:
                h.remove()

    stock_lore = [gen_reply(fmt(b), 8) for _, b, _, _ in LORE_FACTS_8]
    stock_lore_ok = sum(1 for r, (_, _, _, a) in zip(stock_lore, LORE_FACTS_8) if a.lower() in r.lower())
    stock_trivia_ok = sum(1 for q, a in UNRELATED_TRIVIA_20 if a.lower() in gen_reply(fmt(q), 8).lower())
    stock_kenshi_ok = sum(1 for q, a in KENSHI_CONTROLS_10 if a.lower() in gen_reply(fmt(q), 12).lower())
    print(f"Stock Qwen3.5-4B: lore={stock_lore_ok}/8 | trivia={stock_trivia_ok}/20 | kenshi_ctrl={stock_kenshi_ok}/10", flush=True)

    # Pre-capture teacher & bare answer-step states for all 8 lore facts at L31
    V31, eig31 = keep_mats[31]
    V31_t = torch.tensor(V31, dtype=torch.float32, device="cuda:0")
    eig31_t = torch.tensor(eig31, dtype=torch.float32, device="cuda:0")

    def capture_l31(prompt_str: str, ans_str: str, patch_uv=None):
        ids = tok_qwen(prompt_str + ans_str, return_tensors="pt").to("cuda:0")
        ans_ids = tok_qwen.encode(ans_str, add_special_tokens=False)
        K = len(ans_ids)
        L_p = ids["input_ids"].shape[1] - K
        cap = {}
        hooks = []
        def _hin(_m, _i, out):
            cap["x"] = out[0].detach().float()
        def _hout(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            if patch_uv is not None:
                U, V = patch_uv
                c = torch.matmul(cap["x"], V.T)
                t_mod = t[0].float() + torch.matmul(c, U.T)
                cap["h"] = t_mod.detach()
                t2 = t_mod.unsqueeze(0).to(t.dtype)
                return (t2,) + out[1:] if isinstance(out, tuple) else t2
            cap["h"] = t[0].detach().float()
            return out
        hooks.append(qwen.model.layers[31].post_attention_layernorm.register_forward_hook(_hin))
        hooks.append(qwen.model.layers[31].register_forward_hook(_hout))
        with torch.inference_mode():
            _ = qwen(**ids, use_cache=False)
        for h in hooks:
            h.remove()
        return cap["x"][L_p - 1 : L_p - 1 + K].clone(), cap["h"][L_p - 1 : L_p - 1 + K].clone()

    teacher_hs = [capture_l31(fmt(ctx), ans, None)[1] for ctx, _, _, ans in LORE_FACTS_8]

    # Pre-capture base-model states for joint Woodbury Dual-Ridge stacking sweep (exact continual memory!)
    base_pairs = [capture_l31(fmt(bare), ans, None) for _, bare, _, ans in LORE_FACTS_8]
    X_stack = torch.cat([bp[0] for bp in base_pairs], dim=0)
    dH_stack = torch.cat([th - bp[1] for th, bp in zip(teacher_hs, base_pairs)], dim=0)
    dH_stack[:, :CIRC_MASK_DIMS] = 0.0

    sweep_rows = []
    best_cfg = None
    best_score = -1.0
    for lam in [0.5, 2.0, 10.0]:
        for gamma in [0.1, 1.0]:
            coef = X_stack @ V31_t.T
            shrink = eig31_t / (eig31_t + lam)
            Z = (X_stack - (coef * shrink.unsqueeze(0)) @ V31_t) / lam
            R_tot = X_stack.shape[0]
            G = X_stack @ Z.T + gamma * torch.eye(R_tot, device="cuda:0")
            V_all = torch.linalg.solve(G, Z)   # [R_tot, D]
            U_all = dH_stack.T                 # [D, R_tot]
            frob = float(torch.sqrt(torch.sum((U_all.T @ U_all) * (V_all @ V_all.T))).item())
            bare_ok = sum(1 for _, b, _, a in LORE_FACTS_8 if a.lower() in gen_reply(fmt(b), 8, (U_all, V_all, 31)).lower())
            para_ok = sum(1 for _, _, p, a in LORE_FACTS_8 if a.lower() in gen_reply(fmt(p), 8, (U_all, V_all, 31)).lower())
            triv_ok = sum(1 for q, a in UNRELATED_TRIVIA_20 if a.lower() in gen_reply(fmt(q), 8, (U_all, V_all, 31)).lower())
            kctrl_ok = sum(1 for q, a in KENSHI_CONTROLS_10 if a.lower() in gen_reply(fmt(q), 12, (U_all, V_all, 31)).lower())
            row = {
                "lam_keep": lam, "gamma_gram": gamma,
                "total_rank": int(V_all.shape[0]),
                "frob_norm": round(frob, 3),
                "bare_ok": bare_ok, "para_ok": para_ok,
                "trivia_ok": triv_ok, "kenshi_ctrl_ok": kctrl_ok,
            }
            sweep_rows.append(row)
            print(f"  JointStack8 lam={lam:4.1f} gam={gamma:3.1f} | rank={row['total_rank']} frob={row['frob_norm']:.2f} | bare={bare_ok}/8 para={para_ok}/8 trivia={triv_ok}/20 kctrl={kctrl_ok}/10", flush=True)
            score = bare_ok * 2.0 + para_ok * 2.5 + triv_ok * 1.5 + kctrl_ok * 1.0
            if score > best_score:
                best_score = score
                best_cfg = row

    print("Best 8-fact stacking config:", best_cfg, flush=True)
    lam_def = float(best_cfg["lam_keep"])
    gam_def = float(best_cfg["gamma_gram"])
    max_frob = max(25.0, float(best_cfg["frob_norm"]) * 2.0)

    # 6. Export AVP3 Binary Cartridge (byte-for-byte AVP2 + Plato & Self-Edit block)
    avp2_bytes = Path(AVP2_IN).read_bytes()
    assert avp2_bytes[:4] == b"AVP2", f"Expected AVP2 magic, got {avp2_bytes[:4]!r}"
    header_ver = struct.unpack_from("<I", avp2_bytes, 4)[0]
    assert header_ver == 2, f"Expected AVP2 version 2, got {header_ver}"
    avp3_base = b"AVP3" + struct.pack("<I", 3) + avp2_bytes[8:]

    ext = bytearray()
    ext += struct.pack(
        "<4I3f",
        PLATO_DIM, KEEP_RANK, len(packets), MAX_EDIT_RANK,
        lam_def, gam_def, max_frob,
    )
    # FP16 decoder matrices [2560, 512] + F32 mu_dst [2560]
    ext += hub_l10["dec_mat"].astype(np.float16).tobytes()
    ext += hub_l10["mu_dst"].astype(np.float32).tobytes()
    ext += hub_l20["dec_mat"].astype(np.float16).tobytes()
    ext += hub_l20["mu_dst"].astype(np.float32).tobytes()
    # Woodbury Keep-set projectors: FP16 V_keep [64, 2560] + F32 eig_keep [64] for L10, L20, L31
    for L in (6, 20, 31):
        vk, ek = keep_mats[L]
        ext += vk.astype(np.float16).tobytes()
        ext += ek.astype(np.float32).tobytes()
    # Packet table
    for pname, t_layer, mode, d_alpha, z512 in packets:
        nb = pname.encode("utf-8")[:31]
        ext += nb + b"\x00" * (32 - len(nb))
        ext += struct.pack("<2If", int(t_layer), int(mode), float(d_alpha))
        ext += z512.astype(np.float32).tobytes()

    avp3_bytes = avp3_base + bytes(ext)
    AVP3_OUT.write_bytes(avp3_bytes)
    print(f"Wrote AVP3 cartridge: {AVP3_OUT} ({len(avp3_bytes)} bytes = {len(avp3_bytes)/(1024**2):.3f} MiB)", flush=True)

    # 7. Export AVP3 C++/CUDA parity reference file
    z_test_l10 = country_z["France"]
    dec10_f16 = hub_l10["dec_mat"].astype(np.float16).astype(np.float32)
    exp_vec10 = dec10_f16 @ z_test_l10 + hub_l10["mu_dst"]

    # Woodbury compile parity case (K=2) using FP16-roundtripped V31 matching disk AVP3
    rng_p = np.random.default_rng(2026)
    X_par = rng_p.standard_normal((2, 2560)).astype(np.float32) * 0.2
    dH_par = rng_p.standard_normal((2, 2560)).astype(np.float32) * 0.5
    dH_par[:, :CIRC_MASK_DIMS] = 0.0
    x_probe = rng_p.standard_normal(2560).astype(np.float32) * 0.2
    V31_f16 = keep_mats[31][0].astype(np.float16).astype(np.float64)
    eig31_f64 = keep_mats[31][1].astype(np.float64)
    Z_par = woodbury_inv_apply(X_par.astype(np.float64), V31_f16, eig31_f64, lam_def)
    G_par = X_par.astype(np.float64) @ Z_par.T + gam_def * np.eye(2)
    V_par = np.linalg.solve(G_par, Z_par)  # [2, 2560]
    coeff_par = V_par @ x_probe.astype(np.float64)
    delta_par = (dH_par.astype(np.float64).T @ coeff_par).astype(np.float32)
    delta_par[:CIRC_MASK_DIMS] = 0.0

    pbuf = bytearray()
    pbuf += struct.pack("<4s3I2f", b"PAR3", 2560, PLATO_DIM, 2, lam_def, gam_def)
    pbuf += z_test_l10.astype(np.float32).tobytes()
    pbuf += exp_vec10.astype(np.float32).tobytes()
    pbuf += X_par.astype(np.float32).tobytes()
    pbuf += dH_par.astype(np.float32).tobytes()
    pbuf += x_probe.astype(np.float32).tobytes()
    pbuf += delta_par.astype(np.float32).tobytes()
    PARITY_OUT.write_bytes(bytes(pbuf))
    print(f"Wrote parity ref: {PARITY_OUT} ({len(pbuf)} bytes)", flush=True)

    summary = {
        "donor_model": "RAON-1 Nano (1536D, 24L MLA)",
        "recipient_model": "Qwen3.5-4B (2560D, 32L GatedDeltaNet)",
        "shared_vocab_size": len(vocab_words),
        "n_fit": n_fit,
        "n_test": len(te_i),
        "plato_dim": PLATO_DIM,
        "keep_rank": KEEP_RANK,
        "n_plato_packets": len(packets),
        "packet_names": [p[0] for p in packets],
        "hub_l2_to_l6": {"debiased_cka": round(cka_l10, 4), "plato": m_l10, "random_ctrl": m_l10_rand},
        "hub_l15_to_l20": {"debiased_cka": round(cka_l20, 4), "plato": m_l20, "random_ctrl": m_l20_rand},
        "pytorch_concept_swap_l6_subj": swap_results,
        "woodbury_inverse_max_err": woodbury_max_err,
        "stock_qwen_baseline": {
            "lore_8": stock_lore_ok,
            "trivia_20": stock_trivia_ok,
            "kenshi_ctrl_10": stock_kenshi_ok,
            "stock_lore_outputs": stock_lore,
        },
        "stack_8facts_sweep": sweep_rows,
        "best_stack_config": best_cfg,
        "default_lam_keep": lam_def,
        "default_gamma_gram": gam_def,
        "max_patch_frob_norm": round(max_frob, 3),
        "avp3_bytes": len(avp3_bytes),
        "avp3_mib": round(len(avp3_bytes) / (1024 ** 2), 3),
        "elapsed_s": round(time.time() - t_start, 2),
    }
    RES_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {RES_OUT} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
