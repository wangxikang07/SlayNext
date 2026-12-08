"""Real-to-Sim Deterministic State Transition Parity Audit.

Replays consecutive same-turn decision pairs `(rec_t, rec_{t+1})` captured by
`ObsDumper` (`_sts_instances/p*/obsdump.jsonl`) through `sts_rust_engine.sync_battle_step`,
filters to deterministic steps, and ranks any real-vs-Rust divergences by
(card_or_potion, field) frequency.
"""
from __future__ import annotations

import argparse
from collections import Counter
import glob
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import assert_engine_matches  # noqa: E402
from tools.sync_parity_real import (  # noqa: E402
    supports_ascension_kwarg,
    sync_args,
    sync_ascension_level,
)


def _norm_name(name: Any) -> str:
    return re.sub(r"\s+", "", str(name or "")).lower()


STOCHASTIC_CARDS = frozenset({
    "PommelStrike", "ShrugItOff", "BattleTrance", "BurningPact", "Offering",
    "Warcry", "Dropkick", "Havoc", "SwordBoomerang", "InfernalBlade",
    "Headbutt", "Discovery", "Purity", "DeepBreath", "ThinkingAhead",
    "JackOfAllTrades", "Madness", "Transmutation", "Chrysalis",
    "Metamorphosis", "MasterOfStrategy", "Violence", "Finesse",
    "FlashOfSteel", "SecretTechnique", "SecretWeapon", "DualWield",
    "Exhume", "Forethought", "Enlightenment", "Juggernaut", "RipAndTear",
    "Impatience", "Blind",
})

STOCHASTIC_POTIONS = frozenset({
    "AttackPotion", "SkillPotion", "PowerPotion", "ColorlessPotion",
    "SwiftPotion", "DistilledChaos", "LiquidMemories", "GamblersBrew",
    "SneckoOil", "EntropicBrew", "SmokeBomb", "ChaosPotion",
    "elixir", "elixirpotion",
})

_STOCHASTIC_CARDS_NORM = frozenset(_norm_name(c) for c in STOCHASTIC_CARDS)
_STOCHASTIC_POTIONS_NORM = frozenset(_norm_name(p) for p in STOCHASTIC_POTIONS)

RANDOM_DRAW_RELICS = frozenset({
    "DeadBranch", "Dead Branch", "InkBottle", "Ink Bottle",
    "CentennialPuzzle", "Centennial Puzzle", "SneckoEye", "Snecko Eye",
    "UnceasingTop", "Unceasing Top", "RunicCube", "Runic Cube",
})


def _strip_upgrade(card_name: str) -> tuple[str, bool]:
    if "+" in card_name:
        base = card_name.split("+", 1)[0].strip()
        return base, True
    return card_name.strip(), False


def _describe_action(rec: dict[str, Any], action: int) -> tuple[str, bool]:
    """Return `(entity_label, is_deterministic)` for a single step."""
    snap = rec.get("snap") or {}
    powers = {_norm_name(k): v for k, v in (snap.get("powers") or {}).items()}
    if powers.get("confused", 0) or powers.get("darkembrace", 0) or powers.get("mayhem", 0):
        return f"power_stochastic:act_{action}", False
    relics = {
        _norm_name(r.get("id", "") if isinstance(r, dict) else r)
        for r in (rec.get("relics") or [])
    }

    hand = snap.get("hand") or []
    potions = snap.get("potions") or []
    if 0 <= action < 40:
        slot = action // 4
        if slot >= len(hand):
            return f"invalid_card_slot:{slot}", False
        base, upg = _strip_upgrade(str(hand[slot]))
        base_norm = _norm_name(base)
        if base_norm in _STOCHASTIC_CARDS_NORM or (base_norm == "truegrit" and not upg):
            return f"card:{hand[slot]}", False
        if "inkbottle" in relics or "deadbranch" in relics:
            return f"card:{hand[slot]}", False
        return f"card:{hand[slot]}", True
    if 40 <= action < 50:
        slot = action - 40
        if slot >= len(hand):
            return f"invalid_card_slot:{slot}", False
        base, upg = _strip_upgrade(str(hand[slot]))
        base_norm = _norm_name(base)
        if base_norm in _STOCHASTIC_CARDS_NORM or (base_norm == "truegrit" and not upg):
            return f"card:{hand[slot]}", False
        if "deadbranch" in relics or "inkbottle" in relics or "centennialpuzzle" in relics:
            return f"card:{hand[slot]}", False
        return f"card:{hand[slot]}", True
    if 50 <= action < 75:
        pslot = (action - 50) // 5
        if pslot >= len(potions):
            return f"invalid_potion_slot:{pslot}", False
        pname = str(potions[pslot] or "")
        pnorm = _norm_name(pname)
        if not pnorm or pnorm == "slot" or pnorm in _STOCHASTIC_POTIONS_NORM:
            return f"potion:{pname}", False
        return f"potion:{pname}", True
    return f"other:{action}", False


def _same_turn_consecutive(rec_t: dict[str, Any], rec_n: dict[str, Any]) -> bool:
    if int(rec_t.get("chosen", -1)) == 75:
        return False
    if rec_n.get("floor") != rec_t.get("floor") or rec_n.get("act") != rec_t.get("act"):
        return False
    st = rec_t.get("snap") or {}
    sn = rec_n.get("snap") or {}
    if int(st.get("turn", -1)) != int(sn.get("turn", -2)):
        return False
    step_t = rec_t.get("step")
    step_n = rec_n.get("step")
    if isinstance(step_t, int) and isinstance(step_n, int) and step_n <= step_t:
        return False
    t_t = rec_t.get("t")
    t_n = rec_n.get("t")
    if isinstance(t_t, (int, float)) and isinstance(t_n, (int, float)):
        if t_n < t_t or (t_n - t_t) > 120_000:
            return False
    # If monster count grew (e.g., Slime split mid-turn), skip as encounter topology changed
    mt = [m for m in (st.get("monsters") or []) if m.get("hp", 0) > 0]
    mn = [m for m in (sn.get("monsters") or []) if m.get("hp", 0) > 0]
    if len(mn) > len(mt):
        return False
    return True


def _compare_transition(
    sim_res: dict[str, Any],
    rec_n: dict[str, Any],
) -> list[tuple[str, Any, Any]]:
    sn = rec_n.get("snap") or {}
    diffs: list[tuple[str, Any, Any]] = []

    if int(sim_res["player_hp"]) != int(sn["hp"]):
        diffs.append(("player_hp", int(sn["hp"]), int(sim_res["player_hp"])))
    if int(sim_res["player_block"]) != int(sn["block"]):
        diffs.append(("player_block", int(sn["block"]), int(sim_res["player_block"])))
    if "energy" in rec_n and int(sim_res["player_energy"]) != int(rec_n["energy"]):
        diffs.append(("player_energy", int(rec_n["energy"]), int(sim_res["player_energy"])))

    real_living = [
        m for m in (sn.get("monsters") or [])
        if int(m.get("hp", 0)) > 0 and not bool(m.get("escaped", False))
    ]
    sim_living = [m for m in (sim_res.get("monsters") or []) if m.get("alive") and int(m.get("hp", 0)) > 0]
    if len(sim_living) != len(real_living):
        diffs.append(("living_monsters", len(real_living), len(sim_living)))
    else:
        for idx, (rm, sm) in enumerate(zip(real_living, sim_living)):
            if int(sm["hp"]) != int(rm["hp"]):
                diffs.append((f"m{idx}_hp", int(rm["hp"]), int(sm["hp"])))
            if int(sm["block"]) != int(rm["block"]):
                diffs.append((f"m{idx}_block", int(rm["block"]), int(sm["block"])))

    if "hand" in sn and len(sim_res["hand"]) != len(sn["hand"]):
        diffs.append(("hand_len", len(sn["hand"]), len(sim_res["hand"])))
    if "discard" in sn and int(sim_res["discard_len"]) != len(sn["discard"]):
        diffs.append(("discard_len", len(sn["discard"]), int(sim_res["discard_len"])))
    if "exhaust" in sn and int(sim_res["exhaust_len"]) != len(sn["exhaust"]):
        diffs.append(("exhaust_len", len(sn["exhaust"]), int(sim_res["exhaust_len"])))
    return diffs


def audit_records(records: list[dict[str, Any]], sts_mod: Any | None = None) -> dict[str, Any]:
    if sts_mod is None:
        import sts_rust_engine as sts_mod  # noqa: WPS433

    pairs_total = 0
    det_checked = 0
    det_matched = 0
    divergence_counts: Counter[str] = Counter()
    examples: dict[str, dict[str, Any]] = {}
    errors = 0

    use_asc_kw = supports_ascension_kwarg(sts_mod.sync_battle_step)

    for i in range(len(records) - 1):
        rec_t, rec_n = records[i], records[i + 1]
        if not _same_turn_consecutive(rec_t, rec_n):
            continue
        pairs_total += 1
        action = int(rec_t["chosen"])
        label, is_det = _describe_action(rec_t, action)
        if not is_det:
            continue
        det_checked += 1
        try:
            sargs = sync_args(rec_t)
            skw = {"ascension_level": sync_ascension_level(rec_t)} if use_asc_kw else {}
            sim_res = sts_mod.sync_battle_step(*sargs[:11], action, *sargs[11:], **skw)
        except Exception as exc:
            errors += 1
            key = f"{label}::step_error"
            divergence_counts[key] += 1
            examples.setdefault(key, {"floor": rec_t.get("floor"), "error": str(exc)})
            continue

        diffs = _compare_transition(sim_res, rec_n)
        if not diffs:
            det_matched += 1
        else:
            for field, real_v, sim_v in diffs:
                key = f"{label}::{field}"
                divergence_counts[key] += 1
                examples.setdefault(
                    key,
                    {
                        "floor": rec_t.get("floor"),
                        "action": action,
                        "real": real_v,
                        "sim": sim_v,
                    },
                )

    match_rate = float(det_matched / det_checked) if det_checked > 0 else 1.0
    top = [
        {"key": k, "count": int(cnt), "sample": examples.get(k, {})}
        for k, cnt in divergence_counts.most_common(25)
    ]
    return {
        "pairs_same_turn": pairs_total,
        "deterministic_checked": det_checked,
        "deterministic_exact_matches": det_matched,
        "exact_match_rate": match_rate,
        "errors": errors,
        "top_divergences": top,
    }


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("snap"), dict) and "chosen" in obj:
                rows.append(obj)
    return rows


def main() -> int:
    assert_engine_matches("real_to_sim_transition_audit")
    import sts_rust_engine as sts  # noqa: E402

    ap = argparse.ArgumentParser(description="Real-to-Sim deterministic transition parity audit.")
    ap.add_argument("--instances-dir", type=str, default=str(ROOT / "_sts_instances"))
    ap.add_argument("--glob", type=str, default="", help="Explicit glob override for obsdump.jsonl files")
    ap.add_argument("--out", type=str, default="", help="Optional output JSON report path")
    args = ap.parse_args()

    pattern = args.glob.strip() or str(Path(args.instances_dir) / "p*" / "obsdump.jsonl")
    files = sorted(Path(p) for p in glob.glob(pattern))
    if not files:
        print(f"[R2S-AUDIT] No obsdump.jsonl files matched pattern: {pattern}")
        summary = {
            "files": 0,
            "pairs_same_turn": 0,
            "deterministic_checked": 0,
            "deterministic_exact_matches": 0,
            "exact_match_rate": 1.0,
            "errors": 0,
            "top_divergences": [],
        }
    else:
        agg_pairs = 0
        agg_det = 0
        agg_match = 0
        agg_err = 0
        div_cnt: Counter[str] = Counter()
        div_ex: dict[str, dict[str, Any]] = {}
        for fp in files:
            recs = load_jsonl_records(fp)
            res = audit_records(recs, sts_mod=sts)
            agg_pairs += res["pairs_same_turn"]
            agg_det += res["deterministic_checked"]
            agg_match += res["deterministic_exact_matches"]
            agg_err += res["errors"]
            for row in res["top_divergences"]:
                k = row["key"]
                div_cnt[k] += int(row["count"])
                div_ex.setdefault(k, row["sample"])
        summary = {
            "files": len(files),
            "pairs_same_turn": agg_pairs,
            "deterministic_checked": agg_det,
            "deterministic_exact_matches": agg_match,
            "exact_match_rate": float(agg_match / agg_det) if agg_det > 0 else 1.0,
            "errors": agg_err,
            "top_divergences": [
                {"key": k, "count": int(c), "sample": div_ex.get(k, {})}
                for k, c in div_cnt.most_common(25)
            ],
        }

    print(
        f"[R2S-AUDIT] files={summary['files']} same_turn_pairs={summary['pairs_same_turn']} "
        f"det_checked={summary['deterministic_checked']} exact={summary['deterministic_exact_matches']} "
        f"({summary['exact_match_rate']*100:.2f}%) errs={summary['errors']}"
    )
    for row in summary["top_divergences"][:10]:
        print(f"  - {row['key']}: {row['count']}x sample={row['sample']}")

    if args.out:
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = ROOT / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
