"""Counterfactual Deck-Delta (Delta-W) Fast-Sim Oracle for Card Pick & Shop Purge Supervision.

Uses Rust's multi-threaded `sts_rust_engine.batch_rollout_scores(...)` to measure the exact
marginal Boss-combat win/HP gain of adding a candidate card vs skipping (`CARD_REWARD`) or
purging a starter card vs leaving (`SHOP`), producing dense low-variance preference pairs
that break Slay the Spire's 50-floor credit assignment wall.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import math
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

BENCHMARK_BOSS_ENCOUNTERS: dict[int, list[list[str]]] = {
    1: [["GremlinNob"], ["Hexaghost"], ["SlimeBoss"], ["TheGuardian"]],
    2: [["SlaverBlue", "Taskmaster", "SlaverRed"], ["BronzeAutomaton"], ["Champ"], ["TheCollector"]],
    3: [["GiantHead"], ["TimeEater"], ["AwakenedOne"], ["Donu", "Deca"]],
    4: [["SpireShield", "SpireSpear"], ["CorruptHeart"]],
}

_SMITH_CURSES = frozenset({
    "ascendersbane", "clumsy", "curseofthebell", "decay", "doubt", "injury",
    "necronomicurse", "normality", "pain", "parasite", "pride", "regret", "shame", "writhe",
})
_SMITH_STATUSES = frozenset({"dazed", "wound", "burn", "slimed", "void"})
_SMITH_UNUPGRADABLE = _SMITH_CURSES | _SMITH_STATUSES
_SMITH_STARTERS_OR_CURSES = _SMITH_CURSES | frozenset({
    "strike", "defend",
    "strike_r", "defend_r", "strike_g", "defend_g",
    "strike_b", "defend_b", "strike_p", "defend_p",
})
# Exact tier tables mirroring Rust `full_run::best_smith_pos` (`full_run.rs:2699-2744`).
_SMITH_SCORE_8 = frozenset({
    "bludgeon", "feed", "fiendfire", "immolate", "reaper", "offering",
    "limitbreak", "searingblow", "impervious", "barricade", "corruption", "demonform",
})
_SMITH_SCORE_4 = frozenset({
    "clothesline", "heavyblade", "rampage", "uppercut", "pummel", "dropkick",
    "hemokinesis", "seversoul", "bloodforblood", "perfectedstrike", "carnage", "whirlwind",
    "shrugitoff", "secondwind", "powerthrough", "entrench", "flamebarrier", "dualwield",
    "seeingred", "battletrance", "shockwave", "intimidate", "rage", "infernalblade",
    "disarm", "spotweakness", "inflame", "combust", "darkembrace", "evolve",
    "feelnopain", "firebreathing", "rupture", "juggernaut", "recklesscharge",
})
# Exact `CardType::Power` set mirroring Rust `card::CardId::card_type` (`card.rs:886-900`).
_SMITH_POWERS = frozenset({
    "inflame", "metallicize", "combust", "darkembrace", "evolve",
    "feelnopain", "firebreathing", "rupture", "barricade", "demonform",
    "corruption", "juggernaut", "brutality", "berserk",
    "accuracy", "caltrops", "footwork", "infiniteblades", "noxiousfumes",
    "welllaidplans", "athousandcuts", "afterimage", "envenom", "toolsofthetrade", "wraithform",
    "capacitor", "defragment", "heatsinks", "helloworld", "loop",
    "selfrepair", "staticdischarge", "storm", "biasedcognition", "buffer",
    "creativeai", "echoform", "electrodynamics", "machinelearning",
    "battlehymn", "establishment", "fasting", "foresight", "likewater",
    "mentalfortress", "nirvana", "study", "devaform", "devotion", "masterreality",
    "sadisticnature", "panache", "magnetism", "mayhem", "omega",
})


def _parse_smith_card_token(name: str) -> tuple[str, bool]:
    s = str(name).strip()
    pos = s.rfind("+")
    if pos != -1:
        tail = s[pos + 1 :]
        if tail == "" or tail.isdigit():
            return s[:pos], True
    return s, False


def _norm_smith_card_key(clean_name: str) -> str:
    return (
        clean_name.replace(" ", "")
        .replace("-", "")
        .replace(".", "")
        .replace("'", "")
        .lower()
    )


def _can_upgrade_smith_card(name: str) -> tuple[bool, str]:
    clean, upgraded = _parse_smith_card_token(name)
    key = _norm_smith_card_key(clean)
    if key == "searingblow":
        return True, key
    if upgraded or key in _SMITH_UNUPGRADABLE:
        return False, key
    return True, key


def _best_smith_card_index(deck: list[str]) -> int | None:
    """Pick the highest-priority upgradable card matching Rust `full_run::best_smith_pos`."""
    best_idx: int | None = None
    best_score = -1
    parsed = [_can_upgrade_smith_card(name) for name in deck]
    for i, (can_upg, key) in enumerate(parsed):
        if not can_upg or key in _SMITH_STARTERS_OR_CURSES:
            continue
        if key in _SMITH_SCORE_8:
            sc = 8
        elif key in _SMITH_SCORE_4:
            sc = 4
        else:
            sc = 1
        if key in _SMITH_POWERS:
            sc += 3
        if best_idx is None or sc > best_score:
            best_score = sc
            best_idx = i
    if best_idx is not None:
        return best_idx
    for i, (can_upg, _key) in enumerate(parsed):
        if can_upg:
            return i
    return None


def _boss_suite_for_floor(floor: int, include_heart: bool = False) -> list[list[str]]:
    if floor >= 50:
        return BENCHMARK_BOSS_ENCOUNTERS[4]
    if floor <= 16:
        return BENCHMARK_BOSS_ENCOUNTERS[1]
    if floor <= 33:
        return BENCHMARK_BOSS_ENCOUNTERS[2]
    if include_heart:
        return BENCHMARK_BOSS_ENCOUNTERS[3] + BENCHMARK_BOSS_ENCOUNTERS[4]
    return BENCHMARK_BOSS_ENCOUNTERS[3]


def _remove_one_starter(deck: list[str]) -> list[str] | None:
    """Remove lowest-value starter Strike/Defend/Curse matching Shop Purge semantics."""
    for target in ("Strike_R", "Defend_R", "Strike_R+", "Defend_R+"):
        for idx, c in enumerate(deck):
            if c == target:
                return deck[:idx] + deck[idx + 1 :]
    return None


def _paired_z_score(cand_vals: list[float], ref_vals: list[float]) -> float:
    """Paired t/z statistic between candidate and baseline per-seed scores."""
    n = min(len(cand_vals), len(ref_vals))
    if n < 2:
        return 0.0
    diffs = [float(cand_vals[i]) - float(ref_vals[i]) for i in range(n)]
    mean_d = sum(diffs) / float(n)
    var_d = sum((d - mean_d) ** 2 for d in diffs) / float(n - 1)
    se = math.sqrt(max(0.0, var_d) / float(n))
    if se <= 1e-8:
        return 0.0 if abs(mean_d) <= 1e-8 else (10.0 if mean_d > 0 else -10.0)
    return mean_d / se


class CounterfactualDeckOracle:
    """Asynchronous-cadence Rust fast-sim oracle scoring CARD_REWARD, SHOP purge, BOSS_RELIC & CAMPFIRE Smith."""

    def __init__(
        self,
        max_pending: int = 128,
        buffer_capacity: int = 512,
        refresh_every: int = 512,
        n_rollouts_per_boss: int = 16,
        min_margin: float = 10.0,
        min_z: float = 1.8,
        seed: int = 2026,
        include_heart: bool = False,
    ) -> None:
        self.pending: deque[dict[str, Any]] = deque(maxlen=max(16, int(max_pending)))
        self.buffer: deque[dict[str, Any]] = deque(maxlen=max(32, int(buffer_capacity)))
        self.refresh_every = max(16, int(refresh_every))
        self.n_rollouts_per_boss = max(2, int(n_rollouts_per_boss))
        self.min_margin = float(min_margin)
        self.min_z = float(min_z)
        self.include_heart = bool(include_heart)
        self.last_refresh_done: int = 0
        self.total_evaluated: int = 0
        self.total_accepted: int = 0
        self._rng = random.Random(int(seed))
        self._executor: ThreadPoolExecutor | None = None
        self._future: Future | None = None

    def __len__(self) -> int:
        return len(self.buffer)

    def close(self) -> None:
        if self._future is not None:
            try:
                self._future.cancel()
            except Exception:
                pass
            self._future = None
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def add_snapshots(self, snaps: list[dict[str, Any]]) -> int:
        added = 0
        for s in snaps:
            if not isinstance(s, dict):
                continue
            obs = s.get("obs")
            descs = s.get("descs")
            deck = s.get("deck")
            if obs is None or not descs or not deck or len(descs) < 2:
                continue
            self.pending.append(s)
            added += 1
        return added

    def _compute_refresh_candidates(
        self,
        batch_snaps: list[dict[str, Any]],
        done_games: int,
        include_heart: bool,
    ) -> dict[str, Any]:
        import sts_rust_engine as E

        t0 = time.perf_counter()
        if not batch_snaps or not hasattr(E, "batch_rollout_scores"):
            return {"evaluated": 0, "accepted_entries": [], "elapsed_s": 0.0}

        # Spec entries: (mod_deck, mon_list, mod_relics, seed, n_rollouts)
        specs: list[tuple[list[str], list[str], list[str], int, int]] = []
        snap_meta: list[tuple[dict[str, Any], list[tuple[int, int, int]]]] = []
        seed_cursor = int(done_games) * 97 + 1337

        for snap in batch_snaps:
            deck = [str(c) for c in snap["deck"]]
            relics = [str(r) for r in (snap.get("relics") or ())]
            floor = int(snap.get("floor", 17))
            kind = str(snap.get("kind", "card"))
            boss_suite = _boss_suite_for_floor(floor, include_heart=include_heart)
            option_configs: list[tuple[int, list[str], list[str]]] = []

            if kind == "card":
                cards = [str(c) for c in (snap.get("card_offers") or snap.get("offers") or ())]
                n_descs = len(snap["descs"])
                if not cards or len(cards) + 1 != n_descs:
                    continue
                for i, card_name in enumerate(cards):
                    option_configs.append((i, deck + [card_name], list(relics)))
                option_configs.append((len(cards), list(deck), list(relics)))
            elif kind == "shop_purge":
                purge_idx = int(snap.get("purge_idx", -1))
                leave_idx = int(snap.get("leave_idx", -1))
                p_name = snap.get("purge_card_name")
                purged_deck = None
                if p_name:
                    p_str = str(p_name)
                    for _di, _dc in enumerate(deck):
                        if _dc == p_str:
                            purged_deck = deck[:_di] + deck[_di + 1 :]
                            break
                if purged_deck is None:
                    purged_deck = _remove_one_starter(deck)
                if purged_deck is None or purge_idx < 0 or leave_idx < 0:
                    continue
                option_configs.append((purge_idx, purged_deck, list(relics)))
                option_configs.append((leave_idx, list(deck), list(relics)))
            elif kind == "boss_relic":
                offers = [str(r) for r in (snap.get("offers") or snap.get("relic_offers") or ())]
                n_descs = len(snap["descs"])
                if len(offers) < 2 or len(offers) != n_descs:
                    continue
                for i, r_name in enumerate(offers):
                    r_list = list(relics)
                    if r_name not in r_list:
                        r_list.append(r_name)
                    option_configs.append((i, list(deck), r_list))
            elif kind == "campfire_smith":
                rest_idx = int(snap.get("rest_idx", -1))
                smith_idx = int(snap.get("smith_idx", -1))
                if rest_idx < 0 or smith_idx < 0:
                    continue
                s_idx = None
                s_card = snap.get("smith_card")
                if s_card:
                    for _di, _dc in enumerate(deck):
                        if _dc == str(s_card) and _can_upgrade_smith_card(_dc)[0]:
                            s_idx = _di
                            break
                if s_idx is None:
                    s_idx = _best_smith_card_index(deck)
                if s_idx is None:
                    continue
                smith_deck = list(deck)
                smith_deck[s_idx] = f"{smith_deck[s_idx]}+"
                option_configs.append((smith_idx, smith_deck, list(relics)))
                option_configs.append((rest_idx, list(deck), list(relics)))
            else:
                continue

            opt_ranges: list[tuple[int, int, int]] = []
            for opt_i, mod_deck, mod_relics in option_configs:
                s0 = len(specs)
                for b_idx, mon_list in enumerate(boss_suite):
                    specs.append((mod_deck, mon_list, mod_relics, seed_cursor + b_idx * 1009, self.n_rollouts_per_boss))
                opt_ranges.append((opt_i, s0, len(specs)))
            seed_cursor += 7919
            snap_meta.append((snap, opt_ranges))

        if not specs:
            return {"evaluated": 0, "accepted_entries": [], "elapsed_s": float(time.perf_counter() - t0)}

        raw_scores = E.batch_rollout_scores(specs)
        accepted_entries: list[dict[str, Any]] = []
        for snap, opt_ranges in snap_meta:
            kind = str(snap.get("kind", "card"))
            opt_means: dict[int, float] = {}
            opt_vals: dict[int, list[float]] = {}
            _raw_pcost = snap.get("purge_gold_cost")
            purge_cost_pen = (
                (float(_raw_pcost) if _raw_pcost is not None else 75.0) * 0.04
                if kind == "shop_purge"
                else 0.0
            )
            purge_idx_s = int(snap.get("purge_idx", -1))
            rest_heal_bonus = (
                float(snap.get("heal_amount", 0.0) or 0.0) * 0.8
                if kind == "campfire_smith"
                else 0.0
            )
            rest_idx_s = int(snap.get("rest_idx", -1))

            for opt_i, s0, s1 in opt_ranges:
                vals = [float(x) for chunk in raw_scores[s0:s1] for x in chunk]
                if purge_cost_pen > 0.0 and opt_i == purge_idx_s:
                    vals = [v - purge_cost_pen for v in vals]
                if rest_heal_bonus > 0.0 and opt_i == rest_idx_s:
                    vals = [v + rest_heal_bonus for v in vals]
                opt_vals[opt_i] = vals
                opt_means[opt_i] = (sum(vals) / len(vals)) if vals else 0.0
            if len(opt_means) < 2:
                continue
            vals_list = list(opt_means.values())
            spread = max(vals_list) - min(vals_list)
            if spread < self.min_margin:
                continue

            best_idx = max(opt_means.items(), key=lambda kv: kv[1])[0]
            worst_idx = min(opt_means.items(), key=lambda kv: kv[1])[0]
            if kind == "card":
                ref_idx = snap.get("skip_idx")
            elif kind == "shop_purge":
                ref_idx = snap.get("leave_idx")
            elif kind == "campfire_smith":
                ref_idx = snap.get("rest_idx")
            else:
                ref_idx = worst_idx
            if ref_idx not in opt_vals or ref_idx == best_idx:
                ref_idx = worst_idx
            z_stat = _paired_z_score(opt_vals[best_idx], opt_vals[ref_idx])
            if self.min_margin > 0.0 and z_stat < self.min_z:
                continue

            n_descs = len(snap["descs"])
            deltas = np.zeros(n_descs, dtype=np.float32)
            base_val = min(vals_list)
            valid_mask = np.zeros(n_descs, dtype=np.float32)
            for opt_i, mv in opt_means.items():
                if 0 <= opt_i < n_descs:
                    deltas[opt_i] = float(mv - base_val)
                    valid_mask[opt_i] = 1.0
            accepted_entries.append({
                "obs": np.asarray(snap["obs"], dtype=np.float32),
                "descs": np.asarray(snap["descs"], dtype=np.float32),
                "deltas": deltas,
                "valid_mask": valid_mask,
                "best_idx": int(best_idx),
                "spread": float(spread),
                "kind": kind,
            })

        return {
            "evaluated": len(snap_meta),
            "accepted_entries": accepted_entries,
            "elapsed_s": float(time.perf_counter() - t0),
        }

    def _apply_refresh_result(self, res: dict[str, Any]) -> dict[str, Any] | None:
        ev = int(res.get("evaluated", 0))
        if ev <= 0 and not res.get("accepted_entries"):
            return None
        entries = list(res.get("accepted_entries") or [])
        self.total_evaluated += ev
        for ent in entries:
            self.buffer.append(ent)
        self.total_accepted += len(entries)
        return {
            "evaluated": ev,
            "accepted": len(entries),
            "buffer_size": len(self.buffer),
            "elapsed_s": float(res.get("elapsed_s", 0.0)),
        }

    def maybe_refresh(self, done_games: int, max_items: int = 16, force: bool = False) -> dict[str, Any] | None:
        if not force and (int(done_games) - self.last_refresh_done) < self.refresh_every:
            return None
        if not self.pending:
            return None

        import sts_rust_engine as E

        if not hasattr(E, "batch_rollout_scores"):
            return None

        self.last_refresh_done = int(done_games)
        batch_snaps: list[dict[str, Any]] = []
        while self.pending and len(batch_snaps) < max(1, int(max_items)):
            batch_snaps.append(self.pending.pop())

        res = self._compute_refresh_candidates(batch_snaps, int(done_games), self.include_heart)
        return self._apply_refresh_result(res)

    def submit_refresh_async(self, done_games: int, max_items: int = 16, force: bool = False) -> bool:
        """Start a non-blocking single-thread refresh if due and idle."""
        if self._future is not None:
            return False
        if not force and (int(done_games) - self.last_refresh_done) < self.refresh_every:
            return False
        if not self.pending:
            return False

        import sts_rust_engine as E

        if not hasattr(E, "batch_rollout_scores"):
            return False

        self.last_refresh_done = int(done_games)
        batch_snaps: list[dict[str, Any]] = []
        while self.pending and len(batch_snaps) < max(1, int(max_items)):
            batch_snaps.append(self.pending.pop())
        if not batch_snaps:
            return False
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1)
        self._future = self._executor.submit(
            self._compute_refresh_candidates, batch_snaps, int(done_games), self.include_heart,
        )
        return True

    def poll_refresh(self) -> dict[str, Any] | None:
        """Collect completed async refresh result on the caller thread without blocking."""
        if self._future is None or not self._future.done():
            return None
        fut = self._future
        self._future = None
        try:
            res = fut.result()
        except Exception as exc:
            print(f"[DECK-CF][WARN] async refresh failed: {type(exc).__name__}: {exc}", flush=True)
            return None
        return self._apply_refresh_result(res)

    def sample(self, k: int = 16) -> list[dict[str, Any]]:
        if not self.buffer:
            return []
        pool = list(self.buffer)
        if len(pool) <= k:
            return pool
        return self._rng.sample(pool, k)


def counterfactual_deck_loss(
    net,
    samples: list[dict[str, Any]],
    weight: float = 0.04,
    temperature: float = 25.0,
) -> torch.Tensor | None:
    """Distil Rust fast-sim counterfactual Delta-W margins into MacroScorer via soft-KL loss."""
    if not samples or float(weight) <= 0.0:
        return None
    p = next(net.parameters())
    device, dtype = p.device, p.dtype
    losses = []
    tau = max(1.0, float(temperature))
    items = [
        (np.asarray(s["obs"], dtype=np.float32), np.asarray(s["descs"], dtype=np.float32))
        for s in samples
    ]
    all_scores = net.score_many(items)
    for s, scores in zip(samples, all_scores):
        valid_m = torch.as_tensor(s["valid_mask"], dtype=torch.bool, device=device)
        if int(valid_m.sum().item()) < 2:
            continue
        deltas_t = torch.as_tensor(s["deltas"], dtype=torch.float32, device=device)
        tgt_logits = (deltas_t / tau).masked_fill(~valid_m, -1e9)
        tgt_probs = F.softmax(tgt_logits, dim=0)
        pred_logits = scores.float().masked_fill(~valid_m, -1e9)
        log_p = F.log_softmax(pred_logits, dim=0)
        kl = -(tgt_probs * torch.where(valid_m, log_p, torch.zeros_like(log_p))).sum()
        losses.append(kl)
    if not losses:
        return None
    return float(weight) * torch.stack(losses).mean().to(dtype=dtype)
