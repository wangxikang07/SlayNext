"""Targeted Frontier & Failure-State Reservoir (Pillar 4: Endgame Supply & Boss Density).

Captures real live-policy snapshots (`deck`, `relics`, `hp`, `max_hp`, `gold`, `potions`,
`keys`, `act`, `boss_name`) at key mid/late-run checkpoints:
  - Act 2 entry / Floor 17
  - Act 2 Boss prep / Floor 32
  - Act 3 entry / Floor 34
  - Act 3 Boss prep / Floor 49

Unlike synthetic `ChampionDeckPool` deck-only lists, snapshots preserve exact HP, potions,
relics, and death-frontier failure states so replayed runs drill the exact Act 2/3 & Floor 50
bottlenecks where real trajectories fail.
"""
from __future__ import annotations

from collections import deque
import hashlib
import random
from typing import Any


FRONTIER_BUCKETS = ("act2_entry", "act2_boss_prep", "act3_entry", "act3_boss_prep")


class FrontierStateReservoir:
    """Stratified replay reservoir of real harvested mid/late-run frontier states."""

    def __init__(self, max_per_bucket: int = 64) -> None:
        cap = max(8, int(max_per_bucket))
        self.max_per_bucket = cap
        self.buckets: dict[str, deque[dict[str, Any]]] = {
            name: deque(maxlen=cap) for name in FRONTIER_BUCKETS
        }
        self._seen_hashes: dict[str, deque[str]] = {
            name: deque(maxlen=cap * 2) for name in FRONTIER_BUCKETS
        }
        self.encounter_stats: dict[str, list[int]] = {}
        self.total_recorded: int = 0
        self.total_sampled: int = 0

    def __len__(self) -> int:
        return sum(len(q) for q in self.buckets.values())

    @staticmethod
    def _fingerprint(snap: dict[str, Any]) -> str:
        deck_sig = ",".join(sorted(str(c) for c in snap.get("deck", ())))
        relic_sig = ",".join(sorted(str(r) for r in snap.get("relics", ())))
        raw = f"{snap.get('entry_kind','')}|{snap.get('act',0)}|{snap.get('boss_name','')}|{deck_sig}|{relic_sig}"
        return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]

    def add_snapshot(self, snap: dict[str, Any]) -> bool:
        """Store one validated frontier snapshot into its stratified bucket."""
        if not isinstance(snap, dict):
            return False
        kind = str(snap.get("entry_kind", "") or "")
        if kind not in self.buckets:
            return False
        deck = list(snap.get("deck") or ())
        if len(deck) < 5:
            return False
        rec = {
            "entry_kind": kind,
            "act": int(snap.get("act", 2)),
            "floor": int(snap.get("floor", 17)),
            "boss_name": str(snap.get("boss_name", "") or ""),
            "deck": deck,
            "relics": list(snap.get("relics") or ()),
            "hp": max(1, int(snap.get("hp", 40))),
            "max_hp": max(1, int(snap.get("max_hp", 80))),
            "gold": max(0, int(snap.get("gold", 0))),
            "potions": list(snap.get("potions") or ("", "", "", "", ""))[:5],
            "keys": tuple(bool(k) for k in snap.get("keys", (False, False, False)))[:3],
            "died_boss": bool(snap.get("died_boss", False)),
            "died_act3_hard": bool(snap.get("died_act3_hard", False)),
            "kill_encounter": str(snap.get("kill_encounter", "") or ""),
            "run_floor": int(snap.get("run_floor", 0)),
            "source_done": int(snap.get("source_done", 0)),
        }
        fp = self._fingerprint(rec)
        # Allow overwriting old duplicates on failure states, otherwise dedup near-identical loadouts
        if fp in self._seen_hashes[kind] and not (rec["died_boss"] or rec["died_act3_hard"]):
            return False
        self._seen_hashes[kind].append(fp)
        self.buckets[kind].append(rec)
        self.total_recorded += 1
        return True

    def _top_failing_encounters(self, k: int = 2) -> set[str]:
        ranked = []
        for name, counts in self.encounter_stats.items():
            fails, total = int(counts[0]), int(counts[1])
            if total >= 3 and fails > 0:
                ranked.append((fails / total, fails, name))
        ranked.sort(reverse=True)
        return {name for _, _, name in ranked[:k]}

    def record_batch(self, results: list[dict[str, Any]], done_games: int = 0) -> int:
        """Harvest frontier & encounter-targeted failure snapshots emitted by clean full runs."""
        added = 0
        for r in results:
            if not isinstance(r, dict) or r.get("crashed"):
                continue
            if r.get("is_act4_branch") or r.get("is_act3_entry") or r.get("is_frontier"):
                continue
            csum = r.get("combat_summary") or []
            for cb in csum:
                c_floor = int(cb.get("floor", 0))
                if c_floor >= 17 and (cb.get("is_boss") or cb.get("is_elite") or c_floor >= 34):
                    ename = str(cb.get("monsters", "") or "").strip()
                    if ename:
                        st = self.encounter_stats.setdefault(ename, [0, 0])
                        st[1] += 1
                        if not cb.get("win", True):
                            st[0] += 1

            snaps = r.get("frontier_snapshots")
            if not snaps:
                continue
            run_floor = int(r.get("floor", 0))
            last_cb = csum[-1] if csum else None
            kill_enc = (
                str(last_cb.get("monsters", "") or "").strip()
                if (isinstance(last_cb, dict) and not last_cb.get("win", True))
                else ""
            )
            for snap in snaps:
                s = dict(snap)
                act = int(s.get("act", 0))
                s["run_floor"] = run_floor
                s["source_done"] = int(done_games)
                s["kill_encounter"] = kill_enc
                if s.get("entry_kind") == "act2_boss_prep":
                    s["died_boss"] = run_floor in (33,)
                elif s.get("entry_kind") == "act3_boss_prep":
                    s["died_boss"] = run_floor in (50,)
                elif act == 3:
                    s["died_boss"] = run_floor in (50,)
                    s["died_act3_hard"] = bool(kill_enc) and 34 <= run_floor <= 50
                if self.add_snapshot(s):
                    added += 1
        return added

    def sample(self, rng: random.Random, preferred_kind: str | None = None) -> dict[str, Any] | None:
        """Sample a frontier state prioritized toward Act 3 Boss / top failing encounter failures."""
        if len(self) <= 0:
            return None
        top_fail = self._top_failing_encounters(k=2)
        if preferred_kind and self.buckets.get(preferred_kind):
            pool = list(self.buckets[preferred_kind])
        else:
            weighted_kinds: list[tuple[str, float]] = [
                ("act3_boss_prep", 0.48),
                ("act3_entry", 0.32),
                ("act2_boss_prep", 0.12),
                ("act2_entry", 0.08),
            ]
            avail = [(k, w) for k, w in weighted_kinds if len(self.buckets[k]) > 0]
            if not avail:
                return None
            total_w = sum(w for _, w in avail)
            pick_r = rng.random() * total_w
            chosen = avail[-1][0]
            acc = 0.0
            for k, w in avail:
                acc += w
                if pick_r <= acc:
                    chosen = k
                    break
            pool = list(self.buckets[chosen])
        if not pool:
            return None
        # Weight 4.0x toward fatal boss/Act3-hard failures, plus 2.0x boost on top failing encounters
        weights = []
        for item in pool:
            w = 4.0 if (item.get("died_boss") or item.get("died_act3_hard")) else 1.0
            kenc = item.get("kill_encounter") or item.get("boss_name") or ""
            if kenc and kenc in top_fail:
                w *= 2.0
            weights.append(w)
        chosen_item = rng.choices(pool, weights=weights, k=1)[0]
        self.total_sampled += 1
        return dict(chosen_item)

    def describe(self) -> str:
        counts = ", ".join(f"{k}={len(self.buckets[k])}" for k in FRONTIER_BUCKETS)
        top_f = ",".join(sorted(self._top_failing_encounters(2))) or "none"
        return f"FrontierReservoir({len(self)}: {counts} | rec={self.total_recorded} used={self.total_sampled} fail={top_f})"

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_per_bucket": int(self.max_per_bucket),
            "buckets": {k: list(q) for k, q in self.buckets.items()},
            "encounter_stats": {k: [int(v[0]), int(v[1])] for k, v in self.encounter_stats.items()},
            "total_recorded": int(self.total_recorded),
            "total_sampled": int(self.total_sampled),
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> int:
        if not isinstance(state, dict):
            return 0
        loaded = 0
        raw_b = state.get("buckets") or {}
        for k in FRONTIER_BUCKETS:
            self.buckets[k].clear()
            self._seen_hashes[k].clear()
            for item in raw_b.get(k, ()):
                if self.add_snapshot(item):
                    loaded += 1
        raw_enc = state.get("encounter_stats") or {}
        self.encounter_stats = {
            str(k): [int(v[0]), int(v[1])]
            for k, v in raw_enc.items()
            if isinstance(v, (list, tuple)) and len(v) == 2
        }
        self.total_recorded = int(state.get("total_recorded", self.total_recorded))
        self.total_sampled = int(state.get("total_sampled", self.total_sampled))
        return loaded
