"""Reservoirs for Combat Practice snapshots and Prioritized 6-Bucket Death-Backtrack Run Checkpoints."""
from __future__ import annotations

from collections import deque
import math
import threading
from typing import Any, Mapping, Sequence

import numpy as np

CANONICAL_FORK_BUCKETS: tuple[str, ...] = (
    "act1_boss_pre",
    "act2_mid",
    "act2_preboss",
    "act3_mid",
    "act3_preboss",
    "act4_entry",
)

LATE_FORK_BUCKETS: tuple[str, ...] = (
    "act3_mid",
    "act3_preboss",
    "act4_entry",
)


def parse_fork_bucket_weights(spec: str) -> dict[str, float]:
    """Parse explicit canonical fork-bucket weights `'bucket:weight,...'` into normalized probabilities."""
    text = str(spec or "").strip()
    if not text:
        return {}
    raw: dict[str, float] = {}
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid --fork-bucket-weights entry '{item}'; expected 'bucket:weight'")
        b_raw, w_raw = item.split(":", 1)
        b_name = b_raw.strip()
        if b_name not in CANONICAL_FORK_BUCKETS:
            raise ValueError(
                f"Unknown fork bucket '{b_name}' in --fork-bucket-weights; expected one of {CANONICAL_FORK_BUCKETS}"
            )
        try:
            w_val = float(w_raw.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid weight '{w_raw.strip()}' for bucket '{b_name}'") from exc
        if (not math.isfinite(w_val)) or w_val < 0.0:
            raise ValueError(f"Fork bucket '{b_name}' weight must be finite and >= 0.0, got {w_val}")
        raw[b_name] = float(raw.get(b_name, 0.0)) + w_val
    tot = float(sum(raw.values()))
    if (not math.isfinite(tot)) or tot <= 0.0:
        raise ValueError(f"--fork-bucket-weights weights must sum to > 0, got '{spec}'")
    return {k: float(v) / tot for k, v in raw.items()}


def map_run_death_to_bucket(act: int, floor: int) -> str:
    """Map a clean full-run death `(act, floor)` to one of the 6 canonical backtrack buckets."""
    a = int(act)
    fl = int(floor)
    if a <= 1:
        return "act1_boss_pre"
    if a == 2:
        return "act2_mid" if fl < 27 else "act2_preboss"
    if a == 3:
        return "act3_mid" if fl < 44 else "act3_preboss"
    return "act4_entry"


class CombatPracticeReservoir:
    """Thread-safe per-category encounter ring buffer with `[p*(1-p)]^3 + 0.005` learnability sampling."""

    def __init__(self, cap_per_cat: int = 256) -> None:
        self.cap_per_cat = max(4, int(cap_per_cat))
        self.buckets: dict[str, list[list[Any]]] = {}
        self.write_pos: dict[str, int] = {}
        self._lock = threading.RLock()

    def __len__(self) -> int:
        with self._lock:
            return sum(len(v) for v in self.buckets.values())

    def add(self, snapshot: Any) -> None:
        cat = str(getattr(snapshot, "category", "act1_normal"))
        with self._lock:
            buf = self.buckets.setdefault(cat, [])
            pos = self.write_pos.get(cat, 0)
            entry = [snapshot, 0, 0]  # [snapshot, wins, attempts]
            if len(buf) < self.cap_per_cat:
                buf.append(entry)
            else:
                buf[pos % self.cap_per_cat] = entry
            self.write_pos[cat] = (pos + 1) % self.cap_per_cat

    def sample(self, rng: np.random.Generator) -> tuple[str, int, Any]:
        with self._lock:
            cats = [c for c, v in self.buckets.items() if v]
            if not cats:
                raise RuntimeError("CombatPracticeReservoir is empty")
            cat = str(cats[int(rng.integers(0, len(cats)))])
            buf = self.buckets[cat]
            weights = np.empty(len(buf), dtype=np.float64)
            for i, (_, wins, attempts) in enumerate(buf):
                p_hat = float(wins + 1) / float(attempts + 2)
                weights[i] = (p_hat * (1.0 - p_hat)) ** 3 + 0.005
            probs = weights / float(weights.sum())
            idx = int(rng.choice(len(buf), p=probs))
            return cat, idx, buf[idx][0]

    def snapshot_buckets(self) -> dict[str, list[tuple[Any, int, int]]]:
        """Return a thread-safe shallow snapshot of all non-empty buckets for concurrent readers (Audit C2)."""
        with self._lock:
            return {
                cat: [(e[0], int(e[1]), int(e[2])) for e in buf]
                for cat, buf in self.buckets.items()
                if buf
            }

    def record_outcome(self, category: str, slot_idx: int, won: bool) -> None:
        with self._lock:
            buf = self.buckets.get(category)
            if not buf or slot_idx < 0 or slot_idx >= len(buf):
                return
            if won:
                buf[slot_idx][1] += 1
            buf[slot_idx][2] += 1


class RunCheckpointReservoir:
    """Bounded mid-run `RunSnapshot` reservoir supporting 6-bucket death-mass weighting & legacy act keys."""

    def __init__(
        self,
        cap_per_act: int = 128,
        max_age_steps: int = 60,
        *,
        min_bucket_size: int = 8,
        death_window_size: int = 500,
        min_deaths_for_weighting: int = 16,
        rare_cap: int = 32,
        rare_max_replays: int = 4,
        rare_max_age: int = 80,
        rare_window_size: int = 500,
        rare_min_samples: int = 20,
        bucket_weights: Mapping[str, float] | None = None,
    ) -> None:
        self.cap_per_act = max(4, int(cap_per_act))
        self.max_age_steps = max(1, int(max_age_steps))
        self.min_bucket_size = max(1, int(min_bucket_size))
        self.min_deaths_for_weighting = max(1, int(min_deaths_for_weighting))
        self.rare_cap = max(1, int(rare_cap))
        self.rare_max_replays = max(1, int(rare_max_replays))
        self.rare_max_age = max(1, int(rare_max_age))
        self.rare_window_size = max(1, int(rare_window_size))
        self.rare_min_samples = max(1, int(rare_min_samples))
        if bucket_weights is None:
            self.bucket_weights: dict[str, float] | None = None
        else:
            parsed_bw: dict[str, float] = {}
            for k, v in bucket_weights.items():
                b_name = str(k).strip()
                if b_name not in CANONICAL_FORK_BUCKETS:
                    raise ValueError(f"Unknown fork bucket '{b_name}' in bucket_weights")
                w_val = float(v)
                if (not math.isfinite(w_val)) or w_val < 0.0:
                    raise ValueError(f"bucket_weights['{b_name}'] must be finite and >= 0.0, got {w_val}")
                parsed_bw[b_name] = float(parsed_bw.get(b_name, 0.0)) + w_val
            bw_tot = float(sum(parsed_bw.values()))
            if (not math.isfinite(bw_tot)) or bw_tot <= 0.0:
                raise ValueError("bucket_weights must sum to > 0")
            self.bucket_weights = {k: float(v) / bw_tot for k, v in parsed_bw.items()}
        self.buckets: dict[int | str, list[list[Any]]] = {}
        self.write_pos: dict[int | str, int] = {}
        self._next_id: int = 1
        self._clean_run_window: deque[str | None] = deque(maxlen=max(1, int(death_window_size)))
        self.rare_bank: dict[int, list[Any]] = {}
        self._rare_next_uid: int = 1
        self._rare_win_windows: dict[int, deque[frozenset[int]]] = {}
        self._rare_score_hist: dict[int, deque[float]] = {}
        self._lock = threading.RLock()

    def __len__(self) -> int:
        with self._lock:
            return sum(len(v) for v in self.buckets.values()) + len(self.rare_bank)

    def add(self, run_snap: Any, cur_step: int = 0) -> None:
        raw_bucket = getattr(run_snap, "bucket", "")
        if isinstance(raw_bucket, str) and raw_bucket.strip():
            key: int | str = str(raw_bucket).strip()
        else:
            key = int(getattr(run_snap, "act", 2))
        with self._lock:
            buf = self.buckets.setdefault(key, [])
            pos = self.write_pos.get(key, 0)
            eid = self._next_id
            self._next_id += 1
            # [snapshot, cleared_or_won, attempts, added_step, monotonic_entry_id]
            entry = [run_snap, 0, 0, int(cur_step), eid]
            if len(buf) < self.cap_per_act:
                buf.append(entry)
            else:
                buf[pos % self.cap_per_act] = entry
            self.write_pos[key] = (pos + 1) % self.cap_per_act

    def record_clean_run_death(self, act: int, floor: int, is_win: bool) -> None:
        """Record a clean (`!is_fork`) full-run outcome into the bounded 500-run death-mass window."""
        with self._lock:
            if bool(is_win):
                self._clean_run_window.append(None)
            else:
                self._clean_run_window.append(map_run_death_to_bucket(act, floor))

    def death_counts(self) -> dict[str, int]:
        """Return empirical death counts across the canonical buckets in the sliding window."""
        with self._lock:
            counts: dict[str, int] = {b: 0 for b in CANONICAL_FORK_BUCKETS}
            for b in self._clean_run_window:
                if b is not None:
                    counts[b] = counts.get(b, 0) + 1
            return counts

    def _canonical_bucket_probs_locked(self, str_keys: list[str]) -> tuple[list[str], np.ndarray]:
        """Compute `(eligible_buckets, normalized_probs)` over populated canonical string buckets."""
        if self.bucket_weights is not None:
            weighted_keys = [k for k in str_keys if float(self.bucket_weights.get(k, 0.0)) > 0.0]
            eligible = [
                k
                for k in weighted_keys
                if len(self.buckets[k]) >= (1 if k in LATE_FORK_BUCKETS else self.min_bucket_size)
            ]
            if not eligible:
                eligible = weighted_keys if weighted_keys else str_keys
            bw = np.asarray([float(self.bucket_weights.get(k, 0.0)) for k in eligible], dtype=np.float64)
            bw_sum = float(bw.sum())
            if np.isfinite(bw_sum) and bw_sum > 0.0:
                return eligible, bw / bw_sum
            return eligible, np.full(len(eligible), 1.0 / float(len(eligible)), dtype=np.float64)

        eligible = [k for k in str_keys if len(self.buckets[k]) >= self.min_bucket_size]
        if not eligible:
            eligible = str_keys
        deaths = [b for b in self._clean_run_window if b is not None]
        if len(deaths) >= self.min_deaths_for_weighting:
            d_counts: dict[str, int] = {}
            for b in deaths:
                d_counts[b] = d_counts.get(b, 0) + 1
            tot_d = float(len(deaths))
            bw = np.asarray(
                [max(0.05, (float(d_counts.get(str(k), 0)) / tot_d) ** 0.75) for k in eligible],
                dtype=np.float64,
            )
            bw_sum = float(bw.sum())
            if np.isfinite(bw_sum) and bw_sum > 0.0:
                return eligible, bw / bw_sum
        return eligible, np.full(len(eligible), 1.0 / float(len(eligible)), dtype=np.float64)

    def bucket_probs(self) -> dict[int | str, float]:
        """Compute current cross-bucket selection probabilities for diagnostics & testing."""
        with self._lock:
            populated = [k for k, v in self.buckets.items() if v]
            if not populated:
                return {}
            str_keys = [k for k in populated if isinstance(k, str)]
            if not str_keys:
                p_u = 1.0 / float(len(populated))
                return {k: p_u for k in populated}
            eligible, probs = self._canonical_bucket_probs_locked(str_keys)
            return {k: float(p) for k, p in zip(eligible, probs)}

    def has_forkable(self, cur_step: int = 0) -> bool:
        """Return True when at least one main bucket or non-expired rare_win entry exists."""
        with self._lock:
            self._prune_rare_expired_locked(cur_step)
            return any(bool(v) for v in self.buckets.values()) or bool(self.rare_bank)

    def _prune_rare_expired_locked(self, cur_step: int) -> None:
        step_i = int(cur_step)
        expired = [
            uid
            for uid, entry in self.rare_bank.items()
            if (max(0, step_i - int(entry[3])) > self.rare_max_age)
            or (int(entry[4]) >= self.rare_max_replays)
        ]
        for uid in expired:
            del self.rare_bank[uid]

    def record_clean_win_candidates(
        self,
        candidates: Sequence[tuple[Any, int, frozenset[int], bool]],
        cur_step: int,
        top_frac: float = 0.20,
    ) -> int:
        """Score clean-win snapshots by item rarity and admit top-quantile entries into `rare_bank`."""
        top_f = max(0.0, min(1.0, float(top_frac)))
        admitted = 0
        with self._lock:
            self._prune_rare_expired_locked(cur_step)
            for snap, act, item_ids, all_3_keys in candidates:
                a = int(act)
                items = frozenset(int(x) for x in item_ids)
                win_deq = self._rare_win_windows.setdefault(a, deque(maxlen=self.rare_window_size))
                score_deq = self._rare_score_hist.setdefault(a, deque(maxlen=self.rare_window_size))
                w_len = len(win_deq)
                if items:
                    denom = float(w_len + 2)
                    rarity = sum(
                        -math.log(float(sum(1 for prev in win_deq if it in prev) + 1) / denom)
                        for it in items
                    ) / float(len(items))
                else:
                    rarity = 0.0
                if bool(all_3_keys):
                    rarity += 0.35

                if w_len < self.rare_min_samples:
                    admit = len(self.rare_bank) < 4
                else:
                    q_thresh = float(np.quantile(np.asarray(score_deq, dtype=np.float64), 1.0 - top_f))
                    admit = rarity >= q_thresh

                win_deq.append(items)
                score_deq.append(float(rarity))
                if not admit:
                    continue

                if len(self.rare_bank) >= self.rare_cap:
                    evict_uid = min(
                        self.rare_bank,
                        key=lambda u: (float(self.rare_bank[u][5]), -int(self.rare_bank[u][4]), u),
                    )
                    del self.rare_bank[evict_uid]
                uid = self._rare_next_uid
                self._rare_next_uid += 1
                # [snapshot, wins, attempts, added_step, replays_used, rarity, act, all_3_keys]
                self.rare_bank[uid] = [snap, 0, 0, int(cur_step), 0, float(rarity), a, bool(all_3_keys)]
                admitted += 1
        return admitted

    def sample_with_meta(
        self,
        rng: np.random.Generator,
        cur_step: int = 0,
        rare_fork_prob: float = 0.0,
    ) -> tuple[int | str, int, Any]:
        with self._lock:
            self._prune_rare_expired_locked(cur_step)
            populated = [k for k, v in self.buckets.items() if v]
            use_rare = False
            if self.rare_bank:
                if not populated:
                    use_rare = True
                elif float(rare_fork_prob) > 0.0 and float(rng.random()) < float(rare_fork_prob):
                    use_rare = True
            if use_rare:
                uids = list(self.rare_bank.keys())
                weights = np.asarray(
                    [max(0.05, float(self.rare_bank[u][5])) * (0.5 ** int(self.rare_bank[u][4])) for u in uids],
                    dtype=np.float64,
                )
                w_sum = float(weights.sum())
                if not np.isfinite(w_sum) or w_sum <= 0.0:
                    probs = np.full(len(uids), 1.0 / float(len(uids)), dtype=np.float64)
                else:
                    probs = weights / w_sum
                chosen_uid = int(uids[int(rng.choice(len(uids), p=probs))])
                entry = self.rare_bank[chosen_uid]
                entry[4] += 1
                return "rare_win", chosen_uid, entry[0]
            if not populated:
                raise RuntimeError("RunCheckpointReservoir is empty")
            str_keys = [k for k in populated if isinstance(k, str)]
            canonical_mode = len(str_keys) > 0
            if canonical_mode:
                eligible, bp = self._canonical_bucket_probs_locked(str_keys)
                bucket_key: int | str = eligible[int(rng.choice(len(eligible), p=bp))]
            else:
                bucket_key = populated[int(rng.integers(0, len(populated)))]

            buf = self.buckets[bucket_key]
            weights = np.empty(len(buf), dtype=np.float64)
            is_canon_bucket = isinstance(bucket_key, str)
            for i, (_, wins, attempts, added_step, _eid) in enumerate(buf):
                p_hat = float(wins + 1) / float(attempts + 2)
                if is_canon_bucket:
                    age = max(0, int(cur_step) - int(added_step))
                    fresh = max(0.02, math.exp(-float(min(age, 1000)) / 40.0))
                    weights[i] = (p_hat * (1.0 - p_hat) + 0.04) * fresh
                else:
                    is_fresh = (int(cur_step) <= 0) or ((int(cur_step) - int(added_step)) <= self.max_age_steps)
                    w = (p_hat * (1.0 - p_hat)) ** 2 + 0.02
                    weights[i] = w if is_fresh else (w * 0.05)
            w_sum = float(weights.sum())
            if not np.isfinite(w_sum) or w_sum <= 0.0:
                probs = np.full(len(buf), 1.0 / float(len(buf)), dtype=np.float64)
            else:
                probs = weights / w_sum
            idx = int(rng.choice(len(buf), p=probs))
            return bucket_key, int(buf[idx][4]), buf[idx][0]

    def sample(self, rng: np.random.Generator, cur_step: int = 0, rare_fork_prob: float = 0.0) -> Any:
        _, _, snap = self.sample_with_meta(rng, cur_step=cur_step, rare_fork_prob=rare_fork_prob)
        return snap

    def record_outcome(self, bucket: int | str, entry_id: int, succeeded: bool) -> None:
        if bucket == "rare_win":
            uid = int(entry_id)
            if uid <= 0:
                return
            with self._lock:
                entry = self.rare_bank.get(uid)
                if entry is None:
                    return
                if succeeded:
                    entry[1] += 1
                entry[2] += 1
            return
        key: int | str = bucket if isinstance(bucket, str) else int(bucket)
        eid = int(entry_id)
        if eid <= 0:
            return
        with self._lock:
            buf = self.buckets.get(key)
            if not buf:
                return
            for entry in buf:
                if entry[4] == eid:
                    if succeeded:
                        entry[1] += 1
                    entry[2] += 1
                    return
