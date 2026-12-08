#!/usr/bin/env python3
"""SlayNext Epoch 6 Co-Evolution Training Monitor & Live Dashboard.

Supports Epoch 6 structured telemetry (`*.events.jsonl`, `run_config.json`,
`TRAINING_ACTIVE.lock`, `best_macro.pt`/`latest_macro.pt`/`pure_best_macro.pt`,
Playout NNUE, Deck-CF, Gate-2 Sealed/Confirm Jury, Top-3 SWA, Watchdog, and
Plateau Escape) as well as legacy Epoch 2-5 text logs.

Usage:
  .venv\\Scripts\\python.exe tools/train_status.py              # Snapshot + menu
  .venv\\Scripts\\python.exe tools/train_status.py --once       # One-shot snapshot
  .venv\\Scripts\\python.exe tools/train_status.py --watch      # Live 3s terminal view
  .venv\\Scripts\\python.exe tools/train_status.py --web        # Browser dashboard (:8088)
  .venv\\Scripts\\python.exe tools/train_status.py --list       # List detected runs
  .venv\\Scripts\\python.exe tools/train_status.py --json       # Machine JSON output
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import http.server
import json
import os
import re
import socketserver
import statistics
import sys
import threading
import time
import unicodedata
import webbrowser
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

if os.name == "nt":
    try:
        os.system("")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
TARGET_FLOOR = 48.0
TARGET_ACT3_PCT = 65.0

_CKPT_CACHE: dict[Path, tuple[int, int, dict[str, Any]]] = {}
_JSON_CACHE: dict[Path, tuple[int, int, dict[str, Any]]] = {}


def clear_terminal() -> None:
    """Clear terminal cleanly across Windows and POSIX terminals."""
    if os.name == "nt":
        os.system("cls")
    else:
        sys.stdout.write("\033[H\033[2J\033[3J")
        sys.stdout.flush()


def _is_pid_alive(pid: int | None) -> bool:
    """Return True if an OS process with the given PID is currently running."""
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            handle = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                ok = k32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                return bool(ok and exit_code.value == 259)  # STILL_ACTIVE
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


def _read_lock_info(lock_path: Path | None) -> dict[str, Any]:
    """Parse TRAINING_ACTIVE.lock and check whether the recorded PID is alive."""
    info: dict[str, Any] = {
        "exists": False,
        "pid": None,
        "started_str": "",
        "started_ts": None,
        "pid_alive": False,
    }
    if not lock_path or not lock_path.exists():
        return info
    info["exists"] = True
    try:
        raw = lock_path.read_text(encoding="utf-8", errors="replace")
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("pid="):
                info["pid"] = int(line.split("=", 1)[1].strip())
            elif line.startswith("started="):
                s = line.split("=", 1)[1].strip()
                info["started_str"] = s
                try:
                    info["started_ts"] = dt.datetime.fromisoformat(s).timestamp()
                except Exception:
                    pass
    except Exception:
        pass
    info["pid_alive"] = _is_pid_alive(info["pid"])
    return info


def _load_json_cached(path: Path | None) -> dict[str, Any]:
    """Load a small JSON file cached by (mtime_ns, size)."""
    if not path or not path.exists():
        return {}
    try:
        st = path.stat()
        sig = (int(st.st_mtime_ns), int(st.st_size))
        cached = _JSON_CACHE.get(path)
        if cached and cached[0] == sig[0] and cached[1] == sig[1]:
            return cached[2]
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, dict):
            _JSON_CACHE[path] = (sig[0], sig[1], data)
            return data
    except Exception:
        cached = _JSON_CACHE.get(path)
        if cached:
            return cached[2]
    return {}


def _load_ckpt_summary_cached(path: Path | None) -> dict[str, Any]:
    """Load lightweight scalar metadata from a .pt checkpoint, cached by mtime+size."""
    if not path or not path.exists():
        return {}
    try:
        st = path.stat()
        sig = (int(st.st_mtime_ns), int(st.st_size))
        cached = _CKPT_CACHE.get(path)
        if cached and cached[0] == sig[0] and cached[1] == sig[1]:
            return cached[2]
        import torch

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            return {}
        summary = {
            "path": str(path),
            "mtime": st.st_mtime,
            "mtime_str": dt.datetime.fromtimestamp(st.st_mtime).strftime("%m-%d %H:%M:%S"),
            "done": int(ckpt.get("done", 0) or 0),
            "has_lifetime": "lifetime_games" in ckpt,
            "lifetime": int(ckpt.get("lifetime_games", ckpt.get("done", 0)) or 0),
            "parent": str(ckpt.get("parent_checkpoint", "") or ""),
            "best_floor": round(float(ckpt.get("best_floor", 0.0) or 0.0), 2),
            "best_score": round(float(ckpt.get("best_score", 0.0) or 0.0), 2),
            "best_fixed": round(float(ckpt.get("best_fixed", 0.0) or 0.0), 2),
            "best_sealed_floor": round(
                float(ckpt.get("best_sealed_floor", ckpt.get("best_floor", 0.0)) or 0.0), 2
            ),
            "best_sealed_win_pct": round(
                float(ckpt.get("best_sealed_win_rate", 0.0) or 0.0) * 100.0, 1
            ),
            "best_confirm_floor": round(float(ckpt.get("best_confirm_floor", 0.0) or 0.0), 2),
            "epoch": str(ckpt.get("sim_version", "") or ""),
            "eval_search_prior": str(ckpt.get("eval_search_prior", "") or ""),
            "scaffold_keys": ckpt.get("current_scaffold_keys"),
            "ema_act1": round(float(ckpt.get("ema_act1_rate", 0.0) or 0.0) * 100.0, 1),
            "ema_act2": round(float(ckpt.get("ema_act2_rate", 0.0) or 0.0) * 100.0, 1),
            "ema_act3": round(float(ckpt.get("ema_act3_rate", 0.0) or 0.0) * 100.0, 1),
        }
        _CKPT_CACHE[path] = (sig[0], sig[1], summary)
        return summary
    except Exception:
        cached = _CKPT_CACHE.get(path)
        if cached:
            return cached[2]
        return {}


def _resolve_repo_path(raw: str | Path | None, root: Path) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p
    return (root / p).resolve()


def _infer_run_targets(
    log_path: str | Path | None = None,
    ckpt_dir: str | Path | None = None,
    events_path: str | Path | None = None,
    root: Path = ROOT,
) -> dict[str, Path | None]:
    """Discover or correlate ckpt_dir, log_path, events_path, run_config, and lock."""
    ck_p = _resolve_repo_path(ckpt_dir, root) if ckpt_dir else None
    lg_p = _resolve_repo_path(log_path, root) if log_path else None
    ev_p = _resolve_repo_path(events_path, root) if events_path else None

    if ck_p is None and lg_p is None and ev_p is None:
        runs = discover_training_runs(root=root, limit=1)
        if runs:
            top = runs[0]
            ck_p = Path(top["ckpt_dir"]) if top.get("ckpt_dir") else None
            lg_p = Path(top["log_path"]) if top.get("log_path") else None
            ev_p = Path(top["events_path"]) if top.get("events_path") else None

    # Correlate missing paths from what we have
    if ck_p is None and lg_p is not None:
        stem_dir = lg_p.with_suffix("")
        if stem_dir.is_dir():
            ck_p = stem_dir
        elif lg_p.exists():
            try:
                head = lg_p.read_text(encoding="utf-8", errors="ignore")[:4000]
                m = re.search(r"\[CO-TRAIN\] Using checkpoint directory override:\s*(.+)", head)
                if m:
                    cand = _resolve_repo_path(m.group(1).strip(), root)
                    if cand and cand.is_dir():
                        ck_p = cand
                if ck_p is None:
                    m_ev = re.search(r"\[EVENTS\] structured telemetry ->\s*(.+)", head)
                    if m_ev:
                        ev_cand = _resolve_repo_path(m_ev.group(1).strip(), root)
                        if ev_cand:
                            ev_p = ev_p or ev_cand
                            stem = Path(str(ev_cand).removesuffix(".events.jsonl"))
                            if stem.is_dir():
                                ck_p = stem
            except Exception:
                pass

    if ck_p is None and ev_p is not None:
        stem = Path(str(ev_p).removesuffix(".events.jsonl"))
        if stem.is_dir():
            ck_p = stem

    cfg = _load_json_cached(ck_p / "run_config.json") if ck_p else {}

    if lg_p is None and ck_p is not None:
        for cand in (
            _resolve_repo_path(cfg.get("log_file"), root) if cfg.get("log_file") else None,
            ck_p.with_suffix(".log"),
            ck_p / "train.log",
        ):
            if cand and cand.exists():
                lg_p = cand
                break

    if ev_p is None and ck_p is not None:
        for cand in (
            _resolve_repo_path(cfg.get("events_file"), root) if cfg.get("events_file") else None,
            ck_p.with_suffix(".events.jsonl"),
            ck_p / "events.jsonl",
        ):
            if cand and cand.exists():
                ev_p = cand
                break

    if ev_p is None and lg_p is not None:
        cand = lg_p.with_suffix(".events.jsonl")
        if cand.exists():
            ev_p = cand

    return {
        "ckpt_dir": ck_p,
        "log_path": lg_p,
        "events_path": ev_p,
        "run_config": (ck_p / "run_config.json") if (ck_p and (ck_p / "run_config.json").exists()) else None,
        "lock_path": (ck_p / "TRAINING_ACTIVE.lock") if (ck_p and (ck_p / "TRAINING_ACTIVE.lock").exists()) else None,
    }


def discover_training_runs(root: Path = ROOT, limit: int = 12) -> list[dict[str, Any]]:
    """Discover training runs across checkpoints/, logs/, and fallback task logs."""
    candidates: dict[str, dict[str, Any]] = {}

    def _touch(key: str, **updates: Any) -> dict[str, Any]:
        rec = candidates.setdefault(
            key,
            {
                "name": None,
                "ckpt_dir": None,
                "log_path": None,
                "events_path": None,
                "pid_alive": False,
                "mtime": 0.0,
            },
        )
        for k, v in updates.items():
            if v is not None:
                if k == "mtime":
                    rec["mtime"] = max(float(rec["mtime"]), float(v))
                elif k == "pid_alive":
                    rec["pid_alive"] = bool(rec["pid_alive"] or v)
                elif rec.get(k) is None:
                    rec[k] = v
        if rec.get("name") is None:
            rec["name"] = Path(key).name
        return rec

    ckpt_root = root / "checkpoints"
    if ckpt_root.exists():
        for d in ckpt_root.iterdir():
            if not d.is_dir():
                continue
            key = str(d.resolve())
            lock_info = _read_lock_info(d / "TRAINING_ACTIVE.lock")
            files = [d / f for f in ("run_config.json", "latest_macro.pt", "best_macro.pt", "TRAINING_ACTIVE.lock") if (d / f).exists()]
            sibling_log = d.with_suffix(".log")
            sibling_ev = d.with_suffix(".events.jsonl")
            if sibling_log.exists():
                files.append(sibling_log)
            if sibling_ev.exists():
                files.append(sibling_ev)
            if not files:
                continue
            max_m = max(f.stat().st_mtime for f in files)
            _touch(
                key,
                name=d.name,
                ckpt_dir=str(d.resolve()),
                log_path=str(sibling_log.resolve()) if sibling_log.exists() else None,
                events_path=str(sibling_ev.resolve()) if sibling_ev.exists() else None,
                pid_alive=lock_info["pid_alive"],
                pid=lock_info["pid"],
                mtime=max_m,
            )

        for ev in ckpt_root.glob("*.events.jsonl"):
            stem_dir = ev.parent / ev.name[: -len(".events.jsonl")]
            key = str(stem_dir.resolve()) if stem_dir.is_dir() else str(ev.resolve())
            _touch(key, name=stem_dir.name, events_path=str(ev.resolve()), mtime=ev.stat().st_mtime)

        for lg in ckpt_root.glob("*.log"):
            stem_dir = lg.with_suffix("")
            key = str(stem_dir.resolve()) if stem_dir.is_dir() else str(lg.resolve())
            _touch(key, name=lg.stem, log_path=str(lg.resolve()), mtime=lg.stat().st_mtime)

    log_dir = root / "logs"
    if log_dir.exists():
        for lg in log_dir.glob("*.log"):
            try:
                if lg.stat().st_size < 50:
                    continue
                if not (lg.name.startswith("coevolution_") or lg.name.startswith("train_")):
                    hdr = lg.read_text(encoding="utf-8", errors="ignore")[:500]
                    if "[CO-TRAIN]" not in hdr and "[STEP" not in hdr:
                        continue
                _touch(str(lg.resolve()), name=lg.stem, log_path=str(lg.resolve()), mtime=lg.stat().st_mtime)
            except Exception:
                pass

    out = list(candidates.values())
    if not out:
        task_dir = Path.home() / ".gemini" / "antigravity" / "brain"
        if task_dir.exists():
            for p in task_dir.glob("**/*.log"):
                try:
                    if p.stat().st_size > 1000:
                        hdr = p.read_text(encoding="utf-8", errors="ignore")[:400]
                        if "train_coevolution" in hdr or "[CO-TRAIN]" in hdr:
                            out.append({
                                "name": p.stem,
                                "ckpt_dir": None,
                                "log_path": str(p.resolve()),
                                "events_path": None,
                                "pid_alive": False,
                                "mtime": p.stat().st_mtime,
                            })
                except Exception:
                    pass

    out.sort(key=lambda r: (1 if r.get("pid_alive") else 0, float(r.get("mtime", 0.0))), reverse=True)
    return out[:limit]


def _parse_events_jsonl(events_path: Path | None) -> dict[str, Any]:
    """Parse structured telemetry lines from *.events.jsonl safely."""
    parsed: dict[str, Any] = {
        "steps": [],
        "latest_battle": {},
        "latest_reward": {},
        "latest_run_batch": {},
        "latest_run_cum": {},
        "rollbacks": [],
        "last_t": None,
    }
    if not events_path or not events_path.exists():
        return parsed

    try:
        with open(events_path, "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                s = raw.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    # Ignore half-flushed trailing JSON line while trainer writes
                    continue
                kind = obj.get("kind")
                if "t" in obj:
                    parsed["last_t"] = float(obj["t"])
                if kind == "step":
                    parsed["steps"].append(obj)
                elif kind == "battle":
                    parsed["latest_battle"] = obj
                elif kind == "reward":
                    parsed["latest_reward"] = obj
                elif kind == "run_batch":
                    parsed["latest_run_batch"] = obj
                elif kind == "run_cum":
                    parsed["latest_run_cum"] = obj
                elif kind == "watchdog_rollback":
                    parsed["rollbacks"].append(obj)
    except Exception:
        pass
    return parsed


def _parse_funnel_segment(seg: str) -> dict[str, Any]:
    """Extract floor, sample count n, and Act1-Heart funnel metrics from an Eval segment."""
    out: dict[str, Any] = {
        "n": 30,
        "floor": 0.0,
        "a1_clr_pct": 0.0,
        "a2_clr_pct": 0.0,
        "a3_clr_pct": 0.0,
        "a4_rch_pct": 0.0,
        "heart_rch_pct": 0.0,
        "heart_win_pct": 0.0,
        "a1_cnt": 0,
        "a2_cnt": 0,
        "a3_cnt": 0,
        "a4_cnt": 0,
        "heart_rch_cnt": 0,
        "heart_win_cnt": 0,
    }
    head_m = re.search(r"^\s*(?:\((\d+)\))?:\s*([\d\.]+)", seg)
    if head_m:
        if head_m.group(1):
            out["n"] = int(head_m.group(1))
        out["floor"] = float(head_m.group(2))

    n = max(1, out["n"])
    metric_map = (
        ("a1_clr_pct", "a1_cnt", r"A1_clr=([\d\.]+)%"),
        ("a2_clr_pct", "a2_cnt", r"A2_clr=([\d\.]+)%"),
        ("a3_clr_pct", "a3_cnt", r"A3_(?:clr|rch)=([\d\.]+)%"),
        ("a4_rch_pct", "a4_cnt", r"A4_rch=([\d\.]+)%"),
        ("heart_rch_pct", "heart_rch_cnt", r"Heart_rch=([\d\.]+)%"),
        ("heart_win_pct", "heart_win_cnt", r"(?:Heart_win|Win)=([\d\.]+)%"),
    )
    for pct_k, cnt_k, pat in metric_map:
        m = re.search(pat, seg)
        if m:
            pct = float(m.group(1))
            out[pct_k] = round(pct, 1)
            out[cnt_k] = int(round(pct * n / 100.0))

    # Legacy fallback: [A1: 20/30 clear, A2: 10/30 clear, A3: 5/30 reach, Win: 3/30]
    if "Heart_win=" not in seg and "Win:" in seg:
        old_win = re.search(r"Win:\s*(\d+)/(\d+)", seg)
        if old_win:
            w, tot = int(old_win.group(1)), max(1, int(old_win.group(2)))
            out["n"] = tot
            out["heart_win_cnt"] = w
            out["heart_win_pct"] = round(100.0 * w / tot, 1)
        for cnt_k, pat in (
            ("a1_cnt", r"A1:.*?(\d+)/\d+\s*clear"),
            ("a2_cnt", r"A2:.*?(\d+)/\d+\s*clear"),
            ("a3_cnt", r"A3:\s*(\d+)/\d+\s*reach"),
        ):
            om = re.search(pat, seg)
            if om:
                c_val = int(om.group(1))
                out[cnt_k] = c_val
                out[cnt_k.replace("_cnt", "_clr_pct")] = round(100.0 * c_val / max(1, out["n"]), 1)
    return out


def _split_eval_segments(body: str) -> tuple[str, str]:
    """Split an Eval summary body into (pure_segment, search_segment)."""
    for marker in ("Dynamic Search", "Fixed Search Caliber"):
        idx = body.find(marker)
        if idx >= 0:
            pure_part = body[:idx]
            search_part = body[idx + len(marker) :]
            for stop in ("| Camp:", "| Camp6:"):
                if stop in search_part:
                    search_part = search_part.split(stop, 1)[0]
            return pure_part, search_part
    return body, ""


def _parse_eval_line(line: str, pending: dict[str, Any]) -> dict[str, Any] | None:
    """Parse an `[STEP/TOTAL] Eval -> ...` line and attach any preceding Gate-2/SWA details."""
    eval_header = re.search(r"\[(\d+)/(\d+)\]\s*Eval\s*->\s*(.*)", line)
    if not eval_header:
        return None
    step = int(eval_header.group(1))
    body = eval_header.group(3)

    pure_seg, search_seg = _split_eval_segments(body)
    pure_prefix = re.search(r"(?:Fixed|Rolling)\s+Pure", pure_seg)
    pure_tail = pure_seg[pure_prefix.end() :] if pure_prefix else pure_seg
    pure_info = _parse_funnel_segment(pure_tail)

    search_info = _parse_funnel_segment(search_seg) if search_seg else {}

    joint_m = re.search(r"Joint:\s*([\d\.]+)", body)
    camp_m = re.search(r"Camp:\s*(.*?)(?:\s*\|\s*Camp6:|\s*\|\s*\d+s|$)", body)
    camp6_m = re.search(r"Camp6:\s*(.*?)(?:\s*\|\s*\d+s|$)", body)
    elapsed_m = re.search(r"\|\s*(\d+)s(?:\s|\*|$)", body)

    is_champ = ("NEW CHAMPION" in line) or line.rstrip().endswith("★") or ("[CHAMPION]" in line)
    caliber = pending.get("caliber") or {}
    gate2 = pending.get("gate2") or {}
    confirm = pending.get("confirm") or {}
    swa = pending.get("swa") or {}

    return {
        "step": step,
        "pure_floor": pure_info.get("floor", 0.0),
        "pure_win": pure_info.get("heart_win_cnt", 0),
        "pure_win_pct": pure_info.get("heart_win_pct", 0.0),
        "pure_a1_clr_pct": pure_info.get("a1_clr_pct", 0.0),
        "pure_a2_clr_pct": pure_info.get("a2_clr_pct", 0.0),
        "pure_a3_clr_pct": pure_info.get("a3_clr_pct", 0.0),
        "search_floor": search_info.get("floor", 0.0),
        "search_n": search_info.get("n", 30),
        "search_win_cnt": search_info.get("heart_win_cnt", 0),
        "search_win_pct": search_info.get("heart_win_pct", 0.0),
        "search_a1_clear": search_info.get("a1_cnt", 0),
        "search_a2_clear": search_info.get("a2_cnt", 0),
        "search_a3_reach": search_info.get("a3_cnt", 0),
        "search_a4_reach": search_info.get("a4_cnt", 0),
        "search_heart_reach": search_info.get("heart_rch_cnt", 0),
        "search_a1_clr_pct": search_info.get("a1_clr_pct", 0.0),
        "search_a2_clr_pct": search_info.get("a2_clr_pct", 0.0),
        "search_a3_clr_pct": search_info.get("a3_clr_pct", 0.0),
        "search_a4_rch_pct": search_info.get("a4_rch_pct", 0.0),
        "search_heart_rch_pct": search_info.get("heart_rch_pct", 0.0),
        "joint_floor": float(joint_m.group(1)) if joint_m else 0.0,
        "is_champ": is_champ,
        "camp_str": camp_m.group(1).strip() if camp_m else "",
        "camp6_str": camp6_m.group(1).strip() if camp6_m else "",
        "eval_elapsed_sec": int(elapsed_m.group(1)) if elapsed_m else None,
        "caliber_floor": caliber.get("this", 0.0),
        "caliber_best": caliber.get("best_score", 0.0),
        "sealed_best": caliber.get("sealed_best", 0.0),
        "gate2_verdict": gate2.get("verdict", ""),
        "gate2_diff": gate2.get("diff"),
        "gate2_bound": gate2.get("bound"),
        "confirm_note": confirm.get("note", ""),
        "confirm_kind": confirm.get("kind", ""),
        "swa_note": swa.get("note", ""),
    }


def _parse_log_file(log_path: Path | None, tail_lines: int = 8) -> dict[str, Any]:
    """Parse milestone evaluations, NextGen trackers, legacy steps, and recent tail from log."""
    res: dict[str, Any] = {
        "is_completed": False,
        "start_step": None,
        "workers": None,
        "mcts_sims": None,
        "total_games": None,
        "sim_version": None,
        "device": None,
        "load_macro_note": "",
        "ckpt_override": "",
        "campfire_profile": {},
        "eval_history": [],
        "pending_eval": {},
        "legacy_steps": [],
        "playout": {"updates": 0, "accepted": 0, "latest": {}},
        "deck_cf": {"updates": 0, "buf": 0, "latest": {}},
        "watchdog": {"drift_count": 0, "last_drift": "", "rollbacks": []},
        "plateau": {"cycles": 0, "last": ""},
        "recent_lines": [],
    }
    if not log_path or not log_path.exists():
        return res

    pending: dict[str, Any] = {}
    recent: list[str] = []
    camp_last_hp = ""
    camp_last_six = ""

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if line:
                recent.append(line)
                if len(recent) > max(tail_lines, 16):
                    recent.pop(0)

            if "[DONE] Co-evolution training finished!" in line:
                res["is_completed"] = True

            if "[CO-TRAIN]" in line:
                m_dev = re.search(r"Device=(\w+)\s+workers=(\d+)\s+mcts_sims=(\d+)\s+SIM_VERSION=([^\s]+)", line)
                if m_dev:
                    res["device"] = m_dev.group(1)
                    res["workers"] = int(m_dev.group(2))
                    res["mcts_sims"] = int(m_dev.group(3))
                    res["sim_version"] = m_dev.group(4)
                m_games = re.search(r"for\s+(\d+)\s+games\s+\(from\s+(\d+)\)", line)
                if m_games:
                    res["total_games"] = int(m_games.group(1))
                    res["start_step"] = int(m_games.group(2))
                m_old_g = re.search(r"co-training pipeline for (\d+) games", line)
                if m_old_g:
                    res["total_games"] = int(m_old_g.group(1))
                m_ck = re.search(r"Using checkpoint directory override:\s*(.+)", line)
                if m_ck:
                    res["ckpt_override"] = m_ck.group(1).strip()

            if line.startswith("[LOAD] Macro:"):
                res["load_macro_note"] = line.replace("[LOAD] Macro:", "").strip()

            if line.startswith("[INITIAL PROFILE]"):
                res["campfire_profile"] = {
                    "hps": line.replace("[INITIAL PROFILE]", "").strip(),
                    "six_options": "Rest / Smith / Recall / Lift / Toke / Dig active",
                }

            # Next-Gen component telemetry
            if line.startswith("[PLAYOUT]"):
                res["playout"]["updates"] += 1
                m_p = re.search(
                    r"accepted=(True|False)\s+v=(\d+)\s+val_ce=([\d\.]+)->([\d\.]+)\s+acc=([\d\.]+)%\s+boss_ce=([\d\.]+)->([\d\.]+)(?:\s+nnue=(\w+))?\s+n=(\d+)",
                    line,
                )
                if m_p:
                    acc_flag = m_p.group(1) == "True"
                    if acc_flag:
                        res["playout"]["accepted"] += 1
                    res["playout"]["latest"] = {
                        "accepted": acc_flag,
                        "version": int(m_p.group(2)),
                        "val_ce_before": float(m_p.group(3)),
                        "val_ce_after": float(m_p.group(4)),
                        "acc_pct": float(m_p.group(5)),
                        "boss_ce_after": float(m_p.group(7)),
                        "nnue": m_p.group(8) or "off",
                        "n": int(m_p.group(9)),
                    }

            if line.startswith("[DECK-CF]"):
                res["deck_cf"]["updates"] += 1
                m_cf = re.search(r"eval=(\d+)\s+added=(\d+)\s+buf=(\d+)\s+\(([\d\.]+)s\)", line)
                if m_cf:
                    buf_sz = int(m_cf.group(3))
                    res["deck_cf"]["buf"] = buf_sz
                    res["deck_cf"]["latest"] = {
                        "eval": int(m_cf.group(1)),
                        "added": int(m_cf.group(2)),
                        "buf": buf_sz,
                        "secs": float(m_cf.group(4)),
                    }

            if line.startswith("[WATCHDOG][DRIFT]"):
                res["watchdog"]["drift_count"] += 1
                res["watchdog"]["last_drift"] = line.replace("[WATCHDOG][DRIFT]", "").strip()

            if line.startswith("[WATCHDOG][ROLLBACK]"):
                res["watchdog"]["rollbacks"].append(line.replace("[WATCHDOG][ROLLBACK]", "").strip())

            if line.startswith("[PLATEAU-ESCAPE]"):
                m_pl = re.search(r"cycle=(\d+)", line)
                if m_pl:
                    res["plateau"]["cycles"] = int(m_pl.group(1))
                else:
                    res["plateau"]["cycles"] += 1
                res["plateau"]["last"] = line.replace("[PLATEAU-ESCAPE]", "").strip()

            # Eval block accumulators (printed immediately before `[step/total] Eval ->`)
            if line.startswith("[GATE 2 PAIRED]"):
                m_g2 = re.search(r"mean diff\s*([\+\-\d\.]+)\s*floors,\s*SE\s*([\d\.]+)\s*->\s*lower 95% bound\s*([\+\-\d\.]+).*?->\s*(\w+)", line)
                if m_g2:
                    pending["gate2"] = {
                        "diff": float(m_g2.group(1)),
                        "se": float(m_g2.group(2)),
                        "bound": float(m_g2.group(3)),
                        "verdict": m_g2.group(4),
                    }
                else:
                    pending["gate2"] = {"verdict": line.split("->")[-1].strip()}

            elif line.startswith("[SWA]"):
                pending["swa"] = {"note": line.replace("[SWA]", "").strip()}

            elif line.startswith("[GATE 2 CONFIRM"):
                m_gc = re.search(r"\[GATE 2 CONFIRM \(([^)]+)\)\]\s*(.*)", line)
                if m_gc:
                    pending["confirm"] = {"kind": m_gc.group(1), "note": m_gc.group(2).strip()}

            elif line.startswith("[EVAL-CALIBER]"):
                m_ec = re.search(r"this=([\d\.]+)\s+best_score=([\d\.]+).*?sealed_best=([\d\.]+)", line)
                if m_ec:
                    pending["caliber"] = {
                        "this": float(m_ec.group(1)),
                        "best_score": float(m_ec.group(2)),
                        "sealed_best": float(m_ec.group(3)),
                    }
                else:
                    old_ec = re.search(r"this eval\s*=\s*([\d\.]+)", line)
                    if old_ec:
                        pending["caliber"] = {"this": float(old_ec.group(1)), "best_score": 0.0, "sealed_best": 0.0}

            ev = _parse_eval_line(line, pending)
            if ev is not None:
                res["eval_history"].append(ev)
                if ev["camp_str"]:
                    camp_last_hp = ev["camp_str"]
                if ev["camp6_str"]:
                    camp_last_six = ev["camp6_str"]
                pending = {}
                continue

            if line.startswith("[STEP "):
                m_st = re.search(r"\[STEP\s+(\d+)/(\d+)\]", line)
                if m_st:
                    std_m = re.search(r"Standard Floor:\s*([\d\.]+)", line)
                    cl_m = re.search(r"Combat loss:\s*([\-\d\.]+)", line)
                    ml_m = re.search(r"Macro loss:\s*([\-\d\.]+)", line)
                    buf_m = re.search(r"buf:\s*(\d+)", line)
                    tmp_m = re.search(r"Temp:\s*([\d\.]+)", line)
                    blr_m = re.search(r"bLR:\s*([^\s|]+)", line)
                    gph_m = re.search(r"(\d+)\s*g/h", line)
                    ema_m = re.search(r"Act EMA:\s*\[([\d\.]+)%,\s*([\d\.]+)%,\s*([\d\.]+)%\]", line)
                    entry = {
                        "done": int(m_st.group(1)),
                        "total": int(m_st.group(2)),
                        "floor": float(std_m.group(1)) if std_m else 0.0,
                        "combat_loss": float(cl_m.group(1)) if cl_m else 0.0,
                        "macro_loss": float(ml_m.group(1)) if ml_m else 0.0,
                        "buffer": int(buf_m.group(1)) if buf_m else 0,
                        "temp": float(tmp_m.group(1)) if tmp_m else 0.0,
                        "b_lr": blr_m.group(1) if blr_m else "--",
                        "gph": float(gph_m.group(1)) if gph_m else 0.0,
                        "act1": float(ema_m.group(1)) if ema_m else None,
                        "act2": float(ema_m.group(2)) if ema_m else None,
                        "act3": float(ema_m.group(3)) if ema_m else None,
                    }
                    res["legacy_steps"].append(entry)

    if camp_last_hp:
        res["campfire_profile"] = {
            "hps": camp_last_hp,
            "six_options": camp_last_six or "Rest / Smith / Recall / Lift / Toke / Dig active",
        }
    res["pending_eval"] = pending
    res["recent_lines"] = recent[-tail_lines:]
    return res


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    if h > 0:
        return f"{h}h {m:02d}m"
    return f"{m}m {s:02d}s"


def _compute_speed_metrics(
    *,
    steps: list[dict[str, Any]],
    start_step: int,
    current_step: int,
    total_games: int,
    wall_elapsed_sec: float,
    is_completed: bool,
    last_mtime: float | None,
) -> dict[str, Any]:
    """Compute both wall-clock ETA (including eval pauses) and rolling train-only speed."""
    session_games = max(0, current_step - start_step)
    wall_gph = (session_games / (wall_elapsed_sec / 3600.0)) if (wall_elapsed_sec > 30 and session_games > 0) else 0.0

    # Train-only speed from batch durations (excludes multi-minute Gate-2 pauses)
    train_gph = 0.0
    if len(steps) >= 2:
        recent_batches = []
        tail = steps[-31:]
        for i in range(1, len(tail)):
            dg = int(tail[i].get("done", 0)) - int(tail[i - 1].get("done", 0))
            b_sec = float(tail[i].get("batch", 0.0) or 0.0)
            if dg > 0 and b_sec > 0.1:
                recent_batches.append((dg / b_sec) * 3600.0)
        if recent_batches:
            train_gph = float(statistics.median(recent_batches))

    trainer_gph = float(steps[-1].get("gph", 0.0) or 0.0) if steps else 0.0
    if wall_gph <= 0.0:
        wall_gph = trainer_gph or train_gph
    if train_gph <= 0.0:
        train_gph = trainer_gph or wall_gph

    eff_gph = wall_gph if (wall_elapsed_sec >= 900 and wall_gph > 1.0) else (trainer_gph or train_gph or wall_gph)
    eff_gpm = eff_gph / 60.0

    if is_completed:
        eta_sec = 0
        eta_str = "已完成 (Finished)"
        finish_str = dt.datetime.fromtimestamp(last_mtime).strftime("%Y-%m-%d %H:%M:%S") if last_mtime else "--"
    elif eff_gph > 1.0:
        rem = max(0, total_games - current_step)
        eta_sec = int(round((rem / eff_gph) * 3600.0))
        eta_str = _format_duration(eta_sec)
        finish_str = (dt.datetime.now() + dt.timedelta(seconds=eta_sec)).strftime("%m-%d %H:%M")
    else:
        eta_sec = 0
        eta_str = "计算中..."
        finish_str = "--"

    return {
        "wall_gph": round(wall_gph, 0),
        "train_gph": round(train_gph, 0),
        "trainer_gph": round(trainer_gph, 0),
        "speed_gpm": round(eff_gpm, 1),
        "speed_gph": round(eff_gph, 0),
        "eta_sec": eta_sec,
        "eta_str": eta_str,
        "finish_time_str": finish_str,
    }


def _determine_run_status(
    *,
    is_completed: bool,
    lock_info: dict[str, Any],
    last_mtime: float | None,
    current_step: int,
    eval_every: int,
    eval_history: list[dict[str, Any]],
) -> tuple[str, str, int]:
    """Return (status_code, human_label, stale_sec)."""
    now = time.time()
    stale_sec = int(max(0.0, now - last_mtime)) if last_mtime else 0
    if is_completed:
        return "completed", "COMPLETED (100%)", stale_sec

    pid_alive = bool(lock_info.get("pid_alive"))
    last_eval_step = eval_history[-1]["step"] if eval_history else -1
    at_eval_boundary = (
        eval_every > 0
        and current_step > 0
        and (current_step % eval_every == 0)
        and (current_step > last_eval_step)
    )
    if pid_alive:
        if at_eval_boundary or stale_sec > 90:
            return "evaluating", f"EVALUATING (Gate/Sealed in progress, { _format_duration(stale_sec) })", stale_sec
        return "running", "RUNNING", stale_sec

    if last_mtime and stale_sec < 240:
        return "running", "RUNNING", stale_sec
    return "paused", f"STOPPED / PAUSED (last update {_format_duration(stale_sec)} ago)", stale_sec


def parse_training_state(
    log_path: str | None = None,
    *,
    ckpt_dir: str | None = None,
    events_path: str | None = None,
    tail_lines: int = 8,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Build complete Epoch-6 + legacy compatible monitoring state dictionary."""
    targets = _infer_run_targets(log_path=log_path, ckpt_dir=ckpt_dir, events_path=events_path, root=root)
    ck_p = targets["ckpt_dir"]
    lg_p = targets["log_path"]
    ev_p = targets["events_path"]
    cfg = _load_json_cached(targets["run_config"])
    lock_info = _read_lock_info(targets["lock_path"])
    ev_data = _parse_events_jsonl(ev_p)
    lg_data = _parse_log_file(lg_p, tail_lines=tail_lines)

    best_ckpt = _load_ckpt_summary_cached(ck_p / "best_macro.pt") if ck_p else {}
    latest_ckpt = _load_ckpt_summary_cached(ck_p / "latest_macro.pt") if ck_p else {}
    pure_ckpt = _load_ckpt_summary_cached(ck_p / "pure_best_macro.pt") if ck_p else {}
    playout_meta = _load_json_cached(ck_p / "playout_weights.json") if ck_p else {}
    best_playout_meta = _load_json_cached(ck_p / "best_playout_weights.json") if ck_p else {}

    steps = ev_data["steps"] or lg_data["legacy_steps"]
    last_step = steps[-1] if steps else {}

    meta = cfg.get("_meta") or {}
    total_games = int(last_step.get("total") or cfg.get("games") or lg_data["total_games"] or 40000)
    current_step = int(last_step.get("done") or (total_games if lg_data["is_completed"] else 0))
    start_step = int(lg_data["start_step"] if lg_data["start_step"] is not None else 0)
    eval_every = int(cfg.get("eval_every") or 2048)

    # Authoritative timestamps
    mtimes = [p.stat().st_mtime for p in (ev_p, lg_p) if p and p.exists()]
    last_mtime = max(mtimes) if mtimes else None
    start_ts = lock_info.get("started_ts")
    if start_ts is None and steps and "t" in steps[0]:
        start_ts = float(steps[0]["t"])
    if start_ts is None and lg_p and lg_p.exists():
        start_ts = lg_p.stat().st_ctime

    end_ref_ts = (ev_data["last_t"] if lg_data["is_completed"] and ev_data["last_t"] else None) or (
        last_mtime if lg_data["is_completed"] else time.time()
    )
    wall_elapsed_sec = max(1.0, float(end_ref_ts - start_ts)) if start_ts else 0.0

    speed = _compute_speed_metrics(
        steps=steps,
        start_step=start_step,
        current_step=current_step,
        total_games=total_games,
        wall_elapsed_sec=wall_elapsed_sec,
        is_completed=lg_data["is_completed"],
        last_mtime=last_mtime,
    )

    status_code, status_label, stale_sec = _determine_run_status(
        is_completed=lg_data["is_completed"],
        lock_info=lock_info,
        last_mtime=last_mtime,
        current_step=current_step,
        eval_every=eval_every,
        eval_history=lg_data["eval_history"],
    )

    # Eval milestone highs & goal progress (48.0 floor + 65.0% Act3 clear)
    evals = lg_data["eval_history"]
    best_search_ev = max((e for e in evals if e.get("search_floor", 0) > 0), key=lambda e: e["search_floor"], default=None)
    latest_eval = evals[-1] if evals else None
    best_act3_ev = max((e for e in evals if e.get("search_floor", 0) > 0), key=lambda e: e.get("search_a3_clr_pct", 0.0), default=None)

    latest_battle = ev_data["latest_battle"]
    latest_reward = ev_data["latest_reward"]
    latest_rcum = ev_data["latest_run_cum"]
    latest_rbatch = ev_data["latest_run_batch"]

    b_lr_raw = last_step.get("b_lr", "--")
    if isinstance(b_lr_raw, float):
        b_lr_str = f"{b_lr_raw:.2e}"
    else:
        b_lr_str = str(b_lr_raw)

    next_eval_step = ((current_step // eval_every) + 1) * eval_every if eval_every > 0 else total_games
    next_eval_step = min(total_games, next_eval_step)

    # Compact recent curve points for Web dashboard SVG (downsample <= 120 points)
    step_curve = []
    if steps:
        stride = max(1, len(steps) // 120)
        sampled = steps[::stride]
        if sampled[-1] is not steps[-1]:
            sampled.append(steps[-1])
        step_curve = [
            {
                "done": int(s.get("done", 0)),
                "floor": round(float(s.get("floor", 0.0)), 2),
                "act1": round(float(s.get("act1") or 0.0), 1),
                "act2": round(float(s.get("act2") or 0.0), 1),
                "act3": round(float(s.get("act3") or 0.0), 1),
                "macro_loss": round(float(s.get("macro_loss", 0.0)), 4),
                "combat_loss": round(float(s.get("combat_loss", 0.0)), 4),
            }
            for s in sampled
        ]

    # Top boss relics from cumulative run telemetry
    top_relics: list[list[Any]] = []
    relic_map = latest_rcum.get("boss_relic_picks") or {}
    if isinstance(relic_map, dict):
        top_relics = sorted(relic_map.items(), key=lambda kv: kv[1], reverse=True)[:6]

    state: dict[str, Any] = {
        "ckpt_dir": str(ck_p) if ck_p else None,
        "run_name": ck_p.name if ck_p else (lg_p.stem if lg_p else "--"),
        "log_path": str(lg_p) if lg_p else None,
        "events_path": str(ev_p) if ev_p else None,
        "status": status_code,
        "status_label": status_label,
        "is_active": status_code in ("running", "evaluating"),
        "is_evaluating": status_code == "evaluating",
        "is_completed": status_code == "completed",
        "stale_sec": stale_sec,
        "pid": lock_info.get("pid"),
        "pid_alive": lock_info.get("pid_alive", False),
        "started_str": lock_info.get("started_str", ""),
        "workers": int(cfg.get("workers") or lg_data["workers"] or 0),
        "mcts_sims": int(cfg.get("mcts_sims") or lg_data["mcts_sims"] or 0),
        "eval_every": eval_every,
        "ckpt_every": int(cfg.get("ckpt_every") or 0),
        "scaffold_keys": cfg.get("scaffold_keys"),
        "preset": str(cfg.get("preset") or ""),
        "search_root": str(cfg.get("search_root") or "puct"),
        "search_prior_tau": cfg.get("search_prior_tau"),
        "swa_top_k": int(cfg.get("swa_top_k") or 0),
        "git_sha": str(meta.get("git_sha") or ""),
        "sim_version": str(meta.get("sim_version") or lg_data["sim_version"] or "--"),
        "device": str(cfg.get("device") or lg_data["device"] or "cuda"),
        "load_macro_note": lg_data["load_macro_note"] or str(cfg.get("load_macro") or ""),
        "total_games": total_games,
        "start_step": start_step,
        "current_step": current_step,
        "progress_pct": round(100.0 * current_step / max(1, total_games), 1),
        "next_eval_step": next_eval_step,
        "games_to_next_eval": max(0, next_eval_step - current_step),
        "learning_rate": b_lr_str,
        "temperature": float(last_step.get("temp", 0.0) or 0.0),
        "combat_loss": float(last_step.get("combat_loss", 0.0) or 0.0),
        "macro_loss": float(last_step.get("macro_loss", 0.0) or 0.0),
        "replay_buf_size": int(last_step.get("buffer", 0) or 0),
        "std_floor": float(last_step.get("floor", 0.0) or 0.0),
        "act1_ema": last_step.get("act1"),
        "act2_ema": last_step.get("act2"),
        "act3_ema": last_step.get("act3"),
        "act4_ema": last_step.get("a4"),
        "batch_sec": float(last_step.get("batch", 0.0) or 0.0),
        "rollout_sec": float(last_step.get("rollout", 0.0) or 0.0),
        "learner_sec": float(last_step.get("learner", 0.0) or 0.0),
        "battle_sec": float(last_step.get("battle_s", 0.0) or 0.0),
        "macro_sec": float(last_step.get("macro_s", 0.0) or 0.0),
        "battle_kl": latest_battle.get("kl"),
        "battle_ev": latest_battle.get("ev"),
        "reward": latest_reward,
        "run_batch": latest_rbatch,
        "run_cum": latest_rcum,
        "top_boss_relics": top_relics,
        "elapsed_sec": int(round(wall_elapsed_sec)),
        "elapsed_str": _format_duration(wall_elapsed_sec),
        "last_update_time": last_mtime,
        "last_update_str": dt.datetime.fromtimestamp(last_mtime).strftime("%Y-%m-%d %H:%M:%S") if last_mtime else "--",
        **speed,
        "best_champion": best_ckpt,
        "latest_ckpt": latest_ckpt,
        "pure_best_ckpt": pure_ckpt,
        "playout": {
            **lg_data["playout"],
            "file_version": playout_meta.get("version"),
            "file_accepted": playout_meta.get("accepted_updates"),
            "best_file_version": best_playout_meta.get("version"),
            "nnue": True if playout_meta.get("nnue") or (lg_data["playout"]["latest"].get("nnue") == "on") else cfg.get("playout_nnue", False),
        },
        "deck_cf": lg_data["deck_cf"],
        "watchdog": {
            **lg_data["watchdog"],
            "event_rollbacks": ev_data["rollbacks"],
        },
        "plateau": lg_data["plateau"],
        "campfire_profile": lg_data["campfire_profile"],
        "eval_history": evals,
        "pending_eval": lg_data["pending_eval"],
        "goal_progress": {
            "target_floor": TARGET_FLOOR,
            "target_act3_pct": TARGET_ACT3_PCT,
            "sealed_best_floor": best_ckpt.get("best_sealed_floor", 0.0),
            "confirm_best_floor": best_ckpt.get("best_confirm_floor", 0.0),
            "best_search_30_floor": best_search_ev["search_floor"] if best_search_ev else 0.0,
            "best_search_30_step": best_search_ev["step"] if best_search_ev else 0,
            "latest_search_30_floor": latest_eval["search_floor"] if latest_eval else 0.0,
            "best_act3_clr_pct": best_act3_ev["search_a3_clr_pct"] if best_act3_ev else 0.0,
            "best_act3_step": best_act3_ev["step"] if best_act3_ev else 0,
            "latest_act3_clr_pct": latest_eval["search_a3_clr_pct"] if latest_eval else 0.0,
        },
        "step_curve": step_curve,
        "recent_log_lines": lg_data["recent_lines"],
    }
    return state


class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    GRAY = "\033[90m"


def progress_bar(current: float, total: float, width: int = 32) -> str:
    total_safe = max(1e-6, float(total))
    ratio = min(1.0, max(0.0, float(current) / total_safe))
    filled = int(round(ratio * width))
    return f"[{'█' * filled}{'░' * (width - filled)}]"


def _d_pad(text: str, width: int, align: str = "left") -> str:
    clean = re.sub(r"\033\[[0-9;]*m", "", text)
    dw = sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in clean)
    pad = max(0, width - dw)
    return ((" " * pad) + text) if align == "right" else (text + (" " * pad))


def render_runs_table(runs: list[dict[str, Any]]) -> str:
    """Format discovered runs for `--list`."""
    if not runs:
        return "未检测到任何训练日志或 checkpoint 目录。"
    lines = ["已检测到的训练任务 (按活跃状态与更新时间排序):", "─" * 92]
    for i, r in enumerate(runs, 1):
        status = f"{Colors.GREEN}● ACTIVE (PID {r.get('pid')}){Colors.RESET}" if r.get("pid_alive") else f"{Colors.GRAY}○ IDLE{Colors.RESET}"
        ts = dt.datetime.fromtimestamp(r["mtime"]).strftime("%Y-%m-%d %H:%M:%S")
        loc = r.get("ckpt_dir") or r.get("log_path") or "--"
        lines.append(f"  [{i}] {r['name']:<28} {status:<28} {ts}  ->  {loc}")
    lines.append("─" * 92)
    lines.append("提示: 使用 `--ckpt-dir <目录>` 或 `--log <日志>` 可指定查看任意历史训练。")
    return "\n".join(lines)


def _render_status_badge(state: dict[str, Any]) -> str:
    c = Colors
    code = state.get("status", "paused")
    if code == "completed":
        return f"{c.GREEN}✔ {state['status_label']}{c.RESET}"
    if code == "evaluating":
        return f"{c.CYAN}⏳ {state['status_label']}{c.RESET}"
    if code == "running":
        return f"{c.GREEN}● {state['status_label']}{c.RESET}"
    return f"{c.YELLOW}⏸ {state['status_label']}{c.RESET}"


def render_cli_dashboard(state: dict[str, Any], clear_screen: bool = False, show_tail: bool = True) -> str:
    """Render structured CLI snapshot for both Epoch 6 and legacy logs."""
    if clear_screen:
        clear_terminal()
    c = Colors
    lines: list[str] = []
    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines.append(f"{c.BOLD}{c.CYAN}═══ SlayNext Epoch 6 训练进度实时监控 ({state.get('run_name', '--')}) ═══{c.RESET}  [{_render_status_badge(state)} | {now_str}]")
    pid_str = f"PID {state['pid']} ({'存活' if state['pid_alive'] else '已退出'})" if state.get("pid") else "无锁文件"
    lines.append(
        f"{c.GRAY}目录: {state.get('ckpt_dir') or '--'}  |  {pid_str}  |  最后更新: {state.get('last_update_str', '--')} (前 {state.get('stale_sec', 0)}s){c.RESET}"
    )
    lines.append("─" * 88)

    # 1. Progress & Speed
    pbar = progress_bar(state["current_step"], state["total_games"], width=30)
    lines.append(
        f"{c.BOLD}📊 总体进度:{c.RESET} {c.GREEN}{pbar} {state['current_step']:,}/{state['total_games']:,} ({state['progress_pct']:.1f}%){c.RESET}"
        f"  │  距下次大测: {c.CYAN}{state['games_to_next_eval']:,} 局{c.RESET} (@ {state['next_eval_step']:,})"
    )
    lines.append(
        f"⏱️  {c.BOLD}已运行:{c.RESET} {state['elapsed_str']}  │  "
        f"⚡ {c.BOLD}含评测均速:{c.RESET} {c.CYAN}{int(state['wall_gph']):,} 局/h{c.RESET} "
        f"(纯训练批速 {int(state['train_gph']):,} 局/h)  │  "
        f"⏳ {c.BOLD}预计剩余:{c.RESET} {c.YELLOW}{state['eta_str']}{c.RESET} ({state['finish_time_str']})"
    )

    # 2. Target Goal Bar (48+ Floor / 65%+ Act3)
    gp = state.get("goal_progress", {})
    top_floor = max(
        float(gp.get("sealed_best_floor") or 0.0),
        float(gp.get("confirm_best_floor") or 0.0),
        float(gp.get("best_search_30_floor") or 0.0),
    )
    top_a3 = float(gp.get("best_act3_clr_pct") or 0.0)
    fl_ok = top_floor >= TARGET_FLOOR
    a3_ok = top_a3 >= TARGET_ACT3_PCT
    lines.append(
        f"🎯 {c.BOLD}Phase-1 目标 (≥{TARGET_FLOOR:.0f} 层 & Act3 ≥{TARGET_ACT3_PCT:.0f}%):{c.RESET} "
        f"Sealed100 {c.GREEN if fl_ok else c.CYAN}{gp.get('sealed_best_floor', 0):.2f}{c.RESET} · "
        f"Confirm200 {c.CYAN}{gp.get('confirm_best_floor', 0):.2f}{c.RESET} · "
        f"Search30峰值 {c.WHITE}{gp.get('best_search_30_floor', 0):.2f}{c.RESET}  │  "
        f"Act3最佳 {c.GREEN if a3_ok else c.YELLOW}{top_a3:.1f}%{c.RESET} (最新 {gp.get('latest_act3_clr_pct', 0):.1f}%)"
    )
    lines.append("─" * 88)

    # 3. Runtime & Latest Batch
    act1_s = f"{state['act1_ema']:.1f}%" if state.get("act1_ema") is not None else "--"
    act2_s = f"{state['act2_ema']:.1f}%" if state.get("act2_ema") is not None else "--"
    act3_s = f"{state['act3_ema']:.1f}%" if state.get("act3_ema") is not None else "--"
    act4_s = f"{state['act4_ema']:.1f}%" if state.get("act4_ema") is not None else "--"
    kl_s = f"{state['battle_kl']:.4f}" if state.get("battle_kl") is not None else "--"
    ev_s = f"{state['battle_ev']:.2f}" if state.get("battle_ev") is not None else "--"

    lines.append(
        f"⚙️  {c.BOLD}配置:{c.RESET} preset={c.CYAN}{state.get('preset') or '--'}{c.RESET} | "
        f"workers={state['workers']} | sims={state['mcts_sims']} | keys={state.get('scaffold_keys')} | "
        f"root={state.get('search_root')}(τ={state.get('search_prior_tau')}) | SWA={state.get('swa_top_k')} | "
        f"git={state.get('git_sha') or '--'} | SIM={c.GRAY}{state['sim_version']}{c.RESET}"
    )
    lines.append(
        f"⚔️  {c.BOLD}最新训练批次 (Step {state['current_step']:,}):{c.RESET} "
        f"StdFloor={c.GREEN}{state['std_floor']:.2f}{c.RESET} | "
        f"ActEMA=[{c.CYAN}{act1_s}{c.RESET}, {c.CYAN}{act2_s}{c.RESET}, {c.YELLOW}{act3_s}{c.RESET}] (A4 {act4_s}) | "
        f"Temp={state['temperature']:.2f} | bLR={c.MAGENTA}{state['learning_rate']}{c.RESET}\n"
        f"    Loss: Combat={state['combat_loss']:.4f} (KL={kl_s}, EV={ev_s}, buf={state['replay_buf_size']:,}) | "
        f"Macro={state['macro_loss']:.4f} | "
        f"Batch={state['batch_sec']:.1f}s (roll={state['rollout_sec']:.1f}s + learn={state['learner_sec']:.1f}s)"
    )

    # Next-Gen Modules
    pl = state.get("playout", {})
    pl_l = pl.get("latest") or {}
    pl_str = (
        f"v{pl_l.get('version', pl.get('file_version', '--'))} "
        f"(acc={pl_l.get('acc_pct', 0):.1f}%, boss_ce={pl_l.get('boss_ce_after', 0):.3f}, "
        f"通过 {pl.get('accepted', 0)}/{pl.get('updates', 0)}, nnue={pl_l.get('nnue', 'on')})"
        if (pl_l or pl.get("file_version"))
        else "等待首轮更新"
    )
    cf = state.get("deck_cf", {})
    wd = state.get("watchdog", {})
    rb_cnt = len(wd.get("rollbacks") or []) + len(wd.get("event_rollbacks") or [])
    pe = state.get("plateau", {})
    lines.append(
        f"🧬 {c.BOLD}Next-Gen 组件:{c.RESET} Playout={pl_str} | "
        f"Deck-CF buf={cf.get('buf', 0)} | Watchdog回滚={rb_cnt} | PlateauEscape={pe.get('cycles', 0)}"
    )

    # Cumulative Pool Stats
    rc = state.get("run_cum") or {}
    if rc.get("n"):
        keys = rc.get("keys") or [0, 0, 0]
        picks = int(rc.get("card_picks") or 0)
        offers = max(1, int(rc.get("card_offers") or 1))
        recalls = int(rc.get("recall_takes") or 0)
        camps = max(1, int(rc.get("campfire_steps") or 1))
        lines.append(
            f"📦 {c.BOLD}本轮累计 ({rc['n']:,} 局全流程):{c.RESET} 均层 {rc.get('floor', 0):.2f} | "
            f"Act3通关 {rc.get('act3_pct', 0):.1f}% ({rc.get('act3', 0)}) | Act4到达 {rc.get('act4', 0)} | "
            f"碎心 {rc.get('heart', 0)} ({rc.get('heart_pct', 0):.2f}%) | "
            f"拿牌 {100.0 * picks / offers:.0f}% | 钥匙 R/E/S {keys[0]}%/{keys[1]}%/{keys[2]}% | "
            f"Recall {100.0 * recalls / camps:.1f}% | Crash={rc.get('crashed', 0)}"
        )
    lines.append("─" * 88)

    # 4. Checkpoints (Champion vs Latest vs Pure)
    champ = state.get("best_champion") or {}
    latest = state.get("latest_ckpt") or {}
    pure_c = state.get("pure_best_ckpt") or {}
    if champ.get("done") or latest.get("done"):
        if champ.get("done"):
            lines.append(
                f"🏆 {c.BOLD}{c.YELLOW}Champion (best_macro.pt){c.RESET} [step {champ.get('done')}, life={champ.get('lifetime')}, {champ.get('mtime_str', '')}]: "
                f"Confirm200={c.GREEN}{champ.get('best_confirm_floor', champ.get('best_floor', 0)):.2f}{c.RESET} | "
                f"Sealed100={c.CYAN}{champ.get('best_sealed_floor', 0):.2f}{c.RESET} (win {champ.get('best_sealed_win_pct', 0):.1f}%) | "
                f"Gate1={champ.get('best_score', 0):.2f} | Pure={champ.get('best_fixed', 0):.2f}"
            )
        if latest.get("done"):
            lines.append(
                f"💾 {c.BOLD}Latest (latest_macro.pt){c.RESET} [step {latest.get('done')}, life={latest.get('lifetime')}, {latest.get('mtime_str', '')}]"
                + (f"  |  PureBest={pure_c.get('best_fixed', 0):.2f} (@step {pure_c.get('done')})" if pure_c.get("done") else "")
            )
        lines.append("─" * 88)

    # 5. Eval Milestones Table
    evals = state.get("eval_history") or []
    if evals:
        lines.append(f"📈 {c.BOLD}里程碑评测历史 (Evaluation & Gate-2 Milestones):{c.RESET}")
        col_w = [8, 12, 14, 24, 15, 22]
        hdrs = ["Step", "Pure(30)", "Search(30)", "Act漏斗 (A1/A2/A3/A4/心)", "Gate1 / Seal100", "状态 / Gate-2判决"]
        lines.append(f"{c.GRAY}  " + "│".join(_d_pad(" " + h, col_w[i]) for i, h in enumerate(hdrs)) + c.RESET)
        lines.append(f"{c.GRAY}  " + "┼".join("─" * w for w in col_w) + c.RESET)

        for ev in evals[-10:]:
            p_str = f"{ev['pure_floor']:.2f}" + (f"({ev['pure_win']}w)" if ev["pure_win"] else "")
            if ev["search_floor"] > 0:
                s_str = f"{ev['search_floor']:.2f} ({ev['search_a3_clr_pct']:.0f}%A3)"
                fn_str = f"{ev['search_a1_clr_pct']:.0f}/{ev['search_a2_clr_pct']:.0f}/{ev['search_a3_clr_pct']:.0f}/{ev['search_a4_rch_pct']:.0f}/{ev['search_win_pct']:.0f}%"
            else:
                s_str, fn_str = "SKIPPED", "-"

            g1_str = f"{ev['caliber_floor']:.2f}/{ev['sealed_best']:.2f}" if ev.get("caliber_floor") else "-"
            if ev.get("is_champ"):
                st_str = f"{c.YELLOW}★ CHAMPION ({ev.get('confirm_kind') or 'EMA'}){c.RESET}"
            elif ev.get("gate2_verdict"):
                diff_s = f"{ev['gate2_diff']:+.2f}" if ev.get("gate2_diff") is not None else ""
                st_str = f"{c.GRAY}G2:{ev['gate2_verdict']} {diff_s}{c.RESET}"
            else:
                st_str = ""

            cells = [
                _d_pad(f" {ev['step']}", col_w[0]),
                _d_pad(f" {p_str}", col_w[1]),
                _d_pad(f" {c.CYAN}{s_str}{c.RESET}" if ev["search_floor"] > 0 else f" {c.GRAY}{s_str}{c.RESET}", col_w[2]),
                _d_pad(f" {fn_str}", col_w[3]),
                _d_pad(f" {g1_str}", col_w[4]),
                _d_pad(f" {st_str}", col_w[5]),
            ]
            lines.append("  " + "│".join(cells))
    else:
        lines.append(f"📈 {c.GRAY}暂无阶段大测记录 (每 {state['eval_every']} 局执行一次评测)...{c.RESET}")

    pend = state.get("pending_eval") or {}
    if pend and state.get("is_evaluating"):
        lines.append(f"  {c.CYAN}↳ 当前评测阶段中间输出: {json.dumps(pend, ensure_ascii=False)}{c.RESET}")

    if show_tail and state.get("recent_log_lines"):
        lines.append("─" * 88)
        lines.append(f"📜 {c.GRAY}最新日志末尾:{c.RESET}")
        for raw_l in state["recent_log_lines"][-4:]:
            trimmed = raw_l if len(raw_l) <= 135 else (raw_l[:132] + "...")
            lines.append(f"  {c.GRAY}{trimmed}{c.RESET}")

    lines.append("═" * 88)
    lines.append(f"{c.GRAY}💡 `--watch` 每3s实时刷新 | `--web` 浏览器大屏 | `--list` 查看所有训练 | `--once` 单次快照{c.RESET}")
    return "\n".join(lines)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>SlayNext Epoch 6 训练实时监控大屏</title>
  <style>
    :root {
      --bg: #0b0f17;
      --card: #151b26;
      --border: #283244;
      --text: #c9d4e4;
      --head: #f0f6fc;
      --muted: #8292a8;
      --blue: #58a6ff;
      --green: #3fb950;
      --yellow: #d29922;
      --red: #f85149;
      --purple: #bc8cff;
      --cyan: #39c5bb;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 20px; line-height: 1.45; }
    .wrap { max-width: 1280px; margin: 0 auto; }
    .hdr { display: flex; justify-content: space-between; align-items: center; padding-bottom: 14px; border-bottom: 1px solid var(--border); margin-bottom: 18px; gap: 12px; flex-wrap: wrap; }
    .hdr h1 { font-size: 21px; color: var(--head); display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .badge { display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; }
    .b-run { background: rgba(63,185,80,.18); color: var(--green); border: 1px solid var(--green); }
    .b-eval { background: rgba(57,197,187,.18); color: var(--cyan); border: 1px solid var(--cyan); }
    .b-stop { background: rgba(210,153,34,.18); color: var(--yellow); border: 1px solid var(--yellow); }
    .b-champ { background: rgba(188,140,255,.18); color: var(--purple); border: 1px solid var(--purple); }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 16px; }
    .card h3 { font-size: 12px; text-transform: uppercase; letter-spacing: .5px; color: var(--muted); margin-bottom: 8px; }
    .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-bottom: 16px; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 14px; margin-bottom: 16px; }
    .val { font-size: 26px; font-weight: 700; color: var(--head); }
    .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
    .pbar-bg { height: 14px; background: #202836; border-radius: 7px; overflow: hidden; margin: 10px 0; }
    .pbar-fill { height: 100%; background: linear-gradient(90deg, #2ea043, #3fb950, #39c5bb); width: 0%; transition: width .4s ease; }
    .meta-row { display: flex; flex-wrap: wrap; gap: 18px; font-size: 13px; color: var(--text); }
    .mono { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; }
    table { width: 100%; border-collapse: collapse; margin-top: 8px; }
    th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); font-size: 13px; }
    th { background: #1a2230; color: var(--muted); font-weight: 600; }
    .logbox { background: #0d121a; border: 1px solid var(--border); border-radius: 6px; padding: 10px; max-height: 190px; overflow-y: auto; white-space: pre-wrap; word-break: break-all; }
    svg { width: 100%; height: 180px; display: block; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hdr">
      <div>
        <h1>⚔️ SlayNext Epoch 6 协同演化实时监控 <span id="status-badge" class="badge b-run">● LOADING</span></h1>
        <div class="sub mono" id="run-meta">--</div>
      </div>
      <div style="text-align:right">
        <div id="clock" style="font-weight:700; color:var(--head)">--:--:--</div>
        <div class="sub">每 3 秒自动刷新</div>
      </div>
    </div>

    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:8px;">
        <h3>🚀 总体训练进度 &amp; Phase-1 目标 (≥ 48.0 层 &amp; Act3 ≥ 65%)</h3>
        <span id="progress-text" style="font-weight:700; color:var(--green); font-size:18px">0 / 40000 (0.0%)</span>
      </div>
      <div class="pbar-bg"><div id="progress-fill" class="pbar-fill"></div></div>
      <div class="meta-row">
        <span>⏱️ 已运行: <b id="elapsed-str">--</b></span>
        <span>⚡ 含评测均速: <b id="wall-speed" style="color:var(--cyan)">--</b></span>
        <span>🔥 纯训练批速: <b id="train-speed" style="color:var(--blue)">--</b></span>
        <span>⏳ 预计剩余: <b id="eta-str" style="color:var(--yellow)">--</b> (<span id="finish-time">--</span>)</span>
        <span>📍 下次大测: <b id="next-eval">--</b></span>
      </div>
    </div>

    <div class="grid-4">
      <div class="card"><h3>🏆 Champion (Confirm 200 Jury)</h3><div class="val" id="g-confirm" style="color:var(--green)">--</div><div class="sub" id="g-confirm-sub">--</div></div>
      <div class="card"><h3>🔒 Sealed 100 封存最佳</h3><div class="val" id="g-sealed" style="color:var(--cyan)">--</div><div class="sub" id="g-sealed-sub">目标 ≥ 48.00 层</div></div>
      <div class="card"><h3>🧭 Search 30 评估 / Act3通关</h3><div class="val" id="g-search" style="color:var(--blue)">--</div><div class="sub" id="g-act3">目标 Act3 ≥ 65.0%</div></div>
      <div class="card"><h3>💾 Latest Snapshot</h3><div class="val" id="g-latest" style="color:var(--purple)">--</div><div class="sub" id="g-pure-sub">--</div></div>
    </div>

    <div class="grid-4">
      <div class="card"><h3>最新 Std Floor / Act EMA</h3><div class="val" id="m-std" style="color:var(--green)">--</div><div class="sub" id="m-act-ema">--</div></div>
      <div class="card"><h3>Losses &amp; Replay</h3><div class="val" id="m-losses" style="font-size:20px">--</div><div class="sub" id="m-kl-ev">--</div></div>
      <div class="card"><h3>温度 / 学习率 / 批耗时</h3><div class="val" id="m-lr" style="font-size:20px; color:var(--yellow)">--</div><div class="sub" id="m-batch-t">--</div></div>
      <div class="card"><h3>🧬 Playout Top-1 准确率 / 模块状态</h3><div class="val" id="m-playout" style="font-size:19px; color:var(--cyan)">--</div><div class="sub" id="m-nextgen-sub">--</div></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>📉 训练趋势曲线 (Std Floor / Act3 EMA%)</h3>
        <svg id="trend-svg" viewBox="0 0 600 180"></svg>
        <div class="sub" id="trend-legend">绿线: Std Floor (0-55) | 蓝线: Act3 EMA% (0-100%)</div>
      </div>
      <div class="card">
        <h3>📦 累计全流程统计 &amp; 营地决策</h3>
        <div id="cum-box" class="sub" style="color:var(--text); font-size:13px; line-height:1.7">--</div>
        <div id="camp-box" class="mono" style="margin-top:10px; color:var(--cyan)">--</div>
      </div>
    </div>

    <div class="card">
      <h3>📈 阶段全要素评测 &amp; 双门禁/SWA 晋升记录</h3>
      <table>
        <thead>
          <tr><th>Step</th><th>Pure (30)</th><th>Search (30)</th><th>Act漏斗 (A1→A2→A3→A4→心)</th><th>Gate1 / Sealed100</th><th>Gate-2 / 判决</th></tr>
        </thead>
        <tbody id="eval-tbody"><tr><td colspan="6" style="text-align:center;color:var(--muted)">暂无评测记录...</td></tr></tbody>
      </table>
    </div>

    <div class="card">
      <h3>📜 最新日志末尾</h3>
      <div id="log-tail" class="logbox mono">--</div>
    </div>
  </div>
<script>
function drawTrend(curve) {
  const svg = document.getElementById('trend-svg');
  if (!curve || curve.length < 2) { svg.innerHTML = ''; return; }
  const W = 600, H = 170, P = 24;
  const n = curve.length;
  const x = i => P + (i / (n - 1)) * (W - 2 * P);
  const yFl = v => H - P - Math.min(55, Math.max(0, v)) / 55 * (H - 2 * P);
  const yA3 = v => H - P - Math.min(100, Math.max(0, v)) / 100 * (H - 2 * P);
  const pFl = curve.map((d, i) => `${i?'L':'M'}${x(i).toFixed(1)},${yFl(d.floor).toFixed(1)}`).join(' ');
  const pA3 = curve.map((d, i) => `${i?'L':'M'}${x(i).toFixed(1)},${yA3(d.act3).toFixed(1)}`).join(' ');
  const y48 = yFl(48).toFixed(1);
  svg.innerHTML = `
    <line x1="${P}" y1="${y48}" x2="${W-P}" y2="${y48}" stroke="#d29922" stroke-dasharray="4 4" stroke-width="1"/>
    <text x="${W-P-56}" y="${y48-4}" fill="#d29922" font-size="10">目标48层</text>
    <path d="${pFl}" fill="none" stroke="#3fb950" stroke-width="2"/>
    <path d="${pA3}" fill="none" stroke="#58a6ff" stroke-width="1.6"/>
  `;
}
async function refresh() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    const b = document.getElementById('status-badge');
    b.className = 'badge ' + (d.status === 'evaluating' ? 'b-eval' : (d.is_active ? 'b-run' : 'b-stop'));
    b.textContent = (d.status === 'completed' ? '✔ ' : (d.status === 'evaluating' ? '⏳ ' : (d.is_active ? '● ' : '⏸ '))) + d.status_label;
    document.getElementById('clock').textContent = new Date().toLocaleTimeString();
    document.getElementById('run-meta').textContent = `${d.run_name} | PID=${d.pid||'-'} (${d.pid_alive?'alive':'dead'}) | SIM=${d.sim_version} | workers=${d.workers} sims=${d.mcts_sims} | last=${d.last_update_str}`;
    document.getElementById('progress-text').textContent = `${d.current_step.toLocaleString()} / ${d.total_games.toLocaleString()} (${d.progress_pct}%)`;
    document.getElementById('progress-fill').style.width = d.progress_pct + '%';
    document.getElementById('elapsed-str').textContent = d.elapsed_str;
    document.getElementById('wall-speed').textContent = `${Math.round(d.wall_gph).toLocaleString()} 局/h`;
    document.getElementById('train-speed').textContent = `${Math.round(d.train_gph).toLocaleString()} 局/h`;
    document.getElementById('eta-str').textContent = d.eta_str;
    document.getElementById('finish-time').textContent = d.finish_time_str;
    document.getElementById('next-eval').textContent = `Step ${d.next_eval_step.toLocaleString()} (还差 ${d.games_to_next_eval.toLocaleString()} 局)`;

    const ch = d.best_champion || {};
    const gp = d.goal_progress || {};
    document.getElementById('g-confirm').textContent = (gp.confirm_best_floor || ch.best_floor || 0).toFixed(2) + ' 层';
    document.getElementById('g-confirm-sub').textContent = ch.done ? `Champion @ step ${ch.done} (life ${ch.lifetime}) | Gate1 ${(ch.best_score||0).toFixed(2)}` : '等待首次晋升';
    document.getElementById('g-sealed').textContent = (gp.sealed_best_floor || 0).toFixed(2) + ' 层';
    document.getElementById('g-sealed-sub').textContent = `Sealed win ${ch.best_sealed_win_pct||0}% | 目标 ≥ 48.00 层`;
    document.getElementById('g-search').textContent = `${(gp.latest_search_30_floor||0).toFixed(2)} 层`;
    document.getElementById('g-act3').textContent = `峰值 ${(gp.best_search_30_floor||0).toFixed(2)} 层 | Act3 峰值 ${(gp.best_act3_clr_pct||0).toFixed(1)}% (最新 ${(gp.latest_act3_clr_pct||0).toFixed(1)}%)`;
    const lt = d.latest_ckpt || {};
    const pb = d.pure_best_ckpt || {};
    document.getElementById('g-latest').textContent = lt.done ? `Step ${lt.done}` : '--';
    document.getElementById('g-pure-sub').textContent = `PureBest ${(pb.best_fixed||ch.best_fixed||0).toFixed(2)} 层 | Saved ${lt.mtime_str||'--'}`;

    document.getElementById('m-std').textContent = (d.std_floor || 0).toFixed(2) + ' 层';
    document.getElementById('m-act-ema').textContent = `Act1 ${d.act1_ema??'--'}% | Act2 ${d.act2_ema??'--'}% | Act3 ${d.act3_ema??'--'}% | A4 ${d.act4_ema??'--'}%`;
    document.getElementById('m-losses').textContent = `C ${d.combat_loss.toFixed(3)} / M ${d.macro_loss.toFixed(3)}`;
    document.getElementById('m-kl-ev').textContent = `KL=${d.battle_kl!=null?d.battle_kl.toFixed(4):'--'} | EV=${d.battle_ev!=null?d.battle_ev.toFixed(2):'--'} | buf=${(d.replay_buf_size||0).toLocaleString()}`;
    document.getElementById('m-lr').textContent = `T=${d.temperature.toFixed(2)} / ${d.learning_rate}`;
    document.getElementById('m-batch-t').textContent = `Batch ${d.batch_sec.toFixed(1)}s = roll ${d.rollout_sec.toFixed(1)}s + learn ${d.learner_sec.toFixed(1)}s`;

    const pl = d.playout || {}, pll = pl.latest || {};
    document.getElementById('m-playout').textContent = pll.version ? `Playout v${pll.version} (${pll.acc_pct}%)` : `Playout v${pl.file_version||'--'}`;
    document.getElementById('m-nextgen-sub').textContent = `通过 ${pl.accepted||0}/${pl.updates||0} (nnue=${pll.nnue||'on'}) | DeckCF buf=${(d.deck_cf||{}).buf||0} | Plateau=${(d.plateau||{}).cycles||0}`;

    const rc = d.run_cum || {};
    if (rc.n) {
      const ks = rc.keys || [0,0,0];
      const pickR = rc.card_offers ? (100 * rc.card_picks / rc.card_offers).toFixed(0) : 0;
      const recR = rc.campfire_steps ? (100 * rc.recall_takes / rc.campfire_steps).toFixed(1) : 0;
      const relics = (d.top_boss_relics || []).slice(0, 4).map(x => `${x[0]}(${x[1]})`).join(', ');
      document.getElementById('cum-box').innerHTML = `累计 <b>${rc.n.toLocaleString()}</b> 局 | 均层 <b>${(rc.floor||0).toFixed(2)}</b> | Act3通关 <b>${rc.act3_pct||0}%</b> | 碎心 <b>${rc.heart||0}</b> (${rc.heart_pct||0}%)<br>拿牌率 ${pickR}% | 钥匙 R/E/S: ${ks[0]}%/${ks[1]}%/${ks[2]}% | Recall ${recR}%<br>高频Boss遗物: ${relics||'--'}`;
    }
    const cp = d.campfire_profile || {};
    document.getElementById('camp-box').textContent = cp.hps ? `营地剖面: ${cp.hps}` : '--';

    drawTrend(d.step_curve || []);

    const tb = document.getElementById('eval-tbody');
    const evs = d.eval_history || [];
    if (evs.length) {
      tb.innerHTML = evs.slice().reverse().map(ev => {
        const badge = ev.is_champ ? `<span class="badge b-champ">★ CHAMP (${ev.confirm_kind||'EMA'})</span>` : (ev.gate2_verdict ? `G2:${ev.gate2_verdict} ${ev.gate2_diff!=null?(ev.gate2_diff>=0?'+':'')+ev.gate2_diff.toFixed(2):''}` : '-');
        const srch = ev.search_floor > 0 ? `<b>${ev.search_floor.toFixed(2)}</b> (${ev.search_a3_clr_pct.toFixed(0)}% A3)` : 'SKIPPED';
        const fn = ev.search_floor > 0 ? `${ev.search_a1_clr_pct.toFixed(0)}% → ${ev.search_a2_clr_pct.toFixed(0)}% → <b>${ev.search_a3_clr_pct.toFixed(0)}%</b> → ${ev.search_a4_rch_pct.toFixed(0)}% → ${ev.search_win_pct.toFixed(1)}%` : '-';
        const g1 = ev.caliber_floor ? `${ev.caliber_floor.toFixed(2)} / ${ev.sealed_best.toFixed(2)}` : '-';
        return `<tr><td><b>${ev.step}</b></td><td>${ev.pure_floor.toFixed(2)}</td><td>${srch}</td><td class="mono">${fn}</td><td>${g1}</td><td>${badge}</td></tr>`;
      }).join('');
    }
    document.getElementById('log-tail').textContent = (d.recent_log_lines || []).join('\\n') || '--';
  } catch (e) { console.error(e); }
}
setInterval(refresh, 3000);
refresh();
</script>
</body>
</html>
"""


class _ThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _make_handler(target_opts: dict[str, str | None]):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = HTML_TEMPLATE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/status":
                state = parse_training_state(
                    log_path=target_opts.get("log"),
                    ckpt_dir=target_opts.get("ckpt_dir"),
                    events_path=target_opts.get("events"),
                )
                body = json.dumps(state, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


def run_web_server(
    port: int = 8088,
    open_browser: bool = True,
    target_opts: dict[str, str | None] | None = None,
) -> None:
    """Start local multi-threaded web dashboard server."""
    handler = _make_handler(target_opts or {})
    with _ThreadingTCPServer(("127.0.0.1", port), handler) as httpd:
        url = f"http://127.0.0.1:{port}"
        print(f"\n[DASHBOARD] 🌐 网页大屏服务已启动: {url}")
        print("[DASHBOARD] 提示: 页面每 3 秒自动刷新，按 Ctrl+C 退出。")
        if open_browser:
            threading.Thread(target=lambda: (time.sleep(0.4), webbrowser.open(url)), daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[DASHBOARD] 服务已停止。")


def main() -> None:
    parser = argparse.ArgumentParser(description="SlayNext Epoch 6 Training Status Monitor & Dashboard")
    parser.add_argument("--watch", "-w", action="store_true", help="Live terminal watch mode")
    parser.add_argument("--interval", type=float, default=3.0, help="Refresh interval seconds for --watch (default 3.0)")
    parser.add_argument("--web", "-b", action="store_true", help="Launch interactive browser dashboard")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser in --web mode")
    parser.add_argument("--port", "-p", type=int, default=8088, help="Web server port (default 8088)")
    parser.add_argument("--ckpt-dir", "-c", type=str, default=None, help="Explicit checkpoint directory path")
    parser.add_argument("--log", type=str, default=None, help="Explicit log file path")
    parser.add_argument("--events", type=str, default=None, help="Explicit events.jsonl path")
    parser.add_argument("--list", action="store_true", help="List detected training runs and exit")
    parser.add_argument("--tail", type=int, default=6, help="Number of trailing log lines to keep (default 6)")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON status")
    parser.add_argument("--once", action="store_true", help="Print single snapshot and exit immediately")
    args = parser.parse_args()

    if args.list:
        print(render_runs_table(discover_training_runs()))
        return

    target_opts = {"log": args.log, "ckpt_dir": args.ckpt_dir, "events": args.events}

    if args.web:
        run_web_server(port=args.port, open_browser=not args.no_browser, target_opts=target_opts)
        return

    def _get_state() -> dict[str, Any]:
        return parse_training_state(
            log_path=args.log,
            ckpt_dir=args.ckpt_dir,
            events_path=args.events,
            tail_lines=max(1, args.tail),
        )

    if args.json:
        print(json.dumps(_get_state(), indent=2, ensure_ascii=False))
        return

    if args.watch:
        try:
            while True:
                print(render_cli_dashboard(_get_state(), clear_screen=True, show_tail=args.tail > 0), flush=True)
                time.sleep(max(0.5, args.interval))
        except KeyboardInterrupt:
            print("\n[MONITOR] 已退出实时监听。")
        return

    print(render_cli_dashboard(_get_state(), clear_screen=False, show_tail=args.tail > 0))
    if args.once or not sys.stdin.isatty():
        return

    while True:
        print("\n  [1/回车] 刷新快照  |  [2] 终端实时监听 (--watch)  |  [3] 启动网页大屏 (--web)  |  [4] 列出所有训练  |  [0] 退出")
        try:
            choice = input("请选择操作: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break

        if choice in ("0", "q", "exit"):
            break
        if choice in ("2", "w", "watch"):
            try:
                while True:
                    print(render_cli_dashboard(_get_state(), clear_screen=True, show_tail=args.tail > 0), flush=True)
                    time.sleep(max(0.5, args.interval))
            except KeyboardInterrupt:
                print("\n[MONITOR] 监听已暂停。")
        elif choice in ("3", "b", "web"):
            run_web_server(port=args.port, open_browser=not args.no_browser, target_opts=target_opts)
            break
        elif choice in ("4", "list"):
            print("\n" + render_runs_table(discover_training_runs()))
        else:
            print(render_cli_dashboard(_get_state(), clear_screen=True, show_tail=args.tail > 0))


if __name__ == "__main__":
    main()
