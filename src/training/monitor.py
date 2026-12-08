"""Training monitor — real-time supervision of training.

Provides:
  - periodic snapshot of key metrics (winrate, loss, games) to console
  - alerts when metrics stall or regress
  - a simple CSV log + a Markdown dashboard for human review
  - milestone checkpoints: when winrate crosses thresholds, save + log

Usage (from train.py): monitor = Monitor("runs/trial1"); monitor.observe(...)
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, List, Optional


class Monitor:
    def __init__(self, run_dir: str = "runs/trial1"):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.log_path = os.path.join(run_dir, "metrics.csv")
        self.dashboard_path = os.path.join(run_dir, "dashboard.md")
        self.history: List[Dict] = []
        self.milestones = [0.3, 0.5, 0.7, 0.85, 0.9, 0.95]
        self.reached = set()
        self._write_header()

    def _write_header(self):
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write("iteration,games,winrate,best_winrate,avg_loss,avg_turns\n")

    def observe(self, iteration: int, stats: Dict, winrate: Optional[float] = None) -> None:
        """Record a training checkpoint. stats has games/wins/losses/loss_hist."""
        record = {
            "iteration": iteration,
            "games": stats.get("games", 0),
            "winrate": winrate if winrate is not None else 0.0,
            "best_winrate": stats.get("best_winrate", 0.0),
            "avg_loss": (stats["loss_hist"][-1] if stats.get("loss_hist") else 0.0),
            "avg_turns": stats.get("avg_turns", 0.0),
        }
        self.history.append(record)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"{record['iteration']},{record['games']},"
                    f"{record['winrate']:.4f},{record['best_winrate']:.4f},"
                    f"{record['avg_loss']:.4f},{record['avg_turns']:.4f}\n")
        self._check_alerts(record)
        self._check_milestones(record)
        self._write_dashboard()

    def _check_alerts(self, r: Dict) -> List[str]:
        alerts = []
        # stall detection: winrate flat for last 5 evals
        wrs = [h["winrate"] for h in self.history[-6:]]
        if len(wrs) >= 5 and len(set(round(w, 3) for w in wrs)) == 1:
            msg = f"WARN STALL: winrate flat at {wrs[-1]:.3f} for 5 evals - consider higher temp / more MCTS sims"
            alerts.append(msg)
            print(msg, flush=True)
        # regression: best winrate dropped by > 0.1
        if r["best_winrate"] > 0.1 and r["winrate"] < r["best_winrate"] - 0.15:
            msg = f"WARN REGRESSION: winrate {r['winrate']:.3f} vs best {r['best_winrate']:.3f}"
            alerts.append(msg)
            print(msg, flush=True)
        return alerts

    def _check_milestones(self, r: Dict) -> None:
        for ms in self.milestones:
            if r["best_winrate"] >= ms and ms not in self.reached:
                self.reached.add(ms)
                print(f"MILESTONE: best_winrate reached {ms:.0%} at iter {r['iteration']}", flush=True)

    def _write_dashboard(self) -> None:
        lines = [
            "# Training Dashboard",
            "",
            f"Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Key Metrics",
            "| Metric | Value |",
            "|--------|-------|",
        ]
        if self.history:
            last = self.history[-1]
            lines.append(f"| Iteration | {last['iteration']} |")
            lines.append(f"| Games | {last['games']} |")
            lines.append(f"| Winrate | {last['winrate']:.3f} |")
            lines.append(f"| Best Winrate | {last['best_winrate']:.3f} |")
            lines.append(f"| Avg Loss | {last['avg_loss']:.4f} |")
            lines.append("")
            lines.append("## Winrate History (last 20)")
            lines.append("")
            for h in self.history[-20:]:
                bar = "#" * int(h["winrate"] * 30)
                lines.append(f"`iter {h['iteration']:>4} wr={h['winrate']:.3f} |{bar}`")
        with open(self.dashboard_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
