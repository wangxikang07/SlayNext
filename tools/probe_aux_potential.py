#!/usr/bin/env python3
"""Can the critic's auxiliary head SEE deck quality?

`--macro-heart-potential` (PBRS) replaces the sparse +3.0 heart bounty by

    r_t += gamma * phi(s_{t+1}) - phi(s_t),      phi(s) = coef * P_aux(heart win | s)

where `P_aux` is the macro critic's 4-dim auxiliary head (`predict_boss_survival`,
index 3 = "this run kills the heart").  The telescope is exact for ANY phi, so the
shaping can never bias the objective -- but it also cannot help if phi is a
constant: if `P_aux` outputs the same ~0.004 for every state, the per-step
shaping term is ~1e-4 against a floor reward of 1/55 = 0.018, i.e. a no-op.

This tool measures exactly that, on the population where it matters:

  * draw Act-4 loadouts (real Act-3-clear decks + relics) from a pool,
  * replay each one k times in the heart room (`jump_act4`),
  * record `P_aux[:, i]` at the FIRST macro state of the Act-4 entry (the campfire
    prep, i.e. the state the Recall decision is made in) and over the whole room,
  * and pair it with the realised win/loss.

Outputs
  * per-loadout: entry P_aux, wins/games, mean floors,
  * calibration: P_aux vs realised win rate (are the numbers probabilities?),
  * discrimination: AUC / Spearman of entry P_aux against the win rate -- the
    quantity PBRS actually needs,
  * shaping magnitude: mean |gamma*phi(s') - phi(s)| next to the 1/55 floor term.

Usage
  .venv\\Scripts\\python.exe tools/probe_aux_potential.py --games-per-loadout 6 --workers 12
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import torch

from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game

GAMMA = 0.995
FLOOR_STEP = 1.0 / 55.0          # macro floor reward per floor (delta_floor/55)


def _auc(scores: list[float], labels: list[float]) -> float:
    """Rank AUC (Mann-Whitney U). 0.5 = no discrimination."""
    pos = [s for s, y in zip(scores, labels) if y > 0.5]
    neg = [s for s, y in zip(scores, labels) if y <= 0.5]
    if not pos or not neg:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    # labels aligned to original order
    rank_sum_pos = sum(r for r, y in zip(ranks, labels) if y > 0.5)
    n_p, n_n = len(pos), len(neg)
    return (rank_sum_pos - n_p * (n_p + 1) / 2.0) / (n_p * n_n)


def _spearman(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return float("nan")

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 1e-12 else float("nan")


def run_one(task: tuple) -> dict:
    idx, seed, deck, macro_sd, battle_sd, critic_sd, sims, mode, loadout = task
    macro_net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4)
    macro_net.load_state_dict(macro_sd)
    macro_net.eval()
    battle_net = EntityTransformer(action_dim=76)
    battle_net.load_state_dict(battle_sd)
    battle_net.eval()
    critic = MacroCritic(obs_dim=423, aux_dim=4)
    critic.load_state_dict(critic_sd)
    critic.eval()

    seen: list[tuple[int, list[float]]] = []   # (floor, obs as list) -- floors >= 51 only

    def hook(ev: dict):
        # Pure observer: returning None keeps the sampled action.
        if int(ev.get("floor", 0)) >= 51:
            seen.append((int(ev["floor"]), [float(x) for x in ev["obs"]]))
        return None

    g = play_coevolve_game(
        seed=seed, macro_net=macro_net, battle_net=battle_net,
        macro_critic=critic, train=False, mcts_sims=sims, eval_mode=mode,
        jump_act4=True, initial_deck=deck, loadout=loadout, macro_hook=hook,
    )

    p_series: list[list[float]] = []
    if seen:
        batch = torch.tensor([o for _, o in seen], dtype=torch.float32)
        with torch.no_grad():
            p = critic.predict_boss_survival(batch)
        p = p[:, :4] if (p.dim() == 2 and p.shape[1] >= 4) else p.unsqueeze(-1)
        p_series = [[float(v) for v in row] for row in p.cpu().tolist()]

    return {
        "idx": idx, "seed": seed, "floor": g["floor"], "win": bool(g["win"]),
        "entry_floor": seen[0][0] if seen else None,
        "entry_p": p_series[0] if p_series else None,
        "p_series": p_series,
        "n_states": len(p_series),
        "phase": g.get("phase", ""),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Probe the PBRS potential's discrimination")
    ap.add_argument("--games-per-loadout", type=int, default=6)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--mode", default="search", choices=["pure", "search"])
    ap.add_argument("--pool", default=os.path.join(ROOT, "data/act3_loadouts.pt"))
    ap.add_argument("--champion-path", default=os.path.join(ROOT, "checkpoints/coevolution/champion_decks.json"))
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "scratch/ep3/latest_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "scratch/ep3/latest_battle.pt"))
    ap.add_argument("--phi-coef", type=float, default=3.0)
    ap.add_argument("--dump", default="", help="write the per-game rows to JSON")
    args = ap.parse_args()

    ck_m = torch.load(args.macro_path, map_location="cpu", weights_only=False)
    ck_m = graft_legacy_weights(ck_m, target_obs_dim=423, target_aux_dim=4)
    macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]
    critic_sd = ck_m.get("critic")
    if critic_sd is None:
        raise SystemExit("macro checkpoint has no critic state -- cannot probe P_aux")
    ck_b = torch.load(args.battle_path, map_location="cpu", weights_only=False)
    battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]

    raw = torch.load(args.pool, map_location="cpu", weights_only=False)
    pool = list(raw.get("loadouts", raw)) if isinstance(raw, dict) else list(raw)
    pool = [x for x in pool if isinstance(x, dict)]
    with open(args.champion_path, encoding="utf-8") as f:
        decks = json.load(f)["champions"]
    print(f"[PROBE] pool={args.pool} ({len(pool)} loadouts) | {args.games_per_loadout} games each "
          f"| mode={args.mode} sims={args.sims} | phi_coef={args.phi_coef}")

    tasks = []
    for li, lo in enumerate(pool):
        lo = dict(lo)
        lo["hp"] = int(lo.get("max_hp") or lo.get("hp") or 80)   # real Act-4 entry is full HP
        deck = None
        if not lo.get("deck"):
            deck = decks[li % len(decks)]
        else:
            deck = lo["deck"]
        for k in range(args.games_per_loadout):
            tasks.append((li, 20264101 + li * 37 + k * 3, deck, macro_sd, battle_sd,
                          critic_sd, args.sims, args.mode, lo))

    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_one, tasks)):
            rows.append(r)
            ep = r["entry_p"]
            print(f"[{i+1:03d}/{len(tasks)}] lo#{r['idx']:02d} floor={r['floor']:2d} win={int(r['win'])} "
                  f"entry_p={['%.4f' % v for v in ep] if ep else None} states={r['n_states']}", flush=True)

    # ---- aggregate ------------------------------------------------------
    print("\n" + "=" * 78)
    n = len(rows)
    wins = sum(r["win"] for r in rows)
    print(f"[HEART] epoch-measured win rate: {wins}/{n} = {wins / max(1, n) * 100:.1f}%")

    with_p = [r for r in rows if r["entry_p"]]
    print(f"[HEART] games with an Act-4 macro state captured: {len(with_p)}/{n}")
    if with_p:
        for dim, name in enumerate(["act1", "act2", "act3", "heart"]):
            vals = [r["entry_p"][dim] for r in with_p]
            print(f"  P_aux[{dim}] ({name:5s}) at Act-4 entry: "
                  f"mean {statistics.mean(vals):.4f} | p10 {sorted(vals)[len(vals)//10]:.4f} "
                  f"| p50 {statistics.median(vals):.4f} | p90 {sorted(vals)[min(len(vals)-1, len(vals)*9//10)]:.4f} "
                  f"| min {min(vals):.4f} | max {max(vals):.4f}")
        heart_p = [r["entry_p"][3] for r in with_p]
        labels = [1.0 if r["win"] else 0.0 for r in with_p]
        auc = _auc(heart_p, labels)
        print(f"\n[PBRS] discrimination at Act-4 entry (PER GAME): "
              f"AUC(P_aux[3] -> win) = {auc:.3f}   (0.5 = blind)")
        # Per-loadout aggregation (the decision-relevant unit: which deck do I build?)
        by_lo: dict[int, list[dict]] = {}
        for r in with_p:
            by_lo.setdefault(r["idx"], []).append(r)
        lo_p, lo_w = [], []
        print("\n[PBRS] per-loadout (entry P_aux[3] vs realised win rate):")
        for li in sorted(by_lo):
            rs = by_lo[li]
            mp = statistics.mean(r["entry_p"][3] for r in rs)
            wr = sum(r["win"] for r in rs) / len(rs)
            lo_p.append(mp)
            lo_w.append(wr)
            print(f"  lo#{li:02d}: P_aux[3]={mp:.4f}  win={sum(r['win'] for r in rs)}/{len(rs)} "
                  f"({wr*100:5.1f}%)  entry_hp={rs[0]['entry_floor']}")
        print(f"\n[PBRS] Spearman(P_aux[3], per-loadout win rate) = {_spearman(lo_p, lo_w):.3f} "
              f"(n={len(lo_p)} loadouts)")
        # Calibration: bin by predicted probability.
        print("\n[PBRS] calibration (predicted vs realised), per game:")
        order = sorted(with_p, key=lambda r: r["entry_p"][3])
        nb = 4
        for b in range(nb):
            chunk = order[b * len(order) // nb:(b + 1) * len(order) // nb]
            if not chunk:
                continue
            pred = statistics.mean(r["entry_p"][3] for r in chunk)
            real = sum(r["win"] for r in chunk) / len(chunk)
            print(f"  bin{b+1}: predicted {pred:.4f} | realised {real*100:5.1f}%  (n={len(chunk)})")

        # Shaping magnitude, relative to the floor reward it is supposed to augment.
        deltas = []
        for r in with_p:
            ps = [row[3] for row in r["p_series"]]
            phis = [args.phi_coef * v for v in ps]
            for a, b in zip(phis, phis[1:]):
                deltas.append(abs(GAMMA * b - a))
        if deltas:
            md = statistics.mean(deltas)
            print(f"\n[PBRS] per-step shaping |g*phi(s')-phi(s)|: mean {md:.5f} | "
                  f"p90 {sorted(deltas)[int(len(deltas)*0.9)]:.5f} | max {max(deltas):.5f}")
            print(f"[PBRS] reference: floor reward per step = {FLOOR_STEP:.5f} "
                  f"-> shaping is {md / FLOOR_STEP * 100:.1f}% of it")

    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            json.dump([{k: v for k, v in r.items() if k != "p_series"} for r in rows], f, indent=1)
        print(f"\n[PROBE] wrote {args.dump}")


if __name__ == "__main__":
    main()
