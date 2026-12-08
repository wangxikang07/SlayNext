#!/usr/bin/env python3
"""Offline Snapshot-Ensemble Policy Distillation (AlphaDefect pool_distill pattern).

Distills K historical policy checkpoints (`ckdir/pool/battle_u*.pt` or `macro_u*.pt`)
into one clean student network minimizing:
    L = KL(mean_k pi_k(s) || pi_theta(s)) + value_coef * (V_theta(s) - mean_k V_k(s))^2
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import SIM_VERSION, assert_engine_matches
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.models.macro_scorer import MacroCritic, MacroScorer
from slay_next.training.macro_features import BATTLE_ACTION_DIM, BATTLE_OBS_DIM, INPUT_DIM, OBS_DIM
from slay_next.training.muon import guarded_opt_step


def _masked_kl(target_probs: torch.Tensor, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask > 0.5
    masked = torch.where(valid, logits.float(), torch.full_like(logits, -1e4, dtype=torch.float32))
    log_p = F.log_softmax(masked, dim=-1)
    safe_t = torch.where(valid, target_probs.float().clamp_min(1e-8), torch.ones_like(target_probs, dtype=torch.float32))
    kl = torch.where(valid, target_probs.float() * (torch.log(safe_t) - log_p), torch.zeros_like(log_p))
    return kl.sum(dim=-1).mean()


def load_battle_snapshots(pool_dir: str | Path, device: str | torch.device = "cpu") -> tuple[list[EntityTransformer], dict]:
    paths = sorted(Path(pool_dir).glob("battle_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No battle_*.pt snapshots found in {pool_dir}")
    teachers: list[EntityTransformer] = []
    last_ckpt: dict = {}
    for p in paths:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        sd = ckpt.get("ema") or ckpt.get("model_state_dict") or ckpt
        net = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).to(device)
        net.load_state_dict(sd, strict=True)
        net.eval()
        for param in net.parameters():
            param.requires_grad_(False)
        teachers.append(net)
        last_ckpt = ckpt if isinstance(ckpt, dict) else {}
    return teachers, last_ckpt


def load_macro_snapshots(pool_dir: str | Path, device: str | torch.device = "cpu") -> tuple[list[tuple[MacroScorer, MacroCritic]], dict]:
    paths = sorted(Path(pool_dir).glob("macro_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No macro_*.pt snapshots found in {pool_dir}")
    teachers: list[tuple[MacroScorer, MacroCritic]] = []
    last_ckpt: dict = {}
    for p in paths:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        actor = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).to(device)
        critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).to(device)
        actor.load_state_dict(ckpt.get("ema") or ckpt.get("net") or ckpt, strict=True)
        if isinstance(ckpt, dict) and ckpt.get("critic") is not None:
            critic.load_state_dict(ckpt["critic"], strict=True)
        actor.eval()
        critic.eval()
        for param in actor.parameters():
            param.requires_grad_(False)
        for param in critic.parameters():
            param.requires_grad_(False)
        teachers.append((actor, critic))
        last_ckpt = ckpt if isinstance(ckpt, dict) else {}
    return teachers, last_ckpt


def collect_rollout_datasets(
    macro_actor: MacroScorer,
    battle_actor: EntityTransformer,
    critic: MacroCritic,
    n_games: int,
    seed: int = 20261124,
) -> tuple[tuple[torch.Tensor, torch.Tensor], list[tuple[np.ndarray, list[np.ndarray]]]]:
    """Play pure zero-search games with snapshot actors to gather on-policy distillation states."""
    from slay_next.training.rollout_worker import flatten_battle_traj, play_coevolve_game

    m_cpu = copy.deepcopy(macro_actor).to("cpu").eval()
    b_cpu = copy.deepcopy(battle_actor).to("cpu").eval()
    c_cpu = copy.deepcopy(critic).to("cpu").eval()

    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    macro_items: list[tuple[np.ndarray, list[np.ndarray]]] = []
    for g in range(max(1, int(n_games))):
        res = play_coevolve_game(
            int(seed) + g * 17, m_cpu, b_cpu,
            macro_critic=c_cpu, train=True, mcts_sims=0, temp=1.0,
            teacher_prob=0.0, teacher_prob_act3=0.0, explore_mode="none", explore_eps=0.0,
        )
        fb = flatten_battle_traj(res.get("battle_traj", []), 1)
        if len(fb["obs"]) > 0:
            obs_list.append(fb["obs"])
            mask_list.append(fb["mask"])
        for step in res.get("macro_traj", []):
            if len(step[1]) >= 2:
                macro_items.append((np.asarray(step[0], dtype=np.float32), [np.asarray(d, dtype=np.float32) for d in step[1]]))
    if obs_list:
        b_obs = torch.from_numpy(np.concatenate(obs_list, axis=0))
        b_mask = torch.from_numpy(np.concatenate(mask_list, axis=0))
    else:
        b_obs = torch.zeros((0, BATTLE_OBS_DIM), dtype=torch.float32)
        b_mask = torch.zeros((0, BATTLE_ACTION_DIM), dtype=torch.float32)
    return (b_obs, b_mask), macro_items


def distill_battle_pool(
    teachers: list[EntityTransformer],
    obs: torch.Tensor,
    mask: torch.Tensor,
    out_path: str | Path | None = None,
    base_ckpt: dict | None = None,
    *,
    steps: int = 200,
    lr: float = 3e-4,
    batch_size: int = 256,
    temp: float = 1.0,
    value_coef: float = 0.5,
    device: str | torch.device = "cpu",
) -> tuple[EntityTransformer, dict]:
    if not teachers:
        raise ValueError("teachers must be non-empty")
    n_samples = int(obs.shape[0])
    if n_samples == 0:
        raise ValueError("No battle samples provided for distillation")

    dev = torch.device(device)
    student = copy.deepcopy(teachers[-1]).to(dev)
    for param in student.parameters():
        param.requires_grad_(True)
    teachers_dev = [t.to(dev).eval() for t in teachers]
    inv_temp = 1.0 / max(1e-3, float(temp))

    pi_chunks: list[torch.Tensor] = []
    v_chunks: list[torch.Tensor] = []
    obs_cpu = obs.detach().cpu()
    mask_cpu = mask.detach().cpu()
    with torch.no_grad():
        for i in range(0, n_samples, max(64, batch_size)):
            ob = obs_cpu[i : i + max(64, batch_size)].to(dev)
            mk = mask_cpu[i : i + max(64, batch_size)].to(dev)
            valid = mk > 0.5
            pi_sum = torch.zeros((ob.shape[0], BATTLE_ACTION_DIM), dtype=torch.float32, device=dev)
            v_sum = torch.zeros((ob.shape[0],), dtype=torch.float32, device=dev)
            for t in teachers_dev:
                t_logits, t_val = t(ob)
                t_masked = torch.where(valid, t_logits.float(), torch.full_like(t_logits, -1e4, dtype=torch.float32))
                pi_sum += F.softmax(t_masked * inv_temp, dim=-1)
                v_sum += t_val.float().reshape(-1)
            pi_avg = (pi_sum / float(len(teachers_dev))) * valid.float()
            pi_avg = pi_avg / pi_avg.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            pi_chunks.append(pi_avg.cpu())
            v_chunks.append((v_sum / float(len(teachers_dev))).cpu())
    pi_ens_cpu = torch.cat(pi_chunks, dim=0)
    v_ens_cpu = torch.cat(v_chunks, dim=0)

    def _eval_kl() -> float:
        student.eval()
        tot_kl = 0.0
        with torch.no_grad():
            for i in range(0, n_samples, max(64, batch_size)):
                ob = obs_cpu[i : i + max(64, batch_size)].to(dev)
                mk = mask_cpu[i : i + max(64, batch_size)].to(dev)
                pb = pi_ens_cpu[i : i + max(64, batch_size)].to(dev)
                lg, _ = student(ob)
                tot_kl += float(_masked_kl(pb, lg, mk).item()) * int(ob.shape[0])
        return tot_kl / float(n_samples)

    init_kl = _eval_kl()
    student.train()
    opt = torch.optim.Adam(student.parameters(), lr=float(lr), eps=1e-5)
    mb = min(int(batch_size), n_samples)
    last_loss = 0.0
    for _ in range(int(steps)):
        idx = torch.randint(0, n_samples, (mb,))
        ob = obs_cpu[idx].to(dev)
        mk = mask_cpu[idx].to(dev)
        pb = pi_ens_cpu[idx].to(dev)
        vb = v_ens_cpu[idx].to(dev)
        opt.zero_grad(set_to_none=True)
        lg, val = student(ob)
        loss = _masked_kl(pb, lg, mk) + float(value_coef) * F.mse_loss(val.float().reshape(-1), vb)
        loss.backward()
        guarded_opt_step(student, opt, max_norm=1.0)
        last_loss = float(loss.detach().item())

    final_kl = _eval_kl()
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(base_ckpt or {})
        sd_cpu = {k: v.detach().cpu() for k, v in student.state_dict().items()}
        payload["model_state_dict"] = sd_cpu
        payload["ema"] = copy.deepcopy(sd_cpu)
        payload["sim_version"] = SIM_VERSION
        payload["pool_distilled"] = len(teachers)
        torch.save(payload, out_p)

    return student, {
        "init_kl": float(init_kl),
        "final_kl": float(final_kl),
        "last_loss": float(last_loss),
        "n_samples": int(n_samples),
        "n_teachers": len(teachers),
    }


def distill_macro_pool(
    teachers: list[tuple[MacroScorer, MacroCritic]],
    items: list[tuple[np.ndarray, list]],
    out_path: str | Path | None = None,
    base_ckpt: dict | None = None,
    *,
    steps: int = 200,
    lr: float = 3e-4,
    batch_size: int = 128,
    temp: float = 1.0,
    value_coef: float = 0.5,
    device: str | torch.device = "cpu",
) -> tuple[MacroScorer, MacroCritic, dict]:
    if not teachers:
        raise ValueError("teachers must be non-empty")
    if not items:
        raise ValueError("No macro items provided for distillation")

    dev = torch.device(device)
    actor = copy.deepcopy(teachers[-1][0]).to(dev)
    critic = copy.deepcopy(teachers[-1][1]).to(dev)
    for param in actor.parameters():
        param.requires_grad_(True)
    for param in critic.parameters():
        param.requires_grad_(True)
    teachers_dev = [(a.to(dev).eval(), c.to(dev).eval()) for a, c in teachers]
    inv_temp = 1.0 / max(1e-3, float(temp))

    n_items = len(items)
    obs_all = torch.as_tensor(np.asarray([it[0] for it in items], dtype=np.float32), dtype=torch.float32)

    def _teacher_targets(sl_items: list, obs_sl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            pi_sum = None
            valid_mask = None
            v_sum = torch.zeros((len(sl_items),), dtype=torch.float32, device=dev)
            for ta, tc in teachers_dev:
                sc, vm, _ = ta.score_many_padded(sl_items)
                sc = sc.to(dev).float()
                vm = vm.to(dev)
                masked = sc.masked_fill(~vm, -1e4)
                p_k = F.softmax(masked * inv_temp, dim=-1)
                pi_sum = p_k if pi_sum is None else (pi_sum + p_k)
                valid_mask = vm
                v_sum += tc(obs_sl.to(dev)).float().reshape(-1)
            assert pi_sum is not None and valid_mask is not None
            pi_avg = (pi_sum / float(len(teachers_dev))) * valid_mask.float()
            pi_avg = pi_avg / pi_avg.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return pi_avg, (v_sum / float(len(teachers_dev))), valid_mask

    # Cache minibatches of padded teacher targets for fast distillation.
    cached_batches: list[tuple[list, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    mb = min(int(batch_size), n_items)
    for start in range(0, n_items, mb):
        sl_items = items[start : start + mb]
        ob_sl = obs_all[start : start + mb]
        pi_t, v_t, vm_t = _teacher_targets(sl_items, ob_sl)
        cached_batches.append((sl_items, ob_sl.cpu(), pi_t.cpu(), v_t.cpu(), vm_t.cpu()))

    def _eval_kl() -> float:
        actor.eval()
        tot_kl = 0.0
        with torch.no_grad():
            for sl_items, _ob, pi_cpu, _v, vm_cpu in cached_batches:
                sc, vm_s, _ = actor.score_many_padded(sl_items)
                tot_kl += float(_masked_kl(pi_cpu.to(dev), sc.to(dev), vm_cpu.to(dev).float()).item()) * len(sl_items)
        return tot_kl / float(n_items)

    init_kl = _eval_kl()
    actor.train()
    critic.train()
    opt_a = torch.optim.Adam(actor.parameters(), lr=float(lr), eps=1e-5)
    opt_c = torch.optim.Adam(critic.parameters(), lr=float(lr) * 2.0, eps=1e-5)
    last_loss = 0.0
    for step_i in range(int(steps)):
        sl_items, ob_cpu, pi_cpu, v_cpu, vm_cpu = cached_batches[step_i % len(cached_batches)]
        opt_a.zero_grad(set_to_none=True)
        opt_c.zero_grad(set_to_none=True)
        sc, _vm, _ = actor.score_many_padded(sl_items)
        pred_v = critic(ob_cpu.to(dev)).float().reshape(-1)
        kl_l = _masked_kl(pi_cpu.to(dev), sc.to(dev), vm_cpu.to(dev).float())
        v_l = F.mse_loss(pred_v, v_cpu.to(dev))
        loss = kl_l + float(value_coef) * v_l
        loss.backward()
        guarded_opt_step(actor, opt_a, max_norm=1.0)
        guarded_opt_step(critic, opt_c, max_norm=1.0)
        last_loss = float(loss.detach().item())

    final_kl = _eval_kl()
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(base_ckpt or {})
        a_cpu = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
        c_cpu = {k: v.detach().cpu() for k, v in critic.state_dict().items()}
        payload["net"] = a_cpu
        payload["ema"] = copy.deepcopy(a_cpu)
        payload["critic"] = c_cpu
        payload["sim_version"] = SIM_VERSION
        payload["pool_distilled"] = len(teachers)
        torch.save(payload, out_p)

    return actor, critic, {
        "init_kl": float(init_kl),
        "final_kl": float(final_kl),
        "last_loss": float(last_loss),
        "n_samples": int(n_items),
        "n_teachers": len(teachers),
    }


def main(argv: list[str] | None = None) -> int:
    assert_engine_matches("pool_distill")
    parser = argparse.ArgumentParser(description="Distill a checkpoint snapshot pool into one student policy.")
    parser.add_argument("--kind", required=True, choices=["battle", "macro"])
    parser.add_argument("--pool-dir", required=True, help="Directory holding pool snapshot checkpoints")
    parser.add_argument("--out", required=True, help="Output distilled checkpoint path")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--dataset", type=str, default="", help="Optional pre-collected .pt dataset")
    parser.add_argument("--rollout-games", type=int, default=64, help="Zero-search rollout games when --dataset unset")
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    pool_dir = Path(args.pool_dir)
    if args.kind == "battle":
        teachers, base_ckpt = load_battle_snapshots(pool_dir, device="cpu")
        if args.dataset:
            ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
            obs = torch.as_tensor(ds["obs"], dtype=torch.float32)
            mask = torch.as_tensor(ds["mask"], dtype=torch.float32)
        else:
            macro_paths = sorted(pool_dir.glob("macro_*.pt"))
            m_actor = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
            m_critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
            if macro_paths:
                mc = torch.load(macro_paths[-1], map_location="cpu", weights_only=False)
                m_actor.load_state_dict(mc.get("ema") or mc.get("net") or mc, strict=True)
                if isinstance(mc, dict) and mc.get("critic") is not None:
                    m_critic.load_state_dict(mc["critic"], strict=True)
            (obs, mask), _ = collect_rollout_datasets(m_actor, teachers[-1], m_critic, args.rollout_games, args.seed)
        _, stats = distill_battle_pool(
            teachers, obs, mask, out_path=args.out, base_ckpt=base_ckpt,
            steps=args.steps, lr=args.lr, batch_size=args.batch_size,
            temp=args.temp, value_coef=args.value_coef, device=args.device,
        )
    else:
        teachers, base_ckpt = load_macro_snapshots(pool_dir, device="cpu")
        if args.dataset:
            ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
            items = list(ds["items"] if isinstance(ds, dict) else ds)
        else:
            battle_paths = sorted(pool_dir.glob("battle_*.pt"))
            b_actor = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4)
            if battle_paths:
                bc = torch.load(battle_paths[-1], map_location="cpu", weights_only=False)
                b_actor.load_state_dict(bc.get("ema") or bc.get("model_state_dict") or bc, strict=True)
            _, items = collect_rollout_datasets(teachers[-1][0], b_actor, teachers[-1][1], args.rollout_games, args.seed)
        _, _, stats = distill_macro_pool(
            teachers, items, out_path=args.out, base_ckpt=base_ckpt,
            steps=args.steps, lr=args.lr, batch_size=args.batch_size,
            temp=args.temp, value_coef=args.value_coef, device=args.device,
        )

    print(
        f"[POOL-DISTILL] kind={args.kind} teachers={stats['n_teachers']} samples={stats['n_samples']} "
        f"KL {stats['init_kl']:.5f} -> {stats['final_kl']:.5f} | saved {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
