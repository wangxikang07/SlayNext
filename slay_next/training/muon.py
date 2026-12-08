"""Hybrid Muon + Adam optimizer and non-finite guarded stepping.

Adapted from AlphaDefect (`python/sts2rl/muon.py`, MIT):
- Hidden 2D Linear weights (with min(shape) >= min_dim, excluding final output
  layers of nn.Sequential heads) and MultiheadAttention in_proj_weight (split
  into Q, K, V blocks) are updated via Nesterov momentum + 5-step bfloat16
  Newton-Schulz orthogonalization scaled by `0.2 * sqrt(max(m, n))`.
- Embeddings, 1D parameters, LayerNorms, small projections, and output heads stay
  on fused Adam (`eps=1e-5`, `weight_decay=0.0`).
- `guarded_opt_step` / `HybridMuonAdam.guarded_step` skip both Muon and Adam
  updates whenever global gradient norm is non-finite (NaN/Inf), leaving
  parameters and momentum buffers untouched.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Iterable

import torch
from torch import nn


def _make_adam(params: list[nn.Parameter] | list[dict], device: torch.device | str | None, lr: float, eps: float = 1e-5, weight_decay: float = 0.0):
    dev_type = getattr(device, "type", str(device or "")).lower()
    if dev_type.startswith("cuda") and torch.cuda.is_available():
        try:
            return torch.optim.AdamW(params, lr=lr, eps=eps, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, lr=lr, eps=eps, weight_decay=weight_decay)


def select_muon_params(
    net: nn.Module,
    min_dim: int = 64,
    exclude_prefixes: tuple[str, ...] = (
        "fh_",
        "asc_film_",
        "bind_pw_out",
        "move_out",
        "encoder.asc_film_",
        "encoder.bind_pw_mlp.2",
        "encoder.move_mlp.2",
        "encoder.domain_aux.",
    ),
) -> list[tuple[str, nn.Parameter, int]]:
    """Return `[(name, param, split_chunks)]` for hidden 2D matrices managed by Muon.

    Excludes:
    - All Embeddings, 1D parameters, LayerNorms, biases, and scalars.
    - Final `nn.Linear` of every `nn.Sequential` module (head outputs / projections).
    - Matrices with `min(weight.shape) < min_dim`.
    """
    last_seq_linears: set[str] = set()
    for mod_name, mod in net.named_modules():
        if isinstance(mod, nn.Sequential):
            lin_names = [
                f"{mod_name}.{child_name}" if mod_name else child_name
                for child_name, child in mod.named_children()
                if isinstance(child, nn.Linear)
            ]
            if lin_names:
                last_seq_linears.add(lin_names[-1])

    selected: list[tuple[str, nn.Parameter, int]] = []
    seen_ids: set[int] = set()
    for mod_name, mod in net.named_modules():
        if any(mod_name.startswith(pref) for pref in exclude_prefixes):
            continue
        if isinstance(mod, nn.MultiheadAttention) and mod.in_proj_weight is not None and mod.in_proj_weight.requires_grad:
            p = mod.in_proj_weight
            if p.dim() == 2 and p.shape[0] % 3 == 0 and min(p.shape[0] // 3, p.shape[1]) >= min_dim:
                if id(p) not in seen_ids:
                    seen_ids.add(id(p))
                    selected.append((f"{mod_name}.in_proj_weight", p, 3))
        elif isinstance(mod, nn.Linear) and mod_name not in last_seq_linears and mod.weight.requires_grad:
            p = mod.weight
            if p.dim() == 2 and min(p.shape) >= min_dim and id(p) not in seen_ids:
                seen_ids.add(id(p))
                selected.append((f"{mod_name}.weight", p, 1))
    return selected


_COMPILED_ORTH_FN = None


def orthogonalize(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step Newton-Schulz iteration approximating the nearest orthogonal matrix U*V^T.

    Runs in bfloat16 on CUDA/accelerator devices and in float32 on CPU (consumer x86 CPUs
    without AVX-512 BF16 emulate bfloat16 matmul in scalar code ~130-145x slower than float32).
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float() if g.device.type == "cpu" else g.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if tall else x


def enable_compiled_orthogonalize(mode: str = "default") -> bool:
    """Enable TorchInductor fusion on Muon's 5-step bfloat16 Newton-Schulz kernel."""
    global _COMPILED_ORTH_FN
    if not hasattr(torch, "compile"):
        return False
    try:
        _COMPILED_ORTH_FN = torch.compile(orthogonalize, dynamic=False, mode=mode)
        return True
    except Exception:
        _COMPILED_ORTH_FN = None
        return False


def disable_compiled_orthogonalize() -> None:
    global _COMPILED_ORTH_FN
    _COMPILED_ORTH_FN = None


class Muon:
    """Momentum Orthogonalized Update for batched 2D hidden matrices."""

    def __init__(
        self,
        items: list[tuple[str, nn.Parameter, int]],
        lr: float,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        rms: float = 0.2,
        weight_decay: float = 0.0,
    ) -> None:
        self.items = list(items)
        self.params = [p for _, p, _ in self.items]
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.rms = float(rms)
        self.weight_decay = float(weight_decay)
        self.buf: dict[str, torch.Tensor] = {
            name: torch.zeros_like(p, dtype=torch.float32) for name, p, _ in self.items
        }
        self.by_shape: dict[tuple[int, int], list[tuple[str, nn.Parameter, int]]] = defaultdict(list)
        for name, p, k in self.items:
            self.by_shape[(p.shape[0] // k, p.shape[1])].append((name, p, k))

    def init_from_adam(self, opt: torch.optim.Optimizer) -> int:
        """Warm-start momentum buffers from an existing Adam optimizer's `exp_avg`."""
        n_ok = 0
        for name, p, _ in self.items:
            st = opt.state.get(p) or {}
            m = st.get("exp_avg")
            if m is not None and m.shape == p.shape:
                self.buf[name].copy_(m.float())
                n_ok += 1
        return n_ok

    @torch.no_grad()
    def step(self, ok: torch.Tensor | None = None) -> None:
        """Apply one Muon update across all shaped buckets when `ok` is finite/truthy."""
        if not self.items:
            return
        if ok is None:
            mu = self.momentum
            for (m, n), bucket in self.by_shape.items():
                active = [item for item in bucket if item[1].grad is not None]
                if not active:
                    continue
                ps = [p for _name, p, _k in active]
                grads_f = [p.grad.float() for p in ps]
                bufs = [self.buf[name] for name, _p, _k in active]
                torch._foreach_lerp_(bufs, grads_f, 1.0 - mu)
                upds = torch._foreach_lerp(grads_f, bufs, mu) if self.nesterov else bufs
                orth_fn = _COMPILED_ORTH_FN if (_COMPILED_ORTH_FN is not None and upds[0].is_cuda) else orthogonalize
                orth = orth_fn(torch.cat([u.view(k, m, n) for u, (_n, _p, k) in zip(upds, active)], dim=0), steps=self.ns_steps)
                step_scale_f = -self.lr * self.rms * (max(m, n) ** 0.5)
                off = 0
                ups_p: list[torch.Tensor] = []
                for _name, p, k in active:
                    ups_p.append(orth[off : off + k].reshape(p.shape).to(p.dtype))
                    off += k
                if self.weight_decay > 0.0:
                    torch._foreach_mul_(ps, 1.0 - self.lr * self.weight_decay)
                torch._foreach_add_(ps, ups_p, alpha=step_scale_f)
            return
        okf = ok.to(device=self.params[0].device, dtype=torch.float32)
        if okf.numel() == 1 and float(okf.item()) == 0.0:
            return
        mu = self.momentum
        for (m, n), bucket in self.by_shape.items():
            active = [item for item in bucket if item[1].grad is not None]
            if not active:
                continue
            us = []
            for name, p, k in active:
                g = torch.nan_to_num(p.grad.float(), nan=0.0, posinf=0.0, neginf=0.0)
                buf = self.buf[name]
                buf.lerp_(g, okf * (1.0 - mu))
                upd = g.lerp(buf, mu) if self.nesterov else buf
                us.append(upd.view(k, m, n))
            orth_fn = _COMPILED_ORTH_FN if (_COMPILED_ORTH_FN is not None and us[0].is_cuda) else orthogonalize
            orth = orth_fn(torch.cat(us, dim=0), steps=self.ns_steps)
            step_scale = okf * (-self.lr * self.rms * (max(m, n) ** 0.5))
            wd_scale = (1.0 - okf * (self.lr * self.weight_decay)) if self.weight_decay > 0.0 else None
            off = 0
            for _name, p, k in active:
                if wd_scale is not None:
                    p.mul_(wd_scale.to(p.dtype))
                p.add_(orth[off : off + k].reshape(p.shape).to(p.dtype) * step_scale.to(p.dtype))
                off += k

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def state_dict(self) -> dict:
        return {
            "buf": {name: b.detach().cpu().clone() for name, b in self.buf.items()},
            "lr": float(self.lr),
            "momentum": float(self.momentum),
            "nesterov": bool(self.nesterov),
            "ns_steps": int(self.ns_steps),
            "rms": float(self.rms),
            "weight_decay": float(self.weight_decay),
        }

    def load_state_dict(self, sd: dict) -> int:
        n_ok = 0
        for name, b in (sd.get("buf") or {}).items():
            if name in self.buf and self.buf[name].shape == b.shape:
                self.buf[name].copy_(b.to(self.buf[name].device))
                n_ok += 1
        return n_ok


class HybridMuonAdam(torch.optim.Optimizer):
    """Combined PyTorch Optimizer: Muon for hidden 2D weights, Adam for everything else."""

    def __init__(
        self,
        net: nn.Module,
        adam_lr: float = 1e-4,
        muon_lr: float | None = None,
        min_dim: int = 64,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        rms: float = 0.2,
        adam_eps: float = 1e-5,
        weight_decay: float = 0.0,
        muon_wd: float = 0.0,
        device: torch.device | str | None = None,
        exclude_adam_prefixes: tuple[str, ...] = (),
        head_lr_scale_prefixes: tuple[str, ...] = (),
        head_lr_scale: float = 1.0,
    ) -> None:
        eff_muon_lr = float(adam_lr if (muon_lr is None or float(muon_lr) <= 0.0) else muon_lr)
        muon_items = select_muon_params(net, min_dim=min_dim)
        muon_param_ids = {id(p) for _, p, _ in muon_items}
        no_decay_mod_ids: set[int] = set()
        linear_weight_ids: set[int] = set()
        for mod in net.modules():
            if isinstance(mod, nn.Embedding) or "norm" in type(mod).__name__.lower():
                for mp in mod.parameters(recurse=False):
                    no_decay_mod_ids.add(id(mp))
            elif isinstance(mod, nn.Linear) and getattr(mod, "weight", None) is not None:
                linear_weight_ids.add(id(mod.weight))
        adam_named = [
            (name, p)
            for name, p in net.named_parameters()
            if p.requires_grad
            and id(p) not in muon_param_ids
            and not any(name.startswith(pref) for pref in exclude_adam_prefixes)
        ]
        adam_params = [p for _, p in adam_named]
        eff_head_lr_scale = float(head_lr_scale)
        use_head_lr_split = bool(head_lr_scale_prefixes) and abs(eff_head_lr_scale - 1.0) > 1e-6

        def _is_scaled_head(name: str) -> bool:
            return use_head_lr_split and any(name.startswith(pref) for pref in head_lr_scale_prefixes)

        groups: list[dict] = []
        self._adam_unsplit_map: list[list[tuple[int, int]]] = []
        self._adam_unsplit_group_sizes: list[int] = []
        if adam_named:
            if float(weight_decay) > 0.0:
                adam_decay_items: list[tuple[str, nn.Parameter]] = []
                adam_no_decay_items: list[tuple[str, nn.Parameter]] = []
                for name, p in adam_named:
                    lname = name.lower()
                    if (
                        id(p) in no_decay_mod_ids
                        or id(p) not in linear_weight_ids
                        or p.ndim < 2
                        or "emb" in lname
                        or "norm" in lname
                        or "bias" in lname
                    ):
                        adam_no_decay_items.append((name, p))
                    else:
                        adam_decay_items.append((name, p))
                unsplit_lists = [x for x in (adam_decay_items, adam_no_decay_items) if x]
                for ug_idx, items_list in enumerate(unsplit_lists):
                    self._adam_unsplit_group_sizes.append(len(items_list))
                    is_decay_grp = items_list is adam_decay_items
                    wd_val = float(weight_decay) if is_decay_grp else 0.0
                    wd_label = "decay" if is_decay_grp else "no_decay"
                    std_ps: list[nn.Parameter] = []
                    std_map: list[tuple[int, int]] = []
                    hd_ps: list[nn.Parameter] = []
                    hd_map: list[tuple[int, int]] = []
                    for u_pos, (nm, prm) in enumerate(items_list):
                        if _is_scaled_head(nm):
                            hd_ps.append(prm)
                            hd_map.append((ug_idx, u_pos))
                        else:
                            std_ps.append(prm)
                            std_map.append((ug_idx, u_pos))
                    if std_ps:
                        groups.append(
                            {
                                "params": std_ps,
                                "lr": float(adam_lr),
                                "lr_scale": 1.0,
                                "weight_decay": wd_val,
                                "role": "adam",
                                "wd_group": wd_label,
                            }
                        )
                        self._adam_unsplit_map.append(std_map)
                    if hd_ps:
                        groups.append(
                            {
                                "params": hd_ps,
                                "lr": float(adam_lr) * eff_head_lr_scale,
                                "lr_scale": eff_head_lr_scale,
                                "weight_decay": wd_val,
                                "role": "adam",
                                "wd_group": wd_label,
                            }
                        )
                        self._adam_unsplit_map.append(hd_map)
            else:
                self._adam_unsplit_group_sizes.append(len(adam_named))
                std_ps = []
                std_map = []
                hd_ps = []
                hd_map = []
                for u_pos, (nm, prm) in enumerate(adam_named):
                    if _is_scaled_head(nm):
                        hd_ps.append(prm)
                        hd_map.append((0, u_pos))
                    else:
                        std_ps.append(prm)
                        std_map.append((0, u_pos))
                if std_ps:
                    groups.append(
                        {"params": std_ps, "lr": float(adam_lr), "lr_scale": 1.0, "weight_decay": 0.0, "role": "adam"}
                    )
                    self._adam_unsplit_map.append(std_map)
                if hd_ps:
                    groups.append(
                        {
                            "params": hd_ps,
                            "lr": float(adam_lr) * eff_head_lr_scale,
                            "lr_scale": eff_head_lr_scale,
                            "weight_decay": 0.0,
                            "role": "adam",
                        }
                    )
                    self._adam_unsplit_map.append(hd_map)
        if muon_items:
            groups.append({"params": [p for _, p, _ in muon_items], "lr": eff_muon_lr, "role": "muon"})
        if not groups:
            raise ValueError("HybridMuonAdam received no trainable parameters")

        super().__init__(groups, {"lr": float(adam_lr)})

        self.net = net
        self.muon = Muon(
            muon_items,
            lr=eff_muon_lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            rms=rms,
            weight_decay=float(muon_wd),
        )

        self._adam_group_indices: list[int] = []
        self._adam_group_wds: list[float] = []
        self._adam_group_lr_scales: list[float] = []
        self._adam_group_idx: int | None = None
        self._muon_group_idx: int | None = None
        for idx, g in enumerate(self.param_groups):
            if g.get("role") == "adam":
                self._adam_group_indices.append(idx)
                self._adam_group_wds.append(float(g.get("weight_decay", 0.0)))
                self._adam_group_lr_scales.append(float(g.get("lr_scale", 1.0)))
                if self._adam_group_idx is None:
                    self._adam_group_idx = idx
            elif g.get("role") == "muon":
                self._muon_group_idx = idx

        self.adam: torch.optim.Optimizer | None = None
        if adam_params:
            if device is None:
                device = adam_params[0].device
            adam_groups = [
                {
                    "params": list(self.param_groups[g_idx]["params"]),
                    "lr": float(self.param_groups[g_idx]["lr"]),
                    "weight_decay": float(self.param_groups[g_idx].get("weight_decay", 0.0)),
                }
                for g_idx in self._adam_group_indices
            ]
            self.adam = _make_adam(
                adam_groups,
                device=device,
                lr=float(adam_lr),
                eps=adam_eps,
                weight_decay=float(weight_decay),
            )
            # Share the exact group dicts with self.adam so LR schedulers update AdamW directly.
            for k, g_idx in enumerate(self._adam_group_indices):
                self.adam.param_groups[k]["role"] = "adam"
                if k < len(self._adam_group_wds):
                    self.adam.param_groups[k]["weight_decay"] = self._adam_group_wds[k]
                if k < len(self._adam_group_lr_scales):
                    self.adam.param_groups[k]["lr_scale"] = self._adam_group_lr_scales[k]
                if "wd_group" in self.param_groups[g_idx]:
                    self.adam.param_groups[k]["wd_group"] = self.param_groups[g_idx]["wd_group"]
                self.param_groups[g_idx] = self.adam.param_groups[k]

    @torch.no_grad()
    def step(self, closure=None, *, ok: torch.Tensor | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if ok is not None and ok.numel() == 1 and float(ok.item()) == 0.0:
            return loss
        if self._muon_group_idx is not None:
            self.muon.lr = float(self.param_groups[self._muon_group_idx]["lr"])
            self.muon.step(ok=ok)
        if self.adam is not None:
            self.adam.step()
        return loss

    @torch.no_grad()
    def guarded_step(self, max_norm: float = 1.0, scaler=None) -> tuple[float, bool]:
        """Clip global gradients and apply step only if total gradient norm is finite."""
        return guarded_opt_step(self.net, self, max_norm=max_norm, scaler=scaler)

    def state_dict(self) -> dict:
        return {
            "adam": self.adam.state_dict() if self.adam is not None else None,
            "muon": self.muon.state_dict(),
            "param_group_lrs": [float(g["lr"]) for g in self.param_groups],
            "param_group_roles": [str(g.get("role", "")) for g in self.param_groups],
        }

    @torch.no_grad()
    def reset_params_by_prefix(self, prefixes: tuple[str, ...]) -> int:
        """Clear both Adam state and Muon momentum buffers for parameters matching `prefixes`."""
        n_reset = 0
        for name, p in self.net.named_parameters():
            if any(name.startswith(pref) for pref in prefixes):
                n_reset += 1
                if self.adam is not None:
                    self.adam.state.pop(p, None)
                if name in self.muon.buf:
                    self.muon.buf[name].zero_()
        return n_reset

    def load_state_dict(self, state_dict: dict) -> None:
        if not isinstance(state_dict, dict):
            return
        if self.adam is not None and state_dict.get("adam") is not None:
            adam_sd_in = state_dict["adam"]
            adam_sd = adam_sd_in
            if isinstance(adam_sd_in, dict):
                saved_groups = adam_sd_in.get("param_groups") or []
                saved_state = adam_sd_in.get("state") or {}
                cur_groups = self.adam.param_groups
                if len(saved_groups) == len(cur_groups) and all(
                    len(sg.get("params") or []) == len(cg.get("params") or [])
                    for sg, cg in zip(saved_groups, cur_groups)
                ):
                    clean_state = {}
                    dropped_any = False
                    for sg, cg in zip(saved_groups, cur_groups):
                        for pid, p_cur in zip(sg.get("params") or [], cg.get("params") or []):
                            st = saved_state.get(pid)
                            if st is None:
                                continue
                            exp_avg = st.get("exp_avg") if isinstance(st, dict) else None
                            exp_sq = st.get("exp_avg_sq") if isinstance(st, dict) else None
                            if (
                                (isinstance(exp_avg, torch.Tensor) and exp_avg.shape != p_cur.shape)
                                or (isinstance(exp_sq, torch.Tensor) and exp_sq.shape != p_cur.shape)
                            ):
                                dropped_any = True
                                continue
                            clean_state[pid] = st
                    if dropped_any:
                        adam_sd = {**adam_sd_in, "state": clean_state}
                elif (
                    self._adam_unsplit_map
                    and len(saved_groups) == len(self._adam_unsplit_group_sizes)
                    and [len(sg.get("params") or []) for sg in saved_groups] == self._adam_unsplit_group_sizes
                ):
                    cur_base_sd = self.adam.state_dict()
                    clean_state = {}
                    for g_i, cg_sd in enumerate(cur_base_sd["param_groups"]):
                        for p_i, cur_pid in enumerate(cg_sd.get("params") or []):
                            ug_idx, u_pos = self._adam_unsplit_map[g_i][p_i]
                            saved_pid = (saved_groups[ug_idx].get("params") or [])[u_pos]
                            st = saved_state.get(saved_pid)
                            if st is None:
                                continue
                            p_cur = cur_groups[g_i]["params"][p_i]
                            exp_avg = st.get("exp_avg") if isinstance(st, dict) else None
                            exp_sq = st.get("exp_avg_sq") if isinstance(st, dict) else None
                            if (
                                (isinstance(exp_avg, torch.Tensor) and exp_avg.shape != p_cur.shape)
                                or (isinstance(exp_sq, torch.Tensor) and exp_sq.shape != p_cur.shape)
                            ):
                                continue
                            clean_state[cur_pid] = st
                    adam_sd = {"state": clean_state, "param_groups": cur_base_sd["param_groups"]}
            try:
                self.adam.load_state_dict(adam_sd)
            except ValueError:
                # Parameter/group count mismatch on structural warmstart (e.g. --use-proto-pool
                # or 2-group -> 3-group weight-decay split): keep fresh Adam moments while
                # still preserving name-keyed Muon momentum below.
                pass
            for k, g_idx in enumerate(self._adam_group_indices):
                self.adam.param_groups[k]["role"] = "adam"
                if k < len(self._adam_group_wds):
                    self.adam.param_groups[k]["weight_decay"] = self._adam_group_wds[k]
                if k < len(self._adam_group_lr_scales):
                    self.adam.param_groups[k]["lr_scale"] = self._adam_group_lr_scales[k]
                if "wd_group" in self.param_groups[g_idx]:
                    self.adam.param_groups[k]["wd_group"] = self.param_groups[g_idx]["wd_group"]
                self.param_groups[g_idx] = self.adam.param_groups[k]
        if state_dict.get("muon") is not None:
            self.muon.load_state_dict(state_dict["muon"])
        lrs = state_dict.get("param_group_lrs")
        if isinstance(lrs, list) and len(lrs) > 0:
            if len(lrs) == len(self.param_groups):
                for g, lr_val in zip(self.param_groups, lrs):
                    g["lr"] = float(lr_val)
            else:
                roles = state_dict.get("param_group_roles")
                old_adam_lr: float | None = None
                old_muon_lr: float | None = None
                if isinstance(roles, list) and len(roles) == len(lrs):
                    for role_val, lr_val in zip(roles, lrs):
                        if role_val == "adam" and old_adam_lr is None:
                            old_adam_lr = float(lr_val)
                        elif role_val == "muon" and old_muon_lr is None:
                            old_muon_lr = float(lr_val)
                else:
                    if len(lrs) == 2:
                        old_adam_lr = float(lrs[0])
                        old_muon_lr = float(lrs[1])
                    elif len(lrs) == 3:
                        old_adam_lr = float(lrs[0])
                        old_muon_lr = float(lrs[2])
                    else:
                        old_adam_lr = float(lrs[0])
                        old_muon_lr = float(lrs[-1])
                if old_adam_lr is not None:
                    for g_idx in self._adam_group_indices:
                        self.param_groups[g_idx]["lr"] = old_adam_lr * float(self.param_groups[g_idx].get("lr_scale", 1.0))
                if old_muon_lr is not None and self._muon_group_idx is not None:
                    self.param_groups[self._muon_group_idx]["lr"] = old_muon_lr
            if self._muon_group_idx is not None:
                self.muon.lr = float(self.param_groups[self._muon_group_idx]["lr"])


def _iter_active_params(params_or_model: nn.Module | Iterable[nn.Parameter]) -> list[nn.Parameter]:
    if isinstance(params_or_model, nn.Module):
        return [p for p in params_or_model.parameters() if p.requires_grad and p.grad is not None]
    out: list[nn.Parameter] = []
    for item in params_or_model:
        if isinstance(item, nn.Module):
            out.extend(p for p in item.parameters() if p.requires_grad and p.grad is not None)
        elif isinstance(item, nn.Parameter) and item.requires_grad and item.grad is not None:
            out.append(item)
    return out


def guarded_opt_step(
    params_or_model: nn.Module | Iterable[nn.Parameter] | Iterable[nn.Module],
    opt: torch.optim.Optimizer,
    max_norm: float = 1.0,
    scaler=None,
) -> tuple[float, bool]:
    """Unscale (if GradScaler), clip gradients, and skip optimizer step on NaN/Inf gradients.

    Returns `(total_grad_norm, skipped_nonfinite)`.
    """
    if scaler is not None:
        scaler.unscale_(opt)
    params = _iter_active_params(params_or_model)
    if not params:
        return 0.0, False
    total_norm_t = torch.nn.utils.clip_grad_norm_(params, float(max_norm))
    total_norm = float(total_norm_t.item())
    is_finite = math.isfinite(total_norm)

    if scaler is not None:
        # GradScaler.step automatically skips opt.step() when found_inf is recorded.
        scaler.step(opt)
        scaler.update()
        return total_norm, (not is_finite)

    if not is_finite:
        opt.zero_grad(set_to_none=True)
        return total_norm, True

    opt.step()
    return total_norm, False


def build_training_optimizers(macro_net, macro_critic, battle_net, args, device, make_fused_adam_fn):
    """Build (opt_macro, opt_critic, opt_battle) supporting HybridMuonAdam or fused Adam/AdamW."""
    macro_opt_kind = str(getattr(args, "macro_optimizer", "adam") or "adam")
    battle_opt_kind = str(getattr(args, "battle_optimizer", "adam") or "adam")
    if macro_opt_kind == "muon":
        m_muon_raw = float(getattr(args, "macro_muon_lr", 0.0) or 0.0)
        m_muon_lr = m_muon_raw if m_muon_raw > 0.0 else float(args.macro_lr) * 5.0
        opt_macro = HybridMuonAdam(
            macro_net, adam_lr=args.macro_lr, muon_lr=m_muon_lr, adam_eps=1e-5, weight_decay=0.0, device=device,
        )
        opt_critic = HybridMuonAdam(
            macro_critic, adam_lr=args.macro_lr * 2.0, muon_lr=m_muon_lr, adam_eps=1e-5, weight_decay=0.0, device=device,
        )
    else:
        opt_macro = make_fused_adam_fn(torch.optim.Adam, macro_net.parameters(), device=device, lr=args.macro_lr)
        opt_critic = make_fused_adam_fn(torch.optim.Adam, macro_critic.parameters(), device=device, lr=args.macro_lr * 2.0)

    if battle_opt_kind == "muon":
        b_muon_raw = float(getattr(args, "battle_muon_lr", 0.0) or 0.0)
        b_muon_lr = b_muon_raw if b_muon_raw > 0.0 else float(args.battle_lr) * 5.0
        opt_battle = HybridMuonAdam(
            battle_net, adam_lr=args.battle_lr, muon_lr=b_muon_lr, adam_eps=1e-5, weight_decay=0.0, device=device,
        )
    else:
        opt_battle = make_fused_adam_fn(
            torch.optim.AdamW, battle_net.parameters(), device=device, lr=args.battle_lr, weight_decay=1e-4,
        )
    return opt_macro, opt_critic, opt_battle


def reset_optimizer_state(opt) -> None:
    """Clear optimizer moment buffers cleanly across Adam and HybridMuonAdam."""
    opt.state.clear()
    if isinstance(opt, HybridMuonAdam):
        if opt.adam is not None:
            opt.adam.state.clear()
        for buf in opt.muon.buf.values():
            buf.zero_()
