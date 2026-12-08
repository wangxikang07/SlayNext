"""Bucketed CUDA Graph inference runners shared across v1 `UnifiedNet` and v2 `UnifiedNetV2`."""
from __future__ import annotations

from typing import Any

import torch

from slay_next.models.v1.config import _PUBLIC_INFER_KEYS


class _BaseCudaGraphRunner:
    """Shared bucket management, zero-alloc staging, and graph-pool capture for small batches."""

    def __init__(
        self,
        net: Any,
        device: torch.device,
        buckets: tuple[int, ...] = (4, 8, 16, 32, 64),
        graph_pool: Any | None = None,
        cap_stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.net = net
        self.device = torch.device(device)
        self.buckets = tuple(sorted(int(b) for b in buckets))
        self._pool = (
            graph_pool
            if graph_pool is not None
            else (torch.cuda.graph_pool_handle() if self.device.type == "cuda" else None)
        )
        self._cap_stream = cap_stream
        self._graphs: dict[Any, tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor], Any]] = {}
        self._disabled = self.device.type != "cuda"

    def invalidate(self) -> None:
        self._graphs.clear()

    def _pick_bucket(self, b: int) -> int | None:
        for k in self.buckets:
            if b <= k:
                return k
        return None

    def _capture_with(
        self,
        bucket: int,
        sample_batch: dict[str, torch.Tensor],
        keys: list[str],
        use_bf16: bool,
        fn: Any,
    ) -> tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor], Any]:
        static_in: dict[str, torch.Tensor] = {}
        b_cur = int(sample_batch["tok_ints"].shape[0])
        with torch.inference_mode():
            for k in keys:
                src = sample_batch[k].detach()
                buf = torch.zeros((bucket, *src.shape[1:]), dtype=src.dtype, device=self.device)
                buf[:b_cur].copy_(src)
                static_in[k] = buf

            self.net.eval()
            cur_stream = torch.cuda.current_stream(self.device)
            is_default = cur_stream == torch.cuda.default_stream(self.device)
            if is_default:
                if self._cap_stream is None:
                    self._cap_stream = torch.cuda.Stream(device=self.device)
                cap_stream = self._cap_stream
                cap_stream.wait_stream(cur_stream)
            else:
                cap_stream = cur_stream
            # Isolate graph warmup and capture from any outer `autocast(cache_enabled=True)` context.
            # Otherwise BF16 weight casts populate the caller's thread-local autocast cache outside the
            # graph pool, get freed when the outer `autocast` block exits, and leave dangling pointers
            # inside the captured CUDA graph (producing NaNs on replay).
            with torch.amp.autocast("cuda", enabled=False):
                with torch.cuda.stream(cap_stream):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16, cache_enabled=False):
                        for _ in range(3):
                            _ = fn(static_in)
                if is_default:
                    cur_stream.wait_stream(cap_stream)

                g = torch.cuda.CUDAGraph()
                static_out: Any = None
                with torch.cuda.graph(
                    g,
                    pool=self._pool,
                    stream=cap_stream,
                    capture_error_mode="thread_local",
                ):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16, cache_enabled=False):
                        static_out = fn(static_in)
                if is_default:
                    cur_stream.wait_stream(cap_stream)
        return g, static_in, static_out

    @staticmethod
    def _replay_entry(
        entry: tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor], Any],
        batch: dict[str, torch.Tensor],
        b: int,
        bucket: int,
    ) -> Any:
        g, static_in, static_out = entry
        for k, buf in static_in.items():
            src = batch[k]
            if b == bucket:
                buf.copy_(src)
            else:
                buf[:b].copy_(src)
                buf[b:].zero_()
        g.replay()
        return static_out


class StaticGraphInference(_BaseCudaGraphRunner):
    """Bucketed CUDA Graph inference runner over `net.forward_static_infer`.

    Eliminates Python/CUDA kernel launch overhead on small-to-medium inference batches
    (IS-Tree / GpuInferServer / rollout). Parameter updates performed in-place (e.g.
    `torch._foreach_copy_`) take effect automatically without re-capturing; structural
    changes (`grow_model`) must call `invalidate()`.
    """

    def __init__(
        self,
        net: Any,
        device: torch.device,
        buckets: tuple[int, ...] = (4, 8, 16, 32, 64),
        graph_pool: Any | None = None,
        cap_stream: Any | None = None,
    ) -> None:
        super().__init__(net, device, buckets=buckets, graph_pool=graph_pool, cap_stream=cap_stream)

    def _capture(
        self,
        bucket: int,
        sample_batch: dict[str, torch.Tensor],
        use_priv: bool,
        has_priv: bool,
        has_pw_mv: bool,
        use_bf16: bool,
    ) -> tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        keys = [k for k in _PUBLIC_INFER_KEYS if has_pw_mv or k not in ("pw_ints", "pw_feats", "mv_ints", "mv_feats")]
        if use_priv and has_priv:
            keys.append("priv_feats")
        return self._capture_with(
            bucket,
            sample_batch,
            keys,
            use_bf16,
            lambda sin: self.net.forward_static_infer(sin, use_priv=use_priv, compute_values=True),
        )

    def __call__(
        self,
        batch: dict[str, torch.Tensor],
        *,
        use_priv: bool = False,
        use_bf16: bool = True,
    ) -> dict[str, torch.Tensor]:
        b = int(batch["tok_ints"].shape[0])
        if b <= 0:
            z0 = torch.empty((0,), dtype=torch.float32, device=self.device)
            n_cands = int(batch["cand_mask"].shape[1]) if "cand_mask" in batch else 76
            out0: dict[str, torch.Tensor] = {
                "logits": torch.empty((0, n_cands), dtype=torch.float32, device=self.device),
                "value": z0,
                "v_pub": z0,
                "v_tactical": z0,
                "v_res": z0,
            }
            if use_priv:
                out0["v_priv"] = z0
            return out0
        bucket = None if (self._disabled or self.net.training) else self._pick_bucket(b)
        if bucket is None:
            with torch.inference_mode(), torch.amp.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=(use_bf16 and self.device.type == "cuda")
            ):
                return self.net(batch, hl_detach=True, use_priv=use_priv, compute_aux=False)

        has_priv = bool(use_priv and ("priv_feats" in batch) and (batch["priv_feats"] is not None))
        has_pw_mv = bool(self.net.use_pw_mv and ("pw_ints" in batch) and ("mv_ints" in batch))
        key = (bucket, bool(use_priv), has_priv, has_pw_mv, bool(use_bf16))
        entry = self._graphs.get(key)
        if entry is None:
            try:
                entry = self._capture(bucket, batch, bool(use_priv), has_priv, has_pw_mv, bool(use_bf16))
                self._graphs[key] = entry
            except Exception:
                self._disabled = True
                with torch.inference_mode(), torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=bool(use_bf16)
                ):
                    return self.net(batch, hl_detach=True, use_priv=use_priv, compute_aux=False)

        with torch.inference_mode():
            static_out = self._replay_entry(entry, batch, b, bucket)
            return {k: v[:b].clone() for k, v in static_out.items()}


class PolicyArgmaxGraphInference(_BaseCudaGraphRunner):
    """Policy-only greedy argmax CUDA Graph runner for MacroVine rollouts (`B <= 64`).

    Skips all value heads and avoids cloning `[B, 76]` logits; shares a single CUDA
    graph memory pool across buckets `(4, 8, 16, 32, 64)`.
    """

    def __init__(
        self,
        net: Any,
        device: torch.device,
        buckets: tuple[int, ...] = (4, 8, 16, 32, 64),
        graph_pool: Any | None = None,
        cap_stream: Any | None = None,
    ) -> None:
        super().__init__(net, device, buckets=buckets, graph_pool=graph_pool, cap_stream=cap_stream)

    def _capture(
        self,
        bucket: int,
        sample_batch: dict[str, torch.Tensor],
        has_pw_mv: bool,
        use_bf16: bool,
    ) -> tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor], torch.Tensor]:
        keys = [k for k in _PUBLIC_INFER_KEYS if has_pw_mv or k not in ("pw_ints", "pw_feats", "mv_ints", "mv_feats")]
        return self._capture_with(
            bucket,
            sample_batch,
            keys,
            use_bf16,
            lambda sin: self.net.forward_static_infer(sin, use_priv=False, compute_values=False)["logits"].argmax(dim=-1),
        )

    def _run_or_fallback(
        self,
        batch: dict[str, torch.Tensor],
        *,
        use_bf16: bool = True,
        as_list: bool = False,
    ) -> torch.Tensor | list[int]:
        b = int(batch["tok_ints"].shape[0])
        if b <= 0:
            return [] if as_list else torch.empty((0,), dtype=torch.long, device=self.device)
        bucket = None if (self._disabled or self.net.training) else self._pick_bucket(b)
        if bucket is not None:
            has_pw_mv = bool(self.net.use_pw_mv and ("pw_ints" in batch) and ("mv_ints" in batch))
            key = (bucket, has_pw_mv, bool(use_bf16))
            entry = self._graphs.get(key)
            if entry is None:
                try:
                    entry = self._capture(bucket, batch, has_pw_mv, bool(use_bf16))
                    self._graphs[key] = entry
                except Exception:
                    self._disabled = True
                    entry = None
            if entry is not None:
                with torch.inference_mode():
                    act_out = self._replay_entry(entry, batch, b, bucket)
                    return act_out[:b].cpu().tolist() if as_list else act_out[:b].clone()

        with torch.inference_mode(), torch.amp.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=(use_bf16 and self.device.type == "cuda")
        ):
            out = self.net(
                batch,
                hl_detach=True,
                use_priv=False,
                compute_aux=False,
                compute_values=False,
            )
            acts = out["logits"][:b].argmax(dim=-1)
            return acts.cpu().tolist() if as_list else acts

    def __call__(
        self,
        batch: dict[str, torch.Tensor],
        *,
        use_bf16: bool = True,
    ) -> torch.Tensor:
        res = self._run_or_fallback(batch, use_bf16=use_bf16, as_list=False)
        assert isinstance(res, torch.Tensor)
        return res

    def run_argmax_list(
        self,
        batch: dict[str, torch.Tensor],
        *,
        use_bf16: bool = True,
    ) -> list[int]:
        res = self._run_or_fallback(batch, use_bf16=use_bf16, as_list=True)
        assert isinstance(res, list)
        return res
