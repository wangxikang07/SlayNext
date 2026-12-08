"""Fast unit tests for tools/build_component_benches.py & tools/eval_component_benches.py."""
from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sts_rust_engine as sts  # noqa: E402
from slay_next.models.unified_net import UnifiedConfig, UnifiedNet  # noqa: E402
from tools.build_component_benches import build_benches  # noqa: E402
from tools.eval_component_benches import eval_combat_bench, eval_macro_bench  # noqa: E402


def test_component_bench_build_and_eval_smoke(tmp_path: Path) -> None:
    torch.manual_seed(12345)
    ckpt_p = tmp_path / "tiny_unified.pt"
    cfg = UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128, vocab_size=1024, use_pw_mv=True)
    net = UnifiedNet(cfg)
    torch.save({"model_config": cfg.__dict__, "model_state_dict": net.state_dict()}, ckpt_p)

    c_doc, m_doc = build_benches(
        ckpt_p,
        ascension=0,
        seed_base=402000,
        max_runs=8,
        n_combat=4,
        n_macro=4,
        k_rollouts=2,
        device_str="cpu",
    )
    assert len(c_doc["cases"]) >= 2
    assert len(m_doc["cases"]) >= 2

    c_res = eval_combat_bench(sts, net.eval(), torch.device("cpu"), c_doc["cases"][:2], sims=4, skip_search=False)
    assert c_res["n"] == 2
    assert "paired_hp_saved" in c_res

    m_res = eval_macro_bench(sts, net.eval(), torch.device("cpu"), m_doc["cases"][:2])
    assert m_res["n"] == 2
    assert 0.0 <= m_res["top1_agreement"] <= 1.0
