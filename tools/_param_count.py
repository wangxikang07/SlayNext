"""Temporary: measure real parameter counts of the deployed coevolve-100k model."""
import sys
from pathlib import Path
import torch

ROOT = Path(r"c:\made_in_AI\slay")
sys.path.insert(0, str(ROOT / "slay_next"))
sys.path.insert(0, str(ROOT))

from models.entity_transformer import EntityTransformer
from models.macro_scorer import MacroScorer, MacroCritic


def flatten(obj, prefix=""):
    out = {}
    if torch.is_tensor(obj):
        out[prefix] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    return out


def numel(m):
    return sum(p.numel() for p in m.parameters())


def analyze(path):
    print("=" * 72)
    print("FILE:", path.name, f"({path.stat().st_size/1e6:.2f} MB on disk)")
    obj = torch.load(path, map_location="cpu", weights_only=False)
    print("top-level type:", type(obj).__name__)
    if isinstance(obj, dict):
        print("top-level keys:", list(obj.keys()))
    tensors = flatten(obj)
    total = sum(t.numel() for t in tensors.values())
    print(f"ALL tensor elements in file (incl EMA/optim buffers): {total:,}")
    groups = {}
    for k, t in tensors.items():
        groups[k.split(".")[0]] = groups.get(k.split(".")[0], 0) + t.numel()
    for g, n in sorted(groups.items(), key=lambda x: -x[1]):
        print(f"    [{g}] = {n:,}")
    return obj


b_obj = analyze(ROOT / "checkpoints/coevolution/best_battle.pt")
m_obj = analyze(ROOT / "checkpoints/coevolution/best_macro.pt")

print("=" * 72)
print("FRESH MODEL PARAM COUNTS (pure nn.Module parameters)")

bt = EntityTransformer(obs_dim=460, action_dim=66, d_model=256, n_heads=4, n_layers=4)
print(f"  EntityTransformer (combat net)      : {numel(bt):,}")

# reverse-engineer macro input_dim from the saved state_dict
sd = m_obj if torch.is_tensor(next(iter(flatten(m_obj).values()), None)) is False else m_obj
flat_m = flatten(m_obj)
input_dim = None
for k, t in flat_m.items():
    if k.endswith("net.0.weight") and t.dim() == 2:
        input_dim = t.shape[1]
        break
print("  reverse-engineered macro INPUT_DIM  :", input_dim)
if input_dim:
    ms = MacroScorer(input_dim=input_dim)
    print(f"  MacroScorer (macro policy net)      : {numel(ms):,}")
mc = MacroCritic()
print(f"  MacroCritic (train-only, not deployed): {numel(mc):,}")

# deployed inference subgraph: combat net without aux/vwin training heads
deployed_combat = numel(bt)
aux = sum(p.numel() for n, p in bt.named_parameters()
          if n.startswith("aux_hp_head") or n.startswith("aux_dmg_head") or n.startswith("vwin_head"))
print("=" * 72)
print(f"  combat net aux/vwin heads (train-only): {aux:,}")
print(f"  combat net inference-path params      : {deployed_combat - aux:,}")
if input_dim:
    ms = MacroScorer(input_dim=input_dim)
    print(f"  DEPLOYED TOTAL (combat + macro policy): {deployed_combat - aux + numel(ms):,}")
print(f"  FULL TRAINING TOTAL (all 3 modules)   : {numel(bt) + (numel(MacroScorer(input_dim=input_dim)) if input_dim else 0) + numel(mc):,}")
