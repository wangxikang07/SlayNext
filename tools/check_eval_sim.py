import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from slay_next.engine_version import guard
guard()
import sts_rust_engine
import numpy as np

print("Testing 20 simulated runs in pure mode:")
for i in range(20):
    sim = sts_rust_engine.PyFullRun(i * 1000 + 42)
    # Let's inspect boss of act 1:
    act1_boss = sim.current_act_boss() if hasattr(sim, 'current_act_boss') else 'unknown'
    # Run until death or act 2
    step = 0
    while not sim.is_terminal() and sim.get_current_floor() < 17 and step < 500:
        step += 1
        mask = np.array(sim.get_valid_actions(), dtype=np.float32)
        # pure random or greedy or ONNX? Let's check how eval_sim_search does it!
        # wait! How does eval_sim_search make decisions?
        break
