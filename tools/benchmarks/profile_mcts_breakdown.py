"""Profile where MCTS spends its 33ms per search."""
import cProfile
import pstats
import io
import sys
import os
import torch
sys.path.insert(0, os.path.abspath("src"))

from sts_env.game_context import GameContext
from sts_env.env import StsBattleEnv
from sts_env.full_run_gym import battle_terminal_value
from training.fullrun_train import RunNet
from training.mcts import MCTS, valid_flat

ckpt_path = "checkpoints/curriculum_winrate_50/iter_80.pt"
ckpt = torch.load(ckpt_path, map_location="cpu")
model = RunNet().to("cpu")
model.load_state_dict(ckpt["battle_net"])
model.eval()

deck = ["Strike_R"] * 5 + ["Defend_R"] * 5 + ["Bash"] * 1 + ["ShrugItOff"] * 2
env = StsBattleEnv(deck, ["TheGuardian"])
env.reset()
game = env.game
vf = valid_flat(game)

mcts = MCTS(model, game, n_sims=25, device="cpu", value_fn=lambda g: battle_terminal_value(g, 80))

pr = cProfile.Profile()
pr.enable()
for _ in range(50):
    mcts.search(vf)
pr.disable()

s = io.StringIO()
ps = pstats.Stats(pr, stream=s).sort_stats('tottime')
ps.print_stats(25)
print(s.getvalue())
