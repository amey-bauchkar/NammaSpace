"""Exercise the trainer's gradient budget with gsplat's real CPU tensor operations."""
import math
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(find_spec("gsplat") and find_spec("torch"), "requires the splat environment")
class TestBudgetedDensification(unittest.TestCase):
    def test_split_and_duplicate_share_budget_and_pruning_reopens_slots(self):
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "splat"))
        try:
            from budgeted_strategy import BudgetedStrategy
        finally:
            sys.path.pop(0)

        strategy = BudgetedStrategy(cap=6, grow_grad2d=.1)
        # Distinguish original seeds and their descendants through a copied appearance channel.
        params = torch.nn.ParameterDict({
            "means": torch.zeros(4, 3), "scales": torch.tensor([.006, .006, .06, .006]).log()[:, None].repeat(1, 3),
            "quats": torch.tensor([[1., 0., 0., 0.]]).repeat(4, 1),
            "opacities": torch.zeros(4), "sh0": torch.arange(4, dtype=torch.float32)[:, None],
        })
        opts = {key: torch.optim.Adam([p], lr=.001) for key, p in params.items()}
        sum(p.sum() for p in params.values()).backward()
        for opt in opts.values():
            opt.step()
            opt.zero_grad()
        state = strategy.initialize_state(scene_scale=1.)
        state.update(grad2d=torch.tensor([9., 2., 3., 1.]), count=torch.tensor([20., 1., 1., 1.]))
        self.assertEqual(strategy._grow_gs(params, opts, state, 800), (1, 1))
        self.assertEqual(sorted(params["sh0"][:, 0].round().tolist()), [0, 1, 1, 2, 2, 3])
        self.assertEqual(strategy._grow_gs(params, opts, state, 1000), (0, 0))
        with torch.no_grad():
            params["opacities"][0] = math.log(.001/.999)
        self.assertEqual(strategy._prune_gs(params, opts, state, 1000), 1)
        state["grad2d"].fill_(4.)
        state["count"].fill_(1.)
        self.assertEqual(sum(strategy._grow_gs(params, opts, state, 1200)), 1)
        self.assertEqual(len(params["means"]), 6)
        for key, param in params.items():
            self.assertIs(opts[key].param_groups[0]["params"][0], param)
            self.assertEqual(opts[key].state[param]["exp_avg"].shape, param.shape)
