"""gsplat 1.5.3 adaptive splitting with a fixed Gaussian count budget."""
import torch
from gsplat.strategy import DefaultStrategy


class BudgetedStrategy(DefaultStrategy):
    """Limit duplications and splits together, retaining the highest image gradients."""

    def __init__(self, cap, **kwargs):
        super().__init__(**kwargs)
        if self.refine_scale2d_stop_iter:
            raise ValueError("budgeted growth requires gradient-selected splits")
        self.cap = cap

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step):
        free = self.cap - len(params["means"])
        if free <= 0:
            return 0, 0
        # Both a duplication and a two-child split increase the total count by one.
        # Rank with the same view-normalized statistic gsplat uses to choose either.
        scores = state["grad2d"] / state["count"].clamp_min(1)
        eligible = torch.where(scores > self.grow_grad2d)[0]
        if len(eligible) > free:
            keep = eligible[torch.topk(scores[eligible], free, sorted=False).indices]
            accumulated = state["grad2d"][keep]
            state["grad2d"].zero_()
            state["grad2d"][keep] = accumulated
        return super()._grow_gs(params, optimizers, state, step)
