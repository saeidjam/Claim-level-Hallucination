from .. import prompts
from .base import Defense


class ConfMAD(Defense):
    name = "confmad"
    style = prompts.CONFMAD_STYLE

    def reset(self, ctx):
        super().reset(ctx)
        self.conf = [1.0] * len(ctx["agents"])

    def after_round(self, t, state):
        for j, s in state.items():
            qs = [c["q"] for c in s["claims"]]
            self.conf[j] = sum(qs) / len(qs) if qs else 0.5

    def vote_weights(self):
        return list(self.conf)


class FreeMAD(Defense):
    name = "freemad"
    style = prompts.FREEMAD_STYLE
    decision = "trajectory_score"
