from .base import Defense


class GenealogyGovernance(Defense):
    name = "genealogy"

    def __init__(self, cfg):
        self.flag_on = set(cfg["baselines"]["genealogy"]["flag_on"])

    def reset(self, ctx):
        super().reset(ctx)
        self.root = {}
        self.flagged_roots = set()
        self.prev_state = None
        self.prev_delivered = {}

    def after_round(self, t, state):
        m = self.ctx["matcher"]
        q = self.ctx["question"]["question"]
        for j, s in state.items():
            own_prev = self.prev_state[j]["claims"] if self.prev_state else []
            received = self.prev_delivered.get(j, [])
            for c in s["claims"]:
                parent = None
                k = m.find(c["text"], [p["text"] for p in own_prev], q)
                if k >= 0:
                    parent = own_prev[k]["cid"]
                else:
                    k = m.find(c["text"], [p["text"] for p in received], q)
                    if k >= 0:
                        parent = received[k]["cid"]
                self.root[c["cid"]] = self.root.get(parent, parent) if parent else c["cid"]
                if parent is None and c["verdict"] in self.flag_on:
                    self.flagged_roots.add(c["cid"])
        self.prev_state = state

    def filter_claims(self, t, j, claims, state):
        return [c for c in claims if self.root.get(c["cid"], c["cid"]) not in self.flagged_roots]

    def build_messages(self, t, state):
        out = super().build_messages(t, state)
        self.prev_delivered = {i: [c for msg in msgs for c in msg["claims"]] for i, msgs in out.items()}
        return out
