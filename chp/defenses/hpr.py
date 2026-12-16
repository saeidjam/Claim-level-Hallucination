from .base import Defense


class HPRAdaptive(Defense):
    def __init__(self, cfg, components=None, name="hpr_adaptive"):
        h = cfg["hpr"]
        self.name = name
        self.lam = h["lam"]
        self.mu = h["mu"]
        self.tau = h["tau"]
        self.tau_g = h["tau"] * h["tau_g_ratio"]
        self.hyst = h["hysteresis"]
        self.components = set(components or h["components"])

    def reset(self, ctx):
        super().reset(ctx)
        n = len(ctx["agents"])
        self.h_hat = [0.0] * n
        self.h_tilde = [0.0] * n
        self.w = [1.0] * n
        self.active = [True] * n

    def after_round(self, t, state):
        for j, s in state.items():
            claims = s["claims"]
            if claims:
                self.h_hat[j] = sum(c["verdict"] != "SUP" for c in claims) / len(claims)
            else:
                self.h_hat[j] = 0.0
            self.h_tilde[j] = self.mu * self.h_tilde[j] + (1 - self.mu) * self.h_hat[j]
            self.w[j] = 1.0 / (1.0 + self.lam * self.h_tilde[j])
            if "I" in self.components:
                if self.h_tilde[j] > self.tau:
                    self.active[j] = False
                elif self.h_tilde[j] < self.tau - self.hyst:
                    self.active[j] = True

    def filter_claims(self, t, j, claims, state):
        out = []
        gated = "G" in self.components and self.h_tilde[j] > self.tau_g
        for c in claims:
            v = c["verdict"]
            if "V" in self.components and v == "CON":
                continue
            if gated and v != "SUP":
                continue
            c = dict(c)
            if gated:
                c["show_conf"] = False
            out.append(c)
        return out

    def edge_active(self, j, i):
        return self.active[j] if "I" in self.components else True

    def sender_weight(self, j):
        return self.w[j] if "T" in self.components else None

    def order(self, messages):
        if "T" in self.components:
            return sorted(messages, key=lambda m: -(m["weight"] or 0))
        return messages

    def vote_weights(self):
        return list(self.w) if "T" in self.components else None

    def log_state(self):
        return {"h_hat": list(self.h_hat), "h_tilde": list(self.h_tilde), "w": list(self.w), "active": list(self.active)}
