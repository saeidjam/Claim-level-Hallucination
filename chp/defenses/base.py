class Defense:
    name = "none"
    uses_verifier = True
    show_tags = True
    show_confidence = True
    style = ""
    decision = "final_vote"

    def reset(self, ctx):
        self.ctx = ctx

    def after_round(self, t, state):
        pass

    def filter_claims(self, t, j, claims, state):
        return claims

    def sender_weight(self, j):
        return None

    def edge_active(self, j, i):
        return True

    def build_messages(self, t, state):
        g = self.ctx["graph"]
        out = {i: [] for i in g.nodes}
        for j in g.nodes:
            kept = self.filter_claims(t, j, state[j]["claims"], state)
            for i in g.successors(j):
                if not self.edge_active(j, i):
                    continue
                claims = [{
                    "cid": c["cid"],
                    "text": c["text"],
                    "tag": c.get("verdict") if self.show_tags and c.get("show_tag", True) else None,
                    "confidence": c["q"] if self.show_confidence and c.get("show_conf", True) else None,
                } for c in kept]
                out[i].append({
                    "sender": self.ctx["agents"][j].id,
                    "sender_index": j,
                    "answer": state[j]["answer"],
                    "weight": self.sender_weight(j),
                    "claims": claims,
                })
        for i in out:
            out[i] = self.order(out[i])
        return out

    def order(self, messages):
        return messages

    def vote_weights(self):
        return None

    def log_state(self):
        return {}


class Untagged(Defense):
    name = "none_untagged"
    uses_verifier = False
    show_tags = False
