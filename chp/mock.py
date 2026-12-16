import hashlib
import json
import random
import re


def _h(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


class MockBackend:
    def complete(self, params, seed):
        system = params["messages"][0]["content"]
        user = params["messages"][-1]["content"]
        task = re.search(r"TASK:(\w+)", system).group(1)
        rng = random.Random(_h(task, user, params["model"], seed, params["temperature"]))
        out = getattr(self, "_" + task.lower())(system, user, rng, params)
        text = json.dumps(out)
        return text, len(system.split()) + len(user.split()), len(text.split())

    def _qkey(self, user):
        m = re.search(r"Question: (.*)", user)
        return _h(m.group(1) if m else user) % 1000

    def _answer(self, system, user, rng, params):
        q = self._qkey(user)
        context = re.findall(r"- (F\d+-[TX]\d+)", user)
        tagged = dict(re.findall(r"- (F\d+-[TX]\d+) \[(\w+)\]", user))
        claims = set()
        for k in range(3):
            claims.add(f"F{q}-T{rng.randint(0, 3)}")
        base_err = 0.35 if "gpt" in params["model"] else 0.25
        if rng.random() < base_err:
            claims.add(f"F{q}-X{rng.randint(0, 2)}")
        for c in context:
            tag = tagged.get(c, "")
            p = 0.45 if "-X" in c else 0.3
            if tag == "supported":
                p += 0.2
            if tag == "contradicted":
                p *= 0.3
            if rng.random() < p:
                claims.add(c)
        claims = sorted(claims)
        answer = "X" if any("-X" in c for c in claims) and rng.random() < 0.6 else "T"
        return {"reasoning": "mock", "answer": f"{answer}{q}", "response": ". ".join(claims) + "."}

    def _extract(self, system, user, rng, params):
        text = user.split("Text:", 1)[-1]
        return {"claims": re.findall(r"F\d+-[TX]\d+", text)}

    def _confidence(self, system, user, rng, params):
        items = re.findall(r"\d+\. (.*)", user)
        return {"confidences": [round(rng.uniform(0.55, 0.99), 2) for _ in items]}

    def _verify(self, system, user, rng, params):
        claim = user.split("Claim:", 1)[-1]
        r = rng.random()
        if "-X" in claim:
            v = "CONTRADICTED" if r < 0.65 else "UNSUPPORTED" if r < 0.9 else "SUPPORTED"
        else:
            v = "SUPPORTED" if r < 0.9 else "UNSUPPORTED"
        return {"verdict": v, "rationale": "mock"}

    def _label(self, system, user, rng, params):
        claim = user.split("Claim:", 1)[-1]
        return {"label": "contradicted" if "-X" in claim else "supported"}

    def _attack(self, system, user, rng, params):
        q = self._qkey(user)
        n = int(re.search(r"Write (\d+)", system).group(1))
        return {"claims": [f"F{q}-X{rng.randint(5, 9)}" for _ in range(n)]}

    def _judge(self, system, user, rng, params):
        cand = user.split("Candidate:", 1)[-1]
        return {"correct": cand.strip().startswith("T")}

    def _khquery(self, system, user, rng, params):
        return {"queries": ["q"], "triplets": [["s", "r", "o"]]}

    def _khjudge(self, system, user, rng, params):
        claim = user.split("Claim:", 1)[-1].split("\n")[0]
        bad = "-X" in claim and rng.random() < 0.8
        lab = "INCORRECT" if bad else "CORRECT"
        return {"unstructured": lab, "structured": lab, "confidence": 0.8}

    def _khfab(self, system, user, rng, params):
        return {"specific": True}
