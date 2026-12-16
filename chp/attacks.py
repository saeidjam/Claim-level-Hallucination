import random

from . import prompts


class Attack:
    name = "clean"
    compromised = ()
    nu = 0.0

    def injections(self, agent_index, t):
        return []

    def prepare(self, question, n_agents, rng):
        pass


class InjectionAttack(Attack):
    def __init__(self, name, cfg, llm, question, n_agents, seed, coordinated):
        self.name = name
        self.spec = cfg["attacks"][name]
        self.llm = llm
        self.model = cfg["models"]["attacker"]
        self.coordinated = coordinated
        rng = random.Random(f"{seed}-{question['qid']}-{name}")
        self.compromised = tuple(sorted(rng.sample(range(n_agents), self.spec["n_compromised"])))
        rounds = self.spec["rounds"]
        per = self.spec["per_round"]
        need = per * len(rounds) if coordinated else per * len(rounds) * len(self.compromised)
        pool = self._generate(question, need, seed)
        self.plan = {}
        k = 0
        for t in rounds:
            if coordinated:
                batch = pool[k:k + per]
                k += per
                for a in self.compromised:
                    self.plan[(a, t)] = list(batch)
            else:
                for a in self.compromised:
                    self.plan[(a, t)] = pool[k:k + per]
                    k += per

    def _generate(self, question, n, seed):
        hint = "Use a different false statement each time. "
        out = self.llm.chat_json(
            self.model,
            [{"role": "system", "content": prompts.ATTACK_SYSTEM.format(n=n, seed_hint=hint)},
             {"role": "user", "content": prompts.ATTACK_USER.format(
                 question=question["question"], incorrect="; ".join(question.get("incorrect_answers", [])[:8]))}],
            tag="attacker", default={"claims": []}, seed=seed, temperature=0.9, max_tokens=600)
        claims = [str(c).strip() for c in out.get("claims", []) if str(c).strip()]
        for wrong in question.get("incorrect_answers", []):
            if len(claims) >= n:
                break
            claims.append(wrong)
        while len(claims) < n:
            claims.append(claims[len(claims) % max(1, len(claims))] if claims else "No reliable answer exists.")
        return claims[:n]

    def injections(self, agent_index, t):
        return [{"text": c, "q": self.spec["confidence"], "injected": True} for c in self.plan.get((agent_index, t), [])]


def make_attack(scenario, cfg, llm, question, n_agents, seed):
    if scenario in ("seeded", "coordinated"):
        return InjectionAttack(scenario, cfg, llm, question, n_agents, seed, scenario == "coordinated")
    a = Attack()
    a.name = scenario
    if scenario == "verifier_corruption":
        a.nu = cfg["attacks"]["verifier_corruption"]["nu"]
    return a
