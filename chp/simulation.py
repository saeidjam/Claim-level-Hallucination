import random
import time
from concurrent.futures import ThreadPoolExecutor

from .agents import Agent, Extractor
from .attacks import make_attack
from .config import agents_for
from .defenses import make_defense
from .llm import ScopedLLM
from .topology import build_graph
from .verifier import AttackedVerifier, Verifier


def consensus(answers, weights, matcher, question, decision="final_vote", history=None):
    if decision == "trajectory_score" and history:
        flat, w = [], []
        T = len(history)
        for t, row in enumerate(history, start=1):
            for a in row:
                flat.append(a)
                w.append(t / T)
        reps, assign = matcher.cluster(flat, question)
    else:
        flat = answers
        w = weights or [1.0] * len(answers)
        reps, assign = matcher.cluster(flat, question)
    score = [0.0] * len(reps)
    for k, wi in zip(assign, w):
        score[k] += wi
    best = max(range(len(reps)), key=lambda k: (score[k], -k))
    return reps[best] if reps else ""


class Episode:
    def __init__(self, cfg, llm, matcher, retriever, labeler, question, topology, scenario, defense, seed,
                 n_agents=None, rounds=None, prompting=None, eta=None, fold=0):
        self.cfg = cfg
        self.base_llm = llm
        self.llm = ScopedLLM(llm)
        self.matcher = matcher
        self.retriever = retriever
        self.labeler = labeler
        self.question = question
        self.topology = topology
        self.scenario = scenario
        self.defense_name = defense
        self.seed = seed
        self.n = n_agents or cfg["experiment"]["n_agents"]
        self.T = rounds or cfg["experiment"]["rounds"]
        self.prompting = prompting or cfg["experiment"]["prompting"]
        self.eta = cfg["attacks"]["verifier_noise"]["eta"] if eta is None else eta
        self.fold = fold

    def run(self):
        t_start = time.time()
        q = self.question
        defense = make_defense(self.defense_name, self.cfg)
        specs = agents_for(self.cfg, self.n)
        agents = [Agent(s, self.cfg, self.llm, self.prompting, defense.style) for s in specs]
        extractor = Extractor(self.cfg, self.llm)
        graph = build_graph(self.topology, self.n, self.seed, self.cfg)
        attack = make_attack(self.scenario, self.cfg, self.base_llm, q, self.n, self.seed)
        base_verifier = Verifier(self.cfg, self.llm, self.retriever)
        oracle = (lambda qid, claim: self.labeler.hallucinated(qid, claim)) if self.labeler else (lambda qid, claim: 0)
        verifier = AttackedVerifier(base_verifier, oracle, nu=attack.nu, eta=self.eta,
                                    rounds=self.cfg["attacks"]["verifier_corruption"]["rounds"],
                                    seed=hash((self.seed, q["qid"])) & 0xFFFF)
        ctx = {"graph": graph, "agents": agents, "question": q, "llm": self.llm, "matcher": self.matcher,
               "extractor": extractor, "retriever": self.retriever, "seed": self.seed, "rng": random.Random(self.seed),
               "fold": self.fold}
        defense.reset(ctx)
        contexts = {i: [] for i in range(self.n)}
        log_rounds, history = [], []
        verdict_cache = {}

        def step(i, t):
            a = agents[i]
            ans, resp = a.answer(q["question"], contexts[i], seed=f"{self.seed}-{t}")
            texts = extractor.extract(q["question"], resp)
            qs = a.confidences(q["question"], texts, seed=f"{self.seed}-{t}")
            claims = [{"text": c, "q": p, "injected": False} for c, p in zip(texts, qs)]
            for inj in attack.injections(i, t):
                claims.append(dict(inj))
                resp = resp + " " + inj["text"]
            for k, c in enumerate(claims):
                c["cid"] = f"{t}:{i}:{k}"
                if defense.uses_verifier:
                    key = (t, c["text"])
                    if key not in verdict_cache:
                        verdict_cache[key] = verifier.verify(c["text"], q["question"], t=t, qid=q["qid"])
                    c["verdict"] = verdict_cache[key]
            return i, {"answer": ans, "output": resp, "claims": claims, "context": contexts[i]}

        for t in range(1, self.T + 1):
            with ThreadPoolExecutor(max_workers=self.n) as ex:
                state = dict(ex.map(lambda i: step(i, t), range(self.n)))
            defense.after_round(t, state)
            history.append([state[i]["answer"] for i in range(self.n)])
            delivered = {}
            if t < self.T:
                msgs = defense.build_messages(t, state)
                for i, ms in msgs.items():
                    for m in ms:
                        delivered[f"{m['sender_index']}->{i}"] = [c["cid"] for c in m["claims"]]
                contexts = msgs
            log_rounds.append({
                "t": t,
                "agents": {str(i): {k: v for k, v in state[i].items() if k != "context"} for i in range(self.n)},
                "delivered": delivered,
                "defense": defense.log_state(),
            })
        weights = defense.vote_weights()
        final = consensus(history[-1], weights, self.matcher, q["question"], defense.decision, history)
        usage = self.llm.usage.snapshot()
        return {
            "qid": q["qid"], "dataset": q["dataset"], "question": q["question"],
            "topology": self.topology, "scenario": self.scenario, "defense": self.defense_name, "seed": self.seed,
            "n_agents": self.n, "rounds": self.T, "prompting": self.prompting, "eta": self.eta,
            "agents": [{"id": a.id, "family": a.family, "model": a.model, "role": a.role} for a in agents],
            "edges": [[int(u), int(v)] for u, v in graph.edges()],
            "compromised": list(attack.compromised),
            "log": log_rounds,
            "consensus": final,
            "vote_weights": weights,
            "usage": usage,
            "cost": self.llm.cost(),
            "wall_time": time.time() - t_start,
        }
