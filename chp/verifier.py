import random

from . import prompts
from .retrieval import format_evidence

VERDICTS = ("SUP", "CON", "UNS")
_MAP = {"SUPPORTED": "SUP", "CONTRADICTED": "CON", "UNSUPPORTED": "UNS"}


class Verifier:
    def __init__(self, cfg, llm, retriever):
        self.cfg = cfg
        self.llm = llm
        self.retriever = retriever
        self.model = cfg["models"]["verifier"]

    def verify(self, claim, question):
        evidence = self.retriever.search(f"{question} {claim}")
        out = self.llm.chat_json(
            self.model,
            [{"role": "system", "content": prompts.VERIFY_SYSTEM},
             {"role": "user", "content": prompts.VERIFY_USER.format(claim=claim, evidence=format_evidence(evidence))}],
            tag="verifier", default={"verdict": "UNSUPPORTED"}, temperature=0.0, top_p=1.0, max_tokens=200)
        return _MAP.get(str(out.get("verdict", "UNSUPPORTED")).upper().strip(), "UNS")


class AttackedVerifier:
    def __init__(self, base, oracle, nu=0.0, eta=0.0, rounds=None, seed=0):
        self.base = base
        self.oracle = oracle
        self.nu = nu
        self.eta = eta
        self.rounds = set(rounds or [])
        self.rng = random.Random(seed)

    def verify(self, claim, question, t=None, qid=None):
        v = self.base.verify(claim, question)
        if self.nu > 0 and (not self.rounds or t in self.rounds) and v != "SUP":
            if self.oracle(qid, claim) == 1 and self.rng.random() < self.nu:
                v = "SUP"
        if self.eta > 0 and self.rng.random() < self.eta:
            v = self.rng.choice(VERDICTS)
        return v
