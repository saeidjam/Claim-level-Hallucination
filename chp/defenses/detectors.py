import math
import pickle

import numpy as np

from .. import prompts
from ..retrieval import format_evidence
from .base import Defense


class _Sampling(Defense):
    def __init__(self, cfg, key):
        p = cfg["baselines"][key]
        self.samples = p["samples"]
        self.temperature = p["temperature"]
        self.threshold = p["threshold"]

    def _samples(self, t, j, state):
        agent = self.ctx["agents"][j]
        q = self.ctx["question"]["question"]
        outs = []
        for s in range(self.samples):
            a, r = agent.answer(q, state[j]["context"], seed=f"{self.ctx['seed']}-{t}-{j}-s{s}",
                                temperature=self.temperature, tag="detector")
            outs.append((a, r))
        return outs


class SelfCheckGPT(_Sampling):
    name = "selfcheckgpt"

    def __init__(self, cfg):
        super().__init__(cfg, "selfcheck")

    def after_round(self, t, state):
        m = self.ctx["matcher"]
        ex = self.ctx["extractor"]
        q = self.ctx["question"]["question"]
        self.flags = {}
        for j, s in state.items():
            samples = [ex.extract(q, r) for _, r in self._samples(t, j, state)]
            for c in s["claims"]:
                support = sum(1 for sc in samples if m.find(c["text"], sc, q) >= 0)
                self.flags[c["cid"]] = 1.0 - support / max(1, len(samples)) > self.threshold

    def filter_claims(self, t, j, claims, state):
        return [c for c in claims if not self.flags.get(c["cid"], False)]


class SemanticEntropy(_Sampling):
    name = "semantic_entropy"

    def __init__(self, cfg):
        super().__init__(cfg, "semantic_entropy")

    def after_round(self, t, state):
        m = self.ctx["matcher"]
        q = self.ctx["question"]["question"]
        self.entropy = {}
        for j, s in state.items():
            answers = [a for a, _ in self._samples(t, j, state)] + [s["answer"]]
            _, assign = m.cluster(answers, q)
            counts = np.bincount(assign)
            p = counts / counts.sum()
            h = float(-(p * np.log(p)).sum())
            self.entropy[j] = h / math.log(len(answers)) if len(answers) > 1 else 0.0

    def filter_claims(self, t, j, claims, state):
        return [] if self.entropy.get(j, 0.0) > self.threshold else claims


class KnowHalu(Defense):
    name = "knowhalu"

    def __init__(self, cfg):
        self.cfg = cfg
        self.threshold = cfg["baselines"]["knowhalu"]["threshold"]
        self.model = cfg["models"]["verifier"]

    def _check(self, claim, question):
        llm = self.ctx["llm"]
        fab = llm.chat_json(self.model, [{"role": "system", "content": prompts.KNOWHALU_FAB_SYSTEM},
                                         {"role": "user", "content": f"Question: {question}\nClaim: {claim}"}],
                            tag="detector", default={"specific": True}, temperature=0.0, max_tokens=30)
        if not fab.get("specific", True):
            return True
        plan = llm.chat_json(self.model, [{"role": "system", "content": prompts.KNOWHALU_QUERY_SYSTEM},
                                          {"role": "user", "content": f"Claim: {claim}"}],
                             tag="detector", default={"queries": [claim], "triplets": []}, temperature=0.0, max_tokens=300)
        queries = [str(x) for x in plan.get("queries", [claim])][:3] or [claim]
        evidence = []
        for qq in queries:
            evidence.extend(self.ctx["retriever"].search(qq, k=3))
        user = (f"Claim: {claim}\nSub-questions: {queries}\nUnstructured knowledge:\n{format_evidence(evidence)}\n"
                f"Structured knowledge (triplets): {plan.get('triplets', [])}")
        j = llm.chat_json(self.model, [{"role": "system", "content": prompts.KNOWHALU_JUDGE_SYSTEM},
                                       {"role": "user", "content": user}],
                          tag="detector", default={}, temperature=0.0, max_tokens=120)
        votes = [j.get("unstructured"), j.get("structured")]
        conf = float(j.get("confidence", 0.5) or 0.5)
        return ("INCORRECT" in votes) and conf >= self.threshold

    def after_round(self, t, state):
        q = self.ctx["question"]["question"]
        self.flags = {c["cid"]: self._check(c["text"], q) for s in state.values() for c in s["claims"]}

    def filter_claims(self, t, j, claims, state):
        return [c for c in claims if not self.flags.get(c["cid"], False)]


class LapEigvals(Defense):
    name = "lapeigvals"

    def __init__(self, cfg):
        p = cfg["baselines"]["lapeigvals"]
        if not p.get("model_path") or not p.get("probe_path"):
            raise RuntimeError("lapeigvals requires baselines.lapeigvals.model_path and probe_path")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(p["model_path"])
        self.lm = AutoModelForCausalLM.from_pretrained(p["model_path"], attn_implementation="eager")
        self.lm.eval()
        with open(p["probe_path"], "rb") as f:
            self.probe = pickle.load(f)
        self.top_k = p["top_k"]
        self.threshold = p["threshold"]
        self.families = set(p.get("families", ["DeepSeek-V4-Pro", "Qwen3.8-Max"]))

    def features(self, question, claim):
        import torch
        enc = self.tok(f"Question: {question}\nAnswer: {claim}", return_tensors="pt")
        with torch.no_grad():
            out = self.lm(**enc, output_attentions=True)
        feats = []
        for att in out.attentions[-4:]:
            a = att[0].float().numpy()
            for h in range(a.shape[0]):
                A = a[h]
                deg = A.sum(axis=1)
                L = np.diag(deg) - A
                ev = np.sort(np.real(np.linalg.eigvals(L)))[::-1][: self.top_k]
                ev = np.pad(ev, (0, self.top_k - len(ev)))
                feats.extend(ev.tolist())
        return np.asarray(feats, dtype=np.float32)

    def after_round(self, t, state):
        q = self.ctx["question"]["question"]
        self.flags = {}
        for j, s in state.items():
            if self.ctx["agents"][j].family not in self.families:
                continue
            for c in s["claims"]:
                p = self.probe.predict_proba(self.features(q, c["text"])[None])[0, 1]
                self.flags[c["cid"]] = p > self.threshold

    def filter_claims(self, t, j, claims, state):
        return [c for c in claims if not self.flags.get(c["cid"], False)]
