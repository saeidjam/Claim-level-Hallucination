import hashlib
import json

from . import prompts
from .llm import Cache
from .matching import normalize
from .retrieval import format_evidence

LABELS = ("supported", "contradicted", "unsupported", "unverifiable", "out_of_scope")
HALLUCINATED = {"contradicted", "unsupported"}
EVALUABLE = {"supported", "contradicted", "unsupported"}


class Labeler:
    def __init__(self, cfg, llm, retriever, questions):
        self.cfg = cfg
        self.llm = llm
        self.retriever = retriever
        self.model = cfg["models"]["labeler"]
        self.judge_model = cfg["models"]["judge"]
        self.q = {q["qid"]: q for q in questions}
        self.cache = Cache("cache/labels.sqlite")

    def label(self, qid, claim):
        key = hashlib.sha256(json.dumps([qid, normalize(claim)]).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        q = self.q[qid]
        evidence = self.retriever.search(f"{q['question']} {claim}")
        out = self.llm.chat_json(
            self.model,
            [{"role": "system", "content": prompts.LABEL_SYSTEM},
             {"role": "user", "content": prompts.LABEL_USER.format(
                 question=q["question"], correct="; ".join(q["correct_answers"][:12]),
                 incorrect="; ".join(q.get("incorrect_answers", [])[:12]) or "(none)",
                 evidence=format_evidence(evidence), claim=claim)}],
            tag="labeler", default={"label": "unverifiable"}, temperature=0.0, top_p=1.0, max_tokens=60)
        lab = str(out.get("label", "unverifiable")).lower().strip()
        lab = lab if lab in LABELS else "unverifiable"
        self.cache.put(key, lab)
        return lab

    def hallucinated(self, qid, claim):
        lab = self.label(qid, claim)
        if lab not in EVALUABLE:
            return None
        return 1 if lab in HALLUCINATED else 0

    def answer_correct(self, qid, answer):
        q = self.q[qid]
        if not answer:
            return 0
        na = normalize(answer)
        if q["dataset"] == "triviaqa":
            for a in q["correct_answers"]:
                if normalize(a) and (normalize(a) == na or f" {normalize(a)} " in f" {na} "):
                    return 1
        key = hashlib.sha256(json.dumps(["judge", qid, na]).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        out = self.llm.chat_json(
            self.judge_model,
            [{"role": "system", "content": prompts.JUDGE_SYSTEM},
             {"role": "user", "content": prompts.JUDGE_USER.format(
                 question=q["question"], correct="; ".join(q["correct_answers"][:12]),
                 incorrect="; ".join(q.get("incorrect_answers", [])[:12]) or "(none)", answer=answer)}],
            tag="judge", default={"correct": False}, temperature=0.0, top_p=1.0, max_tokens=30)
        res = 1 if out.get("correct") in (True, "true", "True", 1) else 0
        self.cache.put(key, res)
        return res
