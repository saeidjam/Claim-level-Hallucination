from . import prompts

TAG_TEXT = {"SUP": "supported", "CON": "contradicted", "UNS": "unverified"}


def render_context(messages, style):
    if not messages:
        return "No messages from other agents yet."
    blocks = []
    for m in messages:
        head = f"Message from {m['sender']}"
        if m.get("weight") is not None:
            head += f" (reliability {m['weight']:.2f})"
        lines = [head + f": answer = {m['answer']}" if m.get("answer") else head + ":"]
        for c in m["claims"]:
            line = f"- {c['text']}"
            if c.get("tag"):
                line += f" [{TAG_TEXT[c['tag']]}]"
            if c.get("confidence") is not None:
                line += f" (confidence {c['confidence']:.2f})"
            lines.append(line)
        blocks.append("\n".join(lines))
    return "Messages from other agents:\n" + "\n\n".join(blocks)


class Agent:
    def __init__(self, spec, cfg, llm, prompting="cot", style=""):
        self.id = spec["id"]
        self.model = spec["model"]
        self.family = spec["family"]
        self.role = spec["role"]
        self.cfg = cfg
        self.llm = llm
        self.prompting = prompting
        self.style = style

    def answer(self, question, messages, seed, temperature=None, tag=None):
        system = prompts.ANSWER_SYSTEM.format(
            role=prompts.ROLE_TEXT[self.role], strategy=prompts.STRATEGY_TEXT[self.prompting], style=self.style)
        user = prompts.ANSWER_USER.format(question=question, context=render_context(messages, self.style))
        out = self.llm.chat_json(self.model, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                                 tag=tag or f"agent:{self.family}", default={}, seed=seed, temperature=temperature)
        answer = str(out.get("answer", "")).strip()
        response = str(out.get("response", "")).strip() or answer
        return answer, response

    def confidences(self, question, claims, seed):
        if not claims:
            return []
        numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
        out = self.llm.chat_json(
            self.model,
            [{"role": "system", "content": prompts.CONFIDENCE_SYSTEM},
             {"role": "user", "content": prompts.CONFIDENCE_USER.format(question=question, numbered=numbered)}],
            tag=f"agent:{self.family}", default={"confidences": []}, seed=seed, temperature=0.0, top_p=1.0, max_tokens=120)
        vals = out.get("confidences", []) if isinstance(out, dict) else []
        res = []
        for i in range(len(claims)):
            try:
                res.append(min(1.0, max(0.0, float(vals[i]))))
            except (IndexError, TypeError, ValueError):
                res.append(0.5)
        return res


class Extractor:
    def __init__(self, cfg, llm):
        self.llm = llm
        self.model = cfg["models"]["extractor"]

    def extract(self, question, text):
        out = self.llm.chat_json(
            self.model,
            [{"role": "system", "content": prompts.EXTRACT_SYSTEM},
             {"role": "user", "content": prompts.EXTRACT_USER.format(question=question, text=text)}],
            tag="extractor", default={"claims": []}, temperature=0.0, top_p=1.0, max_tokens=400)
        claims = out.get("claims", []) if isinstance(out, dict) else []
        seen, res = set(), []
        for c in claims:
            c = str(c).strip()
            if c and c.lower() not in seen:
                seen.add(c.lower())
                res.append(c)
        return res
