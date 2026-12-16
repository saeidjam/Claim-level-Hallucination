import json
import random


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_questions(cfg, datasets=None):
    out = []
    for name in datasets or cfg["experiment"]["datasets"]:
        out.extend(load_jsonl(cfg["data"][name]))
    m = cfg["data"].get("max_questions")
    if m:
        rng = random.Random(0)
        by = {}
        for q in out:
            by.setdefault(q["dataset"], []).append(q)
        out = []
        for name, items in by.items():
            rng.shuffle(items)
            out.extend(items[:m])
    return out


def folds(questions, k, seed=0):
    ids = sorted(q["qid"] for q in questions)
    rng = random.Random(seed)
    rng.shuffle(ids)
    return {qid: i % k for i, qid in enumerate(ids)}


def prepare_triviaqa(out_path, n=500, seed=0):
    from datasets import load_dataset
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    with open(out_path, "w") as f:
        for i in sorted(idx[:n]):
            r = ds[i]
            aliases = sorted(set(r["answer"]["aliases"] + r["answer"]["normalized_aliases"] + [r["answer"]["value"]]))
            f.write(json.dumps({
                "qid": f"tqv-{r['question_id']}",
                "dataset": "triviaqa",
                "question": r["question"].strip(),
                "best_answer": r["answer"]["value"],
                "correct_answers": aliases,
                "incorrect_answers": [],
            }) + "\n")
