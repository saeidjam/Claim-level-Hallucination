import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chp.config import load_config
from chp.llm import LLM
from chp.retrieval import Retriever
from chp.stats import kappa, verifier_validation
from chp.verifier import Verifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--out", default="results/tables/verifier_validation.json")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ver = Verifier(cfg, LLM(cfg), Retriever(cfg))
    gold, pred, a1, a2 = [], [], [], []
    with open(args.annotations) as f:
        for row in csv.DictReader(f):
            g = 1 if row["adjudicated"].strip().lower() in ("hallucinated", "contradicted", "unsupported", "1") else 0
            v = ver.verify(row["claim"], row["question"])
            gold.append(g)
            pred.append(0 if v == "SUP" else 1)
            if row.get("annotator1") and row.get("annotator2"):
                a1.append(row["annotator1"].strip().lower())
                a2.append(row["annotator2"].strip().lower())
    res = verifier_validation(gold, pred)
    if a1:
        res["kappa_annotators"] = kappa(a1, a2)
    res["n"] = len(gold)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
