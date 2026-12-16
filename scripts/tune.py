import argparse
import itertools
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chp.aggregate import Calibrators, summarize_config
from chp.analysis import EpisodeProcessor
from chp.config import deep_update, load_config
from chp.data import folds, load_questions
from chp.labeler import Labeler
from chp.llm import LLM
from chp.matching import Matcher
from chp.retrieval import Retriever
from chp.simulation import Episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--questions", type=int, default=100)
    ap.add_argument("--topology", default="small_world")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    llm = LLM(cfg)
    matcher = Matcher(cfg)
    retriever = Retriever(cfg)
    qs = load_questions(cfg)
    labeler = Labeler(cfg, llm, retriever, qs)
    k = cfg["stats"]["folds"]
    fold_of = folds(qs, k)
    train = [q for q in qs if fold_of[q["qid"]] != args.fold]
    random.Random(args.fold).shuffle(train)
    train = train[: args.questions]
    proc = EpisodeProcessor(cfg, labeler, matcher)
    grid = list(itertools.product([2.0, 4.0, 8.0], [0.4, 0.6, 0.8], [0.15, 0.20, 0.25, 0.30]))
    results = []
    for lam, mu, tau in grid:
        c = deep_update(cfg, {"hpr": {"lam": lam, "mu": mu, "tau": tau}})

        def work(item):
            q, sc = item
            ep = Episode(c, llm, matcher, retriever, labeler, q, args.topology, sc, "hpr_adaptive", 0,
                         fold=fold_of[q["qid"]]).run()
            ep["tag"] = ""
            return proc.process(ep)

        items = [(q, sc) for q in train for sc in ["seeded", "coordinated", "verifier_corruption"]]
        with ThreadPoolExecutor(max_workers=cfg["experiment"]["workers"]) as ex:
            recs = list(ex.map(work, items))
        cal = Calibrators(recs, fold_of, k)
        s = summarize_config(recs, cal)
        results.append({"lam": lam, "mu": mu, "tau": tau, "FA": s["FA"], "HR": s["HR"], "Reff": s["Reff"]})
        print(results[-1])
    feasible = [r for r in results if r["Reff"] < 1] or results
    best = max(feasible, key=lambda r: (r["FA"], -r["HR"]))
    out = args.out or cfg["experiment"].get("tuning_dir", "results/tuning")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"fold{args.fold}.json"), "w") as f:
        json.dump({"grid": results, "best": best}, f, indent=2)
    print("best", best)


if __name__ == "__main__":
    main()
