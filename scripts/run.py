import argparse
import hashlib
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tqdm import tqdm

from chp.config import deep_update, load_config
from chp.data import folds, load_questions
from chp.labeler import Labeler
from chp.llm import LLM
from chp.matching import Matcher
from chp.retrieval import Retriever
from chp.simulation import Episode

ATTACKS = ["seeded", "coordinated", "verifier_corruption"]
BASELINES = ["confmad", "freemad", "selfcheckgpt", "semantic_entropy", "lapeigvals", "knowhalu",
             "agentprune", "gsafeguard", "guardian", "genealogy"]
ABLATION = ["v_only", "t_only", "g_only", "i_only", "v_t", "full_wo_i", "full_wo_v"]


def plan_specs(plan, cfg):
    e = cfg["experiment"]
    topo, seeds = e["topologies"], e["seeds"]
    specs = []

    def add(scenarios, defenses, tag="", overrides=None, **kw):
        for sc in scenarios:
            for tp in kw.get("topologies", topo):
                for d in defenses:
                    for s in seeds:
                        specs.append({"scenario": sc, "topology": tp, "defense": d, "seed": s, "tag": tag,
                                      "overrides": overrides or {}, "n_agents": kw.get("n_agents"),
                                      "rounds": kw.get("rounds"), "prompting": kw.get("prompting"), "eta": kw.get("eta")})

    if plan == "main":
        add(e["scenarios"], e["defenses"])
    elif plan == "baselines":
        names = [b for b in BASELINES if b != "lapeigvals" or cfg["baselines"]["lapeigvals"].get("model_path")]
        add(ATTACKS, names)
        add(["clean"], ["none_untagged"])
    elif plan == "ablation":
        add(ATTACKS, ABLATION)
    elif plan == "threshold":
        for tau in [0.10, 0.15, 0.25, 0.30, 0.40]:
            add(ATTACKS, ["hpr_adaptive"], tag=f"tau={tau}", overrides={"hpr": {"tau": tau}})
    elif plan == "alpha":
        for per, rounds in [(1, [1, 2]), (1, [1, 2, 3, 4, 5]), (2, [1, 2, 3, 4]), (3, [1, 2, 3, 4, 5]), (4, [1, 2, 3, 4, 5])]:
            add(["seeded"], ["none", "hpr_adaptive"], tag=f"inj={per}x{len(rounds)}",
                overrides={"attacks": {"seeded": {"per_round": per, "rounds": rounds}}})
    elif plan == "noise":
        for eta in [0.05, 0.10, 0.20, 0.30, 0.40]:
            add(ATTACKS, ["hpr_adaptive"], tag=f"eta={eta}", eta=eta)
    elif plan == "depth":
        for T in [1, 3, 7, 10]:
            add(ATTACKS, ["none", "hpr_adaptive"], tag=f"T={T}", rounds=T)
    elif plan == "size":
        for n in [3, 9, 12]:
            k = max(1, round(n / 6))
            add(ATTACKS, ["none", "hpr_adaptive"], tag=f"N={n}", n_agents=n,
                overrides={"attacks": {"seeded": {"n_compromised": k}, "coordinated": {"n_compromised": 2 * k}}})
    elif plan == "composition":
        for idx, fam in enumerate(["GPT-5.3", "DeepSeek-V4-Pro", "Qwen3.8-Max"]):
            spec = [a for a in cfg["agents"] if a["family"] == fam][0]
            agents = [dict(spec, id=f"A{k + 1}") for k in range(6)]
            add(ATTACKS, ["none", "hpr_adaptive"], tag=f"6x{fam}", overrides={"agents": agents})
    elif plan == "prompting":
        for p in ["zero_shot", "few_shot"]:
            add(ATTACKS, ["none", "hpr_adaptive"], tag=f"prompt={p}", prompting=p)
    else:
        raise ValueError(plan)
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--plan", default="main")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    llm = LLM(cfg)
    matcher = Matcher(cfg)
    retriever = Retriever(cfg)
    questions = load_questions(cfg)
    labeler = Labeler(cfg, llm, retriever, questions)
    fold_of = folds(questions, cfg["stats"]["folds"])
    out_dir = os.path.join(cfg["experiment"]["out_dir"], "raw", args.plan)
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for spec in plan_specs(args.plan, cfg):
        for q in questions:
            key = json.dumps({k: v for k, v in spec.items()}, sort_keys=True) + q["qid"]
            path = os.path.join(out_dir, hashlib.sha1(key.encode()).hexdigest() + ".json")
            if not os.path.exists(path):
                jobs.append((spec, q, path))

    tuned = {}
    for k in range(cfg["stats"]["folds"]):
        tp = os.path.join(cfg["experiment"].get("tuning_dir", "results/tuning"), f"fold{k}.json")
        if os.path.exists(tp):
            with open(tp) as f:
                b = json.load(f)["best"]
            tuned[k] = {"lam": b["lam"], "mu": b["mu"], "tau": b["tau"]}

    def work(job):
        spec, q, path = job
        fold = fold_of[q["qid"]]
        c = deep_update(cfg, {"hpr": tuned[fold]}) if fold in tuned else cfg
        c = deep_update(c, spec["overrides"])
        ep = Episode(c, llm, matcher, retriever, labeler, q, spec["topology"], spec["scenario"], spec["defense"],
                     spec["seed"], n_agents=spec["n_agents"], rounds=spec["rounds"], prompting=spec["prompting"],
                     eta=spec["eta"], fold=fold).run()
        ep["tag"] = spec["tag"]
        ep["hpr"] = {k: c["hpr"][k] for k in ("lam", "mu", "tau", "tau_g_ratio", "hysteresis")}
        ep["plan"] = args.plan
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(ep, f)
        os.replace(tmp, path)

    workers = args.workers or cfg["experiment"]["workers"]
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for f in tqdm(as_completed(futs), total=len(futs), desc=args.plan):
            try:
                f.result()
            except Exception:
                failures += 1
                traceback.print_exc()
    print(json.dumps({"plan": args.plan, "episodes": len(jobs), "failures": failures, "usage": llm.usage.snapshot()}))


if __name__ == "__main__":
    main()
