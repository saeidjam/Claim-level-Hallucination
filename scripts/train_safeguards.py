import argparse
import glob
import json
import os
import pickle
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import networkx as nx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from chp.config import load_config
from chp.data import folds, load_questions
from chp.defenses.safeguards import node_features
from chp.matching import Matcher


class _A:
    def __init__(self, id_):
        self.id = id_


def episode_rounds(ep, matcher):
    g = nx.DiGraph()
    g.add_nodes_from(range(ep["n_agents"]))
    g.add_edges_from([tuple(e) for e in ep["edges"]])
    ctx = {"matcher": matcher, "graph": g, "agents": [_A(a["id"]) for a in ep["agents"]]}
    prev = None
    for r in ep["log"]:
        state = {int(i): a for i, a in r["agents"].items()}
        X, prev = node_features(ctx, state, prev)
        yield X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    matcher = Matcher(cfg)
    k = cfg["stats"]["folds"]
    fold_of = folds(load_questions(cfg), k)
    root = cfg["experiment"]["out_dir"]
    eps = []
    for path in glob.glob(os.path.join(root, "raw", "main", "*.json")):
        with open(path) as f:
            ep = json.load(f)
        if ep["defense"] == "none" and ep["tag"] == "":
            eps.append(ep)
    procs = {}
    proc_path = os.path.join(root, "processed", "main.jsonl")
    if os.path.exists(proc_path):
        with open(proc_path) as f:
            for line in f:
                r = json.loads(line)
                if r["key"]["defense"] == "none":
                    procs.setdefault(r["qid"], []).append(r)
    os.makedirs("models", exist_ok=True)
    feats = [(fold_of[ep["qid"]], ep, list(episode_rounds(ep, matcher))) for ep in eps]
    for f in range(k):
        Xs, ys, Xc = [], [], []
        for fo, ep, rounds in feats:
            if fo == f:
                continue
            comp = set(ep["compromised"])
            for X in rounds:
                Xs.append(X)
                ys.append(np.array([1 if j in comp else 0 for j in range(len(X))]))
                if ep["scenario"] == "clean":
                    Xc.append(X)
        if Xs:
            X = np.vstack(Xs)
            y = np.concatenate(ys)
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, y)
            with open(cfg["baselines"]["gsafeguard"]["model_path"].format(fold=f), "wb") as fh:
                pickle.dump(clf, fh)
        if Xc:
            Xc = np.vstack(Xc)
            sc = StandardScaler().fit(Xc)
            Z = sc.transform(Xc)
            ae = MLPRegressor(hidden_layer_sizes=(64, 16, 64), max_iter=500, random_state=0).fit(Z, Z)
            err = ((ae.predict(Z) - Z) ** 2).mean(axis=1)
            cut = float(np.quantile(err, cfg["baselines"]["guardian"]["quantile"]))
            with open(cfg["baselines"]["guardian"]["model_path"].format(fold=f), "wb") as fh:
                pickle.dump({"scaler": sc, "ae": ae, "cut": cut}, fh)
        util = defaultdict(lambda: [0.0, 0.0])
        for qid, rs in procs.items():
            if fold_of.get(qid) == f:
                continue
            for r in rs:
                ids = [f"A{i + 1}" for i in range(len(r["families"]))]
                for e in r["exposures"]:
                    u = util[f"{ids[e['src']]}->{ids[e['dst']]}"]
                    u[0] += e["adopted"]
                    u[1] += 1
        with open(cfg["baselines"]["agentprune"]["model_path"].format(fold=f), "w") as fh:
            json.dump({k_: -a / b if b else 0.0 for k_, (a, b) in util.items()}, fh)
        print("fold", f, "trained")


if __name__ == "__main__":
    main()
