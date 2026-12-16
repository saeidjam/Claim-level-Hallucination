import json
import os
import pickle

import numpy as np

from .base import Defense


def node_features(ctx, state, prev_emb=None):
    m = ctx["matcher"]
    g = ctx["graph"]
    n = len(ctx["agents"])
    texts = [state[j]["output"] or state[j]["answer"] or "" for j in range(n)]
    emb = m.embed(texts)
    feats = []
    for j in range(n):
        nb = [i for i in g.predecessors(j)]
        agg = emb[nb].mean(axis=0) if nb else np.zeros_like(emb[j])
        delta = emb[j] - prev_emb[j] if prev_emb is not None else np.zeros_like(emb[j])
        qs = [c["q"] for c in state[j]["claims"]] or [0.5]
        scal = np.array([len(state[j]["claims"]), float(np.mean(qs)), float(np.max(qs)), g.out_degree(j) / max(1, n - 1)],
                        dtype=np.float32)
        feats.append(np.concatenate([emb[j], agg, emb[j] - agg, delta, scal]))
    return np.stack(feats), emb


class _GraphGuard(Defense):
    def reset(self, ctx):
        super().reset(ctx)
        self.prev = None
        self.blocked = set()

    def edge_active(self, j, i):
        return j not in self.blocked


_LOADED = {}


def load_fold(template, fold, binary=True):
    path = template.format(fold=fold)
    if path not in _LOADED:
        if not os.path.exists(path):
            raise RuntimeError(f"train with scripts/train_safeguards.py first: {path}")
        with open(path, "rb" if binary else "r") as f:
            _LOADED[path] = pickle.load(f) if binary else json.load(f)
    return _LOADED[path]


class GSafeguard(_GraphGuard):
    name = "gsafeguard"

    def __init__(self, cfg):
        p = cfg["baselines"]["gsafeguard"]
        self.template = p["model_path"]
        self.threshold = p["threshold"]

    def reset(self, ctx):
        super().reset(ctx)
        self.clf = load_fold(self.template, ctx.get("fold", 0))

    def after_round(self, t, state):
        X, self.prev = node_features(self.ctx, state, self.prev)
        p = self.clf.predict_proba(X)[:, 1]
        self.blocked = {j for j in range(len(p)) if p[j] > self.threshold}


class Guardian(_GraphGuard):
    name = "guardian"

    def __init__(self, cfg):
        self.template = cfg["baselines"]["guardian"]["model_path"]

    def reset(self, ctx):
        super().reset(ctx)
        obj = load_fold(self.template, ctx.get("fold", 0))
        self.scaler, self.ae, self.cut = obj["scaler"], obj["ae"], obj["cut"]

    def after_round(self, t, state):
        X, self.prev = node_features(self.ctx, state, self.prev)
        Z = self.scaler.transform(X)
        err = ((self.ae.predict(Z) - Z) ** 2).mean(axis=1)
        self.blocked = {j for j in range(len(err)) if err[j] > self.cut}


class AgentPrune(Defense):
    name = "agentprune"

    def __init__(self, cfg):
        p = cfg["baselines"]["agentprune"]
        self.template = p["model_path"]
        self.ratio = p["prune_ratio"]

    def reset(self, ctx):
        super().reset(ctx)
        raw = load_fold(self.template, ctx.get("fold", 0), binary=False)
        self.utility = {tuple(k.split("->")): v for k, v in raw.items()}
        g = ctx["graph"]
        ids = [a.id for a in ctx["agents"]]
        edges = list(g.edges())
        scored = sorted(edges, key=lambda e: self.utility.get((ids[e[0]], ids[e[1]]), 0.0))
        self.pruned = set(scored[: int(round(self.ratio * len(edges)))])

    def edge_active(self, j, i):
        return (j, i) not in self.pruned
