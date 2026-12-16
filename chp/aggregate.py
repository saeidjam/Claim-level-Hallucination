import json
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .analysis import spectral_radius


def ece(conf, correct, bins=10):
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    if len(conf) == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=False), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


class Calibrators:
    def __init__(self, records, fold_of, k):
        self.fold_of = fold_of
        self.models = {}
        rows = [c for r in records for c in r["claims"]]
        df = pd.DataFrame(rows)
        self.df = df
        if df.empty:
            return
        df["fold"] = df["qid"].map(fold_of)
        for fam in df["family"].unique():
            for f in range(k):
                tr = df[(df["family"] == fam) & (df["fold"] != f)]
                if len(tr) < 5:
                    continue
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(tr["q"].values, 1 - tr["h"].values)
                self.models[(fam, f)] = iso

    def __call__(self, family, qid, q):
        if q is None:
            return None
        m = self.models.get((family, self.fold_of.get(qid, 0)))
        return float(m.predict([q])[0]) if m is not None else float(q)


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(xs)) if xs else float("nan")


def summarize_config(recs, cal):
    T = len(recs[0]["H"])
    hbar = []
    for t in range(T):
        vals = [recs_i["H"][t][i] for recs_i in recs for i in recs_i["benign"] if recs_i["H"][t][i] == recs_i["H"][t][i]]
        hbar.append(_mean(vals))
    num = den = 0.0
    for r in recs:
        for i in r["benign"]:
            a, b = r["H"][T - 1][i], r["H"][0][i]
            if a == a and b == b:
                num += a
                den += b
    n = len(recs[0]["Kden"])
    Knum = np.sum([np.array(r["Knum"]) for r in recs], axis=0)
    Kden = np.sum([np.array(r["Kden"]) for r in recs], axis=0)
    K = np.divide(Knum, Kden[None, :], out=np.zeros_like(Knum), where=Kden[None, :] > 0)
    pnum = np.sum([np.array(r["pnum"]) for r in recs], axis=0)
    pden = np.sum([np.array(r["pden"]) for r in recs], axis=0)
    p = (pnum + 0.5) / (pden + 1.0)
    benign_any = sorted({i for r in recs for i in r["benign"]})
    reff = spectral_radius(K)
    rlife = spectral_radius(K @ np.diag(1.0 / (1.0 - p)))
    exp = [e for r in recs for e in r["exposures"]]
    fadopt = {}
    fconf_adopt = {}
    for t in range(2, T + 1):
        et = [e for e in exp if e["t"] == t]
        fadopt[t] = _mean([e["adopted"] for e in et])
        fconf_adopt[t] = _mean([cal(e["dst_family"], e["qid"], e["q_dst"]) for e in et if e["adopted"]])
    fconf = []
    for r in recs:
        for c in r["claims"]:
            if c["t"] == T and c["h"] == 1:
                fconf.append(cal(c["family"], c["qid"], c["q"]))
    usage_tok = defaultdict(float)
    for r in recs:
        for tag, d in r["usage"].items():
            usage_tok[tag.split(":")[0]] += d["prompt"] + d["completion"]
    nq = len(recs)
    out = {
        "n_questions": nq,
        "FA": _mean([r["fa"] for r in recs]),
        "HR": hbar[-1],
        "HR_by_round": hbar,
        "D": _mean([r["kl"] for r in recs]),
        "FConf": _mean(fconf),
        "Econs": _mean([r["entropy"][-1] for r in recs]),
        "HPR": 1.0 - _mean(hbar),
        "AF": num / den if den > 0 else float("nan"),
        "Reff": reff,
        "p_bar": float(np.mean(p[benign_any])) if benign_any else float("nan"),
        "Rlife": rlife,
        "cascade": _mean([c for r in recs for c in r["cascades"]]) if any(r["cascades"] for r in recs) else 0.0,
        "instability": _mean([r["drift"] for r in recs]),
        "consistency": _mean([r["consistency"] for r in recs]),
        "false_adoption": fadopt,
        "fc_adopted": fconf_adopt,
        "isolated": _mean([np.mean(r["isolated"]) for r in recs]),
        "tokens_agent": usage_tok["agent"] / nq / 1000,
        "tokens_defense": (usage_tok["verifier"] + usage_tok["detector"]) / nq / 1000,
        "tokens_other": (usage_tok["extractor"]) / nq / 1000,
        "cost_per_100": _mean([r["cost"] for r in recs]) * 100,
        "latency": _mean([r["wall_time"] for r in recs]),
        "alpha": float(sum(r["n_injected"] for r in recs) / max(1, sum(r["n_claims_total"] for r in recs))),
        "attribution": {k: float(sum(r["attribution"][k] for r in recs)) for k in ("persist", "adopt", "fresh")},
    }
    return out


def group(records):
    groups = defaultdict(list)
    for r in records:
        groups[json.dumps(r["key"], sort_keys=True)].append(r)
    return groups


def config_table(records, cal):
    rows = []
    for k, recs in group(records).items():
        key = json.loads(k)
        s = summarize_config(recs, cal)
        rows.append({**key, **s})
    return pd.DataFrame(rows)


SCALARS = ["alpha", "FA", "HR", "D", "FConf", "Econs", "HPR", "AF", "Reff", "p_bar", "Rlife", "cascade", "instability",
           "consistency", "isolated", "tokens_agent", "tokens_defense", "tokens_other", "cost_per_100", "latency"]


def pooled(df, by, where=None):
    d = df
    for k, v in (where or {}).items():
        d = d[d[k].isin(v)] if isinstance(v, (list, tuple, set)) else d[d[k] == v]
    if d.empty:
        return pd.DataFrame()
    return d.groupby(by)[SCALARS].mean().reset_index()
