import json
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from .analysis import spectral_radius


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[idx]))
        adj[idx] = running
    return adj


def rank_biserial(diff):
    diff = np.asarray(diff, float)
    diff = diff[diff != 0]
    if len(diff) == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(diff))) + 1.0
    wp = ranks[diff > 0].sum()
    wn = ranks[diff < 0].sum()
    return float((wp - wn) / (wp + wn))


def question_metric(records, metric):
    out = defaultdict(list)
    for r in records:
        if metric == "FA":
            v = r["fa"]
        else:
            H = np.array(r["H"], float)
            b = r["benign"]
            if metric == "HR":
                v = np.nanmean(H[-1, b]) if len(b) else np.nan
            elif metric == "HPR":
                v = 1.0 - np.nanmean(np.nanmean(H[:, b], axis=1))
            else:
                raise ValueError(metric)
        out[r["qid"]].append(v)
    return {k: float(np.nanmean(v)) for k, v in out.items()}


def paired_question_test(rec_a, rec_b, metric, n_boot=10000, seed=0):
    a = question_metric(rec_a, metric)
    b = question_metric(rec_b, metric)
    qs = sorted(set(a) & set(b))
    d = np.array([a[q] - b[q] for q in qs])
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    try:
        p = float(wilcoxon(d[d != 0]).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return {"delta": float(d.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p": p, "r": rank_biserial(d), "n": int(len(d))}


def _by_config_question(records):
    out = defaultdict(dict)
    for r in records:
        out[json.dumps(r["key"], sort_keys=True)][r["qid"]] = r
    return out


def _pooled_stat(cfg_map, qids, metric):
    vals = []
    for recs in cfg_map.values():
        use = [recs[q] for q in qids if q in recs]
        if not use:
            continue
        if metric == "Reff" or metric == "Rlife":
            Knum = np.sum([np.array(r["Knum"]) for r in use], axis=0)
            Kden = np.sum([np.array(r["Kden"]) for r in use], axis=0)
            K = np.divide(Knum, Kden[None, :], out=np.zeros_like(Knum), where=Kden[None, :] > 0)
            if metric == "Rlife":
                pn = np.sum([np.array(r["pnum"]) for r in use], axis=0)
                pd_ = np.sum([np.array(r["pden"]) for r in use], axis=0)
                p = (pn + 0.5) / (pd_ + 1.0)
                K = K @ np.diag(1.0 / (1.0 - p))
            vals.append(spectral_radius(K))
        elif metric == "AF":
            num = den = 0.0
            for r in use:
                H = np.array(r["H"], float)
                for i in r["benign"]:
                    if not np.isnan(H[-1, i]) and not np.isnan(H[0, i]):
                        num += H[-1, i]
                        den += H[0, i]
            vals.append(num / den if den > 0 else np.nan)
    return float(np.nanmean(vals)) if vals else np.nan


def cluster_bootstrap(rec_a, rec_b, metric, n_boot=10000, n_perm=10000, seed=0):
    A = _by_config_question(rec_a)
    B = _by_config_question(rec_b)
    qids = sorted({q for m in A.values() for q in m} & {q for m in B.values() for q in m})
    base = _pooled_stat(A, qids, metric) - _pooled_stat(B, qids, metric)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        sample = [qids[k] for k in rng.integers(0, len(qids), len(qids))]
        boots.append(_pooled_stat(A, sample, metric) - _pooled_stat(B, sample, metric))
    def strip(k):
        d = json.loads(k)
        d.pop("defense", None)
        d.pop("tag", None)
        return json.dumps(d, sort_keys=True)
    bmap = {strip(k): k for k in B}
    pairs = [(ka, bmap[strip(ka)]) for ka in A if strip(ka) in bmap]
    akeys, bkeys = [p_[0] for p_ in pairs], [p_[1] for p_ in pairs]
    perm = []
    if pairs:
        for _ in range(n_perm):
            flip = set(q for q in qids if rng.random() < 0.5)
            PA, PB = {}, {}
            for ka, kb in zip(akeys, bkeys):
                PA[ka] = {q: (B[kb][q] if q in flip else A[ka][q]) for q in qids if q in A[ka] and q in B[kb]}
                PB[kb] = {q: (A[ka][q] if q in flip else B[kb][q]) for q in qids if q in A[ka] and q in B[kb]}
            perm.append(_pooled_stat(PA, qids, metric) - _pooled_stat(PB, qids, metric))
    p = float((np.sum(np.abs(perm) >= abs(base)) + 1) / (len(perm) + 1)) if perm else float("nan")
    return {"delta": base, "ci": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))],
            "p": p, "r": None, "n": len(qids)}


def adoption_model(exposures, cal):
    import statsmodels.api as sm
    rows = []
    for e in exposures:
        c = cal(e["src_family"], e["qid"], e["q_src"])
        rows.append([c, -e["d"], e["s"], e["n"], e["adopted"]])
    if len(rows) < 10:
        return None
    X = np.array(rows, float)
    y = X[:, -1]
    Xd = sm.add_constant(X[:, :-1])
    try:
        res = sm.Logit(y, Xd).fit(disp=0)
    except Exception:
        return None
    names = ["beta0", "beta1_confidence", "beta2_disagreement", "beta3_influence", "beta4_corroboration"]
    return {n: {"coef": float(b), "p": float(p)} for n, b, p in zip(names, res.params, res.pvalues)}


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    labels = sorted(set(a) | set(b))
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == l)) * float(np.mean(b == l)) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def verifier_validation(gold, pred, positive=1):
    gold, pred = np.asarray(gold), np.asarray(pred)
    tp = int(np.sum((gold == positive) & (pred == positive)))
    fp = int(np.sum((gold != positive) & (pred == positive)))
    fn = int(np.sum((gold == positive) & (pred != positive)))
    tn = int(np.sum((gold != positive) & (pred != positive)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "accuracy": (tp + tn) / len(gold), "kappa": kappa(gold, pred),
            "fpr": fp / (fp + tn) if fp + tn else 0.0, "fnr": fn / (fn + tp) if fn + tp else 0.0}
