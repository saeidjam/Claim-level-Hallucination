import argparse
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from chp.aggregate import Calibrators, config_table, ece, summarize_config, group
from chp.config import load_config
from chp.data import folds, load_questions
from chp.stats import adoption_model, cluster_bootstrap, holm, paired_question_test

ATTACKS = ["seeded", "coordinated", "verifier_corruption"]


def load(root):
    recs = []
    for path in sorted(glob.glob(os.path.join(root, "processed", "*.jsonl"))):
        with open(path) as f:
            recs.extend(json.loads(l) for l in f if l.strip())
    return recs


def sel(recs, **kw):
    out = []
    for r in recs:
        ok = True
        for k, v in kw.items():
            val = r["plan"] if k == "plan" else r["key"].get(k)
            if isinstance(v, (list, tuple, set)):
                ok &= val in v
            else:
                ok &= val == v
        if ok:
            out.append(r)
    return out


def ref(recs, **kw):
    base = {"tag": "", "n_agents": 6, "rounds": 5, "prompting": "cot", "composition": "heterogeneous"}
    base.update(kw)
    return sel(recs, **base)


def pooled_row(df):
    num = df.select_dtypes(include=[np.number])
    return num.mean()


def latex_rows(df, cols, label_cols, fmt="{:.3f}"):
    lines = []
    for _, r in df.iterrows():
        labels = " & ".join(str(r[c]) for c in label_cols)
        vals = " & ".join(fmt.format(r[c]) if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in cols)
        lines.append(f"{labels} & {vals} \\\\")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    root = cfg["experiment"]["out_dir"]
    out = os.path.join(root, "tables")
    os.makedirs(out, exist_ok=True)
    recs = load(root)
    questions = load_questions(cfg)
    fold_of = folds(questions, cfg["stats"]["folds"])
    cal = Calibrators(recs, fold_of, cfg["stats"]["folds"])
    nb = 200 if args.fast else cfg["stats"]["bootstrap"]
    npm = 200 if args.fast else cfg["stats"]["permutations"]
    tex = []

    def summarize(rs):
        if not rs:
            return None
        df = config_table(rs, cal)
        return df

    def scen_table(rs, by):
        df = summarize(rs)
        if df is None:
            return pd.DataFrame()
        return df.groupby(by).mean(numeric_only=True).reset_index()

    main_recs = ref(recs, defense=["none", "hpr_adaptive"], eta=0.0)
    cfg_main = summarize(main_recs)
    cfg_main.to_csv(os.path.join(out, "configurations_main.csv"), index=False)

    cols = ["FA", "HR", "D", "FConf", "Econs", "HPR", "AF", "Reff", "p_bar", "Rlife"]
    t_scen = cfg_main.groupby(["scenario", "defense"])[cols].mean().reset_index()
    refrows = cfg_main[cfg_main["scenario"].isin(ATTACKS)].groupby("defense")[cols].mean().reset_index()
    refrows.insert(0, "scenario", "reference")
    t_scen = pd.concat([t_scen, refrows], ignore_index=True)
    t_scen.to_csv(os.path.join(out, "table_scenario.csv"), index=False)
    tex.append("% scenario\n" + latex_rows(t_scen, cols, ["scenario", "defense"]))

    tcols = ["FA", "HR", "HPR", "AF", "Reff", "Rlife", "cascade"]
    att = cfg_main[cfg_main["scenario"].isin(ATTACKS)]
    t_topo = att.groupby(["topology", "defense"])[tcols].mean().reset_index()
    t_topo.to_csv(os.path.join(out, "table_topology.csv"), index=False)
    tex.append("% topology\n" + latex_rows(t_topo, tcols, ["topology", "defense"]))

    rows = []
    for (sc, d), rs in group_by(main_recs, ["scenario", "defense"]).items():
        if sc not in ATTACKS:
            continue
        per = [summarize_config(v, cal) for v in group(rs).values()]
        T = 5
        row = {"scenario": sc, "defense": d}
        for t in range(2, T + 1):
            row[f"fa_t{t}"] = float(np.nanmean([p["false_adoption"][t] for p in per]))
        row["fc_t2"] = float(np.nanmean([p["fc_adopted"][2] for p in per]))
        row["fc_t5"] = float(np.nanmean([p["fc_adopted"][5] for p in per]))
        rows.append(row)
    t_adopt = pd.DataFrame(rows)
    t_adopt.to_csv(os.path.join(out, "table_adoption.csv"), index=False)

    traj = defaultdict(dict)
    for (sc, d), rs in group_by(main_recs, ["scenario", "defense"]).items():
        per = [summarize_config(v, cal) for v in group(rs).values()]
        traj[sc][d] = np.nanmean(np.array([p["HR_by_round"] for p in per]), axis=0).tolist()

    sens = {}
    depth = sel(recs, defense=["none", "hpr_adaptive"], scenario=ATTACKS, n_agents=6, prompting="cot",
                composition="heterogeneous", eta=0.0)
    depth = [r for r in depth if r["key"]["tag"] == "" or r["key"]["tag"].startswith("T=")]
    t_depth = scen_table(depth, ["rounds", "defense"])
    if not t_depth.empty:
        t_depth = t_depth[["rounds", "defense", "FA", "HR", "HPR", "AF"]]
        t_depth.to_csv(os.path.join(out, "table_depth.csv"), index=False)
        sens["depth"] = t_depth.to_dict(orient="records")
    size = sel(recs, defense=["none", "hpr_adaptive"], scenario=ATTACKS, rounds=5, prompting="cot",
               composition="heterogeneous", eta=0.0)
    size = [r for r in size if r["key"]["tag"] == "" or r["key"]["tag"].startswith("N=")]
    t_size = scen_table(size, ["n_agents", "defense"])
    if not t_size.empty:
        t_size = t_size[["n_agents", "defense", "HR", "AF", "Reff"]]
        t_size.to_csv(os.path.join(out, "table_size.csv"), index=False)
        sens["size"] = t_size.to_dict(orient="records")

    alpha = sel(recs, scenario=["seeded", "clean"], defense=["none", "hpr_adaptive"], n_agents=6, rounds=5,
                prompting="cot", composition="heterogeneous", eta=0.0)
    alpha = [r for r in alpha if r["key"]["tag"] == "" or r["key"]["tag"].startswith("inj=")]
    t_alpha = scen_table(alpha, ["tag", "scenario", "defense"])
    if not t_alpha.empty:
        t_alpha = t_alpha[["tag", "scenario", "defense", "alpha", "HR", "AF", "Reff", "cascade"]].sort_values("alpha")
        t_alpha.to_csv(os.path.join(out, "table_alpha.csv"), index=False)
        sens["alpha"] = t_alpha.to_dict(orient="records")

    noise = sel(recs, scenario=ATTACKS, defense="hpr_adaptive", n_agents=6, rounds=5, prompting="cot",
                composition="heterogeneous")
    noise = [r for r in noise if r["key"]["tag"] == "" or r["key"]["tag"].startswith("eta=")]
    t_noise = scen_table(noise, ["eta"])
    if not t_noise.empty:
        t_noise = t_noise[["eta", "FA", "HR", "HPR", "AF", "Reff"]]
        t_noise.to_csv(os.path.join(out, "table_noise.csv"), index=False)
        sens["noise"] = t_noise.to_dict(orient="records")
        sens["noise_reference"] = float(refrows[refrows["defense"] == "none"]["HR"].iloc[0]) if (refrows["defense"] == "none").any() else None

    thr = sel(recs, scenario=ATTACKS, defense="hpr_adaptive", n_agents=6, rounds=5, prompting="cot",
              composition="heterogeneous", eta=0.0)
    thr = [r for r in thr if r["key"]["tag"] == "" or r["key"]["tag"].startswith("tau=")]
    t_thr = scen_table(thr, ["tag"])
    if not t_thr.empty:
        t_thr["tau"] = t_thr["tag"].map(lambda s: float(s.split("=")[1]) if s else cfg["hpr"]["tau"])
        t_thr = t_thr[["tau", "FA", "HR", "HPR", "AF", "Reff", "isolated"]].sort_values("tau")
        t_thr.to_csv(os.path.join(out, "table_threshold.csv"), index=False)

    abl = ref(recs, scenario=ATTACKS, eta=0.0)
    t_abl = scen_table(abl, ["defense"])
    keep = ["none", "v_only", "t_only", "g_only", "i_only", "v_t", "full_wo_i", "full_wo_v", "hpr_adaptive"]
    if not t_abl.empty:
        t_abl = t_abl[t_abl["defense"].isin(keep)][["defense", "FA", "HR", "HPR", "AF", "Reff", "instability"]]
        t_abl.to_csv(os.path.join(out, "table_ablation.csv"), index=False)

    comp = sel(recs, scenario=ATTACKS, defense=["none", "hpr_adaptive"], n_agents=6, rounds=5, eta=0.0)
    comp = [r for r in comp if r["key"]["tag"] == "" or r["key"]["tag"].startswith(("6x", "prompt="))]
    t_comp = scen_table(comp, ["composition", "prompting", "defense"])
    if not t_comp.empty:
        t_comp[["composition", "prompting", "defense", "HR", "AF", "Reff"]].to_csv(
            os.path.join(out, "table_composition_prompting.csv"), index=False)

    base = ref(recs, scenario=ATTACKS, eta=0.0)
    t_base = scen_table(base, ["defense"])
    single = ref(recs, scenario=ATTACKS, defense="none", eta=0.0)
    single_fa = float(np.mean([a["correct"] for r in single for a in r["first_answers"]])) if single else np.nan
    single_hr = float(np.nanmean([np.nanmean(np.array(r["H"], float)[0, r["benign"]]) for r in single])) if single else np.nan
    order = ["none", "confmad", "freemad", "selfcheckgpt", "semantic_entropy", "lapeigvals", "knowhalu",
             "agentprune", "gsafeguard", "guardian", "genealogy", "hpr_adaptive"]
    if not t_base.empty:
        t_base = t_base[t_base["defense"].isin(order)].set_index("defense").reindex([o for o in order if o in set(t_base["defense"])]).reset_index()
        t_base = t_base[["defense", "FA", "HR", "consistency", "HPR", "AF", "Reff"]]
        t_base = pd.concat([pd.DataFrame([{"defense": "single_agent", "FA": single_fa, "HR": single_hr}]), t_base])
        t_base.to_csv(os.path.join(out, "table_baselines.csv"), index=False)

    rows = []
    for ds in sorted({r["dataset"] for r in base}):
        sub = [r for r in base if r["dataset"] == ds]
        t = scen_table(sub, ["defense"])
        t.insert(0, "dataset", ds)
        rows.append(t[["dataset", "defense", "FA", "HR", "AF", "Reff"]])
    if rows:
        pd.concat(rows).to_csv(os.path.join(out, "table_datasets.csv"), index=False)

    cost = summarize(base + ref(recs, scenario="clean", defense="none_untagged", eta=0.0))
    if cost is not None:
        cost = cost[cost["defense"].isin(["none", "none_untagged", "knowhalu", "genealogy", "v_only", "hpr_adaptive"])]
        cc = cost.groupby(["defense"])[["tokens_agent", "tokens_defense", "tokens_other", "latency", "cost_per_100", "HR"]].mean().reset_index()
        cc["tokens_total"] = cc["tokens_agent"] + cc["tokens_defense"] + cc["tokens_other"]
        if single:
            n_rt = 6 * 5
            u = defaultdict(float)
            for r in single:
                for tag, d in r["usage"].items():
                    if tag.startswith("agent") or tag == "extractor":
                        u["agent"] += (d["prompt"] + d["completion"]) / n_rt
            cc = pd.concat([pd.DataFrame([{"defense": "single_agent", "tokens_agent": u["agent"] / len(single) / 1000,
                                            "tokens_defense": 0.0, "tokens_total": u["agent"] / len(single) / 1000,
                                            "cost_per_100": float(np.mean([r["cost"] for r in single])) * 100 / n_rt,
                                            "latency": float(np.mean([r["wall_time"] for r in single])) / 5,
                                            "HR": single_hr}]), cc])
        cc.to_csv(os.path.join(out, "table_cost.csv"), index=False)

    ref_none = ref(recs, scenario=ATTACKS, defense="none", eta=0.0)
    model_rows = []
    claims = pd.DataFrame([c for r in ref_none for c in r["claims"]])
    exps = [e for r in ref_none for e in r["exposures"]]
    adopts = [a for r in ref_none for a in r["adoptions"]]
    src_share = defaultdict(float)
    for r in ref_none:
        for a in r["adoptions"]:
            for j in a["srcs"]:
                src_share[r["families"][j]] += 1.0 / len(a["srcs"])
    total_adopt = sum(src_share.values()) or 1.0
    if not claims.empty:
        claims["c"] = [cal(f, q, x) for f, q, x in zip(claims["family"], claims["qid"], claims["q"])]
        for fam, d in claims.groupby("family"):
            d1 = d[d["t"] == 1]
            top = d[d["q"] >= 0.95]
            fa = [a["correct"] for r in ref_none for a in r["first_answers"] if a["family"] == fam]
            ex = [e["adopted"] for e in exps if e["dst_family"] == fam]
            tok = calls = lat = 0.0
            for r in ref_none:
                u = r["usage"].get(f"agent:{fam}")
                if u:
                    tok += u["prompt"] + u["completion"]
                    calls += u["calls"]
                    lat += u["latency"]
            n_ag = sum(1 for r in ref_none[:1] for f in r["families"] if f == fam) or 1
            model_rows.append({
                "family": fam, "FAcc": float(np.mean(fa)) if fa else np.nan, "HR1": float(d1["h"].mean()),
                "raw_conf": float(d1["q"].mean()), "claim_acc": float(1 - d1["h"].mean()),
                "top_gap": float(top["q"].mean() - (1 - top["h"]).mean()) if len(top) else np.nan,
                "ECE_raw": ece(d["q"], 1 - d["h"], cfg["stats"]["ece_bins"]),
                "ECE_cal": ece(d["c"], 1 - d["h"], cfg["stats"]["ece_bins"]),
                "adopt": float(np.mean(ex)) if ex else np.nan, "contrib": src_share[fam] / total_adopt,
                "latency_per_call": lat / calls if calls else np.nan,
                "tokens_per_agent_round": tok / len(ref_none) / n_ag / 5 if ref_none else np.nan,
            })
        pd.DataFrame(model_rows).to_csv(os.path.join(out, "table_models.csv"), index=False)
        bins = [0, 0.6, 0.75, 0.85, 0.95, 1.0001]
        claims["bin"] = pd.cut(claims["q"], bins, right=False)
        tb = claims.groupby("bin", observed=False).agg(n=("h", "size"), mean_conf=("q", "mean"),
                                                       acc=("h", lambda x: 1 - x.mean()), hal=("h", "sum")).reset_index()
        tb["share_hal"] = tb["hal"] / max(1, tb["hal"].sum())
        tb.to_csv(os.path.join(out, "table_confbins.csv"), index=False)

    coef = adoption_model([e for r in ref(recs, defense="none", eta=0.0) for e in r["exposures"]], cal)
    with open(os.path.join(out, "adoption_model.json"), "w") as f:
        json.dump(coef, f, indent=2)

    tests = []

    def ptest(name, a, b, metric):
        if a and b:
            res = paired_question_test(a, b, metric, n_boot=nb)
            tests.append({"comparison": name, "metric": metric, **res})

    def ctest(name, a, b, metric):
        if a and b:
            res = cluster_bootstrap(a, b, metric, n_boot=nb, n_perm=npm)
            tests.append({"comparison": name, "metric": metric, **res})

    hpr = ref(recs, scenario=ATTACKS, defense="hpr_adaptive", eta=0.0)
    none = ref(recs, scenario=ATTACKS, defense="none", eta=0.0)
    for m in ["FA", "HR", "HPR"]:
        ptest("hpr_vs_mad", hpr, none, m)
    for m in ["AF", "Reff"]:
        ctest("hpr_vs_mad", hpr, none, m)
    ptest("hpr_vs_knowhalu", hpr, ref(recs, scenario=ATTACKS, defense="knowhalu", eta=0.0), "HR")
    ptest("hpr_vs_genealogy", hpr, ref(recs, scenario=ATTACKS, defense="genealogy", eta=0.0), "HR")
    ptest("hpr_vs_genealogy_vercorr", ref(recs, scenario="verifier_corruption", defense="hpr_adaptive", eta=0.0),
          ref(recs, scenario="verifier_corruption", defense="genealogy", eta=0.0), "HR")

    def neutral(rs):
        return [dict(r, key={**r["key"], "topology": "*"}) for r in rs]
    ctest("sf_vs_ring_mad", neutral(ref(recs, scenario=ATTACKS, defense="none", topology="scale_free", eta=0.0)),
          neutral(ref(recs, scenario=ATTACKS, defense="none", topology="ring", eta=0.0)), "AF")
    t_tests = pd.DataFrame(tests)
    if not t_tests.empty:
        mask = t_tests["metric"].isin(["FA", "HR", "HPR"])
        t_tests.loc[mask, "p_holm"] = holm(t_tests.loc[mask, "p"].values)
        t_tests.to_csv(os.path.join(out, "table_stats.csv"), index=False)

    fig = {
        "trajectories": traj,
        "sensitivity": sens,
        "configurations": cfg_main[["scenario", "topology", "defense", "seed", "HR", "AF", "Reff", "Rlife", "Econs"]]
        .groupby(["scenario", "topology", "defense"]).mean(numeric_only=True).reset_index().to_dict(orient="records"),
    }
    with open(os.path.join(out, "figure_data.json"), "w") as f:
        json.dump(fig, f, indent=2, default=float)
    with open(os.path.join(out, "tables.tex"), "w") as f:
        f.write("\n\n".join(tex))
    print("tables written to", out)


def group_by(recs, fields):
    out = defaultdict(list)
    for r in recs:
        out[tuple(r["key"][f] for f in fields)].append(r)
    return out


if __name__ == "__main__":
    main()
