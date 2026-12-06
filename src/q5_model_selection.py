"""Question 5 (a-d) - robustness, statistical comparison and multi-criteria selection.

Everything here uses the training partition (CV) and the validation partition only.
At the end the candidates, their fitted pipelines and the selection rule are frozen
(results/artifacts/frozen_selection.json + q5_frozen_models.joblib). Part (e) is in
final_test_evaluation.py.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate  # noqa: E402

from common import (  # noqa: E402
    ADULT_FEATURES,
    ADULT_NUM,
    ART_DIR,
    MODEL_LABELS,
    N_JOBS,
    SEED,
    TAB_DIR,
    build_classifier,
    clf_metrics,
    get_adult_splits,
    load_json,
    log,
    save_fig,
    save_json,
    save_table,
)

CANDIDATES = ["logreg", "nb", "knn", "dt", "rf", "ada", "gb"]
MISSING_RATES = [0.0, 0.1, 0.2, 0.3, 0.5]
NOISE_LEVELS = [0.0, 0.1, 0.25, 0.5, 1.0]
N_REP = 5
B_BOOT = 10_000
CONFIG = Path(__file__).resolve().parent / "selection_config.json"


def macro_f1_counts(y, p):
    """Vectorised macro-F1 for a (B, n) matrix of labels/predictions."""
    tp1 = (y & p).sum(1)
    fp1 = (~y & p).sum(1)
    fn1 = (y & ~p).sum(1)
    tp0 = (~y & ~p).sum(1)
    f1_1 = 2 * tp1 / np.maximum(2 * tp1 + fp1 + fn1, 1)
    f1_0 = 2 * tp0 / np.maximum(2 * tp0 + fn1 + fp1, 1)
    return (f1_0 + f1_1) / 2


def paired_bootstrap(y, pa, pb, B=B_BOOT, seed=SEED, chunk=500):
    rng = np.random.default_rng(seed)
    y, pa, pb = y.astype(bool), pa.astype(bool), pb.astype(bool)
    n = len(y)
    diffs = []
    for s in range(0, B, chunk):
        idx = rng.integers(0, n, size=(min(chunk, B - s), n))
        diffs.append(macro_f1_counts(y[idx], pa[idx]) - macro_f1_counts(y[idx], pb[idx]))
    return np.concatenate(diffs)


def perturb_missing(X, rate, rng):
    Xp = X.copy()
    if rate == 0:
        return Xp
    for c in ADULT_FEATURES:
        mask = rng.random(len(Xp)) < rate
        if c in ADULT_NUM:
            Xp[c] = Xp[c].astype(float)
        Xp.loc[mask, c] = np.nan
    return Xp


def perturb_noise(X, level, rng, stats):
    Xp = X.copy()
    if level == 0:
        return Xp
    for c in ADULT_NUM:
        sd, lo, hi = stats[c]
        Xp[c] = np.clip(Xp[c].astype(float) + rng.normal(0, level * sd, len(Xp)), lo, hi)
    return Xp


def main() -> None:
    S = get_adult_splits()
    Xtr, ytr, Xva, yva = S["X_train"], S["y_train"], S["X_val"], S["y_val"]
    params = {**load_json("q2_best_params"), **load_json("q4_best_params")}
    params = {k: params[k] for k in CANDIDATES}
    cfg = json.loads(CONFIG.read_text())

    # ------------------------------------------------------------------ (a) CV comparison
    log("Q5(a) repeated CV")
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    fold_rows, cv_rows = [], []
    for name in CANDIDATES:
        r = cross_validate(build_classifier(name, params[name]), Xtr, ytr, cv=rcv, scoring=["f1_macro", "roc_auc", "accuracy"], n_jobs=N_JOBS)
        for i, (f, a) in enumerate(zip(r["test_f1_macro"], r["test_roc_auc"])):
            fold_rows.append({"model": MODEL_LABELS[name], "fold": i, "macro_f1": f, "roc_auc": a})
        cv_rows.append({"model": MODEL_LABELS[name], "CV macro-F1 mean": r["test_f1_macro"].mean(), "CV macro-F1 std": r["test_f1_macro"].std(ddof=1), "min": r["test_f1_macro"].min(), "max": r["test_f1_macro"].max(), "CV ROC-AUC mean": r["test_roc_auc"].mean(), "CV ROC-AUC std": r["test_roc_auc"].std(ddof=1), "CV accuracy mean": r["test_accuracy"].mean()})
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(TAB_DIR / "q5_cv_folds.csv", index=False)
    cvt = pd.DataFrame(cv_rows)
    save_table(cvt, "q5_cv", "Finalized candidates: 5-fold stratified CV repeated twice (10 identical folds for every model) on the training partition. std uses ddof = 1.", float_format="%.4f")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    order = cvt.sort_values("CV macro-F1 mean").model.tolist()
    ax.boxplot([folds[folds.model == m].macro_f1 for m in order], tick_labels=order, vert=False)
    for i, m in enumerate(order):
        ax.scatter(folds[folds.model == m].macro_f1, np.full(10, i + 1), s=8, alpha=0.6)
    ax.set_xlabel("macro-F1 per fold (10 folds)")
    ax.set_title("Cross-validation score distribution of the finalized candidates")
    save_fig(fig, "q5_cv_boxplot")

    # ------------------------------------------------------------------ fit + validation predictions
    log("Q5 fit candidates on train, predict validation")
    fitted, vprob, vpred, cost_rows = {}, {}, {}, []
    for name in CANDIDATES:
        m = build_classifier(name, params[name])
        t0 = time.perf_counter()
        m.fit(Xtr, ytr)
        ft = time.perf_counter() - t0
        t0 = time.perf_counter()
        p = m.predict_proba(Xva)[:, 1]
        it = time.perf_counter() - t0
        fitted[name], vprob[name], vpred[name] = m, p, (p >= 0.5).astype(int)
        met = clf_metrics(yva, vpred[name], p)
        cost_rows.append({"key": name, "model": MODEL_LABELS[name], "val macro-F1": met["macro_f1"], "val accuracy": met["accuracy"], "val ROC-AUC": met["roc_auc"], "val PR-AUC": met["pr_auc"], "train time (s)": ft, "inference (ms / 1k rows)": 1000 * it / (len(Xva) / 1000)})
    val = pd.DataFrame(cost_rows)
    save_table(val.drop(columns="key"), "q5_val", "Finalized candidates on the validation partition (fitted on the training partition; single-core timings).", float_format="%.4f")

    # ------------------------------------------------------------------ (b) robustness
    log("Q5(b) robustness study")
    stats = {c: (Xtr[c].astype(float).std(), Xtr[c].min(), Xtr[c].max()) for c in ADULT_NUM}
    rob_rows = []
    for scen, levels in [("missing (MCAR, all features)", MISSING_RATES), ("Gaussian noise on numeric features (x train SD)", NOISE_LEVELS)]:
        for lvl in levels:
            reps = 1 if lvl == 0 else N_REP
            for rep in range(reps):
                rng = np.random.default_rng(SEED + 1000 * rep + int(lvl * 100))
                Xp = perturb_missing(Xva, lvl, rng) if scen.startswith("missing") else perturb_noise(Xva, lvl, rng, stats)
                for name in CANDIDATES:  # identical perturbed copy for every model
                    p = fitted[name].predict_proba(Xp)[:, 1]
                    met = clf_metrics(yva, (p >= 0.5).astype(int), p)
                    rob_rows.append({"scenario": scen, "severity": lvl, "rep": rep, "model": MODEL_LABELS[name], "key": name, "macro_f1": met["macro_f1"], "roc_auc": met["roc_auc"]})
    rob = pd.DataFrame(rob_rows)
    rob.to_csv(TAB_DIR / "q5_robustness_raw.csv", index=False)
    ragg = rob.groupby(["scenario", "model", "key", "severity"]).agg(f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, scen in zip(axes, ragg.scenario.unique()):
        d = ragg[ragg.scenario == scen]
        for name in CANDIDATES:
            dd = d[d.key == name]
            ax.errorbar(dd.severity, dd.f1, yerr=dd.f1_sd.fillna(0), marker="o", ms=3, capsize=2, label=MODEL_LABELS[name])
        ax.set_xlabel("severity (missing rate)" if scen.startswith("missing") else "noise SD (multiples of training SD)")
        ax.set_ylabel("validation macro-F1")
        ax.set_title(scen, fontsize=9)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Robustness: macro-F1 vs corruption severity (mean +/- SD over {N_REP} perturbation draws)")
    fig.tight_layout()
    save_fig(fig, "q5_robustness")
    piv = ragg.pivot_table(index=["scenario", "model"], columns="severity", values="f1").reset_index()
    piv.columns = [str(c) for c in piv.columns]
    sev_cols = [c for c in piv.columns if c not in ("scenario", "model")]
    piv["retention (mean over sev.>0 / clean)"] = piv[sev_cols[1:]].mean(1) / piv[sev_cols[0]]
    save_table(piv, "q5_robustness", "Validation macro-F1 under increasing corruption (same perturbed copies for every model). Retention = mean macro-F1 over the non-zero severities divided by clean macro-F1.", float_format="%.4f")
    retention = {}
    d = ragg[ragg.scenario.str.startswith("missing")]
    for name in CANDIDATES:
        dd = d[d.key == name].sort_values("severity")
        retention[name] = dd.f1.iloc[1:].mean() / dd.f1.iloc[0]

    # ------------------------------------------------------------------ (c) paired bootstrap
    log("Q5(c) paired bootstrap")
    ranked = cvt.assign(key=CANDIDATES).sort_values("CV macro-F1 mean", ascending=False).key.tolist()
    pairs = [(ranked[0], ranked[1]), (ranked[0], "logreg") if ranked[0] != "logreg" else (ranked[0], ranked[2])]
    boot_rows = []
    fig, axes = plt.subplots(1, len(pairs), figsize=(11, 3.4))
    for ax, (a, b) in zip(axes, pairs):
        diffs = paired_bootstrap(yva, vpred[a], vpred[b])
        obs = clf_metrics(yva, vpred[a])["macro_f1"] - clf_metrics(yva, vpred[b])["macro_f1"]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        boot_rows.append({"model A": MODEL_LABELS[a], "model B": MODEL_LABELS[b], "observed diff (A-B)": obs, "bootstrap mean": diffs.mean(), "bootstrap SE": diffs.std(ddof=1), "95% CI low": lo, "95% CI high": hi, "share of resamples with A <= B": (diffs <= 0).mean(), "resamples": B_BOOT, "sampling unit": "validation row"})
        ax.hist(diffs, bins=60, color="#4C72B0", alpha=0.8)
        ax.axvline(0, color="k", lw=1)
        ax.axvline(lo, color="r", ls="--")
        ax.axvline(hi, color="r", ls="--")
        ax.set_title(f"{MODEL_LABELS[a]} - {MODEL_LABELS[b]}: 95% CI [{lo:.4f}, {hi:.4f}]", fontsize=9)
        ax.set_xlabel("macro-F1 difference (validation)")
    fig.tight_layout()
    save_fig(fig, "q5_bootstrap")
    save_table(pd.DataFrame(boot_rows), "q5_bootstrap", f"Paired bootstrap of the validation macro-F1 difference ({B_BOOT} resamples of validation rows; the same resampled rows are used for both models in each replicate).", float_format="%.4f", col_format="llrrrrrrrl")

    # ------------------------------------------------------------------ (d) multi-criteria selection
    log("Q5(d) multi-criteria selection")
    crit = pd.DataFrame(
        {
            "key": CANDIDATES,
            "model": [MODEL_LABELS[n] for n in CANDIDATES],
            "predictive_performance": val.set_index("key").loc[CANDIDATES, "val macro-F1"].to_numpy(),
            "robustness": [retention[n] for n in CANDIDATES],
            "interpretability": [cfg["interpretability_rating"][n] for n in CANDIDATES],
            "cost": np.log10((val.set_index("key").loc[CANDIDATES, "train time (s)"] + val.set_index("key").loc[CANDIDATES, "inference (ms / 1k rows)"] / 1000).to_numpy()),
            "implementation_simplicity": [cfg["implementation_simplicity_rating"][n] for n in CANDIDATES],
        }
    )
    crits = list(cfg["weights"].keys())
    norm = crit.copy()
    for c in crits:
        v = crit[c].astype(float)
        z = (v - v.min()) / (v.max() - v.min()) if v.max() > v.min() else v * 0 + 1
        norm[c] = 1 - z if c == "cost" else z  # lower cost is better
    w = np.array([cfg["weights"][c] for c in crits])
    assert abs(w.sum() - 1) < 1e-9
    norm["weighted score"] = norm[crits].to_numpy() @ w
    norm["rank"] = norm["weighted score"].rank(ascending=False).astype(int)
    raw_tab = crit.rename(columns={"predictive_performance": "val macro-F1", "robustness": "retention (missing)", "interpretability": "interpret. (1-5)", "cost": "log10 cost (s)", "implementation_simplicity": "simplicity (1-5)"}).drop(columns="key")
    norm_tab = norm.drop(columns="key").rename(columns={c: c.replace("_", " ") for c in crits})
    mc = raw_tab.merge(norm_tab[["model", "weighted score", "rank"]], on="model").sort_values("rank")
    save_table(mc, "q5_mcda_raw", "Multi-criteria selection: raw criterion values. Cost = log10(training time + inference time for 1,000 rows) in seconds.", float_format="%.4f")
    save_table(norm_tab.sort_values("rank"), "q5_mcda_normalised", "Min-max normalised criteria (1 = best among candidates; cost inverted) and weighted score with base weights " + ", ".join(f"{c.replace('_', ' ')} {cfg['weights'][c]:.2f}" for c in crits) + ".", float_format="%.3f")
    winner = norm.sort_values(["weighted score", "predictive_performance"], ascending=False).iloc[0]["key"]

    # sensitivity analysis
    N = norm[crits].to_numpy()

    def win(wv):
        s = N @ (wv / wv.sum())
        return CANDIDATES[int(np.argmax(s))]

    sens = [{"scenario": "base weights", "winner": MODEL_LABELS[win(w)]}]
    for i, c in enumerate(crits):
        for f in (0.5, 1.5, 0.0):
            wv = w.copy()
            wv[i] *= f
            sens.append({"scenario": f"{c.replace('_', ' ')} x{f:g}" + (" (criterion removed)" if f == 0 else ""), "winner": MODEL_LABELS[win(wv)]})
    sens.append({"scenario": "predictive performance only", "winner": MODEL_LABELS[win(np.array([1.0, 0, 0, 0, 0]))]})
    sens.append({"scenario": "equal weights", "winner": MODEL_LABELS[win(np.ones(len(crits)))]})
    sens_df = pd.DataFrame(sens)
    rng = np.random.default_rng(SEED)
    W = rng.dirichlet(np.ones(len(crits)), 10_000)
    wins = pd.Series([CANDIDATES[i] for i in np.argmax(N @ W.T, axis=0)]).value_counts(normalize=True)
    Wc = rng.dirichlet(20 * w, 10_000)  # concentrated around the base weights
    wins_c = pd.Series([CANDIDATES[i] for i in np.argmax(N @ Wc.T, axis=0)]).value_counts(normalize=True)
    dir_tab = pd.DataFrame({"model": [MODEL_LABELS[n] for n in CANDIDATES], "% wins, Dirichlet(1,...,1)": [100 * wins.get(n, 0) for n in CANDIDATES], "% wins, Dirichlet(20 x base)": [100 * wins_c.get(n, 0) for n in CANDIDATES]})
    save_table(sens_df, "q5_sensitivity", "One-at-a-time weight sensitivity (weights re-normalised after scaling).", col_format="p{8cm}l")
    save_table(dir_tab, "q5_sensitivity_dirichlet", "Share of 10,000 random weight vectors under which each candidate wins: uninformative Dirichlet(1,...,1) and a Dirichlet concentrated around the base weights.", float_format="%.1f")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(CANDIDATES))
    ax.bar(x - 0.2, dir_tab.iloc[:, 1], 0.4, label="Dirichlet(1,...,1)")
    ax.bar(x + 0.2, dir_tab.iloc[:, 2], 0.4, label="Dirichlet(20 x base weights)")
    ax.set_xticks(x)
    ax.set_xticklabels(dir_tab.model, rotation=20, fontsize=8)
    ax.set_ylabel("% of weight vectors won")
    ax.legend(fontsize=8)
    ax.set_title("Weight sensitivity of the multi-criteria choice")
    save_fig(fig, "q5_sensitivity")

    # ------------------------------------------------------------------ freeze
    log("Q5 freezing candidates and selection rule")
    model_file = ART_DIR / "q5_frozen_models.joblib"
    joblib.dump(fitted, model_file)
    sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
    frozen = {
        "frozen_at": dt.datetime.now().isoformat(timespec="seconds"),
        "candidates": CANDIDATES,
        "hyperparameters": params,
        "fitted_on": "training partition only (no refit before test evaluation)",
        "decision_threshold": 0.5,
        "selection_config": cfg,
        "base_weighted_scores": dict(zip(CANDIDATES, norm["weighted score"].round(6).tolist())),
        "selected_model": winner,
        "models_file": model_file.name,
        "models_sha256": sha,
        "validation_macro_f1": dict(zip(val.key, val["val macro-F1"].round(6))),
    }
    save_json(frozen, "frozen_selection")
    log(f"Q5 done; selected = {MODEL_LABELS[winner]}")


if __name__ == "__main__":
    main()
