"""Question 2 - Classification algorithms and error analysis (Adult).

Tuning: 5-fold stratified CV on the training partition, metric = macro-F1, same folds
for every model. The validation partition is used for reporting, imbalance study and
error analysis. The test partition is not loaded.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_validate  # noqa: E402

from common import (  # noqa: E402
    CLASS_NAMES,
    MODEL_LABELS,
    N_JOBS,
    SEED,
    TAB_DIR,
    build_classifier,
    clf_metrics,
    cv_splitter,
    get_adult_splits,
    json_params,
    log,
    positive_scores,
    save_fig,
    save_json,
    save_table,
)

GRIDS = {
    "logreg": {
        "clf__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        "clf__class_weight": [None, "balanced"],
    },
    "nb": {
        "clf__alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
        "prep__num__kbins__n_bins": [3, 5, 10, 20, 40],
    },
    "gnb": {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 0.3]},
    "knn": {
        "clf__n_neighbors": [1, 5, 15, 31, 51, 101],
        "clf__weights": ["uniform", "distance"],
        "clf__p": [1, 2],
    },
}


def tune(name, X, y, cv):
    gs = GridSearchCV(
        build_classifier(name),
        GRIDS[name],
        scoring={"f1_macro": "f1_macro", "roc_auc": "roc_auc", "accuracy": "accuracy"},
        refit="f1_macro",
        cv=cv,
        n_jobs=N_JOBS,
        return_train_score=True,
    )
    t0 = time.perf_counter()
    gs.fit(X, y)
    el = time.perf_counter() - t0
    res = pd.DataFrame(gs.cv_results_)
    keep = [c for c in res.columns if c.startswith("param_")] + [
        "mean_test_f1_macro",
        "std_test_f1_macro",
        "mean_train_f1_macro",
        "mean_test_roc_auc",
        "mean_test_accuracy",
        "mean_fit_time",
        "rank_test_f1_macro",
    ]
    res = res[keep].sort_values("rank_test_f1_macro")
    res.columns = [c.replace("param_", "").replace("clf__", "").replace("prep__num__kbins__", "") for c in res.columns]
    return gs, res, el


def heatmap(res, row, col, title, name):
    piv = res.pivot_table(index=row, columns=col, values="mean_test_f1_macro", aggfunc="max")
    fig, ax = plt.subplots(figsize=(1.2 + 0.9 * piv.shape[1], 0.9 + 0.42 * piv.shape[0]))
    im = ax.imshow(piv.to_numpy(), cmap="viridis", aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([str(c) for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([str(i) for i in piv.index])
    ax.set_xlabel(col)
    ax.set_ylabel(row)
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.to_numpy()[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.5, color="white" if v < np.nanmean(piv.to_numpy()) else "black")
    fig.colorbar(im, ax=ax, label="CV macro-F1")
    ax.set_title(title, fontsize=9)
    save_fig(fig, name)


def main() -> None:
    S = get_adult_splits()
    Xtr, ytr, Xva, yva = S["X_train"], S["y_train"], S["X_val"], S["y_val"]
    cv = cv_splitter()

    # ------------------------------------------------------------------ (a,b) tuning
    best, cvres, summary = {}, {}, []
    for name in ["logreg", "nb", "gnb", "knn"]:
        log(f"Q2 tuning {name}")
        gs, res, el = tune(name, Xtr, ytr, cv)
        best[name] = json_params(gs.best_params_)
        cvres[name] = res
        res.to_csv(TAB_DIR / f"q2_cv_{name}.csv", index=False)
        top = res.head(5).copy()
        save_table(
            top.drop(columns=["rank_test_f1_macro"]),
            f"q2_cv_top_{name}",
            f"{MODEL_LABELS[name]}: five best configurations of the grid ({len(res)} configurations, 5-fold stratified CV on the training partition).",
            float_format="%.4f",
        )
        summary.append(
            {
                "model": MODEL_LABELS[name],
                "grid size": len(res),
                "best params": ", ".join(f"{k.split('__')[-1]}={v}" for k, v in best[name].items()),
                "CV macro-F1": res.iloc[0]["mean_test_f1_macro"],
                "CV std": res.iloc[0]["std_test_f1_macro"],
                "CV ROC-AUC": res.iloc[0]["mean_test_roc_auc"],
                "search time (s)": el,
            }
        )
    # dummy baseline CV
    d = cross_validate(build_classifier("dummy"), Xtr, ytr, cv=cv, scoring=["f1_macro", "roc_auc"])
    summary.insert(0, {"model": MODEL_LABELS["dummy"], "grid size": 1, "best params": "strategy=most_frequent", "CV macro-F1": d["test_f1_macro"].mean(), "CV std": d["test_f1_macro"].std(), "CV ROC-AUC": d["test_roc_auc"].mean(), "search time (s)": 0.0})
    best["dummy"] = {}
    save_table(pd.DataFrame(summary), "q2_tuning_summary", "Hyper-parameter search summary (selection metric: mean 5-fold CV macro-F1 on the training partition).", float_format="%.4f", col_format="lrp{5.2cm}rrrr")
    save_json(best, "q2_best_params")

    heatmap(cvres["logreg"], "C", "class_weight", "Logistic Regression: CV macro-F1", "q2_heat_logreg")
    heatmap(cvres["nb"], "alpha", "n_bins", "Categorical NB: CV macro-F1 (smoothing x #bins)", "q2_heat_nb")
    heatmap(cvres["knn"], "n_neighbors", "weights", "k-NN: CV macro-F1 (best over p)", "q2_heat_knn")
    # k-NN p comparison
    heatmap(cvres["knn"], "n_neighbors", "p", "k-NN: CV macro-F1 (best over weights)", "q2_heat_knn_p")

    # representation comparison for Naive Bayes
    by_model = {r["model"]: r for r in summary}
    rep = pd.DataFrame(
        [
            {"NB variant / representation": desc, "best params": by_model[MODEL_LABELS[k]]["best params"], "CV macro-F1": by_model[MODEL_LABELS[k]]["CV macro-F1"], "CV ROC-AUC": by_model[MODEL_LABELS[k]]["CV ROC-AUC"]}
            for k, desc in [
                ("nb", "CategoricalNB on quantile-binned numerics + ordinal categories"),
                ("gnb", "GaussianNB on standardised numerics + one-hot categories"),
            ]
        ]
    )
    save_table(rep, "q2_nb_representation", "Naive Bayes: effect of the feature representation (controlled comparison, same CV folds).", float_format="%.4f", col_format="p{6.5cm}p{4cm}rr")

    # ------------------------------------------------------------------ (c) validation metrics
    log("Q2 validation evaluation")
    finals = ["dummy", "logreg", "nb", "knn"]
    models, preds, scores, rows, per_class = {}, {}, {}, [], []
    for name in finals:
        m = build_classifier(name, best[name]).fit(Xtr, ytr)
        models[name] = m
        preds[name] = m.predict(Xva)
        scores[name] = positive_scores(m, Xva)
        met = clf_metrics(yva, preds[name], scores[name])
        rows.append({"model": MODEL_LABELS[name], **{k: met[k] for k in ["accuracy", "macro_f1", "balanced_accuracy", "roc_auc", "pr_auc"]}})
        for c in CLASS_NAMES:
            per_class.append({"model": MODEL_LABELS[name], "class": c, "precision": met[f"precision[{c}]"], "recall": met[f"recall[{c}]"], "F1": met[f"f1[{c}]"], "support": int((yva == CLASS_NAMES.index(c)).sum())})
    val_tab = pd.DataFrame(rows).rename(columns={"macro_f1": "macro-F1", "balanced_accuracy": "balanced acc.", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC (AP)"})
    save_table(val_tab, "q2_val_metrics", "Validation metrics of the tuned classifiers (fitted on the training partition). PR-AUC baseline (prevalence) = %.3f." % yva.mean(), float_format="%.4f")
    save_table(pd.DataFrame(per_class), "q2_val_per_class", "Per-class precision, recall and F1 on the validation partition.", float_format="%.4f")

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.3))
    for ax, name in zip(axes, finals):
        ConfusionMatrixDisplay(confusion_matrix(yva, preds[name]), display_labels=CLASS_NAMES).plot(ax=ax, colorbar=False, values_format="d")
        ax.set_title(MODEL_LABELS[name], fontsize=9)
        ax.grid(False)
    fig.tight_layout()
    save_fig(fig, "q2_confusion_matrices")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name in finals[1:]:
        RocCurveDisplay.from_predictions(yva, scores[name], name=MODEL_LABELS[name], ax=axes[0])
        PrecisionRecallDisplay.from_predictions(yva, scores[name], name=MODEL_LABELS[name], ax=axes[1])
    axes[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[1].axhline(yva.mean(), color="k", ls=":", lw=0.8, label="prevalence")
    axes[0].set_title("ROC (validation)")
    axes[1].set_title("Precision-Recall (validation)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "q2_roc_pr")

    # ------------------------------------------------------------------ (d) class imbalance
    log("Q2 imbalance study")
    C_best = best["logreg"]["clf__C"]
    rng = np.random.default_rng(SEED)

    def oversample(X, y):
        pos = np.where(y == 1)[0]
        neg = np.where(y == 0)[0]
        extra = rng.choice(pos, len(neg) - len(pos), replace=True)
        idx = np.concatenate([neg, pos, extra])
        return X.iloc[idx].reset_index(drop=True), y[idx]

    X_os, y_os = oversample(Xtr, ytr)  # training rows only; validation untouched

    # threshold chosen on out-of-fold training predictions (no validation labels used)
    lr_plain = build_classifier("logreg", {"clf__C": C_best, "clf__class_weight": None})
    oof = cross_val_predict(lr_plain, Xtr, ytr, cv=cv, method="predict_proba", n_jobs=N_JOBS)[:, 1]
    ths = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(ytr, (oof >= t).astype(int), average="macro") for t in ths]
    t_star = float(ths[int(np.argmax(f1s))])

    interventions = []

    def record(model_label, intervention, y_pred, y_score):
        cm = confusion_matrix(yva, y_pred)
        tn, fp, fn, tp = cm.ravel()
        met = clf_metrics(yva, y_pred, y_score)
        interventions.append(
            {
                "model": model_label,
                "intervention": intervention,
                "accuracy": met["accuracy"],
                "macro-F1": met["macro_f1"],
                "recall <=50K": met["recall[<=50K]"],
                "recall >50K": met["recall[>50K]"],
                "precision >50K": met["precision[>50K]"],
                "FN": int(fn),
                "FP": int(fp),
            }
        )

    record("Dummy", "none (majority class)", preds["dummy"], None)
    for cw, lab in [(None, "none"), ("balanced", "class_weight='balanced'")]:
        m = build_classifier("logreg", {"clf__C": C_best, "clf__class_weight": cw}).fit(Xtr, ytr)
        record("Logistic Regression", lab, m.predict(Xva), positive_scores(m, Xva))
    m = build_classifier("logreg", {"clf__C": C_best, "clf__class_weight": None}).fit(X_os, y_os)
    record("Logistic Regression", "random oversampling (train only)", m.predict(Xva), positive_scores(m, Xva))
    lr_plain.fit(Xtr, ytr)
    s = positive_scores(lr_plain, Xva)
    record("Logistic Regression", f"threshold moved to {t_star:.2f} (chosen on train OOF)", (s >= t_star).astype(int), s)

    knn_p = dict(best["knn"])
    m = build_classifier("knn", knn_p).fit(Xtr, ytr)
    record("k-NN", "none", m.predict(Xva), positive_scores(m, Xva))
    m = build_classifier("knn", knn_p).fit(X_os, y_os)
    record("k-NN", "random oversampling (train only)", m.predict(Xva), positive_scores(m, Xva))

    nb_p = dict(best["nb"])
    m = build_classifier("nb", nb_p).fit(Xtr, ytr)
    record("Categorical NB", "none (empirical prior)", m.predict(Xva), positive_scores(m, Xva))
    m = build_classifier("nb", {**nb_p, "clf__fit_prior": False}).fit(Xtr, ytr)
    record("Categorical NB", "uniform class prior", m.predict(Xva), positive_scores(m, Xva))

    save_table(
        pd.DataFrame(interventions),
        "q2_imbalance",
        "Class-imbalance interventions evaluated on the validation partition (%d rows, %d positives). Resampling and threshold choice use training data only." % (len(yva), int(yva.sum())),
        float_format="%.4f",
        col_format="lp{4.4cm}rrrrrrr",
    )
    fig, ax = plt.subplots(figsize=(5, 3.3))
    ax.plot(ths, f1s)
    ax.axvline(t_star, color="r", ls="--", label=f"t* = {t_star:.2f}")
    ax.axvline(0.5, color="grey", ls=":", label="default 0.5")
    ax.set_xlabel("decision threshold on P(>50K)")
    ax.set_ylabel("macro-F1 (train OOF)")
    ax.set_title("Logistic Regression: threshold selection on out-of-fold predictions", fontsize=9)
    ax.legend()
    save_fig(fig, "q2_threshold")

    # ------------------------------------------------------------------ (e) error analysis
    log("Q2 error analysis")
    # finalized candidate = best Q2 model by CV macro-F1 (excluding the GaussianNB representation variant)
    cand = max(["logreg", "nb", "knn"], key=lambda n: cvres[n].iloc[0]["mean_test_f1_macro"])
    p = scores[cand]
    yhat = preds[cand]
    err = Xva.copy()
    err["true"] = np.array(CLASS_NAMES)[yva]
    err["pred"] = np.array(CLASS_NAMES)[yhat]
    err["P(>50K)"] = p
    err["error"] = np.where(yhat == yva, "correct", np.where(yva == 1, "FN", "FP"))
    fn = err[err.error == "FN"].sort_values("P(>50K)").head(8)
    fp = err[err.error == "FP"].sort_values("P(>50K)", ascending=False).head(8)
    border = err[(err.error != "correct")].assign(d=lambda d: (d["P(>50K)"] - 0.5).abs()).sort_values("d").head(4).drop(columns="d")
    sample = pd.concat([fn, fp, border])
    sample.insert(0, "val_row", sample.index)
    cols = ["val_row", "error", "P(>50K)", "age", "education_num", "occupation", "marital_status", "relationship", "sex", "hours_per_week", "capital_gain", "capital_loss", "workclass"]
    save_table(
        sample[cols],
        "q2_error_examples",
        f"Twenty misclassified validation examples of the finalized candidate ({MODEL_LABELS[cand]}): 8 most confident false negatives, 8 most confident false positives and 4 borderline errors.",
        float_format="%.3f",
        col_format="r" * 3 + "r" * 2 + "p{2.2cm}p{2.2cm}lllrrrl",
    )
    err.to_csv(TAB_DIR / "q2_val_predictions_all.csv")

    # segment-level error rates
    seg = err.copy()
    seg["age band"] = pd.cut(seg["age"], [16, 25, 35, 45, 55, 65, 91], right=False).astype(str)
    seg["education band"] = pd.cut(seg["education_num"], [0, 8, 9, 10, 12, 13, 17], labels=["<HS", "HS-grad", "Some-college", "Assoc", "Bachelors", "Masters+"]).astype(str)
    seg["hours band"] = pd.cut(seg["hours_per_week"], [0, 35, 41, 51, 100], labels=["<35", "35-40", "41-50", ">50"], right=False).astype(str)
    seg["capital_gain>0"] = (seg["capital_gain"] > 0).map({True: "yes", False: "no"})
    seg["y"] = yva
    seg["wrong"] = (seg.error != "correct").astype(int)
    seg["is_fn"] = (seg.error == "FN").astype(int)
    seg["is_fp"] = (seg.error == "FP").astype(int)
    srows = []
    for col in ["relationship", "education band", "age band", "hours band", "capital_gain>0", "sex", "occupation"]:
        g = seg.groupby(col, observed=True).agg(n=("wrong", "size"), pos_rate=("y", "mean"), error_rate=("wrong", "mean"), fn=("is_fn", "sum"), fp=("is_fp", "sum"))
        g = g[g.n >= 50]
        for lvl, r in g.iterrows():
            srows.append({"feature": col, "level": lvl, "n": int(r.n), ">50K rate": r.pos_rate, "error rate": r.error_rate, "FN": int(r.fn), "FP": int(r.fp)})
    segdf = pd.DataFrame(srows)
    segdf.to_csv(TAB_DIR / "q2_error_segments_full.csv", index=False)
    show = segdf[segdf.feature != "occupation"]
    save_table(show, "q2_error_segments", f"Validation error rate of {MODEL_LABELS[cand]} by segment (levels with at least 50 rows). Overall error rate = {seg.wrong.mean():.3f}.", float_format="%.3f")
    occ = segdf[segdf.feature == "occupation"].sort_values("error rate", ascending=False)
    save_table(occ.drop(columns="feature"), "q2_error_occupation", f"Validation error rate of {MODEL_LABELS[cand]} by occupation.", float_format="%.3f")

    # profile contrast: FN vs TP and FP vs TN
    prof = []
    for grp, mask in [("TP", (seg.error == "correct") & (seg.y == 1)), ("FN", seg.error == "FN"), ("TN", (seg.error == "correct") & (seg.y == 0)), ("FP", seg.error == "FP")]:
        sub = seg[mask]
        prof.append(
            {
                "group": grp,
                "n": int(mask.sum()),
                "mean age": sub.age.mean(),
                "mean education_num": sub.education_num.mean(),
                "mean hours": sub.hours_per_week.mean(),
                "% capital_gain>0": 100 * (sub.capital_gain > 0).mean(),
                "% Husband/Wife": 100 * sub.relationship.isin(["Husband", "Wife"]).mean(),
                "% female": 100 * (sub.sex == "Female").mean(),
                "mean P(>50K)": sub["P(>50K)"].mean(),
            }
        )
    save_table(pd.DataFrame(prof), "q2_error_profiles", "Feature profile of correct vs. misclassified validation rows (FN = true >50K predicted <=50K).", float_format="%.2f")

    # irreducible-ambiguity proxy: identical feature vectors with conflicting training labels
    key = lambda X: X.astype(object).fillna("Missing").astype(str).agg("|".join, axis=1)  # noqa: E731
    ktr = key(Xtr)
    lab = pd.DataFrame({"k": ktr, "y": ytr}).groupby("k")["y"].agg(["mean", "size"])
    kva = key(Xva)
    wrong_mask = (seg.error != "correct").to_numpy()
    twin = kva.isin(lab.index).to_numpy()
    # "mixed labels": positive rate of the identical training rows between 1% and 99%
    mixed = kva.map(lab["mean"]).between(0.01, 0.99).to_numpy()
    amb = {
        "candidate": MODEL_LABELS[cand],
        "val_errors": int(wrong_mask.sum()),
        "errors_with_identical_train_twin": int((wrong_mask & twin).sum()),
        "errors_whose_train_twins_have_mixed_labels": int((wrong_mask & mixed).sum()),
        "threshold_t_star": t_star,
    }
    save_json(amb, "q2_error_facts")

    # score histograms by class (where errors live)
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    ax.hist(p[yva == 0], bins=50, alpha=0.6, label="true <=50K", density=True)
    ax.hist(p[yva == 1], bins=50, alpha=0.6, label="true >50K", density=True)
    ax.axvline(0.5, color="k", ls=":")
    ax.set_xlabel(f"{MODEL_LABELS[cand]}: P(>50K)")
    ax.set_ylabel("density")
    ax.legend()
    ax.set_title("Validation score distribution by true class", fontsize=9)
    save_fig(fig, "q2_score_hist")
    save_json({"error_analysis_candidate": cand, "best_non_tree_by_cv": cand}, "q2_candidate")
    log("Q2 done")


if __name__ == "__main__":
    main()
