"""Question 4 - Decision trees, bagging and boosting (Adult).

Same protocol as Q2: tuning with the same 5 stratified CV folds on the training
partition (macro-F1); validation partition for train/validation behaviour, timing
and permutation importance. The test partition is not loaded.

Efficiency: for Random Forest and the boosting models, every value of
``n_estimators`` is evaluated from one fitted ensemble (sub-forests of the first n
trees / staged predictions), which is mathematically identical to refitting.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, plot_tree  # noqa: E402

from common import (  # noqa: E402
    ADULT_CAT,
    ADULT_FEATURES,
    ADULT_NUM,
    MODEL_LABELS,
    N_JOBS,
    SEED,
    TAB_DIR,
    build_classifier,
    clf_metrics,
    cv_splitter,
    get_adult_splits,
    json_params,
    load_adult_raw,
    load_json,
    log,
    make_tree_preprocessor,
    save_fig,
    save_json,
    save_table,
)

RF_N = [25, 50, 100, 200, 300]
RF_DEPTH = [8, 16, None]
RF_MF = ["sqrt", 0.5, 1.0]
STAGES = list(range(10, 801, 10))
ADA_LR = [0.05, 0.2, 0.5, 1.0, 1.5]
ADA_DEPTH = [1, 2, 3]
GB_LR = [0.03, 0.1, 0.3, 1.0]


def mf1(y, p):
    return f1_score(y, (p >= 0.5).astype(int), average="macro")


# ------------------------------------------------------------------ helpers for CV loops
def _rf_task(Xtr, ytr, tr, va, depth, mf):
    prep = make_tree_preprocessor().fit(Xtr.iloc[tr])
    A, B = prep.transform(Xtr.iloc[tr]), prep.transform(Xtr.iloc[va])
    rf = RandomForestClassifier(n_estimators=max(RF_N), max_depth=depth, max_features=mf, random_state=SEED, n_jobs=1).fit(A, ytr[tr])
    out = []
    pa = np.array([t.predict_proba(A)[:, 1] for t in rf.estimators_])
    pb = np.array([t.predict_proba(B)[:, 1] for t in rf.estimators_])
    for n in RF_N:
        out.append({"max_depth": str(depth), "max_features": str(mf), "n_estimators": n, "train_f1": mf1(ytr[tr], pa[:n].mean(0)), "val_f1": mf1(ytr[va], pb[:n].mean(0)), "val_auc": roc_auc_score(ytr[va], pb[:n].mean(0))})
    return out


def _boost_task(Xtr, ytr, tr, va, kind, lr, depth):
    prep = make_tree_preprocessor().fit(Xtr.iloc[tr])
    A, B = prep.transform(Xtr.iloc[tr]), prep.transform(Xtr.iloc[va])
    if kind == "ada":
        m = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=depth, random_state=SEED), n_estimators=max(STAGES), learning_rate=lr, random_state=SEED)
    else:
        m = GradientBoostingClassifier(n_estimators=max(STAGES), learning_rate=lr, max_depth=depth, random_state=SEED)
    m.fit(A, ytr[tr])
    out = []
    tr_st = list(m.staged_predict_proba(A))
    va_st = list(m.staged_predict_proba(B))
    for n in STAGES:
        if n - 1 < len(va_st):
            out.append({"kind": kind, "learning_rate": lr, "max_depth": depth, "n_estimators": n, "train_f1": mf1(ytr[tr], tr_st[n - 1][:, 1]), "val_f1": mf1(ytr[va], va_st[n - 1][:, 1])})
    return out


def leaf_rules(tree, feature_names):
    """Return {leaf_id: rule string} for a fitted sklearn tree."""
    t = tree.tree_
    rules = {}

    def rec(node, conds):
        if t.children_left[node] == -1:
            rules[node] = conds
            return
        f, thr = feature_names[t.feature[node]], t.threshold[node]
        if f.startswith(tuple(c + "_" for c in ADULT_CAT)):  # one-hot indicator
            rec(t.children_left[node], conds + [f"NOT {f}"])
            rec(t.children_right[node], conds + [f"{f}"])
        else:
            rec(t.children_left[node], conds + [f"{f} <= {thr:.1f}"])
            rec(t.children_right[node], conds + [f"{f} > {thr:.1f}"])

    rec(0, [])
    return rules


def main() -> None:
    S = get_adult_splits()
    Xtr, ytr, Xva, yva = S["X_train"], S["y_train"], S["X_val"], S["y_val"]
    cv = cv_splitter()
    folds = list(cv.split(Xtr, ytr))
    best = {}

    # ================================================================== (b) Decision tree
    log("Q4(b) decision tree grid")
    dt_grid = {
        "clf__criterion": ["gini", "entropy"],  # sklearn's 'log_loss' is the same criterion as 'entropy'
        "clf__max_depth": [3, 5, 8, 12, 16, None],
        "clf__min_samples_leaf": [1, 5, 20, 50],
        "clf__ccp_alpha": [0.0, 1e-4, 5e-4, 1e-3],
    }
    gs = GridSearchCV(build_classifier("dt"), dt_grid, scoring="f1_macro", cv=cv, n_jobs=N_JOBS, return_train_score=True).fit(Xtr, ytr)
    best["dt"] = json_params(gs.best_params_)
    r = pd.DataFrame(gs.cv_results_)
    r = r[[c for c in r.columns if c.startswith("param_")] + ["mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]]
    r.columns = [c.replace("param_clf__", "") for c in r.columns]
    r.to_csv(TAB_DIR / "q4_cv_dt.csv", index=False)
    crit = r.loc[r.groupby("criterion")["mean_test_score"].idxmax()].rename(columns={"mean_train_score": "CV train macro-F1", "mean_test_score": "CV macro-F1", "std_test_score": "CV std"}).drop(columns="rank_test_score")
    save_table(crit, "q4_dt_criterion", "Decision tree: best configuration per split criterion (grid of %d configurations, 5-fold CV). sklearn's \\texttt{log\\_loss} criterion is identical to \\texttt{entropy}." % len(r), float_format="%.4f")
    save_table(r.sort_values("rank_test_score").head(8).drop(columns="rank_test_score").rename(columns={"mean_train_score": "CV train", "mean_test_score": "CV macro-F1", "std_test_score": "CV std"}), "q4_dt_top", "Decision tree: top-8 configurations.", float_format="%.4f")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for crit_name, mk in [("gini", "o"), ("entropy", "s")]:
        d = r[(r.criterion == crit_name) & (r.min_samples_leaf == 1) & (r.ccp_alpha == 0.0)].copy()
        d["depth"] = d.max_depth.map(lambda v: 30 if v is None or (isinstance(v, float) and np.isnan(v)) else v)
        d = d.sort_values("depth")
        axes[0].plot(d.depth, d.mean_train_score, mk + "--", label=f"{crit_name} train")
        axes[0].plot(d.depth, d.mean_test_score, mk + "-", label=f"{crit_name} CV")
    axes[0].set_xlabel("max_depth (30 = unlimited)")
    axes[0].set_ylabel("macro-F1")
    axes[0].set_title("Tree depth (min_samples_leaf=1, no pruning)")
    axes[0].legend(fontsize=8)
    d = r[(r.criterion == best["dt"]["clf__criterion"]) & (r.max_depth.isna())]
    piv = d.pivot_table(index="min_samples_leaf", columns="ccp_alpha", values="mean_test_score")
    im = axes[1].imshow(piv.to_numpy(), cmap="viridis", aspect="auto")
    axes[1].set_xticks(range(piv.shape[1]))
    axes[1].set_xticklabels(piv.columns)
    axes[1].set_yticks(range(piv.shape[0]))
    axes[1].set_yticklabels(piv.index)
    axes[1].set_xlabel("ccp_alpha")
    axes[1].set_ylabel("min_samples_leaf")
    axes[1].grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            axes[1].text(j, i, f"{piv.iloc[i, j]:.3f}", ha="center", va="center", fontsize=8, color="w")
    fig.colorbar(im, ax=axes[1])
    axes[1].set_title(f"Unlimited depth, {best['dt']['clf__criterion']}: leaf size x pruning (CV macro-F1)", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "q4_dt_complexity")

    # small interpretable tree (one-hot indicators, raw numeric units)
    log("Q4(b) small tree")
    interp_prep = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), ADULT_NUM),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")), ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False))]), ADULT_CAT),
        ],
        verbose_feature_names_out=False,
    )
    small = Pipeline([("prep", interp_prep), ("clf", DecisionTreeClassifier(max_depth=3, criterion=best["dt"]["clf__criterion"], random_state=SEED))]).fit(Xtr, ytr)
    fn = list(small.named_steps["prep"].get_feature_names_out())
    fig, ax = plt.subplots(figsize=(16, 6.5))
    plot_tree(small.named_steps["clf"], feature_names=fn, class_names=["<=50K", ">50K"], filled=True, rounded=True, fontsize=8, impurity=True, proportion=False, ax=ax)
    ax.set_title("Depth-3 decision tree (fitted on the training partition)")
    save_fig(fig, "q4_small_tree")
    tree = small.named_steps["clf"]
    rules = leaf_rules(tree, fn)
    leaf_tr = tree.apply(small.named_steps["prep"].transform(Xtr))
    leaf_va = tree.apply(small.named_steps["prep"].transform(Xva))
    prow = []
    for leaf, conds in rules.items():
        mtr, mva = leaf_tr == leaf, leaf_va == leaf
        prow.append({"leaf": int(leaf), "decision path": " AND ".join(conds), "train n": int(mtr.sum()), "train P(>50K)": ytr[mtr].mean(), "val n": int(mva.sum()), "val P(>50K)": yva[mva].mean() if mva.any() else np.nan, "prediction": ">50K" if ytr[mtr].mean() >= 0.5 else "<=50K"})
    save_table(pd.DataFrame(prow).sort_values("train n", ascending=False), "q4_tree_paths", "All decision paths of the depth-3 tree with their training and validation support and positive rate.", float_format="%.3f", col_format="rp{7.5cm}rrrrl")
    small_val = clf_metrics(yva, small.predict(Xva), small.predict_proba(Xva)[:, 1])
    save_json({"small_tree_val_macro_f1": small_val["macro_f1"], "small_tree_val_acc": small_val["accuracy"]}, "q4_small_tree")

    # ================================================================== (c) Random forest
    log("Q4(c) random forest grid (sub-forest evaluation)")
    tasks = [(d, m, k) for d in RF_DEPTH for m in RF_MF for k in range(len(folds))]
    res = Parallel(n_jobs=N_JOBS)(delayed(_rf_task)(Xtr, ytr, folds[k][0], folds[k][1], d, m) for d, m, k in tasks)
    rf_cv = pd.DataFrame([row for chunk in res for row in chunk])
    rf_agg = rf_cv.groupby(["max_depth", "max_features", "n_estimators"]).agg(train_f1=("train_f1", "mean"), cv_f1=("val_f1", "mean"), cv_std=("val_f1", "std"), cv_auc=("val_auc", "mean")).reset_index()
    rf_agg.to_csv(TAB_DIR / "q4_cv_rf.csv", index=False)
    b = rf_agg.loc[rf_agg.cv_f1.idxmax()]
    conv = lambda v: None if v == "None" else (int(v) if v.isdigit() else (v if v == "sqrt" else float(v)))  # noqa: E731
    best["rf"] = {"clf__n_estimators": int(b.n_estimators), "clf__max_depth": conv(b.max_depth), "clf__max_features": conv(b.max_features)}
    show = rf_agg[rf_agg.n_estimators.isin([50, 300])].sort_values("cv_f1", ascending=False).rename(columns={"train_f1": "CV-train macro-F1", "cv_f1": "CV macro-F1", "cv_std": "CV std", "cv_auc": "CV AUC"})
    save_table(show, "q4_rf_grid", "Random forest grid (5-fold CV); 50 and 300 trees shown, all 45 configurations in \\texttt{q4\\_cv\\_rf.csv}.", float_format="%.4f")

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for mf, mk in zip(RF_MF, "osd"):
        for depth, ls in zip(["None"], ["-"]):
            d = rf_agg[(rf_agg.max_features == str(mf)) & (rf_agg.max_depth == depth)]
            axes[0].plot(d.n_estimators, d.cv_f1, mk + ls, label=f"max_features={mf}")
    axes[0].set_xlabel("n_estimators")
    axes[0].set_ylabel("CV macro-F1")
    axes[0].set_title("RF: number of trees (max_depth=None)")
    axes[0].legend(fontsize=8)
    for mf, mk in zip(RF_MF, "osd"):
        d = rf_agg[(rf_agg.max_features == str(mf)) & (rf_agg.n_estimators == 300)].copy()
        d["dnum"] = d.max_depth.map(lambda v: 40 if v == "None" else int(v))
        d = d.sort_values("dnum")
        l = axes[1].plot(d.dnum, d.cv_f1, mk + "-", label=f"CV, mf={mf}")
        axes[1].plot(d.dnum, d.train_f1, mk + "--", color=l[0].get_color(), alpha=0.6, label=f"train, mf={mf}")
    axes[1].set_xticks([8, 16, 40])
    axes[1].set_xticklabels(["8", "16", "None"])
    axes[1].set_xlabel("max_depth")
    axes[1].set_ylabel("macro-F1")
    axes[1].set_title("RF: train vs CV by depth (300 trees)")
    axes[1].legend(fontsize=6.5, ncol=2)

    # tree-correlation study on validation data
    log("Q4(c) tree correlation study")
    prep = make_tree_preprocessor().fit(Xtr)
    A, B = prep.transform(Xtr), prep.transform(Xva)
    corr_rows = []
    for mf, nfeat in [(1, 1), (2, 2), ("sqrt", 3), (6, 6), (1.0, 12)]:
        rf = RandomForestClassifier(n_estimators=200, max_features=mf, random_state=SEED, n_jobs=N_JOBS).fit(A, ytr)
        P = np.array([t.predict_proba(B)[:, 1] for t in rf.estimators_])
        C = np.corrcoef(P)
        iu = np.triu_indices_from(C, 1)
        ind_f1 = np.mean([mf1(yva, p) for p in P[:50]])
        ind_auc = np.mean([roc_auc_score(yva, p) for p in P[:50]])
        ens = P.mean(0)
        corr_rows.append({"max_features": f"{mf} ({nfeat} of 12)", "mean pairwise tree corr.": C[iu].mean(), "mean single-tree macro-F1": ind_f1, "mean single-tree AUC": ind_auc, "ensemble macro-F1": mf1(yva, ens), "ensemble AUC": roc_auc_score(yva, ens), "mean across-tree variance": P.var(0).mean(), "train macro-F1": mf1(ytr, rf.predict_proba(A)[:, 1])})
    corr_df = pd.DataFrame(corr_rows)
    save_table(corr_df, "q4_rf_correlation", "Effect of random feature sub-sampling (unlimited depth, 200 trees) on the correlation between trees' validation predictions, single-tree vs. ensemble quality and prediction variance. max\\_features = 12 of 12 is pure bagging.", float_format="%.4f")
    axes[2].plot(corr_df["mean pairwise tree corr."], corr_df["ensemble macro-F1"], "o-")
    for _, rr in corr_df.iterrows():
        axes[2].annotate(rr["max_features"].split(" ")[0], (rr["mean pairwise tree corr."], rr["ensemble macro-F1"]), fontsize=8, xytext=(3, 3), textcoords="offset points")
    axes[2].set_xlabel("mean pairwise correlation of tree predictions")
    axes[2].set_ylabel("ensemble val macro-F1")
    axes[2].set_title("RF: tree correlation vs ensemble quality")
    fig.tight_layout()
    save_fig(fig, "q4_rf")

    # ================================================================== (d) Boosting
    log("Q4(d) boosting grids (staged evaluation)")
    tasks = [("ada", lr, d, k) for lr in ADA_LR for d in ADA_DEPTH for k in range(len(folds))] + [("gb", lr, 3, k) for lr in GB_LR for k in range(len(folds))]
    res = Parallel(n_jobs=N_JOBS)(delayed(_boost_task)(Xtr, ytr, folds[k][0], folds[k][1], kind, lr, d) for kind, lr, d, k in tasks)
    bcv = pd.DataFrame([row for chunk in res for row in chunk])
    bagg = bcv.groupby(["kind", "learning_rate", "max_depth", "n_estimators"]).agg(train_f1=("train_f1", "mean"), cv_f1=("val_f1", "mean"), cv_std=("val_f1", "std")).reset_index()
    bagg.to_csv(TAB_DIR / "q4_cv_boosting.csv", index=False)
    for kind in ["ada", "gb"]:
        d = bagg[bagg.kind == kind]
        bb = d.loc[d.cv_f1.idxmax()]
        if kind == "ada":
            best["ada"] = {"clf__n_estimators": int(bb.n_estimators), "clf__learning_rate": float(bb.learning_rate), "clf__estimator__max_depth": int(bb.max_depth)}
        else:
            best["gb"] = {"clf__n_estimators": int(bb.n_estimators), "clf__learning_rate": float(bb.learning_rate), "clf__max_depth": int(bb.max_depth)}
    btab = bagg.loc[bagg.groupby(["kind", "learning_rate", "max_depth"]).cv_f1.idxmax()].copy()
    btab["kind"] = btab.kind.map({"ada": "AdaBoost", "gb": "Gradient Boosting"})
    btab = btab.rename(columns={"kind": "model", "max_depth": "base depth", "n_estimators": "best n_estimators", "train_f1": "CV-train macro-F1", "cv_f1": "CV macro-F1", "cv_std": "CV std"})
    save_table(btab, "q4_boosting_grid", "Boosting: best number of estimators (searched 10 to 800 in steps of 10) for each learning rate / base-learner depth (5-fold CV).", float_format="%.4f")

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for lr in ADA_LR:
        d = bagg[(bagg.kind == "ada") & (bagg.learning_rate == lr) & (bagg.max_depth == best["ada"]["clf__estimator__max_depth"])]
        axes[0].plot(d.n_estimators, d.cv_f1, label=f"lr={lr}")
    axes[0].set_title(f"AdaBoost (depth-{best['ada']['clf__estimator__max_depth']} base): CV macro-F1")
    for lr in GB_LR:
        d = bagg[(bagg.kind == "gb") & (bagg.learning_rate == lr)]
        l = axes[1].plot(d.n_estimators, d.cv_f1, label=f"lr={lr} CV")
        axes[1].plot(d.n_estimators, d.train_f1, "--", color=l[0].get_color(), alpha=0.5)
    axes[1].set_title("Gradient Boosting (depth 3): CV (solid) / train (dashed)")
    for ax in axes[:2]:
        ax.set_xlabel("n_estimators")
        ax.set_ylabel("macro-F1")
        ax.legend(fontsize=7)
    # train vs validation curve of the selected boosting configurations, staged on validation
    for kind, ls in [("ada", "-"), ("gb", "--")]:
        m = build_classifier(kind, {**best[kind], "clf__n_estimators": max(STAGES)}).fit(Xtr, ytr)
        Zt, Zv = m.named_steps["prep"].transform(Xtr), m.named_steps["prep"].transform(Xva)
        tr_c = [mf1(ytr, p[:, 1]) for p in m.named_steps["clf"].staged_predict_proba(Zt)]
        va_c = [mf1(yva, p[:, 1]) for p in m.named_steps["clf"].staged_predict_proba(Zv)]
        n = np.arange(1, len(va_c) + 1)
        axes[2].plot(n, tr_c, ls, color="#4C72B0", label=f"{MODEL_LABELS[kind]} train")
        axes[2].plot(n, va_c, ls, color="#DD8452", label=f"{MODEL_LABELS[kind]} validation")
    axes[2].set_xlabel("n_estimators")
    axes[2].set_ylabel("macro-F1")
    axes[2].set_title("Selected learning rates: train vs validation")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, "q4_boosting")
    save_json(best, "q4_best_params")

    # ================================================================== (a,e) comparison
    log("Q4(e) comparison and timing")
    q2_best = load_json("q2_best_params")
    ref = load_json("q2_candidate")["best_non_tree_by_cv"]
    names = ["dt", "rf", "ada", "gb", ref]
    params = {**best, ref: q2_best[ref]}
    rows, fitted = [], {}
    for name in names:
        fit_t, inf_t = [], []
        reps = 3 if name not in ("gb",) else 2
        for _ in range(reps):
            m = build_classifier(name, params[name])
            t0 = time.perf_counter()
            m.fit(Xtr, ytr)
            fit_t.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            p = m.predict_proba(Xva)[:, 1]
            inf_t.append(time.perf_counter() - t0)
        fitted[name] = m
        met_tr = clf_metrics(ytr, m.predict(Xtr))
        met = clf_metrics(yva, (p >= 0.5).astype(int), p)
        rows.append({"model": MODEL_LABELS[name] + (" (Q2 reference)" if name == ref else ""), "train macro-F1": met_tr["macro_f1"], "val macro-F1": met["macro_f1"], "val accuracy": met["accuracy"], "val ROC-AUC": met["roc_auc"], "train time (s)": float(np.median(fit_t)), "inference (ms / 1k rows)": 1000 * float(np.median(inf_t)) / (len(Xva) / 1000)})
    cmp = pd.DataFrame(rows)
    save_table(cmp, "q4_comparison", "Tree models vs. the strongest non-tree classifier of Q2 (by CV macro-F1). Fitted on the training partition, evaluated on validation. Times: single core, median of repeated runs, including preprocessing.", float_format="%.4f")

    # feature importance: built-in vs permutation on validation
    log("Q4(e) permutation importance")
    imp_rows, rank_rows = [], []
    for name in ["dt", "rf", "ada", "gb"]:
        m = fitted[name]
        builtin = m.named_steps["clf"].feature_importances_
        perm = permutation_importance(m, Xva, yva, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=N_JOBS)
        for j, f in enumerate(ADULT_FEATURES):
            imp_rows.append({"model": MODEL_LABELS[name], "feature": f, "built-in (impurity)": builtin[j], "permutation mean": perm.importances_mean[j], "permutation std": perm.importances_std[j]})
        rho = spearmanr(builtin, perm.importances_mean).statistic
        rank_rows.append({"model": MODEL_LABELS[name], "Spearman rank corr. (built-in vs permutation)": rho, "top-3 built-in": ", ".join(np.array(ADULT_FEATURES)[np.argsort(-builtin)[:3]]), "top-3 permutation": ", ".join(np.array(ADULT_FEATURES)[np.argsort(-perm.importances_mean)[:3]])})
    imp = pd.DataFrame(imp_rows)
    imp.to_csv(TAB_DIR / "q4_importances_all.csv", index=False)
    save_table(pd.DataFrame(rank_rows), "q4_importance_agreement", "Agreement between built-in (impurity-based) and permutation importance (validation partition, macro-F1 drop, 10 repeats).", float_format="%.3f", col_format="lrp{5cm}p{5cm}")
    wide = imp[imp.model.isin(["Random Forest", "Gradient Boosting"])].pivot_table(index="feature", columns="model", values=["built-in (impurity)", "permutation mean"])
    wide.columns = [f"{b}: {a}" for a, b in wide.columns]
    wide = wide.sort_values("Gradient Boosting: permutation mean", ascending=False).reset_index()
    save_table(wide, "q4_importances", "Built-in vs. permutation importance for Random Forest and Gradient Boosting.", float_format="%.4f")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, mname in zip(axes, ["Random Forest", "Gradient Boosting"]):
        d = imp[imp.model == mname].set_index("feature").loc[ADULT_FEATURES]
        x = np.arange(len(d))
        bi = d["built-in (impurity)"] / d["built-in (impurity)"].sum()
        pm_total = d["permutation mean"].clip(lower=0).sum()
        pm = d["permutation mean"].clip(lower=0) / pm_total
        ax.barh(x - 0.2, bi, 0.4, label="built-in (normalised)")
        ax.barh(x + 0.2, pm, 0.4, xerr=d["permutation std"] / pm_total, label="permutation on validation (normalised)")
        ax.set_yticks(x)
        ax.set_yticklabels(d.index)
        ax.invert_yaxis()
        ax.set_title(mname)
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "q4_importances")

    # ---- misleading-importance demonstrations ----------------------------------------
    log("Q4(e) misleading-importance demonstrations")
    raw = load_adult_raw().drop_duplicates().reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    Xtr2, Xva2 = Xtr.copy(), Xva.copy()
    Xtr2["fnlwgt"] = raw["fnlwgt"].to_numpy()[S["idx_train"]]
    Xva2["fnlwgt"] = raw["fnlwgt"].to_numpy()[S["idx_val"]]
    Xtr2["noise_gauss"] = rng.normal(size=len(Xtr2))
    Xva2["noise_gauss"] = rng.normal(size=len(Xva2))
    Xtr2["noise_id"] = rng.integers(0, 10000, len(Xtr2))
    Xva2["noise_id"] = rng.integers(0, 10000, len(Xva2))
    Xtr2["education_num_copy"] = Xtr2["education_num"]
    Xva2["education_num_copy"] = Xva2["education_num"]
    extra = ["fnlwgt", "noise_gauss", "noise_id", "education_num_copy"]
    feats2 = ADULT_FEATURES + extra
    prep2 = ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), ADULT_NUM + extra), ("cat", make_tree_preprocessor().transformers[1][1], ADULT_CAT)],
        verbose_feature_names_out=False,
    )
    demo = Pipeline([("prep", prep2), ("clf", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=N_JOBS))]).fit(Xtr2[feats2], ytr)
    order = ADULT_NUM + extra + ADULT_CAT
    bi = pd.Series(demo.named_steps["clf"].feature_importances_, index=order)
    pi = permutation_importance(demo, Xva2[feats2], yva, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=N_JOBS)
    pi = pd.Series(pi.importances_mean, index=feats2)
    # reference: the same RF configuration as the demo (200 trees, unlimited depth, sqrt features) on the original 12 features
    base_rf = build_classifier("rf", {"clf__n_estimators": 200}).fit(Xtr, ytr)
    base_bi = pd.Series(base_rf.named_steps["clf"].feature_importances_, index=ADULT_FEATURES)
    base_pi = pd.Series(permutation_importance(base_rf, Xva, yva, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=N_JOBS).importances_mean, index=ADULT_FEATURES)
    demo_rows = []
    for f in ["fnlwgt", "noise_gauss", "noise_id", "education_num", "education_num_copy", "age", "capital_gain", "relationship"]:
        demo_rows.append({"feature": f, "impurity rank (of 16)": int((bi.rank(ascending=False))[f]), "impurity importance": bi[f], "permutation importance": pi[f], "without extras: impurity": base_bi.get(f, np.nan), "without extras: permutation": base_pi.get(f, np.nan)})
    save_table(pd.DataFrame(demo_rows), "q4_misleading_importance", "Demonstration (unlimited-depth RF, 200 trees): adding the sampling weight fnlwgt, two pure-noise columns and an exact copy of education\\_num. 'Without extras' = same RF on the original 12 features.", float_format="%.4f")
    log("Q4 done")


if __name__ == "__main__":
    main()
