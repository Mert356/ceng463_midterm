"""Question 1 - Data preparation, leakage and experimental design.

Outputs (results/tables, results/figures):
  q1_audit_table, q1_numeric_summary, q1_categorical_summary, q1_class_distribution,
  q1_split_sizes, q1_split_comparison, q1_unknown_categories, q1_family_transforms,
  q1_leakage_results, q1_cross_split_feature_duplicates,
  fig q1_class_distribution, q1_numeric_hist, q1_missingness, q1_split_deviation,
  q1_leakage, q1_protocol_diagram
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from scipy.stats import chi2_contingency  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.feature_selection import SelectKBest, f_classif  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import cross_validate, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler, TargetEncoder  # noqa: E402

import warnings  # noqa: E402

warnings.filterwarnings("ignore", message=".*are constant.*")
warnings.filterwarnings("ignore", message=".*invalid value encountered in divide.*")

from common import (  # noqa: E402
    ADULT_CAT,
    ADULT_FEATURES,
    CLASS_NAMES,
    N_JOBS,
    SEED,
    build_classifier,
    clean_adult,
    cv_splitter,
    environment_summary,
    get_adult_splits,
    load_adult_raw,
    log,
    make_linear_preprocessor,
    save_fig,
    save_json,
    save_table,
)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    ct = pd.crosstab(a.fillna("Missing"), b.fillna("Missing"))
    chi2 = chi2_contingency(ct, correction=False)[0]
    n = ct.to_numpy().sum()
    r, k = ct.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


# ==========================================================================
# (a) Dataset description and audit
# ==========================================================================
def part_a(raw: pd.DataFrame) -> None:
    log("Q1(a) dataset audit")
    n = len(raw)
    y = raw["class"]
    dup_all = int(raw.duplicated().sum())
    dup_no_w = int(raw.drop(columns=["fnlwgt"]).duplicated().sum())
    feat_cols = [c for c in raw.columns if c not in ("class", "fnlwgt")]
    conflicting = raw.groupby(feat_cols, dropna=False)["class"].nunique()
    n_conflict_groups = int((conflicting > 1).sum())

    # education <-> education_num mapping
    edu_map = raw.groupby("education")["education_num"].nunique()
    edu_one_to_one = bool((edu_map == 1).all()) and raw["education_num"].nunique() == raw[
        "education"
    ].nunique()

    notes = {
        "age": "right-skewed; max 90 looks top-coded",
        "workclass": "missing values; 'Never-worked'/'Without-pay' very rare",
        "fnlwgt": "census sampling weight, not a personal attribute -> DROPPED",
        "education": "1:1 recoding of education_num -> DROPPED (redundant)"
        if edu_one_to_one
        else "redundant with education_num",
        "education_num": "ordinal (1-16)",
        "marital_status": f"strongly associated with relationship (V={cramers_v(raw['marital_status'], raw['relationship']):.2f})",
        "occupation": "missing values (mostly where workclass missing)",
        "relationship": f"encodes sex ('Husband'/'Wife'); V(rel,sex)={cramers_v(raw['relationship'], raw['sex']):.2f}",
        "race": "sensitive attribute; highly imbalanced levels",
        "sex": "sensitive attribute",
        "capital_gain": f"{(raw['capital_gain'] == 0).mean():.1%} zeros; {int((raw['capital_gain'] == 99999).sum())} rows top-coded at 99999",
        "capital_loss": f"{(raw['capital_loss'] == 0).mean():.1%} zeros; heavy tail",
        "hours_per_week": f"{int((raw['hours_per_week'] == 99).sum())} rows at 99 (cap); spike at 40",
        "native_country": f"missing values; {int((raw['native_country'].value_counts() < 20).sum())} levels with <20 rows",
        "class": "binary target, imbalanced",
    }
    rows = []
    for c in raw.columns:
        s = raw[c]
        is_num = pd.api.types.is_numeric_dtype(s)
        if is_num:
            rng = f"[{s.min():g}, {s.max():g}]"
        else:
            vc = s.value_counts()
            rng = f"top: {vc.index[0]} ({vc.iloc[0] / n:.0%})"
        rows.append(
            {
                "column": c,
                "type": "numeric" if is_num else ("target" if c == "class" else "categorical"),
                "unique": s.nunique(),
                "missing": int(s.isna().sum()),
                "missing %": 100 * s.isna().mean(),
                "range / mode": rng,
                "audit note": notes.get(c, ""),
            }
        )
    audit = pd.DataFrame(rows)
    save_table(
        audit,
        "q1_audit_table",
        "Dataset audit of the raw Adult data (n = %d rows, 15 columns)." % n,
        float_format="%.2f",
        col_format="lllrrrp{3.2cm}p{5.4cm}",
    )

    # numeric summary incl. outlier counts (1.5 IQR rule) and skewness
    num_raw = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
    nrows = []
    for c in num_raw:
        s = raw[c]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        out = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
        nrows.append(
            {
                "feature": c,
                "mean": s.mean(),
                "std": s.std(),
                "min": s.min(),
                "median": s.median(),
                "max": s.max(),
                "skew": s.skew(),
                "% zeros": 100 * (s == 0).mean(),
                "IQR outliers": int(out),
            }
        )
    save_table(
        pd.DataFrame(nrows),
        "q1_numeric_summary",
        "Numeric features of the raw Adult data: location, spread, skewness, share of zeros and number of 1.5$\\times$IQR outliers.",
        float_format="%.2f",
    )

    crows = []
    for c in ["workclass", "education", "marital_status", "occupation", "relationship", "race", "sex", "native_country"]:
        vc = raw[c].value_counts()
        crows.append(
            {
                "feature": c,
                "levels": len(vc),
                "levels <20 rows": int((vc < 20).sum()),
                "rarest level": f"{vc.index[-1]} ({vc.iloc[-1]})",
                "missing": int(raw[c].isna().sum()),
                "Cramer's V with target": cramers_v(raw[c], raw["class"]),
            }
        )
    save_table(
        pd.DataFrame(crows),
        "q1_categorical_summary",
        "Categorical features: cardinality, rare levels, missing values and association with the target (Cram\\'er's V).",
        float_format="%.3f",
    )

    cd = y.value_counts().rename_axis("class").reset_index(name="count")
    cd["share %"] = 100 * cd["count"] / n
    save_table(cd, "q1_class_distribution", "Class distribution of the raw data.", float_format="%.2f")

    # Extra facts used in the text
    facts = {
        "n_rows": n,
        "n_cols": raw.shape[1],
        "exact_duplicate_rows": dup_all,
        "duplicates_ignoring_fnlwgt": dup_no_w,
        "feature_vectors_with_conflicting_labels_ignoring_fnlwgt": n_conflict_groups,
        "education_is_one_to_one_with_education_num": edu_one_to_one,
        "rows_with_any_missing": int(raw.isna().any(axis=1).sum()),
        "rows_with_any_missing_pct": float(100 * raw.isna().any(axis=1).mean()),
        "occupation_missing_given_workclass_missing": float(
            raw.loc[raw["workclass"].isna(), "occupation"].isna().mean()
        ),
        "capital_gain_99999": int((raw["capital_gain"] == 99999).sum()),
        "capital_gain_99999_positive_rate": float(
            (raw.loc[raw["capital_gain"] == 99999, "class"] == ">50K").mean()
        ),
        "hours_99": int((raw["hours_per_week"] == 99).sum()),
        "age_90": int((raw["age"] == 90).sum()),
        "positive_rate": float((y == ">50K").mean()),
        "corr_fnlwgt_target": float(np.corrcoef(raw["fnlwgt"], (y == ">50K"))[0, 1]),
    }
    save_json(facts, "q1_audit_facts")

    # Figures
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(cd["class"], cd["count"], color=["#4C72B0", "#DD8452"])
    for i, (c, s) in enumerate(zip(cd["count"], cd["share %"])):
        ax.text(i, c, f"{c}\n({s:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("rows")
    ax.set_title("Adult: class distribution")
    ax.set_ylim(0, cd["count"].max() * 1.2)
    save_fig(fig, "q1_class_distribution")

    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5))
    for ax, c in zip(axes.ravel(), num_raw):
        for lab, col in zip(CLASS_NAMES, ["#4C72B0", "#DD8452"]):
            ax.hist(raw.loc[y == lab, c], bins=40, alpha=0.6, label=lab, color=col)
        ax.set_title(c)
        if c in ("capital_gain", "capital_loss"):
            ax.set_yscale("log")
    axes[0, 0].legend()
    fig.suptitle("Numeric feature distributions by class (log-y for capital_*)")
    fig.tight_layout()
    save_fig(fig, "q1_numeric_hist")

    miss = raw.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(4.5, 2.6))
    ax.barh(miss.index, 100 * miss.values, color="#C44E52")
    ax.set_xlabel("% missing")
    ax.set_title("Missing values per column")
    save_fig(fig, "q1_missingness")


# ==========================================================================
# (b) Partitioning: stratified vs ordinary random sampling
# ==========================================================================
def three_way(idx, y, seed, stratify):
    s1 = y[idx] if stratify else None
    dev, test = train_test_split(idx, test_size=0.2, stratify=s1, random_state=seed)
    s2 = y[dev] if stratify else None
    tr, va = train_test_split(dev, test_size=0.25, stratify=s2, random_state=seed)
    return tr, va, test


def part_b(X, y, splits) -> None:
    log("Q1(b) split comparison")
    # actual partition sizes
    p_all = y.mean()
    rows = []
    for name, yy in [
        ("train", splits["y_train"]),
        ("validation", splits["y_val"]),
    ]:
        rows.append({"partition": name, "rows": len(yy), "share %": 100 * len(yy) / len(y), ">50K %": 100 * yy.mean()})
    rows.append({"partition": "test (locked)", "rows": splits["n_test"], "share %": 100 * splits["n_test"] / len(y), ">50K %": np.nan})
    rows.append({"partition": "total (clean)", "rows": len(y), "share %": 100.0, ">50K %": 100 * p_all})
    save_table(pd.DataFrame(rows), "q1_split_sizes", "Final stratified 60/20/20 partition (seed 42). Test-partition labels are not used for any modelling or selection decision.", float_format="%.2f")

    # Monte-Carlo comparison of stratified vs random splitting under three regimes
    rng = np.random.default_rng(SEED)
    n_rep = 500
    minority_idx = np.where(y == 1)[0]
    majority_idx = np.where(y == 0)[0]
    regimes = {}
    regimes["full data (n=%d, %.1f%% pos.)" % (len(y), 100 * p_all)] = np.arange(len(y))
    regimes["small sample (n=200)"] = np.sort(rng.choice(len(y), 200, replace=False))
    rare = np.concatenate([rng.choice(minority_idx, 15, replace=False), rng.choice(majority_idx, 985, replace=False)])
    regimes["rare class (n=1000, 1.5% pos.)"] = np.sort(rare)

    recs = []
    for reg, idx in regimes.items():
        yy = y[idx]
        p = yy.mean()
        for strat in (False, True):
            for seed in range(n_rep):
                tr, va, te = three_way(idx, y, seed, strat)
                for part, ii in (("train", tr), ("val", va), ("test", te)):
                    pp = y[ii].mean()
                    recs.append(
                        {
                            "regime": reg,
                            "sampling": "stratified" if strat else "random",
                            "seed": seed,
                            "partition": part,
                            "abs_dev_pp": 100 * abs(pp - p),
                            "n_pos": int(y[ii].sum()),
                        }
                    )
    df = pd.DataFrame(recs)
    agg = (
        df[df.partition != "train"]
        .groupby(["regime", "sampling"], sort=False)
        .agg(
            mean_abs_dev_pp=("abs_dev_pp", "mean"),
            p95_abs_dev_pp=("abs_dev_pp", lambda s: np.percentile(s, 95)),
            max_abs_dev_pp=("abs_dev_pp", "max"),
            pct_parts_zero_pos=("n_pos", lambda s: 100 * (s == 0).mean()),
        )
        .reset_index()
    )
    agg.columns = ["regime", "sampling", "mean |dev| (pp)", "95th pct |dev| (pp)", "max |dev| (pp)", "% val/test parts with 0 positives"]
    save_table(
        agg,
        "q1_split_comparison",
        "Absolute deviation (percentage points) of the positive-class rate in the validation and test partitions from the rate of the sampled pool, over %d repeated 60/20/20 splits." % n_rep,
        float_format="%.3f",
    )

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, reg in zip(axes, regimes):
        d = df[(df.regime == reg) & (df.partition != "train")]
        data = [d[d.sampling == s]["abs_dev_pp"].to_numpy() for s in ("random", "stratified")]
        ax.boxplot(data, tick_labels=["random", "stratified"], showfliers=True)
        ax.set_title(reg, fontsize=9)
        ax.set_ylabel("|class-rate deviation| (pp)")
    fig.suptitle("Class-proportion deviation of val/test partitions: random vs stratified (500 splits)")
    fig.tight_layout()
    save_fig(fig, "q1_split_deviation")


# ==========================================================================
# (c) Leakage-safe preprocessing
# ==========================================================================
def part_c(splits) -> None:
    log("Q1(c) preprocessing checks")
    Xtr, Xva = splits["X_train"], splits["X_val"]
    prep = make_linear_preprocessor().fit(Xtr)
    # 1) scaler statistics come from training data only
    num_scaler = prep.named_transformers_["num"].named_steps["scale"]
    train_means = Xtr[["age", "education_num", "hours_per_week"]].mean().to_numpy()
    assert np.allclose(num_scaler.mean_, train_means), "scaler not fitted on train"
    # 2) unknown / rare categories in validation
    rows = []
    for c in ADULT_CAT:
        tr_levels = set(Xtr[c].dropna().unique())
        vc_tr = Xtr[c].value_counts()
        rare = set(vc_tr[vc_tr < 20].index)
        va = Xva[c].dropna()
        unseen = sorted(set(va.unique()) - tr_levels)
        rows.append(
            {
                "feature": c,
                "train levels": len(tr_levels),
                "rare train levels (<20)": len(rare),
                "val rows in rare levels": int(va.isin(rare).sum()),
                "val levels unseen in train": len(unseen),
                "val rows missing": int(Xva[c].isna().sum()),
            }
        )
    save_table(pd.DataFrame(rows), "q1_unknown_categories", "Rare and unseen categorical levels: handled by the training-fitted encoders ('infrequent' bucket / unknown code).", float_format="%.0f")
    # the pipeline transforms validation data without error, incl. an unseen level
    probe = Xva.head(3).copy()
    probe.loc[0, "native_country"] = "Atlantis"  # never-seen category
    probe.loc[1, "age"] = np.nan  # missing numeric
    Z = prep.transform(probe)
    assert np.isfinite(Z).all()
    out_dim = prep.transform(Xva.head(1)).shape[1]

    fam = pd.DataFrame(
        [
            ["Logistic Regression", "median", "log1p(capital_*) + z-score", "one-hot (infrequent bucket)", "--", "yes (gradient/regularisation scale)"],
            ["k-NN", "median", "log1p(capital_*) + z-score", "one-hot (infrequent bucket)", "--", "yes (distance metric)"],
            ["Gaussian NB (alt. repr.)", "median", "log1p + z-score", "one-hot", "--", "no (per-feature Gaussians)"],
            ["Categorical NB", "median", "--", "ordinal codes (unknown -> 0)", "quantile bins (fit on train)", "no"],
            ["Decision Tree / RF / AdaBoost / GB", "median", "--", "ordinal codes (unknown -> -1)", "--", "no (split thresholds invariant)"],
        ],
        columns=["model family", "num. imputation", "num. transform", "cat. encoding", "discretisation", "scaling needed?"],
    )
    save_table(fam, "q1_family_transforms", "Preprocessing per model family. Every step is a pipeline stage fitted on the training data (or the training folds inside CV); missing categories become an explicit 'Missing' level.", col_format="p{2.8cm}p{1.4cm}p{2.6cm}p{3.0cm}p{2.2cm}p{2.6cm}")
    save_json({"linear_feature_dim": out_dim, "pipeline": str(prep)}, "q1_pipeline")


# ==========================================================================
# (d) Controlled leakage demonstration (training data only; validation = reality check)
# ==========================================================================
def _cv_and_val(make_X_dev, make_X_val, estimator, y_dev, y_val, cv):
    """CV on the development rows, then fit on all development rows and score validation."""
    Xd = make_X_dev()
    res = cross_validate(estimator, Xd, y_dev, cv=cv, scoring=["f1_macro", "roc_auc"], n_jobs=N_JOBS)
    est = clone(estimator).fit(Xd, y_dev)
    Xv = make_X_val()
    pv = est.predict(Xv)
    sv = est.predict_proba(Xv)[:, 1]
    return {
        "cv_macro_f1": res["test_f1_macro"].mean(),
        "cv_macro_f1_std": res["test_f1_macro"].std(),
        "cv_roc_auc": res["test_roc_auc"].mean(),
        "val_macro_f1": f1_score(y_val, pv, average="macro"),
        "val_roc_auc": roc_auc_score(y_val, sv),
    }


def part_d(splits) -> None:
    log("Q1(d) leakage demonstration")
    Xtr, ytr = splits["X_train"], splits["y_train"]
    Xva, yva = splits["X_val"], splits["y_val"]
    cv = cv_splitter()
    lr = LogisticRegression(max_iter=5000, random_state=SEED)
    rows = []

    # ---- Experiment A: global preprocessing (imputer/scaler/encoder) -------
    valid = build_classifier("logreg", {"clf__C": 1.0})
    r = _cv_and_val(lambda: Xtr, lambda: Xva, valid, ytr, yva, cv)
    rows.append({"experiment": "A: preprocessing", "procedure": "VALID: preprocessing fitted inside each CV fold", **r})
    glob = make_linear_preprocessor().fit(Xtr)  # INVALID: fitted on all development rows before CV
    r = _cv_and_val(lambda: glob.transform(Xtr), lambda: glob.transform(Xva), lr, ytr, yva, cv)
    rows.append({"experiment": "A: preprocessing", "procedure": "INVALID: impute/scale/encode fitted on all rows before CV", **r})

    # ---- Experiment B: supervised feature selection before CV --------------
    rng = np.random.default_rng(SEED)
    n_sub, n_noise, k = 1000, 5000, 20
    sub = rng.choice(len(Xtr), n_sub, replace=False)
    y_sub = ytr[sub]
    noise_cols = [f"noise_{j}" for j in range(n_noise)]
    noise_dev = pd.DataFrame(rng.normal(size=(n_sub, n_noise)), columns=noise_cols)
    noise_val = pd.DataFrame(rng.normal(size=(len(Xva), n_noise)), columns=noise_cols)
    real_dev = Xtr.iloc[sub].reset_index(drop=True)
    for feat_name, Xd, Xv, prep in [
        ("pure noise (5000 N(0,1) features)", noise_dev, noise_val, "passthrough"),
        (
            "real features + 5000 noise features",
            pd.concat([real_dev, noise_dev], axis=1),
            pd.concat([Xva, noise_val], axis=1),
            ColumnTransformer([("real", make_linear_preprocessor(), ADULT_FEATURES), ("noise", "passthrough", noise_cols)]),
        ),
    ]:
        # VALID: preprocessing and feature selection are both fitted inside each training fold
        valid_pipe = Pipeline([("prep", clone(prep) if prep != "passthrough" else prep), ("select", SelectKBest(f_classif, k=k)), ("scale", StandardScaler()), ("clf", lr)])
        r = _cv_and_val(lambda: Xd, lambda: Xv, valid_pipe, y_sub, yva, cv)
        rows.append({"experiment": f"B: feature selection, {feat_name}", "procedure": f"VALID: SelectKBest(k={k}) inside each CV fold", **r})
        # INVALID: preprocessing and SelectKBest are fitted on all development rows (labels included) before CV
        pre = Pipeline([("prep", clone(prep) if prep != "passthrough" else prep), ("select", SelectKBest(f_classif, k=k))]).fit(Xd, y_sub)
        inv_pipe = Pipeline([("scale", StandardScaler()), ("clf", lr)])
        r = _cv_and_val(lambda: pre.transform(Xd), lambda: pre.transform(Xv), inv_pipe, y_sub, yva, cv)
        rows.append({"experiment": f"B: feature selection, {feat_name}", "procedure": f"INVALID: SelectKBest(k={k}) on all rows before CV", **r})

    # ---- Experiment C: target-derived feature ------------------------------
    def combo(X):
        return (
            X["occupation"].fillna("Missing").astype(str)
            + "|" + X["education_num"].astype(str)
            + "|" + X["native_country"].fillna("Missing").astype(str)
            + "|" + (X["age"] // 5).astype(str)
            + "|" + X["hours_per_week"].astype(str)
        ).to_frame("combo")

    combo_tr, combo_va = combo(Xtr), combo(Xva)
    n_levels = combo_tr["combo"].nunique()
    base_prep = make_linear_preprocessor()

    # VALID: TargetEncoder inside the pipeline (internal cross-fitting, only training folds)
    valid_te = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("base", base_prep, ADULT_FEATURES),
                        ("te", Pipeline([("enc", TargetEncoder(random_state=SEED)), ("sc", StandardScaler())]), ["combo"]),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=5000, random_state=SEED)),
        ]
    )
    r = _cv_and_val(
        lambda: pd.concat([Xtr, combo_tr], axis=1),
        lambda: pd.concat([Xva, combo_va], axis=1),
        valid_te,
        ytr,
        yva,
        cv,
    )
    rows.append({"experiment": f"C: target encoding of a {n_levels}-level feature", "procedure": "VALID: cross-fitted TargetEncoder inside each CV fold", **r})

    # INVALID: mean target per level computed from ALL development rows (incl. the row itself)
    df_te = pd.DataFrame({"combo": combo_tr["combo"], "y": ytr})
    stats = df_te.groupby("combo")["y"].mean()
    prior = ytr.mean()
    te_tr = combo_tr["combo"].map(stats).to_numpy()
    te_va = combo_va["combo"].map(stats).fillna(prior).to_numpy()
    Xtr_inv = Xtr.assign(target_mean_combo=te_tr)
    Xva_inv = Xva.assign(target_mean_combo=te_va)
    inv = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [("base", make_linear_preprocessor(), ADULT_FEATURES), ("te", StandardScaler(), ["target_mean_combo"])]
                ),
            ),
            ("clf", LogisticRegression(max_iter=5000, random_state=SEED)),
        ]
    )
    r = _cv_and_val(lambda: Xtr_inv, lambda: Xva_inv, inv, ytr, yva, cv)
    rows.append({"experiment": f"C: target encoding of a {n_levels}-level feature", "procedure": "INVALID: target mean per level computed on all rows before CV", **r})

    res = pd.DataFrame(rows)
    res["optimism (CV - val) macro-F1"] = res["cv_macro_f1"] - res["val_macro_f1"]
    res["optimism (CV - val) AUC"] = res["cv_roc_auc"] - res["val_roc_auc"]
    out = res[
        ["experiment", "procedure", "cv_macro_f1", "cv_macro_f1_std", "val_macro_f1", "optimism (CV - val) macro-F1", "cv_roc_auc", "val_roc_auc", "optimism (CV - val) AUC"]
    ].rename(
        columns={
            "cv_macro_f1": "CV macro-F1",
            "cv_macro_f1_std": "CV std",
            "val_macro_f1": "val macro-F1",
            "cv_roc_auc": "CV AUC",
            "val_roc_auc": "val AUC",
        }
    )
    save_table(
        out,
        "q1_leakage_results",
        "Controlled leakage demonstration. Procedures labelled INVALID are deliberately wrong and are used only for this demonstration. "
        "5-fold stratified CV estimates are computed on (a subset of) the training partition; the validation partition was never seen by any transformation and serves as a reality check.",
        float_format="%.3f",
        col_format="p{2.6cm}p{4.2cm}rrrrrrr",
    )
    save_json({"n_levels_combo": int(n_levels), "n_sub": n_sub, "n_noise": n_noise, "k": k}, "q1_leakage_setup")

    # figure
    fig, ax = plt.subplots(figsize=(10, 4))
    def short(e):
        tag = e.split(":")[0]
        if tag == "B":
            tag = "B1" if "pure noise" in e else "B2"
        return tag

    labels = [f"{short(e)}\n{'INVALID' if p.startswith('INVALID') else 'valid'}" for e, p in zip(res.experiment, res.procedure)]
    xs = np.arange(len(res))
    ax.bar(xs - 0.2, res["cv_macro_f1"], 0.4, yerr=res["cv_macro_f1_std"], label="CV estimate (dev rows)", color="#4C72B0")
    ax.bar(xs + 0.2, res["val_macro_f1"], 0.4, label="held-out validation (reality)", color="#55A868")
    for i, p in enumerate(res.procedure):
        if p.startswith("INVALID"):
            ax.axvspan(i - 0.5, i + 0.5, color="#C44E52", alpha=0.08)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0.3, 1.0)
    ax.axhline(0.5, color="grey", lw=0.8, ls=":")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Leakage demonstration: CV estimate vs validation (red shading = deliberately INVALID procedure)\nB1 = pure noise, B2 = real + noise features")
    save_fig(fig, "q1_leakage")


# ==========================================================================
# (e) Protocol diagram and cross-split duplicate check
# ==========================================================================
def protocol_diagram(info: dict, splits: dict) -> None:
    n_tr, n_va, n_te = len(splits["y_train"]), len(splits["y_val"]), splits["n_test"]
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=color, ec="black", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2, wrap=True)

    def arrow(x1, y1, x2, y2, style="-|>", color="black", ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, color=color, lw=1.0, ls=ls))

    box(0.1, 5.3, 2.4, 1.0, f"Raw Adult data\n{info['n_raw']:,} x 15\n(OpenML 1590 v2)", "#EAEAF2")
    box(3.0, 5.3, 2.7, 1.0, f"Label-free cleaning\n- drop {info['n_exact_duplicates_removed']} exact duplicates\n- drop fnlwgt, education", "#EAEAF2")
    box(6.2, 5.3, 2.6, 1.0, "Stratified split, seed 42\n60 / 20 / 20", "#EAEAF2")
    arrow(2.5, 5.8, 3.0, 5.8)
    arrow(5.7, 5.8, 6.2, 5.8)

    box(0.4, 3.2, 3.0, 1.3, f"TRAIN ({n_tr:,})\nfit imputers / encoders /\nscalers / bins / models\n5-fold stratified CV for tuning", "#DCEBF7")
    box(4.6, 3.2, 3.0, 1.3, f"VALIDATION ({n_va:,})\nmodel comparison, error analysis,\nimbalance, robustness,\npermutation importance, bootstrap", "#E2F0D9")
    box(8.8, 3.2, 3.0, 1.3, f"TEST ({n_te:,}) - LOCKED\nnot returned by data loader\nuntil final_test_evaluation.py", "#F8D7D7")
    arrow(7.5, 5.3, 1.9, 4.5)
    arrow(7.5, 5.3, 6.1, 4.5)
    arrow(7.5, 5.3, 10.3, 4.5)

    box(0.4, 1.3, 3.0, 1.2, "Pipeline(prep -> model)\nGridSearchCV, metric = macro-F1\n(same folds for all models)", "#DCEBF7")
    box(4.6, 1.3, 3.0, 1.2, "Freeze: hyper-parameters,\nmulti-criteria weights,\nselection rule (JSON + hash)", "#FFF2CC")
    box(8.8, 1.3, 3.0, 1.2, "ONE final evaluation of all\nfrozen candidates; report\nselected model + CIs", "#F8D7D7")
    arrow(1.9, 3.2, 1.9, 2.5)
    arrow(3.4, 1.9, 4.6, 1.9)
    arrow(6.1, 3.2, 6.1, 2.5)
    arrow(7.6, 1.9, 8.8, 1.9)
    arrow(10.3, 3.2, 10.3, 2.5)
    ax.text(6.0, 0.55, "No arrow goes from TEST back to any modelling decision.  Q3 (California Housing) follows the same protocol with its own 60/20/20 split.",
            ha="center", fontsize=8.5, style="italic")
    ax.set_title("Experimental protocol", fontsize=11)
    save_fig(fig, "q1_protocol_diagram")


def cross_split_duplicates(splits) -> None:
    """After removing exact duplicates, distinct people can still share identical
    feature vectors (fnlwgt removed). Quantify how often a validation row has an
    identical twin in the training partition, and how often labels conflict."""
    Xtr, Xva = splits["X_train"], splits["X_val"]
    key = lambda X: X.astype(object).fillna("Missing").astype(str).agg("|".join, axis=1)  # noqa: E731
    ktr, kva = key(Xtr), key(Xva)
    tr_lab = pd.DataFrame({"k": ktr, "y": splits["y_train"]}).groupby("k")["y"].agg(["mean", "size"])
    in_train = kva.isin(tr_lab.index)
    conflicting_in_train = (tr_lab["mean"] > 0) & (tr_lab["mean"] < 1)
    m = kva[in_train].map(tr_lab["mean"])
    yv = splits["y_val"][in_train.to_numpy()]
    disagree = ((m >= 0.5).astype(int).to_numpy() != yv).mean() if in_train.any() else np.nan
    df = pd.DataFrame(
        [
            {"quantity": "validation rows whose feature vector also occurs in train", "value": int(in_train.sum()), "% of val": 100 * in_train.mean()},
            {"quantity": "distinct train feature vectors with both labels", "value": int(conflicting_in_train.sum()), "% of val": np.nan},
            {"quantity": "% of those val twins whose label disagrees with the train-twin majority", "value": np.nan, "% of val": 100 * disagree},
        ]
    )
    save_table(df, "q1_cross_split_feature_duplicates", "Identical feature vectors across partitions after cleaning (different people, same recorded attributes).", float_format="%.2f", col_format="p{9cm}rr")


def main() -> None:
    raw = load_adult_raw()
    part_a(raw)
    X, y, info = clean_adult(raw)
    splits = get_adult_splits()
    save_json(info, "q1_cleaning_info")
    part_b(X, y, splits)
    part_c(splits)
    part_d(splits)
    protocol_diagram(info, splits)
    cross_split_duplicates(splits)
    env = environment_summary()
    save_json(env, "environment")
    env_df = pd.DataFrame(
        [{"item": k, "value": v} for k, v in env.items() if k != "packages"]
        + [{"item": f"package: {k}", "value": v} for k, v in env["packages"].items()]
    )
    save_table(env_df, "environment", "Hardware and software environment.", col_format="ll")
    log("Q1 done")


if __name__ == "__main__":
    main()
