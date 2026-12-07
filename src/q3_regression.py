"""Question 3 - Numerical regression, regularisation and generalisation
(California Housing, target = median house value in units of 100,000 USD).

Tuning: 5-fold CV on the training partition (metric: RMSE). Validation partition for
reporting, residual analysis. Test partition only in final_test_evaluation.py.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import Lasso, LinearRegression, Ridge  # noqa: E402
from sklearn.model_selection import GridSearchCV, KFold, learning_curve, validation_curve  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import PolynomialFeatures, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

from common import (  # noqa: E402
    ART_DIR,
    CAL_FEATURES,
    CAL_UNIT,
    N_JOBS,
    SEED,
    get_california_splits,
    json_params,
    load_california,
    log,
    reg_metrics,
    save_fig,
    save_json,
    save_table,
)

warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)

KF = KFold(5, shuffle=True, random_state=SEED)
RIDGE_ALPHAS = np.logspace(-3, 4, 29)
LASSO_ALPHAS = np.logspace(-5, 0, 26)


def linear_pipe(model, degree: int = 1) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median"))]
    if degree > 1:
        steps.append(("poly", PolynomialFeatures(degree, include_bias=False)))
    steps += [("scale", StandardScaler()), ("model", model)]
    return Pipeline(steps)


def tree_pipe(model) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])


def audit() -> None:
    log("Q3(a) audit")
    X, y = load_california()
    n = len(X)
    rows = []
    for c in CAL_FEATURES:
        s = X[c]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        rows.append(
            {
                "feature": c,
                "missing": int(s.isna().sum()),
                "mean": s.mean(),
                "std": s.std(),
                "min": s.min(),
                "median": s.median(),
                "max": s.max(),
                "skew": s.skew(),
                "IQR outliers": int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()),
                "corr. with target": np.corrcoef(s, y)[0, 1],
            }
        )
    ys = pd.Series(y)
    rows.append({"feature": "MedHouseVal (target)", "missing": 0, "mean": ys.mean(), "std": ys.std(), "min": ys.min(), "median": ys.median(), "max": ys.max(), "skew": ys.skew(), "IQR outliers": np.nan, "corr. with target": 1.0})
    save_table(pd.DataFrame(rows), "q3_audit", f"California Housing audit (n = {n} block groups, 8 numeric predictors, no missing values). Target in units of 100,000 USD.", float_format="%.3f")

    corr = X.assign(MedHouseVal=y).corr()
    pairs = []
    for i, a in enumerate(CAL_FEATURES):
        for b in CAL_FEATURES[i + 1:]:
            pairs.append({"feature A": a, "feature B": b, "Pearson r": corr.loc[a, b]})
    pairs = pd.DataFrame(pairs).sort_values("Pearson r", key=np.abs, ascending=False).head(6)
    save_table(pairs, "q3_high_corr_pairs", "Most strongly correlated predictor pairs (whole dataset, label-free statistic).", float_format="%.3f")

    capped = int((y >= 5.0).sum())  # at the census cap: 5.00001 (a few rows are stored as 5.0)
    facts = {
        "n": n,
        "target_capped_at_5.00001": capped,
        "target_capped_pct": 100 * capped / n,
        "houseage_capped_at_52": int((X.HouseAge == 52).sum()),
        "aveoccup_gt_10": int((X.AveOccup > 10).sum()),
        "averooms_gt_20": int((X.AveRooms > 20).sum()),
        "target_skew": float(ys.skew()),
    }
    save_json(facts, "q3_audit_facts")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].hist(y, bins=60, color="#4C72B0")
    axes[0].axvline(5.0, color="r", ls="--", lw=1)
    axes[0].set_title(f"Target distribution ({capped} rows capped at 5.0)")
    axes[0].set_xlabel("MedHouseVal (x 100k USD)")
    im = axes[1].imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    axes[1].set_xticks(range(len(corr)))
    axes[1].set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=7)
    axes[1].set_yticks(range(len(corr)))
    axes[1].set_yticklabels(corr.columns, fontsize=7)
    axes[1].grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            axes[1].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=5.5)
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    axes[1].set_title("Pearson correlation")
    axes[2].boxplot([X[c] / X[c].std() for c in CAL_FEATURES], tick_labels=CAL_FEATURES, showfliers=True, flierprops={"markersize": 2})
    axes[2].set_yscale("symlog")
    axes[2].tick_params(axis="x", rotation=60, labelsize=7)
    axes[2].set_title("Predictors / std (symlog): outliers")
    fig.tight_layout()
    save_fig(fig, "q3_audit")


def main() -> None:
    audit()
    S = get_california_splits()
    Xtr, ytr, Xva, yva = S["X_train"], S["y_train"], S["X_val"], S["y_val"]
    save_table(
        pd.DataFrame([{"partition": "train", "rows": len(ytr), "target mean": ytr.mean()}, {"partition": "validation", "rows": len(yva), "target mean": yva.mean()}, {"partition": "test (locked)", "rows": S["n_test"], "target mean": np.nan}]),
        "q3_split_sizes",
        "California Housing: 60/20/20 split stratified on target deciles (seed 42).",
        float_format="%.3f",
    )

    # ------------------------------------------------------------- (b,d) models + tuning
    log("Q3(b,d) tuning")
    neg_rmse = "neg_root_mean_squared_error"
    gs_ridge = GridSearchCV(linear_pipe(Ridge()), {"model__alpha": RIDGE_ALPHAS}, cv=KF, scoring=neg_rmse, n_jobs=N_JOBS, return_train_score=True).fit(Xtr, ytr)
    gs_lasso = GridSearchCV(linear_pipe(Lasso(max_iter=50000)), {"model__alpha": LASSO_ALPHAS}, cv=KF, scoring=neg_rmse, n_jobs=N_JOBS, return_train_score=True).fit(Xtr, ytr)
    gs_tree = GridSearchCV(tree_pipe(DecisionTreeRegressor(random_state=SEED)), {"model__max_depth": [4, 6, 8, 10, 12, 15, None], "model__min_samples_leaf": [1, 5, 10, 20, 50]}, cv=KF, scoring=neg_rmse, n_jobs=N_JOBS).fit(Xtr, ytr)
    gs_rf = GridSearchCV(tree_pipe(RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=1)), {"model__max_features": [0.33, 0.5, 1.0], "model__min_samples_leaf": [1, 3, 10]}, cv=KF, scoring=neg_rmse, n_jobs=N_JOBS).fit(Xtr, ytr)
    # degree-2 polynomial Ridge as an additional (non-linear-in-inputs) linear model
    gs_poly = GridSearchCV(linear_pipe(Ridge(), degree=2), {"model__alpha": RIDGE_ALPHAS}, cv=KF, scoring=neg_rmse, n_jobs=N_JOBS).fit(Xtr, ytr)

    models = {
        "Dummy (mean)": tree_pipe(DummyRegressor(strategy="mean")),
        "OLS": linear_pipe(LinearRegression()),
        "Ridge": gs_ridge.best_estimator_,
        "Lasso": gs_lasso.best_estimator_,
        "Poly-2 Ridge": gs_poly.best_estimator_,
        "Decision Tree": gs_tree.best_estimator_,
        "Random Forest": gs_rf.best_estimator_,
    }
    best_params = {
        "Ridge": json_params(gs_ridge.best_params_),
        "Lasso": json_params(gs_lasso.best_params_),
        "Poly-2 Ridge": json_params(gs_poly.best_params_),
        "Decision Tree": json_params(gs_tree.best_params_),
        "Random Forest": json_params(gs_rf.best_params_),
    }
    save_json(best_params, "q3_best_params")
    tune_rows = [
        {"model": k, "search space": sp, "selected": ", ".join(f"{a.split('__')[-1]}={b:.4g}" if isinstance(b, float) else f"{a.split('__')[-1]}={b}" for a, b in best_params[k].items()), "CV RMSE (k$)": -g.best_score_ * CAL_UNIT / 1000}
        for k, g, sp in [
            ("Ridge", gs_ridge, "alpha: 29 log-spaced values in [1e-3, 1e4]"),
            ("Lasso", gs_lasso, "alpha: 26 log-spaced values in [1e-5, 1]"),
            ("Poly-2 Ridge", gs_poly, "degree 2 + alpha as Ridge"),
            ("Decision Tree", gs_tree, "max_depth {4,...,15,None} x min_samples_leaf {1,5,10,20,50}"),
            ("Random Forest", gs_rf, "200 trees; max_features {0.33,0.5,1.0} x min_samples_leaf {1,3,10}"),
        ]
    ]
    save_table(pd.DataFrame(tune_rows), "q3_tuning", "Regression hyper-parameter search (5-fold CV on the training partition, metric RMSE).", float_format="%.2f", col_format="lp{6.2cm}p{4.2cm}r")

    # validation evaluation
    log("Q3(e) validation evaluation")
    rows, fitted, preds = [], {}, {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        fitted[name] = m
        ptr, pva = m.predict(Xtr), m.predict(Xva)
        preds[name] = pva
        tr, va = reg_metrics(ytr, ptr, CAL_UNIT), reg_metrics(yva, pva, CAL_UNIT)
        rows.append({"model": name, "train MAE ($)": tr["MAE"], "train RMSE ($)": tr["RMSE"], "train R2": tr["R2"], "val MAE ($)": va["MAE"], "val RMSE ($)": va["RMSE"], "val R2": va["R2"]})
    val_tab = pd.DataFrame(rows)
    # dollar columns printed with thousands separators
    val_fmt = val_tab.copy()
    for c in val_fmt.columns:
        if "($)" in c:
            val_fmt[c] = val_fmt[c].map(lambda v: f"{v:,.0f}")
    save_table(val_fmt, "q3_val_metrics", "Training vs. validation metrics. MAE and RMSE in US dollars (target $\\times$ 100,000); R$^2$ unitless.", float_format="%.3f")
    joblib.dump(fitted, ART_DIR / "q3_frozen_models.joblib")
    save_json({"frozen_models": list(fitted.keys()), "fitted_on": "training partition only"}, "q3_frozen")

    # ------------------------------------------------------------- (c) complexity curves
    log("Q3(c) complexity curves")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    degrees = [1, 2, 3, 4, 5]
    # PolynomialFeatures(degree=1) is the identity map, so degree 1 is plain OLS
    tr_s, va_s = validation_curve(linear_pipe(LinearRegression(), degree=2), Xtr, ytr, param_name="poly__degree", param_range=degrees, cv=KF, scoring=neg_rmse, n_jobs=N_JOBS)
    poly_curve = pd.DataFrame({"degree": degrees, "train RMSE": -tr_s.mean(1), "CV RMSE": -np.median(va_s, 1), "CV RMSE (mean)": -va_s.mean(1)})
    ax = axes[0]
    ax.plot(degrees, -tr_s.mean(1) * 100, "o-", label="train")
    ax.plot(degrees, -np.median(va_s, 1) * 100, "s-", label="CV (median over folds)")
    ax.set_yscale("log")
    ax.set_xlabel("polynomial degree (OLS)")
    ax.set_ylabel("RMSE (k$, log scale)")
    ax.set_title("Polynomial OLS")
    ax.legend()

    depths = list(range(1, 26))
    tr_s, va_s = validation_curve(tree_pipe(DecisionTreeRegressor(random_state=SEED)), Xtr, ytr, param_name="model__max_depth", param_range=depths, cv=KF, scoring=neg_rmse, n_jobs=N_JOBS)
    tree_curve = pd.DataFrame({"max_depth": depths, "train RMSE": -tr_s.mean(1), "CV RMSE": -va_s.mean(1), "CV std": va_s.std(1)})
    ax = axes[1]
    ax.plot(depths, -tr_s.mean(1) * 100, "o-", ms=3, label="train")
    ax.errorbar(depths, -va_s.mean(1) * 100, yerr=va_s.std(1) * 100, fmt="s-", ms=3, label="CV (mean +/- sd)")
    best_d = depths[int(np.argmax(va_s.mean(1)))]
    ax.axvline(best_d, color="grey", ls=":")
    ax.set_xlabel("max_depth (decision tree)")
    ax.set_title(f"Decision-tree depth (CV optimum at depth {best_d})")
    ax.legend()

    sizes = np.linspace(0.05, 1.0, 10)
    for lbl, est, mk in [("tree depth 3", tree_pipe(DecisionTreeRegressor(max_depth=3, random_state=SEED)), "o"), ("tree unpruned", tree_pipe(DecisionTreeRegressor(random_state=SEED)), "s"), ("Random Forest", models["Random Forest"], "^")]:
        n, trs, vas = learning_curve(est, Xtr, ytr, train_sizes=sizes, cv=KF, scoring=neg_rmse, n_jobs=N_JOBS, shuffle=True, random_state=SEED)
        line = axes[2].plot(n, -vas.mean(1) * 100, mk + "-", ms=3, label=f"{lbl}: CV")
        axes[2].plot(n, -trs.mean(1) * 100, mk + "--", ms=3, color=line[0].get_color(), alpha=0.7, label=f"{lbl}: train")
    axes[2].set_xlabel("training-set size")
    axes[2].set_title("Learning curves")
    axes[2].legend(fontsize=7)
    for ax in axes[1:]:
        ax.set_ylabel("RMSE (k$)")
    fig.tight_layout()
    save_fig(fig, "q3_complexity")
    poly_curve[["train RMSE", "CV RMSE", "CV RMSE (mean)"]] *= CAL_UNIT / 1000
    tree_curve[["train RMSE", "CV RMSE", "CV std"]] *= CAL_UNIT / 1000
    save_table(poly_curve, "q3_poly_curve", "Polynomial-degree complexity curve for OLS (RMSE in k\\$; 5-fold CV on the training partition). The median over folds is shown because single folds explode at high degree.", float_format="%.2f")
    save_table(tree_curve[tree_curve.max_depth.isin([1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25])], "q3_tree_curve", "Decision-tree depth complexity curve (RMSE in k\\$).", float_format="%.2f")

    # ------------------------------------------------------------- (d) shrinkage & sparsity
    log("Q3(d) regularisation paths")
    Z = StandardScaler().fit(Xtr)
    Ztr = Z.transform(Xtr)
    ridge_coefs = np.array([Ridge(alpha=a).fit(Ztr, ytr).coef_ for a in RIDGE_ALPHAS])
    lasso_grid = np.logspace(-5, 0.5, 60)
    lasso_coefs = np.array([Lasso(alpha=a, max_iter=50000).fit(Ztr, ytr).coef_ for a in lasso_grid])
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for j, c in enumerate(CAL_FEATURES):
        axes[0].plot(RIDGE_ALPHAS, ridge_coefs[:, j], label=c)
        axes[1].plot(lasso_grid, lasso_coefs[:, j], label=c)
    axes[0].axvline(gs_ridge.best_params_["model__alpha"], color="k", ls=":")
    axes[1].axvline(gs_lasso.best_params_["model__alpha"], color="k", ls=":")
    for ax, t in zip(axes[:2], ["Ridge coefficient path", "Lasso coefficient path"]):
        ax.set_xscale("log")
        ax.set_xlabel("alpha")
        ax.set_ylabel("standardised coefficient")
        ax.set_title(t)
    axes[1].legend(fontsize=7, ncol=2)
    axes[2].plot(RIDGE_ALPHAS, -gs_ridge.cv_results_["mean_test_score"] * 100, label="Ridge CV RMSE")
    axes[2].plot(LASSO_ALPHAS, -gs_lasso.cv_results_["mean_test_score"] * 100, label="Lasso CV RMSE")
    ax2 = axes[2].twinx()
    ax2.plot(lasso_grid, (np.abs(lasso_coefs) > 1e-10).sum(1), "k--", lw=1, label="Lasso # non-zero")
    ax2.set_ylabel("# non-zero Lasso coefficients")
    ax2.grid(False)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("alpha")
    axes[2].set_ylabel("CV RMSE (k$)")
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, loc="center right", fontsize=7, framealpha=0.9)
    axes[2].set_title("CV error and Lasso sparsity vs alpha")
    fig.tight_layout()
    save_fig(fig, "q3_regularisation")

    a_r, a_l = gs_ridge.best_params_["model__alpha"], gs_lasso.best_params_["model__alpha"]
    coef_tab = pd.DataFrame({"feature": CAL_FEATURES, "OLS": LinearRegression().fit(Ztr, ytr).coef_})
    coef_tab[f"Ridge (CV alpha={a_r:.3g})"] = Ridge(alpha=a_r).fit(Ztr, ytr).coef_
    coef_tab["Ridge (alpha=1000)"] = Ridge(alpha=1000).fit(Ztr, ytr).coef_
    coef_tab[f"Lasso (CV alpha={a_l:.3g})"] = Lasso(alpha=a_l, max_iter=50000).fit(Ztr, ytr).coef_
    coef_tab["Lasso (alpha=0.05)"] = Lasso(alpha=0.05, max_iter=50000).fit(Ztr, ytr).coef_
    save_table(coef_tab, "q3_coefficients", "Standardised coefficients (target units per 1 SD of the predictor) for OLS, Ridge and Lasso at the CV-selected and at stronger penalties.", float_format="%.4f")

    # bootstrap stability of coefficients (correlated predictors)
    rng = np.random.default_rng(SEED)
    B = 200
    boot = {"OLS": [], "Ridge(1000)": [], "Lasso(0.05)": [], "Lasso(CV)": []}
    for _ in range(B):
        ii = rng.integers(0, len(ytr), len(ytr))
        Zb, yb = Ztr[ii], ytr[ii]
        boot["OLS"].append(LinearRegression().fit(Zb, yb).coef_)
        boot["Ridge(1000)"].append(Ridge(alpha=1000).fit(Zb, yb).coef_)
        boot["Lasso(0.05)"].append(Lasso(alpha=0.05, max_iter=50000).fit(Zb, yb).coef_)
        boot["Lasso(CV)"].append(Lasso(alpha=a_l, max_iter=50000).fit(Zb, yb).coef_)
    brow = []
    for k, v in boot.items():
        v = np.array(v)
        for j, c in enumerate(CAL_FEATURES):
            if c in ("AveRooms", "AveBedrms", "Latitude", "Longitude", "MedInc"):
                brow.append({"model": k, "feature": c, "mean coef": v[:, j].mean(), "bootstrap SD": v[:, j].std(), "% resamples coef = 0": 100 * (np.abs(v[:, j]) < 1e-10).mean()})
    save_table(pd.DataFrame(brow), "q3_bootstrap_coefs", f"Bootstrap ({B} resamples of the training partition) stability of standardised coefficients for correlated predictor pairs.", float_format="%.4f")

    # controlled correlated-duplicate experiment
    rng = np.random.default_rng(SEED)
    Xd = Xtr.copy()
    Xd["MedInc_copy"] = Xd["MedInc"] + rng.normal(0, 0.01 * Xd["MedInc"].std(), len(Xd))
    Zd = StandardScaler().fit_transform(Xd)
    dup_rows = []
    for k, est in [("OLS", LinearRegression()), ("Ridge (alpha=10)", Ridge(alpha=10)), ("Ridge (alpha=1000)", Ridge(alpha=1000)), ("Lasso (alpha=0.01)", Lasso(alpha=0.01, max_iter=50000))]:
        coefs = []
        for _ in range(50):
            ii = rng.integers(0, len(ytr), len(ytr))
            coefs.append(est.fit(Zd[ii], ytr[ii]).coef_[[0, -1]])
        coefs = np.array(coefs)
        dup_rows.append({"model": k, "MedInc mean": coefs[:, 0].mean(), "MedInc SD": coefs[:, 0].std(), "MedInc_copy mean": coefs[:, 1].mean(), "MedInc_copy SD": coefs[:, 1].std(), "sum of both": coefs.sum(1).mean()})
    save_table(pd.DataFrame(dup_rows), "q3_duplicate_feature", "Controlled experiment: a near-copy of MedInc (r > 0.9999) is added; mean and SD of the two standardised coefficients over 50 bootstrap resamples.", float_format="%.4f")

    # ------------------------------------------------------------- (e) residuals
    log("Q3(e) residual analysis")
    best_name = min([k for k in models if k != "Dummy (mean)"], key=lambda k: val_tab.set_index("model").loc[k, "val RMSE ($)"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for col, name in enumerate(["OLS", best_name]):
        p = preds[name]
        r = yva - p
        ax = axes[0, col]
        ax.scatter(yva, p, s=3, alpha=0.3)
        ax.plot([0, 5.2], [0, 5.2], "r--", lw=1)
        ax.set_xlabel("actual (x100k$)")
        ax.set_ylabel("predicted (x100k$)")
        ax.set_title(f"{name}: predicted vs actual (validation)")
        ax = axes[1, col]
        ax.scatter(p, r, s=3, alpha=0.3)
        ax.axhline(0, color="r", lw=1)
        # binned mean residual
        bins = pd.qcut(p, 20, duplicates="drop")
        br = pd.Series(r).groupby(bins, observed=True).mean()
        ax.plot([iv.mid for iv in br.index], br.values, "k-", lw=1.5, label="binned mean residual")
        ax.set_xlabel("predicted (x100k$)")
        ax.set_ylabel("residual = actual - predicted")
        ax.set_title(f"{name}: residuals vs predicted")
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "q3_residuals")

    # spatial residual map
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, name in zip(axes, ["OLS", best_name]):
        r = yva - preds[name]
        sc = ax.scatter(Xva.Longitude, Xva.Latitude, c=r, cmap="coolwarm", vmin=-2, vmax=2, s=3)
        ax.set_title(f"{name}: validation residual by location")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
    fig.colorbar(sc, ax=axes, label="residual (x100k$)")
    save_fig(fig, "q3_residual_map")

    r_best = yva - preds[best_name]
    r_ols = yva - preds["OLS"]
    big = np.argsort(-np.abs(r_best))[:10]
    tab = Xva.iloc[big].copy()
    tab.insert(0, "val_row", big)
    tab["actual"] = yva[big]
    tab[f"pred {best_name}"] = preds[best_name][big]
    tab["residual"] = r_best[big]
    tab["OLS residual"] = r_ols[big]
    tab["capped?"] = np.where(yva[big] >= 5.0, "yes", "no")
    save_table(tab, "q3_large_residuals", f"Ten largest absolute validation residuals of {best_name} (target units: 100k\\$).", float_format="%.2f")

    groups = []
    for name, r, p in [("OLS", r_ols, preds["OLS"]), (best_name, r_best, preds[best_name])]:
        capped = yva >= 5.0
        q = pd.qcut(p, 5, labels=False)
        groups.append({"model": name, "mean resid. capped rows (k$)": 100 * r[capped].mean(), "mean resid. other rows (k$)": 100 * r[~capped].mean(), "resid. SD lowest pred. quintile (k$)": 100 * r[q == 0].std(), "resid. SD highest pred. quintile (k$)": 100 * r[q == 4].std(), "# predictions < 0": int((p < 0).sum()), "# predictions > 5": int((p > 5.0).sum())})
    save_table(pd.DataFrame(groups), "q3_residual_patterns", f"Residual patterns on the validation partition ({int((yva >= 5.0).sum())} rows with capped target).", float_format="%.2f")
    save_json({"best_regression_model_by_val_rmse": best_name}, "q3_best")
    log("Q3 done")


if __name__ == "__main__":
    main()
