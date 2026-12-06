"""Shared utilities for the CENG 463 take-home midterm.

Everything that must be identical across Questions 1-5 lives here:
paths, the global random seed, data loading/cleaning, the fixed
train/validation/test split, leakage-safe preprocessing builders,
the model factory, metric helpers and table/figure writers.
"""
from __future__ import annotations

import json
import os
import platform
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.datasets import fetch_california_housing, fetch_openml  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402
from sklearn.naive_bayes import CategoricalNB, GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import (  # noqa: E402
    FunctionTransformer,
    KBinsDiscretizer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

# --------------------------------------------------------------------------
# Global configuration
# --------------------------------------------------------------------------
SEED = 42
N_JOBS = int(os.environ.get("N_JOBS", "-1"))
CV_FOLDS = 5

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"
TAB_DIR = RESULTS / "tables"
ART_DIR = RESULTS / "artifacts"
for _d in (DATA_DIR, FIG_DIR, TAB_DIR, ART_DIR):
    _d.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*Bins whose width are too small.*")
warnings.filterwarnings("ignore", message=".*Found unknown categories.*")

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# --------------------------------------------------------------------------
# Adult (classification) dataset
# --------------------------------------------------------------------------
ADULT_NUM = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
ADULT_SKEWED = ["capital_gain", "capital_loss"]
ADULT_NUM_PLAIN = [c for c in ADULT_NUM if c not in ADULT_SKEWED]
ADULT_CAT = [
    "workclass",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]
ADULT_FEATURES = ADULT_NUM + ADULT_CAT
ADULT_DROPPED = ["fnlwgt", "education"]
CLASS_NAMES = ["<=50K", ">50K"]
MIN_FREQ = 20  # categories seen < 20 times in training are grouped as "infrequent"


def load_adult_raw() -> pd.DataFrame:
    """Adult / Census-Income (OpenML id 1590, version 2), cached in ./data."""
    bunch = fetch_openml("adult", version=2, as_frame=True, data_home=str(DATA_DIR), parser="auto")
    df = bunch.frame.copy()
    df.columns = [c.replace("-", "_") for c in df.columns]
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(object)
    return df


def clean_adult(raw: pd.DataFrame):
    """Deterministic, label-independent cleaning applied *before* splitting.

    * exact duplicate rows (all 15 raw columns identical) are removed so that the
      same record cannot appear in two partitions;
    * ``fnlwgt`` (a census sampling weight, not a property of the person) and
      ``education`` (a 1:1 recoding of ``education_num``) are dropped.
    No statistic is estimated from the data here, so this step cannot leak.
    """
    n0 = len(raw)
    df = raw.drop_duplicates().reset_index(drop=True)
    y = (df["class"] == ">50K").astype(int).to_numpy()
    X = df.drop(columns=["class"] + ADULT_DROPPED)[ADULT_FEATURES]
    info = {"n_raw": n0, "n_exact_duplicates_removed": n0 - len(df), "n_clean": len(df)}
    return X, y, info


def get_adult_splits(include_test: bool = False) -> dict:
    """Fixed stratified 60/20/20 split (seed 42).

    The test partition is only returned when ``include_test=True``; this is
    used exclusively by ``final_test_evaluation.py`` so that development code
    cannot accidentally look at it.
    """
    X, y, info = clean_adult(load_adult_raw())
    idx = np.arange(len(X))
    idx_dev, idx_test = train_test_split(idx, test_size=0.20, stratify=y, random_state=SEED)
    idx_train, idx_val = train_test_split(
        idx_dev, test_size=0.25, stratify=y[idx_dev], random_state=SEED
    )
    split_file = ART_DIR / "adult_split_indices.json"
    if not split_file.exists():
        split_file.write_text(
            json.dumps(
                {
                    "seed": SEED,
                    "train": idx_train.tolist(),
                    "val": idx_val.tolist(),
                    "test": idx_test.tolist(),
                }
            )
        )
    out = {
        "X_train": X.iloc[idx_train].reset_index(drop=True),
        "y_train": y[idx_train],
        "X_val": X.iloc[idx_val].reset_index(drop=True),
        "y_val": y[idx_val],
        "idx_train": idx_train,
        "idx_val": idx_val,
        "n_test": len(idx_test),
        "info": info,
    }
    if include_test:
        out["X_test"] = X.iloc[idx_test].reset_index(drop=True)
        out["y_test"] = y[idx_test]
    return out


def cv_splitter(n_splits: int = CV_FOLDS, seed: int = SEED) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


# --------------------------------------------------------------------------
# Leakage-safe preprocessing builders (all are fitted inside pipelines)
# --------------------------------------------------------------------------
def _shift_one(X):
    """Map OrdinalEncoder's unknown code (-1) to 0 so CategoricalNB accepts it."""
    return np.asarray(X, dtype=float) + 1.0


def make_linear_preprocessor(scale: bool = True, log_skewed: bool = True) -> ColumnTransformer:
    """For Logistic Regression, k-NN, Gaussian NB (distance/gradient based models).

    numeric: median imputation -> log1p for heavy-tailed money columns -> standardisation
    categorical: constant 'Missing' imputation -> one-hot (rare + unseen -> 'infrequent')
    """
    skew_steps = [("impute", SimpleImputer(strategy="median"))]
    if log_skewed:
        skew_steps.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    plain_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        skew_steps.append(("scale", StandardScaler()))
        plain_steps.append(("scale", StandardScaler()))
    cat = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=MIN_FREQ,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", Pipeline(plain_steps), ADULT_NUM_PLAIN),
            ("skew", Pipeline(skew_steps), ADULT_SKEWED),
            ("cat", cat, ADULT_CAT),
        ],
        verbose_feature_names_out=True,
    )


def make_tree_preprocessor() -> ColumnTransformer:
    """For tree models: no scaling (splits are monotone-invariant), ordinal codes
    for categories (rare/unseen -> dedicated codes), median imputation."""
    cat = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "ordinal",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    min_frequency=MIN_FREQ,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), ADULT_NUM),
            ("cat", cat, ADULT_CAT),
        ],
        verbose_feature_names_out=False,
    )


def make_nb_preprocessor(n_bins: int = 10) -> ColumnTransformer:
    """For Categorical Naive Bayes: every feature becomes a discrete symbol.

    numeric: median imputation -> quantile binning (bin edges from training data)
    categorical: 'Missing' imputation -> ordinal codes; unseen -> code 0 after shift
    """
    num = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (
                "kbins",
                KBinsDiscretizer(
                    n_bins=n_bins,
                    encode="ordinal",
                    strategy="quantile",
                    quantile_method="averaged_inverted_cdf",
                ),
            ),
            ("shift", FunctionTransformer(_shift_one)),
        ]
    )
    cat = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "ordinal",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    min_frequency=MIN_FREQ,
                ),
            ),
            ("shift", FunctionTransformer(_shift_one)),
        ]
    )
    return ColumnTransformer([("num", num, ADULT_NUM), ("cat", cat, ADULT_CAT)])


# --------------------------------------------------------------------------
# Model factory: (name, params) -> unfitted leakage-safe pipeline
# --------------------------------------------------------------------------
MODEL_LABELS = {
    "dummy": "Dummy (majority)",
    "logreg": "Logistic Regression",
    "nb": "Categorical NB",
    "gnb": "Gaussian NB",
    "knn": "k-NN",
    "dt": "Decision Tree",
    "rf": "Random Forest",
    "ada": "AdaBoost",
    "gb": "Gradient Boosting",
}


def build_classifier(name: str, params: dict | None = None) -> Pipeline:
    if name == "dummy":
        pipe = Pipeline(
            [("prep", make_linear_preprocessor()), ("clf", DummyClassifier(strategy="most_frequent"))]
        )
    elif name == "logreg":
        pipe = Pipeline(
            [
                ("prep", make_linear_preprocessor()),
                ("clf", LogisticRegression(max_iter=5000, random_state=SEED)),
            ]
        )
    elif name == "nb":
        pipe = Pipeline([("prep", make_nb_preprocessor()), ("clf", CategoricalNB())])
    elif name == "gnb":
        pipe = Pipeline([("prep", make_linear_preprocessor()), ("clf", GaussianNB())])
    elif name == "knn":
        pipe = Pipeline(
            [("prep", make_linear_preprocessor()), ("clf", KNeighborsClassifier(n_jobs=1))]
        )
    elif name == "dt":
        pipe = Pipeline(
            [("prep", make_tree_preprocessor()), ("clf", DecisionTreeClassifier(random_state=SEED))]
        )
    elif name == "rf":
        pipe = Pipeline(
            [
                ("prep", make_tree_preprocessor()),
                ("clf", RandomForestClassifier(random_state=SEED, n_jobs=1)),
            ]
        )
    elif name == "ada":
        pipe = Pipeline(
            [
                ("prep", make_tree_preprocessor()),
                (
                    "clf",
                    AdaBoostClassifier(
                        estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
                        random_state=SEED,
                    ),
                ),
            ]
        )
    elif name == "gb":
        pipe = Pipeline(
            [("prep", make_tree_preprocessor()), ("clf", GradientBoostingClassifier(random_state=SEED))]
        )
    else:
        raise ValueError(name)
    if params:
        pipe.set_params(**params)
    return pipe


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def positive_scores(model, X) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def clf_metrics(y_true, y_pred, y_score=None) -> dict:
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    for i, c in enumerate(CLASS_NAMES):
        out[f"precision[{c}]"] = p[i]
        out[f"recall[{c}]"] = r[i]
        out[f"f1[{c}]"] = f[i]
    if y_score is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    return out


def reg_metrics(y_true, y_pred, unit_scale: float = 1.0) -> dict:
    """MAE/RMSE in original units multiplied by ``unit_scale`` (e.g. 100000 -> USD)."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred) * unit_scale,
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))) * unit_scale,
        "R2": r2_score(y_true, y_pred),
    }


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------
def save_table(
    df: pd.DataFrame,
    name: str,
    caption: str,
    index: bool = False,
    float_format: str = "%.4f",
    col_format: str | None = None,
    small: bool = True,
) -> None:
    """Write ``results/tables/<name>.csv`` and a booktabs LaTeX version."""
    df.to_csv(TAB_DIR / f"{name}.csv", index=index)
    tex_df = df.copy()
    tex = tex_df.to_latex(
        index=index,
        float_format=lambda v: float_format % v,
        escape=True,
        column_format=col_format,
        na_rep="--",
    )
    size = "\\small\n" if small else ""
    body = (
        "\\begin{table}[H]\n\\centering\n"
        + size
        + f"\\caption{{{caption}}}\n\\label{{tab:{name}}}\n"
        + "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
        + tex
        + "}\n\\end{table}\n"
    )
    (TAB_DIR / f"{name}.tex").write_text(body)


def save_fig(fig, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)


def save_json(obj, name: str) -> None:
    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    (ART_DIR / f"{name}.json").write_text(json.dumps(obj, indent=2, default=_default))


def load_json(name: str):
    return json.loads((ART_DIR / f"{name}.json").read_text())


def json_params(params: dict) -> dict:
    """Make sklearn params JSON-friendly (numpy scalars -> python)."""
    out = {}
    for k, v in params.items():
        if isinstance(v, np.generic):
            v = v.item()
        out[k] = v
    return out


@contextmanager
def timer(store: dict, key: str):
    t0 = time.perf_counter()
    yield
    store[key] = time.perf_counter() - t0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def environment_summary() -> dict:
    import importlib

    pkgs = {}
    for p in ["numpy", "pandas", "scipy", "sklearn", "matplotlib"]:
        try:
            pkgs[p] = importlib.import_module(p).__version__
        except Exception:  # pragma: no cover
            pkgs[p] = "n/a"
    try:
        import subprocess

        cpu = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
        mem = int(
            subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
        )
        mem_gb = round(mem / 2**30, 1)
    except Exception:  # pragma: no cover
        cpu, mem_gb = platform.processor(), None
    return {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": cpu or platform.processor(),
        "logical_cores": os.cpu_count(),
        "ram_gb": mem_gb,
        "packages": pkgs,
        "seed": SEED,
        "n_jobs": N_JOBS,
    }


# --------------------------------------------------------------------------
# California Housing (regression) dataset
# --------------------------------------------------------------------------
CAL_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
CAL_UNIT = 100_000  # target is in units of 100,000 USD


def load_california() -> tuple[pd.DataFrame, np.ndarray]:
    b = fetch_california_housing(as_frame=True, data_home=str(DATA_DIR))
    return b.frame[CAL_FEATURES].copy(), b.frame["MedHouseVal"].to_numpy()


def get_california_splits(include_test: bool = False) -> dict:
    """60/20/20 split stratified on target deciles (seed 42)."""
    X, y = load_california()
    strata = pd.qcut(y, 10, labels=False, duplicates="drop")
    idx = np.arange(len(X))
    idx_dev, idx_test = train_test_split(idx, test_size=0.20, stratify=strata, random_state=SEED)
    idx_train, idx_val = train_test_split(
        idx_dev, test_size=0.25, stratify=strata[idx_dev], random_state=SEED
    )
    out = {
        "X_train": X.iloc[idx_train].reset_index(drop=True),
        "y_train": y[idx_train],
        "X_val": X.iloc[idx_val].reset_index(drop=True),
        "y_val": y[idx_val],
        "n_test": len(idx_test),
        "n_total": len(X),
    }
    if include_test:
        out["X_test"] = X.iloc[idx_test].reset_index(drop=True)
        out["y_test"] = y[idx_test]
    return out
