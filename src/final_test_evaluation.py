"""Question 5(e) (and the final step of Q3): ONE evaluation of the frozen candidates
on the untouched test partitions.

Pre-conditions (checked): results/artifacts/frozen_selection.json exists and the
SHA-256 of the frozen model file matches. Nothing here changes any model; it only
predicts. Every execution is appended to results/artifacts/test_access_log.json so
that the number of times the test set was opened is auditable.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix  # noqa: E402

from common import (  # noqa: E402
    ART_DIR,
    CAL_UNIT,
    CLASS_NAMES,
    MODEL_LABELS,
    SEED,
    clf_metrics,
    get_adult_splits,
    get_california_splits,
    log,
    reg_metrics,
    save_fig,
    save_json,
    save_table,
)
from q5_model_selection import macro_f1_counts  # noqa: E402


def boot_ci(y, p, B=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = y.astype(bool), p.astype(bool)
    vals = []
    for s in range(0, B, 500):
        idx = rng.integers(0, len(y), size=(min(500, B - s), len(y)))
        vals.append(macro_f1_counts(y[idx], p[idx]))
    v = np.concatenate(vals)
    return np.percentile(v, [2.5, 97.5])


def main() -> None:
    frozen_path = ART_DIR / "frozen_selection.json"
    assert frozen_path.exists(), "Run q5_model_selection.py first: nothing is frozen."
    frozen = json.loads(frozen_path.read_text())
    mfile = ART_DIR / frozen["models_file"]
    assert hashlib.sha256(mfile.read_bytes()).hexdigest() == frozen["models_sha256"], "Frozen models were modified after freezing!"
    models = joblib.load(mfile)

    # access log
    log_path = ART_DIR / "test_access_log.json"
    access = json.loads(log_path.read_text()) if log_path.exists() else []
    access.append({"opened_at": dt.datetime.now().isoformat(timespec="seconds"), "frozen_at": frozen["frozen_at"], "models_sha256": frozen["models_sha256"]})
    log_path.write_text(json.dumps(access, indent=2))
    log(f"Test set opened (access #{len(access)})")

    # ------------------------------------------------------------------ classification
    S = get_adult_splits(include_test=True)
    Xte, yte = S["X_test"], S["y_test"]
    rows, probs = [], {}
    for name in frozen["candidates"]:
        p = models[name].predict_proba(Xte)[:, 1]
        probs[name] = p
        yhat = (p >= frozen["decision_threshold"]).astype(int)
        met = clf_metrics(yte, yhat, p)
        lo, hi = boot_ci(yte, yhat)
        rows.append(
            {
                "model": MODEL_LABELS[name] + (" [SELECTED]" if name == frozen["selected_model"] else ""),
                "val macro-F1": frozen["validation_macro_f1"][name],
                "test macro-F1": met["macro_f1"],
                "95% CI": f"[{lo:.3f}, {hi:.3f}]",
                "test accuracy": met["accuracy"],
                "test balanced acc.": met["balanced_accuracy"],
                "test ROC-AUC": met["roc_auc"],
                "test PR-AUC": met["pr_auc"],
                "recall >50K": met["recall[>50K]"],
                "precision >50K": met["precision[>50K]"],
            }
        )
    res = pd.DataFrame(rows)
    res["val rank"] = res["val macro-F1"].rank(ascending=False).astype(int)
    res["test rank"] = res["test macro-F1"].rank(ascending=False).astype(int)
    save_table(
        res,
        "q5_test",
        f"FINAL single evaluation of all frozen candidates on the untouched test partition (n = {len(yte)}, {int(yte.sum())} positives). Models were fitted on the training partition only; threshold 0.5. 95\\% CI: percentile bootstrap over test rows (2,000 resamples).",
        float_format="%.4f",
    )
    sel = frozen["selected_model"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay(confusion_matrix(yte, (probs[sel] >= 0.5).astype(int)), display_labels=CLASS_NAMES).plot(ax=axes[0], colorbar=False, values_format="d")
    axes[0].set_title(f"Selected model ({MODEL_LABELS[sel]}): test confusion matrix", fontsize=9)
    axes[0].grid(False)
    for name in frozen["candidates"]:
        RocCurveDisplay.from_predictions(yte, probs[name], name=MODEL_LABELS[name], ax=axes[1])
    axes[1].set_title("Test ROC curves (frozen candidates)", fontsize=9)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, "q5_test")
    per_class = clf_metrics(yte, (probs[sel] >= 0.5).astype(int), probs[sel])
    save_json({"selected": sel, "test_metrics_selected": per_class, "n_test": len(yte), "access_count": len(access)}, "test_results")

    # ------------------------------------------------------------------ regression (Q3 frozen models)
    R = get_california_splits(include_test=True)
    reg_models = joblib.load(ART_DIR / "q3_frozen_models.joblib")
    rrows = []
    for name, m in reg_models.items():
        met = reg_metrics(R["y_test"], m.predict(R["X_test"]), CAL_UNIT)
        rrows.append({"model": name, "test MAE ($)": f"{met['MAE']:,.0f}", "test RMSE ($)": f"{met['RMSE']:,.0f}", "test R2": met["R2"]})
    save_table(pd.DataFrame(rrows), "q3_test", f"Q3 final single evaluation of the frozen regression models on the California Housing test partition (n = {len(R['y_test'])}).", float_format="%.4f")
    log("Final test evaluation done")


if __name__ == "__main__":
    main()
