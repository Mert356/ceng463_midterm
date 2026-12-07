"""Post-hoc analysis of the frozen selection (training and validation data only).

Runs after the single test evaluation but does not load the test partition.
Nothing here changes a model, a hyper-parameter, the selection rule or the
selected model; all fitted models are loaded from the frozen file. It reports
the size of the selected decision tree and a paired bootstrap of the validation
macro-F1 difference between the selected model and the other relevant
candidates, and the largest Q3 ratio-feature values in the training and
validation partitions.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import (  # noqa: E402
    ART_DIR,
    MODEL_LABELS,
    clf_metrics,
    get_adult_splits,
    get_california_splits,
    log,
    save_json,
    save_table,
)
from q5_model_selection import B_BOOT, paired_bootstrap  # noqa: E402


def selected_model_analysis() -> None:
    log("Post-hoc part 1: selected model vs. other candidates (validation only)")
    frozen = json.loads((ART_DIR / "frozen_selection.json").read_text())
    mfile = ART_DIR / frozen["models_file"]
    assert hashlib.sha256(mfile.read_bytes()).hexdigest() == frozen["models_sha256"], "Frozen models were modified after freezing!"
    models = joblib.load(mfile)
    sel = frozen["selected_model"]

    S = get_adult_splits()
    Xva, yva = S["X_val"], S["y_val"]
    pred = {k: (m.predict_proba(Xva)[:, 1] >= frozen["decision_threshold"]).astype(int) for k, m in models.items()}

    tree = models["dt"].named_steps["clf"]
    save_json({"selected_model": sel, "dt_depth": int(tree.get_depth()), "dt_leaves": int(tree.get_n_leaves())}, "selected_tree_size")

    val_f1 = {k: clf_metrics(yva, p)["macro_f1"] for k, p in pred.items()}
    best_val = max(val_f1, key=val_f1.get)
    mcda_runner_up = sorted(frozen["base_weighted_scores"], key=frozen["base_weighted_scores"].get, reverse=True)[1]
    others = [k for k in dict.fromkeys([best_val, mcda_runner_up, "rf"]) if k != sel]
    rows = []
    for b in others:
        diffs = paired_bootstrap(yva, pred[sel], pred[b])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append(
            {
                "model A (selected)": MODEL_LABELS[sel],
                "model B": MODEL_LABELS[b],
                "role of B": "best validation macro-F1" if b == best_val else ("MCDA runner-up" if b == mcda_runner_up else "bagged ensemble of the same base learner"),
                "observed diff (A-B)": val_f1[sel] - val_f1[b],
                "bootstrap SE": diffs.std(ddof=1),
                "95% CI low": lo,
                "95% CI high": hi,
                "share of resamples with A >= B": (diffs >= 0).mean(),
            }
        )
    save_table(
        pd.DataFrame(rows),
        "q5_bootstrap_selected",
        f"Post-hoc paired bootstrap on the validation partition: selected model vs.\\ other candidates ({B_BOOT} resamples of validation rows, same rows for both models). Added after the test evaluation; it does not change the frozen selection.",
        float_format="%.4f",
        col_format="llp{3.4cm}rrrrr",
    )


def q3_extreme_ratio_features() -> None:
    """Largest per-household ratio features in the Q3 training and validation partitions
    (the test partition is not loaded)."""
    log("Post-hoc part 2: Q3 extreme ratio features in train / validation")
    R = get_california_splits()
    out = {}
    for c in ["AveOccup", "AveRooms", "AveBedrms"]:
        out[c] = {"train_max": float(R["X_train"][c].max()), "val_max": float(R["X_val"][c].max())}
    save_json(out, "q3_extreme_ratio_features")


def main() -> None:
    selected_model_analysis()
    q3_extreme_ratio_features()
    log("Post-hoc analysis done")


if __name__ == "__main__":
    main()
