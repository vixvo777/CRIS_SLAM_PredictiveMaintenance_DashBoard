"""
LocoIntel — Train Fault Predictor
===================================
Loads output/features.parquet, balances classes properly, trains
FaultPredictor with calibrated thresholds, and prints classification report.

Usage
-----
    python run_train_fault.py
"""

import sys
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

try:
    from config.settings import FEATURES_PATH
except ImportError:
    FEATURES_PATH = os.path.join(_ROOT, "output", "features.parquet")

from models.fault_predictor import FaultPredictor, FAULT_LABELS, IGNORED_FAULT_LABELS, _select_feature_cols
from models.fault_categories import categorise_fault

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RANDOM_STATE   = 42
TEST_SIZE      = 0.2
NORMAL_CAP     = 3684
SMOTE_MIN      = 10


# ---------------------------------------------------------------------------
# Label building — remap using fault_categories, drop non-critical faults
# ---------------------------------------------------------------------------
def _build_labels(df: pd.DataFrame) -> pd.DataFrame:
    if "label" not in df.columns:
        raise ValueError("No 'label' column found in features.parquet.")

    df = df.copy()

    has_text = "matched_fault_text" in df.columns
    has_code = "fault_label_id" in df.columns or "matched_fault_id" in df.columns
    code_col = "fault_label_id" if "fault_label_id" in df.columns else "matched_fault_id"

    def remap(row):
        lbl = str(row.get("label", "normal"))
        if lbl == "normal":
            return "normal"
        code = row.get(code_col) if has_code else None
        text = row.get("matched_fault_text") if has_text else None
        cat  = categorise_fault(errorinfo2=code, fault_text=text)
        return cat if cat != "other" else lbl

    logger.info("Remapping labels …")
    df["label"] = df.apply(remap, axis=1)

    # Relabel ignored (come-and-go, no speed impact) faults as normal
    ignored_mask = df["label"].isin(IGNORED_FAULT_LABELS)
    if ignored_mask.sum() > 0:
        logger.info(
            "Relabelling %d non-critical fault rows → 'normal': %s",
            ignored_mask.sum(),
            df.loc[ignored_mask, "label"].value_counts().to_dict(),
        )
        df.loc[ignored_mask, "label"] = "normal"

    # Keep only valid FAULT_LABELS
    df["label"] = df["label"].where(df["label"].isin(FAULT_LABELS), other="normal")

    logger.info("Final label distribution:\n%s",
                df["label"].value_counts().to_string())
    return df


# ---------------------------------------------------------------------------
# Balancing — cap normal, keep all faults
# ---------------------------------------------------------------------------
def _balance_dataset(df: pd.DataFrame) -> pd.DataFrame:
    normal  = df[df["label"] == "normal"]
    faults  = df[df["label"] != "normal"]

    n_normal_keep = min(len(normal), NORMAL_CAP)
    normal_sampled = normal.sample(n=n_normal_keep, random_state=RANDOM_STATE)

    balanced = pd.concat([faults, normal_sampled]).sample(frac=1, random_state=RANDOM_STATE)
    logger.info(
        "Balanced dataset: %d rows\n%s",
        len(balanced),
        balanced["label"].value_counts().to_string(),
    )
    return balanced


# ---------------------------------------------------------------------------
# SMOTE — only on classes with enough samples, skip rest
# ---------------------------------------------------------------------------
def _apply_smote(X_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        from imblearn.over_sampling import SMOTE
        from collections import Counter

        counts = Counter(y_train)
        # Only apply SMOTE if minority classes have at least SMOTE_MIN samples
        min_count = min(counts.values())
        if min_count < SMOTE_MIN:
            logger.warning(
                "Skipping SMOTE — smallest class has only %d samples (need %d).",
                min_count, SMOTE_MIN,
            )
            return X_train, y_train

        # k_neighbors must be < smallest class count
        k = min(5, min_count - 1)
        logger.info("Applying SMOTE (k_neighbors=%d) …", k)
        sm = SMOTE(random_state=RANDOM_STATE, k_neighbors=k)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        logger.info("SMOTE: %d → %d training samples.", len(y_train), len(y_res))
        return X_res, y_res

    except ImportError:
        logger.warning("imbalanced-learn not installed — skipping SMOTE.")
        return X_train, y_train
    except Exception as exc:
        logger.warning("SMOTE failed (%s) — proceeding without it.", exc)
        return X_train, y_train


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    features_path = Path(FEATURES_PATH)
    if not features_path.exists():
        raise FileNotFoundError(f"Features file not found: {features_path}")

    logger.info("Loading features from %s …", features_path)
    df = pd.read_parquet(features_path)
    logger.info("Loaded %d rows × %d cols.", *df.shape)

    # ---- labels ----
    df = _build_labels(df)
    logger.info("Label distribution (full):\n%s", df["label"].value_counts().to_string())

    # ---- balance ----
    df = _balance_dataset(df)

    # ---- features ----
    feature_cols = _select_feature_cols(df)
    if not feature_cols:
        raise ValueError("No feature columns found. Run feature_engineering.py first.")
    logger.info("Using %d feature columns.", len(feature_cols))

    X = df[feature_cols].fillna(0).astype(float)
    y = df["label"]

    # ---- train/test split ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    logger.info("Train: %d rows | Test: %d rows", len(X_train), len(X_test))

    # ---- encode for SMOTE ----
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()

    # Fit only on labels actually present in training data
    present_labels = sorted(y_train.unique())
    le.fit(present_labels)

    y_train_enc = le.transform(y_train)

    # ---- SMOTE ----
    X_train_np, y_train_np = _apply_smote(X_train.values, y_train_enc)

    # ---- rebuild train_df for FaultPredictor.train() ----
    train_df = pd.DataFrame(X_train_np, columns=feature_cols)
    train_df["label"] = le.inverse_transform(y_train_np.astype(int))

    # ---- train ----
    predictor = FaultPredictor()
    predictor.train(train_df)

    # ---- evaluate ----
    logger.info("Evaluating on held-out test set …")
    test_df = X_test.copy()
    test_df["label"] = y_test.values
    scored = predictor.predict_batch(test_df)

    # Use threshold-adjusted labels for evaluation
    # Anything predicted as non-normal with prob < 0.15 → call it normal
    scored["eval_label"] = scored.apply(
        lambda r: r["pred_fault_category"] if r["pred_probability"] >= 0.15 else "normal",
        axis=1,
    )

    print("\n" + "=" * 60)
    print("Classification Report (multi-class LightGBM)")
    print("=" * 60)
    print(classification_report(
        y_test,
        scored["eval_label"],
        labels=present_labels,
        zero_division=0,
    ))

    # Show probability distribution
    print("Predicted probability distribution:")
    bins = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    hist = pd.cut(scored["pred_probability"], bins=bins).value_counts().sort_index()
    print(hist.to_string())
    print()

    logger.info("Training complete. Model saved to output/fault_model/")


if __name__ == "__main__":
    main()