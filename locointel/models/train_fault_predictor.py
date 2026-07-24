"""
LocoIntel — train_fault_predictor.py
Trains the LightGBM fault predictor on feature-engineered signal data.

v2 changes
----------
- Loads from SIGNAL_PARQUET_DIR (partitioned Parquet, last TRAINING_DAYS)
  instead of flat features.parquet.
- Only 6 operational fault categories are trained — "other" and all
  dropped categories are excluded entirely.
- Only MOVING rows are used: stationary pre-fault patterns don't
  reflect running fault precursors (62% of data is stationary).
- SMOTE applied only if minority class has ≥ SMOTE_MIN samples.
- Classification report prints per-category F1 for the 6 classes.

Usage
-----
    python train_fault_predictor.py
    python train_fault_predictor.py --days 60
    python train_fault_predictor.py --loco 31604   # single-loco debug
"""

import sys
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import argparse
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
    from config.settings import SIGNAL_PARQUET_DIR, OUTPUT_DIR
except ImportError:
    OUTPUT_DIR         = os.path.join(_ROOT, "output")
    SIGNAL_PARQUET_DIR = os.path.join(OUTPUT_DIR, "signal_partitions")

from models.fault_predictor import FaultPredictor, _select_feature_cols
from models.fault_categories import (
    FAULT_LABELS, TRAINING_FAULT_LABELS, categorise_fault, is_training_fault,
)
from models.operational_config import add_operational_context

# ── Config ────────────────────────────────────────────────────
RANDOM_STATE  = 42
TEST_SIZE     = 0.20
TRAINING_DAYS = 30    # load last N days from parquet
NORMAL_CAP    = 5000  # max normal rows (prevents overwhelming fault rows)
SMOTE_MIN     = 10    # skip SMOTE if smallest class has < this many samples


# ════════════════════════════════════════════════════════════
#  DATA LOADING
# ════════════════════════════════════════════════════════════

def _load_partitioned(loco_filter: str = None, days: int = TRAINING_DAYS) -> pd.DataFrame:
    """
    Load feature-engineered data from SIGNAL_PARQUET_DIR.
    Returns last `days` days of data. Only moving rows included.
    """
    parquet_dir = Path(SIGNAL_PARQUET_DIR)
    if not parquet_dir.exists():
        raise FileNotFoundError(
            f"SIGNAL_PARQUET_DIR not found: {parquet_dir}. "
            "Run the ETL pipeline first."
        )

    loco_dirs = sorted([
        p for p in parquet_dir.iterdir()
        if p.is_dir() and p.name.startswith("locoid=")
    ])
    if not loco_dirs:
        raise FileNotFoundError(
            f"No locoid= partitions found in {parquet_dir}."
        )

    if loco_filter:
        loco_dirs = [p for p in loco_dirs if loco_filter in p.name]
        if not loco_dirs:
            raise FileNotFoundError(f"No partition for loco {loco_filter}")

    frames = []
    for loco_dir in loco_dirs:
        locoid = loco_dir.name.replace("locoid=", "")
        try:
            df = pd.read_parquet(loco_dir)
            df["devicetime"] = pd.to_datetime(df["devicetime"], errors="coerce")

            # Cut to last `days`
            cutoff = df["devicetime"].max() - pd.Timedelta(days=days)
            df = df[df["devicetime"] >= cutoff]

            # Only moving rows — stationary pre-fault patterns are noise
            ctx = add_operational_context(df)
            df  = ctx[ctx["_moving"] & ~ctx["_suppress_all"]].copy()

            if not df.empty:
                frames.append(df)
                logger.info(
                    f"  Loco {locoid}: {len(df):,} moving rows loaded"
                )
        except Exception as e:
            logger.warning(f"  Loco {locoid}: load failed — {e}")

    if not frames:
        raise ValueError("No usable data loaded from any loco partition.")

    combined = pd.concat(frames, ignore_index=True)
    logger.info(
        f"Loaded {len(combined):,} moving rows | "
        f"{combined['locoid'].nunique()} locos"
    )
    return combined


# ════════════════════════════════════════════════════════════
#  LABEL BUILDING
# ════════════════════════════════════════════════════════════

def _build_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remap labels to the 6 operational fault categories.
    Rows with label == "other" or dropped categories are excluded.
    """
    if "label" not in df.columns:
        raise ValueError(
            "'label' column not found. "
            "Ensure ETL pipeline ran with fault labeling."
        )
    df = df.copy()

    # Remap using fault_categories for any label not already clean
    has_code = "fault_label_id" in df.columns or "matched_fault_id" in df.columns
    has_text = "matched_fault_text" in df.columns
    code_col = next(
        (c for c in ("fault_label_id", "matched_fault_id") if c in df.columns),
        None,
    )

    def remap(row):
        lbl = str(row.get("label", "normal"))
        if lbl == "normal":
            return "normal"
        # Try to get more specific from fault code/text
        code = row.get(code_col) if code_col else None
        text = row.get("matched_fault_text") if has_text else None
        cat  = categorise_fault(errorinfo2=code, fault_text=text)
        # Use remapped only if it's one of the 6 operational categories
        if cat in TRAINING_FAULT_LABELS:
            return cat
        # Fall back to original label if it's already in training set
        if lbl in TRAINING_FAULT_LABELS:
            return lbl
        return "other"

    logger.info("Remapping labels to 6 operational fault categories …")
    df["label"] = df.apply(remap, axis=1)

    # Exclude "other" — not trained
    before = len(df)
    df = df[df["label"] != "other"].reset_index(drop=True)
    logger.info(
        f"  Excluded {before - len(df):,} 'other' rows | "
        f"{len(df):,} rows remain"
    )

    dist = df["label"].value_counts()
    logger.info("Label distribution after remap:\n%s", dist.to_string())
    return df


# ════════════════════════════════════════════════════════════
#  BALANCING
# ════════════════════════════════════════════════════════════

def _balance_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cap normal rows at NORMAL_CAP; keep ALL fault rows.
    This prevents normal rows drowning fault signal.
    """
    normal = df[df["label"] == "normal"]
    faults = df[df["label"] != "normal"]

    n_keep = min(len(normal), NORMAL_CAP)
    normal_sampled = normal.sample(n=n_keep, random_state=RANDOM_STATE)

    balanced = pd.concat([faults, normal_sampled]).sample(
        frac=1, random_state=RANDOM_STATE
    ).reset_index(drop=True)

    logger.info(
        "Balanced dataset: %d rows\n%s",
        len(balanced),
        balanced["label"].value_counts().to_string(),
    )
    return balanced


# ════════════════════════════════════════════════════════════
#  SMOTE
# ════════════════════════════════════════════════════════════

def _apply_smote(
    X_train: np.ndarray, y_train: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    try:
        from imblearn.over_sampling import SMOTE
        from collections import Counter

        counts    = Counter(y_train)
        min_count = min(counts.values())

        if min_count < SMOTE_MIN:
            logger.warning(
                "Skipping SMOTE — smallest class has %d samples (need %d).",
                min_count, SMOTE_MIN,
            )
            return X_train, y_train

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


# ════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════

def main(args) -> None:
    logger.info("=" * 60)
    logger.info("  LocoIntel Fault Predictor Training")
    logger.info("=" * 60)

    # ── Load ──────────────────────────────────────────────────
    df = _load_partitioned(loco_filter=args.loco, days=args.days)

    # ── Labels ────────────────────────────────────────────────
    df = _build_labels(df)

    # Sanity: need at least 2 fault categories to train
    fault_rows = df[df["label"] != "normal"]
    present_faults = fault_rows["label"].unique().tolist()
    if len(present_faults) < 2:
        logger.error(
            "Only %d fault category present: %s. "
            "Need ≥2 to train multi-class model. "
            "Try --days %d to include more history.",
            len(present_faults), present_faults, args.days * 2,
        )
        sys.exit(1)

    # ── Balance ───────────────────────────────────────────────
    df = _balance_dataset(df)

    # ── Features ──────────────────────────────────────────────
    feature_cols = _select_feature_cols(df)
    if not feature_cols:
        raise ValueError(
            "No feature columns found. "
            "Ensure ETL pipeline ran with feature engineering."
        )
    logger.info("Feature columns: %d", len(feature_cols))

    X = df[feature_cols].fillna(0).astype(float)
    y = df["label"]

    # ── Train/test split ──────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = TEST_SIZE,
        random_state = RANDOM_STATE,
        stratify     = y,
    )
    logger.info("Train: %d | Test: %d", len(X_train), len(X_test))

    # ── Encode for SMOTE ──────────────────────────────────────
    from sklearn.preprocessing import LabelEncoder
    le             = LabelEncoder()
    present_labels = sorted(y_train.unique())
    le.fit(present_labels)
    y_train_enc = le.transform(y_train)

    # ── SMOTE ─────────────────────────────────────────────────
    X_train_np, y_train_np = _apply_smote(X_train.values, y_train_enc)

    # ── Rebuild train_df for FaultPredictor.train() ───────────
    train_df         = pd.DataFrame(X_train_np, columns=feature_cols)
    train_df["label"] = le.inverse_transform(y_train_np.astype(int))

    # ── Train ─────────────────────────────────────────────────
    predictor = FaultPredictor()
    predictor.train(train_df)

    # ── Evaluate ──────────────────────────────────────────────
    logger.info("Evaluating on held-out test set …")
    test_df          = X_test.copy()
    test_df["label"] = y_test.values
    scored           = predictor.predict_batch(test_df)

    # Anything < 0.15 probability → call it normal (conservative threshold)
    scored["eval_label"] = scored.apply(
        lambda r: r["pred_fault_category"]
        if r["pred_probability"] >= 0.15
        else "normal",
        axis=1,
    )

    print("\n" + "=" * 60)
    print("Classification Report — 6-Category Fault Predictor")
    print("=" * 60)
    print(classification_report(
        y_test,
        scored["eval_label"],
        labels   = present_labels,
        zero_division = 0,
    ))

    print("Predicted probability distribution:")
    bins = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    hist = pd.cut(scored["pred_probability"], bins=bins).value_counts().sort_index()
    print(hist.to_string())
    print()

    logger.info(
        "Training complete. Model saved to %s/fault_model/",
        OUTPUT_DIR,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LocoIntel Fault Predictor — Training Script"
    )
    parser.add_argument(
        "--days", type=int, default=TRAINING_DAYS,
        help=f"Days of history to train on (default: {TRAINING_DAYS})",
    )
    parser.add_argument(
        "--loco", type=str, default=None,
        help="Debug: train on single locoid only",
    )
    args = parser.parse_args()
    main(args)