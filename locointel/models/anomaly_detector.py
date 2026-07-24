"""
LocoIntel — models/anomaly_detector.py
LSTM Autoencoder for anomaly detection.

Architecture:
    Input (window × n_features)
      → LSTM Encoder  (64 → 32 hidden)   [reduced for 3050 6GB VRAM]
      → Bottleneck    (latent 16)
      → LSTM Decoder  (32 → 64 hidden)
      → Linear output (reconstruct input)

Anomaly score = reconstruction error (MSE per sensor).
Threshold     = mean + 3*std on validation normal data.

Sensor scope (v2)
-----------------
Removed the "braking" group entirely — brake pressure sensors generate
constant anomalies when stationary (62% of rows) and add noise.
Kept: thermal, electrical, traction + pantograph pressure.
These directly correspond to the 6 retained fault categories.

GPU notes (RTX 3050 6GB)
--------------------------
- WINDOW_SIZE=30 (was 60): halves sequence memory, fits comfortably
- BATCH_SIZE_GPU=128: safe for 6GB with 20 sensors × 30 steps
- Mixed-precision (torch.cuda.amp) cuts VRAM ~40%
- score_dataframe() processes in ROW_BATCH_SIZE chunks to avoid OOM
"""

import numpy as np
import pandas as pd
import logging
import json
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ── Sensor groups (v2 — braking removed) ─────────────────────
ANOMALY_SENSOR_GROUPS = {
    "thermal": [
        "xtempmotor1_2", "xtempmotor2_2", "xtempmotor3_2",
        "xatmp1oeltr_2", "xatmp2oeltr_2",
    ],
    "electrical": [
        "xu_battery", "xuprim_1", "xiprim_1",
        # nsc1/2_xafun removed — AC frequency noise, no operational value
    ],
    "traction": [
        "ltedemand", "lbedemand", "gpsspeed",
        "mtrcctract1", "mtrcctract2",
    ],
    "pantograph": [
        # Pantograph pressure is critical for pantograph_fault detection
        "xpn_1", "xpn_2",
    ],
}

ALL_ANOMALY_SENSORS = [s for sensors in ANOMALY_SENSOR_GROUPS.values() for s in sensors]

SENSOR_LABELS = {
    "xtempmotor1_2": "Motor 1 Temp",
    "xtempmotor2_2": "Motor 2 Temp",
    "xtempmotor3_2": "Motor 3 Temp",
    "xatmp1oeltr_2": "Transformer 1 Temp",
    "xatmp2oeltr_2": "Transformer 2 Temp",
    "xu_battery":    "Battery Voltage",
    "xuprim_1":      "Primary Voltage",
    "xiprim_1":      "Primary Current",
    "ltedemand":     "Traction Demand",
    "lbedemand":     "Braking Demand",
    "gpsspeed":      "GPS Speed",
    "mtrcctract1":   "Motor Contactor 1",
    "mtrcctract2":   "Motor Contactor 2",
    "xpn_1":         "Pantograph Pressure 1",
    "xpn_2":         "Pantograph Pressure 2",
}

# Subsystem → fault category (for anomaly_store display)
SUBSYSTEM_TO_FAULT = {
    "thermal":    "traction_fault",   # motor overtemp → traction degradation
    "electrical": "vcb_fault",        # voltage deviation → VCB trip risk
    "traction":   "traction_fault",
    "pantograph": "pantograph_fault",
}

SUBSYSTEM_META = {
    "thermal":    {"icon": "🌡️", "label": "Thermal",    "color": "#fb923c"},
    "electrical": {"icon": "⚡",  "label": "Electrical", "color": "#facc15"},
    "traction":   {"icon": "⚙️",  "label": "Traction",  "color": "#34d399"},
    "pantograph": {"icon": "🔌",  "label": "Pantograph","color": "#818cf8"},
}

WINDOW_SIZE    = 30       # 30 rows ≈ 1 min at 2s — halved for 6GB VRAM
STRIDE         = 5        # slide every 5 rows
MODEL_DIR      = "output/anomaly_model"
SCORES_PATH    = "output/anomaly_scores.parquet"

# GPU scoring: process this many rows at a time to avoid OOM
ROW_BATCH_SIZE = 50_000


# ════════════════════════════════════════════════════════════
#  PYTORCH MODEL
# ════════════════════════════════════════════════════════════

def _build_model(n_features: int, hidden_size: int = 64, latent_size: int = 16):
    """
    Build LSTM Autoencoder.
    Hidden/latent sizes reduced vs original (128→64, 64→32) to fit 3050 6GB.
    """
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        raise ImportError("PyTorch required. Run: pip install torch")

    class LSTMEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm1   = nn.LSTM(n_features, hidden_size, batch_first=True)
            self.lstm2   = nn.LSTM(hidden_size, latent_size, batch_first=True)
            self.dropout = nn.Dropout(0.2)

        def forward(self, x):
            x, _      = self.lstm1(x)
            x         = self.dropout(x)
            _, (h, _) = self.lstm2(x)
            return h.squeeze(0)

    class LSTMDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm1   = nn.LSTM(latent_size, hidden_size, batch_first=True)
            self.lstm2   = nn.LSTM(hidden_size, n_features, batch_first=True)
            self.dropout = nn.Dropout(0.2)

        def forward(self, z):
            z = z.unsqueeze(1).repeat(1, WINDOW_SIZE, 1)
            z, _ = self.lstm1(z)
            z    = self.dropout(z)
            z, _ = self.lstm2(z)
            return z

    class LSTMAutoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = LSTMEncoder()
            self.decoder = LSTMDecoder()

        def forward(self, x):
            return self.decoder(self.encoder(x))

    return LSTMAutoencoder()


# ════════════════════════════════════════════════════════════
#  DATA PREPARATION
# ════════════════════════════════════════════════════════════

def prepare_sequences(
    df:         pd.DataFrame,
    scaler=None,
    fit_scaler: bool = False,
) -> tuple:
    """
    Extract available sensor columns, normalize, build sliding windows.

    Returns: (sequences np.array shape (N, WINDOW_SIZE, n_features),
              scaler, available_sensors list)
    """
    from sklearn.preprocessing import MinMaxScaler

    available = [s for s in ALL_ANOMALY_SENSORS if s in df.columns]
    if not available:
        raise ValueError(
            f"No anomaly sensors found in df. "
            f"Expected some of: {ALL_ANOMALY_SENSORS}"
        )
    logger.info(f"Anomaly sensors: {len(available)}/{len(ALL_ANOMALY_SENSORS)} available")

    data   = df[available].ffill().fillna(0).astype(float)
    values = data.values

    if fit_scaler:
        scaler = MinMaxScaler()
        values = scaler.fit_transform(values)
    elif scaler is not None:
        values = scaler.transform(values)

    sequences = [
        values[i: i + WINDOW_SIZE]
        for i in range(0, len(values) - WINDOW_SIZE, STRIDE)
    ]
    sequences = np.array(sequences, dtype=np.float32)
    logger.info(f"Built {len(sequences):,} sequences shape={sequences.shape}")
    return sequences, scaler, available


# ════════════════════════════════════════════════════════════
#  TRAINING
# ════════════════════════════════════════════════════════════

def train(
    normal_df:  pd.DataFrame,
    epochs:     int   = 30,
    batch_size: int   = 128,    # GPU default; caller may override for CPU
    lr:         float = 1e-3,
    val_split:  float = 0.1,
) -> dict:
    """
    Train LSTM Autoencoder on normal signal windows.

    Uses torch.cuda.amp mixed precision when GPU is available (saves ~40% VRAM).
    Best checkpoint is saved; training resumes from there if run again.

    Args:
        normal_df:  DataFrame of NORMAL operating rows only (label == "normal"
                    AND _moving == True — stationary rows excluded upstream).
        epochs:     Training epochs.
        batch_size: 128 works on 3050 6GB with WINDOW_SIZE=30, ~15 sensors.
                    Reduce to 64 if OOM.
        lr:         Learning rate.
        val_split:  Fraction for validation.

    Returns: dict {model, scaler, thresholds, sensors}
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset, random_split
    except ImportError:
        raise ImportError("pip install torch")

    logger.info(
        f"Anomaly training | {len(normal_df):,} normal rows | "
        f"epochs={epochs} | batch={batch_size}"
    )

    sequences, scaler, sensors = prepare_sequences(normal_df, fit_scaler=True)
    if len(sequences) < 100:
        raise ValueError(
            f"Too few sequences ({len(sequences)}) — need ≥100. "
            "Check that normal_df has enough moving rows."
        )
    n_features = sequences.shape[2]

    X       = torch.tensor(sequences)
    n_val   = max(1, int(len(X) * val_split))
    n_train = len(X) - n_val
    train_ds, val_ds = random_split(TensorDataset(X), [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training device: {device}")
    if device.type == "cuda":
        logger.info(
            f"  GPU: {torch.cuda.get_device_name(0)} | "
            f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
        )

    model     = _build_model(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=3, factor=0.5, min_lr=1e-5
    )

    # Mixed precision for GPU (saves ~40% VRAM on 3050)
    use_amp   = device.type == "cuda"
    scaler_mp = torch.cuda.amp.GradScaler() if use_amp else None

    best_val_loss = float("inf")
    best_state    = None
    model_path    = Path(MODEL_DIR) / "autoencoder.pt"

    for epoch in range(1, epochs + 1):
        # ── Train ────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for (batch,) in train_loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.cuda.amp.autocast():
                    recon = model(batch)
                    loss  = criterion(recon, batch)
                scaler_mp.scale(loss).backward()
                scaler_mp.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler_mp.step(optimizer)
                scaler_mp.update()
            else:
                recon = model(batch)
                loss  = criterion(recon, batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            train_loss += loss.item()

        # ── Validate ─────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device, non_blocking=True)
                if use_amp:
                    with torch.cuda.amp.autocast():
                        recon = model(batch)
                else:
                    recon = model(batch)
                val_loss += criterion(recon, batch).item()

        train_loss /= len(train_loader)
        val_loss   /= len(val_loader)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == epochs:
            logger.info(
                f"  Epoch {epoch:3d}/{epochs} | "
                f"train: {train_loss:.6f} | val: {val_loss:.6f}"
            )

    # Restore best weights
    model.load_state_dict(best_state)
    model.eval()

    # ── Per-sensor thresholds on validation set ───────────────
    val_errors = []
    with torch.no_grad():
        for (batch,) in val_loader:
            batch = batch.to(device, non_blocking=True)
            recon = model(batch)
            err   = (recon - batch).pow(2).mean(dim=1).cpu().numpy()  # (B, n_features)
            val_errors.append(err)

    val_errors = np.concatenate(val_errors, axis=0)
    thresholds = {}
    for i, sensor in enumerate(sensors):
        mu    = float(val_errors[:, i].mean())
        sigma = float(val_errors[:, i].std())
        thresholds[sensor] = {
            "mean":      mu,
            "std":       sigma,
            "threshold": mu + 3 * sigma,
        }

    # ── Save ─────────────────────────────────────────────────
    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
    torch.save(best_state, model_path)

    import pickle
    with open(Path(MODEL_DIR) / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(Path(MODEL_DIR) / "thresholds.json", "w") as f:
        json.dump(
            {"sensors": sensors, "thresholds": thresholds, "n_features": n_features},
            f, indent=2,
        )

    logger.info(
        f"Anomaly model saved to {MODEL_DIR}/ | "
        f"best val loss: {best_val_loss:.6f}"
    )
    return {"model": model, "scaler": scaler, "thresholds": thresholds, "sensors": sensors}


# ════════════════════════════════════════════════════════════
#  LOAD MODEL
# ════════════════════════════════════════════════════════════

def load_model() -> Optional[dict]:
    """Load saved model, scaler, and thresholds from disk."""
    try:
        import torch
        import pickle

        meta_path = Path(MODEL_DIR) / "thresholds.json"
        if not meta_path.exists():
            logger.warning(f"No anomaly model at {MODEL_DIR}/")
            return None

        with open(meta_path) as f:
            meta = json.load(f)

        sensors    = meta["sensors"]
        n_features = meta["n_features"]

        model = _build_model(n_features)
        state = torch.load(
            Path(MODEL_DIR) / "autoencoder.pt",
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state)
        model.eval()

        with open(Path(MODEL_DIR) / "scaler.pkl", "rb") as f:
            scaler = pickle.load(f)

        logger.info(f"Anomaly model loaded | {n_features} features | {len(sensors)} sensors")
        return {
            "model":      model,
            "scaler":     scaler,
            "thresholds": meta["thresholds"],
            "sensors":    sensors,
        }
    except Exception as e:
        logger.warning(f"Could not load anomaly model: {e}")
        return None


# ════════════════════════════════════════════════════════════
#  INFERENCE — streaming, GPU-safe
# ════════════════════════════════════════════════════════════

def score_dataframe(
    df:               pd.DataFrame,
    model_artifacts:  dict,
    row_batch_size:   int = ROW_BATCH_SIZE,
) -> pd.DataFrame:
    """
    Score every row in df for anomalies. Processes in chunks of
    row_batch_size to avoid GPU OOM on 3050 6GB.

    Per-row output columns added:
        {sensor}_recon_error  — reconstruction error (float)
        {sensor}_is_anomaly   — bool
        anomaly_score         — max normalized error 0–∞ (clipped at 3)
        anomaly_flag          — any sensor above threshold
        anomaly_{subsystem}   — per-subsystem composite (0–1)
    """
    try:
        import torch
    except ImportError:
        raise ImportError("pip install torch")

    model      = model_artifacts["model"]
    scaler     = model_artifacts["scaler"]
    thresholds = model_artifacts["thresholds"]
    sensors    = model_artifacts["sensors"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = model.to(device)
    model.eval()

    n = len(df)
    recon_errors = {s: np.full(n, np.nan, dtype=np.float32) for s in sensors}
    is_anomaly   = {s: np.zeros(n, dtype=bool)              for s in sensors}

    # ── Process in chunks to stay within 6GB VRAM ────────────
    for chunk_start in range(0, n, row_batch_size):
        chunk_end = min(chunk_start + row_batch_size, n)
        chunk_df  = df.iloc[chunk_start:chunk_end]

        try:
            sequences, _, _ = prepare_sequences(chunk_df, scaler=scaler, fit_scaler=False)
        except ValueError:
            continue

        if len(sequences) == 0:
            continue

        chunk_n    = len(chunk_df)
        row_errs_c = {i: [] for i in range(chunk_n)}

        X = torch.tensor(sequences).to(device, non_blocking=True)
        with torch.no_grad():
            recon  = model(X).cpu().numpy()
            errors = (recon - sequences) ** 2   # (N_win, WINDOW_SIZE, n_feat)

        win_idx = 0
        for i in range(0, chunk_n - WINDOW_SIZE, STRIDE):
            for t in range(WINDOW_SIZE):
                row_errs_c[i + t].append(errors[win_idx, t, :])
            win_idx += 1

        for local_i, err_list in row_errs_c.items():
            global_i = chunk_start + local_i
            if not err_list:
                continue
            mean_err = np.mean(err_list, axis=0)
            for j, sensor in enumerate(sensors):
                recon_errors[sensor][global_i] = mean_err[j]
                is_anomaly[sensor][global_i]   = (
                    mean_err[j] > thresholds[sensor]["threshold"]
                )

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ── Add columns to df ─────────────────────────────────────
    df = df.copy()
    for sensor in sensors:
        df[f"{sensor}_recon_error"] = recon_errors[sensor]
        df[f"{sensor}_is_anomaly"]  = is_anomaly[sensor]

    # Composite anomaly score (max normalized, clipped at 3)
    max_thresholds = np.array([thresholds[s]["threshold"] for s in sensors])
    all_errors     = np.column_stack([recon_errors[s] for s in sensors])
    normalized     = all_errors / np.where(max_thresholds > 0, max_thresholds, 1.0)
    df["anomaly_score"] = np.nanmax(normalized, axis=1).clip(0, 3)
    df["anomaly_flag"]  = np.any(
        np.column_stack([is_anomaly[s] for s in sensors]), axis=1
    )

    # Per-subsystem composite (0–1)
    for subsys, subsys_sensors in ANOMALY_SENSOR_GROUPS.items():
        valid = [s for s in subsys_sensors if s in sensors]
        if valid:
            subsys_errs   = np.column_stack([recon_errors[s] for s in valid])
            subsys_thresh = np.array([thresholds[s]["threshold"] for s in valid])
            norm_sub      = subsys_errs / np.where(subsys_thresh > 0, subsys_thresh, 1.0)
            df[f"anomaly_{subsys}"] = np.nanmean(norm_sub, axis=1).clip(0, 1)
        else:
            df[f"anomaly_{subsys}"] = 0.0

    flag_rate = df["anomaly_flag"].mean()
    logger.info(f"Scored {n:,} rows | anomaly rate: {flag_rate:.1%} | device: {device}")
    return df