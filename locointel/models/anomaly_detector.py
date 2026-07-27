# ============================================================
#  LocoIntel — models/anomaly_detector.py
#  Phase 4: LSTM Autoencoder for anomaly detection
#
#  Architecture:
#    Input (window × n_features)
#      → LSTM Encoder  (128 → 64 hidden)
#      → Bottleneck    (latent representation)
#      → LSTM Decoder  (64 → 128 hidden)
#      → Linear output (reconstruct input)
#
#  Anomaly score = reconstruction error (MSE per sensor)
#  Threshold     = mean + 3*std on validation normal data
# ============================================================

import numpy as np
import pandas as pd
import logging
import json
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ── Sensor groups used for anomaly detection ─────────────────
ANOMALY_SENSOR_GROUPS = {
    "thermal": [
        "xtempmotor1_2", "xtempmotor2_2", "xtempmotor3_2",
        "xatmp1oeltr_2", "xatmp2oeltr_2",
    ],
    "electrical": [
        "xu_battery", "xuprim_1", "xiprim_1",
        "nsc1_xafun", "nsc2_xafun",
    ],
    "braking": [
        "xadrucktr_2", "xadrucksr_2", "xprautobkln",
        "mprswemgbk", "mparkbkapp",
    ],
    "traction": [
        "ltedemand", "lbedemand", "gpsspeed",
        "mtrcctract1", "mtrcctract2",
    ],
}

ALL_ANOMALY_SENSORS = [s for sensors in ANOMALY_SENSOR_GROUPS.values() for s in sensors]

SENSOR_LABELS = {
    "xtempmotor1_2":  "Motor 1 Temp",
    "xtempmotor2_2":  "Motor 2 Temp",
    "xtempmotor3_2":  "Motor 3 Temp",
    "xatmp1oeltr_2":  "Transformer 1 Temp",
    "xatmp2oeltr_2":  "Transformer 2 Temp",
    "xu_battery":     "Battery Voltage",
    "xuprim_1":       "Primary Voltage",
    "xiprim_1":       "Primary Current",
    "nsc1_xafun":     "Frequency SC1",
    "nsc2_xafun":     "Frequency SC2",
    "xadrucktr_2":    "Brake Pressure TR",
    "xadrucksr_2":    "Brake Pressure SR",
    "xprautobkln":    "Auto Brake Pressure",
    "mprswemgbk":     "Emergency Brake",
    "mparkbkapp":     "Park Brake",
    "ltedemand":      "Traction Demand",
    "lbedemand":      "Braking Demand",
    "gpsspeed":       "GPS Speed",
    "mtrcctract1":    "Motor Contactor 1",
    "mtrcctract2":    "Motor Contactor 2",
}

# ── Subsystem → fault category mapping (for anomaly store) ────
SUBSYSTEM_TO_FAULT = {
    "thermal":    "cooling_fault",
    "electrical": "power_fault",
    "braking":    "braking_fault",
    "traction":   "traction_fault",
}

# ── Subsystem display metadata ────────────────────────────────
SUBSYSTEM_META = {
    "thermal":    {"icon": "", "label": "Thermal / Cooling",  "color": "#fb923c"},
    "electrical": {"icon": "",  "label": "Electrical / Power", "color": "#facc15"},
    "braking":    {"icon": "",  "label": "Braking System",     "color": "#c084fc"},
    "traction":   {"icon": "",  "label": "Traction System",    "color": "#34d399"},
}

WINDOW_SIZE    = 60     # 60 rows ≈ 2 minutes at 2s interval
STRIDE         = 10     # slide window every 10 rows
MODEL_DIR      = "D:/COding/Slam/SLAM PROJECT/locointel/output/anomaly_model"
SCORES_PATH    = "D:/COding/Slam/SLAM PROJECT/locointel/output/anomaly_scores.parquet"


# ════════════════════════════════════════════════════════════
#  PYTORCH MODEL
# ════════════════════════════════════════════════════════════

def _build_model(n_features: int, hidden_size: int = 64, latent_size: int = 32):
    """Build LSTM Autoencoder using PyTorch."""
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        raise ImportError("PyTorch required for anomaly detection. Run: pip install torch")

    class LSTMEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm1   = nn.LSTM(n_features, hidden_size, batch_first=True)
            self.lstm2   = nn.LSTM(hidden_size, latent_size, batch_first=True)
            self.dropout = nn.Dropout(0.2)

        def forward(self, x):
            x, _ = self.lstm1(x)
            x     = self.dropout(x)
            x, (h, _) = self.lstm2(x)
            return h.squeeze(0)   # latent vector

    class LSTMDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.repeat  = WINDOW_SIZE
            self.lstm1   = nn.LSTM(latent_size, hidden_size, batch_first=True)
            self.lstm2   = nn.LSTM(hidden_size, n_features, batch_first=True)
            self.dropout = nn.Dropout(0.2)

        def forward(self, z):
            # Repeat latent vector across time steps
            z = z.unsqueeze(1).repeat(1, self.repeat, 1)
            z, _ = self.lstm1(z)
            z = self.dropout(z)
            z, _ = self.lstm2(z)
            return z

    class LSTMAutoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = LSTMEncoder()
            self.decoder = LSTMDecoder()

        def forward(self, x):
            z    = self.encoder(x)
            x_hat = self.decoder(z)
            return x_hat

    return LSTMAutoencoder()


# ════════════════════════════════════════════════════════════
#  DATA PREPARATION
# ════════════════════════════════════════════════════════════

def prepare_sequences(
    df:           pd.DataFrame,
    scaler=None,
    fit_scaler:   bool = False,
) -> tuple:
    """
    Extract available sensor columns, normalize, build sliding windows.

    Returns:
        (sequences np.array, scaler, available_sensors list)
    """
    from sklearn.preprocessing import MinMaxScaler

    # Only use sensors that actually exist in df
    available = [s for s in ALL_ANOMALY_SENSORS if s in df.columns]
    logger.info(f"Using {len(available)}/{len(ALL_ANOMALY_SENSORS)} anomaly sensors")

    data = df[available].copy()
    data = data.ffill().fillna(0).astype(float)
    values = data.values

    # Normalize
    if fit_scaler:
        scaler = MinMaxScaler()
        values = scaler.fit_transform(values)
    elif scaler is not None:
        values = scaler.transform(values)

    # Build sliding windows
    sequences = []
    for i in range(0, len(values) - WINDOW_SIZE, STRIDE):
        sequences.append(values[i : i + WINDOW_SIZE])

    sequences = np.array(sequences, dtype=np.float32)
    logger.info(f"Built {len(sequences)} sequences of shape {sequences.shape}")
    return sequences, scaler, available


# ════════════════════════════════════════════════════════════
#  TRAINING
# ════════════════════════════════════════════════════════════

def train(
    normal_df:    pd.DataFrame,
    epochs:       int   = 30,
    batch_size:   int   = 64,
    lr:           float = 1e-3,
    val_split:    float = 0.1,
) -> dict:
    """
    Train LSTM Autoencoder on normal signal windows.

    Args:
        normal_df:  DataFrame of NORMAL operating rows only (label == "normal")
        epochs:     Training epochs
        batch_size: Batch size
        lr:         Learning rate
        val_split:  Fraction for validation

    Returns:
        dict with model, scaler, thresholds, sensor list
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset, random_split
    except ImportError:
        raise ImportError("pip install torch")

    logger.info(f"Training anomaly model | {len(normal_df):,} normal rows | {epochs} epochs")

    sequences, scaler, sensors = prepare_sequences(normal_df, fit_scaler=True)
    n_features = sequences.shape[2]

    X = torch.tensor(sequences)
    n_val   = int(len(X) * val_split)
    n_train = len(X) - n_val
    train_ds, val_ds = random_split(TensorDataset(X), [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on: {device}")

    model     = _build_model(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = model(batch)
            loss  = criterion(recon, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                recon = model(batch)
                val_loss += criterion(recon, batch).item()

        train_loss /= len(train_loader)
        val_loss   /= len(val_loader)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == epochs:
            logger.info(f"  Epoch {epoch:3d}/{epochs} | train: {train_loss:.6f} | val: {val_loss:.6f}")

    # Restore best weights
    model.load_state_dict(best_state)

    # Compute per-sensor thresholds on validation set
    model.eval()
    val_errors = []
    with torch.no_grad():
        for (batch,) in val_loader:
            batch = batch.to(device)
            recon = model(batch)
            err   = (recon - batch).pow(2).mean(dim=1).cpu().numpy()  # (B, n_features)
            val_errors.append(err)

    val_errors  = np.concatenate(val_errors, axis=0)      # (N, n_features)
    thresholds  = {}
    for i, sensor in enumerate(sensors):
        mu    = float(val_errors[:, i].mean())
        sigma = float(val_errors[:, i].std())
        thresholds[sensor] = {
            "mean":      mu,
            "std":       sigma,
            "threshold": mu + 3 * sigma,     # 3-sigma rule
        }

    # Save
    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
    torch.save(best_state, f"{MODEL_DIR}/autoencoder.pt")

    import pickle
    with open(f"{MODEL_DIR}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    with open(f"{MODEL_DIR}/thresholds.json", "w") as f:
        json.dump({"sensors": sensors, "thresholds": thresholds, "n_features": n_features}, f, indent=2)

    logger.info(f"Model saved to {MODEL_DIR}/")
    return {"model": model, "scaler": scaler, "thresholds": thresholds, "sensors": sensors}


# ════════════════════════════════════════════════════════════
#  INFERENCE
# ════════════════════════════════════════════════════════════

def load_model() -> Optional[dict]:
    """Load saved model, scaler, and thresholds from disk."""
    try:
        import torch
        import pickle

        with open(f"{MODEL_DIR}/thresholds.json") as f:
            meta = json.load(f)

        sensors    = meta["sensors"]
        n_features = meta["n_features"]

        model = _build_model(n_features)
        model.load_state_dict(torch.load(f"{MODEL_DIR}/autoencoder.pt", map_location="cpu"))
        model.eval()

        with open(f"{MODEL_DIR}/scaler.pkl", "rb") as f:
            scaler = pickle.load(f)

        logger.info(f"Anomaly model loaded | {n_features} features | {len(sensors)} sensors")
        return {"model": model, "scaler": scaler,
                "thresholds": meta["thresholds"], "sensors": sensors}
    except Exception as e:
        logger.warning(f"Could not load anomaly model: {e}")
        return None


def score_dataframe(df: pd.DataFrame, model_artifacts: dict) -> pd.DataFrame:
    """
    Score every row in df for anomalies.

    Adds columns per sensor:
      - {sensor}_recon_error  (reconstruction error)
      - {sensor}_is_anomaly   (bool)
    And composite columns:
      - anomaly_score         (max error across sensors, normalized 0-1)
      - anomaly_flag          (any sensor above threshold)
      - subsystem_anomaly_*   (per-subsystem composite score)

    Returns:
        df with anomaly columns added
    """
    try:
        import torch
    except ImportError:
        raise ImportError("pip install torch")

    model      = model_artifacts["model"]
    scaler     = model_artifacts["scaler"]
    thresholds = model_artifacts["thresholds"]
    sensors    = model_artifacts["sensors"]

    # Prepare full sequence
    sequences, _, _ = prepare_sequences(df, scaler=scaler, fit_scaler=False)
    if len(sequences) == 0:
        logger.warning("No sequences built — dataframe too short")
        return df

    df = df.copy()
    n  = len(df)

    # Initialize output arrays
    recon_errors = {s: np.full(n, np.nan) for s in sensors}
    is_anomaly   = {s: np.zeros(n, dtype=bool) for s in sensors}

    X = torch.tensor(sequences)
    with torch.no_grad():
        recon  = model(X).numpy()         # (N_windows, WINDOW_SIZE, n_features)
        errors = (recon - sequences) ** 2 # MSE per timestep per sensor

    # Map window errors back to original row indices
    row_errors = {i: [] for i in range(n)}
    win_idx = 0
    for i in range(0, n - WINDOW_SIZE, STRIDE):
        for t in range(WINDOW_SIZE):
            row_errors[i + t].append(errors[win_idx, t, :])
        win_idx += 1

    for row_i, err_list in row_errors.items():
        if not err_list:
            continue
        mean_err = np.mean(err_list, axis=0)
        for j, sensor in enumerate(sensors):
            recon_errors[sensor][row_i] = mean_err[j]
            thresh = thresholds[sensor]["threshold"]
            is_anomaly[sensor][row_i] = mean_err[j] > thresh

    # Add columns to df
    for sensor in sensors:
        df[f"{sensor}_recon_error"] = recon_errors[sensor]
        df[f"{sensor}_is_anomaly"]  = is_anomaly[sensor]

    # Composite anomaly score (max normalized error across all sensors)
    max_thresholds = np.array([thresholds[s]["threshold"] for s in sensors])
    all_errors     = np.column_stack([recon_errors[s] for s in sensors])
    normalized     = all_errors / np.where(max_thresholds > 0, max_thresholds, 1)
    df["anomaly_score"] = np.nanmax(normalized, axis=1)
    df["anomaly_flag"]  = np.any(
        np.column_stack([is_anomaly[s] for s in sensors]), axis=1
    )

    # Per-subsystem composite anomaly scores
    for subsys, subsys_sensors in ANOMALY_SENSOR_GROUPS.items():
        valid = [s for s in subsys_sensors if s in sensors]
        if valid:
            subsys_errs = np.column_stack([recon_errors[s] for s in valid])
            subsys_thresh = np.array([thresholds[s]["threshold"] for s in valid])
            normalized_sub = subsys_errs / np.where(subsys_thresh > 0, subsys_thresh, 1)
            df[f"anomaly_{subsys}"] = np.nanmean(normalized_sub, axis=1).clip(0, 1)
        else:
            df[f"anomaly_{subsys}"] = 0.0

    logger.info(f"Scored {n:,} rows | anomaly rate: {df['anomaly_flag'].mean():.1%}")
    return df
