# -*- coding: utf-8 -*-
"""
model_runner.py
เพิ่มระบบ logging รวมศูนย์แบบเดียวกับ run_models.py
(ไม่แตะ logic เดิม 100%)
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import datetime
import sys

# ===== import logger กลาง =====
try:
    from run_models import get_logger_instance
    log = get_logger_instance()
except Exception:
    import logging
    log = logging.getLogger("model_runner")
    if not log.handlers:
        log.setLevel(logging.INFO)
        fh_dir = Path("/app/data/logs") / datetime.date.today().strftime("%Y/%m/%d")
        fh_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(fh_dir / "model_runner.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s - [%(levelname)s] %(message)s",
                                          datefmt="%Y-%m-%d %H:%M:%S"))
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter("%(asctime)s - [%(levelname)s] %(message)s",
                                          datefmt="%Y-%m-%d %H:%M:%S"))
        log.addHandler(fh)
        log.addHandler(sh)

# ===== ฟีเจอร์ TS (10 ช่อง) =====
TS_FEATURES = [
    "dri_score","dri_level","dri_mean","dri_max","dri_min","dri_median","dri_majority",
    "EVI","SMAP","CHIRPS"
]

# ===== สถาปัตยกรรมให้ตรงกับ v2 (สำหรับ state_dict) =====
class MultiInputGRU(nn.Module):
    def __init__(self, crop_features: int, critical_features: int, static_features_size: int,
                 hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.gru_crop = nn.GRU(input_size=crop_features, hidden_size=hidden_size,
                               num_layers=num_layers, batch_first=True)
        self.gru_critical = nn.GRU(input_size=critical_features, hidden_size=hidden_size,
                                   num_layers=num_layers, batch_first=True)
        combined_input_size = hidden_size * 2 + static_features_size
        self.fc_head = nn.Sequential(
            nn.Linear(combined_input_size, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x_crop, x_critical, x_static):
        _, h_crop = self.gru_crop(x_crop)
        h_crop_last = h_crop[-1]
        _, h_crit = self.gru_critical(x_critical)
        h_crit_last = h_crit[-1]
        combined = torch.cat([h_crop_last, h_crit_last, x_static], dim=1)
        out = self.fc_head(combined)
        return out.squeeze(1)


VARIANT_CONFIG = {
    "cass":   ("final_yield_prediction_model_cass.pth",   "final_scalers_cass.joblib",   "cassava"),
    "sgc":    ("final_yield_prediction_model_sgc.pth",    "final_scalers_sgc.joblib",    "sugarcane"),
    "corn1":  ("final_yield_prediction_model_corn1.pth",  "final_scalers_corn1.joblib",  "maize1"),
    "corn2":  ("final_yield_prediction_model_corn2.pth",  "final_scalers_corn2.joblib",  "maize2"),
    "rice1":  ("final_yield_prediction_model_rice1.pth",  "final_scalers_rice1.joblib",  "rice1"),
    "rice2":  ("final_yield_prediction_model_rice2.pth",  "final_scalers_rice2.joblib",  "rice2"),
}


def _have_prepared_arrays(prepared_dir: Path, crop_key: str) -> bool:
    need = [
        prepared_dir / f"X_crop_{crop_key}.npy",
        prepared_dir / f"X_critical_{crop_key}.npy",
        prepared_dir / f"X_static_{crop_key}.npy",
        prepared_dir / f"mapping_{crop_key}.csv",
    ]
    return all(p.exists() for p in need)


def _load_prepared(prepared_dir: Path, crop_key: str):
    log.info(f"📦 Loading prepared arrays for {crop_key}")
    Xc = np.load(prepared_dir / f"X_crop_{crop_key}.npy")
    Xk = np.load(prepared_dir / f"X_critical_{crop_key}.npy")
    Xs = np.load(prepared_dir / f"X_static_{crop_key}.npy")
    mapping = pd.read_csv(prepared_dir / f"mapping_{crop_key}.csv")
    return Xc, Xk, Xs, mapping


def _get_scaler(d: dict, wanted: str):
    candidates = {
        "crop":     ["crop", "scaler_crop", "x_crop", "crop_scaler"],
        "critical": ["critical", "scaler_critical", "x_critical", "critical_scaler"],
        "static":   ["static", "scaler_static", "x_static", "static_scaler"],
        "y":        ["y", "target", "scaler_y", "y_scaler", "target_scaler"],
    }[wanted]
    for k in candidates:
        if k in d:
            return d[k]
    raise KeyError(f"ไม่พบสเกลเลอร์สำหรับ '{wanted}' ใน joblib: มีคีย์ {list(d.keys())}")


def _normalize_with_loaded_scalers(loaded_scalers, Xc, Xk, Xs):
    sc_crop     = _get_scaler(loaded_scalers, "crop")
    sc_critical = _get_scaler(loaded_scalers, "critical")
    sc_static   = _get_scaler(loaded_scalers, "static")

    nc, Tc, F  = Xc.shape
    nk, Tk, Fk = Xk.shape
    if F != len(TS_FEATURES) or Fk != len(TS_FEATURES):
        raise ValueError(f"TS dims mismatch: crop={F}, critical={Fk}, expected={len(TS_FEATURES)}")
    if nc == 0 or nk == 0:
        raise ValueError("no samples after preparation (n=0)")

    Xc_norm = sc_crop.transform(Xc.reshape(-1, F)).reshape(nc, Tc, F)
    Xk_norm = sc_critical.transform(Xk.reshape(-1, F)).reshape(nk, Tk, F)
    Xs_norm = sc_static.transform(Xs)
    m = min(nc, nk, Xs_norm.shape[0])
    return Xc_norm[:m].astype(np.float32), Xk_norm[:m].astype(np.float32), Xs_norm[:m].astype(np.float32)


def _inverse_y(loaded_scalers, y_norm_1d: np.ndarray) -> np.ndarray:
    sc_y = _get_scaler(loaded_scalers, "y")
    return sc_y.inverse_transform(y_norm_1d.reshape(-1, 1)).ravel()


def _load_torch_model_flex(model_path: Path, static_dim: int) -> nn.Module:
    obj = torch.load(model_path, map_location="cpu")
    if isinstance(obj, nn.Module):
        model = obj
        model.eval()
        return model
    state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    model = MultiInputGRU(len(TS_FEATURES), len(TS_FEATURES), static_dim, hidden_size=64, num_layers=2)
    model.load_state_dict(state)
    model.eval()
    return model


def _infer_variant(prepared_dir: Path, models_dir: Path, outdir: Path, variant: str, date_name: str) -> Optional[Path]:
    model_name, scaler_name, crop_key = VARIANT_CONFIG[variant]
    log.info(f"▶️ เริ่มทำนาย variant: {variant} ({crop_key})")

    if not _have_prepared_arrays(prepared_dir, crop_key):
        log.warning(f"[SKIP:{variant}] missing prepared arrays for '{crop_key}'")
        return None

    try:
        Xc, Xk, Xs, mapping = _load_prepared(prepared_dir, crop_key)
        scalers_path = models_dir / scaler_name
        if not scalers_path.exists():
            log.error(f"[SKIP:{variant}] scaler not found: {scalers_path}")
            return None
        loaded_scalers = joblib.load(scalers_path)
        Xc_norm, Xk_norm, Xs_norm = _normalize_with_loaded_scalers(loaded_scalers, Xc, Xk, Xs)

        model_path = models_dir / model_name
        if not model_path.exists():
            log.error(f"[SKIP:{variant}] model not found: {model_path}")
            return None

        model = _load_torch_model_flex(model_path, static_dim=Xs_norm.shape[1])

        with torch.no_grad():
            tc, tk, ts = map(torch.from_numpy, (Xc_norm, Xk_norm, Xs_norm))
            y_norm = model(tc.float(), tk.float(), ts.float()).cpu().numpy().reshape(-1)
        y_pred = _inverse_y(loaded_scalers, y_norm)

        outdir.mkdir(parents=True, exist_ok=True)
        out_path = outdir / f"pred_{crop_key}_{variant}_{date_name}.csv"
        out_df = mapping.iloc[:len(y_pred)].copy()
        out_df["variant"] = variant
        out_df["prediction"] = y_pred.astype(float)
        out_df.to_csv(out_path, index=False, encoding="utf-8")

        log.info(f"[OK:{variant}] Saved result -> {out_path}")
        return out_path
    except Exception as e:
        log.error(f"[ERR:{variant}] {e}")
        return None


def infer_from_files(prepared_dir: str | Path, models_dir: str | Path, outdir: str | Path,
                     date_name: str, variants: Optional[List[str]] = None) -> Dict[str, str]:
    prepared_dir, models_dir, outdir = map(Path, (prepared_dir, models_dir, outdir))
    log.info("🧠 เริ่ม infer_from_files...")

    if variants is None:
        variants = [v for v in VARIANT_CONFIG if
                    (models_dir / VARIANT_CONFIG[v][0]).exists() and
                    (models_dir / VARIANT_CONFIG[v][1]).exists() and
                    _have_prepared_arrays(prepared_dir, VARIANT_CONFIG[v][2])]
        if not variants:
            log.warning("[INFO] auto-variants: not found complete sets — will try all")
            variants = list(VARIANT_CONFIG.keys())

    results, errors = {}, {}
    for v in variants:
        try:
            outp = _infer_variant(prepared_dir, models_dir, outdir, v, date_name)
            if outp:
                results[v] = str(outp)
        except Exception as e:
            log.error(f"[ERR:{v}] {e}")
            errors[v] = str(e)

    if errors:
        err_path = outdir / "infer_errors_summary.csv"
        pd.DataFrame([{"variant": k, "error": v} for k, v in errors.items()]).to_csv(err_path, index=False, encoding="utf-8")
        log.warning(f"[WARN] wrote error summary -> {err_path}")

    log.info("✅ infer_from_files completed")
    return results
