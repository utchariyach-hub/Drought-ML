# amphoe_infer_v2reuse.py
# -*- coding: utf-8 -*-
from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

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

# ===== mapping รุ่น (variant) -> (model_fn, scaler_fn, crop_key) =====
VARIANT_CONFIG = {
    "cass":   ("final_yield_prediction_model_cass.pth",   "final_scalers_cass.joblib",   "cassava"),
    "sgc":    ("final_yield_prediction_model_sgc.pth",    "final_scalers_sgc.joblib",    "sugarcane"),
    "corn1":  ("final_yield_prediction_model_corn1.pth",  "final_scalers_corn1.joblib",  "maize"),
    "corn2":  ("final_yield_prediction_model_corn2.pth",  "final_scalers_corn2.joblib",  "maize"),
    "rice1":  ("final_yield_prediction_model_rice1.pth",  "final_scalers_rice1.joblib",  "rice"),
    "rice2":  ("final_yield_prediction_model_rice2.pth",  "final_scalers_rice2.joblib",  "rice"),
}

# ===== helpers =====
def _have_prepared_arrays(prepared_dir: Path, crop_key: str) -> bool:
    need = [
        prepared_dir / f"X_crop_{crop_key}.npy",
        prepared_dir / f"X_critical_{crop_key}.npy",
        prepared_dir / f"X_static_{crop_key}.npy",
        prepared_dir / f"mapping_{crop_key}.csv",
    ]
    return all(p.exists() for p in need)

def _load_prepared(prepared_dir: Path, crop_key: str):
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

    # ป้องกันกรณี n ไม่เท่ากัน (ควรเท่าหลังแพตช์ prep แล้ว)
    m = min(nc, nk, Xs_norm.shape[0])
    Xc_norm, Xk_norm, Xs_norm = Xc_norm[:m], Xk_norm[:m], Xs_norm[:m]
    return Xc_norm.astype(np.float32), Xk_norm.astype(np.float32), Xs_norm.astype(np.float32)

def _inverse_y(loaded_scalers, y_norm_1d: np.ndarray) -> np.ndarray:
    sc_y = _get_scaler(loaded_scalers, "y")
    return sc_y.inverse_transform(y_norm_1d.reshape(-1, 1)).ravel()

def _load_torch_model_flex(model_path: Path, static_dim: int) -> nn.Module:
    obj = torch.load(model_path, map_location="cpu")
    if isinstance(obj, nn.Module):
        model = obj
        model.eval()
        return model
    # dict ที่อาจห่อ 'state_dict'
    state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    model = MultiInputGRU(
        crop_features=len(TS_FEATURES),
        critical_features=len(TS_FEATURES),
        static_features_size=static_dim,
        hidden_size=64, num_layers=2
    )
    model.load_state_dict(state)
    model.eval()
    return model

def _infer_variant(prepared_dir: Path, models_dir: Path, outdir: Path, variant: str,date_name:str) -> Optional[Path]:
    model_name, scaler_name, crop_key = VARIANT_CONFIG[variant]

    # check inputs
    if not _have_prepared_arrays(prepared_dir, crop_key):
        print(f"[SKIP:{variant}] missing prepared arrays for '{crop_key}' in {prepared_dir}")
        return None

    # load inputs
    Xc, Xk, Xs, mapping = _load_prepared(prepared_dir, crop_key)

    # load scalers + normalize
    scalers_path = models_dir / scaler_name
    if not scalers_path.exists():
        print(f"[SKIP:{variant}] scaler not found: {scalers_path}")
        return None
    loaded_scalers = joblib.load(scalers_path)
    Xc_norm, Xk_norm, Xs_norm = _normalize_with_loaded_scalers(loaded_scalers, Xc, Xk, Xs)

    # load model
    model_path = models_dir / model_name
    if not model_path.exists():
        print(f"[SKIP:{variant}] model not found: {model_path}")
        return None
    model = _load_torch_model_flex(model_path, static_dim=Xs_norm.shape[1])

    # predict + inverse y
    with torch.no_grad():
        tc = torch.from_numpy(Xc_norm).float()
        tk = torch.from_numpy(Xk_norm).float()
        ts = torch.from_numpy(Xs_norm).float()
        y_norm = model(tc, tk, ts).cpu().numpy().reshape(-1)
    y_pred = _inverse_y(loaded_scalers, y_norm)

    # write output with amp_code
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"pred_{crop_key}_{variant}_{date_name}.csv"

    out_df = mapping.copy()
    out_df = out_df.iloc[:len(y_pred)].copy()  # เผื่อ n ถูกตัดให้เท่ากัน
    out_df["variant"] = variant
    out_df["prediction"] = y_pred.astype(float)

    print(out_df.columns)

    # ✅ ถ้ามี amp_code อยู่แล้วก็เก็บไว้เลย
    # if "amp_code" not in out_df.columns:
    #     if "id" in out_df.columns:
    #         out_df["amp_code"] = out_df["id"].astype(str).str.split("_").str[0]
    #     elif "plot_index" in out_df.columns:
    #         # fallback: ให้ amp_code เท่ากับ plot_index
    #         out_df["amp_code"] = out_df["plot_index"]
    #     else:
    #         print(f"[WARN:{variant}] ไม่พบ amp_code หรือ id — prediction จะไม่มี amp_code")

    out_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[OK:{variant}] {out_path}")
    return out_path

def infer_from_files(
    prepared_dir: str | Path,
    models_dir: str | Path,
    outdir: str | Path,
    date_name:str | Path,
    variants: Optional[List[str]] = None
   
) -> Dict[str, str]:
    prepared_dir = Path(prepared_dir); models_dir = Path(models_dir); outdir = Path(outdir)

    # auto-pick ถ้าไม่ระบุ
    if variants is None:
        variants = []
        for v, (mp, sp, crop_key) in VARIANT_CONFIG.items():
            if (models_dir / mp).exists() and (models_dir / sp).exists() and _have_prepared_arrays(prepared_dir, crop_key):
                variants.append(v)
        if not variants:
            print("[INFO] auto-variants: not found complete sets — จะลองทุกรุ่นและรายงานข้อผิดพลาด")
            variants = list(VARIANT_CONFIG.keys())

    results, errors = {}, {}
    for v in variants:
        try:
            outp = _infer_variant(prepared_dir, models_dir, outdir, v,date_name)
            if outp:
                results[v] = str(outp)
        except Exception as e:
            errors[v] = str(e)
            print(f"[ERR:{v}] {e}")

    if errors:
        pd.DataFrame([{"variant": k, "error": v} for k, v in errors.items()]) \
          .to_csv(outdir / "infer_errors_summary.csv", index=False, encoding="utf-8")
        print(f"[WARN] wrote error summary -> {outdir / 'infer_errors_summary.csv'}")

    return results
