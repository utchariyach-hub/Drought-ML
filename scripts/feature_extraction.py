# -*- coding: utf-8 -*-
"""
feature_extraction.py
ฟังก์ชันโหลดและเตรียมข้อมูล (Feature Extraction)
เพิ่มระบบ logging รวมศูนย์แบบเดียวกับ run_models.py
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import gc
import datetime
from pathlib import Path
from typing import Dict, List, Optional

# ===== import logger กลาง =====
try:
    from run_models import get_logger_instance
    log = get_logger_instance()
except Exception:
    import logging, sys
    log = logging.getLogger("feature_extraction")
    if not log.handlers:
        log.setLevel(logging.INFO)
        fh_dir = Path("/app/data/logs") / datetime.date.today().strftime("%Y/%m/%d")
        fh_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(fh_dir / "feature_extraction.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s - [%(levelname)s] %(message)s",
                                          datefmt="%Y-%m-%d %H:%M:%S"))
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter("%(asctime)s - [%(levelname)s] %(message)s",
                                          datefmt="%Y-%m-%d %H:%M:%S"))
        log.addHandler(fh)
        log.addHandler(sh)

# ===== ค่าตามไฟล์ v2 =====
TS_FEATURES: List[str] = [
    "dri_score","dri_level","dri_mean","dri_max","dri_min","dri_median","dri_majority",
    "EVI","SMAP","CHIRPS"
]
STATIC_PREF_BY_CROP = {
    "cassava":   ["cass_irr","Casava_PT","YIELD_GWT"],
    "maize":     ["maize_irr","Maize_PT","YIELD_GWT"],
    "rice":      ["rice_irr","rice_PT","YIELD_GWT"],
    "sugarcane": ["sugarC_irr","Sugarcane_PT","YIELD_GWT"],
}
STATIC_FALLBACK = ["Irrigation","Soil_potential","YIELD_GWT"]


def prepare_input_arrays(df_raw_path: str, df_cycles_path: str, crop_name: str) -> tuple:
    """เตรียมข้อมูลสำหรับ ML model (X_crop, X_critical, X_static, y, mapping_df)"""

    log.info(f"📂 Loading raw crop file: {df_raw_path}")
    try:
        df_raw = pd.read_csv(df_raw_path)
        if "date" not in df_raw.columns:
            raise KeyError("'date' column missing in df_raw CSV")
        df_raw["date"] = pd.to_datetime(df_raw["date"], errors="coerce")
        df_raw_thresholded = df_raw
        log.info(f"✅ Raw data loaded: {df_raw_thresholded.shape}")
        del df_raw; gc.collect()
    except Exception as e:
        log.error(f"❌ Error loading raw data: {e}")
        return None, None, None, None, None

    log.info(f"📂 Loading cycles file: {df_cycles_path}")
    try:
        df_cycles = pd.read_csv(df_cycles_path)
        required = ["crop_period_start","crop_period_end","critical_period_start","critical_period_end","id"]
        for col in required:
            if col not in df_cycles.columns:
                raise KeyError(f"Missing column {col}")
        for col in required[:-1]:
            df_cycles[col] = pd.to_datetime(df_cycles[col], errors="coerce")
        df_cycles["amp_code"] = df_cycles["id"].astype(str).str.split("_").str[0]
        log.info(f"✅ Cycles loaded: {df_cycles.shape}")
    except Exception as e:
        log.error(f"❌ Error loading cycles: {e}")
        return None, None, None, None, None

    try:
        df_merged_thresholded = pd.merge(df_raw_thresholded, df_cycles, on="amp_code")
        log.info(f"✅ Merge success: {df_merged_thresholded.shape}")
        del df_raw_thresholded, df_cycles; gc.collect()
    except Exception as e:
        log.error(f"❌ Error merging: {e}")
        return None, None, None, None, None

    try:
        df_processed = df_merged_thresholded[
            (df_merged_thresholded["date"] >= df_merged_thresholded["crop_period_start"]) &
            (df_merged_thresholded["date"] <= df_merged_thresholded["crop_period_end"])
        ].copy()
        df_processed["plot_index"] = df_processed["id"]
        df_processed["day_since_planting"] = (df_processed["date"] - df_processed["crop_period_start"]).dt.days
        all_plot_indices = sorted(df_processed["plot_index"].unique())
        log.info(f"✅ Crop period: rows={len(df_processed)}, unique={len(all_plot_indices)}")

        df_critical_source_filtered = df_merged_thresholded[
            (df_merged_thresholded["date"] >= df_merged_thresholded["critical_period_start"]) &
            (df_merged_thresholded["date"] <= df_merged_thresholded["critical_period_end"])
        ].copy()
        df_critical_source_filtered["plot_index"] = df_critical_source_filtered["id"]
        df_processed_critical = df_critical_source_filtered[
            df_critical_source_filtered["plot_index"].isin(all_plot_indices)
        ].copy()
        df_processed_critical["day_since_planting"] = (
            df_processed_critical["date"] - df_processed_critical["critical_period_start"]
        ).dt.days
        log.info(f"✅ Critical period: rows={len(df_processed_critical)}, unique={df_processed_critical['plot_index'].nunique()}")

        del df_merged_thresholded, df_critical_source_filtered; gc.collect()
    except Exception as e:
        log.error(f"❌ Error filtering crop/critical period: {e}")
        return None, None, None, None, None

    # ===== features =====
    time_series_features = TS_FEATURES
    static_features = ["Irrigation","Soil_potential","YIELD_GWT"]
    possible_targets = ["Yield","YIELD","yield",f"Yield_{crop_name}",f"YIELD_{crop_name.upper()}"]
    target_variable = next((c for c in possible_targets if c in df_processed.columns), None)

    def create_timeseries_tensor_optimized(df, master_indices, features, fill_val=0.0):
        if df.empty:
            log.warning(f"⚠️ Empty df → filling zeros (n={len(master_indices)}, f={len(features)})")
            return np.zeros((len(master_indices), 1, len(features)), dtype=np.float32)
        try:
            max_t = int(df["day_since_planting"].max()) if not df.empty else 0
            n_timesteps = max_t + 1
            n_features = len(features)
            n_samples = len(master_indices)
            tensor = np.full((n_samples, n_timesteps, n_features), fill_val, dtype=np.float32)
            for i, feat in enumerate(features):
                if feat not in df.columns:
                    log.warning(f"⚠️ Feature {feat} missing → filled with {fill_val}")
                    continue
                sub = df.pivot(index="plot_index", columns="day_since_planting", values=feat)
                sub = sub.reindex(master_indices).fillna(fill_val)
                arr = sub.values.astype(np.float32)
                if arr.shape[1] < n_timesteps:
                    pad = np.full((arr.shape[0], n_timesteps - arr.shape[1]), fill_val, dtype=np.float32)
                    arr = np.hstack([arr, pad])
                tensor[:, :, i] = arr[:, :n_timesteps]
            return tensor
        except Exception as e:
            log.error(f"❌ Error in tensor creation: {e}")
            return np.zeros((len(master_indices), 1, len(features)), dtype=np.float32)

    try:
        log.info("🚀 Preparing tensors...")
        for col in time_series_features + static_features + ([target_variable] if target_variable else []):
            if col in df_processed.columns:
                df_processed[col] = pd.to_numeric(df_processed[col], errors="coerce")
            if col in df_processed_critical.columns:
                df_processed_critical[col] = pd.to_numeric(df_processed_critical[col], errors="coerce")

        X_crop = create_timeseries_tensor_optimized(df_processed, all_plot_indices, time_series_features)
        X_critical = create_timeseries_tensor_optimized(df_processed_critical, all_plot_indices, time_series_features)

        X_static_df = df_processed.groupby("plot_index")[static_features].first().reindex(all_plot_indices).fillna(0)
        X_static = X_static_df.values.astype("float32")

        if target_variable:
            y_df = df_processed.groupby("plot_index")[target_variable].first().to_frame().reindex(all_plot_indices).fillna(0)
            y = y_df.values.astype("float32")
        else:
            y = np.zeros((len(all_plot_indices), 1), dtype="float32")

        mapping_df = pd.DataFrame({"plot_index": all_plot_indices}).astype(str)
        mapping_extra = df_processed.groupby("plot_index").first()[["amp_code","id"]].reset_index()
        mapping_extra["plot_index"] = mapping_extra["plot_index"].astype(str)
        mapping_df = mapping_df.merge(mapping_extra, on="plot_index", how="left")
        mapping_df["target"] = y.ravel()
        mapping_df["has_critical"] = 0 if np.allclose(X_critical, 0) else 1

        log.info("✅ Data prepared successfully")
        return X_crop, X_critical, X_static, y, mapping_df
    except Exception as e:
        log.error(f"❌ Error creating arrays: {e}")
        return None, None, None, None, None


def save_prepared_arrays(outdir: str | Path, crop_key: str,
                         X_crop, X_critical, X_static, y, plot_indices, mapping_df):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    np.save(outdir / f"X_crop_{crop_key}.npy", X_crop)
    np.save(outdir / f"X_critical_{crop_key}.npy", X_critical)
    np.save(outdir / f"X_static_{crop_key}.npy", X_static)
    mapping_df.to_csv(outdir / f"mapping_{crop_key}.csv", index=False, encoding="utf-8")
    log.info(f"✅ Saved arrays for {crop_key} into {outdir}")


def prepare_inputs(ts_paths: Dict[str, str], cycles_paths: Dict[str, List[str]], outdir: str | Path):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    log.info(f"เริ่มเตรียมข้อมูลสำหรับ {len(ts_paths)} พืช")

    for crop, p in ts_paths.items():
        log.info(f"[LOAD] {crop} -> {p}")
        if not os.path.exists(p):
            log.error(f"[ERR:{crop}] ไม่พบไฟล์ {p}")
            continue

        cp = {
            "cassava": "/app/data/Crop_period/dummy_planting_dates_cassava.csv",
            "sugarcane": "/app/data/Crop_period/dummy_planting_dates_sugarcane.csv",
            "rice1": "/app/data/Crop_period/dummy_planting_dates_ricePee.csv",
            "rice2": "/app/data/Crop_period/dummy_planting_dates_ricePrang.csv",
            "maize1": "/app/data/Crop_period/dummy_planting_dates_cornC1.csv",
            "maize2": "/app/data/Crop_period/dummy_planting_dates_cornC2.csv"
        }.get(crop)
        if not cp:
            log.warning(f"[WARN:{crop}] ไม่พบ crop period path")
            continue

        X_crop, X_critical, X_static, y, mapping_df = prepare_input_arrays(p, cp, crop)
        if X_crop is None:
            log.error(f"[ERR:{crop}] prepare_input_arrays failed")
            continue

        save_prepared_arrays(outdir, crop, X_crop, X_critical, X_static, y, list(range(X_crop.shape[0])), mapping_df)
    log.info("✅ prepare_inputs completed")


def load_and_process_data(date_name, year, month, day) -> pd.DataFrame:
    log.info(f"📅 เริ่มโหลดข้อมูลวันที่ {date_name}")
    input_rice = f"/app/data/DRI/{year}/{month}/{day}/rice_{year}{month}{day}.csv"
    input_maize = f"/app/data/DRI/{year}/{month}/{day}/maize_{year}{month}{day}.csv"
    input_cassava = f"/app/data/DRI/{year}/{month}/{day}/cassava_{year}{month}{day}.csv"
    input_sugarcane = f"/app/data/DRI/{year}/{month}/{day}/sugarcane_{year}{month}{day}.csv"

    ts_paths = {
        "cassava": input_cassava,
        "maize1": input_maize,
        "maize2": input_maize,
        "rice1": input_rice,
        "rice2": input_rice,
        "sugarcane": input_sugarcane,
    }

    outdir = f"/app/data/DRI/{year}/{month}/{day}/"
    prepare_inputs(ts_paths, {}, outdir)
    log.info("✅ Feature extraction completed")
    return True
