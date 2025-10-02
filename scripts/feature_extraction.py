# -*- coding: utf-8 -*-
"""
feature_extraction.py
ฟังก์ชันโหลดและเตรียมข้อมูล (Feature Extraction)
"""
from __future__ import annotations

import os
import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import zipfile
import numpy as np
import requests
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ===== ค่าตามไฟล์ v2 =====
# ===== ฟีเจอร์ TS ให้ตรงไฟล์ v2 =====
TS_FEATURES: List[str] = [
    "dri_score","dri_level","dri_mean","dri_max","dri_min","dri_median","dri_majority",
    "EVI","SMAP","CHIRPS"
]

# static ต่อพืช (ถ้าไม่พบบางคอลัมน์ จะเติม 0)
STATIC_PREF_BY_CROP = {
    "cassava":   ["cass_irr","Casava_PT","YIELD_GWT"],
    "maize":     ["maize_irr","Maize_PT","YIELD_GWT"],
    "rice":      ["rice_irr","rice_PT","YIELD_GWT"],
    "sugarcane": ["sugarC_irr","Sugarcane_PT","YIELD_GWT"],
}
STATIC_FALLBACK = ["Irrigation","Soil_potential","YIELD_GWT"]

import pandas as pd
import numpy as np
import gc
from pathlib import Path

# def prepare_input_arrays(df_raw_path: str, df_cycles_path: str, crop_name: str) -> tuple:
#     """
#     เตรียมข้อมูลสำหรับ ML model (X_crop, X_critical, X_static, y)
#     โดยมี error handling ครอบคลุมทั้งฟังก์ชัน
#     """

#     try:
#         # --- โหลด df_raw ---
#         print(f"\n📂 Loading raw crop file: {df_raw_path}")
#         df_raw = pd.read_csv(df_raw_path)
#         if "date" not in df_raw.columns:
#             raise KeyError("'date' column missing in df_raw CSV")
#         df_raw['date'] = pd.to_datetime(df_raw['date'], errors="coerce")

#         df_raw_thresholded = df_raw
#         print(f"✅ before Thresholding: {df_raw.shape}")
#         print(f"✅ after Thresholding:  {df_raw_thresholded.shape}")

#         del df_raw; gc.collect()

#     except FileNotFoundError as e:
#         print(f"❌ Error: raw file not found -> {e.filename}")
#         return None, None, None, None
#     except Exception as e:
#         print(f"❌ Error in raw file stage: {e}")
#         return None, None, None, None

#     try:
#         # --- โหลด df_cycles ---
#         print(f"\n📂 Loading cycles file: {df_cycles_path}")
#         df_cycles = pd.read_csv(df_cycles_path)

#         expected_cols = [
#             "crop_period_start", "crop_period_end",
#             "critical_period_start", "critical_period_end", "id"
#         ]
#         for col in expected_cols:
#             if col not in df_cycles.columns:
#                 raise KeyError(f"Missing column '{col}' in df_cycles CSV")

#         # แปลง datetime
#         df_cycles['crop_period_start'] = pd.to_datetime(df_cycles['crop_period_start'], errors="coerce")
#         df_cycles['crop_period_end'] = pd.to_datetime(df_cycles['crop_period_end'], errors="coerce")
#         df_cycles['critical_period_start'] = pd.to_datetime(df_cycles['critical_period_start'], errors="coerce")
#         df_cycles['critical_period_end'] = pd.to_datetime(df_cycles['critical_period_end'], errors="coerce")
#         df_cycles['amp_code'] = df_cycles['id'].str.split('_').str[0]

#         print("✅ df_cycles loaded successfully.")
#         print(df_cycles.head())

#     except FileNotFoundError as e:
#         print(f"❌ Error: cycles file not found -> {e.filename}")
#         return None, None, None, None
#     except Exception as e:
#         print(f"❌ Error in cycles file stage: {e}")
#         return None, None, None, None

#     try:
#         # --- Merge ---
#         df_merged_thresholded = pd.merge(df_raw_thresholded, df_cycles, on='amp_code')
#         print(f"✅ Merge success, shape = {df_merged_thresholded.shape}")
#         del df_raw_thresholded, df_cycles; gc.collect()
#     except Exception as e:
#         print(f"❌ Error merging data: {e}")
#         return None, None, None, None

#     try:
#         # --- Crop period ---
#         df_processed = df_merged_thresholded[
#             (df_merged_thresholded['date'] >= df_merged_thresholded['crop_period_start']) &
#             (df_merged_thresholded['date'] <= df_merged_thresholded['crop_period_end'])
#         ].copy()
#         df_processed['plot_index'] = df_processed['id']
#         df_processed['day_since_planting'] = (df_processed['date'] - df_processed['crop_period_start']).dt.days
#         print(f"✅ df_processed rows: {len(df_processed)}")

#         all_plot_indices = sorted(list(df_processed['plot_index'].unique()))
#         print(f"✅ Unique plot_index: {len(all_plot_indices)}")

#         # --- Critical period ---
#         df_critical_source_filtered = df_merged_thresholded[
#             (df_merged_thresholded['date'] >= df_merged_thresholded['critical_period_start']) &
#             (df_merged_thresholded['date'] <= df_merged_thresholded['critical_period_end'])
#         ].copy()
#         del df_merged_thresholded; gc.collect()

#         df_critical_source_filtered['plot_index'] = df_critical_source_filtered['id']
#         df_processed_critical = df_critical_source_filtered[
#             df_critical_source_filtered['plot_index'].isin(all_plot_indices)
#         ].copy()
#         df_processed_critical['day_since_planting'] = (
#             df_processed_critical['date'] - df_processed_critical['critical_period_start']
#         ).dt.days
#         print(f"✅ df_processed_critical rows: {len(df_processed_critical)}")

#         del df_critical_source_filtered; gc.collect()

#     except Exception as e:
#         print(f"❌ Error filtering crop/critical period: {e}")
#         return None, None, None, None

#     # --- Features ---
#     time_series_features = [
#         'dri_score', 'dri_level', 'dri_mean', "dri_max", "dri_min",
#         "dri_median", "dri_majority", 'EVI', 'SMAP', 'CHIRPS'
#     ]
#     static_features = ["Irrigation","Soil_potential","YIELD_GWT"]
#     possible_targets = ["Yield", "YIELD", "yield", f"Yield_{crop_name}", f"YIELD_{crop_name.upper()}"]
#     target_variable = None
#     for col in possible_targets:
#         if col in df_processed.columns:
#             target_variable = col
#             break

#     # def create_timeseries_tensor_optimized(df, master_indices, features, fill_val=0):
#     #     pivot_df = df.pivot_table(
#     #         index='plot_index',
#     #         columns='day_since_planting',
#     #         values=features,
#     #         fill_value=fill_val
#     #     )
#     #     pivot_df = pivot_df.reindex(master_indices, fill_value=fill_val)

#     #     if pivot_df.columns.empty:
#     #         n_timesteps = 0
#     #     else:
#     #         n_timesteps = int(pivot_df.columns.get_level_values('day_since_planting').max() + 1)

#     #     n_features = len(features)
#     #     n_samples = len(master_indices)
#     #     tensor = np.full((n_samples, n_timesteps, n_features), fill_value=fill_val, dtype=np.float32)

#     #     for i, feature in enumerate(features):
#     #         feature_pivot = pivot_df[feature].fillna(fill_val)
#     #         tensor[:, :, i] = feature_pivot.values
#     #     return tensor
#     def create_timeseries_tensor_optimized(df, master_indices, features, fill_val=0):
#         try:
#             # คำนวณจำนวน timestep สูงสุด
#             max_t = int(df["day_since_planting"].max()) if not df.empty else 0
#             n_timesteps = max_t + 1
#             n_features = len(features)
#             n_samples = len(master_indices)

#             tensor = np.full((n_samples, n_timesteps, n_features), fill_val, dtype=np.float32)

#             for i, feature in enumerate(features):
#                 if feature not in df.columns:
#                     print(f"⚠️ Feature '{feature}' missing, fill with {fill_val}")
#                     continue

#                 # pivot เฉพาะ feature นั้น
#                 sub = df.pivot(index="plot_index", columns="day_since_planting", values=feature)
#                 sub = sub.reindex(master_indices).fillna(fill_val)

#                 arr = sub.values
#                 # pad timestep ให้ครบ
#                 if arr.shape[1] < n_timesteps:
#                     pad = np.full((arr.shape[0], n_timesteps - arr.shape[1]), fill_val, dtype=np.float32)
#                     arr = np.hstack([arr, pad])

#                 tensor[:, :, i] = arr[:, :n_timesteps]

#             return tensor
#         except Exception as e:
#             print(f"❌ Error in create_timeseries_tensor_optimized: {e}")
#             return None

#     try:
#         # --- Build arrays ---
#         # --- Build arrays ---
#         print("\n🚀 Preparing tensors...")

#         # บังคับให้ time_series_features เป็นตัวเลขทั้งหมด
#         for col in time_series_features + static_features + [target_variable]:
#             if col in df_processed.columns:
#                 df_processed[col] = pd.to_numeric(df_processed[col], errors="coerce")
#             if col in df_processed_critical.columns:
#                 df_processed_critical[col] = pd.to_numeric(df_processed_critical[col], errors="coerce")

#         # ทำ tensor
#         X_crop = create_timeseries_tensor_optimized(df_processed, all_plot_indices, time_series_features)
#         X_critical = create_timeseries_tensor_optimized(df_processed_critical, all_plot_indices, time_series_features)

#         # Static
#         X_static_df = df_processed.groupby('plot_index')[static_features].first()
#         X_static_df = X_static_df.reindex(all_plot_indices).fillna(0)
#         X_static = X_static_df.values.astype('float32')

#         # Target
#         y_df = df_processed.groupby('plot_index')[target_variable].first().to_frame()
#         y_df = y_df.reindex(all_plot_indices).fillna(0)
#         y = y_df.values.astype('float32')

#         print(f"✅ X_crop: {X_crop.shape}, X_critical: {X_critical.shape}, X_static: {X_static.shape}, y: {y.shape}")

#         assert X_crop.shape[0] == X_critical.shape[0] == X_static.shape[0] == y.shape[0], \
#             "Samples count mismatch between X and y"

#         print("\n🎉 Data preparation completed successfully!")

#         # แก้ส่วนเซฟ mapping
#         mapping_df = df_processed.groupby("plot_index").first().reset_index()

#         # เลือกคอลัมน์ที่ต้องการเก็บ
#         keep_cols = ["plot_index", "amp_code", "id"]

#         # บวก target เข้าไปด้วย
#         mapping_df = mapping_df[keep_cols].copy()
#         mapping_df["target"] = y.ravel()

#         return X_crop, X_critical, X_static, y,mapping_df
#     except Exception as e:
#         print(e)




def prepare_input_arrays(df_raw_path: str, df_cycles_path: str, crop_name: str) -> tuple:
    """
    เตรียมข้อมูลสำหรับ ML model (X_crop, X_critical, X_static, y, mapping_df)
    พร้อม debug print เพื่อตรวจว่ามี record หายไปตรงไหน
    """

    print('df_cycles_path',df_cycles_path)

    try:
        print(f"\n📂 Loading raw crop file: {df_raw_path}")
        df_raw = pd.read_csv(df_raw_path)
        if "date" not in df_raw.columns:
            raise KeyError("'date' column missing in df_raw CSV")
        df_raw['date'] = pd.to_datetime(df_raw['date'], errors="coerce")
        df_raw_thresholded = df_raw
        print(f"✅ Raw data loaded: {df_raw_thresholded.shape}")
        del df_raw; gc.collect()
    except Exception as e:
        print(f"❌ Error loading raw data: {e}")
        return None, None, None, None, None

    try:
        print(f"\n📂 Loading cycles file: {df_cycles_path}")
        df_cycles = pd.read_csv(df_cycles_path)
        required = ["crop_period_start","crop_period_end","critical_period_start","critical_period_end","id"]
        for col in required:
            if col not in df_cycles.columns:
                raise KeyError(f"Missing column {col}")
        for col in required[:-1]:
            df_cycles[col] = pd.to_datetime(df_cycles[col], errors="coerce")
        df_cycles["amp_code"] = df_cycles["id"].astype(str).str.split("_").str[0]
        print(f"✅ Cycles loaded: {df_cycles.shape}")
    except Exception as e:
        print(f"❌ Error loading cycles: {e}")
        return None, None, None, None, None

    try:
        df_merged_thresholded = pd.merge(df_raw_thresholded, df_cycles, on='amp_code')
        print(f"✅ Merge success: {df_merged_thresholded.shape}")
        del df_raw_thresholded, df_cycles; gc.collect()
    except Exception as e:
        print(f"❌ Error merging: {e}")
        return None, None, None, None, None

    try:
        # crop period
        df_processed = df_merged_thresholded[
            (df_merged_thresholded['date'] >= df_merged_thresholded['crop_period_start']) &
            (df_merged_thresholded['date'] <= df_merged_thresholded['crop_period_end'])
        ].copy()
        df_processed['plot_index'] = df_processed['id']
        df_processed['day_since_planting'] = (df_processed['date'] - df_processed['crop_period_start']).dt.days
        all_plot_indices = sorted(df_processed['plot_index'].unique())
        print(f"✅ Crop period: rows={len(df_processed)}, unique plot_index={len(all_plot_indices)}")

        # critical period
        df_critical_source_filtered = df_merged_thresholded[
            (df_merged_thresholded['date'] >= df_merged_thresholded['critical_period_start']) &
            (df_merged_thresholded['date'] <= df_merged_thresholded['critical_period_end'])
        ].copy()
        df_critical_source_filtered['plot_index'] = df_critical_source_filtered['id']
        df_processed_critical = df_critical_source_filtered[
            df_critical_source_filtered['plot_index'].isin(all_plot_indices)
        ].copy()
        df_processed_critical['day_since_planting'] = (
            df_processed_critical['date'] - df_processed_critical['critical_period_start']
        ).dt.days
        print(f"✅ Critical period: rows={len(df_processed_critical)}, unique plot_index={df_processed_critical['plot_index'].nunique()}")

        del df_merged_thresholded, df_critical_source_filtered; gc.collect()
    except Exception as e:
        print(f"❌ Error filtering crop/critical period: {e}")
        return None, None, None, None, None

    # features
    time_series_features = ['dri_score','dri_level','dri_mean',"dri_max","dri_min","dri_median","dri_majority",'EVI','SMAP','CHIRPS']
    static_features = ["Irrigation","Soil_potential","YIELD_GWT"]
    possible_targets = ["Yield","YIELD","yield",f"Yield_{crop_name}",f"YIELD_{crop_name.upper()}"]
    target_variable = next((c for c in possible_targets if c in df_processed.columns), None)

    def create_timeseries_tensor_optimized(df, master_indices, features, fill_val=0.0):
        if df.empty:
            print(f"⚠️ No records found for {features} → returning zeros")
            return np.zeros((len(master_indices), 1, len(features)), dtype=np.float32)

        try:
            max_t = int(df["day_since_planting"].max()) if not df.empty else 0
            n_timesteps = max_t + 1
            n_features = len(features)
            n_samples = len(master_indices)

            tensor = np.full((n_samples, n_timesteps, n_features), fill_val, dtype=np.float32)

            for i, feat in enumerate(features):
                if feat not in df.columns:
                    print(f"⚠️ Feature {feat} missing → filled with {fill_val}")
                    continue

                sub = df.pivot(index="plot_index", columns="day_since_planting", values=feat)
                sub = sub.reindex(master_indices).fillna(fill_val)

                arr = sub.values.astype(np.float32)

                # pad/truncate to match n_timesteps
                if arr.shape[1] < n_timesteps:
                    pad = np.full((arr.shape[0], n_timesteps - arr.shape[1]), fill_val, dtype=np.float32)
                    arr = np.hstack([arr, pad])
                elif arr.shape[1] > n_timesteps:
                    arr = arr[:, :n_timesteps]

                tensor[:, :, i] = arr

            return tensor
        except Exception as e:
            print(f"❌ Error in create_timeseries_tensor_safe: {e}")
            return np.zeros((len(master_indices), 1, len(features)), dtype=np.float32)

    try:
        print("\n🚀 Preparing tensors...")

        # force numeric
        for col in time_series_features + static_features + ([target_variable] if target_variable else []):
            if col in df_processed.columns:
                df_processed[col] = pd.to_numeric(df_processed[col], errors="coerce")
            if col in df_processed_critical.columns:
                df_processed_critical[col] = pd.to_numeric(df_processed_critical[col], errors="coerce")

        # arrays
        X_crop = create_timeseries_tensor_optimized(df_processed, all_plot_indices, time_series_features)
        X_critical = create_timeseries_tensor_optimized(df_processed_critical, all_plot_indices, time_series_features)

        X_static_df = df_processed.groupby('plot_index')[static_features].first()
        X_static_df = X_static_df.reindex(all_plot_indices).fillna(0)
        X_static = X_static_df.values.astype('float32')

        if target_variable:
            y_df = df_processed.groupby('plot_index')[target_variable].first().to_frame()
            y_df = y_df.reindex(all_plot_indices).fillna(0)
            y = y_df.values.astype('float32')
        else:
            y = np.zeros((len(all_plot_indices),1),dtype='float32')

        # mapping
        mapping_df = pd.DataFrame({"plot_index": all_plot_indices})
        mapping_extra = df_processed.groupby("plot_index").first()[["amp_code","id"]].reset_index()
        mapping_df = mapping_df.merge(mapping_extra,on="plot_index",how="left")
        mapping_df["target"] = y.ravel()

        # --- debug record counts ---
        print("\n🔍 DEBUG: Record count check")
        print(f"Total master plot_index: {len(all_plot_indices)}")
        print(f"In df_processed: {df_processed['plot_index'].nunique()}")
        print(f"In df_processed_critical: {df_processed_critical['plot_index'].nunique()}")
        print(f"In X_static: {X_static.shape[0]}")
        print(f"In y: {y.shape[0]}")
        print(f"In mapping_df: {mapping_df.shape[0]}")

        missing_in_y = set(all_plot_indices) - set(y_df.index)
        if missing_in_y:
            print(f"⚠️ Missing in y: {len(missing_in_y)} records")

        missing_in_crop = set(all_plot_indices) - set(df_processed['plot_index'].unique())
        if missing_in_crop:
            print(f"⚠️ Missing in crop df: {len(missing_in_crop)} records")

        missing_in_crit = set(all_plot_indices) - set(df_processed_critical['plot_index'].unique())
        if missing_in_crit:
            print(f"⚠️ Missing in critical df: {len(missing_in_crit)} records")

        return X_crop,X_critical,X_static,y,mapping_df
    except Exception as e:
        print(f"❌ Error creating arrays: {e}")
        return None,None,None,None,None




def save_prepared_arrays_safe(outdir, crop_key,
                              X_crop, X_critical, X_static, y,
                              mapping_df, all_plot_indices):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)

    # เช็ค sample count
    n = len(all_plot_indices)
    assert X_crop.shape[0] == X_critical.shape[0] == X_static.shape[0] == y.shape[0] == n, \
        f"❌ Sample count mismatch: crop={X_crop.shape[0]}, crit={X_critical.shape[0]}, static={X_static.shape[0]}, y={y.shape[0]}, mapping={n}"

    # เซฟ array
    np.save(outdir / f"X_crop_{crop_key}.npy", X_crop)
    np.save(outdir / f"X_critical_{crop_key}.npy", X_critical)
    np.save(outdir / f"X_static_{crop_key}.npy", X_static)
    np.save(outdir / f"y_{crop_key}.npy", y)

    # เซฟ mapping
    mapping_df.to_csv(outdir / f"mapping_{crop_key}.csv", index=False, encoding="utf-8")

    print(f"✅ Saved arrays + mapping for {crop_key} in {outdir}")

def save_prepared_arrays(outdir: str | Path, crop_key: str,
                         X_crop, X_critical, X_static, y, plot_indices,mapping_df):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

  

    np.save(outdir / f"X_crop_{crop_key}.npy", X_crop)
    np.save(outdir / f"X_critical_{crop_key}.npy", X_critical)
    np.save(outdir / f"X_static_{crop_key}.npy", X_static)

    mapping_df.to_csv(outdir / f"mapping_{crop_key}.csv", index=False, encoding="utf-8")






#     print(f"✅ Saved prepared arrays for {crop_key} into {outdir}")


# ---------- API หลัก (สำหรับเรียกจากไฟล์อื่น) ----------
def prepare_inputs(
    ts_paths: Dict[str, str],
    cycles_paths: Dict[str, List[str]],
    outdir: str | Path,
) -> Dict[str, Dict[str, str]]:
    """
    เตรียมอินพุตตามแนวไฟล์ v2 (no-rescue; อนุญาตให้ n_crop != n_crit)
    - sequences: X_crop_*.npy, X_critical_*.npy, X_static_*.npy, mapping_*.csv
    - windows  : Xw_{crop}_{context}_{W}d_s{stride}.npy, mapping_windows_*.csv
    """
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)

    # load TS per crop
    ts_by_crop: Dict[str, pd.DataFrame] = {}
    for crop, p in ts_paths.items():

        print(crop,p)
        df = pd.read_csv(p)
        if "amp_code" not in df.columns or "date" not in df.columns:
            raise KeyError(f"[{crop}] TS ต้องมี 'amp_code' และ 'date'")
        ts_by_crop[crop] = df

        if crop == 'cassava' :
            cp =  f"/app/data/Crop_period/dummy_planting_dates_{crop}.csv"
        elif crop == 'sugarcane':
             cp = f"/app/data/Crop_period/dummy_planting_dates_{crop}.csv"
        elif crop == 'rice':
             cp = f"/app/data/Crop_period/dummy_planting_dates_ricePee.csv"
        elif crop == 'maize':
             cp = f"/app/data/Crop_period/dummy_planting_dates_cornC1.csv"

        X_crop, X_critical, X_static, y,mapping_df = prepare_input_arrays(
            p,
            cp,
            crop
            
        )
        print(X_crop)
        # print(X_crop,X_critical,X_static,y)
        # 2. บันทึกไฟล์ออกมา (สำหรับ infer)
        all_plot_indices = list(range(X_crop.shape[0]))  # หรือส่งมาจาก prepare_input_arrays ก็ได้
        save_prepared_arrays(outdir,crop,
                            X_crop, X_critical, X_static, y, all_plot_indices,mapping_df)

        # save_prepared_arrays_safe(
        #         outdir="prepared_inputs",
        #         crop_key="cassava",
        #         X_crop=X_crop,
        #         X_critical=X_critical,
        #         X_static=X_static,
        #         y=y,
        #         mapping_df=mapping_df,
        #         all_plot_indices=mapping_df["plot_index"].tolist()
        # )




    
    return 

def load_and_process_data(date_name,year,month,day) -> pd.DataFrame:
    """
    โหลดข้อมูลและทำ Feature Extraction
    return: DataFrame ที่รวม features แล้ว
    """
    
    #prepare input 
    input_rice = f'/app/data/DRI/{year}/{month}/{day}/rice_{year}{month}{day}.csv'
    input_maize = f'/app/data/DRI/{year}/{month}/{day}/maize_{year}{month}{day}.csv'
    input_cassava = f'/app/data/DRI/{year}/{month}/{day}/cassava_{year}{month}{day}.csv'
    input_sugarcane = f'/app/data/DRI/{year}/{month}/{day}/sugarcane_{year}{month}{day}.csv'

    ts_paths = {
    "cassava":   input_cassava,
    "maize":     input_maize,
    "rice":     input_rice,
    "sugarcane": input_sugarcane,
    }


    cycles_paths = {
        "cassava":   ["/app/data/Crop_period/Cassava_CP.csv"],
        "maize":     ["/app/data/Crop_period/Corn_C1_CP.csv", "/app/data/Crop_period/Corn_C2_CP.csv"],
        "rice":      ["/app/data/Crop_period/Rice_pee_CP.csv", "/app/data/Crop_period/Rice_prang_CP.csv"],
        "sugarcane": ["/app/data/Crop_period/Sugarcane_CP.csv"],

    }

    outdir = f"/app/data/DRI/{year}/{month}/{day}/"  # โฟลเดอร์ผลลัพธ์

    print(outdir)

    summary = prepare_inputs(
        ts_paths=ts_paths,
        cycles_paths=cycles_paths,
        outdir=outdir,
       
    )


    

    return True




    


    




