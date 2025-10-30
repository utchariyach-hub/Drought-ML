# -*- coding: utf-8 -*-
"""
map_converter.py
เพิ่มระบบ logging รวมศูนย์ (เหมือน run_models.py)
ไม่เปลี่ยน logic ดั้งเดิม
"""
import os
from typing import Union
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio import features
from rasterio.transform import from_bounds
import numpy as np
from pathlib import Path
import datetime
import sys

# ===== import logger กลาง =====
try:
    from run_models import get_logger_instance
    log = get_logger_instance()
except Exception:
    import logging
    log = logging.getLogger("map_converter")
    if not log.handlers:
        log.setLevel(logging.INFO)
        fh_dir = Path("/app/data/logs") / datetime.date.today().strftime("%Y/%m/%d")
        fh_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(fh_dir / "map_converter.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s - [%(levelname)s] %(message)s",
                                          datefmt="%Y-%m-%d %H:%M:%S"))
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter("%(asctime)s - [%(levelname)s] %(message)s",
                                          datefmt="%Y-%m-%d %H:%M:%S"))
        log.addHandler(fh)
        log.addHandler(sh)


def prediction_csv_to_raster(
    pred_csv: Union[str, Path],
    geojson_path: Union[str, Path],
    template_tif: Union[str, Path] = None,
    key: str = "amp_code",
    value_col: str = "prediction",
    resolution: float = 0.01,
    nodata: float = -9999
):
    """
    ใช้ค่าจาก prediction CSV (ต่อ amp_code) join กับ GeoJSON แล้ว rasterize
    ผลลัพธ์จะถูกเซฟเป็นไฟล์ .tif ใช้ชื่อเดียวกับไฟล์ CSV
    """
    pred_csv = Path(pred_csv)
    out_tif = pred_csv.with_suffix(".tif")

    try:
        pred_df = pd.read_csv(pred_csv)
        if key not in pred_df.columns:
            raise KeyError(f"prediction CSV ไม่มีคอลัมน์ '{key}'")
        if value_col not in pred_df.columns:
            raise KeyError(f"prediction CSV ไม่มีคอลัมน์ '{value_col}'")
    except Exception as e:
        log.error(f"❌ โหลด prediction CSV ผิดพลาด {pred_csv}: {e}")
        return None

    try:
        gdf = gpd.read_file(geojson_path)
        if key not in gdf.columns:
            raise KeyError(f"GeoJSON ไม่มีคอลัมน์ '{key}'")
        gdf[key] = gdf[key].astype(str).apply(lambda x: f"TH{x}" if not str(x).startswith("TH") else str(x))
    except Exception as e:
        log.error(f"❌ โหลด GeoJSON ผิดพลาด {geojson_path}: {e}")
        return None

    gdf = gdf.merge(pred_df[[key, value_col]], on=key, how="left")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")

    try:
        if template_tif:
            with rasterio.open(template_tif) as src:
                transform = src.transform
                out_shape = (src.height, src.width)
                dst_crs = src.crs
        else:
            minx, miny, maxx, maxy = gdf.total_bounds
            width = int((maxx - minx) / resolution)
            height = int((maxy - miny) / resolution)
            transform = from_bounds(minx, miny, maxx, maxy, width, height)
            out_shape = (height, width)
            dst_crs = gdf.crs

        gdf = gdf.to_crs(dst_crs)
        shapes = [(geom, val) for geom, val in zip(gdf.geometry, gdf[value_col]) if not pd.isna(val)]

        out_arr = features.rasterize(
            shapes, out_shape=out_shape, transform=transform, fill=nodata, dtype="float32"
        )

        profile = {
            "driver": "GTiff",
            "height": out_shape[0],
            "width": out_shape[1],
            "count": 1,
            "dtype": "float32",
            "crs": dst_crs,
            "transform": transform,
            "nodata": nodata,
            "compress": "DEFLATE",
            "predictor": 2
        }

        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(out_arr, 1)

        log.info(f"✅ Raster saved: {out_tif}")
        return out_tif
    except Exception as e:
        log.error(f"❌ สร้าง raster ผิดพลาด {pred_csv.name}: {e}")
        return None


def convert_predictions(output_dir):
    path = Path(output_dir)
    csv_files = list(path.glob("*.csv"))

    if not csv_files:
        log.warning(f"⚠️ No CSV files found in {output_dir}")
        return

    for csv_path in csv_files:
        log.info(f"🚀 Converting {csv_path.name} -> GeoTIFF")
        try:
            prediction_csv_to_raster(
                pred_csv=str(csv_path),
                geojson_path="/app/data/files/districts.geojson",
                template_tif=None,
                key="amp_code",
                value_col="prediction"
            )
        except Exception as e:
            log.error(f"❌ Failed to convert {csv_path.name}: {e}")
