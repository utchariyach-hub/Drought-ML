# -*- coding: utf-8 -*-
"""
run_models.py
เพิ่ม:
- ระบบ log แบบละเอียด (timestamp)
- การกำหนดวันที่รันได้ในโค้ด (CUSTOM_DATE)
- logic เดิม 100% เหมือนต้นฉบับ
"""
import datetime
import os
import pathlib
import pandas as pd
import joblib
import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import torch.nn as nn

from map_converter import convert_predictions
from feature_extraction import load_and_process_data
from model_runner import infer_from_files

# ========= 🗓️ กำหนดวันที่รันได้ในโค้ด =========
# รูปแบบ YYYYMMDD เช่น "20251001"
# ถ้า CUSTOM_DATE = None → ใช้วันที่ปัจจุบัน
CUSTOM_DATE = '20251003'

# ========= Log global =========
log_file = None


def run():
    global log_file

    # ✅ กำหนดวันที่จาก CUSTOM_DATE หรือใช้วันที่ระบบ
    if CUSTOM_DATE:
        year = int(CUSTOM_DATE[0:4])
        month = int(CUSTOM_DATE[4:6])
        day = int(CUSTOM_DATE[6:8])
        day_folder = f"{day:02d}"
        month_folder = f"{month:02d}"
    else:
        day_folder, month_folder, year = get_date()

    date_name = f"{year}{month_folder}{day_folder}"
    print(f"🗓️ วันที่รัน: {date_name}")

    # ✅ path ของ log/result/input/model
    log_dir = f"/app/data/log/{year}/{month_folder}/{day_folder}/logs"
    result_dir = f"/app/data/result/{year}/{month_folder}/{day_folder}/"
    input_dir = f"/app/data/DRI/{year}/{month_folder}/{day_folder}/"
    models_dir = f"/app/data/model/"
    log_file = os.path.join(log_dir, f"log_{year}{month_folder}{day_folder}.log")

    os.makedirs(log_dir, exist_ok=True)
    write_log(f"[INFO] เริ่มการทำงานประจำวันที่ {date_name}")

    try:
        write_log("[INFO] เริ่มการเตรียมข้อมูลนำเข้า...")
        data_input = load_and_process_data(date_name, year, month_folder, day_folder)

        if data_input is True:
            write_log("[OK] เตรียมข้อมูลนำเข้าเสร็จสิ้น")

            prepared_dir = input_dir
            outdir = result_dir
            write_log(f"[INFO] prepared_dir={prepared_dir}")
            write_log(f"[INFO] models_dir={models_dir}")
            write_log(f"[INFO] outdir={outdir}")

            # ===== ขั้นตอนที่ 2: ทำนายผลผลิต =====
            try:
                write_log("[INFO] เริ่มการทำนายผลผลิต...")
                summary = infer_from_files(prepared_dir, models_dir, outdir, date_name, variants=None)
                write_log(f"[OK] การทำนายเสร็จสิ้น รวม {len(summary)} รุ่น")
            except Exception as e:
                write_log(f"[ERROR] ทำนายผลผิดพลาด: {e}")
                print(traceback.format_exc())

            # ===== ขั้นตอนที่ 3: แปลง CSV → TIFF =====
            try:
                write_log("[INFO] เริ่มการแปลงผลลัพธ์ CSV เป็น TIFF...")
                convert_predictions(result_dir)
                write_log("[OK] แปลงผลลัพธ์เป็น TIFF เสร็จสิ้น")
            except Exception as e:
                write_log(f"[ERROR] การแปลง CSV → TIFF ผิดพลาด: {e}")

        else:
            write_log("[WARN] ไม่มีข้อมูลเตรียมพร้อม (data_input != True)")

    except Exception as e:
        write_log(f"[FATAL] เตรียมข้อมูลนำเข้าผิดพลาด: {e}")

    write_log("[DONE] สิ้นสุดการทำงาน\n")


def get_date():
    start_date = datetime.date.today()
    year = start_date.year
    month = start_date.month
    day = start_date.day

    day_folder = f"{day:02d}"
    month_folder = f"{month:02d}"
    return day_folder, month_folder, year


def makeDir(type, day, month, year):
    rootPath = "/app/output/"
    path = f"/app/output/{type}/{year}"

    if not pathlib.Path(path).exists():
        directory = f"{year}"
        parent_dir = f"{rootPath}{type}"
        path = os.path.join(parent_dir, directory)
        os.makedirs(path)
        directory = f"{month}"
        parent_dir = f"{rootPath}{type}/{year}"
        path = os.path.join(parent_dir, directory)
        os.makedirs(path)
        directory = f"{day}"
        parent_dir = f"{rootPath}{type}/{year}/{month}"
        path = os.path.join(parent_dir, directory)
        os.makedirs(path)
    else:
        path = f"{rootPath}{type}/{year}/{month}"
        if not pathlib.Path(path).exists():
            directory = f"{month}"
            parent_dir = f"{rootPath}{type}/{year}"
            path = os.path.join(parent_dir, directory)
            os.makedirs(path)
            directory = f"{day}"
            parent_dir = f"{rootPath}{type}/{year}/{month}"
            path = os.path.join(parent_dir, directory)
            os.makedirs(path)
        else:
            path = f"{rootPath}{type}/{year}/{month}/{day}"
            if not pathlib.Path(path).exists():
                directory = f"{day}"
                parent_dir = f"{rootPath}{type}/{year}/{month}"
                path = os.path.join(parent_dir, directory)
                os.makedirs(path)

    return path


# ✅ ฟังก์ชันเขียน log พร้อม timestamp
def write_log(message):
    global log_file
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"{timestamp} - {message}\n")
    print(f"{timestamp} - {message}")  # แสดงใน console ด้วย


if __name__ == "__main__":
    run()
