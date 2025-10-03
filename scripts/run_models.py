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


def run():

    #ดึงข้อมูลวันที่ปัจจุบัน
    day,month,year = get_date()
    print(day,month,year)
    date_name = f'{year}{month}{day}'

    # กำหนด path ของ log file
    log_dir = f"/app/data/log/{year}/{month}/{day}/logs"
    result_dir = f"/app/data/result/{year}/{month}/{day}/"
    input_dir  = f"/app/data/DRI/{year}/{month}/{day}/"
    models_dir = f"/app/data/model/"
    global log_file
    log_file = os.path.join(log_dir, f"log_{year}{month}{day}.log")

    # สร้างไดเรกทอรีถ้ายังไม่มี
    os.makedirs(log_dir, exist_ok=True)
    write_log("เริ่มการทำงาน...\n")



    try:
        print('load data ')
        write_log("เริ่มการเตรียมข้อมูลนำเข้า\n")

        data_input = load_and_process_data(date_name,year,month,day) 
        if data_input ==True:
            print("start load data")
            prepared_dir = input_dir     # โฟลเดอร์อินพุตที่เตรียมไว้แล้ว
            models_dir   = models_dir     # โฟลเดอร์ที่เก็บ .pth และ .joblib (ตามชื่อในไฟล์ v2)
            outdir       = result_dir

            print(prepared_dir)
            print(models_dir)
            print(outdir)


            write_log(f"เตรียมข้อมูลนำเสร็จสิ้น: \n")


            try:
                write_log(f"เริ่มทำการทำนายผล: \n")
                summary = infer_from_files(prepared_dir, models_dir, outdir,date_name,variants=None)
            except Exception as e:
                print(e)
                write_log(f"ทำนายผลผิดพลาด: {e} \n")


            print(summary)
            print("Written files:")
            for k, v in summary.items():
                print(k, "->", v)
            
            write_log(f"เริ่มทำการประมวลผล ผลลัพธ์จาก csv เป็น tiff: \n")
            try:
                convert_predictions(result_dir)
                write_log(f"การประมวลผล ผลลัพธ์จาก csv เป็น tiff เสร็จสิ้น \n")
            except Exception as e:
                write_log(f"การประมวลผล ผลลัพธ์จาก csv เป็น tiff: {e} \n")










    except Exception as e:
        write_log(f"เตรียมข้อมูลนำเข้าผิดพลาด: {e}\n")




    

def get_date():

    # start_date = datetime.date.today() - datetime.timedelta(days=1)
    start_date = datetime.date.today()
    year = start_date.year
    month = start_date.month
    day = start_date.day

    if day > 9:
        day_folder = f'{day}'
    else:
        day_folder = f'0{day}'

    if month > 9:
        month_folder = f'{month}'
    else:
         month_folder = f'0{month}'
    
    return day_folder,month_folder,year

def makeDir(type,day,month,year):
    #old path
    # path = f"/home/hii/drought/data22/model-data/drought_index/processed/{type}/{year}"

    #new path
    rootPath = "/app/output/"
    path = f"/app/output/{type}/{year}"


    if pathlib.Path(path).exists() == False:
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
        if pathlib.Path(path).exists() == False:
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
            if pathlib.Path(path).exists() == False:
                directory = f"{day}"
                parent_dir = f"{rootPath}{type}/{year}/{month}"
                path = os.path.join(parent_dir, directory) 
                os.makedirs(path)

    return path
# ฟังก์ชันเขียน log
def write_log(message):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"{timestamp} - {message}\n")


if __name__ == "__main__":
    run()