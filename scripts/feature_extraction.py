# -*- coding: utf-8 -*-
"""
feature_extraction.py
ฟังก์ชันโหลดและเตรียมข้อมูล (Feature Extraction)
"""

import os
import glob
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

def download_file(url: str, filename: str):
    """ดาวน์โหลดไฟล์จาก URL ถ้าไฟล์ยังไม่มีในเครื่อง"""

    print(url)
    print(filename)


    if not os.path.exists(filename):
        print(f"Downloading {filename} ...")
        r = requests.get(url)
        with open(filename, "wb") as f:
            f.write(r.content)


def load_and_process_data(date_name,year,month,day) -> pd.DataFrame:
    """
    โหลดข้อมูลและทำ Feature Extraction
    return: DataFrame ที่รวม features แล้ว
    """
    # dri_raw = f'/app/inputs/DRI/{year}/{month}/{day}/DRI_{year}{month}{day}.csv'
    # dri_df = pd.read_csv(dri_raw)

    # dri_df["tambon_id"] = "TH" + dri_df["tambon_id"].astype(str)
    # dri_df = dri_df.rename(columns={"tambon_id": "Tambon_id"})
    # dri_df = dri_df.rename(columns={"dri_level": "DRI"})
    # dri_df = dri_df.rename(columns={"event_date": "date"})

    # dri_df = dri_df.drop(columns=["tambon", "district","province","dri_score","dri_meaning","time"])

    # # สุ่มค่าในช่วงที่กำหนด
    # np.random.seed(42)  # fix ค่า random ให้ reproducible
    # dri_df["EVI"]  = np.random.uniform(0.0, 0.5, size=len(dri_df))   
    # dri_df["pric"] = np.random.uniform(0, 25, size=len(dri_df))     
    # dri_df["smap"] = np.random.uniform(0.0, 0.32, size=len(dri_df)) 
    # dri_df["irrigation"] = np.random.choice([0, 1], size=len(dri_df))
    # dri_df["Yield"] = 0
 

    # print(dri_df)
    # dri_df.head()







    tambon_zip="Tambon.zip"
    crop_area_csv="Tam_crop_area.csv"
    tambon_dir="Tambon/"

    # 1) Download files (ถ้ายังไม่มี)
    download_file(
        "https://drive.usercontent.google.com/uc?id=1X1SKq7Fi3Gy11taRUU6dUEV91QPFwMb2&export=download",
        tambon_zip
    )
    download_file(
        "https://drive.usercontent.google.com/uc?id=1XhYDrAdnAHttSklJitHe-_jkg3WZZVcW&export=download",
        crop_area_csv
    )

    # 2) Unzip Tambon dataset
    if not os.path.exists(tambon_dir):
        with zipfile.ZipFile(tambon_zip, 'r') as zip_ref:
            zip_ref.extractall(tambon_dir)

    # 3) รวมข้อมูล CSV หลายไฟล์
    all_files = glob.glob(os.path.join(tambon_dir, "Tambon_Cas*.csv"))
    li = []
    for filename in all_files:
        df_temp = pd.read_csv(filename, index_col=None, header=0)
        print(f"path: {filename} >> {len(df_temp)} records")
        li.append(df_temp)

    df = pd.concat(li, axis=0, ignore_index=True)
    print(f"Total records after concat: {len(df)}")

    # 4) Merge crop area
    df_crop_area = pd.read_csv(crop_area_csv)
    df_crop_area["area_Rice"] = df_crop_area['area_CasSa']

    # df = pd.merge(
    #     dri_df,
    #     df_crop_area[['Tambon_id', 'area_Rice', 'area_tambon']],
    #     on='Tambon_id',
    #     how='left'
    # )

    df = pd.merge(
        df,
        df_crop_area[['Tambon_id', 'area_Rice', 'area_tambon']],
        on='Tambon_id',
        how='left'
    )

    # 5) Feature Engineering
    df['date'] = pd.to_datetime(df['date'])

    print(df['date'] )
    df = df.sort_values(['Tambon_id', 'date'])

    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    df['season'] = df['month'].apply(
        lambda x: "summer" if x in [2,3,4,5]
        else ("rainy" if x in [6,7,8,9] else "cool")
    )

    print(df['season'])

    # One-hot encoding
    one_hot = pd.get_dummies(df['season'], dtype=int)
    df = df.drop('season', axis=1).join(one_hot)



    df['day_of_year'] = df['date'].dt.dayofyear # 1-365
    df['day_of_week'] = df['date'].dt.dayofweek # Monday=0, Sunday=6.
    df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25) # Cyclic encoding
    df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25) # Cyclic encoding

    grouped = df.groupby(['Tambon_id', 'year'])

    # หาค่าเฉลี่ยใน 5, 15 วันของ features ต่างๆ
    for window in [5, 15]:
        df[f'DRI_roll_mean_{window}'] = grouped['DRI'].transform(lambda x: x.rolling(window, min_periods=1).mean())
        df[f'EVI_roll_mean_{window}'] = grouped['EVI'].transform(lambda x: x.rolling(window, min_periods=1).mean())
        df[f'pric_roll_mean_{window}'] = grouped['pric'].transform(lambda x: x.rolling(window, min_periods=1).mean())
        df[f'smap_roll_mean_{window}'] = grouped['smap'].transform(lambda x: x.rolling(window, min_periods=1).mean())

    grouped = df.groupby(['Tambon_id', 'year'])

    # ดึงค่าย้อนหลัง 7 วันของ features
    for window in [7]:
        df[f'DRI_lag_{window}'] = grouped['DRI'].shift(window) # เลื่อนแถวไป 7 แถว
        df[f'DRI_lag_{window}'] = df[f'DRI_lag_{window}'].bfill() #ใน 7 วันแรกจะไม่มีค่าย้อนหลังเราจะใช้วิธีเอาค่าของ วันที่ 7 มาแทน
        df[f'EVI_lag_{window}'] = grouped['EVI'].shift(window)
        df[f'EVI_lag_{window}'] = df[f'EVI_lag_{window}'].bfill()
        df[f'pric_lag_{window}'] = grouped['pric'].shift(window)
        df[f'pric_lag_{window}'] = df[f'pric_lag_{window}'].bfill()
        df[f'smap_lag_{window}'] = grouped['smap'].shift(window)
        df[f'smap_lag_{window}'] = df[f'smap_lag_{window}'].bfill()
    df.head(10)

    # ดูค่าความเปลี่ยนแปลงของ DRI เมื่อ 7 วันก่อนเทียบกับปัจจุบัน
    df["DRI_change_weekly"] = df["DRI"] - df['DRI_lag_7']
    df[["Tambon_id", "DRI", "DRI_lag_7","DRI_change_weekly"]].tail(10)

    # cum_dri_stress ค่าความเครียดสะสม โดยคิดจาก เมิ่อ dri เกิน threshold (3) ไปถือว่าอยู่ใน critical stage
    df["stress_day"] = df["DRI"] >= 3
    df["cum_dri_stress"] = df.groupby(['Tambon_id', 'year'])['stress_day'].cumsum()
    df = df.drop('stress_day',axis = 1)
    df[["Tambon_id", "DRI", "cum_dri_stress",]].tail(10)

    # ตั้งเกณฑ์ให้กับ pric ว่าเมื่อมีค่ามากกว่า 1.0 mm ถือว่าวันนั้นฝนตก
    df["is_rain"] = df["pric"] >= 1.0
    df[["Tambon_id", "pric", "is_rain",]].tail(10)

    df = df.sort_values(by=['Tambon_id', 'date']).reset_index(drop=True)

    feature_cols = [col for col in df.columns ]
    # print(feature_cols)


    # print(df.head())
    output = f'/app/inputs/{year}/{month}/{day}/{date_name}.csv'
    output_dl = f'/app/inputs/{year}/{month}/{day}/{date_name}.pt'

    dir = f'/app/inputs/{year}/{month}/{day}'

    ml_input(df,dir,output)
    dl_input(df,dir,output_dl)

    return {"input_dl":output_dl,"input_ml":output}


    




def ml_input(df,dir,output):
    #for ML
    grouped = df.groupby(['Tambon_id', 'year'])
    aggregated_features_list=[]
    for tambon_id, group_data in grouped:

        # print(tambon_id)
        # print(group_data)
        # สร้างคุณลักษณะสรุปจาก DRI
        dri_features = {
            'Tambon_id': tambon_id,
            'irrigation': int(group_data["irrigation"].median()),
            'Yield': group_data["Yield"].median(),
            'mean_DRI': group_data["DRI"].mean(),
            'median_DRI': group_data["DRI"].median(),
            'std_DRI': group_data["DRI"].std(),
            'min_DRI': group_data["DRI"].min(),
            'max_DRI': group_data["DRI"].max(),
            'sum_DRI': group_data["DRI"].sum(),
            'count_DRI_records': group_data["DRI"].count(), # จำนวนวันที่มีข้อมูล DRI
            'mean_DRI_roll_5': group_data["DRI_roll_mean_5"].mean(),
            'mean_DRI_roll_15': group_data["DRI_roll_mean_15"].mean(),
            'season_summer_days': int(group_data["summer"].sum()),
            'season_rainy_days': int(group_data["rainy"].sum()),
            'season_cool_days': int(group_data["cool"].sum()),
            'max_cum_dri_stress': int(group_data["cum_dri_stress"].max()),
            'rain_days': group_data["is_rain"].count(),
            'area_Rice': group_data["area_Rice"].median(),
            'area_tambon': group_data["area_Rice"].median(),
        }
        aggregated_features_list.append(dri_features)
    

    final_df = pd.DataFrame(aggregated_features_list)
    final_df = final_df.drop(columns=["Tambon_id", "Yield"])
    print(final_df)
    print("output",output)




    if os.path.exists(dir):
        print("The file exists.")
        final_df.to_csv(output, index=False, encoding="utf-8-sig")

    else:
        os.makedirs(dir)
        print("The file does not exist.")
        final_df.to_csv(output, index=False, encoding="utf-8-sig")

def dl_input(df,dir,output):
    
    print('before')
    print(df.head(1))
    df['Tambon_id_year'] = df.apply(lambda x: (x['Tambon_id'], x['year']), axis=1)
    print('after')
    print(df.head(1))


    features_to_drop = ['Yield', 'Tambon_id',"date","year","Tambon_id_year"] # Adjust this list as needed
    feature_cols = [col for col in df.columns if col not in features_to_drop]
    target_col = 'Yield'
    print(feature_cols)
    print(feature_cols)

    train_dl_df = df

    test_dl_df = df



    scaler_X_train = MinMaxScaler()
    scaler_X_test = MinMaxScaler()

    train_dl_df[feature_cols] = scaler_X_train.fit_transform(train_dl_df[feature_cols])
    test_dl_df[feature_cols] = scaler_X_train.transform(test_dl_df[feature_cols])
    train_dl_df.head()

    agg_dict = {col: lambda x: x.tolist() for col in feature_cols}
    agg_dict[target_col] = 'last'
    train_df_sequential = train_dl_df.groupby(['Tambon_id', 'year']).agg(agg_dict).reset_index()
    train_df_sequential['feature_sequence'] = train_df_sequential[feature_cols].values.tolist()
    train_df_final = train_df_sequential[['feature_sequence', target_col]].copy()

    test_df_sequential = test_dl_df.groupby(['Tambon_id', 'year']).agg(agg_dict).reset_index()
    test_df_sequential['feature_sequence'] = test_df_sequential[feature_cols].values.tolist()
    test_df_final = test_df_sequential[['feature_sequence', target_col]].copy()

    train_df_final.head()

    def combine_feature_lists_into_sequences(row, feature_columns):
        feature_lists = [row[col] for col in feature_columns]
        max_len = max(len(lst) for lst in feature_lists)

        # Pad individual feature lists if they are not all the same length (shouldn't happen with correct groupby/agg)

        padded_feature_lists = [lst + [0.0] * (max_len - len(lst)) for lst in feature_lists]
        combined_sequence = np.array(padded_feature_lists).T.tolist()
        return combined_sequence


    train_df_sequential['feature_sequence'] = train_df_sequential.apply(
        lambda row: combine_feature_lists_into_sequences(row, feature_cols), axis=1
    )
    test_df_sequential['feature_sequence'] = test_df_sequential.apply(
        lambda row: combine_feature_lists_into_sequences(row, feature_cols), axis=1
    )

    train_df_final = train_df_sequential[['feature_sequence', target_col]].copy() # target_col is directly available now
    test_df_final = test_df_sequential[['feature_sequence', target_col]].copy() 

    print(test_df_final)

    if os.path.exists(dir):
        print("The file exists.")
        torch.save(test_df_final,output)

    else:
        os.makedirs(dir)
        print("The file does not exist.")
        torch.save(test_df_final,output)



def aggregate_features(x):
    return list(x.values)