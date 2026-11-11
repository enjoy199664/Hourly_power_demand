from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Literal, List
from datetime import date as Date 
import joblib
import pandas as pd
import numpy as np
from feature_store import derived
import requests
import os
from dotenv import load_dotenv



# 환경 변수 
load_dotenv()
key = os.environ["DATA_API_KEY"]
data2025_code = os.environ["CODE_2025"]


# 예측 모델 
model = joblib.load("final_xgb.pkl")


# api 호출 (2026-11-11 현재 기준 공공데이터 포털에는 2025년 말 까지에 전력 사용량만 제공하고 있음) (25년 12월31일 00시 전력소모량이 마지막 행)
def api(): 
   url = f'https://api.odcloud.kr/api/15065266/v1/uddi:{data2025_code}'
   params = {'serviceKey': key, 'page': 1, 'perPage': 500, 'returnType': 'json'}
   res = requests.get(url, params).json()['data']
   df = pd.DataFrame(res)

   df = df.melt(id_vars = '날짜', var_name = 'hour', value_name = 'power_demand')
   df['hour'] = df['hour'].str.replace('시$', '', regex = True).astype(int)
   df = df.sort_values(['날짜', 'hour'], ignore_index=True).rename(columns = {'날짜': 'date'})
   df['date'] = pd.to_datetime(df['date'])
   df['hour'] = df['hour'].astype(int)
   df = df.dropna()

   df = derived(df)

   return df

cols = ['hour_sin', 'hour_cos', 'month_sin', 'month_cos', 'dow_sin', 'dow_cos',
        'resid_hour', 'resid_month', 'is_weekend', 'lag_24', 'lag_168',
        'rolling_4h_mean', 'rolling_4h_std', 'power_demand']

base_df = api()[cols]



# fastapi
app = FastAPI(title="2026년 전력소모량 예측모델 (필수: 날짜는 무조건 2026-01-01, 시간은 1시부터 시작")

class Input(BaseModel):
    date: Date = Field(..., description= '날짜 (형식 예: 2026-01-01)')
    hour: int = Field(..., ge = 1, le = 24, description= '시간 (형식 예: 13)')

class BatchInput(BaseModel):
    inputs: List[Input]

@app.get("/")
def root():
    return {"message": "power demand prediction model is running"}

@app.post("/predict")
def predict(b: BatchInput):

    for n, i in enumerate(b.inputs):
        if pd.to_datetime(i.date) != pd.Timestamp("2026-01-01") + pd.Timedelta(days=n // 24) or i.hour != n % 24 + 1:
            raise HTTPException(status_code=400, detail="2026-01-01 1시부터 1시간씩 연속으로 넣어주세요")

    df = base_df.copy()  
    preds = []

    for i in b.inputs:
        d = pd.to_datetime(i.date)
        hour = i.hour
        month = d.month
        dow = d.dayofweek

        x = pd.DataFrame([{
            'hour_sin': np.sin(2 * np.pi * hour / 24),
            'hour_cos': np.cos(2 * np.pi * hour / 24),
            'month_sin': np.sin(2 * np.pi * month / 12),
            'month_cos': np.cos(2 * np.pi * month / 12),
            'dow_sin': np.sin(2 * np.pi * dow / 7),
            'dow_cos': np.cos(2 * np.pi * dow / 7),
            'resid_hour': int(12 <= hour <= 14),
            'resid_month': int(4 <= month <= 6),
            'is_weekend': int(dow >= 5),
            'lag_24': df['power_demand'].iloc[-24],
            'lag_168': df['power_demand'].iloc[-168],
            'rolling_4h_mean': df['power_demand'].iloc[-4:].mean(),
            'rolling_4h_std': df['power_demand'].iloc[-4:].std(),
        }])[cols[:-1]]  

        pred = float(model.predict(x)[0])
        preds.append(round(pred, 2))

        df.loc[len(df)] = x.iloc[0].tolist() + [pred]

    return {"예측 전력 소모량": preds}


