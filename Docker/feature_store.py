import pandas as pd
import numpy as np 

def derived(df: pd.DataFrame) -> pd.DataFrame: 
    df = df.copy()

    df['date'] = pd.to_datetime(df['date'])
    df['dow'] = df['date'].dt.dayofweek.astype(int)
    df['month'] = df['date'].dt.month.astype(int)
    df['day'] = df['date'].dt.day.astype(int)

    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    df['dow_sin'] = np.sin(2 * np.pi * df['dow'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['dow'] / 7)

    df['resid_hour'] = (df['hour'].between(12,14)).astype(int)
    df['resid_month'] = (df['month'].between(4,6)).astype(int)

    df['is_weekend'] = (df['dow'] >= 5).astype(int)

    df['lag_24'] = df['power_demand'].shift(24)
    df['lag_168'] = df['power_demand'].shift(168)
    df['rolling_4h_mean'] = df['power_demand'].shift(1).rolling(4).mean()
    df['rolling_4h_std'] = df['power_demand'].shift(1).rolling(4).std()

    return df



