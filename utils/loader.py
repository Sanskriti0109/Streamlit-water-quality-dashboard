import pandas as pd
import numpy as np
from scipy import stats

def load_and_clean(filepath):
    df = pd.read_csv(filepath)
    df = df.dropna()
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])

    quality_cols = [c for c in df.columns if '[quality]' in c]
    df = df.drop(columns=quality_cols)
    df = df.drop(columns=['Record number'])

    return df

def get_outliers(df):
    numeric_df = df.select_dtypes(include='number')
    z_scores = stats.zscore(numeric_df)
    mask = (z_scores > 3).sum(axis=1) > 0
    return df[mask]