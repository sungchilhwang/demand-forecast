import os, json
import pandas as pd
import numpy as np

# ── 실행 설정 로드/저장 ────────────────────────────────────────────────────
def load_config():
    path = 'output/run_config.json'
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

def get_run_params(df):
    """config에서 학습범위·예측기간·모델 목록을 읽어 반환. 없으면 데이터 기반 기본값."""
    cfg = load_config()
    valid = df[df['demand'].notna() & (df['demand'] > 0)]['date']
    default_end   = valid.max()
    default_start = df['date'].min()
    train_start = pd.Timestamp(cfg.get('train_start', str(default_start.date())))
    train_end   = pd.Timestamp(cfg.get('train_end',   str(default_end.date())))
    horizon     = int(cfg.get('forecast_horizon', 28))
    models      = cfg.get('models', ['prophet', 'lgb', 'xgb', 'sarima'])
    return train_start, train_end, horizon, models

def make_future_df(base_df, train_end, horizon):
    """학습 데이터 뒤에 horizon개의 빈 행(NaN demand)을 추가해 반환."""
    future_dates = pd.date_range(train_end + pd.Timedelta(days=1), periods=horizon)
    future_rows  = pd.DataFrame({
        'date':        future_dates,
        'dow':         future_dates.strftime('%A'),
        'demand':      np.nan,
        'day_off':     0,
        'nat_holiday': 0,
    })
    return pd.concat([base_df, future_rows], ignore_index=True)

def load_data(path="data/retail_sales_history.xlsx"):
    df = pd.read_excel(path)
    df.columns = ['date', 'dow', 'demand', 'day_off', 'nat_holiday']
    df['date'] = pd.to_datetime(df['date'])
    return df

def _days_to_event(df, col, forward=True):
    result, flags = [], df[col].values
    for i in range(len(flags)):
        dist = 999
        rng = range(i+1, min(i+30, len(flags))) if forward else range(i-1, max(i-30, -1), -1)
        for j in rng:
            if flags[j] == 1:
                dist = abs(j - i)
                break
        result.append(dist)
    return result

def make_features(df):
    df = df.copy()

    df['year']       = df['date'].dt.year
    df['month']      = df['date'].dt.month.astype('category')
    df['week']       = df['date'].dt.isocalendar().week.astype(int)
    df['dow_num']    = df['date'].dt.dayofweek.astype('category')
    df['is_weekend'] = (df['date'].dt.dayofweek >= 5).astype(int)
    df['is_friday']  = (df['date'].dt.dayofweek == 4).astype(int)
    df['trend']      = (df['date'] - df['date'].min()).dt.days

    df['sin_week']  = np.sin(2 * np.pi * df['week'] / 52)
    df['cos_week']  = np.cos(2 * np.pi * df['week'] / 52)
    df['sin_month'] = np.sin(2 * np.pi * df['month'].astype(int) / 12)
    df['cos_month'] = np.cos(2 * np.pi * df['month'].astype(int) / 12)

    df['days_to_next_holiday']   = _days_to_event(df, 'nat_holiday', forward=True)
    df['days_from_last_holiday'] = _days_to_event(df, 'nat_holiday', forward=False)

    df['lag_7']         = df['demand'].shift(7)
    df['lag_14']        = df['demand'].shift(14)
    df['lag_28']        = df['demand'].shift(28)
    df['rolling_7']     = df['demand'].shift(1).rolling(7).mean()
    df['rolling_28']    = df['demand'].shift(1).rolling(28).mean()
    df['rolling_std_7'] = df['demand'].shift(1).rolling(7).std()

    df['dow_month'] = df['dow_num'].astype(str) + '_' + df['month'].astype(str)

    return df

FEATURE_COLS = [
    'dow_num', 'is_weekend', 'is_friday',
    'month', 'week', 'year', 'trend',
    'sin_week', 'cos_week', 'sin_month', 'cos_month',
    'nat_holiday', 'days_to_next_holiday', 'days_from_last_holiday',
    'lag_7', 'lag_14', 'lag_28',
    'rolling_7', 'rolling_28', 'rolling_std_7',
]

LGB_CAT_FEATURES = ['dow_num', 'month']
