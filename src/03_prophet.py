import sys, os
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from preprocess import load_data, get_run_params

def build_prophet_holidays(year_start=2011, year_end=2017):
    import holidays as hd
    us_holidays = hd.US(years=range(year_start, year_end + 1))
    return pd.DataFrame([
        {'ds': str(d), 'holiday': name}
        for d, name in us_holidays.items()
    ]).assign(ds=lambda df: pd.to_datetime(df['ds']))

def train_prophet(df):
    from prophet import Prophet
    holiday_df = build_prophet_holidays()
    model = Prophet(
        holidays=holiday_df,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10.0,
        holidays_prior_scale=10.0,
        yearly_seasonality=10,
        weekly_seasonality=True,
        daily_seasonality=False,
        interval_width=0.95,
    )
    model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
    train_clean = df[df['day_off'] == 0].rename(columns={'date': 'ds', 'demand': 'y'})
    model.fit(train_clean[['ds', 'y']])
    return model

def predict_prophet(model, future_dates):
    future = pd.DataFrame({'ds': future_dates})
    forecast = model.predict(future)
    preds = np.maximum(0, forecast['yhat'].values)
    return preds

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()

    df = load_data()
    train_start, train_end, horizon, _ = get_run_params(df)
    train_df = df[(df['date'] >= train_start) & (df['date'] <= train_end)]

    predict_start = train_end + pd.Timedelta(days=1)
    future_dates  = pd.date_range(predict_start, periods=horizon)
    year_end      = future_dates[-1].year

    # holidays 범위를 학습+예측 기간으로 확장
    holiday_df = build_prophet_holidays(train_start.year, year_end)

    print(f"Prophet 모델 학습 중... (학습: {train_start.date()}~{train_end.date()}, 예측: {horizon}일)")
    from prophet import Prophet
    model = Prophet(
        holidays=holiday_df,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10.0,
        holidays_prior_scale=10.0,
        yearly_seasonality=10,
        weekly_seasonality=True,
        daily_seasonality=False,
        interval_width=0.95,
    )
    model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
    train_clean = train_df[train_df['day_off'] == 0].rename(columns={'date': 'ds', 'demand': 'y'})
    model.fit(train_clean[['ds', 'y']])

    preds = predict_prophet(model, future_dates)

    result = pd.DataFrame({'date': future_dates, 'prophet_pred': np.round(preds).astype(int)})
    os.makedirs('output', exist_ok=True)
    result.to_csv('output/prophet_predictions.csv', index=False)
    print(f"✅ Prophet 예측 완료 ({horizon}일)")
    print(result.to_string(index=False))

    if args.validate:
        from validate import mape, walk_forward_cv
        def prophet_fn(train_f, val_f):
            m = train_prophet(train_f)
            return predict_prophet(m, val_f['date'].values)

        print("\nWalk-forward CV 검증 중...")
        cv_result = walk_forward_cv(df, prophet_fn)
        print(f"\nProphet 평균 MAPE: {cv_result['MAPE'].mean():.2f}%")
