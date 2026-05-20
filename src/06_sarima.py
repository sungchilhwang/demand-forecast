import sys, os
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.statespace.sarimax import SARIMAX
from preprocess import load_data, get_run_params

def train_sarima(train_demand, train_exog):
    best_aic, best_order = float('inf'), (1, 1, 1)
    for p in [1, 2]:
        for q in [0, 1]:
            try:
                r = SARIMAX(
                    train_demand, exog=train_exog,
                    order=(p, 1, q),
                    seasonal_order=(1, 1, 1, 7),
                ).fit(disp=False, maxiter=200)
                if r.aic < best_aic:
                    best_aic, best_order = r.aic, (p, 1, q)
            except Exception:
                pass

    model = SARIMAX(
        train_demand, exog=train_exog,
        order=best_order,
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    print(f"SARIMA{best_order}×(1,1,1,7) | AIC={model.aic:.1f}")
    return model

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()

    os.makedirs('output', exist_ok=True)
    df = load_data()
    train_start, train_end, horizon, _ = get_run_params(df)
    print(f"학습: {train_start.date()} ~ {train_end.date()}, 예측: {horizon}일")

    train_df     = df[(df['date'] >= train_start) & (df['date'] <= train_end) & (df['day_off'] == 0)].copy()
    train_demand = train_df.set_index('date')['demand']
    train_exog   = train_df.set_index('date')[['nat_holiday']]

    print("SARIMA 학습 중...")
    model = train_sarima(train_demand, train_exog)

    future_dates = pd.date_range(train_end + pd.Timedelta(days=1), periods=horizon)
    future_exog  = pd.DataFrame({'nat_holiday': [0]*horizon}, index=future_dates)
    forecast     = model.forecast(steps=horizon, exog=future_exog)
    preds        = np.maximum(0, np.round(forecast.values)).astype(int)

    result = pd.DataFrame({'date': future_dates, 'sarima_pred': preds})
    result.to_csv('output/sarima_predictions.csv', index=False)
    print(f"\n✅ SARIMA 예측 완료 ({horizon}일)")
    print(result.to_string(index=False))
