import sys, os
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from preprocess import load_data, make_features, FEATURE_COLS, LGB_CAT_FEATURES
from validate import mape, smape, walk_forward_cv, print_model_comparison

# ── Prophet ──────────────────────────────────────────────────────────────
def prophet_fn(train_f, val_f):
    from prophet import Prophet
    import holidays as hd
    us_holidays = hd.US(years=range(2011, 2017))
    hol_df = pd.DataFrame([{'ds': str(d), 'holiday': n} for d, n in us_holidays.items()])
    hol_df['ds'] = pd.to_datetime(hol_df['ds'])

    model = Prophet(
        holidays=hol_df,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10.0,
        yearly_seasonality=10,
        weekly_seasonality=True,
        daily_seasonality=False,
    )
    model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
    fit_df = train_f.rename(columns={'date': 'ds', 'demand': 'y'})[['ds', 'y']]
    model.fit(fit_df)
    future = pd.DataFrame({'ds': val_f['date'].values})
    preds = np.maximum(0, model.predict(future)['yhat'].values)
    return preds

# ── 튜닝 파라미터 로드 헬퍼 ──────────────────────────────────────────────
def _load_lgb_params():
    import json
    path = 'output/lgb_best_params.json'
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        print(f"  LightGBM 튜닝 파라미터 로드: {path}")
        return saved['params']
    print("  LightGBM 기본 파라미터 사용 (튜닝 파일 없음)")
    return {
        'boosting_type': 'gbdt', 'n_estimators': 500,
        'learning_rate': 0.05,   'num_leaves': 63,
        'min_child_samples': 20, 'subsample': 0.85,
        'colsample_bytree': 0.85,'reg_alpha': 0.1, 'reg_lambda': 0.1,
    }

def _load_xgb_params():
    import json
    path = 'output/xgb_best_params.json'
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        print(f"  XGBoost 튜닝 파라미터 로드: {path}")
        return saved['params']
    print("  XGBoost 기본 파라미터 사용 (튜닝 파일 없음)")
    return {
        'n_estimators': 500, 'max_depth': 5, 'learning_rate': 0.05,
        'subsample': 0.85, 'colsample_bytree': 0.85,
        'reg_alpha': 0.1, 'reg_lambda': 1.0,
    }

# ── LightGBM ─────────────────────────────────────────────────────────────
def lgb_fn(train_f, val_f):
    import lightgbm as lgb

    all_df = load_data()
    cutoff = val_f['date'].max()
    subset = all_df[all_df['date'] <= cutoff].copy()
    feat = make_features(subset).reset_index(drop=True)

    train_dates = set(train_f['date'].dt.date)
    val_dates   = set(val_f['date'].dt.date)

    tr = feat[feat['date'].dt.date.isin(train_dates)].dropna(subset=FEATURE_COLS)
    vl = feat[feat['date'].dt.date.isin(val_dates)]

    params = _load_lgb_params()
    params.update({'metric': 'mape', 'verbose': -1, 'random_state': 42})
    model = lgb.LGBMRegressor(**params)
    model.fit(tr[FEATURE_COLS], tr['demand'],
              categorical_feature=LGB_CAT_FEATURES,
              callbacks=[lgb.log_evaluation(-1)])

    from lightgbm_predict import predict_lgb_recursive_cv
    return predict_lgb_recursive_cv(model, feat, vl.index.tolist())

# ── XGBoost ──────────────────────────────────────────────────────────────
def xgb_fn(train_f, val_f):
    import xgboost as xgb

    all_df = load_data()
    cutoff = val_f['date'].max()
    subset = all_df[all_df['date'] <= cutoff].copy()
    feat = make_features(subset).reset_index(drop=True)
    for col in feat.select_dtypes('category').columns:
        feat[col] = feat[col].astype(int)

    train_dates = set(train_f['date'].dt.date)
    val_dates   = set(val_f['date'].dt.date)

    tr = feat[feat['date'].dt.date.isin(train_dates)].dropna(subset=FEATURE_COLS)
    vl = feat[feat['date'].dt.date.isin(val_dates)]

    params = _load_xgb_params()
    params.update({'objective': 'reg:absoluteerror', 'random_state': 42, 'n_jobs': -1})
    model = xgb.XGBRegressor(**params, verbosity=0)
    model.fit(tr[FEATURE_COLS], tr['demand'])

    predictions = []
    for idx in vl.index.tolist():
        feat.loc[idx, 'lag_7']         = feat.loc[idx-7,  'demand']
        feat.loc[idx, 'lag_14']        = feat.loc[idx-14, 'demand']
        feat.loc[idx, 'lag_28']        = feat.loc[idx-28, 'demand']
        feat.loc[idx, 'rolling_7']     = feat.loc[idx-7:idx-1,  'demand'].mean()
        feat.loc[idx, 'rolling_28']    = feat.loc[idx-28:idx-1, 'demand'].mean()
        feat.loc[idx, 'rolling_std_7'] = feat.loc[idx-7:idx-1,  'demand'].std()
        row = feat.loc[[idx], FEATURE_COLS].copy()
        for col in row.select_dtypes('category').columns:
            row[col] = row[col].astype(int)
        val = max(0, float(model.predict(row)[0]))
        predictions.append(val)
        feat.loc[idx, 'demand'] = val
    return np.array(predictions)

# ── SARIMA ───────────────────────────────────────────────────────────────
def sarima_fn(train_f, val_f):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    demand = train_f.set_index('date')['demand']
    exog   = train_f.set_index('date')[['nat_holiday']]
    demand.index = pd.DatetimeIndex(demand.index).to_period('D')
    exog.index   = demand.index

    model = SARIMAX(
        demand, exog=exog,
        order=(1, 1, 1), seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)

    n = len(val_f)
    future_exog = pd.DataFrame(
        {'nat_holiday': val_f['nat_holiday'].values},
        index=pd.period_range(val_f['date'].iloc[0], periods=n, freq='D'),
    )
    fc = model.forecast(steps=n, exog=future_exog)
    return np.maximum(0, np.round(fc.values)).astype(float)


if __name__ == '__main__':
    import argparse, json
    parser = argparse.ArgumentParser()
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--report', default='output/validation_report.txt')
    args = parser.parse_args()

    os.makedirs('output', exist_ok=True)
    df = load_data()

    cv_results = {}
    model_fns = {
        'Prophet':  prophet_fn,
        'LightGBM': lgb_fn,
        'XGBoost':  xgb_fn,
        'SARIMA':   sarima_fn,
    }

    for name, fn in model_fns.items():
        print(f"\n{'='*55}")
        print(f"  {name} Walk-forward CV ({args.folds}-fold)")
        print('='*55)
        cv_results[name] = walk_forward_cv(df, fn, n_folds=args.folds)

    print_model_comparison(cv_results)

    # MAPE 역수 기반 가중치 계산
    mean_mapes = {name: df['MAPE'].mean() for name, df in cv_results.items()}
    inv   = {k: 1/v for k, v in mean_mapes.items()}
    total = sum(inv.values())
    weights = {k: v/total for k, v in inv.items()}

    key_map = {'Prophet': 'prophet', 'LightGBM': 'lgb', 'XGBoost': 'xgb', 'SARIMA': 'sarima'}
    print("\n최종 앙상블 가중치:")
    weight_args = []
    for name, w in sorted(weights.items(), key=lambda x: -x[1]):
        print(f"  {name:<10}: {w:.3f}  (CV MAPE {mean_mapes[name]:.2f}%)")
        weight_args.append(f"{key_map[name]}={w:.4f}")

    weight_str = ','.join(weight_args)

    # 리포트 저장
    lines = ["=== Walk-forward CV 검증 리포트 ===\n"]
    for name, df_r in cv_results.items():
        lines.append(f"\n[{name}]")
        lines.append(df_r.to_string(index=False))
        lines.append(f"평균 MAPE: {df_r['MAPE'].mean():.2f}%\n")
    lines.append("\n최종 앙상블 가중치:")
    for name, w in sorted(weights.items(), key=lambda x: -x[1]):
        lines.append(f"  {name}: {w:.3f}  (CV MAPE {mean_mapes[name]:.2f}%)")
    with open(args.report, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"\n리포트 저장: {args.report}")
    print(f"\n다음 명령어로 앙상블 재실행:")
    print(f"  python src/07_ensemble.py --weights {weight_str}")

    # 가중치 JSON 저장 (07_ensemble.py 자동 로드용)
    with open('output/cv_weights.json', 'w') as f:
        json.dump({'weights': weight_str, 'mapes': mean_mapes}, f, indent=2)
    print("가중치 저장: output/cv_weights.json")
