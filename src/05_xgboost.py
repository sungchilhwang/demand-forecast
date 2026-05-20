import sys, os
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

import xgboost as xgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from preprocess import load_data, make_features, FEATURE_COLS, get_run_params, make_future_df

def tune_xgboost(X_train, y_train, n_trials=50):
    import json
    from sklearn.model_selection import TimeSeriesSplit

    def objective(trial):
        params = {
            'n_estimators':     trial.suggest_int('n_estimators', 200, 800),
            'max_depth':        trial.suggest_int('max_depth', 3, 8),
            'learning_rate':    trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'subsample':        trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha':        trial.suggest_float('reg_alpha', 1e-4, 2.0, log=True),
            'reg_lambda':       trial.suggest_float('reg_lambda', 1e-4, 2.0, log=True),
            'objective':        'reg:absoluteerror',
            'random_state':     42, 'n_jobs': -1,
        }
        tss = TimeSeriesSplit(n_splits=5)
        mape_list = []
        for tr_idx, val_idx in tss.split(X_train):
            m = xgb.XGBRegressor(**params, verbosity=0, early_stopping_rounds=30)
            m.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx],
                  eval_set=[(X_train.iloc[val_idx], y_train.iloc[val_idx])],
                  verbose=False)
            pred = m.predict(X_train.iloc[val_idx])
            act  = y_train.iloc[val_idx].values
            mask = act != 0
            mape_list.append(np.mean(np.abs((pred[mask]-act[mask])/act[mask]))*100)
        return np.mean(mape_list)

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best_params = study.best_params
    print(f"\n✅ Optuna 완료 | 최적 MAPE: {study.best_value:.2f}%")
    print(f"   최적 파라미터: {best_params}")
    os.makedirs('output', exist_ok=True)
    with open('output/xgb_best_params.json', 'w') as f:
        json.dump({'params': best_params, 'cv_mape': study.best_value}, f, indent=2)
    print("   파라미터 저장: output/xgb_best_params.json")
    return best_params

def predict_xgb_recursive(model, combined_df, pred_indices):
    predictions = []
    for idx in pred_indices:
        combined_df.loc[idx, 'lag_7']         = combined_df.loc[idx-7,  'demand']
        combined_df.loc[idx, 'lag_14']        = combined_df.loc[idx-14, 'demand']
        combined_df.loc[idx, 'lag_28']        = combined_df.loc[idx-28, 'demand']
        combined_df.loc[idx, 'rolling_7']     = combined_df.loc[idx-7:idx-1, 'demand'].mean()
        combined_df.loc[idx, 'rolling_28']    = combined_df.loc[idx-28:idx-1,'demand'].mean()
        combined_df.loc[idx, 'rolling_std_7'] = combined_df.loc[idx-7:idx-1, 'demand'].std()

        # XGBoost는 category dtype 지원 안 함 → int 변환
        row = combined_df.loc[[idx], FEATURE_COLS].copy()
        for col in row.select_dtypes('category').columns:
            row[col] = row[col].astype(int)

        val = max(0, float(model.predict(row)[0]))
        predictions.append(val)
        combined_df.loc[idx, 'demand'] = val
    return np.array(predictions)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--tune',     action='store_true')
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()

    os.makedirs('output', exist_ok=True)
    df = load_data()
    train_start, train_end, horizon, _ = get_run_params(df)
    print(f"학습: {train_start.date()} ~ {train_end.date()}, 예측: {horizon}일")

    base_df = df[(df['date'] >= train_start) & (df['date'] <= train_end)]
    df_feat = make_features(base_df)
    df_feat = df_feat[df_feat['day_off'] == 0].reset_index(drop=True)

    for col in df_feat.select_dtypes('category').columns:
        df_feat[col] = df_feat[col].astype(int)

    train_df = df_feat.dropna(subset=FEATURE_COLS)
    X_train  = train_df[FEATURE_COLS]
    y_train  = train_df['demand']

    if args.tune:
        print("Optuna 하이퍼파라미터 튜닝 (50 trials)...")
        best_params = tune_xgboost(X_train, y_train, n_trials=50)
    else:
        best_params = {
            'n_estimators': 600, 'max_depth': 5, 'learning_rate': 0.05,
            'subsample': 0.85, 'colsample_bytree': 0.85,
            'reg_alpha': 0.1,  'reg_lambda': 1.0,
            'objective': 'reg:absoluteerror', 'random_state': 42, 'n_jobs': -1,
        }

    print("\nXGBoost 학습 중...")
    model = xgb.XGBRegressor(**best_params, verbosity=0)
    model.fit(X_train, y_train)

    future_dates  = pd.date_range(train_end + pd.Timedelta(days=1), periods=horizon)
    combined      = make_future_df(base_df, train_end, horizon)
    combined_feat = make_features(combined).reset_index(drop=True)
    for col in combined_feat.select_dtypes('category').columns:
        combined_feat[col] = combined_feat[col].astype(int)
    pred_idx = combined_feat[combined_feat['date'].isin(future_dates)].index.tolist()

    preds = predict_xgb_recursive(model, combined_feat, pred_idx)

    result = pd.DataFrame({'date': future_dates, 'xgb_pred': np.round(preds).astype(int)})
    result.to_csv('output/xgb_predictions.csv', index=False)
    print(f"\n✅ XGBoost 예측 완료 ({horizon}일)")
    print(result.to_string(index=False))
