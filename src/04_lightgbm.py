import sys, os
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

import lightgbm as lgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from preprocess import load_data, make_features, FEATURE_COLS, LGB_CAT_FEATURES, get_run_params, make_future_df

def tune_lightgbm(X_train, y_train, n_trials=80):
    import json
    from sklearn.model_selection import TimeSeriesSplit

    def objective(trial):
        params = {
            'boosting_type':     trial.suggest_categorical('boosting_type', ['gbdt', 'dart']),
            'n_estimators':      trial.suggest_int('n_estimators', 300, 1200),
            'learning_rate':     trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
            'num_leaves':        trial.suggest_int('num_leaves', 20, 150),
            'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
            'subsample':         trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree':  trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha':         trial.suggest_float('reg_alpha', 1e-4, 5.0, log=True),
            'reg_lambda':        trial.suggest_float('reg_lambda', 1e-4, 5.0, log=True),
            'metric':            'mape',
            'verbose':           -1,
            'random_state':      42,
        }
        tss = TimeSeriesSplit(n_splits=5)
        mape_list = []
        for tr_idx, val_idx in tss.split(X_train):
            m = lgb.LGBMRegressor(**params)
            m.fit(
                X_train.iloc[tr_idx], y_train.iloc[tr_idx],
                eval_set=[(X_train.iloc[val_idx], y_train.iloc[val_idx])],
                categorical_feature=LGB_CAT_FEATURES,
                callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)],
            )
            pred = m.predict(X_train.iloc[val_idx])
            act  = y_train.iloc[val_idx].values
            mask = act != 0
            mape_list.append(np.mean(np.abs((pred[mask] - act[mask]) / act[mask])) * 100)
        return np.mean(mape_list)

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best_params = study.best_params
    print(f"\n✅ Optuna 완료 | 최적 MAPE: {study.best_value:.2f}%")
    print(f"   최적 파라미터: {best_params}")
    os.makedirs('output', exist_ok=True)
    with open('output/lgb_best_params.json', 'w') as f:
        json.dump({'params': best_params, 'cv_mape': study.best_value}, f, indent=2)
    print("   파라미터 저장: output/lgb_best_params.json")
    return best_params

def train_lightgbm(X_train, y_train, X_val, y_val, best_params):
    best_params = dict(best_params)
    best_params.update({'metric': 'mape', 'verbose': -1, 'random_state': 42})
    model = lgb.LGBMRegressor(**best_params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        categorical_feature=LGB_CAT_FEATURES,
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=True),
            lgb.log_evaluation(period=100),
        ],
    )
    return model

def predict_lgb_recursive(model, combined_df, pred_indices):
    predictions = []
    for idx in pred_indices:
        combined_df.loc[idx, 'lag_7']         = combined_df.loc[idx - 7,  'demand']
        combined_df.loc[idx, 'lag_14']        = combined_df.loc[idx - 14, 'demand']
        combined_df.loc[idx, 'lag_28']        = combined_df.loc[idx - 28, 'demand']
        combined_df.loc[idx, 'rolling_7']     = combined_df.loc[idx-7:idx-1,  'demand'].mean()
        combined_df.loc[idx, 'rolling_28']    = combined_df.loc[idx-28:idx-1, 'demand'].mean()
        combined_df.loc[idx, 'rolling_std_7'] = combined_df.loc[idx-7:idx-1,  'demand'].std()

        X = combined_df.loc[[idx], FEATURE_COLS]
        val = max(0, float(model.predict(X)[0]))
        predictions.append(val)
        combined_df.loc[idx, 'demand'] = val
    return np.array(predictions)

def plot_shap_importance(model, X_train, save_path='output/lgb_shap_importance.png'):
    import shap
    print("SHAP 값 계산 중...")
    sample = X_train.sample(min(500, len(X_train)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(sample)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, sample, plot_type='bar', max_display=15, show=False)
    plt.title('LightGBM Feature Importance (SHAP Values)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"✅ SHAP 중요도 저장: {save_path}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--tune',       action='store_true')
    parser.add_argument('--validate',   action='store_true')
    parser.add_argument('--shap',       action='store_true')
    parser.add_argument('--quick-test', action='store_true')
    args = parser.parse_args()

    os.makedirs('output', exist_ok=True)
    df = load_data()
    train_start, train_end, horizon, _ = get_run_params(df)
    print(f"학습: {train_start.date()} ~ {train_end.date()}, 예측: {horizon}일")

    base_df  = df[(df['date'] >= train_start) & (df['date'] <= train_end)]
    df_feat  = make_features(base_df)
    df_feat  = df_feat[df_feat['day_off'] == 0].reset_index(drop=True)

    train_df = df_feat.dropna(subset=FEATURE_COLS)
    X_train  = train_df[FEATURE_COLS]
    y_train  = train_df['demand']

    val_start = train_df.iloc[int(len(train_df)*0.85):].index[0]
    X_val = train_df.loc[val_start:, FEATURE_COLS]
    y_val = train_df.loc[val_start:, 'demand']
    X_tr  = train_df.loc[:val_start-1, FEATURE_COLS]
    y_tr  = train_df.loc[:val_start-1, 'demand']

    if args.tune and not args.quick_test:
        print("Optuna 하이퍼파라미터 튜닝 (80 trials)...")
        best_params = tune_lightgbm(X_train, y_train, n_trials=80)
    else:
        best_params = {
            'boosting_type': 'dart', 'n_estimators': 800,
            'learning_rate': 0.05,   'num_leaves': 63,
            'min_child_samples': 20, 'subsample': 0.85,
            'colsample_bytree': 0.85,'reg_alpha': 0.1, 'reg_lambda': 0.1,
        }

    print("\nLightGBM 최종 학습 중...")
    model = train_lightgbm(X_tr, y_tr, X_val, y_val, best_params)

    # 전체 데이터로 재학습
    model_full = lgb.LGBMRegressor(**{**best_params, 'metric':'mape','verbose':-1,'random_state':42})
    model_full.fit(X_train, y_train, categorical_feature=LGB_CAT_FEATURES,
                   callbacks=[lgb.log_evaluation(-1)])

    # 예측 구간 피처 생성: 학습 데이터 뒤에 미래 행 추가
    future_dates  = pd.date_range(train_end + pd.Timedelta(days=1), periods=horizon)
    combined      = make_future_df(base_df, train_end, horizon)
    combined_feat = make_features(combined).reset_index(drop=True)
    pred_idx      = combined_feat[combined_feat['date'].isin(future_dates)].index.tolist()

    preds = predict_lgb_recursive(model_full, combined_feat, pred_idx)

    result = pd.DataFrame({'date': future_dates, 'lgb_pred': np.round(preds).astype(int)})
    result.to_csv('output/lgb_predictions.csv', index=False)
    print(f"\n✅ LightGBM 예측 완료 ({horizon}일)")
    print(result.to_string(index=False))

    if args.shap:
        plot_shap_importance(model_full, X_train)

    if args.validate:
        from validate import walk_forward_cv
        def lgb_fn(train_f, val_f):
            tf = make_features(train_f).dropna(subset=FEATURE_COLS)
            Xtr = tf[FEATURE_COLS]; ytr = tf['demand']
            m = lgb.LGBMRegressor(**{**best_params,'metric':'mape','verbose':-1,'random_state':42})
            m.fit(Xtr, ytr, categorical_feature=LGB_CAT_FEATURES, callbacks=[lgb.log_evaluation(-1)])
            comb = pd.concat([train_f, val_f], ignore_index=True)
            comb_feat = make_features(comb)
            vidx = comb_feat[comb_feat['date'].isin(val_f['date'].values)].index.tolist()
            return predict_lgb_recursive(m, comb_feat, vidx)

        print("\nWalk-forward CV 검증 중...")
        cv = walk_forward_cv(load_data(), lgb_fn)
        print(f"\nLightGBM 평균 MAPE: {cv['MAPE'].mean():.2f}%")
