import sys, os
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def compute_weights(mape_dict: dict) -> dict:
    inv   = {k: 1 / v for k, v in mape_dict.items()}
    total = sum(inv.values())
    w     = {k: v / total for k, v in inv.items()}
    print("\n📊 앙상블 가중치 (CV MAPE 역수 기반):")
    for name, weight in sorted(w.items(), key=lambda x: -x[1]):
        print(f"  {name:12s}: {weight:.3f}  (MAPE {mape_dict[name]:.2f}%)")
    return w

def ensemble_predict(pred_dict: dict, weights: dict) -> np.ndarray:
    result = np.zeros(len(next(iter(pred_dict.values()))))
    for name, preds in pred_dict.items():
        result += weights[name] * np.array(preds)
    return np.maximum(0, np.round(result)).astype(int)

def save_predictions(dates, preds, path='output/predictions.csv'):
    df = pd.DataFrame({'date': dates, 'demand_forecast': preds})
    df.to_csv(path, index=False)
    print(f"\n✅ 예측값 저장: {path}")
    print(df.to_string(index=False))
    return df

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='output/predictions.csv')
    parser.add_argument('--weights', default=None,
                        help='예: lgb=0.45,prophet=0.25,xgb=0.20,sarima=0.10')
    args = parser.parse_args()

    os.makedirs('output', exist_ok=True)

    # run_config에서 예측 기간·활성 모델 읽기
    import json as _json
    cfg = {}
    if os.path.exists('output/run_config.json'):
        with open('output/run_config.json') as f:
            cfg = _json.load(f)
    horizon       = int(cfg.get('forecast_horizon', 28))
    enabled       = cfg.get('models', ['prophet', 'lgb', 'xgb', 'sarima'])
    train_end_str = cfg.get('train_end')
    if train_end_str:
        predict_start = pd.Timestamp(train_end_str) + pd.Timedelta(days=1)
    else:
        predict_start = pd.Timestamp('2016-04-25')
    future_dates = pd.date_range(predict_start, periods=horizon)

    # 각 모델 예측값 로드 (활성화된 모델만)
    pred_dict = {}
    for name, fname in [('lgb','lgb_predictions.csv'),
                         ('prophet','prophet_predictions.csv'),
                         ('xgb','xgb_predictions.csv'),
                         ('sarima','sarima_predictions.csv')]:
        if name not in enabled:
            print(f"⏭️  {name} 비활성화 — 제외")
            continue
        fpath = f'output/{fname}'
        if os.path.exists(fpath):
            col = [c for c in pd.read_csv(fpath).columns if c != 'date'][0]
            pred_dict[name] = pd.read_csv(fpath)[col].values
            print(f"✅ {name} 예측값 로드: {fpath}")
        else:
            print(f"⚠️  {fpath} 없음 — 해당 모델 제외")

    if not pred_dict:
        print("❌ 예측 파일 없음. 각 모델 스크립트를 먼저 실행하세요.")
        sys.exit(1)

    if args.weights:
        w = {}
        for item in args.weights.split(','):
            k, v = item.split('=')
            w[k.strip()] = float(v)
        total = sum(w.values())
        w = {k: v/total for k, v in w.items()}
        w = {k: w[k] for k in pred_dict}
    elif os.path.exists('output/cv_weights.json'):
        import json
        with open('output/cv_weights.json') as f:
            cv_data = json.load(f)
        w = {}
        for item in cv_data['weights'].split(','):
            k, v = item.split('=')
            w[k.strip()] = float(v)
        total = sum(w.values())
        w = {k: v/total for k, v in w.items()}
        w = {k: w.get(k, 0) for k in pred_dict}
        print("CV MAPE 기반 가중치 자동 로드:")
        for k, v in sorted(w.items(), key=lambda x: -x[1]):
            mape_val = cv_data['mapes'].get({'lgb':'LightGBM','prophet':'Prophet','xgb':'XGBoost','sarima':'SARIMA'}[k], '-')
            print(f"  {k:<10}: {v:.3f}  (CV MAPE {mape_val:.2f}%)" if isinstance(mape_val, float) else f"  {k}: {v:.3f}")
    else:
        equal_mape = {k: 5.0 for k in pred_dict}
        w = compute_weights(equal_mape)

    final_preds = ensemble_predict(pred_dict, w)
    result_df   = save_predictions(future_dates, final_preds, args.output)

    # 시각화
    plt.figure(figsize=(14, 5))
    for name, preds in pred_dict.items():
        plt.plot(future_dates, preds, '--', alpha=0.5, label=name)
    plt.plot(future_dates, final_preds, 'k-', linewidth=2, label='앙상블 최종')
    plt.title(f'수요예측 결과 ({future_dates[0].date()} ~ {future_dates[-1].date()})', fontsize=13, fontweight='bold')
    plt.xlabel('날짜')
    plt.ylabel('판매량')
    plt.legend()
    plt.tight_layout()
    plt.savefig('output/forecast_chart.png', dpi=150)
    plt.close()
    print("✅ 예측 차트 저장: output/forecast_chart.png")
