import numpy as np
import pandas as pd

def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)

def smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denom = (np.abs(actual) + np.abs(predicted)) / 2
    mask = denom != 0
    return float(np.mean(np.abs(actual[mask] - predicted[mask]) / denom[mask]) * 100)

def walk_forward_cv(df, model_fn, n_folds=5, horizon=28):
    results = []
    base = df[df['day_off'] == 0].reset_index(drop=True)

    for fold in range(n_folds):
        val_end   = len(base) - fold * horizon
        val_start = val_end - horizon
        if val_start < 365:
            break

        train_f = base.iloc[:val_start].copy()
        val_f   = base.iloc[val_start:val_end].copy()
        preds   = model_fn(train_f, val_f)
        actual  = val_f['demand'].values

        results.append({
            'fold':      n_folds - fold,
            'val_start': val_f['date'].iloc[0].date(),
            'val_end':   val_f['date'].iloc[-1].date(),
            'MAPE':      round(mape(actual, preds), 2),
            'sMAPE':     round(smape(actual, preds), 2),
            'n_train':   val_start,
        })
        r = results[-1]
        print(f"Fold {r['fold']} | {r['val_start']}~{r['val_end']} | MAPE: {r['MAPE']:.2f}%")

    return pd.DataFrame(results)

def print_model_comparison(cv_results: dict):
    print("\n" + "="*65)
    print(f"{'모델':<15} {'평균 MAPE':>10} {'std':>8} {'최소':>8} {'최대':>8}")
    print("="*65)
    for name, df in cv_results.items():
        print(f"{name:<15} {df['MAPE'].mean():>9.2f}% {df['MAPE'].std():>7.2f} "
              f"{df['MAPE'].min():>7.2f} {df['MAPE'].max():>7.2f}")
    print("="*65)
