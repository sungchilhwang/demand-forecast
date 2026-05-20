import numpy as np
from preprocess import FEATURE_COLS

def predict_lgb_recursive_cv(model, feat_df, pred_indices):
    predictions = []
    for idx in pred_indices:
        feat_df.loc[idx, 'lag_7']         = feat_df.loc[idx-7,  'demand']
        feat_df.loc[idx, 'lag_14']        = feat_df.loc[idx-14, 'demand']
        feat_df.loc[idx, 'lag_28']        = feat_df.loc[idx-28, 'demand']
        feat_df.loc[idx, 'rolling_7']     = feat_df.loc[idx-7:idx-1,  'demand'].mean()
        feat_df.loc[idx, 'rolling_28']    = feat_df.loc[idx-28:idx-1, 'demand'].mean()
        feat_df.loc[idx, 'rolling_std_7'] = feat_df.loc[idx-7:idx-1,  'demand'].std()
        X = feat_df.loc[[idx], FEATURE_COLS]
        val = max(0, float(model.predict(X)[0]))
        predictions.append(val)
        feat_df.loc[idx, 'demand'] = val
    return np.array(predictions)
