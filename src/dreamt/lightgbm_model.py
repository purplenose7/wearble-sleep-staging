import json
import warnings
from pathlib import Path
import joblib
from sklearn.preprocessing import LabelEncoder
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, cohen_kappa_score
import lightgbm as lgb
from collections import Counter


STAGE_MAP = {'W': 'W', 'Wake': 'W', 'N1': 'N1', 'N2': 'N2', 'N3': 'N3', 'R': 'R', 'REM': 'R'}
CLASS_NAMES = ['N1', 'N2', 'N3', 'R', 'W']
CLS_TO_INT = {c: i for i, c in enumerate(CLASS_NAMES)}
K = len(CLASS_NAMES)
CLS = np.arange(K)

def build_engineered_features(df, df_usable):
    meta_cols = ['participant', 'epoch_number', 'label', 'usable', 'reason', 'target']
    base_cols = [c for c in df.columns if c not in meta_cols]
    full = df.sort_values(['participant', 'epoch_number'])
    g = full.groupby('participant')[base_cols]
    z = ((full[base_cols] - g.transform('mean')) / (g.transform('std') + 1e-8)).add_suffix('_z')
    zg = z.groupby(full['participant'])

    parts = [full[base_cols], z]
    for k in (1, 2, 4):
        parts += [zg.shift(k).add_suffix(f'_lag{k}'), zg.shift(-k).add_suffix(f'_lead{k}')]
    for w in (5, 11):
        parts.append(zg.rolling(w, center=True, min_periods=1).mean()
                       .reset_index(level=0, drop=True).add_suffix(f'_roll{w}'))
    ep = full.groupby('participant')['epoch_number']
    parts.append(((full['epoch_number'] - ep.transform('min')) /
                  (ep.transform('max') - ep.transform('min') + 1e-8)).rename('rel_time'))

    feat_df = pd.concat(parts, axis=1).loc[df_usable.index]
    X_eng = np.ascontiguousarray(feat_df.to_numpy(), dtype=np.float32)
    return feat_df, X_eng

def load_tuned_params(params_json_path):
    with open(params_json_path, 'r') as f:
        per_fold = json.load(f)
    consensus = {}
    for k in next(iter(per_fold.values())).keys():
        vals = [fp[k] for fp in per_fold.values()]
        if isinstance(vals[0], bool):
            consensus[k] = Counter(vals).most_common(1)[0][0]
        elif isinstance(vals[0], int):
            consensus[k] = int(np.median(vals))
        else:
            consensus[k] = float(np.median(vals))
    return per_fold, consensus

def evaluate_sensor_ablation(parquet_path, folds_path, params_json_path, config):
    seed = config['seed']
    df=pd.read_parquet(parquet_path) 
    df_usable=df[df.usable].copy()
    df_usable=df_usable[df_usable['label'].notna()].copy()
    df_folds=pd.read_csv(folds_path) 
    per_fold_params, _ = load_tuned_params(params_json_path)
    feat_df, _ = build_engineered_features(df, df_usable)


    folds=[]
    for fold_idx in sorted(df_folds['fold'].unique()):
        val_parts=df_folds[df_folds['fold'] == fold_idx]['participant'].values
        val_mask=df_usable['participant'].isin(val_parts)
        train_idx=np.where(~val_mask)[0]
        val_idx=np.where(val_mask)[0]
        folds.append((fold_idx, train_idx, val_idx))

    all_feature_cols = list(feat_df.columns)
    hr_base = ['HR', 'ibi', 'sdnn', 'rmssd', 'pnn50', 'beat_count', 'dominant_freq']
    acc_base = ['mag', 'jerk', 'sd_x', 'sd_y', 'sd_z', 'share_away_1g', 'angle_change']
    eda_temp_base = ['eda', 'temp']
    hr_cols = [c for c in all_feature_cols if any(k in c for k in hr_base)]+['rel_time']
    acc_cols = [c for c in all_feature_cols if any(k in c for k in acc_base)]+['rel_time']
    eda_temp_cols = [c for c in all_feature_cols if any(k in c for k in eda_temp_base)]+['rel_time']
    ablation_configs={'A0(rel_time only)':['rel_time'],'A1(HR/HRV only)': hr_cols,'A2(Movement only)': acc_cols,
                      'A3(EDA+TEMP only)': eda_temp_cols,'A4(All Combined)': all_feature_cols}

    results={}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        
        for config_name, feature_subset in ablation_configs.items():
            X_sub = np.ascontiguousarray(feat_df[feature_subset].values, dtype=np.float32)
            y=df_usable['label'].map(STAGE_MAP).map(CLS_TO_INT).to_numpy()
            
            fold_macro_f1s=[]
            fold_bal_accs=[]
            fold_kappas=[]
            
            for fold_idx, train_idx, val_idx in folds:
                X_tr, y_tr = X_sub[train_idx], y[train_idx]
                X_val, y_val = X_sub[val_idx], y[val_idx]

                json_key = f"fold_{fold_idx + 1}" if f"fold_{fold_idx + 1}" in per_fold_params else f"fold_{fold_idx}"
                model = lgb.LGBMClassifier(**per_fold_params[json_key],class_weight='balanced',
                                           objective='multiclass',subsample_freq=1,random_state=seed,n_jobs=-1,verbosity=-1)

                model.fit(X_tr, y_tr)
                preds=model.predict(X_val)
                
                fold_macro_f1s.append(f1_score(y_val, preds, average='macro', labels=CLS, zero_division=0))
                fold_bal_accs.append(balanced_accuracy_score(y_val, preds))
                fold_kappas.append(cohen_kappa_score(y_val, preds, labels=CLS))
                
            results[config_name]={'Macro_F1_Mean': np.mean(fold_macro_f1s),'Macro_F1_SD': np.std(fold_macro_f1s),'Bal_Acc_Mean': np.mean(fold_bal_accs),'Kappa_Mean': np.mean(fold_kappas),'Fold_F1s': fold_macro_f1s}

    summary_rows=[]
    for name, res in results.items():
        summary_rows.append({'Configuration': name,'Macro-F1(Mean ± SD)': f"{res['Macro_F1_Mean']:.4f} ± {res['Macro_F1_SD']:.4f}",'Balanced Accuracy': f"{res['Bal_Acc_Mean']:.4f}",'Cohen\'s Kappa': f"{res['Kappa_Mean']:.4f}"})

    df_summary=pd.DataFrame(summary_rows)
    print("Sensor Ablation Results(DREAMT)")
    print(df_summary)

    best_single_name=max(['A1(HR/HRV only)', 'A2(Movement only)', 'A3(EDA+TEMP only)'], key=lambda k: results[k]['Macro_F1_Mean'])
    best_single_f1=results[best_single_name]['Macro_F1_Mean']
    combined_f1=results['A4(All Combined)']['Macro_F1_Mean']
    combined_sd=results['A4(All Combined)']['Macro_F1_SD']

    margin=combined_f1-best_single_f1
    if margin > combined_sd:
        print(f"Outcome: Multimodal combination helps.")
        print(f"Reason: Combined A4({combined_f1:.4f}) outperforms best single-sensor {best_single_name}({best_single_f1:.4f}) by {margin:.4f}, which exceeds the fold-to-fold SD threshold({combined_sd:.4f}).")
    else:
        print(f"Outcome: Multimodal combination provides no unambiguous gain.")
        print(f"Reason: Gain over best single sensor({margin:.4f}) does not exceed the fold-to-fold spread({combined_sd:.4f}).")

def generate_oof(results_dir, parquet_file, folds_path, params_json_path, config):
    tables_dir = results_dir/'tables'
    figures_dir = results_dir/'figures'
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    use_smooth = config.get('use_smoothing', False)

    df = pd.read_parquet(parquet_file)
    df_folds = pd.read_csv(folds_path)

    stage_map = {'W': 'W', 'R': 'R', 'Wake': 'W', 'N1': 'N1', 'N2': 'N2', 'N3': 'N3', 'REM': 'R'}
    df_usable = df[df.usable].copy()
    df_usable['target'] = df_usable['label'].map(stage_map)
    df_usable = df_usable[df_usable['target'].notna()].copy()

    df_usable['fold'] = df_usable['participant'].map(df_folds.set_index('participant')['fold'])
    assert df_usable['fold'].notna().all()
    print("Leakage Audit")
    leakage_detected = False

    for fold_idx in sorted(df_usable['fold'].unique()):
        train_parts = set(df_usable[df_usable['fold'] != fold_idx]['participant'])
        test_parts = set(df_usable[df_usable['fold'] == fold_idx]['participant'])
        overlap = train_parts.intersection(test_parts)
        
        print(f"\tFold {fold_idx}: Train Participants: {len(train_parts)}\n\t\t \
              Test Participants: {len(test_parts)}\n\t\tOverlap: {len(overlap)}")
        if len(overlap)>0:
            leakage_detected = True

    if not leakage_detected:
        print("Success: 0 overlaps found across all 5 folds.\n")
    else:
        raise ValueError("Leakage Error: Participant overlap detected between train and test folds.")

    oof_df = df_usable[['participant', 'epoch_number', 'target', 'fold']].copy()
    
    per_fold_params, _ = load_tuned_params(params_json_path)
    _, X_eng = build_engineered_features(df, df_usable)
    y = df_usable['target'].map(CLS_TO_INT).to_numpy()
    groups = df_usable['participant'].to_numpy()
    epoch_no = df_usable['epoch_number'].to_numpy()
    class_names = CLASS_NAMES

    outer_folds = [
        (np.where(df_usable['fold'].to_numpy() != f)[0], np.where(df_usable['fold'].to_numpy() == f)[0])
        for f in sorted(df_usable['fold'].unique())
    ]

    def score(yt, yp):
        return (
            f1_score(yt, yp, average='macro', labels=CLS, zero_division=0),
            balanced_accuracy_score(yt, yp),
            cohen_kappa_score(yt, yp, labels=CLS)
        )
    
    part_idx = {p: np.where(groups == p)[0][np.argsort(epoch_no[groups == p])] for p in np.unique(groups)}

    def viterbi(logp, logA, logpi):
        T = len(logp)
        d = np.empty((T, K)); b = np.zeros((T, K), int)
        d[0] = logpi + logp[0]
        for t in range(1, T):
            s = d[t-1][:, None] + logA
            b[t] = s.argmax(0); d[t] = s.max(0) + logp[t]
        path = np.empty(T, int); path[-1] = d[-1].argmax()
        for t in range(T-1, 0, -1):
            path[t-1] = b[t, path[t]]
        return path

    oof_proba = np.full((len(y), K), np.nan, dtype=np.float32)
    oof_smooth = np.full(len(y), -1, dtype=int)
    fold_of = np.full(len(y), -1, dtype=int)
    raw_scores, smooth_scores = [], []

    for fold_idx, (tr, va) in enumerate(outer_folds):
        fold_ids = sorted(df_folds['fold'].unique())
        json_key = f"fold_{fold_ids.index(fold_idx) + 1}"
        model = lgb.LGBMClassifier(**per_fold_params[json_key],class_weight='balanced',objective='multiclass',
                                   subsample_freq=1,random_state=config['seed'],n_jobs=-1,verbosity=-1).fit(X_eng[tr], y[tr])

        proba = model.predict_proba(X_eng[va])
        oof_proba[va] = proba
        fold_of[va] = fold_idx

        if use_smooth:
            A = np.ones((K, K))
            for p in np.unique(groups[tr]):
                s = y[part_idx[p]]
                np.add.at(A, (s[:-1], s[1:]), 1)
            A /= A.sum(1, keepdims=True)
            logA, logpi = np.log(A), np.log(np.bincount(y[tr], minlength=K) / len(tr))

            va_set = set(va)
            pos = {i: j for j, i in enumerate(va)}
            for p in np.unique(groups[va]):
                idx = part_idx[p]
                local = [pos[i] for i in idx]
                oof_smooth[idx] = viterbi(np.log(proba[local] + 1e-6), logA, logpi)

            smooth_scores.append(score(y[va], oof_smooth[va]))
        
        raw_scores.append(score(y[va], proba.argmax(1)))
        print(f"Fold {fold_idx+1}: raw F1 {raw_scores[-1][0]:.4f}")

    assert not np.isnan(oof_proba).any()

    oof_df = df_usable[['participant', 'epoch_number', 'target']].copy()
    oof_df['fold'] = fold_of
    oof_df['y_true'] = y
    oof_df['y_pred'] = oof_proba.argmax(1)
    if use_smooth:
        oof_df['y_pred_smooth'] = oof_smooth
    for i, c in enumerate(class_names):
        oof_df[f'proba_{c}'] = oof_proba[:, i]
    oof_df.to_parquet(tables_dir/'dreamt_oof_predictions.parquet', index=False)

    cv = {'outer_fold': range(1, len(raw_scores) + 1),
        'f1': [s[0] for s in raw_scores], 'bal_acc': [s[1] for s in raw_scores],
        'kappa': [s[2] for s in raw_scores]}
    pd.DataFrame(cv).to_csv(results_dir/'outer_cv_results.csv', index=False)

def freeze_model(frozen_dir, parquet_path, params_json_path,config):
    frozen_dir = Path(frozen_dir)
    frozen_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(parquet_path)
    df_usable = df[df['usable']].copy()
    df_usable['target'] = df_usable['label'].map(STAGE_MAP)
    df_usable = df_usable[df_usable['target'].notna()].copy()

    feat_df, X_eng = build_engineered_features(df, df_usable)
    y = df_usable['target'].map(CLS_TO_INT).to_numpy()
    _, consensus_params = load_tuned_params(params_json_path)

    # Fit 1 final model on 100% of DREAMT using consensus tuned hyperparameters
    final_model = lgb.LGBMClassifier(**consensus_params,class_weight='balanced',objective='multiclass',
                                     subsample_freq=1,random_state=config['seed'],n_jobs=-1,verbosity=-1)
    final_model.fit(X_eng, y)

    # Compute full-dataset HMM transition matrices for inference Viterbi
    groups = df_usable['participant'].to_numpy()
    epoch_no = df_usable['epoch_number'].to_numpy()
    part_idx = {p: np.where(groups == p)[0][np.argsort(epoch_no[groups == p])] for p in np.unique(groups)}

    A = np.ones((K, K))
    for p in np.unique(groups):
        s = y[part_idx[p]]
        np.add.at(A, (s[:-1], s[1:]), 1)
    A /= A.sum(1, keepdims=True)

    out_path = frozen_dir / 'dreamt_lgbm_frozen.joblib'
    joblib.dump({'model': final_model,'params': consensus_params,'feature_cols': list(feat_df.columns),
                 'class_names': CLASS_NAMES}, out_path)
    print(f"Frozen model bundle saved to: {out_path}")
