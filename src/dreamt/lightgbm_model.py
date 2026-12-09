import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from collections import Counter
from sklearn.metrics import f1_score, balanced_accuracy_score, cohen_kappa_score
from validation_helper import load_features
import json
from sklearn.model_selection import StratifiedGroupKFold, ParameterSampler
from sklearn.metrics import f1_score

TUNE_SPACE = {'num_leaves': [4, 7, 15],'min_child_samples': [100, 200, 500, 1000],
              'learning_rate': [0.03, 0.05, 0.1],'n_estimators': [100, 200, 400],
              'reg_lambda': [1, 10, 50],'reg_alpha': [0, 1, 5],'colsample_bytree': [0.1, 0.2, 0.4],
              'subsample': [0.5, 0.7, 0.9],'extra_trees': [True, False]}

def tune_engineered(results_dir, parquet_path, folds_path, config, n_iter=20):
    results_dir = Path(results_dir); results_dir.mkdir(parents=True, exist_ok=True)
    seed = config.get('seed', 42)

    df = load_features(parquet_path)
    du = df[df['usable']].copy()
    du['target'] = du['label'].map(STAGE_MAP)
    du = du[du['target'].notna()].copy()
    _, X = build_engineered_features(df, du)
    y = du['target'].map(CLS_TO_INT).to_numpy()
    groups = du['participant'].astype(str).to_numpy()

    # outer folds come from folds.csv, the same assignment used everywhere else
    df_folds = pd.read_csv(folds_path)
    part_fold = dict(zip(df_folds['participant'].astype(str), df_folds['fold']))
    fold_id = du['participant'].astype(str).map(part_fold)
    assert fold_id.notna().all(), "participants missing from folds.csv"
    fold_id = fold_id.to_numpy().astype(int)

    def make(p):
        return lgb.LGBMClassifier(**p, class_weight='balanced', objective='multiclass',
                                  subsample_freq=1, random_state=seed, n_jobs=-1, verbosity=-1)

    best_by_fold, rows = {}, []
    for f in sorted(np.unique(fold_id)):
        tr = np.where(fold_id != f)[0]
        Xo, yo, go = X[tr], y[tr], groups[tr]
        inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(Xo, yo, go))
        best = (-1.0, None)
        for ci, p in enumerate(ParameterSampler(TUNE_SPACE, n_iter=n_iter, random_state=seed + int(f))):
            f1s = [f1_score(yo[v], make(p).fit(Xo[t], yo[t]).predict(Xo[v]),
                            average='macro', labels=CLS, zero_division=0) for t, v in inner]
            rows.append({'fold': int(f), 'candidate': ci + 1, **p,
                         'f1_mean': np.mean(f1s), 'f1_std': np.std(f1s)})
            if np.mean(f1s) > best[0]:
                best = (np.mean(f1s), p)
        best_by_fold[int(f)] = {k: (v.item() if hasattr(v, 'item') else v) for k, v in best[1].items()}
        print(f"Fold {int(f)}: inner F1 {best[0]:.4f} | {best_by_fold[int(f)]}")

    pd.DataFrame(rows).to_csv(results_dir/'tuning_engineered.csv', index=False)
    out = results_dir/'best_params_by_fold.json'
    with open(out, 'w') as fh:
        json.dump({f"fold_{k}": v for k, v in best_by_fold.items()}, fh, indent=2)
    print(f"Tuned params saved to {out}")
    return out

STAGE_MAP = {'W': 'W', 'Wake': 'W', 'N1': 'N1', 'N2': 'N2', 'N3': 'N3', 'R': 'R', 'REM': 'R'}
CLASS_NAMES = ['N1', 'N2', 'N3', 'R', 'W']
CLS_TO_INT = {c: i for i, c in enumerate(CLASS_NAMES)}
K = len(CLASS_NAMES)
CLS = np.arange(K)
META_COLS = ['participant', 'epoch_number', 'label', 'usable', 'reason', 'target', 'fold']

def build_engineered_features(df, df_usable):
    base_cols = [c for c in df.columns if c not in META_COLS]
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

def generate_oof(results_dir, parquet_file, folds_path, params_json_path, config):
    tables_dir = results_dir/'tables'
    figures_dir = results_dir/'figures'
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    use_smooth = config.get('use_smoothing', False)

    df = load_features(parquet_file)
    df_folds = pd.read_csv(folds_path)

    df_usable = df[df.usable].copy()
    df_usable['target'] = df_usable['label'].map(STAGE_MAP)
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

    per_fold_params, _ = load_tuned_params(params_json_path)
    _, X_eng = build_engineered_features(df, df_usable)
    y = df_usable['target'].map(CLS_TO_INT).to_numpy()
    groups = df_usable['participant'].to_numpy()
    epoch_no = df_usable['epoch_number'].to_numpy()
    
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

    outer_folds = {int(f): (np.where(df_usable['fold'].to_numpy() != f)[0],        
                            np.where(df_usable['fold'].to_numpy() == f)[0])
                            for f in sorted(df_usable['fold'].unique())}

    for fold_num, (tr, va) in outer_folds.items():
        model = lgb.LGBMClassifier(**per_fold_params[f"fold_{fold_num}"],
                                   class_weight='balanced', objective='multiclass',
                                   subsample_freq=1, random_state=config['seed'],
                                   n_jobs=-1, verbosity=-1).fit(X_eng[tr], y[tr])

        proba = model.predict_proba(X_eng[va])
        oof_proba[va] = proba
        fold_of[va] = fold_num

        raw_scores.append(score(y[va], proba.argmax(1)))

        if use_smooth:
            A = np.ones((K, K))
            for p in np.unique(groups[tr]):
                s = y[part_idx[p]]
                np.add.at(A, (s[:-1], s[1:]), 1)
            A /= A.sum(1, keepdims=True)
            logA, logpi = np.log(A), np.log(np.bincount(y[tr], minlength=K) / len(tr))

            pos = {i: j for j, i in enumerate(va)}
            for p in np.unique(groups[va]):
                idx = part_idx[p]
                oof_smooth[idx] = viterbi(np.log(proba[[pos[i] for i in idx]] + 1e-6), logA, logpi)
            smooth_scores.append(score(y[va], oof_smooth[va]))

        print(f"Fold {fold_num}: raw F1 {raw_scores[-1][0]:.4f}")

    assert not np.isnan(oof_proba).any()

    cv = {'outer_fold': list(outer_folds.keys()),
        'f1': [s[0] for s in raw_scores], 'bal_acc': [s[1] for s in raw_scores],
        'kappa': [s[2] for s in raw_scores]}
    pd.DataFrame(cv).to_csv(results_dir/'outer_cv_results.csv', index=False)

    oof_df = df_usable[['participant', 'epoch_number', 'target', 'fold']].copy()
    oof_df['y_true'] = y
    oof_df['y_pred'] = oof_proba.argmax(1)
    for k, c in enumerate(CLASS_NAMES):
        oof_df[f'proba_{c}'] = oof_proba[:, k]
    if use_smooth:
        oof_df['y_pred_smooth'] = oof_smooth
    oof_df.to_parquet(tables_dir/'dreamt_oof_predictions.parquet', index=False) 


def freeze_model(frozen_dir, parquet_path, params_json_path,config):
    frozen_dir = Path(frozen_dir)
    frozen_dir.mkdir(parents=True, exist_ok=True)

    df = load_features(parquet_path)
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
                 'class_names': CLASS_NAMES, 'logA':np.log(A), 'logpi':np.log(np.bincount(y,minlength=K)/len(y))}, out_path)
    print(f"Frozen model bundle saved to: {out_path}")
