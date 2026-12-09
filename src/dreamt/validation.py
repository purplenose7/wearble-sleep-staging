import joblib,json,warnings
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import f1_score, balanced_accuracy_score, cohen_kappa_score
from dreamt.lightgbm_model import load_tuned_params, build_engineered_features, STAGE_MAP, CLS_TO_INT, CLS
from validation_helper import group_of, check_groups, load_features

def evaluate_sensor_ablation(tables_dir, parquet_path, folds_path, params_json_path, config):
    seed = config.get('seed',42)

    df = load_features(parquet_path)
    df_usable = df[df.usable].copy()
    df_usable['target'] = df_usable['label'].map(STAGE_MAP)
    df_usable = df_usable[df_usable['target'].notna()].copy()

    df_folds = pd.read_csv(folds_path)
    part_fold = dict(zip(df_folds['participant'].astype(str), df_folds['fold']))
    df_usable['fold'] = df_usable['participant'].astype(str).map(part_fold)
    assert df_usable['fold'].notna().all(), "participants missing from folds.csv"
    df_usable['fold'] = df_usable['fold'].astype(int)

    feat_df, _ = build_engineered_features(df, df_usable)
    assert 'fold' not in feat_df.columns and 'target' not in feat_df.columns
    per_fold_params, _ = load_tuned_params(params_json_path)

    y = df_usable['target'].map(CLS_TO_INT).to_numpy()
    fold_arr = df_usable['fold'].to_numpy()
    outer_folds = {int(f): (np.where(fold_arr != f)[0], np.where(fold_arr == f)[0])
                   for f in sorted(np.unique(fold_arr))}

    all_feature_cols = list(feat_df.columns)
    check_groups(all_feature_cols)
    hr_cols   = [c for c in all_feature_cols if group_of(c) == 'HR']
    acc_cols  = [c for c in all_feature_cols if group_of(c) == 'ACC']
    eda_cols  = [c for c in all_feature_cols if group_of(c) == 'EDA']
    temp_cols = [c for c in all_feature_cols if group_of(c) == 'TEMP']
    time_cols = ['rel_time']

    ablation_configs = {
        'A0(rel_time only)': time_cols,
        'A1(HR/HRV only)':   time_cols + hr_cols,
        'A2(Movement only)': time_cols + acc_cols,
        'A3(EDA+TEMP only)': time_cols + eda_cols + temp_cols,
        'A4(All Combined)':  all_feature_cols,
    }

    results = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        for config_name, feature_subset in ablation_configs.items():
            X_sub = np.ascontiguousarray(feat_df[feature_subset].values, dtype=np.float32)
            f1s, bals, kappas = [], [], []

            for fold_num, (train_idx, val_idx) in outer_folds.items():
                model = lgb.LGBMClassifier(**per_fold_params[f"fold_{fold_num}"],
                                           class_weight='balanced', objective='multiclass',
                                           subsample_freq=1, random_state=seed,
                                           n_jobs=-1, verbosity=-1)
                model.fit(X_sub[train_idx], y[train_idx])
                preds = model.predict(X_sub[val_idx])
                f1s.append(f1_score(y[val_idx], preds, average='macro', labels=CLS, zero_division=0))
                bals.append(balanced_accuracy_score(y[val_idx], preds))
                kappas.append(cohen_kappa_score(y[val_idx], preds, labels=CLS))

            results[config_name] = {'Macro_F1_Mean': np.mean(f1s), 'Macro_F1_SD': np.std(f1s),
                                    'Bal_Acc_Mean': np.mean(bals), 'Kappa_Mean': np.mean(kappas),
                                    'Fold_F1s': f1s}

    # per-fold F1s for paired comparisons (index = fold number)
    pd.DataFrame({k: v['Fold_F1s'] for k, v in results.items()},
                 index=list(outer_folds.keys())).rename_axis('fold').to_csv(tables_dir/'ablation_fold_f1.csv')

    summary = pd.DataFrame([{
        'Configuration': n,
        'Macro-F1(Mean ± SD)': f"{r['Macro_F1_Mean']:.4f} ± {r['Macro_F1_SD']:.4f}",
        'Balanced Accuracy': f"{r['Bal_Acc_Mean']:.4f}",
        "Cohen's Kappa": f"{r['Kappa_Mean']:.4f}"} for n, r in results.items()])
    summary.to_csv(tables_dir/'sensor_ablation_dreamt.csv', index=False)
    print("Sensor Ablation Results (DREAMT)")
    print(summary.to_string(index=False))

    singles = ['A1(HR/HRV only)', 'A2(Movement only)', 'A3(EDA+TEMP only)']
    best_name = max(singles, key=lambda k: results[k]['Macro_F1_Mean'])
    best_f1 = results[best_name]['Macro_F1_Mean']
    comb_f1 = results['A4(All Combined)']['Macro_F1_Mean']
    comb_sd = results['A4(All Combined)']['Macro_F1_SD']
    margin = comb_f1 - best_f1

    if margin > comb_sd:
        print("Outcome: Multimodal combination helps.")
        print(f"Reason: A4 ({comb_f1:.4f}) beats best single sensor {best_name} ({best_f1:.4f}) "
              f"by {margin:.4f}, exceeding the fold SD ({comb_sd:.4f}).")
    else:
        print("Outcome: Multimodal combination provides no unambiguous gain.")
        print(f"Reason: Gain over best single sensor {best_name} ({margin:.4f}) does not exceed "
              f"the fold-to-fold SD ({comb_sd:.4f}).")


def lowest_perf_participants(tables_dir):
    oof = pd.read_parquet(tables_dir/'dreamt_oof_predictions.parquet')
    rows = []
    for p, g in oof.groupby('participant'):
        rows.append({'participant': p, 'epoch_count': len(g),
                     'macro_f1': f1_score(g['y_true'], g['y_pred'], average='macro', labels=np.unique(g['y_true']), zero_division=0),
                     'kappa': cohen_kappa_score(g['y_true'], g['y_pred'], labels=CLS)})
    df_part = pd.DataFrame(rows).sort_values('macro_f1')
    df_part.to_csv(tables_dir/'per_participant.csv', index=False)
    print("Bottom 5 participants (DREAMT, out-of-fold):")
    print(df_part.head(5).reset_index(drop=True))
