import joblib,json,warnings
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score


def lowest_perf_participants(frozen_dir, tables_dir, dreamt_parquet_path):
    final_model = joblib.load(frozen_dir/'final_lightgbm_model.pkl')
    with open(frozen_dir/'model_metadata.json', 'r') as f:
        meta = json.load(f)

    feature_cols = meta['feature_names']
    classes = np.array(meta['target_classes'])

    df_dreamt = pd.read_parquet(dreamt_parquet_path)
    stage_map = {'W': 'W', 'R': 'R', 'Wake': 'W', 'N1': 'N1', 'N2': 'N2', 'N3': 'N3', 'REM': 'R'}
    df_usable = df_dreamt[df_dreamt.usable].copy()
    df_usable['target'] = df_usable['label'].map(stage_map)
    df_usable = df_usable[df_usable['target'].notna()].copy()

    part_rows = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        for p_id, group in df_usable.groupby('participant'):
            X_p = np.ascontiguousarray(group[feature_cols].values, dtype=np.float32)
            y_p = group['target'].values
            preds_p = classes[final_model.predict(X_p)]
            
            score = f1_score(y_p, preds_p, average='macro', labels=['W', 'N1', 'N2', 'N3', 'R'], 
                             zero_division=0)
            part_rows.append({'participant': p_id, 'epoch_count': len(group), 'macro_f1': score})

    df_part = pd.DataFrame(part_rows).sort_values('macro_f1', ascending=True)
    df_part.to_csv(tables_dir/'per_participant.csv', index=False)

    print("Bottom 5 lowest performing participants(DREAMT):")
    print(df_part.head(5).reset_index(drop=True))

