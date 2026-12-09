import os
import gc
import csv
from pathlib import Path
import itertools
import yaml
import numpy as np
import pandas as pd
from feature_extraction_helper import HR_features_one_epoch, ACC_features_one_epoch, \
     TEMP_features_one_epoch, EDA_features_one_epoch, add_context_features

def read_raw_slice_fast(file_path, start_row, n_rows, is_acc=False):
    if pd.isna(file_path) or not Path(file_path).exists() or pd.isna(start_row):
        return np.empty((0, 3)) if is_acc else np.array([])
    
    skip_lines = int(start_row)+2
    
    with open(file_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        slice_iterator = itertools.islice(reader, skip_lines, skip_lines+int(n_rows))
        
        if is_acc:
            data = [list(map(float, row)) for row in slice_iterator if row]
            return np.array(data) if data else np.empty((0, 3))
        else:
            data = [float(row[0]) for row in slice_iterator if row]
            return np.array(data) if data else np.array([])


def aauwss_extract_features(inventory_dir, data_path, output_dir):
    alignment_df = pd.read_csv(inventory_dir/'aauwss_epoch_alignment.csv')
    quality_df = pd.read_csv(inventory_dir/'aauwss_quality_audit.csv')
    alignment_df = alignment_df.merge(quality_df[['participant', 'epoch_number', 'usable', 'reason']],
                                      on=['participant', 'epoch_number'],how='left',suffixes=('', '_quality'))
    alignment_df['usable'] = alignment_df['usable_quality']
    alignment_df['reason'] = alignment_df['reason_quality']
    participants = alignment_df['participant'].unique()
    
    aauwss_rows = []
    for idx, participant_id in enumerate(participants):
        group = alignment_df[alignment_df['participant'] == participant_id]
        empatica_dir = data_path/'empatica'/participant_id
        prev_angle = None

        for _, epoch_row in group.iterrows():
            usable = epoch_row['usable'] if pd.notna(epoch_row['usable']) else False
            reason = epoch_row['reason']

            if not usable:
                prev_angle = None
                f_hr = HR_features_one_epoch([], freq=1)
                f_acc, _ = ACC_features_one_epoch(np.empty((0, 3)), prev_angle=None, fs=32)
                f_eda = EDA_features_one_epoch([], fs=4)
                f_temp = TEMP_features_one_epoch([], fs=4)

                aauwss_rows.append({'participant': participant_id, 'epoch_number': epoch_row['epoch_number'],
                                    'label': epoch_row['sleep_stage'], 'usable': False, 
                                    'reason': str(epoch_row['reason']),**f_hr, **f_acc, **f_eda, **f_temp})
                continue

            bvp_signal = read_raw_slice_fast(empatica_dir/'BVP.csv',int(epoch_row['bvp_start_row']),1920)
            acc_signal = read_raw_slice_fast(empatica_dir/'ACC.csv',int(epoch_row['acc_start_row']),960,is_acc=True)/64.0
            eda_signal = read_raw_slice_fast(empatica_dir/'EDA.csv',int(epoch_row['eda_start_row']),120)
            temp_signal = read_raw_slice_fast(empatica_dir/'TEMP.csv',int(epoch_row['temp_start_row']),120)
            hr_signal = read_raw_slice_fast(empatica_dir/'HR.csv',int(epoch_row['hr_start_row']),int(round(epoch_row['hr_freq'] * 30)))

            epoch_signals = {'BVP': bvp_signal,'ACC': acc_signal,'EDA': eda_signal,'TEMP': temp_signal,'HR': hr_signal}
            
            f_hr = HR_features_one_epoch(epoch_signals['HR'], freq=epoch_row['hr_freq'])
            f_acc, prev_angle = ACC_features_one_epoch(epoch_signals['ACC'], prev_angle=prev_angle, fs=32)
            f_eda = EDA_features_one_epoch(epoch_signals['EDA'], fs=4)
            f_temp = TEMP_features_one_epoch(epoch_signals['TEMP'], fs=4)

            aauwss_rows.append({
                'participant': participant_id, 'epoch_number': epoch_row['epoch_number'], 'label': epoch_row['sleep_stage'],
                'usable': usable, 'reason': reason, **f_hr, **f_acc, **f_eda, **f_temp})

        gc.collect()
        print(f"AAUWSS [{idx+1}/{len(participants)}]: Completed {participant_id}")

    df_aauwss = pd.DataFrame(aauwss_rows)
    feature_cols = [c for c in df_aauwss.columns if c not in ['participant', 'epoch_number', 'label', 'usable', 'reason']]
    df_aauwss = add_context_features(df_aauwss, feature_cols, window=5)
    df_aauwss.to_parquet(output_dir/'features_aauwss.parquet', index=False)
    print(f"AAUWSS features written to {output_dir/'features_aauwss.parquet'}")
