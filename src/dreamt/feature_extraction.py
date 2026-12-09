import numpy as np
import pandas as pd
import os
import gc
from pathlib import Path
from feature_extraction_helper import HR_features_one_epoch, ACC_features_one_epoch, \
     TEMP_features_one_epoch, EDA_features_one_epoch, add_context_features


def downsample_dreamt_to_native(df_64hz):
    total_rows = len(df_64hz)
    bvp_native = df_64hz['BVP'].values
    
    def block_avg(series_name, factor):
        valid_len = (total_rows//factor)*factor
        vals = df_64hz[series_name].values[:valid_len]
        return vals.reshape(-1, factor).mean(axis=1)

    acc_x_native = block_avg('ACC_X', 2)/64.0
    acc_y_native = block_avg('ACC_Y', 2)/64.0
    acc_z_native = block_avg('ACC_Z', 2)/64.0
    
    eda_native = block_avg('EDA', 16)
    temp_native = block_avg('TEMP', 16)
    hr_native = block_avg('HR', 64)
    
    native_signals = {'BVP': bvp_native,'ACC_32Hz': np.column_stack([acc_x_native, acc_y_native, acc_z_native]),
                      'EDA_4Hz': eda_native,'TEMP_4Hz': temp_native,'HR_1Hz': hr_native}
    
    return native_signals

def dreamt_extract_features(data_path, inventory_dir, output_dir):
    dreamt_files = sorted([f for f in os.listdir(data_path) if f.endswith('.csv')])
    dreamt_rows = []
    sync_audit = pd.read_csv(inventory_dir/'dreamt_sync_audit.csv')
    quality_audit = pd.read_csv(inventory_dir/'dreamt_quality_audit.csv')
    valid_participants = set(sync_audit.loc[sync_audit['status'] == 'PASS', 'participant'])
    
    for idx, file in enumerate(dreamt_files):
        participant_id = file[:4]
        if participant_id not in valid_participants:
            continue
        df_raw = pd.read_csv(data_path/file)
        native = downsample_dreamt_to_native(df_raw)

        participant_quality = quality_audit[quality_audit['participant'] == participant_id]
        prev_angle = None

        for _, epoch_row in participant_quality.iterrows():
            start_64 = int(epoch_row['start_row'])
            end_64 = int(epoch_row['end_row'])

            epoch_num = int(epoch_row['epoch_number'])
            label = epoch_row['sleep_stage']
            usable = bool(epoch_row['usable'])
            reason = epoch_row['reason']

            start_32, end_32 = start_64//2, end_64//2
            start_4, end_4 = start_64//16, end_64//16
            start_1, end_1 = start_64//64, end_64//64

            epoch_signals = {'BVP': native['BVP'][start_64:end_64],'ACC_X': native['ACC_32Hz'][start_32:end_32, 0],'ACC_Y': native['ACC_32Hz'][start_32:end_32, 1],'ACC_Z': native['ACC_32Hz'][start_32:end_32, 2],'EDA': native['EDA_4Hz'][start_4:end_4],
                            'TEMP': native['TEMP_4Hz'][start_4:end_4],'HR': native['HR_1Hz'][start_1:end_1]}

            if not usable:
                prev_angle = None
                dreamt_rows.append({'participant': participant_id,'epoch_number': epoch_num,'label': label,'usable': usable,'reason': reason})
                continue
            
            f_hr = HR_features_one_epoch(epoch_signals['HR'], freq=1)
            
            acc_matrix = np.column_stack((epoch_signals['ACC_X'],epoch_signals['ACC_Y'],epoch_signals['ACC_Z']))
            f_acc, prev_angle = ACC_features_one_epoch(acc_matrix,prev_angle=prev_angle,fs=32)
            f_eda = EDA_features_one_epoch(epoch_signals['EDA'], fs=4)
            f_temp = TEMP_features_one_epoch(epoch_signals['TEMP'], fs=4)

            dreamt_rows.append({'participant': participant_id,'epoch_number': epoch_num,'label': label,'usable': usable,'reason': reason,**f_hr, **f_acc, **f_eda, **f_temp})

        del df_raw, native
        gc.collect()

    df_dreamt = pd.DataFrame(dreamt_rows)
    feature_cols = [c for c in df_dreamt.columns if c not in ['participant', 'epoch_number', 'label', 'usable', 'reason']]
    df_dreamt = add_context_features(df_dreamt, feature_cols, window=5)

    out_dreamt_path = output_dir/('features_dreamt.parquet')
    df_dreamt.to_parquet(out_dreamt_path, index=False)
    print(f"DREAMT features written to {out_dreamt_path}")
