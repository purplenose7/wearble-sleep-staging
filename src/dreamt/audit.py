import os
from pathlib import Path
import pandas as pd
import numpy as np
from audit_helper import check_epoch_quality


def dreamt_missingness_audit(data_path, output_dir, rows_per_epoch):
    dreamt_audit = []
    dreamt_missing = []
    for file in os.listdir(data_path):
        df = pd.read_csv(data_path/file, usecols=['TIMESTAMP','Sleep_Stage'])
        labels = df['Sleep_Stage'].unique()
        epoch_val_counts = df['Sleep_Stage'].value_counts()//rows_per_epoch
        epochs_per_label = {f"{l}_epochs":epoch_val_counts[l] if l in epoch_val_counts.index else 0 for l in labels}
        n = df.shape[0]
        dreamt_audit.append({'participant':file[:4],
                            'duration':df['TIMESTAMP'].iloc[-1]-df['TIMESTAMP'].iloc[0],
                            'n_rows': n,
                            **epochs_per_label})

        total_missing=0
        for chunk in pd.read_csv(data_path/file, usecols=['BVP','ACC_X','ACC_Y','ACC_Z','TEMP','EDA','HR','IBI','Sleep_Stage','Obstructive_Apnea','Central_Apnea','Hypopnea','Multiple_Events'], chunksize=100_000):
            total_missing += chunk.isna().sum()
        missing_fraction = total_missing/n
        dreamt_missing.append({'participant': file[:4],'missing_fraction': missing_fraction})

    output_dir.mkdir(parents=True, exist_ok=True)
    dreamt_missing_df = pd.DataFrame([{'participant': row['participant'],
                                        **{f'missing_{col}': value for col, value in row['missing_fraction'].items()}} for row in dreamt_missing])    
    dreamt_missing_df.to_csv(output_dir/'dreamt_missingness_audit.csv', index=False)
    dreamt_audit_df = pd.DataFrame(dreamt_audit)
    dreamt_audit_df.to_csv(output_dir/'dreamt_label_audit_temp.csv', index=False)
    print(f"Saved DREAMT label audit to {output_dir}")


def dreamt_sync_audit(config, data_path, output_dir, max_files=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_per_epoch = config['dreamt'].get('rows_per_epoch', 1920)
    target_dt = 1.0/64.0
    gap_tol_s = 2 * target_dt
    files = sorted(f for f in os.listdir(data_path) if f.endswith('.csv'))
    if max_files:
        files = files[:max_files]

    rows = []
    for file in files:
        pid = file[:4]
        df = pd.read_csv(data_path / file, usecols=['TIMESTAMP', 'Sleep_Stage'])
        n_rows = len(df)

        ts = df['TIMESTAMP']
        if pd.api.types.is_numeric_dtype(ts):
            dt = ts.diff().dropna()
        else:
            dt = pd.to_datetime(ts, errors='coerce').diff().dt.total_seconds().dropna()
        median_dt = float(dt.median()) if len(dt) else np.nan
        n_gaps = int((dt > gap_tol_s).sum()) if len(dt) else -1
        n_nonmono = int((dt <= 0).sum()) if len(dt) else -1
        max_gap = float(dt.max()) if len(dt) else np.nan
        grid_valid = bool(len(dt) and np.isclose(median_dt, target_dt, atol=1e-4)
                          and n_gaps == 0 and n_nonmono == 0)

        scored = np.flatnonzero((df['Sleep_Stage'] != 'P').to_numpy())
        if len(scored) == 0:
            rows.append(dict(participant=pid, n_rows=n_rows, first_scored_row=None, first_row_offset=None,
                             grid_64hz_valid=grid_valid, n_ts_gaps=n_gaps, max_gap_s=max_gap,
                             label_blocks_aligned=False, n_misaligned_blocks=None, block_remainders='',
                             status='FAIL', reason='Only preparation(P) stage found'))
            continue

        first = int(scored[0])
        n_full = (n_rows - first) // rows_per_epoch
        seg = df.iloc[first:first + n_full * rows_per_epoch].copy()
        blk = (seg['Sleep_Stage'] != seg['Sleep_Stage'].shift()).cumsum()
        lengths = seg.groupby(blk)['Sleep_Stage'].agg(['first', 'count'])
        bad = lengths[lengths['count'] % rows_per_epoch != 0]
        remainders = sorted({int(c % rows_per_epoch) for c in bad['count']})
        labels_ok = len(bad) == 0

        reasons = []
        if not grid_valid:
            reasons.append(f'Irregular 64Hz grid ({n_gaps} gaps>{gap_tol_s:.3f}s, max gap {max_gap:.3f}s, {n_nonmono} non-increasing)')
        if not labels_ok:
            reasons.append(f'{len(bad)} label blocks not multiple of {rows_per_epoch} rows (remainders {remainders[:5]})')
        ok = grid_valid and labels_ok
        rows.append(dict(participant=pid, n_rows=n_rows, first_scored_row=first,
                         first_row_offset=first % rows_per_epoch,   # informational only
                         grid_64hz_valid=grid_valid, n_ts_gaps=n_gaps, max_gap_s=max_gap,
                         label_blocks_aligned=labels_ok, n_misaligned_blocks=len(bad),
                         block_remainders=str(remainders[:5]),
                         status='PASS' if ok else 'FAIL',
                         reason='Aligned relative to first scored row' if ok else '; '.join(reasons)))

    out = pd.DataFrame(rows)
    out.to_csv(output_dir / 'dreamt_sync_audit.csv', index=False)
    print(f"Synchronisation audit completed across {len(out)} DREAMT participants. "
          f"Pass: {(out.status=='PASS').sum()} Fail: {(out.status=='FAIL').sum()}")
    print(f"Saved DREAMT synchronisation audit to {output_dir}")
    return out

def dreamt_quality_audit(config, data_path, output_dir):
    dreamt_epoch_quality_log = []
    for file in os.listdir(data_path):
        participant_id = file[:4]
        file_path = data_path/file
        df_participant = pd.read_csv(file_path)
        
        non_p_indices = df_participant.index[df_participant['Sleep_Stage'] != 'P'].tolist()
        if not non_p_indices:
            continue
        first_scored_row = non_p_indices[0]
        total_rows = len(df_participant)
        
        epoch_num = 0
        for start_row in range(first_scored_row, total_rows-config['dreamt']['rows_per_epoch']+1, config['dreamt']['rows_per_epoch']):
            end_row = start_row + config['dreamt']['rows_per_epoch']
            epoch_df = df_participant.iloc[start_row:end_row]
            
            epoch_signals = {'BVP': epoch_df['BVP'].to_numpy(),'ACC_X': epoch_df['ACC_X'].to_numpy(),
                            'ACC_Y': epoch_df['ACC_Y'].to_numpy(),'ACC_Z': epoch_df['ACC_Z'].to_numpy(),
                            'EDA': epoch_df['EDA'].to_numpy(),'TEMP': epoch_df['TEMP'].to_numpy(),
                            'HR': epoch_df['HR'].to_numpy()}
            
            label = epoch_df['Sleep_Stage'].iloc[0]
            usable, reason = check_epoch_quality(epoch_signals, label, config['thresholds'])
            
            dreamt_epoch_quality_log.append({'participant': participant_id,'epoch_number': epoch_num,'sleep_stage': label,
                                            'start_row': start_row,'end_row': end_row,'usable': usable,'reason': reason})
            epoch_num += 1

    df_dreamt_quality = pd.DataFrame(dreamt_epoch_quality_log)
    df_dreamt_quality.to_csv(output_dir / 'dreamt_quality_audit.csv', index=False)
    print(f"DREAMT: Processed {len(df_dreamt_quality)} epochs across all participants.")