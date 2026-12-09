import re
import pandas as pd
import numpy as np

FEATURE_GROUPS = {'HR':   ['HR_mean', 'HR_std', 'HR_min', 'HR_max', 'mean_ibi',
                          'hr_sdnn', 'hr_rmssd', 'hr_pnn50', 'dominant_freq'],
                  'ACC':  ['mag_mean', 'mag_std', 'mag_max', 'jerk_mean', 'sd_x', 'sd_y', 'sd_z',
                          'share_away_1g', 'angle_change'],
                  'EDA':  ['eda_mean', 'eda_std', 'eda_min', 'eda_max', 'eda_num_peaks', 'eda_slope'],
                  'TEMP': ['temp_mean', 'temp_std', 'temp_min', 'temp_max', 'temp_slope'],}
_SUFFIX = r'(_context_mean)?(_z)?(_(lag|lead)\d+|_roll\d+)?'

def group_of(col):
    if col == 'rel_time':
        return 'TIME'
    for g, bases in FEATURE_GROUPS.items():
        for b in bases:
            if re.fullmatch(re.escape(b) + _SUFFIX, col):
                return g
    return None

def check_groups(all_cols):
    assigned = {c: group_of(c) for c in all_cols}
    unassigned = [c for c, g in assigned.items() if g is None]
    if unassigned:
        print(f"WARNING: {len(unassigned)} columns not in any group, e.g. {unassigned[:10]}")
    for g in ['HR', 'ACC', 'EDA', 'TEMP', 'TIME']:
        print(f"  {g}: {sum(v == g for v in assigned.values())} columns")
    return assigned

META_COLS = ['participant', 'epoch_number', 'label', 'usable', 'reason', 'target', 'fold']

def load_features(parquet_path):
    MIN_USABLE_EPOCHS = 100
    df = pd.read_parquet(parquet_path)
    n_ok = df.groupby('participant')['usable'].transform('sum')
    df.loc[n_ok < MIN_USABLE_EPOCHS, 'usable'] = False
    base = [c for c in df.columns if c not in META_COLS]
    df.loc[~df['usable'].astype(bool), base] = np.nan
    return df