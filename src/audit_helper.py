import numpy as np

def check_epoch_quality(epoch_signals, label, thresholds):
    if label not in ['R','REM','N1','N2','N3','W','Wake']: return (False, f'Label is {label}')

    for k, signal in epoch_signals.items():
        signal_arr = np.asarray(signal, dtype=float)
        if len(signal_arr) == 0:
            return (False, f'{k} is empty')
        missing_ratio = np.isnan(signal_arr).mean()
        if missing_ratio > thresholds['max_missing_ratio']:
            return (False, f'{k} has low coverage({round(missing_ratio * 100, 1)}%)')

    temp = np.asarray(epoch_signals['TEMP'], dtype=float)
    temp_valid = temp[~np.isnan(temp)]
    if len(temp_valid) > 0:
        temp_off_wrist_ratio = ((temp_valid < thresholds['temp_min']) | (temp_valid > thresholds['temp_max'])).mean()
        if temp_off_wrist_ratio > thresholds['temp_off_wrist_max_ratio']:
            return (False, 'Band not on wrist(TEMP off bounds)')

    eda = np.asarray(epoch_signals['EDA'], dtype=float)
    eda_valid = eda[~np.isnan(eda)]
    if len(eda_valid) > 0:
        if (eda_valid < thresholds['eda_min']).all():
            return (False, 'Band not on wrist(EDA too low)')
    
    bvp = np.asarray(epoch_signals['BVP'], dtype=float)
    bvp_valid = bvp[~np.isnan(bvp)]
    if len(bvp_valid) > 0 and np.var(bvp_valid) < thresholds['bvp_min_var']:
        return (False, 'Flat BVP')
    
    hr = np.asarray(epoch_signals['HR'], dtype=float)
    hr_valid = hr[~np.isnan(hr)]
    if len(hr_valid) > 0:
        hr_out_of_bounds = ((hr_valid < thresholds['hr_min']) | (hr_valid > thresholds['hr_max'])).mean()
        if hr_out_of_bounds > 0.0:
            return (False, 'HR out of bounds')

    return (True, 'OK')