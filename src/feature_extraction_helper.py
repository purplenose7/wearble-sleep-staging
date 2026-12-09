import pandas as pd
from pathlib import Path
import numpy as np

def read_raw_slice(file_path, start_row, n_rows):
    if pd.isna(file_path) or not Path(file_path).exists() or pd.isna(start_row):
        return np.array([])
    return pd.read_csv(file_path, skiprows=int(start_row)+2, nrows=int(n_rows), header=None)[0].to_numpy()

def HR_features_one_epoch(hr, freq=1):
    hr_arr = np.asarray(hr, dtype=float)
    hr_valid = hr_arr[~np.isnan(hr_arr)]
    
    if len(hr_valid) == 0:
        return {'HR_mean': np.nan, 'HR_std': np.nan, 'HR_min': np.nan, 'HR_max': np.nan, 'mean_ibi': np.nan, 
                'hr_sdnn': np.nan, 'hr_rmssd': np.nan,'hr_pnn50': np.nan, 'dominant_freq': np.nan}

    mean_hr, std_hr = np.mean(hr_valid), np.std(hr_valid)
    min_hr, max_hr = np.min(hr_valid), np.max(hr_valid)

    safe_hr = np.where(hr_valid <= 0, np.nan, hr_valid)
    ibi = 60000.0/safe_hr
    ibi = ibi[~np.isnan(ibi)]
    
    if len(ibi) > 0:
        mean_ibi, hr_sdnn = np.mean(ibi), np.std(ibi)
        ibi_diff = np.diff(ibi)
        hr_rmssd = np.sqrt(np.mean(ibi_diff**2)) if len(ibi_diff) > 0 else np.nan
        hr_pnn50 = (np.sum(np.abs(ibi_diff) > 50)/len(ibi_diff)*100.0) if len(ibi_diff) > 0 else np.nan
    else:
        mean_ibi, hr_sdnn, hr_rmssd, hr_pnn50 = np.nan, np.nan, np.nan, np.nan

    n_samples = len(hr_valid)
    if n_samples > 1 and std_hr > 0:
        hr_demeaned = hr_valid-mean_hr
        windowed_hr = hr_demeaned*np.hanning(n_samples)
        
        n_fft = 256
        fft_vals = np.fft.rfft(windowed_hr, n=n_fft)
        fft_freqs = np.fft.rfftfreq(n_fft, d=1.0/freq)
        fft_magnitudes = np.abs(fft_vals)
        fft_magnitudes[0] = 0.0  
        dominant_freq = fft_freqs[np.argmax(fft_magnitudes)]
    else:
        dominant_freq = np.nan

    return {'HR_mean': mean_hr, 'HR_std': std_hr, 'HR_min': min_hr, 'HR_max': max_hr, 'mean_ibi': mean_ibi,
             'hr_sdnn': hr_sdnn, 'hr_rmssd': hr_rmssd, 'hr_pnn50': hr_pnn50, 'dominant_freq': dominant_freq}

def ACC_features_one_epoch(acc_matrix, prev_angle=None, fs=64):
    x = np.asarray(acc_matrix, dtype=float)
    acc_matrix = x[~np.isnan(x).any(axis=1)]
    if acc_matrix.size == 0 or acc_matrix.shape[0] == 0:
        features = {'mag_mean': np.nan, 'mag_std': np.nan, 'mag_max': np.nan, 'jerk_mean': np.nan, 'sd_x': np.nan, 
                    'sd_y': np.nan, 'sd_z': np.nan, 'share_away_1g': np.nan, 'angle_change': np.nan}
        return features, prev_angle
    x, y, z = acc_matrix[:, 0], acc_matrix[:, 1], acc_matrix[:, 2]
    
    magnitude = np.sqrt(x**2+y**2+z**2)
    mag_mean = np.mean(magnitude)
    mag_std = np.std(magnitude)
    mag_max = np.max(magnitude)
    
    dt = 1.0/fs
    jerk_x = np.diff(x)/dt
    jerk_y = np.diff(y)/dt
    jerk_z = np.diff(z)/dt
    
    jerk_mag = np.sqrt(jerk_x**2+jerk_y**2+jerk_z**2)
    mag_jerk_mean = np.mean(jerk_mag) if len(jerk_mag) > 0 else np.nan
    
    sd_x = np.std(x)
    sd_y = np.std(y)
    sd_z = np.std(z)
    
    tolerance = 0.1
    samples_away = np.sum(np.abs(magnitude-1.0) > tolerance)
    share_away_1g = samples_away/len(magnitude) if len(magnitude) > 0 else np.nan
    
    current_angles = np.arctan2(y, np.sqrt(x**2+z**2))*(180.0/np.pi)
    current_angle_mean = np.mean(current_angles)
    
    if prev_angle is not None:
        angle_change = np.abs(current_angle_mean-prev_angle)
    else:
        angle_change = np.nan
        
    features = {'mag_mean': mag_mean,'mag_std': mag_std,'mag_max': mag_max,'jerk_mean': mag_jerk_mean,
                'sd_x': sd_x,'sd_y': sd_y,'sd_z': sd_z,'share_away_1g': share_away_1g,'angle_change': angle_change}
    return features, current_angle_mean

def EDA_features_one_epoch(eda, fs=64):
    x = np.asarray(eda, dtype=float)
    eda = x[~np.isnan(x)]
    n_samples = len(eda)

    if n_samples == 0:
        return {'eda_mean': np.nan, 'eda_std': np.nan, 'eda_min': np.nan, 'eda_max': np.nan, 'eda_slope': np.nan, 'eda_num_peaks': np.nan}
    
    mean = np.mean(eda)
    std = np.std(eda)
    mini = np.min(eda)
    maxi = np.max(eda)
    
    if n_samples > 1:
        time_axis = np.arange(n_samples)/fs
        slope, _ = np.polyfit(time_axis, eda, 1)
    else:
        slope = np.nan
        
    num_peaks = 0
    prominence_threshold = 0.02     
    for i in range(1, n_samples-1):
        if eda[i] > eda[i-1] and eda[i] > eda[i+1]:
            left_min = eda[i]
            for l in range(i-1, -1, -1):
                if eda[l] < left_min: left_min = eda[l]
                if l > 0 and eda[l-1] > eda[l]: break
                
            right_min = eda[i]
            for r in range(i+1, n_samples):
                if eda[r] < right_min: right_min = eda[r]
                if r < n_samples-1 and eda[r+1] > eda[r]: break
                
            prominence = eda[i]-max(left_min, right_min)
            if prominence >= prominence_threshold:
                num_peaks += 1

    return {'eda_mean': mean,'eda_std': std,'eda_min': mini,'eda_max': maxi,'eda_slope': slope,'eda_num_peaks': num_peaks}


def TEMP_features_one_epoch(temp, fs=64):
    x = np.asarray(temp, dtype=float)
    temp = x[~np.isnan(x)]
    n_samples = len(temp)

    if n_samples == 0:
        return {'temp_mean': np.nan, 'temp_std': np.nan, 'temp_min': np.nan, 'temp_max': np.nan, 'temp_slope': np.nan}
    mean = np.mean(temp)
    std = np.std(temp)
    mini = np.min(temp)
    maxi = np.max(temp)
    
    time_axis = np.arange(n_samples)/fs
    slope, _ = np.polyfit(time_axis, temp, 1)
    
    return {'temp_mean': mean,'temp_std': std,'temp_min': mini,'temp_max': maxi,'temp_slope': slope}

def add_context_features(df, feature_cols, window=5):
    df_context = df.sort_values(['participant', 'epoch_number']).copy()
    df_context.loc[~df_context['usable'].astype(bool), feature_cols] = np.nan   # bad epochs never enter the average
    grouped = df_context.groupby('participant')
    for col in feature_cols:
        df_context[f'{col}_context_mean'] = grouped[col].transform(
            lambda x: x.rolling(window=2*window+1, center=True, min_periods=1).mean())
    return df_context

def generate_epoch_summary(inventory_dir, quality_file, output_dir):
    quality_df = pd.read_csv(inventory_dir/quality_file)
    usable = quality_df[quality_df['usable']].groupby(by=['participant','sleep_stage']).size()
    usable_df = usable.reset_index().pivot(index='participant',columns='sleep_stage',values=0).fillna(0)
    usable_df.columns = [f'{c}_usable' for c in usable_df.columns]

    excluded_epochs = quality_df[~quality_df['usable']].groupby(by=['participant','reason']).size()
    excluded_df = excluded_epochs.reset_index().pivot(index='participant',columns='reason',values=0).fillna(0)
    final_df = usable_df.merge(excluded_df, how='left',left_index=True, right_index=True).fillna(0)
    final_df.to_csv(output_dir,index=True)
    print(f"Saved usable epoch summary of {quality_file} to {output_dir}")