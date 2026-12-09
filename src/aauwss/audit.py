import pandas as pd
import os
from pathlib import Path
import mne
import numpy as np
from audit_helper import check_epoch_quality

def aauwss_label_audit(data_path, output_dir):
    label_audit = []
    labels = ['Missing', 'W', 'N1', 'R', 'N3', 'N2']
    for file in os.listdir(data_path/'annotations'):
        df = pd.read_excel(data_path/'annotations'/file,usecols=['Sleep Stage','Epoch Number'])
        participant_id = file[:10]
        df['Sleep Stage'] = df['Sleep Stage'].replace({'REM':'R','Wake':'W'})
        epoch_val_counts = df['Sleep Stage'].value_counts()
        epochs_per_label = {f"{l}_epochs":epoch_val_counts[l] if l in epoch_val_counts.index else 0 for l in labels}

        e4_bvp_path = data_path/'empatica'/participant_id/'BVP.csv'
        if e4_bvp_path.exists():
            header = pd.read_csv(e4_bvp_path, nrows=2, header=None)
            sample_rate_hz = float(header.iloc[1, 0])
            df_bvp = pd.read_csv(e4_bvp_path, skiprows=2, header=None)
            n_rows = len(df_bvp)
            duration_seconds = n_rows/sample_rate_hz
        else:
            n_rows = 0
            duration_seconds = 0.0
        
        label_audit.append({'participant':participant_id,'n_rows': n_rows,'duration': duration_seconds, 
                            **epochs_per_label})


    label_audit_df = pd.DataFrame(label_audit)
    label_audit_df.to_csv(output_dir/'aauwss_label_audit.csv',index=False)
    print(f"Saved aauwss_label_audit to {output_dir}.")

    edf_dir = data_path/'edfs'
    edf_files = sorted([f for f in os.listdir(edf_dir) if f.endswith('.edf')])
    psg_channels_info = []
    if edf_files:
        sample_edf = edf_dir/edf_files[0]
        raw = mne.io.read_raw_edf(sample_edf, verbose=False)
        
        for ch_name in raw.ch_names:
            psg_channels_info.append({'channel_name': ch_name, 'sampling_rate_hz': raw.info['sfreq']})

    df_psg = pd.DataFrame(psg_channels_info)
    df_psg.to_csv(output_dir/'aauwss_psg_channels.csv', index=False)
    print(f'Saved PSG channel audit to {output_dir/"aauwss_psg_channels.csv"}')


def aauwss_missing_summary(data_path, output_dir):
    all_alignments = []
    annotation_files = sorted([f for f in os.listdir(data_path/'annotations') if f.endswith('.xlsx')])

    for file in annotation_files:
        participant_id = file[:10] 
        df_annot = pd.read_excel(data_path/'annotations'/file)
        empatica_dir = data_path/'empatica'/participant_id

        sensor_segments = {}
        for sensor in ['BVP', 'ACC', 'EDA', 'TEMP','HR']:
            header = pd.read_csv(empatica_dir/f'{sensor}.csv', nrows=2, header=None)
            start_ts = float(header.iloc[0, 0])
            freq = float(header.iloc[1, 0])
            
            df_seg = pd.read_csv(empatica_dir/f'{sensor}.csv', skiprows=2, header=None)
            n_rows = len(df_seg)
            duration_sec = n_rows/freq if freq > 0 else 0.0
            
            start_dt = pd.to_datetime(start_ts, unit='s', utc=True)
            end_dt = start_dt + pd.Timedelta(seconds=duration_sec)
                
            sensor_segments[sensor] = {'start_dt': start_dt,'end_dt': end_dt,'n_rows': n_rows,'freq': 
                                        freq,'start_ts': start_ts}

        for _, row in df_annot.iterrows():
            stage = str(row['Sleep Stage']).strip()
            epoch_num = row['Epoch Number']
            raw_time_val = row['Event Start Time']
            
            local_dt = pd.to_datetime(str(raw_time_val))
            epoch_start_utc = local_dt.tz_localize('Europe/Copenhagen', ambiguous='NaT', nonexistent='NaT').tz_convert('UTC')
            epoch_end_utc = epoch_start_utc + pd.Timedelta(seconds=30)
            
            is_usable = stage not in ['Missing', 'P', 'nan', 'None']
            reason = 'OK' if is_usable else f'Stage_{stage}'
            
            record = {'participant': participant_id,'epoch_number': epoch_num,'sleep_stage': stage,'epoch_start_utc': epoch_start_utc,
                      'usable': is_usable,'reason': reason}

            missing = []
            for sensor in ['BVP', 'ACC', 'EDA', 'TEMP', 'HR']:
                match_seg = sensor_segments.get(sensor)
                if match_seg is not None and match_seg['start_dt'] <= epoch_start_utc and epoch_end_utc <= match_seg['end_dt']:
                    offset_sec = (epoch_start_utc - match_seg['start_dt']).total_seconds()
                    freq = match_seg['freq']
                    start_row = int(round(offset_sec * freq))
                    end_row = start_row + int(round(freq * 30))
                    record.update({f'{sensor.lower()}_start_row':start_row, 
                    f'{sensor.lower()}_end_row':end_row, f'{sensor.lower()}_freq':freq})
                else:
                    record.update({f'{sensor.lower()}_start_row': np.nan,f'{sensor.lower()}_end_row': np.nan,f'{sensor.lower()}_freq': np.nan})
                    missing.append(sensor.lower())

            if missing:
                record['usable']=False
                record['reason'] = 'No_wearable_data' if len(missing)==5 else f"Missing_{'+'.join(missing)}_segment"
            
            all_alignments.append(record)

    df_alignment = pd.DataFrame(all_alignments)
    df_alignment.to_csv(output_dir/'aauwss_epoch_alignment.csv', index=False)

    missing_summary = df_alignment.groupby(['participant', 'usable']).size().unstack(fill_value=0)
    print(f"AAUWSS Epoch Alignment Manifest saved to: {output_dir/'aauwss_epoch_alignment.csv'}\n")
    print("Usable vs Excluded Epochs per Participant:")
    print(missing_summary)

def aauwss_quality_audit(config, data_path, output_dir):
    def load_segment_files(seg_dir):
        files = ['BVP.csv', 'ACC.csv', 'EDA.csv', 'TEMP.csv', 'HR.csv']
        data = {}
        for f in files:
            fp = seg_dir/f
            if fp.exists():
                data[f.replace('.csv', '')] = pd.read_csv(fp, skiprows=2, header=None)[0].to_numpy()
            else:
                data[f.replace('.csv', '')] = np.array([])
        return data

    df_alignment = pd.read_csv(output_dir/'aauwss_epoch_alignment.csv')
    grouped = df_alignment.groupby('participant')
    aauwss_epoch_quality_log = []
    
    for participant_id, group in grouped:
        empatica_dir = data_path / 'empatica' / participant_id
        cached_signals = load_segment_files(empatica_dir)
        
        for _, epoch_row in group.iterrows():
            if not epoch_row['usable']:
                aauwss_epoch_quality_log.append({
                    'participant': participant_id, 'epoch_number': epoch_row['epoch_number'],
                    'sleep_stage': epoch_row['sleep_stage'], 'usable': False,
                    'reason': str(epoch_row['reason'])
                })
                continue

            s_bvp = int(epoch_row['bvp_start_row'])
            s_acc = int(epoch_row['acc_start_row'])
            s_eda = int(epoch_row['eda_start_row'])
            s_temp = int(epoch_row['temp_start_row'])
            s_hr = int(epoch_row['hr_start_row'])
            epoch_signals = {'BVP': cached_signals['BVP'][s_bvp:s_bvp + 1920],
                            'ACC_X': cached_signals['ACC'][s_acc:s_acc + 960],
                            'EDA': cached_signals['EDA'][s_eda:s_eda + 120],
                            'TEMP': cached_signals['TEMP'][s_temp:s_temp + 120],
                            'HR': cached_signals['HR'][s_hr:s_hr + 30]}

            usable, reason = check_epoch_quality(epoch_signals, epoch_row['sleep_stage'], config['thresholds'])
            aauwss_epoch_quality_log.append({'participant': participant_id, 'epoch_number': epoch_row['epoch_number'],
                                            'sleep_stage': epoch_row['sleep_stage'], 'usable': usable, 'reason': reason})
    df_aauwss_quality = pd.DataFrame(aauwss_epoch_quality_log)
    df_aauwss_quality.to_csv(output_dir / 'aauwss_quality_audit.csv', index=False)
    print(f"Saved aauwss_quality_audit.csv to {output_dir}.")