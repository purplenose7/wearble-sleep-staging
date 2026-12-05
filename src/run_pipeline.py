from pathlib import Path
import yaml
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from dreamt.audit import dreamt_missingness_audit, dreamt_sync_audit, dreamt_quality_audit
from feature_extraction_helper import generate_epoch_summary
from dreamt.feature_extraction import dreamt_extract_features
from aauwss.audit import aauwss_label_audit, aauwss_missing_summary, aauwss_quality_audit
from aauwss.feature_extraction import aauwss_extract_features
from dreamt.baselines import BaselineExperiment
from dreamt.lightgbm_model import evaluate_sensor_ablation, generate_oof, freeze_model
from dreamt.validation import lowest_perf_participants
from aauwss.validation import external_validation, assess_domain_shift, shap_summary, rel_time_check, modality_ablation_aauwss

def run_pipeline(audits=True, feat_extraction=True, baselines=True, train=True, validation=True):
    ROOT = Path.cwd().resolve() 
    with open(ROOT/'config.yaml','r') as file:
        config = yaml.safe_load(file)    
    Path.mkdir(ROOT/'results'/'temp'/'inventory'/'dreamt',parents=True,exist_ok=True)
    Path.mkdir(ROOT/'results'/'temp'/'inventory'/'aauwss',parents=True,exist_ok=True)

    dreamt_data_path = ROOT/config['dreamt']['path']/'data_64Hz'
    aauwss_data_path = ROOT/config['aauwss']['path']
    output_path = ROOT/'results'/'inventory'
    interim_path = ROOT/'data'/'interim'

    if audits:
        dreamt_missingness_audit(dreamt_data_path, output_path/'dreamt',
                                config['dreamt']['rows_per_epoch'])
        dreamt_sync_audit(config, dreamt_data_path, output_path/'dreamt')
        dreamt_quality_audit(config, dreamt_data_path, output_path/'dreamt')

        aauwss_label_audit(aauwss_data_path,output_path/'aauwss')
        aauwss_missing_summary(aauwss_data_path,output_path/'aauwss')
        aauwss_quality_audit(config, aauwss_data_path, output_path/'aauwss')

    if feat_extraction:
        dreamt_extract_features(dreamt_data_path, interim_path)
        aauwss_extract_features(output_path, aauwss_data_path, interim_path)
        generate_epoch_summary(output_path/'dreamt','dreamt_quality_audit.csv', output_path/'dreamt'/'dreamt_usable_epochs.csv')
        generate_epoch_summary(output_path,'aauwss_quality_audit.csv', output_path/'aauwss'/'aauwss_usable_epochs.csv')

    if baselines:
        experiment = BaselineExperiment(parquet_path=ROOT/'data'/'interim'/'features_dreamt.parquet',
                                        folds_dir=ROOT/'results', results_dir=ROOT/'results'/'baselines', 
                                        config=config, n_splits=5)

        experiment.make_folds()
        models = [('majority class', None, False),
                ('random forest', lambda: RandomForestClassifier(n_estimators=100, class_weight='balanced', 
                                                                n_jobs=-1, random_state=config['seed']), False),
                ('svm', lambda: SVC(kernel='rbf', class_weight='balanced', random_state=config['seed']), True),          
                ('logistic regression', lambda: LogisticRegression(max_iter=1000, random_state=config['seed']), True)]
        experiment.run_baselines(models)
    
    dreamt_parquet_path = ROOT/'data'/'interim'/'features_dreamt.parquet'
    aauwss_parquet_path = ROOT/'data'/'interim'/'features_aauwss.parquet'
    folds_path   = ROOT/'results'/'folds.csv'
    params_path  = ROOT/'results'/'dreamt_tuning'/'best_params_engineered.json'
    results_dir  = ROOT/'results'
    frozen_dir   = ROOT/'results'/'frozen_model'
    tables_dir   = ROOT/'results'/'tables'
    figures_dir  = ROOT/'results'/'figures'
    

    if train:
        evaluate_sensor_ablation(dreamt_parquet_path, folds_path, params_path, config)
        generate_oof(results_dir, dreamt_parquet_path, folds_path, params_path, config)
        freeze_model(frozen_dir, dreamt_parquet_path, params_path, config)

    if validation:
        #Analysis on DREAMT data
        lowest_perf_participants(frozen_dir, tables_dir, dreamt_parquet_path)

        #Validation and analysis on AAUWSS data
        external_validation(frozen_dir, tables_dir, figures_dir, dreamt_parquet_path, aauwss_parquet_path, config)
        assess_domain_shift(dreamt_parquet_path, aauwss_parquet_path)
        shap_summary(frozen_dir, figures_dir, dreamt_parquet_path, config)
        rel_time_check(frozen_dir, tables_dir, dreamt_parquet_path, aauwss_parquet_path, params_path, config)
        modality_ablation_aauwss(frozen_dir, tables_dir, dreamt_parquet_path, aauwss_parquet_path, params_path, config)

if __name__=='__main__':
    run_pipeline()