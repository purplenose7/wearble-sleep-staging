from sklearn.model_selection import StratifiedGroupKFold
import pandas as pd
import yaml
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from validation_helper import load_features
from sklearn.impute import SimpleImputer


class BaselineExperiment:
    def __init__(self, parquet_path, folds_dir, results_dir, config, n_splits=5):
        self.parquet_path = Path(parquet_path)
        self.folds_dir = Path(folds_dir)
        self.results_dir = Path(results_dir)
        self.config = config
        self.n_splits = n_splits
        
        self.folds_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.df_usable = None
        self.X = None
        self.y = None
        self.groups = None
        self.classes = None
        self.folds = None
        self.results = []
        self._load_data()

    def _load_data(self):
        df = load_features(self.parquet_path)
        self.df_usable = df[df['usable']].reset_index(drop=True)

        meta_cols = ['participant', 'epoch_number', 'label', 'usable', 'reason', 'target']
        feature_cols = [c for c in self.df_usable.columns if c not in meta_cols]

        self.X = self.df_usable[feature_cols].to_numpy()
        self.y = self.df_usable['label'].to_numpy()
        self.groups = self.df_usable['participant'].to_numpy()
        self.classes = sorted(self.df_usable['label'].unique())

        print(f"Loaded {len(self.df_usable)} usable epochs")
        print(f"Participants: {len(np.unique(self.groups))}")
        print(f"Features: {self.X.shape[1]}")
        print(f"Classes: {self.classes}")

    @staticmethod
    def compute_metrics(y_true, y_pred, classes):
        macro_f1 = f1_score(y_true, y_pred, average='macro', labels=classes)
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        kappa = cohen_kappa_score(y_true, y_pred, labels=classes)
        cm = confusion_matrix(y_true, y_pred, labels=classes)

        prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=classes, 
                                                           zero_division=0)

        stage_metrics = pd.DataFrame({'Sleep_Stage': classes,'Precision': prec,'Recall': rec,'F1-Score': f1})

        return {'macro_f1': macro_f1,'balanced_accuracy': bal_acc,'kappa': kappa,'stage_metrics': stage_metrics,'confusion_matrix': cm}

    def make_folds(self):
        sgkf = StratifiedGroupKFold(n_splits=self.n_splits,shuffle=True,random_state=self.config['seed'])
        self.folds = list(sgkf.split(self.X, self.y, self.groups))
        fold_mapping = []
        for fold_idx, (_, val_idx) in enumerate(self.folds):
            for participant in np.unique(self.groups[val_idx]):
                fold_mapping.append({'participant': participant,'fold': fold_idx})

        df_folds = pd.DataFrame(fold_mapping)
        df_folds.to_csv(self.folds_dir/'folds.csv', index=False)

        print(f"Saved folds to {self.folds_dir/'folds.csv'}")

    def run_baselines(self, models):
        if self.folds is None:
            raise RuntimeError("Run make_folds() before run_baselines().")

        for model_name, model_fn, scale in models:
            fold_metrics = []
            stage_metrics_all = []
            accumulated_cm = np.zeros((len(self.classes), len(self.classes)), dtype=int)

            for fold_idx, (train_idx, val_idx) in enumerate(self.folds):
                X_train, y_train = self.X[train_idx], self.y[train_idx]
                X_val, y_val = self.X[val_idx], self.y[val_idx]

                imputer = SimpleImputer(strategy='median')
                X_train = imputer.fit_transform(X_train)
                X_val = imputer.transform(X_val)
                
                if scale:
                    scaler = StandardScaler()
                    X_train = scaler.fit_transform(X_train)
                    X_val = scaler.transform(X_val)

                if model_name == 'majority class':
                    maj = pd.Series(y_train).mode()[0]
                    preds = np.array([maj] * len(y_val))
                else:
                    model = model_fn()
                    model.fit(X_train, y_train)
                    preds = model.predict(X_val)

                metrics = self.compute_metrics(y_val, preds, self.classes)

                fold_metrics.append({'fold': fold_idx,'macro_f1': metrics['macro_f1'],
                                     'balanced_accuracy': metrics['balanced_accuracy'],
                                     'kappa': metrics['kappa']})

                stage_df = metrics['stage_metrics'].copy()
                stage_df['fold'] = fold_idx
                stage_metrics_all.append(stage_df)
                accumulated_cm += metrics['confusion_matrix']

            fold_df = pd.DataFrame(fold_metrics)
            safe_name = model_name.lower().replace(' ', '_')

            fold_df.to_csv(self.results_dir/f'{safe_name}_fold_metrics.csv',index=False)
            stage_df = pd.concat(stage_metrics_all, ignore_index=True)
            stage_df.to_csv(self.results_dir/f'{safe_name}_stage_metrics.csv',index=False)

            cm_df = pd.DataFrame(accumulated_cm,index=self.classes,columns=self.classes)
            cm_df.index.name = 'Actual'
            cm_df.to_csv(self.results_dir/f'{safe_name}_confusion_matrix.csv')

            summary = {'model': model_name,'macro_f1_mean': fold_df['macro_f1'].mean(),'macro_f1_std': fold_df['macro_f1'].std(),
                       'balanced_accuracy_mean': fold_df['balanced_accuracy'].mean(),'balanced_accuracy_std': fold_df['balanced_accuracy'].std(),
                       'kappa_mean': fold_df['kappa'].mean(),'kappa_std': fold_df['kappa'].std()}
            self.results.append(summary)

            print(f"\n{model_name.upper()}")
            print(f"Macro-F1: {summary['macro_f1_mean']:.4f} ± {summary['macro_f1_std']:.4f}")
            print(f"Balanced Accuracy: {summary['balanced_accuracy_mean']:.4f} ± {summary['balanced_accuracy_std']:.4f}")
            print(f"Cohen's Kappa: {summary['kappa_mean']:.4f} ± {summary['kappa_std']:.4f}")

        summary_df = pd.DataFrame(self.results)
        summary_df.to_csv(self.results_dir/'baseline_summary.csv',index=False)
        print(f"\nAll baseline results saved to {self.results_dir}")
