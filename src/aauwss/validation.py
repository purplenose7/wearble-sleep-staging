import json, warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import (f1_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, roc_auc_score, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold
from dreamt.lightgbm_model import build_engineered_features, load_tuned_params, STAGE_MAP, CLASS_NAMES, CLS_TO_INT, CLS, K

META = ['participant', 'epoch_number', 'label', 'usable', 'reason', 'target']
warnings.filterwarnings('ignore')

def viterbi(logp, logA, logpi):
    T = len(logp)
    d = np.empty((T, K)); b = np.zeros((T, K), int)
    d[0] = logpi + logp[0]
    for t in range(1, T):
        s = d[t-1][:, None] + logA
        b[t] = s.argmax(0); d[t] = s.max(0) + logp[t]
    path = np.empty(T, int); path[-1] = d[-1].argmax()
    for t in range(T-1, 0, -1):
        path[t-1] = b[t, path[t]]
    return path


def _prepare(parquet_path):
    df = pd.read_parquet(parquet_path)
    du = df[df['usable']].copy()
    du['target'] = du['label'].map(STAGE_MAP)
    n_bad = int(du['target'].isna().sum())
    if n_bad:
        print(f"  Dropped {n_bad} epochs with unmapped labels: {sorted(du.loc[du['target'].isna(), 'label'].astype(str).unique())}")
    du = du[du['target'].notna()].copy()
    feat_df, _ = build_engineered_features(df, du)
    base_cols = [c for c in df.columns if c not in META]
    return df, du, feat_df, base_cols


def _align(feat_df, feature_cols):
    missing = [c for c in feature_cols if c not in feat_df.columns]
    if missing:
        raise ValueError(f"AAUWSS is missing {len(missing)} model features (e.g. {missing[:5]}). "
                         "A sensor is probably absent; train a sensor-subset model instead.")
    return np.ascontiguousarray(feat_df[feature_cols].to_numpy(), dtype=np.float32)


def _smooth(bundle, proba, groups, epoch_no):
    out = np.empty(len(proba), int)
    for p in np.unique(groups):
        idx = np.where(groups == p)[0]
        idx = idx[np.argsort(epoch_no[idx])]
        out[idx] = viterbi(np.log(proba[idx] + 1e-6), bundle['logA'], bundle['logpi'])
    return out


def _score(yt, yp, labels):
    return np.array([f1_score(yt, yp, average='macro', labels=labels, zero_division=0),
                     balanced_accuracy_score(yt, yp),
                     cohen_kappa_score(yt, yp, labels=labels)])


def _bootstrap(y, pred, groups, labels, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    parts = np.unique(groups)
    idx_by = {p: np.where(groups == p)[0] for p in parts}
    res = np.empty((n, 3))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i in range(n):
            samp = rng.choice(parts, len(parts), replace=True)
            idx = np.concatenate([idx_by[p] for p in samp])
            res[i] = _score(y[idx], pred[idx], labels)
    return np.percentile(res, [2.5, 97.5], axis=0)        # (2, 3)


def external_validation(frozen_dir, tables_dir, figures_dir, dreamt_parquet_path, aauwss_parquet_path, config):
    frozen_dir, tables_dir, figures_dir = Path(frozen_dir), Path(tables_dir), Path(figures_dir)
    bundle = joblib.load(frozen_dir/'dreamt_lgbm_frozen.joblib')
    model, feature_cols = bundle['model'], bundle['feature_cols']
    seed = config.get('seed', 42)
    use_smooth = config.get('use_smoothing', False)

    print("Preparing AAUWSS"); _, du, feat_a, base_a = _prepare(aauwss_parquet_path)
    print("Preparing DREAMT"); _, du_d, feat_d, base_d = _prepare(dreamt_parquet_path)

    # --- label coverage ---
    dist = pd.DataFrame({'DREAMT': du_d['target'].value_counts(normalize=True),
                         'AAUWSS': du['target'].value_counts(normalize=True)}).reindex(CLASS_NAMES).fillna(0)
    print("\nClass distribution:\n", dist.round(3)); dist.to_csv(tables_dir/'class_distribution.csv')

    # --- feature compatibility (base features only) ---
    shared = [c for c in base_d if c in base_a]
    comp = pd.DataFrame({
        'Feature': shared,
        'DREAMT_Mean': [feat_d[c].mean() for c in shared],
        'AAUWSS_Mean': [feat_a[c].mean() for c in shared],
        'Normalized_Shift': [abs(feat_d[c].mean() - feat_a[c].mean()) / (feat_d[c].std() + 1e-8) for c in shared],
    }).sort_values('Normalized_Shift', ascending=False)
    comp.to_csv(tables_dir/'feature_compatibility.csv', index=False)
    print("\nTop shifted base features:\n", comp.head(5).to_string(index=False))

    # --- predict once ---
    X = _align(feat_a, feature_cols)
    y = du['target'].map(CLS_TO_INT).to_numpy()
    groups = du['participant'].astype(str).to_numpy()
    epoch_no = du['epoch_number'].to_numpy()

    proba = model.predict_proba(X)
    pred_raw = proba.argmax(1)
    if use_smooth:
        pred_smooth = _smooth(bundle, proba, groups, epoch_no)
    pred_final = pred_smooth if use_smooth else pred_raw

    present = np.array(sorted(np.unique(y)))
    print(f"\nStages present in AAUWSS: {[CLASS_NAMES[i] for i in present]} (macro-F1 averaged over these)")

    # --- baselines ---
    majority = np.full_like(y, np.bincount(y).argmax())

    rows = []
    for name, pred in [('Majority class', majority), ('DREAMT model (raw)', pred_raw)] + ([('DREAMT model + Viterbi', pred_smooth)] if use_smooth else []):
        s = _score(y, pred, present)
        ci = _bootstrap(y, pred, groups, present, seed=seed)
        rows.append({'Model': name,
                     **{m: f"{s[i]:.4f} [{ci[0, i]:.4f}, {ci[1, i]:.4f}]"
                        for i, m in enumerate(['Macro_F1', 'Balanced_Accuracy', 'Cohen_Kappa'])}})

    # --- in-domain reference (upper bound on what these features can do on AAUWSS) ---
    n_parts = len(np.unique(groups))
    if n_parts >= 3:
        f1s = []
        for tr, va in StratifiedGroupKFold(min(5, n_parts), shuffle=True, random_state=seed).split(X, y, groups):
            m = lgb.LGBMClassifier(**bundle['params'], class_weight='balanced', objective='multiclass',
                                   subsample_freq=1, random_state=seed, n_jobs=-1, verbosity=-1).fit(X[tr], y[tr])
            f1s.append(_score(y[va], m.predict(X[va]), present))
        f1s = np.array(f1s)
        rows.append({'Model': 'In-domain AAUWSS CV (reference)',
                     'Macro_F1': f"{f1s[:,0].mean():.4f} ± {f1s[:,0].std():.4f}",
                     'Balanced_Accuracy': f"{f1s[:,1].mean():.4f}", 'Cohen_Kappa': f"{f1s[:,2].mean():.4f}"})

    summary = pd.DataFrame(rows)
    summary.to_csv(tables_dir/'external_metrics.csv', index=False)
    print("\nAAUWSS EXTERNAL VALIDATION\n", summary.to_string(index=False))

    # --- per-class metrics ---
    pc = []
    for name, pred in [('raw', pred_raw)] + ([('smoothed', pred_smooth)] if use_smooth else []):
        p, r, f, s = precision_recall_fscore_support(y, pred, labels=CLS, zero_division=0)
        pc.append(pd.DataFrame({'variant': name, 'class': CLASS_NAMES, 'precision': p, 'recall': r, 'f1': f, 'support': s}))
    pc = pd.concat(pc); pc.to_csv(tables_dir/'external_per_class.csv', index=False)
    print("\nPer-class (smoothed):\n", pc[pc.variant == 'smoothed'].round(3).to_string(index=False))

    # --- confusion matrix ---
    cm = confusion_matrix(y, pred_final, labels=CLS)
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(tables_dir/'external_confusion.csv')
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(CLS); ax.set_xticklabels(CLASS_NAMES); ax.set_yticks(CLS); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title('AAUWSS confusion (row-normalised)')
    for i in CLS:
        for j in CLS:
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha='center', va='center', color='white' if cmn[i, j] > .5 else 'black')
    fig.colorbar(im); fig.tight_layout(); fig.savefig(figures_dir/'external_confusion.png', dpi=300); plt.close(fig)

    # --- per-participant ---
    pp = pd.DataFrame([{
        'participant': p, 'n_epochs': int((groups == p).sum()),
        'acc_smooth': float((y[groups == p] == pred_final[groups == p]).mean()),
        'kappa_raw': cohen_kappa_score(y[groups == p], pred_raw[groups == p]),
        'kappa_smooth': cohen_kappa_score(y[groups == p], pred_final[groups == p]),
    } for p in np.unique(groups)])
    pp.to_csv(tables_dir/'external_per_participant.csv', index=False)
    print(f"\nPer-participant kappa (smoothed): median {pp.kappa_smooth.median():.3f}, "
          f"IQR [{pp.kappa_smooth.quantile(.25):.3f}, {pp.kappa_smooth.quantile(.75):.3f}], "
          f"min {pp.kappa_smooth.min():.3f}")


def assess_domain_shift(dreamt_parquet_path, aauwss_parquet_path, seed=42):
    _, du_d, feat_d, base_d = _prepare(dreamt_parquet_path)
    _, du_a, feat_a, base_a = _prepare(aauwss_parquet_path)
    shared = [c for c in base_d if c in base_a]
    if set(base_d) != set(base_a):
        print(f"WARNING: feature sets differ; using {len(shared)} shared base features")

    groups = np.concatenate([('D_' + du_d['participant'].astype(str)).to_numpy(),
                             ('A_' + du_a['participant'].astype(str)).to_numpy()])   # no ID collisions
    y = np.r_[np.zeros(len(du_d), int), np.ones(len(du_a), int)]

    def run(cols, label):
        X = np.ascontiguousarray(pd.concat([feat_d[cols], feat_a[cols]]).to_numpy(), dtype=np.float32)
        aucs = []
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
            clf = lgb.LGBMClassifier(n_estimators=50, learning_rate=0.05, num_leaves=15, random_state=seed,
                                     n_jobs=-1, verbosity=-1).fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[va], clf.predict_proba(X[va])[:, 1]))
        print(f"{label:28s} domain ROC-AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
        clf = lgb.LGBMClassifier(n_estimators=50, learning_rate=0.05, num_leaves=15, random_state=seed,
                                 n_jobs=-1, verbosity=-1, importance_type='gain').fit(X, y)
        return pd.DataFrame({'Feature': cols, 'Gain': clf.feature_importances_}).sort_values('Gain', ascending=False)

    print("DOMAIN DRIFT CLASSIFIER (0.5 = indistinguishable, 1.0 = fully separable)")
    imp_raw = run(shared, 'Raw features')
    run([f'{c}_z' for c in shared if f'{c}_z' in feat_d.columns], 'Per-participant z-scored')
    print("\nTop 5 raw features driving shift:\n", imp_raw.head(5).to_string(index=False))


def shap_summary(frozen_dir, figures_dir, dreamt_parquet_path, config, n_per_participant=40, max_display=20):
    bundle = joblib.load(Path(frozen_dir)/'dreamt_lgbm_frozen.joblib')
    model, feature_cols = bundle['model'], bundle['feature_cols']
    _, du, feat, _ = _prepare(dreamt_parquet_path)
    du = du.assign(_i=np.arange(len(du)))

    samp = (du.groupby('participant', group_keys=False)
              .apply(lambda g: g.sample(n=min(n_per_participant, len(g)), random_state=config.get('seed', 42))))
    X_s = np.ascontiguousarray(feat[feature_cols].to_numpy()[samp['_i'].to_numpy()], dtype=np.float32)

    print(f"Computing TreeSHAP on {len(X_s)} epochs (participant-balanced)")
    sv = shap.TreeExplainer(model).shap_values(X_s)
    if isinstance(sv, np.ndarray) and sv.ndim == 3:          # newer shap: (n, features, classes)
        sv = [sv[:, :, k] for k in range(sv.shape[2])]

    shap.summary_plot(sv, X_s, feature_names=feature_cols, class_names=bundle['class_names'],
                      max_display=max_display, show=False)
    plt.title('SHAP global feature importance (DREAMT)')
    plt.tight_layout(); plt.savefig(Path(figures_dir)/'shap_summary.png', dpi=300); plt.close()
    print(f"Saved {Path(figures_dir)/'shap_summary.png'}")

def rel_time_check(frozen_dir, tables_dir, dreamt_parquet_path, aauwss_parquet_path, params_json_path, config):
    from dreamt.lightgbm_model import load_tuned_params      
    use_smooth = config.get('use_smoothing',False)
    tables_dir = Path(tables_dir); seed = config.get('seed', 42)
    bundle = joblib.load(Path(frozen_dir)/'dreamt_lgbm_frozen.joblib')
    feature_cols = bundle['feature_cols']
    _, consensus = load_tuned_params(params_json_path)

    _, du_d, feat_d, _ = _prepare(dreamt_parquet_path)
    _, du_a, feat_a, _ = _prepare(aauwss_parquet_path)
    y_d = du_d['target'].map(CLS_TO_INT).to_numpy()
    y_a = du_a['target'].map(CLS_TO_INT).to_numpy()
    g_a = du_a['participant'].astype(str).to_numpy()
    ep_a = du_a['epoch_number'].to_numpy()
    present = np.array(sorted(np.unique(y_a)))

    # --- diagnostic: does night timing differ between datasets? ---
    for name, du, y in [('DREAMT', du_d, y_d), ('AAUWSS', du_a, y_a)]:
        rt = feat_d['rel_time'] if name == 'DREAMT' else feat_a['rel_time']
        tab = pd.crosstab(pd.cut(rt.to_numpy(), [0, .33, .66, 1.0001], include_lowest=True,
                                 labels=['first third', 'middle', 'last third']),
                          pd.Series(y).map(dict(enumerate(CLASS_NAMES))), normalize='index').round(3)
        print(f"\n{name}: stage share by night third (rows sum to 1)\n", tab)
        print(f"{name}: epochs per participant, median {du.groupby('participant').size().median():.0f}")

    variants = {
        'full (with rel_time)':      feature_cols,
        'without rel_time':          [c for c in feature_cols if c != 'rel_time'],
        'rel_time only':             ['rel_time'],
    }
    rows = []
    for name, cols in variants.items():
        Xd = np.ascontiguousarray(feat_d[cols].to_numpy(), dtype=np.float32)
        Xa = np.ascontiguousarray(feat_a[cols].to_numpy(), dtype=np.float32)
        m = lgb.LGBMClassifier(**consensus, class_weight='balanced', objective='multiclass',
                               subsample_freq=1, random_state=seed, n_jobs=-1, verbosity=-1).fit(Xd, y_d)
        proba = m.predict_proba(Xa)
        for tag, pred in [('raw', proba.argmax(1))] + ([('viterbi', _smooth(bundle, proba, g_a, ep_a))] if use_smooth else []):
            s = _score(y_a, pred, present)
            ci = _bootstrap(y_a, pred, g_a, present, seed=seed)
            rows.append({'Variant': name, 'Decoding': tag,
                         **{k: f"{s[i]:.4f} [{ci[0,i]:.4f}, {ci[1,i]:.4f}]"
                            for i, k in enumerate(['Macro_F1', 'Balanced_Accuracy', 'Cohen_Kappa'])},
                         'N3_recall': round(float(((pred == 2) & (y_a == 2)).sum() / max((y_a == 2).sum(), 1)), 3)})
    out = pd.DataFrame(rows)
    out.to_csv(tables_dir/'external_rel_time_check.csv', index=False)
    print("\nREL_TIME CHECK (trained on DREAMT, tested on AAUWSS)\n", out.to_string(index=False))

from sklearn.model_selection import StratifiedGroupKFold

MODALITIES = {
    'A1(HR/HRV only)':   ['HR', 'ibi', 'sdnn', 'rmssd', 'pnn50', 'beat_count', 'dominant_freq'],
    'A2(Movement only)': ['mag', 'jerk', 'sd_x', 'sd_y', 'sd_z', 'share_away_1g', 'angle_change'],
    'A3(EDA+TEMP only)': ['eda', 'temp'],
    'A4(All Combined)':  None,
    'A0(rel_time only)': [],
}

def modality_ablation_aauwss(frozen_dir, tables_dir, dreamt_parquet_path, aauwss_parquet_path,
                             params_json_path, config):
    tables_dir = Path(tables_dir); seed = config.get('seed', 42)
    bundle = joblib.load(Path(frozen_dir)/'dreamt_lgbm_frozen.joblib')
    all_cols = bundle['feature_cols']
    _, consensus = load_tuned_params(params_json_path)

    _, du_d, feat_d, _ = _prepare(dreamt_parquet_path)
    _, du_a, feat_a, _ = _prepare(aauwss_parquet_path)
    y_d = du_d['target'].map(CLS_TO_INT).to_numpy()
    y_a = du_a['target'].map(CLS_TO_INT).to_numpy()
    g_a = du_a['participant'].astype(str).to_numpy()
    present = np.array(sorted(np.unique(y_a)))
    n_parts = len(np.unique(g_a))

    def cols_for(keys):
        if keys is None:                                  # A4: everything
            return all_cols
        if keys == []:                                    # A0: time only
            return ['rel_time']
        return ['rel_time'] + [c for c in all_cols
                               if c != 'rel_time' and any(k in c for k in keys)]

    def fit(X, y):
        return lgb.LGBMClassifier(**consensus, class_weight='balanced', objective='multiclass',
                                  subsample_freq=1, random_state=seed, n_jobs=-1,
                                  verbosity=-1).fit(X, y)

    rows = []
    for name, keys in MODALITIES.items():
        cols = cols_for(keys)
        Xd = np.ascontiguousarray(feat_d[cols].to_numpy(), dtype=np.float32)
        Xa = np.ascontiguousarray(feat_a[cols].to_numpy(), dtype=np.float32)

        pred = fit(Xd, y_d).predict(Xa)
        s = _score(y_a, pred, present)
        ci = _bootstrap(y_a, pred, g_a, present, seed=seed)

        cv = []
        for tr, va in StratifiedGroupKFold(min(5, n_parts), shuffle=True,
                                           random_state=seed).split(Xa, y_a, g_a):
            cv.append(_score(y_a[va], fit(Xa[tr], y_a[tr]).predict(Xa[va]), present))
        cv = np.array(cv)

        rows.append({
            'Configuration': name, 'n_features': len(cols),
            'AAUWSS_transfer_F1': f"{s[0]:.4f} [{ci[0,0]:.4f}, {ci[1,0]:.4f}]",
            'AAUWSS_transfer_Kappa': f"{s[2]:.4f}",
            'AAUWSS_in-domain_F1': f"{cv[:,0].mean():.4f} ± {cv[:,0].std():.4f}",
            'AAUWSS_in-domain_Kappa': f"{cv[:,2].mean():.4f}",
        })

    out = pd.DataFrame(rows)
    out.to_csv(tables_dir/'aauwss_modality_ablation.csv', index=False)
    print("\nMODALITY ABLATION ON AAUWSS\n", out.to_string(index=False))