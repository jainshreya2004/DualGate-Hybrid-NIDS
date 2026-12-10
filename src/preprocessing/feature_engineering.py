"""
feature_engineering.py
======================
Extracts domain-engineered network traffic ratio features cleanly per split
(with zero train-test statistical leakage), plus collinearity pruning fitted
strictly on the training split.
"""

import numpy as np
import pandas as pd


def add_unsw_domain_features(df: pd.DataFrame):
    """
    Adds the 8 domain-engineered network flow ratio features from the
    supervised pipeline:
      bytes_ratio, pkts_ratio, tot_bytes, tot_pkts,
      bytes_per_pkt, load_ratio, ttl_diff, loss_total
    Returns (df_copy, list_of_engineered_col_names).
    """
    out = df.copy()
    eng_cols = []
    if {'sbytes', 'dbytes'}.issubset(out.columns):
        out['bytes_ratio'] = out['sbytes'] / (out['dbytes'].clip(lower=0) + 1.0)
        out['tot_bytes'] = out['sbytes'] + out['dbytes']
        eng_cols.extend(['bytes_ratio', 'tot_bytes'])
    if {'spkts', 'dpkts'}.issubset(out.columns):
        out['pkts_ratio'] = out['spkts'] / (out['dpkts'].clip(lower=0) + 1.0)
        out['tot_pkts'] = out['spkts'] + out['dpkts']
        eng_cols.extend(['pkts_ratio', 'tot_pkts'])
    if {'tot_bytes', 'tot_pkts'}.issubset(out.columns):
        out['bytes_per_pkt'] = out['tot_bytes'] / (out['tot_pkts'].clip(lower=0) + 1.0)
        eng_cols.append('bytes_per_pkt')
    if {'sload', 'dload'}.issubset(out.columns):
        out['load_ratio'] = out['sload'] / (out['dload'].clip(lower=0) + 1.0)
        eng_cols.append('load_ratio')
    if {'sttl', 'dttl'}.issubset(out.columns):
        out['ttl_diff'] = out['sttl'] - out['dttl']
        eng_cols.append('ttl_diff')
    if {'sloss', 'dloss'}.issubset(out.columns):
        out['loss_total'] = out['sloss'] + out['dloss']
        eng_cols.append('loss_total')
    return out, eng_cols


def add_nsl_domain_features(df: pd.DataFrame):
    """
    Adds NSL-KDD domain flow ratio features plus service/error aggregation ratios.
    """
    out = df.copy()
    eng_cols = []
    if {'src_bytes', 'dst_bytes'}.issubset(out.columns):
        out['bytes_ratio'] = out['src_bytes'] / (out['dst_bytes'].clip(lower=0) + 1.0)
        out['tot_bytes'] = out['src_bytes'] + out['dst_bytes']
        eng_cols.extend(['bytes_ratio', 'tot_bytes'])
    if {'count', 'srv_count'}.issubset(out.columns):
        out['srv_to_conn_ratio'] = out['srv_count'] / (out['count'].clip(lower=0) + 1.0)
        eng_cols.append('srv_to_conn_ratio')
    if {'serror_rate', 'rerror_rate'}.issubset(out.columns):
        out['total_err_rate'] = out['serror_rate'] + out['rerror_rate']
        eng_cols.append('total_err_rate')
    if {'dst_host_count', 'dst_host_srv_count'}.issubset(out.columns):
        out['dst_srv_ratio'] = out['dst_host_srv_count'] / (out['dst_host_count'].clip(lower=0) + 1.0)
        eng_cols.append('dst_srv_ratio')
    return out, eng_cols


def add_cicids_domain_features(df: pd.DataFrame):
    """
    Adds symmetric flow ratio features tailored to CICFlowMeter attributes.
    """
    out = df.copy()
    eng_cols = []
    fwd_len = 'Total Length of Fwd Packets'
    bwd_len = 'Total Length of Bwd Packets'
    fwd_pkts = 'Total Fwd Packets'
    bwd_pkts = 'Total Backward Packets'

    if {fwd_len, bwd_len}.issubset(out.columns):
        out['bytes_ratio'] = out[fwd_len] / (out[bwd_len].clip(lower=0) + 1.0)
        out['tot_bytes'] = out[fwd_len] + out[bwd_len]
        eng_cols.extend(['bytes_ratio', 'tot_bytes'])
    if {fwd_pkts, bwd_pkts}.issubset(out.columns):
        out['pkts_ratio'] = out[fwd_pkts] / (out[bwd_pkts].clip(lower=0) + 1.0)
        out['tot_pkts'] = out[fwd_pkts] + out[bwd_pkts]
        eng_cols.extend(['pkts_ratio', 'tot_pkts'])
    if {'tot_bytes', 'tot_pkts'}.issubset(out.columns):
        out['bytes_per_pkt'] = out['tot_bytes'] / (out['tot_pkts'].clip(lower=0) + 1.0)
        eng_cols.append('bytes_per_pkt')
    if {'Fwd Packet Length Max', 'Fwd Packet Length Min'}.issubset(out.columns):
        out['fwd_pkt_len_spread'] = out['Fwd Packet Length Max'] - out['Fwd Packet Length Min']
        eng_cols.append('fwd_pkt_len_spread')
    if {'Flow IAT Mean', 'Flow IAT Std'}.issubset(out.columns):
        out['iat_cv'] = out['Flow IAT Std'] / (out['Flow IAT Mean'].abs() + 1.0)
        eng_cols.append('iat_cv')
    return out, eng_cols


def select_non_collinear_features(df_train: pd.DataFrame, numeric_cols: list, protected_cols=None, corr_threshold=0.95):
    """
    Removes zero-variance and near-duplicate collinear features (|r| > corr_threshold)
    fitted STRICTLY on df_train so no test distribution leaks.
    Protected columns (such as engineered domain ratios) are retained first.
    """
    protected = set(protected_cols or [])
    sub = df_train[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    variances = sub.var(axis=0)
    non_const = [c for c in numeric_cols if variances[c] > 1e-10]

    # Put protected columns first so if an original column duplicates an engineered ratio, we keep the engineered one
    ordered = [c for c in non_const if c in protected] + [c for c in non_const if c not in protected]
    if len(ordered) <= 1:
        return ordered

    corr_mat = sub[ordered].corr().abs().values
    keep_mask = np.ones(len(ordered), dtype=bool)
    for i in range(len(ordered)):
        if not keep_mask[i]:
            continue
        for j in range(i + 1, len(ordered)):
            if keep_mask[j] and corr_mat[i, j] > corr_threshold:
                if ordered[j] not in protected:
                    keep_mask[j] = False

    kept = [c for c, k in zip(ordered, keep_mask) if k]
    return kept

