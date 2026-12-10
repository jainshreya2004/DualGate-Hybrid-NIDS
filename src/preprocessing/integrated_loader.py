"""
integrated_loader.py
====================
Leakage-free Dual-Stream Dataset Loader for UNSW-NB15, NSL-KDD, and CICIDS2017.

Fixes critical bugs found in earlier pipelines:
1. Never concatenates train + test before computing medians, top-K categories, or scalers.
2. Uses official train/test files for UNSW-NB15 and NSL-KDD (KDDTrain+ / KDDTest+),
   preserving multi-class attack families AND unseen sub-types.
3. For CICIDS2017, reads across ALL 8 full CSVs (fixing the nrows=15000 bug that missed
   DDoS/DoS/PortScan) and partitions attack days STRICTLY disjointly into
   Gate-2 Train / Mixed Val / Held-out Test, while keeping Monday strictly Normal for Gate 1.
4. Outputs Dual-Stream features:
   - neural: Signed Log1p + QuantileTransformer([0, 1]) + OHE (for Gate 1 EIF/SVDD/VAE)
   - eng_ratios: Standardized engineered ratio features (for Gate 1+2 Fused Handshake)
"""

import os
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, RobustScaler

from src.preprocessing.feature_engineering import (
    add_cicids_domain_features,
    add_nsl_domain_features,
    add_unsw_domain_features,
    select_non_collinear_features,
)

DATASETS_DIR = os.environ.get("NIDS_DATASETS_DIR", r"d:\Btechproject\DATASETS CSV")


class SignedLogQuantileScaler(BaseEstimator, TransformerMixin):
    """
    Handles negative values (e.g. ttl_diff = sttl - dttl) cleanly via sign(x)*log1p(|x|)
    followed by QuantileTransformer(output_distribution='uniform') clipped to [0, 1].
    """
    def __init__(self, n_quantiles=800, random_state=42):
        self.n_quantiles = n_quantiles
        self.random_state = random_state
        self.qt = None

    def _signed_log(self, X):
        X_arr = np.asarray(X, dtype=np.float32)
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
        return np.sign(X_arr) * np.log1p(np.abs(X_arr))

    def fit(self, X, y=None):
        X_log = self._signed_log(X)
        n_samples = X_log.shape[0]
        nq = min(self.n_quantiles, max(n_samples, 10))
        self.qt = QuantileTransformer(
            n_quantiles=nq,
            output_distribution="uniform",
            random_state=self.random_state,
            subsample=min(100000, n_samples),
        )
        self.qt.fit(X_log)
        return self

    def transform(self, X):
        X_log = self._signed_log(X)
        return np.clip(self.qt.transform(X_log), 0.0, 1.0).astype(np.float32)


def _group_rare_categories_fit(df_train: pd.DataFrame, cat_cols: list, top_k=15):
    top_maps = {}
    for c in cat_cols:
        top_vals = set(df_train[c].astype(str).value_counts().nlargest(top_k).index)
        top_maps[c] = top_vals
    return top_maps


def _apply_rare_categories(df: pd.DataFrame, cat_cols: list, top_maps: dict):
    out = df.copy()
    for c in cat_cols:
        allowed = top_maps[c]
        out[c] = out[c].astype(str).where(out[c].astype(str).isin(allowed), "other")
    return out


def _clean_numeric_splits(dfs: list, numeric_cols: list, fit_df_idx=0):
    for df in dfs:
        for c in numeric_cols:
            s = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
            s[~np.isfinite(s)] = np.nan
            df[c] = s
    medians = dfs[fit_df_idx][numeric_cols].median().fillna(0.0)
    for df in dfs:
        for c in numeric_cols:
            df[c] = df[c].fillna(np.float32(medians[c]))
    return medians


class SignedLogRobustScaler(BaseEstimator, TransformerMixin):
    """
    Applies sign(x)*log1p(|x|) followed by RobustScaler clipped to [-12, 12].
    Preserves heavy-tail anomaly spikes for EIF and Deep SVDD without uniform
    quantile squashing.
    """
    def __init__(self):
        self.rs = RobustScaler()

    def _signed_log(self, X):
        X_arr = np.asarray(X, dtype=np.float32)
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
        return np.sign(X_arr) * np.log1p(np.abs(X_arr))

    def fit(self, X, y=None):
        self.rs.fit(self._signed_log(X))
        return self

    def transform(self, X):
        Z = self.rs.transform(self._signed_log(X))
        return np.clip(Z, -12.0, 12.0).astype(np.float32)


def _build_dual_stream_outputs(
    df_g1_train, df_val_norm, df_val_mixed, df_g2_train, df_test,
    numeric_cols, cat_cols, eng_cols, random_state=42
):
    top_maps = _group_rare_categories_fit(df_g2_train, cat_cols, top_k=15) if cat_cols else {}
    if cat_cols:
        df_g1_train = _apply_rare_categories(df_g1_train, cat_cols, top_maps)
        df_val_norm = _apply_rare_categories(df_val_norm, cat_cols, top_maps)
        df_val_mixed = _apply_rare_categories(df_val_mixed, cat_cols, top_maps)
        df_g2_train = _apply_rare_categories(df_g2_train, cat_cols, top_maps)
        df_test = _apply_rare_categories(df_test, cat_cols, top_maps)

    all_cols = numeric_cols + cat_cols
    transformers_neural = [("num", SignedLogQuantileScaler(random_state=random_state), numeric_cols)]
    transformers_tail = [("num", SignedLogRobustScaler(), numeric_cols)]
    if cat_cols:
        transformers_neural.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
        transformers_tail.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))

    prep_neural = ColumnTransformer(transformers=transformers_neural)
    X_g1_train = prep_neural.fit_transform(df_g1_train[all_cols]).astype(np.float32)
    X_val_norm = prep_neural.transform(df_val_norm[all_cols]).astype(np.float32)
    X_val_mixed = prep_neural.transform(df_val_mixed[all_cols]).astype(np.float32)
    X_g2_train_neural = prep_neural.transform(df_g2_train[all_cols]).astype(np.float32)
    X_test_neural = prep_neural.transform(df_test[all_cols]).astype(np.float32)

    # Tail-preserving stream for EIF & Deep SVDD (prevents QuantileTransformer tail compression)
    prep_tail = ColumnTransformer(transformers=transformers_tail)
    X_g1_train_tail = prep_tail.fit_transform(df_g1_train[all_cols]).astype(np.float32)
    X_val_norm_tail = prep_tail.transform(df_val_norm[all_cols]).astype(np.float32)
    X_val_mixed_tail = prep_tail.transform(df_val_mixed[all_cols]).astype(np.float32)
    X_g2_train_tail = prep_tail.transform(df_g2_train[all_cols]).astype(np.float32)
    X_test_tail = prep_tail.transform(df_test[all_cols]).astype(np.float32)

    cat_names = list(prep_neural.named_transformers_["cat"].get_feature_names_out(cat_cols)) if cat_cols else []
    neural_feature_names = numeric_cols + cat_names

    # Tree / Engineered Ratios Stream
    eng_scaler = RobustScaler()
    R_g1_train = eng_scaler.fit_transform(df_g1_train[eng_cols].values.astype(np.float32)).astype(np.float32)
    R_val_mixed = eng_scaler.transform(df_val_mixed[eng_cols].values.astype(np.float32)).astype(np.float32)
    R_g2_train = eng_scaler.transform(df_g2_train[eng_cols].values.astype(np.float32)).astype(np.float32)
    R_test = eng_scaler.transform(df_test[eng_cols].values.astype(np.float32)).astype(np.float32)

    # Full Raw+Engineered Stream (for baseline & Gate 2 trees)
    ohe_tree = OneHotEncoder(handle_unknown="ignore", sparse_output=False) if cat_cols else None
    if ohe_tree is not None:
        ohe_tree.fit(df_g2_train[cat_cols])
        X_g2_raw = np.hstack([df_g2_train[numeric_cols].values, ohe_tree.transform(df_g2_train[cat_cols])]).astype(np.float32)
        X_test_raw = np.hstack([df_test[numeric_cols].values, ohe_tree.transform(df_test[cat_cols])]).astype(np.float32)
    else:
        X_g2_raw = df_g2_train[numeric_cols].values.astype(np.float32)
        X_test_raw = df_test[numeric_cols].values.astype(np.float32)

    return {
        "X_g1_train": X_g1_train,
        "X_g1_train_tail": X_g1_train_tail,
        "X_val_norm": X_val_norm,
        "X_val_norm_tail": X_val_norm_tail,
        "X_val_mixed": X_val_mixed,
        "X_val_mixed_tail": X_val_mixed_tail,
        "y_val_mixed": df_val_mixed["label"].values.astype(int),
        "X_g2_train_neural": X_g2_train_neural,
        "X_g2_train_tail": X_g2_train_tail,
        "X_g2_train_raw": X_g2_raw,
        "R_g2_train": R_g2_train,
        "y_g2_train_bin": df_g2_train["label"].values.astype(int),
        "y_g2_train_cat": df_g2_train["attack_cat"].values.astype(str),
        "X_test_neural": X_test_neural,
        "X_test_tail": X_test_tail,
        "X_test_raw": X_test_raw,
        "R_test": R_test,
        "R_g1_train": R_g1_train,
        "R_val_mixed": R_val_mixed,
        "y_test_bin": df_test["label"].values.astype(int),
        "y_test_cat": df_test["attack_cat"].values.astype(str),
        "y_test_sub": df_test["attack_sub"].values.astype(str) if "attack_sub" in df_test.columns else df_test["attack_cat"].values.astype(str),
        "y_g2_train_sub": df_g2_train["attack_sub"].values.astype(str) if "attack_sub" in df_g2_train.columns else df_g2_train["attack_cat"].values.astype(str),
        "neural_feature_names": neural_feature_names,
        "eng_feature_names": eng_cols,
    }


def load_integrated_unsw(g1_train_size=25000, g2_train_size=30000, test_size=40000, random_state=42):
    print("[Loader] Loading UNSW-NB15 (Strict Official Train/Test Split + 8 Domain Ratios)...")
    df_tr = pd.read_csv(os.path.join(DATASETS_DIR, "UNSW-NB15", "train.csv"))
    df_te = pd.read_csv(os.path.join(DATASETS_DIR, "UNSW-NB15", "test.csv"))

    drop_cols = ["srcip", "sport", "dstip", "dsport", "stime", "ltime", "stcpb", "dtcpb", "id"]
    df_tr.drop(columns=[c for c in drop_cols if c in df_tr.columns], inplace=True)
    df_te.drop(columns=[c for c in drop_cols if c in df_te.columns], inplace=True)

    unsw_cat_map = {
        "0": "Normal", 0: "Normal",
        "1": "Reconnaissance", 1: "Reconnaissance",
        "2": "Backdoor", 2: "Backdoor",
        "3": "DoS", 3: "DoS",
        "4": "Exploits", 4: "Exploits",
        "5": "Analysis", 5: "Analysis",
        "6": "Fuzzers", 6: "Fuzzers",
        "7": "Worms", 7: "Worms",
        "8": "Shellcode", 8: "Shellcode",
        "9": "Generic", 9: "Generic",
    }
    for d in (df_tr, df_te):
        d["attack_cat"] = d["attack_cat"].map(lambda x: unsw_cat_map.get(x, unsw_cat_map.get(str(x).strip(), str(x).strip())))
        d["label"] = d["label"].astype(int)

    cat_cols = ["proto", "state", "service"]
    raw_num = [c for c in df_tr.columns if c not in cat_cols + ["label", "attack_cat"]]
    _clean_numeric_splits([df_tr, df_te], raw_num, fit_df_idx=0)

    df_tr, eng_cols = add_unsw_domain_features(df_tr)
    df_te, _ = add_unsw_domain_features(df_te)
    all_num = raw_num + eng_cols
    _clean_numeric_splits([df_tr, df_te], all_num, fit_df_idx=0)

    # Gate 1 Train / Val strictly on Normal traffic from official train.csv
    df_tr_norm = df_tr[df_tr["label"] == 0]
    if len(df_tr_norm) > g1_train_size:
        df_tr_norm = df_tr_norm.sample(n=g1_train_size, random_state=random_state)
    df_g1_train, df_val_norm = train_test_split(df_tr_norm, test_size=0.20, random_state=random_state)

    # Validation attacks strictly from train.csv (disjoint from Gate 2 train!)
    df_tr_att = df_tr[df_tr["label"] == 1]
    val_att_n = min(len(df_tr_att), int(0.30 * len(df_val_norm)))
    df_val_att = df_tr_att.sample(n=val_att_n, random_state=random_state)
    df_val_mixed = pd.concat([df_val_norm, df_val_att], ignore_index=True)

    # Gate 2 Train strictly from train.csv excluding val_att & val_norm (stratified to keep all rare classes!)
    used_idx = set(df_val_norm.index) | set(df_val_att.index)
    df_g2_pool = df_tr.drop(index=list(used_idx))
    if len(df_g2_pool) > g2_train_size:
        # Preserve ALL rare classes (< 2000) and stratify/subsample larger ones
        parts = []
        for cls_name, grp in df_g2_pool.groupby("attack_cat"):
            if len(grp) <= 2000:
                parts.append(grp)
            else:
                cap = max(2000, int(g2_train_size * len(grp) / len(df_g2_pool)))
                parts.append(grp.sample(n=min(len(grp), cap), random_state=random_state))
        df_g2_train = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=random_state)
    else:
        df_g2_train = df_g2_pool.copy()

    # Test strictly from official test.csv using proportional stratified sampling (preserves real class ratios)
    test_n = min(len(df_te), max(test_size, 60000))
    if len(df_te) > test_n:
        df_test, _ = train_test_split(df_te, train_size=test_n, stratify=df_te["attack_cat"], random_state=random_state)
        df_test = df_test.reset_index(drop=True)
    else:
        df_test = df_te.copy()

    kept_num = select_non_collinear_features(df_g1_train, all_num, protected_cols=eng_cols, corr_threshold=0.95)
    print(f"    Numeric features kept after collinearity prune: {len(kept_num)}/{len(all_num)} | Engineered: {len(eng_cols)}")
    return _build_dual_stream_outputs(
        df_g1_train, df_val_norm, df_val_mixed, df_g2_train, df_test,
        kept_num, cat_cols, eng_cols, random_state=random_state
    )


def load_integrated_nsl_kdd(g1_train_size=30000, g2_train_size=35000, random_state=42):
    print("[Loader] Loading NSL-KDD Official KDDTrain+ / KDDTest+ (Multi-Class + 17 Zero-Day Subtypes)...")
    kdd_dir = os.path.join(DATASETS_DIR, "NSL-KDD", "Original_Splits", "KDD")
    col_names = [
        "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
        "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
        "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
        "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
        "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
        "attack_sub", "difficulty",
    ]
    df_tr = pd.read_csv(os.path.join(kdd_dir, "KDDTrain+.txt"), header=None, names=col_names)
    df_te = pd.read_csv(os.path.join(kdd_dir, "KDDTest+.txt"), header=None, names=col_names)
    df_tr.drop(columns=["difficulty"], inplace=True)
    df_te.drop(columns=["difficulty"], inplace=True)

    dos = {"back", "land", "neptune", "pod", "smurf", "teardrop", "apache2", "udpstorm", "processtable", "worm", "mailbomb"}
    probe = {"satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"}
    r2l = {"guess_passwd", "ftp_write", "imap", "phf", "multihop", "warezmaster", "warezclient", "spy", "xlock", "xsnoop", "snmpguess", "snmpgetattack", "httptunnel", "sendmail", "named"}
    u2r = {"buffer_overflow", "loadmodule", "rootkit", "perl", "sqlattack", "xterm", "ps"}

    def map_family(sub):
        s = str(sub).strip().lower()
        if s == "normal": return "Normal"
        if s in dos: return "DoS"
        if s in probe: return "Probe"
        if s in r2l: return "R2L"
        if s in u2r: return "U2R"
        return "R2L"

    for d in (df_tr, df_te):
        d["attack_sub"] = d["attack_sub"].astype(str).str.strip().str.lower()
        d["attack_cat"] = d["attack_sub"].map(map_family)
        d["label"] = (d["attack_cat"] != "Normal").astype(int)

    cat_cols = ["protocol_type", "service", "flag"]
    raw_num = [c for c in df_tr.columns if c not in cat_cols + ["label", "attack_cat", "attack_sub"]]
    _clean_numeric_splits([df_tr, df_te], raw_num, fit_df_idx=0)

    df_tr, eng_cols = add_nsl_domain_features(df_tr)
    df_te, _ = add_nsl_domain_features(df_te)
    all_num = raw_num + eng_cols
    _clean_numeric_splits([df_tr, df_te], all_num, fit_df_idx=0)

    df_tr_norm = df_tr[df_tr["label"] == 0]
    if len(df_tr_norm) > g1_train_size:
        df_tr_norm = df_tr_norm.sample(n=g1_train_size, random_state=random_state)
    df_g1_train, df_val_norm = train_test_split(df_tr_norm, test_size=0.20, random_state=random_state)

    df_tr_att = df_tr[df_tr["label"] == 1]
    df_val_att = df_tr_att.sample(n=min(len(df_tr_att), int(0.35 * len(df_val_norm))), random_state=random_state)
    df_val_mixed = pd.concat([df_val_norm, df_val_att], ignore_index=True)

    used_idx = set(df_val_norm.index) | set(df_val_att.index)
    df_g2_pool = df_tr.drop(index=list(used_idx))
    if len(df_g2_pool) > g2_train_size:
        parts = []
        for cls_name, grp in df_g2_pool.groupby("attack_cat"):
            if len(grp) <= 2000:
                parts.append(grp)
            else:
                cap = max(2000, int(g2_train_size * len(grp) / len(df_g2_pool)))
                parts.append(grp.sample(n=min(len(grp), cap), random_state=random_state))
        df_g2_train = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=random_state)
    else:
        df_g2_train = df_g2_pool.copy()

    # Evaluate on the FULL official KDDTest+ (22,544 samples)
    df_test = df_te.copy()

    kept_num = select_non_collinear_features(df_g1_train, all_num, protected_cols=eng_cols, corr_threshold=0.95)
    print(f"    Numeric features kept after collinearity prune: {len(kept_num)}/{len(all_num)} | Engineered: {len(eng_cols)}")
    return _build_dual_stream_outputs(
        df_g1_train, df_val_norm, df_val_mixed, df_g2_train, df_test,
        kept_num, cat_cols, eng_cols, random_state=random_state
    )


def load_integrated_cicids2017(g1_train_size=25000, g2_train_size=30000, test_size=35000, random_state=42):
    print("[Loader] Loading CICIDS2017 (Stratified Across All 8 CSVs / 5 Days Mon-Fri, Strictly Disjoint Splits)...")
    cic_dir = os.path.join(DATASETS_DIR, "CICIDS2017")
    df_monday = pd.read_csv(os.path.join(cic_dir, "Monday-WorkingHours.pcap_ISCX.csv"))
    df_monday.columns = df_monday.columns.str.strip()

    attack_files = [
        "Tuesday-WorkingHours.pcap_ISCX.csv",
        "Wednesday-workingHours.pcap_ISCX.csv",
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    ]
    # Read full files cleanly and stratify per class per day so rare & modern attacks are all included
    sampled_days = []
    for f in attack_files:
        p = os.path.join(cic_dir, f)
        if not os.path.exists(p):
            continue
        df_day = pd.read_csv(p)
        df_day.columns = df_day.columns.str.strip()
        df_day["Label"] = df_day["Label"].astype(str).str.strip().str.replace("\ufffd", "-", regex=False)
        for lbl, grp in df_day.groupby("Label"):
            cap = 15000 if lbl == "BENIGN" else min(len(grp), 8000)
            sampled_days.append(grp.sample(n=min(len(grp), cap), random_state=random_state))
    df_other = pd.concat(sampled_days, ignore_index=True)

    drop_cols = ["Destination Port", "Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp"]
    for d in (df_monday, df_other):
        d.drop(columns=[c for c in drop_cols if c in d.columns], inplace=True)
        d["attack_cat"] = d["Label"].astype(str).str.strip()
        d["label"] = (d["attack_cat"].str.upper() != "BENIGN").astype(int)
        d.drop(columns=["Label"], inplace=True)

    raw_num = [c for c in df_monday.columns if c not in ["label", "attack_cat"]]
    _clean_numeric_splits([df_monday, df_other], raw_num, fit_df_idx=0)

    df_monday, eng_cols = add_cicids_domain_features(df_monday)
    df_other, _ = add_cicids_domain_features(df_other)
    all_num = raw_num + eng_cols
    _clean_numeric_splits([df_monday, df_other], all_num, fit_df_idx=0)

    # Partition df_other STRICTLY DISJOINTLY into: Gate2 Train (50%) / Mixed Val (15%) / Test (35%)
    # Guard ultra-rare classes (< 6 rows) by grouping label stratification safely
    vc = df_other["attack_cat"].value_counts()
    strat_col = df_other["attack_cat"].where(df_other["attack_cat"].map(vc) >= 6, "RARE_GROUP")
    df_g2_train, df_rest = train_test_split(df_other, test_size=0.50, stratify=strat_col, random_state=random_state)

    vc_r = df_rest["attack_cat"].value_counts()
    strat_r = df_rest["attack_cat"].where(df_rest["attack_cat"].map(vc_r) >= 4, "RARE_GROUP")
    df_val_part, df_test = train_test_split(df_rest, test_size=0.70, stratify=strat_r, random_state=random_state)

    # Gate 1 trains on 100% BENIGN flows across Monday + disjoint Gate2-train BENIGN flows (zero attack labels, zero test overlap!)
    df_g2_benign = df_g2_train[df_g2_train["label"] == 0]
    df_all_norm = pd.concat([
        df_monday[df_monday["label"] == 0].sample(n=min(len(df_monday), g1_train_size // 2), random_state=random_state),
        df_g2_benign.sample(n=min(len(df_g2_benign), g1_train_size // 2), random_state=random_state),
    ], ignore_index=True)
    df_g1_train, df_val_norm = train_test_split(df_all_norm, test_size=0.20, random_state=random_state)

    df_val_att = df_val_part[df_val_part["label"] == 1]
    df_val_mixed = pd.concat([df_val_norm, df_val_att], ignore_index=True)

    if len(df_g2_train) > g2_train_size:
        vc_g2 = df_g2_train["attack_cat"].value_counts()
        strat_g2 = df_g2_train["attack_cat"].where(df_g2_train["attack_cat"].map(vc_g2) >= 4, "RARE_GROUP")
        df_g2_train, _ = train_test_split(df_g2_train, train_size=g2_train_size, stratify=strat_g2, random_state=random_state)
    if len(df_test) > test_size:
        vc_te = df_test["attack_cat"].value_counts()
        strat_te = df_test["attack_cat"].where(df_test["attack_cat"].map(vc_te) >= 4, "RARE_GROUP")
        df_test, _ = train_test_split(df_test, train_size=test_size, stratify=strat_te, random_state=random_state)

    kept_num = select_non_collinear_features(df_g1_train, all_num, protected_cols=eng_cols, corr_threshold=0.95)
    print(f"    Numeric features kept after collinearity prune: {len(kept_num)}/{len(all_num)} | Engineered: {len(eng_cols)}")
    return _build_dual_stream_outputs(
        df_g1_train, df_val_norm, df_val_mixed, df_g2_train, df_test,
        kept_num, [], eng_cols, random_state=random_state
    )
