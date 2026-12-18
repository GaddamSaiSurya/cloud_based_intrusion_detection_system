import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

NSL_CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

ATTACK_FAMILY_MAP = {
    "normal": "normal",
    # DoS
    "neptune": "dos", "smurf": "dos", "back": "dos", "teardrop": "dos",
    "pod": "dos", "land": "dos", "apache2": "dos", "udpstorm": "dos",
    "processtable": "dos", "mailbomb": "dos",
    # Probe
    "satan": "probe", "ipsweep": "probe", "portsweep": "probe", "nmap": "probe",
    "mscan": "probe", "saint": "probe",
    # R2L
    "guess_passwd": "r2l", "ftp_write": "r2l", "imap": "r2l", "phf": "r2l",
    "multihop": "r2l", "warezmaster": "r2l", "warezclient": "r2l", "spy": "r2l",
    "xlock": "r2l", "xsnoop": "r2l", "snmpguess": "r2l", "snmpgetattack": "r2l",
    "httptunnel": "r2l", "named": "r2l",
    # U2R
    "buffer_overflow": "u2r", "loadmodule": "u2r", "rootkit": "u2r", "perl": "u2r",
    "sqlattack": "u2r", "xterm": "u2r", "ps": "u2r",
}


def map_nsl_attack_category(raw_label: str) -> str:
    cleaned = str(raw_label).strip().rstrip(".").lower()
    if cleaned in ATTACK_FAMILY_MAP:
        return ATTACK_FAMILY_MAP[cleaned]
    if cleaned in {"normal", "dos", "probe", "r2l", "u2r"}:
        return cleaned
    return "dos"


def load_dataset(csv_path: str, dataset_type: str = "nsl_kdd") -> pd.DataFrame:
    if dataset_type == "nsl_kdd":
        peek = pd.read_csv(csv_path, nrows=1, header=None)
        has_header = str(peek.iloc[0, 0]).strip() == "duration"
        if has_header:
            df = pd.read_csv(csv_path)
        else:
            df = pd.read_csv(csv_path, header=None)
            if df.shape[1] == len(NSL_KDD_COLUMNS):
                df.columns = NSL_KDD_COLUMNS
            elif df.shape[1] == len(NSL_KDD_COLUMNS) - 1:
                df.columns = NSL_KDD_COLUMNS[:-1]
            else:
                raise ValueError(f"Unexpected column count {df.shape[1]} in {csv_path}")

        df = df.drop(columns=["difficulty"], errors="ignore")
        df["attack_category"] = df["label"].apply(map_nsl_attack_category)
        df["binary_label"] = np.where(df["attack_category"] == "normal", 0, 1)
        return df

    # Generic / Bot-IoT CSV support (expects 'category' or 'label' or 'attack')
    df = pd.read_csv(csv_path, low_memory=False)
    drop_leak = [c for c in ["pkSeqID", "stime", "ltime", "saddr", "daddr", "sport", "dport"] if c in df.columns]
    df = df.drop(columns=drop_leak, errors="ignore")

    if "category" in df.columns:
        df["attack_category"] = df["category"].astype(str).str.strip().str.lower()
    elif "label" in df.columns:
        df["attack_category"] = df["label"].astype(str).str.strip().str.lower()
    else:
        raise ValueError("Dataset must include a 'category' or 'label' column.")

    df["binary_label"] = np.where(df["attack_category"].isin(["normal", "0"]), 0, 1)
    return df


class TrafficPreprocessor:
    def __init__(self, top_k_features: int = 30):
        self.top_k_features = top_k_features
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.scaler = StandardScaler()
        self.categorical_cols: list[str] = []
        self.numeric_cols: list[str] = []
        self.all_feature_names: list[str] = []
        self.selected_features: list[str] = []

    def _build_matrix(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        X_raw = df.drop(columns=["label", "category", "attack", "subcategory", "attack_category", "binary_label"], errors="ignore").copy()

        if fit:
            self.categorical_cols = [
                c for c in X_raw.columns
                if c in NSL_CATEGORICAL_COLS or X_raw[c].dtype == "object"
            ]
            self.numeric_cols = [c for c in X_raw.columns if c not in self.categorical_cols]

        for col in self.numeric_cols:
            if col not in X_raw.columns:
                X_raw[col] = 0.0
        for col in self.categorical_cols:
            if col not in X_raw.columns:
                X_raw[col] = "unknown"

        X_num = X_raw[self.numeric_cols].apply(pd.to_numeric, errors="coerce")
        X_num = X_num.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        if fit:
            X_num_scaled = self.scaler.fit_transform(X_num)
            if self.categorical_cols:
                X_cat = self.encoder.fit_transform(X_raw[self.categorical_cols].astype(str))
                cat_names = list(self.encoder.get_feature_names_out(self.categorical_cols))
            else:
                X_cat = np.empty((len(X_raw), 0))
                cat_names = []
            self.all_feature_names = self.numeric_cols + cat_names
        else:
            X_num_scaled = self.scaler.transform(X_num)
            if self.categorical_cols:
                X_cat = self.encoder.transform(X_raw[self.categorical_cols].astype(str))
            else:
                X_cat = np.empty((len(X_raw), 0))

        X_full = np.hstack([X_num_scaled, X_cat])
        return pd.DataFrame(X_full, columns=self.all_feature_names, index=df.index)

    def fit_transform(self, train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        X_full = self._build_matrix(train_df, fit=True)
        y_multi = train_df["attack_category"]
        y_binary = train_df["binary_label"]

        selector = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        selector.fit(X_full, y_multi)

        importances = pd.Series(selector.feature_importances_, index=self.all_feature_names)
        k = min(self.top_k_features, len(importances))
        self.selected_features = list(importances.sort_values(ascending=False).head(k).index)

        return X_full[self.selected_features], y_multi, y_binary

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X_full = self._build_matrix(df, fit=False)
        return X_full[self.selected_features]

    def save(self, artifact_dir: str) -> None:
        os.makedirs(artifact_dir, exist_ok=True)
        joblib.dump(self, os.path.join(artifact_dir, "preprocessor.joblib"))
        with open(os.path.join(artifact_dir, "selected_features.json"), "w", encoding="utf-8") as f:
            json.dump(self.selected_features, f, indent=2)

    @staticmethod
    def load(artifact_dir: str) -> "TrafficPreprocessor":
        return joblib.load(os.path.join(artifact_dir, "preprocessor.joblib"))