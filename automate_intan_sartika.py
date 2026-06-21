"""
automate_intan_sartika.py
=========================
Script otomatisasi preprocessing dataset E-Commerce Customer Churn.
Mengembalikan data train dan test yang siap dilatih.

Penggunaan:
    python automate_intan_sartika.py

Output:
    preprocessing/ecommerce_preprocessing/train.csv
    preprocessing/ecommerce_preprocessing/test.csv
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# ─────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────
RAW_FILE     = "../E_Commerce_Dataset_raw.xlsx"
SHEET_NAME   = "E Comm"
OUTPUT_DIR   = "ecommerce_preprocessing"
TARGET_COL   = "Churn"
DROP_COLS    = ["CustomerID"]
TEST_SIZE    = 0.2
RANDOM_STATE = 42

NUM_MISSING_COLS = [
    "Tenure", "WarehouseToHome", "HourSpendOnApp",
    "OrderAmountHikeFromlastYear", "CouponUsed",
    "OrderCount", "DaySinceLastOrder"
]

CAT_COLS = [
    "PreferredLoginDevice", "PreferredPaymentMode",
    "Gender", "PreferedOrderCat", "MaritalStatus"
]

INCONSISTENT_MAP = {
    "PreferredLoginDevice":  {"Phone": "Mobile Phone"},
    "PreferredPaymentMode":  {"COD": "Cash on Delivery"},
    "PreferedOrderCat":      {"Mobile": "Mobile Phone"},
}


# ─────────────────────────────────────────────
# FUNGSI PREPROCESSING
# ─────────────────────────────────────────────

def load_data(filepath: str, sheet_name: str) -> pd.DataFrame:
    """Membaca dataset dari file Excel."""
    print(f"[1/6] Loading data dari '{filepath}' (sheet: '{sheet_name}')...")
    df = pd.read_excel(filepath, sheet_name=sheet_name)
    print(f"      Shape awal: {df.shape}")
    return df


def drop_unused_columns(df: pd.DataFrame, drop_cols: list) -> pd.DataFrame:
    """Menghapus kolom yang tidak diperlukan."""
    print(f"[2/6] Drop kolom tidak relevan: {drop_cols}")
    df = df.drop(columns=drop_cols, errors='ignore')
    print(f"      Shape setelah drop: {df.shape}")
    return df


def fix_inconsistent_values(df: pd.DataFrame, inconsistent_map: dict) -> pd.DataFrame:
    """Memperbaiki inconsistent values pada kolom kategorikal."""
    print("[3/6] Memperbaiki inconsistent values...")
    for col, mapping in inconsistent_map.items():
        if col in df.columns:
            df[col] = df[col].replace(mapping)
            print(f"      {col}: {list(mapping.keys())} → {list(mapping.values())}")
    return df


def impute_missing_values(df: pd.DataFrame, num_cols: list) -> pd.DataFrame:
    """Imputasi missing values pada kolom numerik menggunakan median."""
    print("[4/6] Imputasi missing values dengan median...")
    before = df[num_cols].isnull().sum().sum()
    imputer = SimpleImputer(strategy='median')
    df[num_cols] = imputer.fit_transform(df[num_cols])
    after = df[num_cols].isnull().sum().sum()
    print(f"      Missing values: {before} → {after}")
    return df


def encode_categorical(df: pd.DataFrame, cat_cols: list) -> pd.DataFrame:
    """Label encoding untuk kolom kategorikal."""
    print("[5/6] Label Encoding kolom kategorikal...")
    le = LabelEncoder()
    for col in cat_cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))
    print(f"      Kolom yang di-encode: {cat_cols}")
    return df


def scale_and_split(
    df: pd.DataFrame,
    target_col: str,
    test_size: float,
    random_state: int
):
    """
    StandardScaler + Train-Test Split.

    Returns
    -------
    X_train, X_test, y_train, y_test : pd.DataFrame / pd.Series
    """
    print("[6/6] Scaling & Train-Test Split...")
    X = df.drop(columns=[target_col])
    y = df[target_col]

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=X.columns
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print(f"      X_train: {X_train.shape} | X_test: {X_test.shape}")
    print(f"      Churn train: {y_train.value_counts().to_dict()}")
    print(f"      Churn test : {y_test.value_counts().to_dict()}")
    return X_train, X_test, y_train, y_test


def save_results(
    X_train, X_test, y_train, y_test,
    output_dir: str,
    target_col: str
) -> None:
    """Menyimpan hasil preprocessing ke CSV."""
    os.makedirs(output_dir, exist_ok=True)

    train_df = X_train.copy()
    train_df[target_col] = y_train.values
    test_df = X_test.copy()
    test_df[target_col] = y_test.values

    train_path = os.path.join(output_dir, "train.csv")
    test_path  = os.path.join(output_dir, "test.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"\n✅ Preprocessing selesai!")
    print(f"   → {train_path}  ({train_df.shape[0]} baris)")
    print(f"   → {test_path}   ({test_df.shape[0]} baris)")


# ─────────────────────────────────────────────
# PIPELINE UTAMA
# ─────────────────────────────────────────────

def run_preprocessing(
    raw_file: str       = RAW_FILE,
    sheet_name: str     = SHEET_NAME,
    output_dir: str     = OUTPUT_DIR,
    target_col: str     = TARGET_COL,
    drop_cols: list     = None,
    num_missing_cols: list = None,
    cat_cols: list      = None,
    inconsistent_map: dict = None,
    test_size: float    = TEST_SIZE,
    random_state: int   = RANDOM_STATE,
):
    """
    Pipeline preprocessing lengkap.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    if drop_cols       is None: drop_cols       = DROP_COLS
    if num_missing_cols is None: num_missing_cols = NUM_MISSING_COLS
    if cat_cols        is None: cat_cols        = CAT_COLS
    if inconsistent_map is None: inconsistent_map = INCONSISTENT_MAP

    print("=" * 50)
    print("  PREPROCESSING: E-Commerce Customer Churn")
    print("=" * 50)

    df = load_data(raw_file, sheet_name)
    df = drop_unused_columns(df, drop_cols)
    df = fix_inconsistent_values(df, inconsistent_map)
    df = impute_missing_values(df, num_missing_cols)
    df = encode_categorical(df, cat_cols)
    X_train, X_test, y_train, y_test = scale_and_split(
        df, target_col, test_size, random_state
    )
    save_results(X_train, X_test, y_train, y_test, output_dir, target_col)

    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = run_preprocessing()
