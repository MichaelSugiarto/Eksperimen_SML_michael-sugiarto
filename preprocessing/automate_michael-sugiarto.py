"""
automate_michael-sugiarto.py
Penggunaan:
    python automate_michael-sugiarto.py
    python automate_michael-sugiarto.py --input path/ke/raw.csv --output path/output/folder
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import argparse
import os
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def load_data(filepath):
    logger.info(f"Memuat dataset dari: {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Dataset dimuat. Shape: {df.shape}")
    return df


def drop_unnecessary_columns(df):
    df = df.drop(columns=['customerID'])
    logger.info(f"Drop customerID selesai. Shape: {df.shape}")
    return df


def handle_missing_values(df):
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    n = df['TotalCharges'].isnull().sum()
    logger.info(f"Missing di TotalCharges: {n}")
    median_val = df['TotalCharges'].median()
    df['TotalCharges'] = df['TotalCharges'].fillna(median_val)
    logger.info(f"Missing diisi dengan median: {median_val:.2f}")
    return df


def encode_binary_features(df):
    binary_map  = {'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0}
    binary_cols = ['gender', 'Partner', 'Dependents',
                   'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        df[col] = df[col].map(binary_map)
    logger.info(f"Encoding biner selesai: {binary_cols}")
    return df


def encode_multiclass_features(df):
    multi_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity',
                  'OnlineBackup', 'DeviceProtection', 'TechSupport',
                  'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod']
    shape_before = df.shape
    df = pd.get_dummies(df, columns=multi_cols, drop_first=True)
    bool_cols = df.select_dtypes(include='bool').columns.tolist()
    df[bool_cols] = df[bool_cols].astype(int)
    logger.info(f"One-Hot Encoding selesai: {shape_before} → {df.shape}")
    return df


def scale_numerical_features(df):
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    scaler   = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])
    logger.info(f"Standarisasi selesai: {num_cols}")
    return df


def split_and_save(df, output_dir):
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info(f"Split: Train={len(X_train):,} | Test={len(X_test):,}")

    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, 'data_preprocessed.csv'), index=False)
    X_train.to_csv(os.path.join(output_dir, 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join(output_dir, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(output_dir, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(output_dir, 'y_test.csv'), index=False)
    logger.info(f"Semua file disimpan di: {output_dir}")


def preprocess(input_path, output_dir):
    logger.info("=" * 50)
    logger.info("MULAI PIPELINE PREPROCESSING")
    logger.info("=" * 50)
    df = load_data(input_path)
    df = drop_unnecessary_columns(df)
    df = handle_missing_values(df)
    df = encode_binary_features(df)
    df = encode_multiclass_features(df)
    df = scale_numerical_features(df)
    split_and_save(df, output_dir)
    logger.info(f"SELESAI. Shape akhir: {df.shape}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',
        type=str,
        default='../WA_Fn-UseC_-Telco-Customer-Churn_raw.csv')
    parser.add_argument('--output',
        type=str,
        default='WA_Fn-UseC_-Telco-Customer-Churn_preprocessing')
    args = parser.parse_args()
    preprocess(args.input, args.output)