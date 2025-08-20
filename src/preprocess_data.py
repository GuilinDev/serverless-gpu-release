#!/usr/bin/env python3

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
from pathlib import Path
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def preprocess_hr_analytics(input_path: str, output_dir: str):
    logger.info(f"Processing HR Analytics dataset from {input_path}")
    
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} records with {df.shape[1]} features")
    
    # Handle categorical variables
    categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
    label_encoders = {}
    
    for col in categorical_columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    # Save label encoders
    joblib.dump(label_encoders, os.path.join(output_dir, 'hr_label_encoders.pkl'))
    
    # Extract target variable
    target = 'Attrition'
    X = df.drop(columns=[target])
    y = df[target]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale numerical features
    scaler = StandardScaler()
    numerical_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[numerical_columns] = scaler.fit_transform(X_train[numerical_columns])
    X_test_scaled[numerical_columns] = scaler.transform(X_test[numerical_columns])
    
    # Save scaler
    joblib.dump(scaler, os.path.join(output_dir, 'hr_scaler.pkl'))
    
    # Save processed data
    train_df = pd.concat([X_train_scaled, y_train], axis=1)
    test_df = pd.concat([X_test_scaled, y_test], axis=1)
    
    train_df.to_csv(os.path.join(output_dir, 'hr_analytics_train.csv'), index=False)
    test_df.to_csv(os.path.join(output_dir, 'hr_analytics_test.csv'), index=False)
    
    # Create a sample batch for testing
    test_batch = test_df.head(100)
    test_batch.to_csv(os.path.join(output_dir, 'test_batch.csv'), index=False)
    
    logger.info(f"HR Analytics preprocessing complete. Train: {len(train_df)}, Test: {len(test_df)}")
    
    return {
        'train_samples': len(train_df),
        'test_samples': len(test_df),
        'features': X.shape[1],
        'class_distribution': y.value_counts().to_dict()
    }

def preprocess_adult_income(input_path: str, output_dir: str):
    logger.info(f"Processing Adult Income dataset from {input_path}")
    
    # Read CSV - it already has headers
    df = pd.read_csv(input_path, skipinitialspace=True)
    
    # Rename columns to match expected names
    df = df.rename(columns={
        'educational-num': 'education_num',
        'marital-status': 'marital_status',
        'native-country': 'native_country',
        'capital-gain': 'capital_gain',
        'capital-loss': 'capital_loss',
        'hours-per-week': 'hours_per_week',
        'gender': 'sex'  # if gender is used instead of sex
    })
    logger.info(f"Loaded {len(df)} records")
    
    # Handle missing values
    df = df.replace('?', np.nan)
    df = df.dropna()
    
    # Process target variable
    df['income'] = (df['income'].str.strip() == '>50K').astype(int)
    
    # Handle categorical variables
    categorical_columns = ['workclass', 'education', 'marital_status', 
                          'occupation', 'relationship', 'race', 'sex', 'native_country']
    
    label_encoders = {}
    for col in categorical_columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    # Save label encoders
    joblib.dump(label_encoders, os.path.join(output_dir, 'adult_label_encoders.pkl'))
    
    # Extract features and target
    X = df.drop(columns=['income'])
    y = df['income']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    joblib.dump(scaler, os.path.join(output_dir, 'adult_scaler.pkl'))
    
    # Convert back to DataFrame
    X_train_df = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)
    
    # Save processed data
    train_df = pd.concat([X_train_df, y_train], axis=1)
    test_df = pd.concat([X_test_df, y_test], axis=1)
    
    train_df.to_csv(os.path.join(output_dir, 'adult_income_train.csv'), index=False)
    test_df.to_csv(os.path.join(output_dir, 'adult_income_test.csv'), index=False)
    
    logger.info(f"Adult Income preprocessing complete. Train: {len(train_df)}, Test: {len(test_df)}")
    
    return {
        'train_samples': len(train_df),
        'test_samples': len(test_df),
        'features': X.shape[1],
        'class_distribution': y.value_counts().to_dict()
    }

def preprocess_bls_employment(input_path: str, output_dir: str):
    logger.info(f"Processing BLS Employment dataset from {input_path}")
    
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} records")
    
    # This dataset might need different preprocessing based on its structure
    # For now, we'll save it as-is for time series analysis
    df.to_csv(os.path.join(output_dir, 'bls_employment_processed.csv'), index=False)
    
    logger.info("BLS Employment data saved for time series analysis")
    
    return {
        'total_records': len(df),
        'columns': df.columns.tolist()
    }

def main():
    # Define paths
    base_dir = Path(__file__).parent.parent
    raw_dir = base_dir / 'data' / 'raw'
    processed_dir = base_dir / 'data' / 'processed'
    
    # Create output directory
    processed_dir.mkdir(exist_ok=True)
    
    # Process each dataset
    results = {}
    
    # 1. HR Analytics
    hr_path = raw_dir / 'WA_Fn-UseC_-HR-Employee-Attrition.csv'
    if hr_path.exists():
        results['hr_analytics'] = preprocess_hr_analytics(
            str(hr_path), 
            str(processed_dir)
        )
    else:
        logger.warning(f"HR Analytics dataset not found at {hr_path}")
    
    # 2. Adult Income
    adult_path = raw_dir / 'uci_adult_income.csv'
    if adult_path.exists():
        results['adult_income'] = preprocess_adult_income(
            str(adult_path),
            str(processed_dir)
        )
    else:
        logger.warning(f"Adult Income dataset not found at {adult_path}")
    
    # 3. BLS Employment
    bls_path = raw_dir / 'bls_monthly_employment.csv'
    if bls_path.exists():
        results['bls_employment'] = preprocess_bls_employment(
            str(bls_path),
            str(processed_dir)
        )
    else:
        logger.warning(f"BLS Employment dataset not found at {bls_path}")
    
    # Save preprocessing metadata
    metadata = {
        'preprocessing_date': datetime.now().isoformat(),
        'datasets': results
    }
    
    import json
    with open(processed_dir / 'preprocessing_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info("All preprocessing complete!")
    logger.info(f"Results: {json.dumps(results, indent=2)}")

if __name__ == "__main__":
    main()
