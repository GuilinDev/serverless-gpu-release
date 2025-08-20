#!/usr/bin/env python3

import os
import argparse
import json
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import joblib
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def set_device(gpu_device='mps'):
    if gpu_device == 'mps' and torch.backends.mps.is_available():
        device = torch.device('mps')
        logger.info("Using Metal Performance Shaders (MPS) on Mac M2")
    elif gpu_device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        logger.info("Using CPU")
    return device

def load_data(data_path):
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    
    # Assume last column is target
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    
    logger.info(f"Data shape: X={X.shape}, y={y.shape}")
    logger.info(f"Class distribution: {np.bincount(y.astype(int))}")
    
    return X, y

def create_tabnet_model(input_dim, output_dim, device, seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # TabNet hyperparameters
    tabnet_params = {
        'n_d': 8,
        'n_a': 8,
        'n_steps': 3,
        'gamma': 1.3,
        'cat_idxs': [],
        'cat_dims': [],
        'cat_emb_dim': 1,
        'n_independent': 2,
        'n_shared': 2,
        'epsilon': 1e-15,
        'momentum': 0.02,
        'lambda_sparse': 1e-3,
        'seed': seed,
        'device_name': str(device),
        'verbose': 1
    }
    
    model = TabNetClassifier(**tabnet_params)
    
    return model, tabnet_params

def train_model(model, X_train, y_train, X_val, y_val, max_epochs=100, patience=15, batch_size=256):
    logger.info(f"Starting training for max {max_epochs} epochs")
    
    # Train the model
    model.fit(
        X_train=X_train,
        y_train=y_train,
        eval_set=[(X_val, y_val)],
        eval_name=['val'],
        eval_metric=['auc'],
        max_epochs=max_epochs,
        patience=patience,
        batch_size=batch_size,
        virtual_batch_size=128,
        num_workers=0,
        drop_last=False
    )
    
    return model

def evaluate_model(model, X_test, y_test):
    logger.info("Evaluating model...")
    
    # Get predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    # Handle binary and multi-class cases
    if y_proba.shape[1] == 2:
        auc = roc_auc_score(y_test, y_proba[:, 1])
    else:
        auc = roc_auc_score(y_test, y_proba, multi_class='ovr')
    
    # Get feature importances
    feature_importances = model.feature_importances_
    
    metrics = {
        'accuracy': float(accuracy),
        'auc': float(auc),
        'classification_report': classification_report(y_test, y_pred, output_dict=True),
        'feature_importances': feature_importances.tolist()
    }
    
    logger.info(f"Test Accuracy: {accuracy:.4f}")
    logger.info(f"Test AUC: {auc:.4f}")
    
    return metrics

def save_model(model, output_path, metrics, hyperparams):
    logger.info(f"Saving model to {output_path}")
    
    # Create output directory
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the model
    model.save_model(str(output_path))
    
    # Save metadata
    metadata = {
        'training_date': datetime.now().isoformat(),
        'model_type': 'TabNetClassifier',
        'hyperparameters': hyperparams,
        'metrics': metrics,
        'pytorch_version': torch.__version__,
        'device': str(next(model.network.parameters()).device)
    }
    
    metadata_path = output_path.replace('.pkl', '_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Model and metadata saved successfully")

def main():
    parser = argparse.ArgumentParser(description='Train TabNet model for employee turnover prediction')
    parser.add_argument('--data-path', type=str, default='data/processed/hr_analytics_train.csv',
                        help='Path to training data CSV')
    parser.add_argument('--test-data-path', type=str, default='data/processed/hr_analytics_test.csv',
                        help='Path to test data CSV')
    parser.add_argument('--output-path', type=str, default='models/tabnet_hr_v1.pkl',
                        help='Path to save trained model')
    parser.add_argument('--gpu-device', type=str, default='mps',
                        choices=['mps', 'cuda', 'cpu'],
                        help='GPU device to use (mps for Mac M2, cuda for NVIDIA, cpu for CPU)')
    parser.add_argument('--max-epochs', type=int, default=100,
                        help='Maximum number of training epochs')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='Training batch size')
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience')
    parser.add_argument('--val-split', type=float, default=0.2,
                        help='Validation split ratio')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set device
    device = set_device(args.gpu_device)
    
    # Load training data
    X_train_full, y_train_full = load_data(args.data_path)
    
    # Split into train and validation
    val_size = int(len(X_train_full) * args.val_split)
    indices = np.random.permutation(len(X_train_full))
    
    train_idx = indices[val_size:]
    val_idx = indices[:val_size]
    
    X_train = X_train_full[train_idx]
    y_train = y_train_full[train_idx]
    X_val = X_train_full[val_idx]
    y_val = y_train_full[val_idx]
    
    logger.info(f"Train size: {len(X_train)}, Validation size: {len(X_val)}")
    
    # Create model
    input_dim = X_train.shape[1]
    output_dim = len(np.unique(y_train))
    model, hyperparams = create_tabnet_model(input_dim, output_dim, device, args.seed)
    
    # Train model
    model = train_model(
        model, X_train, y_train, X_val, y_val,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size
    )
    
    # Load test data and evaluate
    X_test, y_test = load_data(args.test_data_path)
    metrics = evaluate_model(model, X_test, y_test)
    
    # Save model
    save_model(model, args.output_path, metrics, hyperparams)
    
    logger.info("Training complete!")

if __name__ == "__main__":
    main()
