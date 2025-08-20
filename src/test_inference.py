#!/usr/bin/env python3

import os
import argparse
import json
import time
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
import psutil
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class InferenceBenchmark:
    def __init__(self, model_path, device='cpu'):
        self.model_path = model_path
        self.device = device
        self.model = None
        self.metadata = None
        self.load_model()
    
    def load_model(self):
        logger.info(f"Loading model from {self.model_path}")
        
        # Load model
        self.model = TabNetClassifier()
        self.model.load_model(self.model_path)
        
        # Load metadata if exists
        metadata_path = self.model_path.replace('.pkl', '_metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            logger.info(f"Model trained on: {self.metadata.get('training_date', 'Unknown')}")
    
    def get_system_metrics(self):
        return {
            'cpu_percent': psutil.cpu_percent(interval=0.1),
            'memory_percent': psutil.virtual_memory().percent,
            'memory_available_gb': psutil.virtual_memory().available / (1024**3)
        }
    
    def predict_batch(self, X_batch):
        start_time = time.time()
        
        # Get predictions
        predictions = self.model.predict(X_batch)
        probabilities = self.model.predict_proba(X_batch)
        
        # Get feature importance/attention masks
        explain_matrix = self.model.explain(X_batch)
        
        inference_time = time.time() - start_time
        
        return {
            'predictions': predictions,
            'probabilities': probabilities,
            'feature_masks': explain_matrix,
            'inference_time': inference_time,
            'batch_size': len(X_batch),
            'throughput': len(X_batch) / inference_time
        }
    
    def benchmark_inference(self, test_data, batch_sizes=[1, 10, 100, 500, 1000], num_iterations=10):
        logger.info(f"Starting inference benchmark with batch sizes: {batch_sizes}")
        
        results = {
            'model_path': self.model_path,
            'device': str(self.device),
            'test_samples': len(test_data),
            'benchmarks': []
        }
        
        for batch_size in batch_sizes:
            logger.info(f"\nTesting batch size: {batch_size}")
            
            batch_results = {
                'batch_size': batch_size,
                'iterations': num_iterations,
                'latencies': [],
                'throughputs': [],
                'system_metrics': []
            }
            
            # Warmup
            if len(test_data) >= batch_size:
                _ = self.predict_batch(test_data[:batch_size])
            
            # Run iterations
            for i in tqdm(range(num_iterations), desc=f"Batch {batch_size}"):
                # Sample random batch
                if len(test_data) >= batch_size:
                    idx = np.random.choice(len(test_data), batch_size, replace=False)
                    batch = test_data[idx]
                else:
                    batch = test_data
                
                # Get system metrics before inference
                sys_metrics_before = self.get_system_metrics()
                
                # Run inference
                inference_result = self.predict_batch(batch)
                
                # Get system metrics after inference
                sys_metrics_after = self.get_system_metrics()
                
                # Store results
                batch_results['latencies'].append(inference_result['inference_time'])
                batch_results['throughputs'].append(inference_result['throughput'])
                batch_results['system_metrics'].append({
                    'cpu_delta': sys_metrics_after['cpu_percent'] - sys_metrics_before['cpu_percent'],
                    'memory_delta': sys_metrics_after['memory_percent'] - sys_metrics_before['memory_percent']
                })
            
            # Calculate statistics
            batch_results['latency_stats'] = {
                'mean': np.mean(batch_results['latencies']),
                'std': np.std(batch_results['latencies']),
                'min': np.min(batch_results['latencies']),
                'max': np.max(batch_results['latencies']),
                'p50': np.percentile(batch_results['latencies'], 50),
                'p95': np.percentile(batch_results['latencies'], 95),
                'p99': np.percentile(batch_results['latencies'], 99)
            }
            
            batch_results['throughput_stats'] = {
                'mean': np.mean(batch_results['throughputs']),
                'std': np.std(batch_results['throughputs']),
                'min': np.min(batch_results['throughputs']),
                'max': np.max(batch_results['throughputs'])
            }
            
            logger.info(f"Batch {batch_size} - Avg Latency: {batch_results['latency_stats']['mean']:.4f}s, "
                       f"Avg Throughput: {batch_results['throughput_stats']['mean']:.2f} samples/s")
            
            results['benchmarks'].append(batch_results)
        
        return results
    
    def test_feature_stability(self, test_data, num_samples=100):
        logger.info(f"Testing feature mask stability on {num_samples} samples")
        
        # Select random samples
        idx = np.random.choice(len(test_data), min(num_samples, len(test_data)), replace=False)
        samples = test_data[idx]
        
        # Get feature masks for each sample
        feature_masks = []
        for i in tqdm(range(len(samples)), desc="Computing feature masks"):
            sample = samples[i:i+1]
            result = self.predict_batch(sample)
            feature_masks.append(result['feature_masks'][0])
        
        feature_masks = np.array(feature_masks)
        
        # Analyze stability
        stability_metrics = {
            'mean_importance': np.mean(feature_masks, axis=0).tolist(),
            'std_importance': np.std(feature_masks, axis=0).tolist(),
            'top_features': []
        }
        
        # Get top 10 most important features
        mean_importance = np.mean(feature_masks, axis=0)
        top_indices = np.argsort(mean_importance)[-10:][::-1]
        
        for idx in top_indices:
            stability_metrics['top_features'].append({
                'feature_index': int(idx),
                'mean_importance': float(mean_importance[idx]),
                'stability_score': float(1 - np.std(feature_masks[:, idx]) / (mean_importance[idx] + 1e-8))
            })
        
        return stability_metrics

def main():
    parser = argparse.ArgumentParser(description='Test TabNet model inference')
    parser.add_argument('--model-path', type=str, default='models/tabnet_hr_v1.pkl',
                        help='Path to trained model')
    parser.add_argument('--test-data', type=str, default='data/processed/test_batch.csv',
                        help='Path to test data CSV')
    parser.add_argument('--output-dir', type=str, default='results/',
                        help='Directory to save benchmark results')
    parser.add_argument('--batch-sizes', type=str, default='1,10,100,500,1000',
                        help='Comma-separated list of batch sizes to test')
    parser.add_argument('--num-iterations', type=int, default=10,
                        help='Number of iterations per batch size')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda', 'mps'],
                        help='Device to run inference on')
    
    args = parser.parse_args()
    
    # Parse batch sizes
    batch_sizes = [int(x) for x in args.batch_sizes.split(',')]
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load test data
    logger.info(f"Loading test data from {args.test_data}")
    df = pd.read_csv(args.test_data)
    X_test = df.iloc[:, :-1].values
    y_test = df.iloc[:, -1].values
    logger.info(f"Loaded {len(X_test)} test samples")
    
    # Initialize benchmark
    benchmark = InferenceBenchmark(args.model_path, args.device)
    
    # Run inference benchmark
    inference_results = benchmark.benchmark_inference(
        X_test, 
        batch_sizes=batch_sizes,
        num_iterations=args.num_iterations
    )
    
    # Test feature stability
    stability_results = benchmark.test_feature_stability(X_test)
    
    # Combine results
    results = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'inference_benchmarks': inference_results,
        'feature_stability': stability_results
    }
    
    # Save results
    output_file = output_dir / f"inference_benchmark_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Results saved to {output_file}")
    
    # Print summary
    print("\n=== Inference Benchmark Summary ===")
    for bench in inference_results['benchmarks']:
        print(f"\nBatch Size: {bench['batch_size']}")
        print(f"  Mean Latency: {bench['latency_stats']['mean']:.4f}s (±{bench['latency_stats']['std']:.4f})")
        print(f"  P95 Latency: {bench['latency_stats']['p95']:.4f}s")
        print(f"  Mean Throughput: {bench['throughput_stats']['mean']:.2f} samples/s")
    
    print("\n=== Top 5 Most Important Features ===")
    for i, feature in enumerate(stability_results['top_features'][:5]):
        print(f"{i+1}. Feature {feature['feature_index']}: "
              f"Importance={feature['mean_importance']:.4f}, "
              f"Stability={feature['stability_score']:.4f}")

if __name__ == "__main__":
    main()
