#!/usr/bin/env python3

import os
import argparse
import json
import time
import logging
from pathlib import Path
from datetime import datetime
import concurrent.futures
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
import psutil
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ThroughputBenchmark:
    def __init__(self, model_path: str, scenario: str = 'single-node'):
        self.model_path = model_path
        self.scenario = scenario
        self.model = None
        self.device = None
        self.setup_model()
        
    def setup_model(self):
        logger.info(f"Setting up model for {self.scenario} scenario")
        
        # Set device based on availability
        if torch.backends.mps.is_available():
            self.device = torch.device('mps')
            logger.info("Using Metal Performance Shaders (MPS)")
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
            logger.info("Using CUDA GPU")
        else:
            self.device = torch.device('cpu')
            logger.info("Using CPU")
        
        # Load model
        self.model = TabNetClassifier()
        self.model.load_model(self.model_path)
    
    def generate_synthetic_batch(self, batch_size: int, num_features: int) -> np.ndarray:
        return np.random.randn(batch_size, num_features).astype(np.float32)
    
    def measure_single_node_gpu(self, data: np.ndarray, batch_size: int) -> Dict[str, Any]:
        num_batches = len(data) // batch_size
        if num_batches == 0:
            num_batches = 1
            batch_size = len(data)
        
        latencies = []
        throughputs = []
        cpu_usage = []
        memory_usage = []
        
        # Warmup
        warmup_data = data[:batch_size]
        _ = self.model.predict(warmup_data)
        
        # Benchmark
        start_time = time.time()
        
        for i in tqdm(range(num_batches), desc=f"Batch size {batch_size}"):
            batch_start = i * batch_size
            batch_end = min((i + 1) * batch_size, len(data))
            batch = data[batch_start:batch_end]
            
            # Measure system metrics before
            cpu_before = psutil.cpu_percent(interval=0.1)
            mem_before = psutil.virtual_memory().percent
            
            # Inference
            batch_start_time = time.time()
            _ = self.model.predict(batch)
            batch_end_time = time.time()
            
            # Measure system metrics after
            cpu_after = psutil.cpu_percent(interval=0.1)
            mem_after = psutil.virtual_memory().percent
            
            # Calculate metrics
            batch_latency = batch_end_time - batch_start_time
            batch_throughput = len(batch) / batch_latency
            
            latencies.append(batch_latency)
            throughputs.append(batch_throughput)
            cpu_usage.append(cpu_after - cpu_before)
            memory_usage.append(mem_after - mem_before)
        
        total_time = time.time() - start_time
        total_throughput = len(data) / total_time
        
        return {
            'scenario': 'single-node-gpu',
            'batch_size': batch_size,
            'num_batches': num_batches,
            'total_samples': len(data),
            'total_time': total_time,
            'overall_throughput': total_throughput,
            'latencies': {
                'mean': np.mean(latencies),
                'std': np.std(latencies),
                'min': np.min(latencies),
                'max': np.max(latencies),
                'p50': np.percentile(latencies, 50),
                'p95': np.percentile(latencies, 95),
                'p99': np.percentile(latencies, 99)
            },
            'throughputs': {
                'mean': np.mean(throughputs),
                'std': np.std(throughputs),
                'min': np.min(throughputs),
                'max': np.max(throughputs)
            },
            'resource_usage': {
                'cpu_delta_mean': np.mean(cpu_usage),
                'memory_delta_mean': np.mean(memory_usage)
            }
        }
    
    def simulate_spark_baseline(self, data: np.ndarray, batch_size: int, num_nodes: int = 4) -> Dict[str, Any]:
        logger.info(f"Simulating Spark baseline with {num_nodes} nodes")
        
        # Simulate Spark overhead
        spark_overhead = 0.1  # 100ms overhead per batch
        network_latency = 0.05  # 50ms network latency
        
        num_batches = len(data) // batch_size
        if num_batches == 0:
            num_batches = 1
            batch_size = len(data)
        
        # Simulate distributed processing
        batches_per_node = max(1, num_batches // num_nodes)
        
        # Add overhead for Spark job scheduling and data shuffling
        total_time = 0
        latencies = []
        
        for i in range(num_batches):
            # Base inference time (simulated as CPU inference)
            batch_latency = batch_size * 0.001  # 1ms per sample on CPU
            
            # Add Spark overhead
            batch_latency += spark_overhead
            
            # Add network latency for cross-node communication
            if batches_per_node > 0 and i % batches_per_node == 0 and i > 0:
                batch_latency += network_latency
            
            latencies.append(batch_latency)
            total_time += batch_latency
        
        total_throughput = len(data) / total_time
        
        return {
            'scenario': f'spark-{num_nodes}-nodes',
            'batch_size': batch_size,
            'num_nodes': num_nodes,
            'num_batches': num_batches,
            'total_samples': len(data),
            'total_time': total_time,
            'overall_throughput': total_throughput,
            'latencies': {
                'mean': np.mean(latencies),
                'std': np.std(latencies),
                'min': np.min(latencies),
                'max': np.max(latencies),
                'p50': np.percentile(latencies, 50),
                'p95': np.percentile(latencies, 95),
                'p99': np.percentile(latencies, 99)
            },
            'throughputs': {
                'mean': len(data) / total_time,
                'per_node': (len(data) / total_time) / num_nodes
            },
            'overhead': {
                'spark_overhead_per_batch': spark_overhead,
                'network_latency': network_latency,
                'total_overhead': spark_overhead * num_batches + network_latency * (num_nodes - 1)
            }
        }
    
    def calculate_cost_efficiency(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # Cost assumptions (per hour)
        gpu_cost_per_hour = 0.90  # T4 GPU
        cpu_cost_per_hour = 0.10  # per vCPU
        spark_node_cost = 0.40    # per node (4 vCPUs)
        
        for result in results:
            if result['scenario'] == 'single-node-gpu':
                # GPU cost
                runtime_hours = result['total_time'] / 3600
                result['cost'] = {
                    'runtime_hours': runtime_hours,
                    'cost_per_hour': gpu_cost_per_hour,
                    'total_cost': runtime_hours * gpu_cost_per_hour,
                    'cost_per_1k_samples': (runtime_hours * gpu_cost_per_hour) / (result['total_samples'] / 1000)
                }
            elif 'spark' in result['scenario']:
                # Spark cluster cost
                runtime_hours = result['total_time'] / 3600
                num_nodes = result['num_nodes']
                result['cost'] = {
                    'runtime_hours': runtime_hours,
                    'cost_per_hour': spark_node_cost * num_nodes,
                    'total_cost': runtime_hours * spark_node_cost * num_nodes,
                    'cost_per_1k_samples': (runtime_hours * spark_node_cost * num_nodes) / (result['total_samples'] / 1000)
                }
        
        return results
    
    def run_comparison_benchmark(self, batch_sizes: List[int], data_size: int, iterations: int) -> Dict[str, Any]:
        logger.info(f"Running comparison benchmark with data size: {data_size}")
        
        # Determine number of features from model
        num_features = 34  # HR dataset has 34 features after preprocessing
        
        all_results = []
        
        for batch_size in batch_sizes:
            logger.info(f"\nBenchmarking batch size: {batch_size}")
            
            iteration_results = []
            
            for i in range(iterations):
                # Generate synthetic data
                data = self.generate_synthetic_batch(data_size, num_features)
                
                # Single-node GPU benchmark
                if self.scenario in ['single-node', 'all']:
                    gpu_result = self.measure_single_node_gpu(data, batch_size)
                    gpu_result['iteration'] = i
                    iteration_results.append(gpu_result)
                
                # Spark baseline (simulated)
                if self.scenario in ['spark', 'all']:
                    for num_nodes in [2, 4, 8]:
                        spark_result = self.simulate_spark_baseline(data, batch_size, num_nodes)
                        spark_result['iteration'] = i
                        iteration_results.append(spark_result)
            
            all_results.extend(iteration_results)
        
        # Calculate cost efficiency
        all_results = self.calculate_cost_efficiency(all_results)
        
        # Aggregate results
        aggregated = self.aggregate_results(all_results)
        
        return {
            'benchmark_date': datetime.now().isoformat(),
            'data_size': data_size,
            'batch_sizes': batch_sizes,
            'iterations': iterations,
            'raw_results': all_results,
            'aggregated_results': aggregated
        }
    
    def aggregate_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Group by scenario and batch size
        aggregated = {}
        
        for result in results:
            key = f"{result['scenario']}_batch_{result['batch_size']}"
            
            if key not in aggregated:
                aggregated[key] = {
                    'scenario': result['scenario'],
                    'batch_size': result['batch_size'],
                    'throughputs': [],
                    'latencies': [],
                    'costs': []
                }
            
            aggregated[key]['throughputs'].append(result['overall_throughput'])
            aggregated[key]['latencies'].append(result['latencies']['mean'])
            if 'cost' in result:
                aggregated[key]['costs'].append(result['cost']['cost_per_1k_samples'])
        
        # Calculate statistics
        for key in aggregated:
            agg = aggregated[key]
            agg['throughput_mean'] = np.mean(agg['throughputs'])
            agg['throughput_std'] = np.std(agg['throughputs'])
            agg['latency_mean'] = np.mean(agg['latencies'])
            agg['latency_std'] = np.std(agg['latencies'])
            if agg['costs']:
                agg['cost_mean'] = np.mean(agg['costs'])
                agg['cost_std'] = np.std(agg['costs'])
        
        return aggregated
    
    def generate_plots(self, results: Dict[str, Any], output_dir: str):
        logger.info("Generating benchmark plots")
        
        # Create output directory
        plots_dir = Path(output_dir) / 'plots'
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Prepare data for plotting
        df_list = []
        for key, data in results['aggregated_results'].items():
            df_list.append({
                'Scenario': data['scenario'],
                'Batch Size': data['batch_size'],
                'Throughput': data['throughput_mean'],
                'Latency': data['latency_mean'],
                'Cost per 1K': data.get('cost_mean', 0)
            })
        
        df = pd.DataFrame(df_list)
        
        # Plot 1: Throughput comparison
        plt.figure(figsize=(12, 6))
        sns.barplot(data=df, x='Batch Size', y='Throughput', hue='Scenario')
        plt.title('Throughput Comparison: Single-Node GPU vs Spark Baseline')
        plt.ylabel('Throughput (samples/second)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(plots_dir / 'throughput_comparison.png', dpi=300)
        plt.close()
        
        # Plot 2: Latency comparison
        plt.figure(figsize=(12, 6))
        sns.barplot(data=df, x='Batch Size', y='Latency', hue='Scenario')
        plt.title('Latency Comparison: Single-Node GPU vs Spark Baseline')
        plt.ylabel('Mean Latency (seconds)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(plots_dir / 'latency_comparison.png', dpi=300)
        plt.close()
        
        # Plot 3: Cost efficiency
        if 'Cost per 1K' in df.columns and df['Cost per 1K'].sum() > 0:
            plt.figure(figsize=(12, 6))
            sns.barplot(data=df, x='Batch Size', y='Cost per 1K', hue='Scenario')
            plt.title('Cost Efficiency: Cost per 1000 Samples Processed')
            plt.ylabel('Cost (USD)')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.savefig(plots_dir / 'cost_efficiency.png', dpi=300)
            plt.close()
        
        logger.info(f"Plots saved to {plots_dir}")

def main():
    parser = argparse.ArgumentParser(description='Benchmark throughput for TabNet model')
    parser.add_argument('--model-path', type=str, default='models/tabnet_hr_v1.pkl',
                        help='Path to trained model')
    parser.add_argument('--scenario', type=str, default='all',
                        choices=['single-node', 'spark', 'all'],
                        help='Benchmark scenario to run')
    parser.add_argument('--batch-sizes', type=str, default='100,500,1000,5000',
                        help='Comma-separated list of batch sizes')
    parser.add_argument('--data-size', type=int, default=10000,
                        help='Total size of synthetic data to process')
    parser.add_argument('--iterations', type=int, default=5,
                        help='Number of iterations per configuration')
    parser.add_argument('--output-dir', type=str, default='results/',
                        help='Directory to save results')
    
    args = parser.parse_args()
    
    # Parse batch sizes
    batch_sizes = [int(x) for x in args.batch_sizes.split(',')]
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize benchmark
    benchmark = ThroughputBenchmark(args.model_path, args.scenario)
    
    # Run benchmarks
    results = benchmark.run_comparison_benchmark(
        batch_sizes=batch_sizes,
        data_size=args.data_size,
        iterations=args.iterations
    )
    
    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = output_dir / f'throughput_benchmark_{timestamp}.json'
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Results saved to {output_file}")
    
    # Generate plots
    benchmark.generate_plots(results, args.output_dir)
    
    # Print summary
    print("\n=== Throughput Benchmark Summary ===")
    for key, data in results['aggregated_results'].items():
        print(f"\n{data['scenario']} (Batch Size: {data['batch_size']})")
        print(f"  Throughput: {data['throughput_mean']:.2f} samples/s (±{data['throughput_std']:.2f})")
        print(f"  Latency: {data['latency_mean']:.4f}s (±{data['latency_std']:.4f})")
        if 'cost_mean' in data:
            print(f"  Cost per 1K samples: ${data['cost_mean']:.4f} (±${data['cost_std']:.4f})")

if __name__ == "__main__":
    main()