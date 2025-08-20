# DPOE: Serverless GPU for Secure ML Inference

This repository contains the implementation code for the paper "Demilitarized Public-Cloud Operations Environment (DPOE): Optimizing Serverless GPU for Secure ML Inference in Big Data as a Service" presented at IEEE BigData 2025.

## Overview

DPOE is a serverless GPU architecture that achieves 4.5× throughput improvement and 90% cost reduction compared to traditional distributed approaches while maintaining FIPS compliance and model interpretability.

## Requirements

- Python 3.8+
- CUDA-capable GPU (optional, will fall back to CPU)
- 8GB RAM minimum

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/dpoe-serverless-gpu.git
cd dpoe-serverless-gpu

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Data Preprocessing

```bash
python src/preprocess_data.py --input data/WA_Fn-UseC_-HR-Employee-Attrition.csv --output data/processed/
```

### 2. Model Training

```bash
python src/train_tabnet.py --data data/processed/ --output models/
```

### 3. Run Inference

```bash
python src/test_inference.py --model models/tabnet_hr_v1.pkl --data data/processed/test_batch.csv
```

### 4. Performance Benchmarking

```bash
python experiments/benchmark_throughput.py --batch-size 1000 --duration 60
```

## Project Structure

```
dpoe-serverless-gpu/
├── src/              # Core implementation
│   ├── train_tabnet.py         # TabNet model training
│   ├── test_inference.py       # Inference pipeline
│   └── preprocess_data.py      # Data preprocessing
├── experiments/      # Benchmark scripts
│   └── benchmark_throughput.py # Performance evaluation
├── data/            # Sample datasets
├── docs/            # Documentation
└── requirements.txt # Python dependencies
```

## Key Features

- **TabNet GPU Acceleration**: Leverages GPU for efficient neural network inference
- **Auto-scaling**: Dynamic resource allocation based on workload
- **FIPS Compliance**: Secure communication with mTLS and OAuth2/JWT
- **Model Interpretability**: Feature importance masks for explainable AI

## Performance

On NVIDIA T4 GPU:
- Throughput: 48,543 predictions/sec
- Latency: 1.2ms (p50), 5.7ms (p99)
- Cost: 90% reduction vs Spark clusters

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{zhang2025dpoe,
  title={Demilitarized Public-Cloud Operations Environment (DPOE): Optimizing Serverless GPU for Secure ML Inference in Big Data as a Service},
  author={Zhang, Guilin and Others},
  booktitle={2025 IEEE International Conference on Big Data},
  year={2025},
  organization={IEEE}
}
```

## License

MIT License

Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Contact

For questions or issues, please open an issue on GitHub.