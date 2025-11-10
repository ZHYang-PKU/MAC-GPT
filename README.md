# LLM-Based User Scheduling: Pre-training and Fine-tuning Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-FF6F00?logo=tensorflow)](https://tensorflow.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch)](https://pytorch.org)

A novel framework that leverages Large Language Models (LLMs) for intelligent user scheduling, featuring comprehensive pre-training and fine-tuning capabilities. This project demonstrates the powerful application of transformer architectures in complex decision-making systems.

## 🌟 Overview

This repository presents a groundbreaking approach to user scheduling using pre-trained transformer models. At its core, we adapt the GPT-2 architecture to learn sophisticated scheduling policies through a two-stage training process:

- **Pre-training**: Foundation model learns general scheduling patterns from large-scale synthetic data
- **Fine-tuning**: Specialized adaptation to specific environments or new data distributions

While initially applied to wireless communication MAC layer scheduling (allocating time-frequency resources based on channel conditions and queue lengths), the framework is designed to be extensible to various resource allocation problems.

## 🚀 Key Features

### Model Architecture
- **Transformer Backbone**: Built upon GPT-2 architecture with customized adaptations
- **Multi-modal Input Processing**: Handles heterogeneous data types (channel information, queue states, resource constraints)

### Training Pipeline
- **Complete Data Generation**: Synthetic dataset creation with configurable parameters
- **Pre-training Framework**: Large-scale unsupervised learning on generated data
- **Fine-tuning Capabilities**: Easy adaptation to new scenarios and constraints

### Applications
- **Wireless User Scheduling**: Time-frequency resource block allocation
- **Resource Management**: Generic framework for multi-user resource allocation
- **Cross-domain Adaptation**: Transfer learning between different scheduling domains

## 📋 Requirements

```bash
# Core dependencies
torch>=2.0.0
transformers>=4.30.0
numpy>=1.21.0

# Optional dependencies for visualization
matplotlib>=3.5.0
seaborn>=0.11.0
```

## 🛠 Installation

```bash
# Clone the repository
git clone https://github.com/ZHYang-PKU/MAC-GPT.git
cd MAC-GPT

# Install dependencies
pip install -r requirements.txt

# For development installation
pip install -e .
```

## 🏗 Project Structure

```text
MAC-GPT/
├── dataset.py           # Synthetic data generation
├── model.py             # Model architectures
├── train.py             # Training pipelines
├── finetune_lora.py     # Fine-tuning pipelines
└── inference.py         # Evaluation
```

## 🤝 Contributing

We welcome contributions from the community! Please feel free to:

  Report bugs and issues

  Suggest new features and enhancements

  Submit pull requests

  Share your experiences and use cases
