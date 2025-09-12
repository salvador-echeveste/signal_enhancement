# EMG Signal Enhancement via Multi-Objective Bayesian Optimization

A MATLAB implementation of an automated EMG denoising framework that combines Hankel matrix decomposition, Bayesian-regularized Koopman regression, and multi-objective optimization to enhance electromyography signal quality while preserving clinically important features.

## Overview

This repository implements the methodology described in our paper "EMG Signal Enhancement via Multi-Objective Optimization of Hankel-Based Bayesian Learning" (Echeveste et al., 2025). The framework addresses the critical trade-off between noise suppression and signal fidelity in EMG processing through:

- **Hankel-based signal decomposition** using time-delay embeddings and truncated SVD
- **Bayesian regularized linear regression** for predictive dynamics modeling  
- **Multi-objective Bayesian optimization (MOBO)** to automatically tune hyperparameters
- **Windowed Makima median smoothing** for final signal refinement

## Key Features

- ✅ **108.7% improvement** in Squared Geometric Mean (SGM) metric
- ✅ **11.4% gain** in normalized joint fidelity
- ✅ **Decoupled optimization** - achieves near-zero correlation (r ≈ 0) between SNR and fidelity
- ✅ **Automated parameter tuning** - no manual threshold selection required
- ✅ **Interpretable framework** - each processing stage has clear physical meaning

## Repository Structure

<pre>
EMG-Enhancement-MOBO/
├── matlab/
│   ├── main_processing.m              # Main processing pipeline
│   ├── processNoisySignal.m           # Core Hankel-Bayesian processing
│   ├── processStandardSignal.m        # Baseline comparison method
│   ├── bayesOptSmoothing.m            # Optimized smoothing stage
│   ├── havokReconstructionPipeline.m  # HAVOK reconstruction
│   ├── computeSNR_windowed.m          # SNR calculation
│   └── computeFidelity.m              # SSIM-based fidelity metric
├── python/
│   └── emg_enhancement_demo.py        # Python implementation example
├── data/
│   └── README.md                      # Instructions for obtaining dataset
├── results/
│   └── Metrics/                       # Generated metrics will appear here
├── docs/
│   └── paper.pdf                      # Full methodology paper
├── sample_data/
│   └── synthetic_example.mat          # Small synthetic test data
├── LICENSE
└── README.md
</pre>

## Requirements

### MATLAB
- MATLAB R2021a or later
- Optimization Toolbox
- Statistics and Machine Learning Toolbox

### Python (for demo)
- Python 3.8+
- NumPy
- SciPy
- scikit-optimize
- Matplotlib

## Quick Start

### MATLAB Usage
```matlab
% Load and process EMG data
clc; clear; close all;

% Set parameters
fs = 2000;  % Sampling frequency
base_folder = 'Processed_Data';

% Process all subjects and activities
subjects = 1:10;
activities = {'normal_walk_1', 'squats_1'};

% Run main processing pipeline
% (See main_processing.m for full implementation)

### Data Citation

When using this dataset, please cite the original work:
```bibtex
@article{scherpereel2023human,
  title={A human lower-limb biomechanics and wearable sensors dataset during cyclic and non-cyclic activities},
  author={Scherpereel, K. and Molinaro, D. and Inan, O. and Shepherd, M. and Young, A.},
  journal={Scientific Data},
  volume={10},
  number={1},
  pages={924},
  year={2023},
  publisher={Nature Publishing Group},
  doi={10.1038/s41597-023-02840-6}
}

This README provides a clear overview of your project while maintaining technical accuracy. It highlights the key innovations, provides usage examples, and includes all the important metrics from your paper. The structure makes it easy for potential users to understand what the code does and how to use it.

Would you like me to also create a simple Python demo script that implements a basic version of your Hankel-based processing to include in the `python/` folder?
