# RDM-Based Agreement Analysis

This repository contains code for analyzing subject-verb agreement in language models using Representational Dissimilarity Matrices (RDMs) and the BLiMP benchmark.

## Overview

The project investigates whether the geometry of hidden representations in language models can predict their subject-verb agreement performance. We use Pythia language models and extract representations from different layer depths (25%, 50%, 75%, and full/last layer) to test how well RDM geometry predicts agreement accuracy.

## Research Question

**Can the geometry of hidden representations predict model capability?**

We test this by:
1. Computing subject-verb agreement accuracy on BLiMP examples
2. Computing Representation Dissimilarity Matrices (RDMs) using sentence representations
3. Using the flattened upper triangle of the RDM as features
4. Predicting agreement accuracy using regression

## Main Scripts

### Core RDM Accuracy Prediction

- **`rdm_accuracy_prediction.py`** - Main experiment using last layer representations
- **`rdm_accuracy_prediction_middle_layer.py`** - Experiment using 50% (middle) layer depth
- **`rdm_accuracy_prediction_25pct_layer.py`** - Experiment using 25% layer depth
- **`rdm_accuracy_prediction_75pct_layer.py`** - Experiment using 75% layer depth

These scripts:
- Sample N=200 BLiMP examples (same seed for all experiments)
- Compute agreement accuracy for each (model, checkpoint) pair
- Extract sentence representations from specified layer depth
- Build RDMs and flatten to feature vectors
- Train Ridge regression to predict accuracy from RDM features

### Analysis Scripts

- **`analyze_rdm_dataset.py`** - Comprehensive analysis of RDM datasets with multiple regression models (Ridge, Lasso, ElasticNet, RandomForest)
- **`compare_layer_depths.py`** - Comparison visualization across all layer depths (25%, 50%, 75%, Full) using Ridge(alpha=10.0)

### RDM Analysis

- **`rdm_analysis.py`** - Compute and compare RDMs between models
- **`rdm_behavior_analysis.py`** - Compare Representation RDMs with Behavior RDMs
- **`rdm_agreement_analysis.py`** - Compare Representation RDMs with Agreement Structure RDMs

### Probe Training

- **`train_probe.py`** - Train logistic regression probes to predict correctness from representations
- **`train_probe_per_checkpoint.py`** - Train separate probes for each (model, checkpoint) combination
- **`train_margin_probe.py`** - Train regression probes to predict agreement margin from representations

### Data Processing

- **`dataset_blimp.py`** - Load and process BLiMP datasets, extract prefixes
- **`testmodel.py`** - Test model outputs and compute BLiMP accuracy
- **`build_probe_dataset.py`** - Aggregate BLiMP results into probe training dataset
- **`load_results.py`** - Utility to load and inspect saved results
- **`check_rdm_progress.py`** - Check progress of RDM dataset generation

### Utilities

- **`model_utils.py`** - Utility functions for loading Pythia models and tokenizers

## Requirements

```
torch
transformers
datasets
numpy
pandas
scikit-learn
scipy
matplotlib
seaborn
tqdm
huggingface_hub
```

## Usage

### Running RDM Accuracy Prediction

```bash
# Last layer (full depth)
python rdm_accuracy_prediction.py

# Middle layer (50% depth)
python rdm_accuracy_prediction_middle_layer.py

# 25% layer depth
python rdm_accuracy_prediction_25pct_layer.py

# 75% layer depth
python rdm_accuracy_prediction_75pct_layer.py
```

### Analyzing Results

```bash
# Analyze a specific layer depth dataset
python analyze_rdm_dataset.py

# Compare all layer depths
python compare_layer_depths.py
```

### Running RDM Analysis

```bash
python rdm_analysis.py
python rdm_behavior_analysis.py
python rdm_agreement_analysis.py
```

## Dataset

The experiments use the BLiMP benchmark from HuggingFace, specifically these subject-verb agreement subsets:
- `regular_plural_subject_verb_agreement_1`
- `regular_plural_subject_verb_agreement_2`
- `distractor_agreement_relative_clause`
- `distractor_agreement_relational_noun`

## Models

Experiments use Pythia language models:
- EleutherAI/pythia-14m
- EleutherAI/pythia-31m
- EleutherAI/pythia-70m
- EleutherAI/pythia-160m
- EleutherAI/pythia-410m

All available checkpoints are processed for each model.

## Output Files

Generated files (excluded from git via .gitignore):
- `rdm_dataset*.pkl` - RDM feature datasets
- `blimp_results_*.pkl` - BLiMP evaluation results
- `*.png` - Generated plots and visualizations
- `*.csv` - Results tables
- `*.npy` - RDM matrices

## License

[Add your license here]

## Author

Raghav Jain - https://github.com/raghav10j
