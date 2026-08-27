# Dataset Doctor

### ML-Aware Dataset Quality, Readiness & Exploratory Analysis Engine

Dataset Doctor is a data-quality analysis platform designed to help users understand whether a tabular dataset is suitable for downstream analytics and machine learning.

Instead of treating dataset quality as a single black-box prediction, Dataset Doctor combines:

- Direct statistical evidence computed from the uploaded dataset
- 32 engineered dataset-level features
- Random Forest-based quality scoring
- Multi-output Random Forest issue classification
- Task-aware analysis
- Exploratory data analysis
- Data-quality recommendations
- Downstream ML impact evaluation

The system is designed to distinguish between what is directly measured from the dataset and what is inferred by trained machine-learning models.

---

## Problem

Poor-quality datasets can negatively affect exploratory analysis and downstream machine-learning workflows.

Common problems include:

- Missing values
- Duplicate records
- Numerical outliers
- Categorical inconsistencies
- Class imbalance
- Poor feature distributions
- Unsuitable dataset structure for a selected ML task

Traditional workflows often require users to manually inspect these problems before beginning model development.

Dataset Doctor provides a structured first-pass assessment of a dataset before downstream modelling.

---

## What Dataset Doctor Does

The system accepts a tabular dataset and performs a structured analysis pipeline.

```text
Dataset Upload
      ↓
Dataset Loading
      ↓
Dataset Profiling
      ↓
32 Feature Extraction
      ↓
 ┌───────────────┬────────────────┐
 │               │                │
 ▼               ▼                ▼
Statistical     Quality        Issue
Evidence        Model          Classifier
 │               │                │
 │               ▼                ▼
 │          Quality Score     Issue Signals
 │
 └───────────────┬────────────────
                 ▼
          Task-Aware Analysis
                 ↓
          Recommendations
                 ↓
              Results