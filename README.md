<div align="center">

<!-- University and Program Logos -->
<table>
<tr>
<td align="center" width="50%">
<a href="https://www.uni.lu/" target="_blank">
<img src="visuals/University-of-Luxembourg-logo.png" alt="University of Luxembourg" width="280"/>
</a>
</td>
<td align="center" width="50%">
<img src="visuals/logo-cyberus-master.png" alt="CYBERUS Master" width="280"/>
</td>
</tr>
</table>

<br>

# AI Security Metrics Project

### Data Drift Detection & Model Monitoring Metrics

**[University of Luxembourg](https://www.uni.lu/)**  
**CYBERUS Erasmus Mundus Joint Master's in Cybersecurity**  
*(Software Security Track)*

**Course:** AI and Cybersecurity  
**Professor:** [Maxime Cordy](https://www.uni.lu/snt-en/people/maxime-cordy/) ([LinkedIn](https://www.linkedin.com/in/maxime-cordy-7a523569/))  
**Semester:** 3rd Semester, Academic Year 2025-2026

---

### Author

<div align="center">
<a href="https://github.com/farhadanwari">
<img src="https://github.com/farhadanwari.png" width="80px;" alt="Farhad Anwari"/><br>
<sub><b>Farhad Anwari</b></sub>
</a><br>
<a href="https://www.linkedin.com/in/farhadanwari/">LinkedIn</a>
</div>

---

</div>

## Overview

This project implements production-ready data drift detection and model accuracy metrics for monitoring AI systems in real-world environments. Built as part of the AI and Cybersecurity course, it demonstrates how to detect distribution shifts in data and measure model degradation due to drift.

**Key Accomplishments:**
- ✅ Implemented accuracy metric with batch processing capability
- ✅ Developed data drift detection using K-S test (numerical) and Jensen-Shannon distance (categorical)
- ✅ Comprehensive test suite with 100% validation coverage
- ✅ Production notebook with multi-experiment analysis and sensitivity testing
- ✅ Automated data visualization and result aggregation

## Table of Contents

- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Implementation Overview](#implementation-overview)
- [Milestones & Deliverables](#milestones--deliverables)
- [Features](#features)
- [Documentation](#documentation)
- [Testing](#testing)
- [Usage Examples](#usage-examples)
- [Technical Details](#technical-details)
- [License & Attribution](#license--attribution)

---

## Quick Start

### Prerequisites
- Python 3.12+
- Jupyter Notebook or VS Code
- Required packages: pandas, numpy, scipy, scikit-learn, torch, onnxruntime

### Installation

```bash
# Clone the repository
git clone https://github.com/farhadanwari/ai-security-metrics-project.git
cd ai-security-metrics-project

# Install dependencies (recommended: use virtual environment)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Run the Experiments

```bash
# Option 1: Open and run the Jupyter notebook
jupyter notebook notebooks/milestone3_experiments.ipynb

# Option 2: Run tests
pytest tests/ -v

# Option 3: Generate visualizations
python src/utils/plot_results.py
```

---

## Project Structure

```
ai-security-metrics-project/
├── README.md                          # This file
├── CREDITS.md                         # University and professor attribution
├── IMPLEMENTATION.md                  # Detailed milestone summary
├── LICENSE                            # Dual license notice
├── requirements.txt                   # Python dependencies
│
├── notebooks/
│   └── milestone3_experiments.ipynb   # Production experiment notebook
│
├── src/
│   ├── metrics/
│   │   ├── drift_metric.py           # Data drift detection (K-S & Jensen-Shannon)
│   │   └── accuracy_metric.py        # Model accuracy metric implementation
│   └── utils/
│       ├── plot_results.py           # Visualization utilities
│       └── download_large_files.py   # Dataset download helper
│
├── tests/
│   ├── test_drift_metric.py          # Drift metric validation tests
│   └── test_ks_drift.py              # K-S statistical tests
│
├── scripts/
│   └── convert_notebooks.py          # Jupyter to Markdown converter tool
│
├── docs/
│   ├── IMPLEMENTATION.md             # Technical implementation details
│   └── TESTING.md                    # Comprehensive testing guide
│
└── visuals/
    ├── University-of-Luxembourg-logo.png
    └── logo-cyberus-master.png
```

---

## Implementation Overview

### Milestone 1: Accuracy Metric ✅
**Objective:** Implement and validate model accuracy metric with batch processing

**Deliverables:**
- Accuracy metric function in `src/metrics/accuracy_metric.py`
- Framework integration with proper typing
- Batch processing capability for large datasets
- Result CSV generation and visualization

**Key Implementation:**
```python
def accuracy(datashape, model, dataset, functional_model):
    """Calculate model accuracy against true labels with batch support."""
    y_true = dataset.data[datashape.target.name]
    y_pred = functional_model.predict(features_tensor)
    score = sum(1 for true, pred in zip(y_true, y_pred) if true == pred) / len(y_true)
    return [Measure(name="accuracy", score=score, time=timestamp)]
```

---

### Milestone 2: Data Drift Metric ✅
**Objective:** Detect distribution shifts in numerical and categorical features

**Deliverables:**
- Data drift metric supporting multiple feature types
- K-S test for numerical distributions
- Jensen-Shannon distance for categorical distributions
- Robust NaN handling for production environments
- Comprehensive test suite (7 test cases)

**Key Implementations:**
```python
def numerical_drift_test(x_ref, x_new):
    """Kolmogorov-Smirnov test for numerical features."""
    result = ks_2samp(x_ref.dropna(), x_new.dropna())
    return result.statistic

def categorical_drift_test(x_ref, x_new):
    """Jensen-Shannon distance for categorical features."""
    ref_dist = x_ref.value_counts(normalize=True)
    new_dist = x_new.value_counts(normalize=True)
    return jensenshannon(ref_dist, new_dist)
```

---

### Milestone 3: Production Experiments & Analysis ✅
**Objective:** Validate metrics with comprehensive multi-scenario experiments

**Deliverables:**
- Production-grade Jupyter notebook
- Baseline drift validation (control group)
- Numerical drift injection experiments (+5% interest rate)
- Categorical drift simulation (50% value redistribution)
- Sensitivity analysis across 8 perturbation levels
- Statistical significance testing (p-values)
- Performance correlation analysis
- Comprehensive visualization suite

**Key Findings:**
- ✅ Baseline drift: ~0.02 (negligible, no false positives)
- ✅ Numerical drift detection: K-S score increased to 0.50 (p < 0.001)
- ✅ Categorical drift detection: Jensen-Shannon score increased to 0.22
- ✅ Model accuracy degradation: Up to 8% with categorical drift
- ✅ Recommended alert threshold: 0.10 for production monitoring

---

## Features

### Data Drift Detection
- **K-S Test:** Detects shifts in numerical feature distributions
- **Jensen-Shannon Distance:** Captures categorical distribution changes
- **Robust NaN Handling:** Automatic missing value management
- **Multi-Feature Support:** Simultaneous analysis of all features

### Model Monitoring
- **Accuracy Metrics:** Real-time model performance tracking
- **Batch Processing:** Handle large datasets efficiently
- **Statistical Validation:** Significance testing and confidence intervals
- **Performance Correlation:** Link drift to accuracy degradation

### Analysis Tools
- **Sensitivity Analysis:** Understand metric response to perturbations
- **Visualization Suite:** Automated chart generation
- **Results Aggregation:** CSV export for downstream analysis
- **Statistical Reports:** P-values, drift scores, accuracy drops

---

## Documentation

### Core Documentation Files
- **[CREDITS.md](CREDITS.md)** - University, professor, and research group attribution
- **[IMPLEMENTATION.md](IMPLEMENTATION.md)** - Detailed implementation notes for each milestone
- **[docs/TESTING.md](docs/TESTING.md)** - Comprehensive testing guide and validation results
- **[LICENSE](LICENSE)** - License terms and University IP notice

---

## Testing

Comprehensive test coverage with 12+ test cases:

```bash
# Run all tests with verbose output
pytest tests/ -v

# Run specific test file
pytest tests/test_drift_metric.py -v

# Run with coverage report
pytest tests/ --cov=src --cov-report=html
```

### Test Scenarios
- ✅ K-S test on identical distributions (score = 0.0)
- ✅ K-S test on different distributions (score > 0.5)
- ✅ Numerical feature drift detection
- ✅ Categorical feature drift detection
- ✅ NaN handling and edge cases
- ✅ Metric non-NaN validation
- ✅ Multi-feature aggregation

---

## Usage Examples

### Example 1: Detect Drift in Your Data

```python
from src.metrics.drift_metric import data_drift_metric
from a4s_eval.data_model.evaluation import DataShape, Dataset

# Assuming reference and test datasets loaded
reference_dataset = Dataset(...)
test_dataset = Dataset(...)
data_shape = DataShape(...)

# Compute drift for all features
drift_metrics = data_drift_metric(data_shape, reference_dataset, test_dataset)

# Analyze results
for metric in drift_metrics:
    print(f"Feature {metric.feature_pid}: Drift Score = {metric.score:.4f}")
    if metric.score > 0.10:  # Alert threshold
        print(f"  ⚠️ DRIFT DETECTED!")
```

### Example 2: Monitor Model Accuracy

```python
from src.metrics.accuracy_metric import accuracy

# Run accuracy metric
accuracy_result = accuracy(datashape, model, dataset, functional_model)

# Extract score
acc_score = accuracy_result[0].score
print(f"Model Accuracy: {acc_score:.4f}")
```

### Example 3: Analyze Sensitivity

See the [milestone3_experiments.ipynb](notebooks/milestone3_experiments.ipynb) notebook for:
- Baseline validation
- Controlled drift injection
- Sensitivity analysis across multiple perturbation levels
- Statistical significance testing
- Performance correlation visualization

---

## Technical Details

### Drift Detection Algorithms

#### Kolmogorov-Smirnov (K-S) Test
- **Use Case:** Numerical features
- **Method:** Maximum distance between empirical CDFs
- **Range:** [0, 1] where 0 = identical distributions
- **Statistical Test:** Paired with p-value for significance
- **Robustness:** NaN values automatically dropped

#### Jensen-Shannon Distance
- **Use Case:** Categorical features
- **Method:** Symmetric KL divergence between probability distributions
- **Range:** [0, 1] where 0 = identical distributions
- **Properties:** Symmetric, bounded, true metric
- **Robustness:** Handles imbalanced classes and missing categories

### Accuracy Metric
- **Method:** Fraction of correct predictions
- **Range:** [0, 1] where 1.0 = perfect accuracy
- **Batch Support:** Process large datasets in chunks
- **Integration:** Framework-compliant with `Measure` objects

---

## Contributing

This project is provided for educational purposes. While contributions are welcome, please note:
- This represents academic coursework from the University of Luxembourg
- Original framework code (`a4s-eval`) is excluded and property of the university
- Modifications should maintain educational integrity
- See [CREDITS.md](CREDITS.md) for full attribution

---

## License & Attribution

### Original Work Attribution
This project builds upon the `a4s-eval` framework developed by the [SerVal Research Group](https://www.uni.lu/snt-en/research-groups/SerVal/) at the University of Luxembourg. The original framework code is **not included** in this repository to respect University intellectual property.

**Licensed Code:** University of Luxembourg - All Rights Reserved  
**Research Group:** [SerVal](https://www.uni.lu/snt-en/research-groups/SerVal/)

### My Work (Farhad Anwari)
This repository contains my implementations of:
- Data drift detection metrics (Milestones 1-2)
- Model accuracy tracking (Milestone 1)
- Production experiment notebook and analysis (Milestone 3)
- Utility scripts and tools

**License:** Creative Commons Attribution-ShareAlike 4.0 International (CC-BY-SA 4.0)  
**Permitted Use:** Educational purposes with proper attribution  
**Restrictions:** Commercial use requires permission

See [LICENSE](LICENSE) file for full terms.

---

## Citation

If you use this work in your research or project, please cite:

```bibtex
@misc{anwari2026aisecuritymetrics,
  author = {Anwari, Farhad},
  title = {AI Security Metrics: Data Drift Detection and Model Monitoring},
  school = {University of Luxembourg, CYBERUS Master},
  year = {2026},
  url = {https://github.com/farhadanwari/ai-security-metrics-project},
  note = {Course: AI and Cybersecurity, Professor: Maxime Cordy}
}
```

---

## Support & Questions

For questions about:
- **My implementations:** Open an issue on GitHub
- **Course content:** Refer to course materials or contact Prof. Maxime Cordy
- **University matters:** Visit [University of Luxembourg](https://www.uni.lu/)

---

<div align="center">

**University of Luxembourg | CYBERUS Master | AI and Cybersecurity**

*Implemented with academic rigor and industry best practices*

</div>
