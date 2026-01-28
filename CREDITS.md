# Credits & Attribution

## University & Course Information

This project is developed as part of academic coursework at:

**[University of Luxembourg](https://www.uni.lu/)**
- Location: Luxembourg
- Faculty: Interdisciplinary Centre for Security, Reliability and Trust (LCRT)
- Website: https://www.uni.lu/

**Program:** Erasmus Mundus Joint Master's in Cybersecurity (CYBERUS)
- Track: Software Security
- Duration: 2 years (4 semesters)
- Quality Label: Erasmus Mundus Excellence Label

---

## Course Information

**Course Name:** AI and Cybersecurity  
**Semester:** 3rd Semester, Academic Year 2025-2026  
**Course Code:** AI Security  
**Focus Area:** Security metrics, adversarial attacks, privacy, and interpretability in AI systems

---

## Professor & Instructor

**[Prof. Maxime Cordy](https://www.uni.lu/snt-en/people/maxime-cordy/)**

- **Position:** Professor and Researcher
- **Affiliation:** University of Luxembourg, Interdisciplinary Centre for Security, Reliability and Trust
- **Research Interests:** 
  - Software testing and verification
  - Machine learning security
  - AI system robustness
  - Formal methods
- **LinkedIn:** https://www.linkedin.com/in/maxime-cordy-7a523569/
- **University Profile:** https://www.uni.lu/snt-en/people/maxime-cordy/

---

## Research Group

**[SerVal Research Group](https://www.uni.lu/snt-en/research-groups/SerVal/)**

This project builds upon the `a4s-eval` framework developed by the SerVal team. The framework provides:
- Modular metric evaluation architecture
- Data shape and dataset abstractions
- Model evaluation interfaces
- Metric registry system

**SerVal Research Group Website:** https://www.uni.lu/snt-en/research-groups/SerVal/

---

## Original Framework

### a4s-eval Framework
- **Full Name:** AI Security Evaluation Framework
- **Purpose:** Modular evaluation of security metrics for AI systems
- **Repository:** Not included in this public repository (University IP)
- **License:** All rights reserved by University of Luxembourg
- **Usage:** This project implements custom metrics using the framework's interfaces

**Framework Features Used:**
- `Dataset` and `DataShape` abstractions
- `Measure` and metric registry system
- Model evaluation interfaces
- Feature type definitions

---

## Project Author

**Farhad Anwari**
- **Role:** Master's Student, CYBERUS Program
- **GitHub:** https://github.com/farhadanwari
- **LinkedIn:** https://www.linkedin.com/in/farhadanwari/

---

## Implementation Contributions

### My Work (Farhad Anwari)

This repository contains the following original implementations and analyses:

#### Milestone 1: Accuracy Metric
- ✅ Designed and implemented accuracy metric function
- ✅ Framework integration with proper type hints
- ✅ Batch processing capability
- ✅ Result aggregation and visualization
- ✅ Test suite development

**File:** `src/metrics/accuracy_metric.py`

#### Milestone 2: Data Drift Detection
- ✅ Implemented K-S test for numerical feature drift
- ✅ Implemented Jensen-Shannon distance for categorical drift
- ✅ Robust NaN/missing value handling
- ✅ Comprehensive test suite (7 test cases)
- ✅ Documentation and usage examples

**Files:** 
- `src/metrics/drift_metric.py` (implementation)
- `tests/test_drift_metric.py` (tests)
- `tests/test_ks_drift.py` (statistical validation)

#### Milestone 3: Production Experiments & Analysis
- ✅ Designed comprehensive experiment notebook
- ✅ Baseline validation (control group testing)
- ✅ Numerical drift injection experiments
- ✅ Categorical drift injection experiments
- ✅ Sensitivity analysis (8 perturbation levels)
- ✅ Statistical significance testing
- ✅ Performance correlation analysis
- ✅ Automated visualization suite
- ✅ Results aggregation and reporting

**File:** `notebooks/milestone3_experiments.ipynb`

#### Utility Scripts & Tools
- ✅ Developed `plot_results.py` for result visualization
- ✅ Created `download_large_files.py` for dataset management
- ✅ Implemented `convert_notebooks.py` - Jupyter to Markdown converter

**Files:**
- `src/utils/plot_results.py`
- `src/utils/download_large_files.py`
- `scripts/convert_notebooks.py`

---

## Acknowledgments

### Framework Developers
- The `a4s-eval` framework provided the architectural foundation for this work
- Framework documentation guided metric design and integration patterns

### Course Instructor
- Prof. Maxime Cordy for course design and guidance
- Course materials and lectures on AI security, adversarial attacks, and metrics

### Resources & References
- Scipy documentation for K-S test and statistical methods
- Pandas and NumPy communities for data manipulation
- ONNX Runtime for model inference
- PyTorch ecosystem for tensor operations

---

## License Notice

### University of Luxembourg IP
```
The original a4s-eval framework and any University-provided code is:
© University of Luxembourg, 2025
All Rights Reserved

Reproduction, distribution, or use outside the Erasmus Mundus CYBERUS program
requires explicit written permission from the University of Luxembourg.

Research Group: SerVal (https://www.uni.lu/snt-en/research-groups/SerVal/)
```

### My Work (CC-BY-SA 4.0)
```
All original implementations in this repository are:
© Farhad Anwari, 2025-2026

Licensed under Creative Commons Attribution-ShareAlike 4.0 International
You are free to:
  - Share: Copy and redistribute the material
  - Adapt: Remix, transform, and build upon the material

Under the following terms:
  - Attribution: Give appropriate credit to Farhad Anwari
  - ShareAlike: If you remix or transform, distribute under CC-BY-SA 4.0

See LICENSE file for full terms.
```

---

## Contact Information

### For Questions About
- **Course Content & Lectures:** Contact Prof. Maxime Cordy (prof contact on University website)
- **University Enrollment:** Visit https://www.uni.lu/
- **Research & Publications:** Visit SerVal group at https://www.uni.lu/snt-en/research-groups/SerVal/
- **My Implementation:** Open an issue on GitHub (https://github.com/farhadanwari)

---

## References

### Key Publications
- Cordy, M., et al. (Work on software testing and ML robustness)
- References to statistical test documentation used in implementations

### Frameworks & Libraries
- ONNX Runtime (Microsoft)
- PyTorch (Meta)
- SciPy (NumPy/SciPy community)
- Pandas (PyData community)

---

<div align="center">

**University of Luxembourg | CYBERUS Master Program | 2025-2026**

*All credits and attributions maintained with respect to institutional IP and academic integrity*

</div>
