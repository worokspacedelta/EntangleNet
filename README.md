# EntangleNet
### A Hybrid Quantum-Classical Approach to Anomaly Detection in Critical Infrastructure

<p align="center">
  <strong>Exploring the intersection of Quantum Machine Learning and Classical Machine Learning for intelligent anomaly detection.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Language-Python-blue" />
  <img src="https://img.shields.io/badge/Quantum%20Framework-PennyLane-purple" />
  <img src="https://img.shields.io/badge/ML-XGBoost-orange" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
  <img src="https://img.shields.io/badge/Status-Prototype-yellow" />
</p>

---

## Overview

**EntangleNet** is a research-oriented prototype exploring a hybrid Quantum-Classical Machine Learning (QML) approach to anomaly detection in critical infrastructure systems.

Modern infrastructure environments generate large volumes of operational data. Detecting unusual patterns, deviations and potentially abnormal behaviour within these datasets is an important challenge across domains such as industrial control systems, smart grids, network infrastructure and other critical environments.

EntangleNet investigates the potential of combining quantum machine learning techniques with classical machine learning algorithms to explore alternative approaches to anomaly detection.

The current implementation focuses on a PennyLane-based quantum-classical integration with XGBoost, supported by synthetic data generation and experimental result export.

## Problem Statement

Traditional infrastructure monitoring systems rely on classical statistical and machine learning techniques to identify anomalous patterns.

However, complex and high-dimensional datasets can present challenges involving:

- Complex feature relationships.
- Nonlinear data patterns.
- Unusual operational behaviour.
- Large-scale feature interactions.
- Identification of subtle deviations from normal behaviour.

EntangleNet explores whether quantum-inspired and quantum circuit-based feature processing can contribute useful representations to classical anomaly detection workflows.

## Project Objectives

- Explore hybrid quantum-classical machine learning architectures.
- Investigate quantum feature representations using PennyLane.
- Integrate quantum machine learning components with classical ML.
- Experiment with synthetic infrastructure-related datasets.
- Evaluate anomaly detection behaviour through experimental outputs.
- Establish a foundation for future real-world dataset experimentation.

## Current Architecture

The current prototype uses a hybrid quantum-classical approach involving PennyLane and XGBoost.

**Current implementation workflow:**

1. Synthetic data generation.
2. Data preparation and preprocessing.
3. Quantum component execution using PennyLane.
4. Integration with the classical XGBoost model.
5. Anomaly detection and result generation.
6. Export of experimental results in CSV format.

> Note: The exact data flow and fusion mechanism should be documented according to the implemented code.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PennyLane | Quantum machine learning and quantum circuit operations |
| XGBoost | Classical machine learning component |
| NumPy | Numerical computation |
| Pandas | Data processing and CSV generation |
| Scikit-learn | Data preparation and evaluation utilities, where implemented |

## Current Features

- Synthetic dataset generation.
- Quantum-classical model execution.
- Integration of PennyLane and XGBoost.
- Experimental anomaly detection workflow.
- Runtime execution and result generation.
- CSV export for further analysis.

## Project Structure

The current implementation is maintained as a single Python script. The repository is planned to evolve into a modular structure as development progresses.

See the project documentation for the proposed architecture.

## Installation and Execution

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd EntangleNet
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the prototype

```bash
python main.py
```

The program generates synthetic data, executes the current model workflow and exports experimental results as a CSV file.

*Update the execution command if your actual entry-point filename differs.*

## Experimental Outputs

EntangleNet currently generates CSV-based experimental outputs.

These outputs can be used to:

- Inspect generated predictions.
- Analyse detected anomalies.
- Compare experimental results.
- Perform further evaluation and visualization.

Generated results are experimental and should not be interpreted as validated real-world infrastructure detection performance.

## Future Development

The project is intended to evolve through the following development directions:

- Modular software architecture.
- Support for real-world infrastructure datasets.
- Comparative evaluation against classical ML baselines.
- Additional anomaly detection algorithms.
- More extensive performance evaluation.
- Experimental QCNN architecture.
- Visualization and monitoring dashboard.
- API-based model access.
- Improved reproducibility and testing.

**Proposed architecture:** A Quantum Convolutional Neural Network (QCNN) is being explored as a future architectural direction. It is not part of the currently implemented model.

## Limitations

- Current experiments use synthetic data.
- Real-world infrastructure validation has not yet been established.
- The current implementation is a prototype.
- Quantum-classical performance advantages have not yet been demonstrated.
- Results depend on the generated dataset, preprocessing and model configuration.

## Project Status

EntangleNet is currently under active development as an experimental prototype.

The present focus is on establishing the hybrid model workflow, improving modularity, evaluating performance and building a reproducible experimental pipeline.

## Contributors

Developed as a collaborative technical project at **Sri Sairam Engineering College**.

- Nivedith R
- Buvan R
- Jai Darshan V S

**Project Guide:** Mrs. Juno Bella Gracia S V

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <strong>EntangleNet — Exploring the future of hybrid quantum-classical anomaly detection.</strong>
</p>
