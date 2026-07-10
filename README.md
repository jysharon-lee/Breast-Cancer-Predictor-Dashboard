# Breast Cancer Clinical Intelligence Platform

An interactive machine learning dashboard for predicting breast cancer survival outcomes using the METABRIC clinical dataset. Built with Python, Streamlit, and SHAP for explainable AI.

## Project Overview
This platform predicts 5-year survival probabilities and overall survival durations for breast cancer patients. It uses clinical data features such as tumor size, tumor grade, patient age, and hormone receptor status (ER/PR/HER2) to generate its predictions. 

Crucially, the dashboard integrates **SHAP (SHapley Additive exPlanations)** to ensure that every prediction is fully interpretable, allowing medical professionals to understand exactly which clinical factors drove the model's decision.

## Features
* **Machine Learning Pipeline**: End-to-end tabular modeling (XGBoost/MLP) for classification (5-year survival) and regression (survival months).
* **Interpretability (SHAP)**: Waterfall plots that visually explain the reasoning behind individual patient predictions.
* **Epidemiological Analytics**: Global incidence and prevalence maps leveraging WHO/GLOBOCAN 2022 data.
* **Interactive UI**: A sleek, user-friendly Streamlit dashboard for real-time risk assessment.

## Getting Started

### 1. Prerequisites
Install the required Python packages:
```bash
pip install -r requirements.txt
```

### 2. Dataset Setup
This project uses the publicly available METABRIC dataset.
1. Download the METABRIC clinical dataset from [Kaggle](https://www.kaggle.com/).
2. Place the downloaded `.csv` file into the `data/raw/` directory.

### 3. Running the Dashboard
```bash
streamlit run dashboard/app.py
```

## Repository Structure
* `data/`: Raw datasets, processed data, and global epidemiological JSONs.
* `src/`: Core Python modules for data preprocessing, model training, and evaluation.
* `dashboard/`: Streamlit application files, components, and UI styling.
* `scripts/`: Entry-point scripts for training and data generation.
* `configs/`: YAML configuration files defining hyperparameters and paths.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
