# Quick Start Guide

## 🚀 Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Notebooks

```bash
python generate_notebooks.py
```

### 3. Run the Project

#### Option A: Using Jupyter Notebooks (Recommended)

```bash
jupyter notebook
```

Then run notebooks in order:
1. `notebooks/01_data_generation.ipynb`
2. `notebooks/02_eda.ipynb`
3. `notebooks/03_preprocessing.ipynb`
4. `notebooks/04_modeling.ipynb`

#### Option B: Using Python Scripts

```bash
# Generate data
cd src
python data_generator.py

# Preprocess data
python preprocessing.py

# Train models
python model_training.py
```

## 📁 Project Structure

```
├── data/
│   ├── raw/              # Original dataset
│   └── processed/        # Preprocessed data
├── notebooks/            # Jupyter notebooks (4 notebooks)
├── src/                  # Python modules
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── model_training.py
│   └── utils.py
├── models/               # Saved models
├── visualizations/       # Generated plots
├── requirements.txt      # Dependencies
└── README.md            # Full documentation
```

## 🎯 What This Project Does

1. **Generates** realistic student placement dataset
2. **Analyzes** factors affecting placement
3. **Trains** multiple ML models (Logistic Regression, Decision Tree, Random Forest, XGBoost)
4. **Evaluates** models using accuracy, precision, recall, F1-score, ROC-AUC
5. **Provides** actionable recommendations for students

## 📊 Expected Results

- **Accuracy**: 85-90%
- **F1-Score**: ~86%
- **ROC-AUC**: ~0.92

## 💡 Key Features

- ✅ End-to-end ML pipeline
- ✅ Professional documentation
- ✅ Comprehensive visualizations
- ✅ Recruiter-ready portfolio project
- ✅ Real-world problem solving

## 📧 Questions?

Check the main README.md for detailed documentation.
