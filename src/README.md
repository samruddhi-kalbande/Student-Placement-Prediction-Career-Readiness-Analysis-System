# Student Placement Prediction - Source Code

This directory contains all the Python modules for the placement prediction project.

## Modules

### 1. `data_generator.py`
- Generates synthetic student placement dataset
- Creates realistic correlations between features
- Produces 1000 student records with 11 features

**Usage:**
```python
from data_generator import PlacementDataGenerator

generator = PlacementDataGenerator(n_samples=1000, random_state=42)
df = generator.generate_dataset()
```

### 2. `preprocessing.py`
- Handles missing values
- Detects and handles outliers
- Scales features
- Encodes categorical variables
- Performs train-test split

**Usage:**
```python
from preprocessing import DataPreprocessor

preprocessor = DataPreprocessor()
X_train, X_test, y_train, y_test, _ = preprocessor.full_preprocessing_pipeline(df)
```

### 3. `model_training.py`
- Trains multiple ML models (Logistic Regression, Decision Tree, Random Forest, XGBoost)
- Evaluates models using multiple metrics
- Generates comparison visualizations
- Saves best model

**Usage:**
```python
from model_training import PlacementModelTrainer

trainer = PlacementModelTrainer(random_state=42)
comparison_df = trainer.train_and_evaluate_all(X_train, X_test, y_train, y_test)
trainer.save_best_model('../models/best_model.pkl')
```

### 4. `utils.py`
- Helper functions for visualization
- Reporting utilities
- Data analysis tools

**Usage:**
```python
from utils import plot_correlation_heatmap, generate_insights_report

plot_correlation_heatmap(df, save_path='../visualizations/correlation.png')
report = generate_insights_report(df)
```

## Running the Complete Pipeline

To run the entire pipeline from scratch:

```bash
# 1. Generate data
python data_generator.py

# 2. Preprocess data
python preprocessing.py

# 3. Train models
python model_training.py
```

Or use the Jupyter notebooks in the `notebooks/` directory for interactive execution.
