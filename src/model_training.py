"""
Model Training and Evaluation Module
====================================
This module contains functions for training and evaluating multiple ML models.

Models:
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Author: [Your Name]
Date: January 2026
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, Any
import joblib
import warnings
warnings.filterwarnings('ignore')


class PlacementModelTrainer:
    """
    Train and evaluate multiple classification models for placement prediction.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize model trainer.
        
        Parameters:
        -----------
        random_state : int
            Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
    def initialize_models(self) -> Dict:
        """
        Initialize all models with optimal hyperparameters.
        
        Returns:
        --------
        Dict : Dictionary of initialized models
        """
        models = {
            'Logistic Regression': LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                solver='liblinear'
            ),
            'Decision Tree': DecisionTreeClassifier(
                random_state=self.random_state,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5
            ),
            'Random Forest': RandomForestClassifier(
                random_state=self.random_state,
                n_estimators=100,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=4,
                n_jobs=-1
            ),
            'XGBoost': xgb.XGBClassifier(
                random_state=self.random_state,
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric='logloss'
            )
        }
        
        self.models = models
        return models
    
    def train_model(self, model, X_train, y_train, model_name: str):
        """
        Train a single model.
        
        Parameters:
        -----------
        model : sklearn/xgboost model
            Model to train
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training target
        model_name : str
            Name of the model
        """
        print(f"\nTraining {model_name}...")
        model.fit(X_train, y_train)
        print(f"  ✓ {model_name} training complete!")
        
    def evaluate_model(self, model, X_test, y_test, model_name: str) -> Dict:
        """
        Evaluate model performance on test set.
        
        Parameters:
        -----------
        model : trained model
            Model to evaluate
        X_test : pd.DataFrame
            Test features
        y_test : pd.Series
            Test target
        model_name : str
            Name of the model
            
        Returns:
        --------
        Dict : Dictionary containing all evaluation metrics
        """
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'Model': model_name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_pred_proba),
            'Confusion Matrix': confusion_matrix(y_test, y_pred),
            'Predictions': y_pred,
            'Probabilities': y_pred_proba
        }
        
        return metrics
    
    def train_and_evaluate_all(self, X_train, X_test, y_train, y_test) -> pd.DataFrame:
        """
        Train and evaluate all models.
        
        Parameters:
        -----------
        X_train, X_test : pd.DataFrame
            Training and test features
        y_train, y_test : pd.Series
            Training and test targets
            
        Returns:
        --------
        pd.DataFrame : Comparison table of all models
        """
        print("="*60)
        print("TRAINING AND EVALUATING ALL MODELS")
        print("="*60)
        
        # Initialize models
        self.initialize_models()
        
        # Train and evaluate each model
        for model_name, model in self.models.items():
            # Train
            self.train_model(model, X_train, y_train, model_name)
            
            # Evaluate
            metrics = self.evaluate_model(model, X_test, y_test, model_name)
            self.results[model_name] = metrics
            
            # Print results
            print(f"\n{model_name} Results:")
            print(f"  • Accuracy:  {metrics['Accuracy']:.4f}")
            print(f"  • Precision: {metrics['Precision']:.4f}")
            print(f"  • Recall:    {metrics['Recall']:.4f}")
            print(f"  • F1-Score:  {metrics['F1-Score']:.4f}")
            print(f"  • ROC-AUC:   {metrics['ROC-AUC']:.4f}")
        
        # Create comparison table
        comparison_df = pd.DataFrame([
            {
                'Model': name,
                'Accuracy': metrics['Accuracy'],
                'Precision': metrics['Precision'],
                'Recall': metrics['Recall'],
                'F1-Score': metrics['F1-Score'],
                'ROC-AUC': metrics['ROC-AUC']
            }
            for name, metrics in self.results.items()
        ])
        
        # Sort by F1-Score
        comparison_df = comparison_df.sort_values('F1-Score', ascending=False)
        
        # Identify best model
        self.best_model_name = comparison_df.iloc[0]['Model']
        self.best_model = self.models[self.best_model_name]
        
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        print(comparison_df.to_string(index=False))
        print(f"\n🏆 Best Model: {self.best_model_name}")
        
        return comparison_df
    
    def plot_confusion_matrices(self, save_path: str = None):
        """
        Plot confusion matrices for all models.
        
        Parameters:
        -----------
        save_path : str
            Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        axes = axes.ravel()
        
        for idx, (model_name, metrics) in enumerate(self.results.items()):
            cm = metrics['Confusion Matrix']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       ax=axes[idx], cbar=False)
            axes[idx].set_title(f'{model_name}\nAccuracy: {metrics["Accuracy"]:.3f}',
                              fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Predicted Label', fontsize=10)
            axes[idx].set_ylabel('True Label', fontsize=10)
            axes[idx].set_xticklabels(['Not Placed', 'Placed'])
            axes[idx].set_yticklabels(['Not Placed', 'Placed'])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Confusion matrices saved to: {save_path}")
        
        plt.show()
    
    def plot_roc_curves(self, y_test, save_path: str = None):
        """
        Plot ROC curves for all models.
        
        Parameters:
        -----------
        y_test : pd.Series
            True labels
        save_path : str
            Path to save the plot
        """
        plt.figure(figsize=(10, 8))
        
        for model_name, metrics in self.results.items():
            fpr, tpr, _ = roc_curve(y_test, metrics['Probabilities'])
            auc = metrics['ROC-AUC']
            
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ ROC curves saved to: {save_path}")
        
        plt.show()
    
    def plot_metrics_comparison(self, comparison_df: pd.DataFrame, save_path: str = None):
        """
        Plot bar chart comparing all metrics across models.
        
        Parameters:
        -----------
        comparison_df : pd.DataFrame
            Comparison dataframe
        save_path : str
            Path to save the plot
        """
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(comparison_df))
        width = 0.15
        
        for idx, metric in enumerate(metrics_to_plot):
            offset = width * (idx - 2)
            ax.bar(x + offset, comparison_df[metric], width, label=metric)
        
        ax.set_xlabel('Models', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(comparison_df['Model'], rotation=15, ha='right')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.05])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Metrics comparison saved to: {save_path}")
        
        plt.show()
    
    def get_feature_importance(self, feature_names: list, top_n: int = 10) -> pd.DataFrame:
        """
        Get feature importance from the best model.
        
        Parameters:
        -----------
        feature_names : list
            List of feature names
        top_n : int
            Number of top features to return
            
        Returns:
        --------
        pd.DataFrame : Feature importance dataframe
        """
        if self.best_model is None:
            print("Error: No model has been trained yet!")
            return None
        
        # Get feature importance
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
        elif hasattr(self.best_model, 'coef_'):
            importances = np.abs(self.best_model.coef_[0])
        else:
            print("Model does not support feature importance!")
            return None
        
        # Create dataframe
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def plot_feature_importance(self, feature_names: list, top_n: int = 10, 
                               save_path: str = None):
        """
        Plot feature importance.
        
        Parameters:
        -----------
        feature_names : list
            List of feature names
        top_n : int
            Number of top features to plot
        save_path : str
            Path to save the plot
        """
        importance_df = self.get_feature_importance(feature_names, top_n)
        
        if importance_df is None:
            return
        
        plt.figure(figsize=(10, 6))
        plt.barh(importance_df['Feature'], importance_df['Importance'], color='steelblue')
        plt.xlabel('Importance', fontsize=12, fontweight='bold')
        plt.ylabel('Features', fontsize=12, fontweight='bold')
        plt.title(f'Top {top_n} Feature Importance - {self.best_model_name}', 
                 fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Feature importance plot saved to: {save_path}")
        
        plt.show()
    
    def save_best_model(self, filepath: str):
        """
        Save the best model to disk.
        
        Parameters:
        -----------
        filepath : str
            Path to save the model
        """
        if self.best_model is None:
            print("Error: No model has been trained yet!")
            return
        
        joblib.dump(self.best_model, filepath)
        print(f"✓ Best model ({self.best_model_name}) saved to: {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a saved model from disk.
        
        Parameters:
        -----------
        filepath : str
            Path to the saved model
        """
        self.best_model = joblib.load(filepath)
        print(f"✓ Model loaded from: {filepath}")
        return self.best_model


def main():
    """
    Example usage of model training pipeline.
    """
    # Load preprocessed data
    train_data = pd.read_csv('../data/processed/train_data.csv')
    test_data = pd.read_csv('../data/processed/test_data.csv')
    
    X_train = train_data.drop('Placement_Status', axis=1)
    y_train = train_data['Placement_Status']
    X_test = test_data.drop('Placement_Status', axis=1)
    y_test = test_data['Placement_Status']
    
    # Initialize trainer
    trainer = PlacementModelTrainer(random_state=42)
    
    # Train and evaluate all models
    comparison_df = trainer.train_and_evaluate_all(X_train, X_test, y_train, y_test)
    
    # Plot results
    trainer.plot_confusion_matrices(save_path='../visualizations/confusion_matrices.png')
    trainer.plot_roc_curves(y_test, save_path='../visualizations/roc_curves.png')
    trainer.plot_metrics_comparison(comparison_df, save_path='../visualizations/metrics_comparison.png')
    trainer.plot_feature_importance(X_train.columns, save_path='../visualizations/feature_importance.png')
    
    # Save best model
    trainer.save_best_model('../models/best_model.pkl')


if __name__ == "__main__":
    main()
