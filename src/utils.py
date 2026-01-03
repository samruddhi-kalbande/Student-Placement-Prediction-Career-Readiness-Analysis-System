"""
Utility Functions
=================
Helper functions for the placement prediction project.

Author: [Your Name]
Date: January 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any
import warnings
warnings.filterwarnings('ignore')


def set_plot_style():
    """
    Set consistent plot style for all visualizations.
    """
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10


def print_section_header(title: str, width: int = 60):
    """
    Print a formatted section header.
    
    Parameters:
    -----------
    title : str
        Section title
    width : int
        Width of the header
    """
    print("\n" + "="*width)
    print(title.center(width))
    print("="*width)


def print_subsection_header(title: str, width: int = 60):
    """
    Print a formatted subsection header.
    
    Parameters:
    -----------
    title : str
        Subsection title
    width : int
        Width of the header
    """
    print("\n" + "-"*width)
    print(title)
    print("-"*width)


def calculate_class_balance(y: pd.Series) -> Dict:
    """
    Calculate class balance statistics.
    
    Parameters:
    -----------
    y : pd.Series
        Target variable
        
    Returns:
    --------
    Dict : Class balance statistics
    """
    value_counts = y.value_counts()
    total = len(y)
    
    balance_info = {
        'total_samples': total,
        'class_counts': value_counts.to_dict(),
        'class_percentages': (value_counts / total * 100).to_dict(),
        'is_balanced': (value_counts.min() / value_counts.max()) > 0.7
    }
    
    return balance_info


def print_class_balance(y: pd.Series, class_names: Dict = None):
    """
    Print class balance information.
    
    Parameters:
    -----------
    y : pd.Series
        Target variable
    class_names : Dict
        Mapping of class values to names
    """
    balance_info = calculate_class_balance(y)
    
    print_subsection_header("Class Balance")
    print(f"Total Samples: {balance_info['total_samples']}")
    
    for class_val, count in balance_info['class_counts'].items():
        class_name = class_names.get(class_val, class_val) if class_names else class_val
        percentage = balance_info['class_percentages'][class_val]
        print(f"  • {class_name}: {count} ({percentage:.2f}%)")
    
    if balance_info['is_balanced']:
        print("  ✓ Dataset is balanced")
    else:
        print("  ⚠ Dataset is imbalanced - consider using SMOTE or class weights")


def create_directory_structure(base_path: str = '.'):
    """
    Create project directory structure.
    
    Parameters:
    -----------
    base_path : str
        Base path for the project
    """
    import os
    
    directories = [
        'data/raw',
        'data/processed',
        'notebooks',
        'src',
        'models',
        'visualizations'
    ]
    
    for directory in directories:
        path = os.path.join(base_path, directory)
        os.makedirs(path, exist_ok=True)
    
    print("✓ Directory structure created successfully!")


def save_dataframe_info(df: pd.DataFrame, filepath: str):
    """
    Save comprehensive dataframe information to a text file.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe to analyze
    filepath : str
        Path to save the info
    """
    with open(filepath, 'w') as f:
        f.write("="*60 + "\n")
        f.write("DATAFRAME INFORMATION\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Shape: {df.shape}\n")
        f.write(f"Rows: {df.shape[0]}\n")
        f.write(f"Columns: {df.shape[1]}\n\n")
        
        f.write("-"*60 + "\n")
        f.write("COLUMN INFORMATION\n")
        f.write("-"*60 + "\n")
        df.info(buf=f)
        
        f.write("\n" + "-"*60 + "\n")
        f.write("STATISTICAL SUMMARY\n")
        f.write("-"*60 + "\n")
        f.write(df.describe().to_string())
        
        f.write("\n\n" + "-"*60 + "\n")
        f.write("MISSING VALUES\n")
        f.write("-"*60 + "\n")
        missing = df.isnull().sum()
        missing_pct = (missing / len(df)) * 100
        missing_df = pd.DataFrame({
            'Missing Count': missing,
            'Percentage': missing_pct
        })
        f.write(missing_df[missing_df['Missing Count'] > 0].to_string())
        
        if missing.sum() == 0:
            f.write("No missing values found!\n")
    
    print(f"✓ Dataframe info saved to: {filepath}")


def plot_correlation_heatmap(df: pd.DataFrame, figsize: tuple = (12, 10), 
                             save_path: str = None):
    """
    Plot correlation heatmap.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe with numerical features
    figsize : tuple
        Figure size
    save_path : str
        Path to save the plot
    """
    # Calculate correlation matrix
    corr_matrix = df.corr()
    
    # Create plot
    plt.figure(figsize=figsize)
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Correlation heatmap saved to: {save_path}")
    
    plt.show()


def plot_distribution_grid(df: pd.DataFrame, columns: List[str], 
                           ncols: int = 3, save_path: str = None):
    """
    Plot distribution of multiple features in a grid.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe
    columns : List[str]
        Columns to plot
    ncols : int
        Number of columns in grid
    save_path : str
        Path to save the plot
    """
    nrows = (len(columns) + ncols - 1) // ncols
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols*5, nrows*4))
    axes = axes.ravel() if nrows > 1 else [axes]
    
    for idx, col in enumerate(columns):
        if idx < len(axes):
            df[col].hist(bins=30, ax=axes[idx], edgecolor='black', alpha=0.7)
            axes[idx].set_title(f'Distribution of {col}', fontweight='bold')
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Frequency')
            axes[idx].grid(alpha=0.3)
    
    # Hide extra subplots
    for idx in range(len(columns), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Distribution grid saved to: {save_path}")
    
    plt.show()


def generate_insights_report(df: pd.DataFrame, target_col: str = 'Placement_Status') -> str:
    """
    Generate automated insights report.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset
    target_col : str
        Target column name
        
    Returns:
    --------
    str : Insights report
    """
    report = []
    report.append("="*60)
    report.append("AUTOMATED INSIGHTS REPORT")
    report.append("="*60)
    
    # Overall statistics
    report.append(f"\n📊 Dataset Overview:")
    report.append(f"  • Total Students: {len(df)}")
    report.append(f"  • Features: {len(df.columns) - 1}")
    
    # Placement statistics
    if target_col in df.columns:
        placed = df[target_col].sum()
        placement_rate = (placed / len(df)) * 100
        report.append(f"\n🎯 Placement Statistics:")
        report.append(f"  • Placed: {placed} ({placement_rate:.1f}%)")
        report.append(f"  • Not Placed: {len(df) - placed} ({100-placement_rate:.1f}%)")
    
    # Feature insights
    report.append(f"\n📈 Key Feature Insights:")
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    numerical_cols = [col for col in numerical_cols if col != target_col]
    
    for col in numerical_cols[:5]:  # Top 5 features
        mean_val = df[col].mean()
        median_val = df[col].median()
        std_val = df[col].std()
        report.append(f"\n  {col}:")
        report.append(f"    - Mean: {mean_val:.2f}")
        report.append(f"    - Median: {median_val:.2f}")
        report.append(f"    - Std Dev: {std_val:.2f}")
    
    return "\n".join(report)


def print_model_summary(model_name: str, metrics: Dict):
    """
    Print formatted model summary.
    
    Parameters:
    -----------
    model_name : str
        Name of the model
    metrics : Dict
        Dictionary of metrics
    """
    print(f"\n{'='*60}")
    print(f"{model_name} - Performance Summary".center(60))
    print(f"{'='*60}")
    
    print(f"\n📊 Classification Metrics:")
    print(f"  • Accuracy:  {metrics.get('Accuracy', 0):.4f}")
    print(f"  • Precision: {metrics.get('Precision', 0):.4f}")
    print(f"  • Recall:    {metrics.get('Recall', 0):.4f}")
    print(f"  • F1-Score:  {metrics.get('F1-Score', 0):.4f}")
    print(f"  • ROC-AUC:   {metrics.get('ROC-AUC', 0):.4f}")


# Set default plot style when module is imported
set_plot_style()
