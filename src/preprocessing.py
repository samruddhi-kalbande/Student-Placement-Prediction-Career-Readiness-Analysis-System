"""
Data Preprocessing Module
==========================
This module contains all preprocessing functions for the placement prediction project.

Functions:
- Handle missing values
- Detect and handle outliers
- Feature scaling
- Encoding categorical variables
- Train-test split

Author: [Your Name]
Date: January 2026
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for placement prediction.
    """
    
    def __init__(self):
        """Initialize preprocessor with scalers and encoders."""
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Strategy:
        - Numerical: Median imputation
        - Categorical: Mode imputation
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
            
        Returns:
        --------
        pd.DataFrame : Dataframe with missing values handled
        """
        print("Handling missing values...")
        
        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() == 0:
            print("  ✓ No missing values found!")
            return df
        
        df_clean = df.copy()
        
        # Numerical columns - median imputation
        numerical_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if df_clean[col].isnull().sum() > 0:
                median_val = df_clean[col].median()
                df_clean[col].fillna(median_val, inplace=True)
                print(f"  ✓ Filled {col} with median: {median_val}")
        
        # Categorical columns - mode imputation
        categorical_cols = df_clean.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df_clean[col].isnull().sum() > 0:
                mode_val = df_clean[col].mode()[0]
                df_clean[col].fillna(mode_val, inplace=True)
                print(f"  ✓ Filled {col} with mode: {mode_val}")
        
        return df_clean
    
    def detect_outliers_iqr(self, df: pd.DataFrame, columns: list = None) -> Dict:
        """
        Detect outliers using IQR (Interquartile Range) method.
        
        Outlier definition: Values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        columns : list
            Columns to check for outliers (default: all numerical)
            
        Returns:
        --------
        Dict : Dictionary with outlier information per column
        """
        print("\nDetecting outliers using IQR method...")
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns
        
        outlier_info = {}
        
        for col in columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            
            outlier_info[col] = {
                'count': len(outliers),
                'percentage': (len(outliers) / len(df)) * 100,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }
            
            if len(outliers) > 0:
                print(f"  • {col}: {len(outliers)} outliers ({outlier_info[col]['percentage']:.2f}%)")
        
        return outlier_info
    
    def handle_outliers(self, df: pd.DataFrame, method: str = 'clip', 
                       columns: list = None) -> pd.DataFrame:
        """
        Handle outliers in the dataset.
        
        Methods:
        - 'clip': Cap outliers at IQR bounds
        - 'remove': Remove outlier rows
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        method : str
            Method to handle outliers ('clip' or 'remove')
        columns : list
            Columns to process
            
        Returns:
        --------
        pd.DataFrame : Dataframe with outliers handled
        """
        print(f"\nHandling outliers using '{method}' method...")
        
        if columns is None:
            # Don't handle outliers in target or ID columns
            exclude_cols = ['Placement_Status', 'Student_ID']
            columns = [col for col in df.select_dtypes(include=[np.number]).columns 
                      if col not in exclude_cols]
        
        df_clean = df.copy()
        
        for col in columns:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            if method == 'clip':
                df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
            elif method == 'remove':
                df_clean = df_clean[
                    (df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)
                ]
        
        print(f"  ✓ Outliers handled. Rows: {len(df)} → {len(df_clean)}")
        return df_clean
    
    def encode_categorical(self, df: pd.DataFrame, columns: list = None) -> pd.DataFrame:
        """
        Encode categorical variables using Label Encoding.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        columns : list
            Columns to encode (default: all object type columns)
            
        Returns:
        --------
        pd.DataFrame : Dataframe with encoded categorical variables
        """
        print("\nEncoding categorical variables...")
        
        if columns is None:
            columns = df.select_dtypes(include=['object']).columns
            # Exclude Student_ID
            columns = [col for col in columns if col != 'Student_ID']
        
        df_encoded = df.copy()
        
        for col in columns:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col])
            self.label_encoders[col] = le
            print(f"  ✓ Encoded {col}: {len(le.classes_)} unique values")
        
        return df_encoded
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame = None) -> Tuple:
        """
        Scale numerical features using StandardScaler.
        
        Important: Fit on training data only to prevent data leakage!
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        X_test : pd.DataFrame
            Test features (optional)
            
        Returns:
        --------
        Tuple : (X_train_scaled, X_test_scaled) or just X_train_scaled
        """
        print("\nScaling features...")
        
        # Exclude non-numerical columns
        numerical_cols = X_train.select_dtypes(include=[np.number]).columns
        
        # Fit on training data
        X_train_scaled = X_train.copy()
        X_train_scaled[numerical_cols] = self.scaler.fit_transform(X_train[numerical_cols])
        
        print(f"  ✓ Scaled {len(numerical_cols)} numerical features")
        
        if X_test is not None:
            X_test_scaled = X_test.copy()
            X_test_scaled[numerical_cols] = self.scaler.transform(X_test[numerical_cols])
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def prepare_train_test_split(self, df: pd.DataFrame, target_col: str = 'Placement_Status',
                                test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """
        Prepare train-test split.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Complete dataset
        target_col : str
            Name of target column
        test_size : float
            Proportion of test set
        random_state : int
            Random seed
            
        Returns:
        --------
        Tuple : (X_train, X_test, y_train, y_test)
        """
        print(f"\nPreparing train-test split (test_size={test_size})...")
        
        # Separate features and target
        X = df.drop(columns=[target_col, 'Student_ID'], errors='ignore')
        y = df[target_col]
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"  ✓ Training set: {len(X_train)} samples")
        print(f"  ✓ Test set: {len(X_test)} samples")
        print(f"  ✓ Class distribution (train): {y_train.value_counts().to_dict()}")
        
        return X_train, X_test, y_train, y_test
    
    def full_preprocessing_pipeline(self, df: pd.DataFrame, 
                                   handle_outliers_method: str = 'clip') -> Tuple:
        """
        Complete preprocessing pipeline.
        
        Steps:
        1. Handle missing values
        2. Detect and handle outliers
        3. Encode categorical variables
        4. Train-test split
        5. Feature scaling
        
        Parameters:
        -----------
        df : pd.DataFrame
            Raw dataset
        handle_outliers_method : str
            Method to handle outliers
            
        Returns:
        --------
        Tuple : (X_train_scaled, X_test_scaled, y_train, y_test, preprocessor)
        """
        print("="*60)
        print("STARTING FULL PREPROCESSING PIPELINE")
        print("="*60)
        
        # Step 1: Handle missing values
        df_clean = self.handle_missing_values(df)
        
        # Step 2: Detect outliers
        outlier_info = self.detect_outliers_iqr(df_clean)
        
        # Step 3: Handle outliers
        df_clean = self.handle_outliers(df_clean, method=handle_outliers_method)
        
        # Step 4: Encode categorical variables
        df_encoded = self.encode_categorical(df_clean)
        
        # Step 5: Train-test split
        X_train, X_test, y_train, y_test = self.prepare_train_test_split(df_encoded)
        
        # Step 6: Feature scaling
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETE!")
        print("="*60)
        
        return X_train_scaled, X_test_scaled, y_train, y_test, self


def main():
    """
    Example usage of preprocessing pipeline.
    """
    # Load data
    df = pd.read_csv('../data/raw/student_placement_data.csv')
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Run full pipeline
    X_train, X_test, y_train, y_test, preprocessor = preprocessor.full_preprocessing_pipeline(df)
    
    # Save processed data
    print("\nSaving processed data...")
    pd.concat([X_train, y_train], axis=1).to_csv('../data/processed/train_data.csv', index=False)
    pd.concat([X_test, y_test], axis=1).to_csv('../data/processed/test_data.csv', index=False)
    print("✓ Processed data saved!")


if __name__ == "__main__":
    main()
