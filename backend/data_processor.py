"""
Data Processor Module
Handles data loading, cleaning, and preprocessing for customer segmentation
"""

import pandas as pd
import numpy as np
from scipy import stats
import os


class DataProcessor:
    """Main class for data processing operations"""
    
    def __init__(self):
        self.data = None
        self.original_data = None
        
    def load_data(self, file_path):
        """
        Load CSV data and perform initial validation
        
        Args:
            file_path (str): Path to CSV file
            
        Returns:
            pd.DataFrame: Loaded dataframe
        """
        try:
            self.data = pd.read_csv(file_path, encoding='utf-8')
            self.original_data = self.data.copy()
            
            # Standardize column names (lowercase, remove spaces)
            self.data.columns = self.data.columns.str.lower().str.replace(' ', '_')
            
            print(f"Data loaded successfully: {self.data.shape[0]} rows, {self.data.shape[1]} columns")
            return self.data
        except Exception as e:
            raise Exception(f"Error loading data: {str(e)}")
    
    def get_data_info(self):
        """Get basic information about the dataset"""
        if self.data is None:
            raise Exception("No data loaded. Please load data first.")
        
        info = {
            'total_rows': len(self.data),
            'total_columns': len(self.data.columns),
            'columns': list(self.data.columns),
            'dtypes': self.data.dtypes.to_dict(),
            'missing_values': self.data.isnull().sum().to_dict(),
            'memory_usage': self.data.memory_usage(deep=True).sum() / 1024**2  # MB
        }
        return info
    
    def handle_missing_values(self):
        """
        Handle missing values intelligently
        - Numerical columns: Fill with median (robust to outliers)
        - Categorical columns: Fill with mode
        """
        if self.data is None:
            raise Exception("No data loaded.")
        
        missing_before = self.data.isnull().sum().sum()
        
        for column in self.data.columns:
            if self.data[column].isnull().sum() > 0:
                if self.data[column].dtype in ['int64', 'float64']:
                    # Numerical: use median
                    median_val = self.data[column].median()
                    self.data[column].fillna(median_val, inplace=True)
                    print(f"  Filled {column} with median: {median_val:.2f}")
                else:
                    # Categorical: use mode
                    mode_val = self.data[column].mode()[0] if not self.data[column].mode().empty else 'Unknown'
                    self.data[column].fillna(mode_val, inplace=True)
                    print(f"  Filled {column} with mode: {mode_val}")
        
        missing_after = self.data.isnull().sum().sum()
        print(f"Missing values handled: {missing_before} -> {missing_after}")
        
        return self.data
    
    def detect_outliers(self, columns=None, method='iqr'):
        """
        Detect outliers using IQR method
        
        Args:
            columns (list): List of columns to check for outliers
            method (str): Method to use ('iqr' or 'zscore')
            
        Returns:
            dict: Dictionary with outlier indices for each column
        """
        if self.data is None:
            raise Exception("No data loaded.")
        
        if columns is None:
            # Auto-detect numerical columns
            columns = self.data.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        outliers = {}
        
        for column in columns:
            if method == 'iqr':
                Q1 = self.data[column].quantile(0.25)
                Q3 = self.data[column].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outlier_indices = self.data[
                    (self.data[column] < lower_bound) | (self.data[column] > upper_bound)
                ].index.tolist()
                
            elif method == 'zscore':
                z_scores = np.abs(stats.zscore(self.data[column].dropna()))
                outlier_indices = self.data[column].index[z_scores > 3].tolist()
            
            outliers[column] = outlier_indices
            print(f"  {column}: {len(outlier_indices)} outliers detected")
        
        return outliers
    
    def remove_outliers(self, columns=None, method='iqr'):
        """
        Remove outliers from specified columns
        
        Args:
            columns (list): Columns to remove outliers from
            method (str): Detection method
            
        Returns:
            pd.DataFrame: Cleaned dataframe
        """
        if self.data is None:
            raise Exception("No data loaded.")
        
        initial_rows = len(self.data)
        outliers = self.detect_outliers(columns, method)
        
        # Combine all outlier indices
        all_outlier_indices = set()
        for indices in outliers.values():
            all_outlier_indices.update(indices)
        
        # Remove outliers
        self.data = self.data.drop(index=list(all_outlier_indices))
        self.data.reset_index(drop=True, inplace=True)
        
        removed_rows = initial_rows - len(self.data)
        print(f"Outliers removed: {removed_rows} rows ({removed_rows/initial_rows*100:.2f}%)")
        
        return self.data
    
    def convert_data_types(self):
        """Ensure correct data types for common columns"""
        if self.data is None:
            raise Exception("No data loaded.")
        
        # Common conversions
        for column in self.data.columns:
            # Convert ID columns to string
            if 'id' in column.lower():
                self.data[column] = self.data[column].astype(str)
            
            # Convert age to int
            if 'age' in column.lower():
                self.data[column] = pd.to_numeric(self.data[column], errors='coerce').fillna(0).astype(int)
            
            # Convert income/spending to float
            if any(keyword in column.lower() for keyword in ['income', 'spending', 'score', 'salary']):
                self.data[column] = pd.to_numeric(self.data[column], errors='coerce')
        
        print("Data types converted")
        return self.data
    
    def get_summary_statistics(self):
        """Get summary statistics for numerical columns"""
        if self.data is None:
            raise Exception("No data loaded.")
        
        numerical_cols = self.data.select_dtypes(include=['int64', 'float64']).columns
        summary = self.data[numerical_cols].describe().to_dict()
        
        return summary
    
    def save_processed_data(self, output_path):
        """Save processed data to CSV"""
        if self.data is None:
            raise Exception("No data to save.")
        
        self.data.to_csv(output_path, index=False, encoding='utf-8')
        print(f"Processed data saved to: {output_path}")
        
        return output_path


# Utility functions
def quick_clean(file_path, remove_outliers=True):
    """
    Quick cleaning pipeline for CSV files
    
    Args:
        file_path (str): Path to CSV file
        remove_outliers (bool): Whether to remove outliers
        
    Returns:
        pd.DataFrame: Cleaned dataframe
    """
    processor = DataProcessor()
    
    # Load data
    processor.load_data(file_path)
    
    # Clean data
    processor.handle_missing_values()
    processor.convert_data_types()
    
    if remove_outliers:
        processor.remove_outliers()
    
    return processor.data


if __name__ == "__main__":
    # Test the module
    print("Data Processor Module - Ready for use")
