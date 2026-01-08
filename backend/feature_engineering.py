"""
Feature Engineering Module
Creates advanced features for customer segmentation and prediction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from datetime import datetime


class FeatureEngineer:
    """Class for creating and transforming features"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def create_age_groups(self, df, age_column='age'):
        """
        Create age group categories
        
        Args:
            df (pd.DataFrame): Input dataframe
            age_column (str): Name of age column
            
        Returns:
            pd.DataFrame: Dataframe with age_group column
        """
        if age_column not in df.columns:
            print(f"Column '{age_column}' not found. Skipping age groups.")
            return df
        
        df['age_group'] = pd.cut(
            df[age_column],
            bins=[0, 30, 50, 100],
            labels=['Young', 'Adult', 'Senior']
        )
        
        print(f"Age groups created: {df['age_group'].value_counts().to_dict()}")
        return df
    
    def create_income_brackets(self, df, income_column='annual_income'):
        """
        Create income bracket categories
        
        Args:
            df (pd.DataFrame): Input dataframe
            income_column (str): Name of income column
            
        Returns:
            pd.DataFrame: Dataframe with income_bracket column
        """
        # Try to find income column with flexible matching
        income_col = self._find_column(df, ['income', 'annual_income', 'salary'])
        
        if income_col is None:
            print(f"Income column not found. Skipping income brackets.")
            return df
        
        # Calculate quartiles
        q1 = df[income_col].quantile(0.25)
        q2 = df[income_col].quantile(0.50)
        q3 = df[income_col].quantile(0.75)
        
        df['income_bracket'] = pd.cut(
            df[income_col],
            bins=[0, q1, q2, q3, df[income_col].max()],
            labels=['Low', 'Medium', 'High', 'Very High']
        )
        
        print(f"Income brackets created: {df['income_bracket'].value_counts().to_dict()}")
        return df
    
    def create_spending_categories(self, df, spending_column='spending_score'):
        """
        Create spending categories based on percentiles
        
        Args:
            df (pd.DataFrame): Input dataframe
            spending_column (str): Name of spending column
            
        Returns:
            pd.DataFrame: Dataframe with spending_category column
        """
        spending_col = self._find_column(df, ['spending', 'spending_score', 'spend'])
        
        if spending_col is None:
            print(f"Spending column not found. Skipping spending categories.")
            return df
        
        df['spending_category'] = pd.cut(
            df[spending_col],
            bins=[0, 33, 66, 100],
            labels=['Low Spender', 'Medium Spender', 'High Spender']
        )
        
        print(f"Spending categories created: {df['spending_category'].value_counts().to_dict()}")
        return df
    
    def create_customer_value_score(self, df):
        """
        Create composite customer value score
        Formula: (Income * Spending Score) / 1000
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with customer_value column
        """
        income_col = self._find_column(df, ['income', 'annual_income', 'salary'])
        spending_col = self._find_column(df, ['spending', 'spending_score', 'spend'])
        
        if income_col and spending_col:
            df['customer_value'] = (df[income_col] * df[spending_col]) / 1000
            print(f"Customer value score created (mean: {df['customer_value'].mean():.2f})")
        else:
            print("Could not create customer value score - missing columns")
        
        return df
    
    def create_engagement_level(self, df, visit_column='visit_frequency'):
        """
        Create engagement level based on visit frequency
        
        Args:
            df (pd.DataFrame): Input dataframe
            visit_column (str): Name of visit frequency column
            
        Returns:
            pd.DataFrame: Dataframe with engagement_level column
        """
        visit_col = self._find_column(df, ['visit', 'frequency', 'visits'])
        
        if visit_col is None:
            print("Visit frequency column not found. Skipping engagement level.")
            return df
        
        # Calculate percentiles
        p33 = df[visit_col].quantile(0.33)
        p66 = df[visit_col].quantile(0.66)
        
        df['engagement_level'] = pd.cut(
            df[visit_col],
            bins=[0, p33, p66, df[visit_col].max()],
            labels=['Low', 'Medium', 'High']
        )
        
        print(f"Engagement levels created: {df['engagement_level'].value_counts().to_dict()}")
        return df
    
    def encode_categorical_features(self, df, columns=None):
        """
        Encode categorical features using Label Encoding
        
        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): List of columns to encode (None = auto-detect)
            
        Returns:
            pd.DataFrame: Dataframe with encoded features
        """
        if columns is None:
            # Auto-detect categorical columns
            columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
            # Exclude ID columns
            columns = [col for col in columns if 'id' not in col.lower()]
        
        for column in columns:
            if column in df.columns:
                le = LabelEncoder()
                df[f'{column}_encoded'] = le.fit_transform(df[column].astype(str))
                self.label_encoders[column] = le
                print(f"  Encoded {column}: {len(le.classes_)} unique values")
        
        print(f"Categorical encoding completed for {len(columns)} columns")
        return df
    
    def create_recency_score(self, df, date_column='last_purchase_date'):
        """
        Create recency score (days since last purchase)
        
        Args:
            df (pd.DataFrame): Input dataframe
            date_column (str): Name of date column
            
        Returns:
            pd.DataFrame: Dataframe with recency_score column
        """
        date_col = self._find_column(df, ['date', 'last_purchase', 'purchase_date'])
        
        if date_col is None:
            # Create synthetic recency based on other features if date not available
            print("Date column not found. Creating synthetic recency score.")
            if 'visit_frequency' in df.columns or self._find_column(df, ['visit', 'frequency']):
                visit_col = self._find_column(df, ['visit', 'frequency'])
                # Higher visits = lower recency (more recent)
                df['recency_score'] = 100 - (df[visit_col] / df[visit_col].max() * 100)
            else:
                df['recency_score'] = np.random.randint(1, 100, size=len(df))
            return df
        
        try:
            df[date_col] = pd.to_datetime(df[date_col])
            today = datetime.now()
            df['recency_score'] = (today - df[date_col]).dt.days
            print(f"Recency score created (mean: {df['recency_score'].mean():.1f} days)")
        except Exception as e:
            print(f"Error creating recency score: {str(e)}")
            df['recency_score'] = 0
        
        return df
    
    def create_frequency_score(self, df):
        """
        Create normalized frequency score
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with frequency_score column
        """
        # Try to find purchase history or visit frequency
        freq_col = self._find_column(df, ['purchase_history', 'purchases', 'visit_frequency', 'frequency'])
        
        if freq_col:
            # Normalize to 0-100 scale
            df['frequency_score'] = (df[freq_col] / df[freq_col].max()) * 100
            print(f"Frequency score created (mean: {df['frequency_score'].mean():.2f})")
        else:
            print("Could not create frequency score - no suitable column found")
        
        return df
    
    def normalize_features(self, df, columns=None):
        """
        Normalize numerical features using StandardScaler
        
        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): Columns to normalize (None = all numerical)
            
        Returns:
            pd.DataFrame: Dataframe with normalized features
        """
        if columns is None:
            # Auto-detect numerical columns
            columns = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
            # Exclude ID columns
            columns = [col for col in columns if 'id' not in col.lower()]
        
        # Filter out columns that don't exist
        columns = [col for col in columns if col in df.columns]
        
        if len(columns) == 0:
            print("No columns to normalize")
            return df
        
        # Create normalized versions
        df_normalized = df.copy()
        df_normalized[columns] = self.scaler.fit_transform(df[columns])
        
        print(f"Normalized {len(columns)} features")
        return df_normalized
    
    def create_all_features(self, df):
        """
        Create all features in one go
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with all engineered features
        """
        print("\nStarting Feature Engineering Pipeline...")
        
        # Create categorical features
        df = self.create_age_groups(df)
        df = self.create_income_brackets(df)
        df = self.create_spending_categories(df)
        df = self.create_engagement_level(df)
        
        # Create numerical features
        df = self.create_customer_value_score(df)
        df = self.create_recency_score(df)
        df = self.create_frequency_score(df)
        
        # Encode categorical features
        df = self.encode_categorical_features(df)
        
        print("\nFeature Engineering Complete!")
        print(f"   Total features: {len(df.columns)}")
        
        return df
    
    def get_features_for_clustering(self, df):
        """
        Get the most relevant features for clustering
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with only clustering features
        """
        # Priority features for clustering
        priority_features = []
        
        # Try to find key columns
        income_col = self._find_column(df, ['income', 'annual_income', 'salary'])
        spending_col = self._find_column(df, ['spending', 'spending_score', 'spend'])
        age_col = self._find_column(df, ['age'])
        visit_col = self._find_column(df, ['visit', 'frequency', 'visits'])
        
        if income_col:
            priority_features.append(income_col)
        if spending_col:
            priority_features.append(spending_col)
        if age_col:
            priority_features.append(age_col)
        if visit_col:
            priority_features.append(visit_col)
        
        # Add engineered features if they exist
        for feature in ['customer_value', 'recency_score', 'frequency_score']:
            if feature in df.columns:
                priority_features.append(feature)
        
        # Filter dataframe
        clustering_df = df[priority_features].copy()
        
        print(f"Selected {len(priority_features)} features for clustering:")
        print(f"   {priority_features}")
        
        return clustering_df
    
    def _find_column(self, df, keywords):
        """
        Helper function to find column by keywords
        
        Args:
            df (pd.DataFrame): Input dataframe
            keywords (list): List of keywords to search
            
        Returns:
            str: Column name or None
        """
        for keyword in keywords:
            for col in df.columns:
                if keyword in col.lower():
                    return col
        return None


if __name__ == "__main__":
    print("Feature Engineering Module - Ready for use")
