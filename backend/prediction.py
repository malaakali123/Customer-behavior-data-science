"""
Prediction Module
Machine Learning models for purchase and churn prediction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class PredictionModel:
    """Class for training and using prediction models"""
    
    def __init__(self, model_type='random_forest'):
        """
        Initialize prediction model
        
        Args:
            model_type (str): Type of model ('logistic', 'random_forest', 'xgboost')
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        
        # Initialize model based on type
        if model_type == 'logistic':
            self.model = LogisticRegression(random_state=42, max_iter=1000)
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif model_type == 'xgboost':
            self.model = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def prepare_features(self, df, target_column):
        """
        Prepare features and target for training
        
        Args:
            df (pd.DataFrame): Input dataframe
            target_column (str): Name of target column
            
        Returns:
            tuple: (X, y) features and target
        """
        # Separate features and target
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataframe")
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Select only numerical features
        X_numerical = X.select_dtypes(include=['int64', 'float64'])
        
        # Remove ID columns
        X_numerical = X_numerical[[col for col in X_numerical.columns if 'id' not in col.lower()]]
        
        self.feature_names = X_numerical.columns.tolist()
        
        return X_numerical, y
    
    def train(self, X, y, test_size=0.2, perform_cv=True):
        """
        Train the model
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series): Target
            test_size (float): Test set size
            perform_cv (bool): Whether to perform cross-validation
            
        Returns:
            dict: Training results and metrics
        """
        print(f"\nTraining {self.model_type} model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred_train = self.model.predict(X_train_scaled)
        y_pred_test = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        results = {
            'train_accuracy': accuracy_score(y_train, y_pred_train),
            'test_accuracy': accuracy_score(y_test, y_pred_test),
            'precision': precision_score(y_test, y_pred_test, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred_test, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred_test, average='weighted', zero_division=0)
        }
        
        # Cross-validation
        if perform_cv:
            cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5)
            results['cv_mean'] = cv_scores.mean()
            results['cv_std'] = cv_scores.std()
        
        print(f"Training complete!")
        print(f"   Train Accuracy: {results['train_accuracy']:.3f}")
        print(f"   Test Accuracy: {results['test_accuracy']:.3f}")
        print(f"   Precision: {results['precision']:.3f}")
        print(f"   Recall: {results['recall']:.3f}")
        print(f"   F1-Score: {results['f1_score']:.3f}")
        
        if perform_cv:
            print(f"   CV Score: {results['cv_mean']:.3f} (+/- {results['cv_std']:.3f})")
        
        return results
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X (pd.DataFrame): Features
            
        Returns:
            np.array: Predictions
        """
        if self.model is None:
            raise Exception("Model not trained yet")
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        
        return predictions
    
    def predict_proba(self, X):
        """
        Get prediction probabilities
        
        Args:
            X (pd.DataFrame): Features
            
        Returns:
            np.array: Prediction probabilities
        """
        if self.model is None:
            raise Exception("Model not trained yet")
        
        X_scaled = self.scaler.transform(X)
        probabilities = self.model.predict_proba(X_scaled)
        
        return probabilities
    
    def get_feature_importance(self):
        """
        Get feature importance (for tree-based models)
        
        Returns:
            pd.DataFrame: Feature importance scores
        """
        if self.model is None:
            raise Exception("Model not trained yet")
        
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            return importance_df
        else:
            print("This model type doesn't support feature importance")
            return None
    
    def save_model(self, filepath):
        """
        Save trained model to file
        
        Args:
            filepath (str): Path to save model
        """
        if self.model is None:
            raise Exception("No model to save")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_type': self.model_type
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to: {filepath}")
    
    def load_model(self, filepath):
        """
        Load trained model from file
        
        Args:
            filepath (str): Path to model file
        """
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.model_type = model_data['model_type']
        
        print(f"Model loaded from: {filepath}")


class PurchasePrediction:
    """Specialized class for purchase prediction"""
    
    def __init__(self):
        self.models = {
            'logistic': PredictionModel('logistic'),
            'random_forest': PredictionModel('random_forest'),
            'xgboost': PredictionModel('xgboost')
        }
        self.best_model = None
        self.best_model_name = None
    
    def create_purchase_target(self, df):
        """
        Create purchase target variable if not exists
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with purchase_target column
        """
        # Check if purchase-related column exists
        purchase_cols = [col for col in df.columns if 'purchase' in col.lower()]
        
        if len(purchase_cols) > 0:
            # Use existing purchase column
            target_col = purchase_cols[0]
            
            # Convert to binary if needed
            if df[target_col].dtype in ['int64', 'float64']:
                # If numerical, threshold at median
                threshold = df[target_col].median()
                df['purchase_target'] = (df[target_col] > threshold).astype(int)
            else:
                # If categorical, encode
                df['purchase_target'] = (df[target_col] == df[target_col].mode()[0]).astype(int)
        else:
            # Create synthetic target based on spending and income
            income_col = None
            spending_col = None
            
            for col in df.columns:
                if 'income' in col.lower():
                    income_col = col
                if 'spending' in col.lower() or 'spend' in col.lower():
                    spending_col = col
            
            if income_col and spending_col:
                # High income + high spending = likely to purchase
                income_high = df[income_col] > df[income_col].median()
                spending_high = df[spending_col] > df[spending_col].median()
                df['purchase_target'] = ((income_high & spending_high) | 
                                        (spending_high & (df[income_col] > df[income_col].quantile(0.25)))).astype(int)
            else:
                # Random target (for demo purposes)
                print("Creating random purchase target for demonstration")
                df['purchase_target'] = np.random.randint(0, 2, size=len(df))
        
        print(f"Purchase target created: {df['purchase_target'].value_counts().to_dict()}")
        
        return df
    
    def train_all_models(self, df):
        """
        Train all models and select the best one
        
        Args:
            df (pd.DataFrame): Input dataframe with purchase_target
            
        Returns:
            dict: Results from all models
        """
        results = {}
        
        for name, model in self.models.items():
            print(f"\n{'='*60}")
            print(f"Training {name.upper()} model")
            print(f"{'='*60}")
            
            X, y = model.prepare_features(df, 'purchase_target')
            result = model.train(X, y)
            results[name] = result
        
        # Select best model based on test accuracy
        best_name = max(results, key=lambda x: results[x]['test_accuracy'])
        self.best_model_name = best_name
        self.best_model = self.models[best_name]
        
        print(f"\nBest model: {best_name.upper()} (Accuracy: {results[best_name]['test_accuracy']:.3f})")
        
        return results


class ChurnPrediction:
    """Specialized class for churn prediction"""
    
    def __init__(self):
        self.models = {
            'logistic': PredictionModel('logistic'),
            'random_forest': PredictionModel('random_forest'),
            'xgboost': PredictionModel('xgboost')
        }
        self.best_model = None
        self.best_model_name = None
    
    def create_churn_target(self, df):
        """
        Create churn target variable
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with churn_target column
        """
        # Create churn based on recency and frequency
        recency_col = None
        frequency_col = None
        
        for col in df.columns:
            if 'recency' in col.lower():
                recency_col = col
            if 'frequency' in col.lower() or 'visit' in col.lower():
                frequency_col = col
        
        if recency_col and frequency_col:
            # High recency (long time since last visit) + low frequency = churn
            recency_high = df[recency_col] > df[recency_col].quantile(0.75)
            frequency_low = df[frequency_col] < df[frequency_col].quantile(0.25)
            df['churn_target'] = (recency_high & frequency_low).astype(int)
        else:
            # Create based on spending if available
            spending_col = None
            for col in df.columns:
                if 'spending' in col.lower() or 'spend' in col.lower():
                    spending_col = col
                    break
            
            if spending_col:
                # Low spending = potential churn
                df['churn_target'] = (df[spending_col] < df[spending_col].quantile(0.3)).astype(int)
            else:
                # Random target (for demo)
                print("Creating random churn target for demonstration")
                df['churn_target'] = np.random.randint(0, 2, size=len(df))
        
        print(f"Churn target created: {df['churn_target'].value_counts().to_dict()}")
        
        return df
    
    def train_all_models(self, df):
        """
        Train all models and select the best one
        
        Args:
            df (pd.DataFrame): Input dataframe with churn_target
            
        Returns:
            dict: Results from all models
        """
        results = {}
        
        for name, model in self.models.items():
            print(f"\n{'='*60}")
            print(f"Training {name.upper()} model for CHURN prediction")
            print(f"{'='*60}")
            
            X, y = model.prepare_features(df, 'churn_target')
            result = model.train(X, y)
            results[name] = result
        
        # Select best model
        best_name = max(results, key=lambda x: results[x]['test_accuracy'])
        self.best_model_name = best_name
        self.best_model = self.models[best_name]
        
        print(f"\nBest churn model: {best_name.upper()} (Accuracy: {results[best_name]['test_accuracy']:.3f})")
        
        return results


if __name__ == "__main__":
    print("Prediction Module - Ready for use")
