"""
Explainability Module
Provides model interpretability using SHAP (SHapley Additive exPlanations)
"""

import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import os


class ModelExplainer:
    """Class for explaining ML model predictions using SHAP"""
    
    def __init__(self):
        self.explainer = None
        self.shap_values = None
        
    def explain_model(self, model, X, model_type='tree'):
        """
        Generate SHAP explanations for a model
        
        Args:
            model: Trained ML model
            X (pd.DataFrame): Feature data
            model_type (str): Type of model ('tree', 'linear', 'deep')
            
        Returns:
            dict: SHAP values and explanations
        """
        print(f"\nGenerating SHAP explanations for {model_type} model...")
        
        try:
            # Create appropriate explainer based on model type
            if model_type == 'tree':
                self.explainer = shap.TreeExplainer(model)
            elif model_type == 'linear':
                self.explainer = shap.LinearExplainer(model, X)
            else:
                # Use KernelExplainer as fallback (slower but works for any model)
                self.explainer = shap.KernelExplainer(model.predict, shap.sample(X, 100))
            
            # Calculate SHAP values
            self.shap_values = self.explainer.shap_values(X)
            
            # Handle multi-output models (classification)
            if isinstance(self.shap_values, list):
                # For binary classification, use positive class
                self.shap_values = self.shap_values[1] if len(self.shap_values) == 2 else self.shap_values[0]
            
            print(f"SHAP values calculated successfully!")
            print(f"  Shape: {self.shap_values.shape}")
            
            return {
                'shap_values': self.shap_values,
                'feature_names': X.columns.tolist(),
                'base_value': self.explainer.expected_value if hasattr(self.explainer, 'expected_value') else 0
            }
            
        except Exception as e:
            print(f"Error generating SHAP explanations: {str(e)}")
            return None
    
    def get_feature_importance(self, X):
        """
        Get global feature importance from SHAP values
        
        Args:
            X (pd.DataFrame): Feature data
            
        Returns:
            pd.DataFrame: Feature importance scores (or None if SHAP values missing)
        """
        if self.shap_values is None:
            print("⚠️ SHAP values missing. Cannot calculate feature importance.")
            return None
        
        # Calculate mean absolute SHAP values for each feature
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': np.abs(self.shap_values).mean(axis=0)
        }).sort_values('importance', ascending=False)
        
        return feature_importance
    
    def plot_summary(self, X, output_path=None):
        """
        Create SHAP summary plot
        
        Args:
            X (pd.DataFrame): Feature data
            output_path (str): Path to save plot
            
        Returns:
            str: Path to saved plot
        """
        if self.shap_values is None:
            raise Exception("SHAP values not calculated. Run explain_model() first.")
        
        print("\nCreating SHAP summary plot...")
        
        plt.figure(figsize=(12, 8))
        shap.summary_plot(self.shap_values, X, show=False)
        plt.tight_layout()
        
        if output_path is None:
            output_path = 'shap_summary.png'
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Summary plot saved to: {output_path}")
        
        return output_path
    
    def plot_feature_importance(self, X, output_path=None, top_n=10):
        """
        Create feature importance bar plot
        
        Args:
            X (pd.DataFrame): Feature data
            output_path (str): Path to save plot
            top_n (int): Number of top features to show
            
        Returns:
            str: Path to saved plot
        """
        if self.shap_values is None:
            raise Exception("SHAP values not calculated. Run explain_model() first.")
        
        print(f"\nCreating feature importance plot (top {top_n})...")
        
        plt.figure(figsize=(10, 6))
        shap.summary_plot(self.shap_values, X, plot_type="bar", show=False, max_display=top_n)
        plt.tight_layout()
        
        if output_path is None:
            output_path = 'shap_importance.png'
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Feature importance plot saved to: {output_path}")
        
        return output_path
    
    def plot_dependence(self, X, feature_name, output_path=None):
        """
        Create SHAP dependence plot for a specific feature
        
        Args:
            X (pd.DataFrame): Feature data
            feature_name (str): Feature to analyze
            output_path (str): Path to save plot
            
        Returns:
            str: Path to saved plot
        """
        if self.shap_values is None:
            raise Exception("SHAP values not calculated. Run explain_model() first.")
        
        print(f"\nCreating dependence plot for: {feature_name}...")
        
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(feature_name, self.shap_values, X, show=False)
        plt.tight_layout()
        
        if output_path is None:
            output_path = f'shap_dependence_{feature_name}.png'
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Dependence plot saved to: {output_path}")
        
        return output_path
    
    def explain_prediction(self, model, X, instance_index=0):
        """
        Explain a single prediction using SHAP force plot
        
        Args:
            model: Trained model
            X (pd.DataFrame): Feature data
            instance_index (int): Index of instance to explain
            
        Returns:
            dict: Explanation for the instance
        """
        if self.shap_values is None:
            raise Exception("SHAP values not calculated. Run explain_model() first.")
        
        print(f"\nExplaining prediction for instance {instance_index}...")
        
        instance_shap = self.shap_values[instance_index]
        instance_features = X.iloc[instance_index]
        
        # Get top contributing features
        feature_contributions = pd.DataFrame({
            'feature': X.columns,
            'value': instance_features.values,
            'shap_value': instance_shap
        }).sort_values('shap_value', key=abs, ascending=False)
        
        print(f"\nTop 5 Contributing Features:")
        for idx, row in feature_contributions.head(5).iterrows():
            direction = "increases" if row['shap_value'] > 0 else "decreases"
            print(f"  {row['feature']} = {row['value']:.2f} -> {direction} prediction by {abs(row['shap_value']):.4f}")
        
        return {
            'instance_index': instance_index,
            'feature_contributions': feature_contributions.to_dict('records'),
            'base_value': self.explainer.expected_value if hasattr(self.explainer, 'expected_value') else 0,
            'prediction_value': instance_shap.sum() + (self.explainer.expected_value if hasattr(self.explainer, 'expected_value') else 0)
        }
    
    def get_explanation_summary(self, X):
        """
        Get a summary of model explanations
        
        Args:
            X (pd.DataFrame): Feature data
            
        Returns:
            dict: Summary statistics
        """
        if self.shap_values is None:
            raise Exception("SHAP values not calculated. Run explain_model() first.")
        
        feature_importance = self.get_feature_importance(X)
        
        summary = {
            'total_features': len(X.columns),
            'top_feature': feature_importance.iloc[0]['feature'],
            'top_feature_importance': float(feature_importance.iloc[0]['importance']),
            'feature_importance_distribution': {
                'mean': float(feature_importance['importance'].mean()),
                'std': float(feature_importance['importance'].std()),
                'max': float(feature_importance['importance'].max()),
                'min': float(feature_importance['importance'].min())
            },
            'all_features': feature_importance.to_dict('records')
        }
        
        return summary


if __name__ == "__main__":
    print("Model Explainer Module - Ready for use")
