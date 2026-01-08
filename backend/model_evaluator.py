"""
Model Evaluator Module
Comprehensive evaluation and visualization of ML models
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import os


class ModelEvaluator:
    """Class for evaluating and visualizing model performance"""
    
    def __init__(self):
        self.results = {}
    
    def evaluate_model(self, y_true, y_pred, y_proba=None, model_name='Model'):
        """
        Comprehensive model evaluation
        
        Args:
            y_true (array): True labels
            y_pred (array): Predicted labels
            y_proba (array): Prediction probabilities
            model_name (str): Name of the model
            
        Returns:
            dict: Evaluation metrics
        """
        print(f"\nEvaluating {model_name}...")
        
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        # ROC-AUC if probabilities provided
        if y_proba is not None:
            try:
                if len(np.unique(y_true)) == 2:  # Binary classification
                    metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1])
                else:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_proba, multi_class='ovr')
            except Exception as e:
                print(f"Could not calculate ROC-AUC: {str(e)}")
        
        # Print metrics
        print(f"  Accuracy:  {metrics['accuracy']:.3f}")
        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall:    {metrics['recall']:.3f}")
        print(f"  F1-Score:  {metrics['f1_score']:.3f}")
        if 'roc_auc' in metrics:
            print(f"  ROC-AUC:   {metrics['roc_auc']:.3f}")
        
        self.results[model_name] = metrics
        
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred, output_path=None, title='Confusion Matrix'):
        """
        Plot confusion matrix
        
        Args:
            y_true (array): True labels
            y_pred (array): Predicted labels
            output_path (str): Path to save plot
            title (str): Plot title
            
        Returns:
            str: Path to saved plot
        """
        print(f"\nCreating confusion matrix...")
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Create plot
        plt.figure(figsize=(10, 8))
        
        # Use seaborn heatmap
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            cbar=True,
            square=True,
            linewidths=1,
            linecolor='black'
        )
        
        plt.title(title, fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('True Label', fontsize=12, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        if output_path is None:
            output_path = 'confusion_matrix.png'
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Confusion matrix saved to: {output_path}")
        
        return output_path
    
    def plot_roc_curve(self, y_true, y_proba, output_path=None, title='ROC Curve'):
        """
        Plot ROC curve
        
        Args:
            y_true (array): True labels
            y_proba (array): Prediction probabilities
            output_path (str): Path to save plot
            title (str): Plot title
            
        Returns:
            str: Path to saved plot
        """
        print(f"\nCreating ROC curve...")
        
        # Calculate ROC curve
        if len(np.unique(y_true)) == 2:  # Binary classification
            fpr, tpr, thresholds = roc_curve(y_true, y_proba[:, 1])
            roc_auc = auc(fpr, tpr)
            
            # Create plot
            plt.figure(figsize=(10, 8))
            
            plt.plot(
                fpr, tpr,
                color='darkorange',
                lw=2,
                label=f'ROC curve (AUC = {roc_auc:.2f})'
            )
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
            
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
            plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
            plt.title(title, fontsize=16, fontweight='bold', pad=20)
            plt.legend(loc="lower right", fontsize=10)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            # Save plot
            if output_path is None:
                output_path = 'roc_curve.png'
            
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"ROC curve saved to: {output_path}")
            
            return output_path
        else:
            print("ROC curve only available for binary classification")
            return None
    
    def plot_feature_importance(self, feature_importance_df, output_path=None, top_n=10):
        """
        Plot feature importance
        
        Args:
            feature_importance_df (pd.DataFrame): DataFrame with features and importance
            output_path (str): Path to save plot
            top_n (int): Number of top features to show
            
        Returns:
            str: Path to saved plot
        """
        print(f"\nCreating feature importance plot...")
        
        # Get top N features
        top_features = feature_importance_df.head(top_n)
        
        # Create plot
        plt.figure(figsize=(12, 8))
        
        plt.barh(
            range(len(top_features)),
            top_features['importance'],
            color='steelblue',
            edgecolor='black',
            linewidth=0.5
        )
        
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance', fontsize=12, fontweight='bold')
        plt.ylabel('Feature', fontsize=12, fontweight='bold')
        plt.title(f'Top {top_n} Feature Importance', fontsize=16, fontweight='bold', pad=20)
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        if output_path is None:
            output_path = 'feature_importance.png'
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Feature importance plot saved to: {output_path}")
        
        return output_path
    
    def generate_classification_report(self, y_true, y_pred):
        """
        Generate detailed classification report
        
        Args:
            y_true (array): True labels
            y_pred (array): Predicted labels
            
        Returns:
            str: Classification report
        """
        report = classification_report(y_true, y_pred)
        print("\nClassification Report:")
        print(report)
        
        return report
    
    def compare_models(self, output_path=None):
        """
        Compare multiple models
        
        Args:
            output_path (str): Path to save comparison plot
            
        Returns:
            str: Path to saved plot
        """
        if len(self.results) == 0:
            print("No models to compare")
            return None
        
        print(f"\nComparing {len(self.results)} models...")
        
        # Create comparison dataframe
        comparison_df = pd.DataFrame(self.results).T
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        comparison_df.plot(kind='bar', ax=ax, width=0.8)
        
        plt.xlabel('Model', fontsize=12, fontweight='bold')
        plt.ylabel('Score', fontsize=12, fontweight='bold')
        plt.title('Model Comparison', fontsize=16, fontweight='bold', pad=20)
        plt.legend(loc='lower right', fontsize=10)
        plt.xticks(rotation=45, ha='right')
        plt.ylim([0, 1])
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        if output_path is None:
            output_path = 'model_comparison.png'
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Model comparison saved to: {output_path}")
        
        return output_path


if __name__ == "__main__":
    print("Model Evaluator Module - Ready for use")
