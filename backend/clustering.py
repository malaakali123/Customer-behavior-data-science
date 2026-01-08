"""
Clustering Module
Performs customer segmentation using K-Means and DBSCAN
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os


class CustomerSegmentation:
    """Class for customer clustering and segmentation"""
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.labels = None
        self.n_clusters = None
        
    def find_optimal_clusters(self, df, max_k=10, method='elbow'):
        """
        Find optimal number of clusters using elbow method and silhouette analysis
        
        Args:
            df (pd.DataFrame): Input features for clustering
            max_k (int): Maximum number of clusters to test
            method (str): Method to use ('elbow' or 'silhouette')
            
        Returns:
            int: Optimal number of clusters
        """
        print(f"\nFinding optimal number of clusters (max_k={max_k})...")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(df)
        
        inertias = []
        silhouette_scores = []
        K_range = range(2, max_k + 1)
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            
            inertias.append(kmeans.inertia_)
            score = silhouette_score(X_scaled, kmeans.labels_)
            silhouette_scores.append(score)
            
            print(f"  k={k}: Inertia={kmeans.inertia_:.2f}, Silhouette={score:.3f}")
        
        if method == 'elbow':
            # Find elbow point using rate of change
            deltas = np.diff(inertias)
            elbow_point = np.argmax(deltas) + 2  # +2 because we start from k=2
            optimal_k = elbow_point
        else:
            # Use silhouette score
            optimal_k = K_range[np.argmax(silhouette_scores)]
        
        print(f"Optimal clusters: {optimal_k}")
        
        self.n_clusters = optimal_k
        return optimal_k, inertias, silhouette_scores
    
    def perform_kmeans(self, df, n_clusters=None):
        """
        Perform K-Means clustering
        
        Args:
            df (pd.DataFrame): Input features
            n_clusters (int): Number of clusters (None = auto-detect)
            
        Returns:
            np.array: Cluster labels
        """
        print(f"\nPerforming K-Means Clustering...")
        
        # Auto-detect optimal clusters if not provided
        if n_clusters is None:
            n_clusters, _, _ = self.find_optimal_clusters(df)
        
        self.n_clusters = n_clusters
        
        # Scale features
        X_scaled = self.scaler.fit_transform(df)
        
        # Fit K-Means
        self.model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.labels = self.model.fit_predict(X_scaled)
        
        print(f"K-Means completed with {n_clusters} clusters")
        
        # Print cluster distribution
        unique, counts = np.unique(self.labels, return_counts=True)
        for cluster, count in zip(unique, counts):
            print(f"   Cluster {cluster}: {count} customers ({count/len(self.labels)*100:.1f}%)")
        
        return self.labels
    
    def perform_dbscan(self, df, eps=0.5, min_samples=5):
        """
        Perform DBSCAN clustering (density-based)
        
        Args:
            df (pd.DataFrame): Input features
            eps (float): Maximum distance between samples
            min_samples (int): Minimum samples in neighborhood
            
        Returns:
            np.array: Cluster labels (-1 = outlier)
        """
        print(f"\nPerforming DBSCAN Clustering...")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(df)
        
        # Fit DBSCAN
        self.model = DBSCAN(eps=eps, min_samples=min_samples)
        self.labels = self.model.fit_predict(X_scaled)
        
        # Count clusters (excluding outliers)
        n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        n_outliers = list(self.labels).count(-1)
        
        print(f"DBSCAN completed:")
        print(f"   Clusters found: {n_clusters}")
        print(f"   Outliers: {n_outliers} ({n_outliers/len(self.labels)*100:.1f}%)")
        
        return self.labels
    
    def evaluate_clustering(self, df, labels=None):
        """
        Evaluate clustering quality using multiple metrics
        
        Args:
            df (pd.DataFrame): Input features
            labels (np.array): Cluster labels (None = use self.labels)
            
        Returns:
            dict: Dictionary of evaluation metrics
        """
        if labels is None:
            labels = self.labels
        
        if labels is None:
            raise Exception("No clustering performed yet")
        
        print(f"\nEvaluating Clustering Quality...")
        
        # Scale features
        X_scaled = self.scaler.transform(df)
        
        # Calculate metrics
        metrics = {}
        
        # Silhouette Score (higher is better, range: -1 to 1)
        if len(set(labels)) > 1:  # Need at least 2 clusters
            sil_score = silhouette_score(X_scaled, labels)
            metrics['silhouette_score'] = sil_score
            print(f"  Silhouette Score: {sil_score:.3f}")
        
        # Davies-Bouldin Index (lower is better)
        if len(set(labels)) > 1:
            db_score = davies_bouldin_score(X_scaled, labels)
            metrics['davies_bouldin_score'] = db_score
            print(f"  Davies-Bouldin Index: {db_score:.3f}")
        
        # Inertia (for K-Means only)
        if hasattr(self.model, 'inertia_'):
            metrics['inertia'] = self.model.inertia_
            print(f"  Inertia: {self.model.inertia_:.2f}")
        
        # Cluster sizes
        unique, counts = np.unique(labels, return_counts=True)
        metrics['cluster_sizes'] = dict(zip([int(x) for x in unique], [int(x) for x in counts]))
        
        print("Evaluation complete")
        
        return metrics
    
    def visualize_clusters(self, df, labels=None, output_path=None):
        """
        Create visualization of clusters (2D scatter plot)
        
        Args:
            df (pd.DataFrame): Input features
            labels (np.array): Cluster labels
            output_path (str): Path to save plot
            
        Returns:
            str: Path to saved plot
        """
        if labels is None:
            labels = self.labels
        
        print(f"\nCreating cluster visualization...")
        
        # Use first two features for 2D plot
        if df.shape[1] >= 2:
            x_col = df.columns[0]
            y_col = df.columns[1]
        else:
            print("Need at least 2 features for visualization")
            return None
        
        # Create plot
        plt.figure(figsize=(12, 8))
        
        # Create scatter plot
        scatter = plt.scatter(
            df[x_col],
            df[y_col],
            c=labels,
            cmap='viridis',
            s=100,
            alpha=0.6,
            edgecolors='black',
            linewidth=0.5
        )
        
        # Add cluster centers if K-Means
        if hasattr(self.model, 'cluster_centers_'):
            centers = self.scaler.inverse_transform(self.model.cluster_centers_)
            plt.scatter(
                centers[:, 0],
                centers[:, 1],
                c='red',
                s=300,
                alpha=0.8,
                marker='X',
                edgecolors='black',
                linewidth=2,
                label='Centroids'
            )
        
        plt.xlabel(x_col.replace('_', ' ').title(), fontsize=12, fontweight='bold')
        plt.colorbar(scatter, label='Cluster')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        if output_path is None:
            output_path = 'cluster_visualization.png'
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Visualization saved to: {output_path}")
        
        return output_path
    
    def get_cluster_profiles(self, df, labels=None):
        """
        Get statistical profiles for each cluster
        
        Args:
            df (pd.DataFrame): Input features
            labels (np.array): Cluster labels
            
        Returns:
            dict: Cluster profiles with statistics
        """
        if labels is None:
            labels = self.labels
        
        print(f"\nGenerating Cluster Profiles...")
        
        df_with_clusters = df.copy()
        df_with_clusters['cluster'] = labels
        
        profiles = {}
        
        for cluster in sorted(df_with_clusters['cluster'].unique()):
            cluster_data = df_with_clusters[df_with_clusters['cluster'] == cluster]
            
            profile = {
                'size': len(cluster_data),
                'percentage': len(cluster_data) / len(df_with_clusters) * 100,
                'statistics': cluster_data.drop('cluster', axis=1).describe().to_dict()
            }
            
            profiles[int(cluster)] = profile
            
            print(f"\n  Cluster {cluster}:")
            print(f"    Size: {profile['size']} ({profile['percentage']:.1f}%)")
            print(f"    Mean values: {cluster_data.drop('cluster', axis=1).mean().to_dict()}")
        
        return profiles
    
    def assign_cluster_names(self, df, labels=None):
        """
        Assign meaningful names to clusters based on characteristics
        
        Args:
            df (pd.DataFrame): Input features
            labels (np.array): Cluster labels
            
        Returns:
            dict: Mapping of cluster number to name
        """
        if labels is None:
            labels = self.labels
        
        df_with_clusters = df.copy()
        df_with_clusters['cluster'] = labels
        
        cluster_names = {}
        
        # Analyze each cluster
        for cluster in sorted(df_with_clusters['cluster'].unique()):
            cluster_data = df_with_clusters[df_with_clusters['cluster'] == cluster]
            means = cluster_data.drop('cluster', axis=1).mean()
            
            # Simple heuristic for naming
            # You can customize this based on your specific features
            if len(means) >= 2:
                # Assume first column is income-related, second is spending-related
                income_score = means.iloc[0] if len(means) > 0 else 0
                spending_score = means.iloc[1] if len(means) > 1 else 0
                
                # Normalize scores for comparison
                income_percentile = (income_score - df.iloc[:, 0].min()) / (df.iloc[:, 0].max() - df.iloc[:, 0].min())
                spending_percentile = (spending_score - df.iloc[:, 1].min()) / (df.iloc[:, 1].max() - df.iloc[:, 1].min())
                
                if income_percentile > 0.7 and spending_percentile > 0.7:
                    name = "High-Value Customers"
                elif income_percentile > 0.7 and spending_percentile < 0.3:
                    name = "At-Risk Customers"
                elif income_percentile < 0.3 and spending_percentile < 0.3:
                    name = "Low-Value Customers"
                else:
                    name = "Medium-Value Customers"
            else:
                name = f"Cluster {cluster}"
            
            cluster_names[int(cluster)] = name
        
        print(f"\nCluster names assigned:")
        for cluster, name in cluster_names.items():
            print(f"   Cluster {cluster}: {name}")
        
        return cluster_names


if __name__ == "__main__":
    print("Clustering Module - Ready for use")
