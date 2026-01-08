"""
Customer Lifetime Value (CLV) Predictor
Calculates and predicts customer lifetime value using RFM analysis
"""

import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler


class CLVPredictor:
    """Class for calculating and predicting Customer Lifetime Value"""
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.rfm_data = None
        
    def calculate_rfm(self, df):
        """
        Calculate RFM (Recency, Frequency, Monetary) scores
        
        Args:
            df (pd.DataFrame): Customer dataframe
            
        Returns:
            pd.DataFrame: DataFrame with RFM scores
        """
        print("\nCalculating RFM Analysis...")
        
        rfm_df = df.copy()
        
        # Recency: Days since last purchase
        if 'recency_score' in df.columns:
            rfm_df['recency'] = df['recency_score']
        else:
            # Use visit frequency as proxy (higher visits = lower recency)
            visit_col = self._find_column(df, ['visit', 'frequency', 'visits'])
            if visit_col:
                max_visits = df[visit_col].max()
                rfm_df['recency'] = max_visits - df[visit_col]
            else:
                rfm_df['recency'] = np.random.randint(1, 100, size=len(df))
        
        # Frequency: Number of purchases/visits
        freq_col = self._find_column(df, ['purchase_history', 'purchases', 'visit_frequency', 'frequency'])
        if freq_col:
            rfm_df['frequency'] = df[freq_col]
        else:
            rfm_df['frequency'] = np.random.randint(1, 50, size=len(df))
        
        # Monetary: Total spending (income * spending score as proxy)
        income_col = self._find_column(df, ['income', 'annual_income', 'salary'])
        spending_col = self._find_column(df, ['spending', 'spending_score', 'spend'])
        
        if income_col and spending_col:
            # Monetary = (Income * Spending Score) / 1000
            rfm_df['monetary'] = (df[income_col] * df[spending_col]) / 1000
        elif 'customer_value' in df.columns:
            rfm_df['monetary'] = df['customer_value']
        else:
            rfm_df['monetary'] = np.random.randint(100, 10000, size=len(df))
        
        # Calculate RFM scores (1-5 scale)
        rfm_df['r_score'] = pd.qcut(rfm_df['recency'], q=5, labels=[5,4,3,2,1], duplicates='drop')
        rfm_df['f_score'] = pd.qcut(rfm_df['frequency'], q=5, labels=[1,2,3,4,5], duplicates='drop')
        rfm_df['m_score'] = pd.qcut(rfm_df['monetary'], q=5, labels=[1,2,3,4,5], duplicates='drop')
        
        # Convert to numeric
        rfm_df['r_score'] = pd.to_numeric(rfm_df['r_score'])
        rfm_df['f_score'] = pd.to_numeric(rfm_df['f_score'])
        rfm_df['m_score'] = pd.to_numeric(rfm_df['m_score'])
        
        # Calculate RFM combined score
        rfm_df['rfm_score'] = rfm_df['r_score'] + rfm_df['f_score'] + rfm_df['m_score']
        
        self.rfm_data = rfm_df
        
        print(f"RFM Analysis Complete!")
        print(f"  Average Recency: {rfm_df['recency'].mean():.2f}")
        print(f"  Average Frequency: {rfm_df['frequency'].mean():.2f}")
        print(f"  Average Monetary: {rfm_df['monetary'].mean():.2f}")
        
        return rfm_df
    
    def calculate_clv(self, df, time_horizon_months=12):
        """
        Calculate Customer Lifetime Value
        
        Formula: CLV = (Avg Purchase Value × Purchase Frequency × Customer Lifespan) / Churn Rate
        
        Args:
            df (pd.DataFrame): DataFrame with RFM scores
            time_horizon_months (int): Prediction horizon in months
            
        Returns:
            pd.DataFrame: DataFrame with CLV column
        """
        print(f"\nCalculating CLV (Time Horizon: {time_horizon_months} months)...")
        
        if self.rfm_data is None:
            df = self.calculate_rfm(df)
        else:
            df = self.rfm_data
        
        # Average Purchase Value (from monetary)
        avg_purchase_value = df['monetary'] / df['frequency']
        avg_purchase_value = avg_purchase_value.fillna(df['monetary'].mean())
        
        # Purchase Frequency (per month)
        purchase_frequency_monthly = df['frequency'] / 12  # Assuming annual data
        
        # Customer Lifespan (estimated from recency)
        # Lower recency = longer lifespan
        max_recency = df['recency'].max()
        customer_lifespan_months = ((max_recency - df['recency']) / max_recency) * 36 + 12
        customer_lifespan_months = customer_lifespan_months.clip(lower=6, upper=60)
        
        # Churn Rate (estimated from RFM score)
        # Higher RFM = lower churn
        churn_rate = 1 - (df['rfm_score'] / 15)  # Max RFM score is 15
        churn_rate = churn_rate.clip(lower=0.1, upper=0.9)
        
        # Calculate CLV
        df['clv'] = (avg_purchase_value * purchase_frequency_monthly * 
                     customer_lifespan_months) / (1 + churn_rate)
        
        # Normalize CLV to reasonable range
        df['clv'] = df['clv'].clip(lower=0, upper=df['clv'].quantile(0.99))
        
        print(f"CLV Calculation Complete!")
        print(f"  Average CLV: ${df['clv'].mean():.2f}")
        print(f"  Median CLV: ${df['clv'].median():.2f}")
        print(f"  Max CLV: ${df['clv'].max():.2f}")
        
        return df
    
    def segment_by_clv(self, df):
        """
        Segment customers based on CLV
        
        Args:
            df (pd.DataFrame): DataFrame with CLV
            
        Returns:
            dict: CLV segments with statistics
        """
        print("\nSegmenting customers by CLV...")
        
        if 'clv' not in df.columns:
            df = self.calculate_clv(df)
        
        # Define CLV segments
        q33 = df['clv'].quantile(0.33)
        q66 = df['clv'].quantile(0.66)
        
        df['clv_segment'] = pd.cut(
            df['clv'],
            bins=[0, q33, q66, df['clv'].max()],
            labels=['Low CLV', 'Medium CLV', 'High CLV']
        )
        
        # Calculate segment statistics
        segments = {}
        for segment in ['Low CLV', 'Medium CLV', 'High CLV']:
            segment_data = df[df['clv_segment'] == segment]
            segments[segment] = {
                'count': len(segment_data),
                'percentage': (len(segment_data) / len(df)) * 100,
                'avg_clv': segment_data['clv'].mean(),
                'total_clv': segment_data['clv'].sum(),
                'avg_rfm_score': segment_data['rfm_score'].mean()
            }
            
            print(f"\n  {segment}:")
            print(f"    Customers: {segments[segment]['count']} ({segments[segment]['percentage']:.1f}%)")
            print(f"    Avg CLV: ${segments[segment]['avg_clv']:.2f}")
            print(f"    Total CLV: ${segments[segment]['total_clv']:.2f}")
        
        return segments, df
    
    def predict_future_clv(self, df):
        """
        Train a model to predict future CLV
        
        Args:
            df (pd.DataFrame): DataFrame with features
            
        Returns:
            dict: Prediction results
        """
        print("\nTraining CLV Prediction Model...")
        
        if 'clv' not in df.columns:
            df = self.calculate_clv(df)
        
        # Select features for prediction
        feature_cols = ['recency', 'frequency', 'monetary', 'r_score', 'f_score', 'm_score']
        
        # Add additional features if available
        if 'customer_value' in df.columns:
            feature_cols.append('customer_value')
        if 'engagement_level_encoded' in df.columns:
            feature_cols.append('engagement_level_encoded')
        
        # Filter features that exist
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        X = df[feature_cols]
        y = df['clv']
        
        # Train model
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.model.fit(X, y)
        
        # Make predictions
        predictions = self.model.predict(X)
        
        # Calculate metrics
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        
        mae = mean_absolute_error(y, predictions)
        rmse = np.sqrt(mean_squared_error(y, predictions))
        r2 = r2_score(y, predictions)
        
        print(f"CLV Prediction Model Trained!")
        print(f"  MAE: ${mae:.2f}")
        print(f"  RMSE: ${rmse:.2f}")
        print(f"  R² Score: {r2:.3f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\n  Top Features:")
        for idx, row in feature_importance.head(3).iterrows():
            print(f"    {row['feature']}: {row['importance']:.3f}")
        
        return {
            'mae': float(mae),
            'rmse': float(rmse),
            'r2_score': float(r2),
            'feature_importance': feature_importance.to_dict('records')
        }
    
    def get_top_customers(self, df, n=10):
        """
        Get top N customers by CLV
        
        Args:
            df (pd.DataFrame): DataFrame with CLV
            n (int): Number of top customers
            
        Returns:
            pd.DataFrame: Top customers
        """
        if 'clv' not in df.columns:
            df = self.calculate_clv(df)
        
        top_customers = df.nlargest(n, 'clv')[['clv', 'rfm_score', 'recency', 'frequency', 'monetary']]
        
        return top_customers
    
    def _find_column(self, df, keywords):
        """Helper function to find column by keywords"""
        for keyword in keywords:
            for col in df.columns:
                if keyword in col.lower():
                    return col
        return None


if __name__ == "__main__":
    print("CLV Predictor Module - Ready for use")
