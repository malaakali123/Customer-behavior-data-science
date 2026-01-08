"""
Flask Backend Application
Main API server for Customer Behavior Prediction Web App
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import pandas as pd
import json
from datetime import datetime
import traceback

# Import our custom modules
from data_processor import DataProcessor, quick_clean
from feature_engineering import FeatureEngineer
from clustering import CustomerSegmentation
from prediction import PurchasePrediction, ChurnPrediction
from model_evaluator import ModelEvaluator
from clv_predictor import CLVPredictor
from explainability import ModelExplainer

# Initialize Flask app with static folder configuration
app = Flask(__name__, 
            static_folder='../frontend',
            static_url_path='')
CORS(app)  # Enable CORS for frontend

# Configuration
UPLOAD_FOLDER = os.path.join('..', 'data', 'uploads')
PROCESSED_FOLDER = os.path.join('..', 'data', 'processed')
MODELS_FOLDER = os.path.join('..', 'models', 'saved_models')
STATIC_FOLDER = os.path.join('..', 'static', 'images')
ALLOWED_EXTENSIONS = {'csv'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create folders if they don't exist
for folder in [UPLOAD_FOLDER, PROCESSED_FOLDER, MODELS_FOLDER, STATIC_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# Global storage for analysis results (in production, use a database)
analysis_results = {}


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Serve the upload page"""
    return app.send_static_file('index.html')


@app.route('/dashboard')
def dashboard():
    """Serve the dashboard page"""
    return app.send_static_file('dashboard.html')




@app.route('/upload', methods=['POST'])
def upload_file():
    """
    Handle file upload
    Returns: JSON with file_id
    """
    try:
        # Check if file is in request
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check if file is allowed
        if not allowed_file(file.filename):
            return jsonify({'error': 'Only CSV files are allowed'}), 400
        
        # Save file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        file_id = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file_id)
        
        file.save(filepath)
        
        print(f"File uploaded: {file_id}")
        
        return jsonify({
            'success': True,
            'file_id': file_id,
            'filename': filename,
            'message': 'File uploaded successfully'
        }), 200
        
    except Exception as e:
        print(f"Upload error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/analyze', methods=['POST'])
def analyze_data():
    """
    Analyze uploaded data
    Performs complete ML pipeline: cleaning, feature engineering, clustering, prediction
    """
    try:
        data = request.get_json()
        file_id = data.get('file_id')
        
        if not file_id:
            return jsonify({'error': 'No file_id provided'}), 400
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file_id)
        
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404
        
        print(f"\n{'='*80}")
        print(f"Starting Analysis Pipeline for: {file_id}")
        print(f"{'='*80}")
        
        # Step 1: Load and Clean Data
        print("\nSTEP 1: Data Loading and Cleaning")
        processor = DataProcessor()
        df = processor.load_data(filepath)
        df = processor.handle_missing_values()
        df = processor.convert_data_types()
        df = processor.remove_outliers()
        
        # Save cleaned data
        cleaned_path = os.path.join(PROCESSED_FOLDER, f"cleaned_{file_id}")
        processor.save_processed_data(cleaned_path)
        
        # Step 2: Feature Engineering
        print("\nSTEP 2: Feature Engineering")
        engineer = FeatureEngineer()
        df = engineer.create_all_features(df)
        
        # Step 3: Customer Segmentation (Clustering)
        print("\nSTEP 3: Customer Segmentation")
        clustering_features = engineer.get_features_for_clustering(df)
        
        segmentation = CustomerSegmentation()
        labels = segmentation.perform_kmeans(clustering_features, n_clusters=4)
        
        # Add cluster labels to dataframe
        df['cluster'] = labels
        
        # Evaluate clustering
        cluster_metrics = segmentation.evaluate_clustering(clustering_features)
        
        # Get cluster profiles
        cluster_profiles = segmentation.get_cluster_profiles(clustering_features)
        cluster_names = segmentation.assign_cluster_names(clustering_features)
        
        # Visualize clusters
        cluster_viz_path = os.path.join(STATIC_FOLDER, f"clusters_{file_id}.png")
        segmentation.visualize_clusters(clustering_features, output_path=cluster_viz_path)
        
        # Step 4: Purchase Prediction
        print("\nSTEP 4: Purchase Prediction")
        purchase_predictor = PurchasePrediction()
        df = purchase_predictor.create_purchase_target(df)
        purchase_results = purchase_predictor.train_all_models(df)
        
        # Step 5: Churn Prediction
        print("\nSTEP 5: Churn Prediction")
        churn_predictor = ChurnPrediction()
        df = churn_predictor.create_churn_target(df)
        churn_results = churn_predictor.train_all_models(df)
        
        # Step 6: Customer Lifetime Value (CLV) Analysis
        print("\nSTEP 6: Customer Lifetime Value Analysis")
        clv_predictor = CLVPredictor()
        df = clv_predictor.calculate_rfm(df)
        df = clv_predictor.calculate_clv(df)
        clv_segments, df = clv_predictor.segment_by_clv(df)
        clv_prediction_results = clv_predictor.predict_future_clv(df)
        top_customers = clv_predictor.get_top_customers(df, n=10)
        
        # Step 7: Model Explainability (SHAP)
        print("\nSTEP 7: Model Explainability Analysis")
        explainer = ModelExplainer()
        purchase_feature_importance = None
        shap_summary_file = None
        shap_importance_file = None
        
        try:
            # Determine model type for SHAP
            best_model_obj = purchase_predictor.best_model
            m_type = 'tree' if best_model_obj.model_type in ['random_forest', 'xgboost'] else 'linear'
            
            # Explain purchase prediction model
            purchase_model = best_model_obj.model
            X_purchase, _ = best_model_obj.prepare_features(df, 'purchase_target')
            
            # Note: SHAP needs data to be scaled if the model was trained on scaled data
            X_purchase_scaled = pd.DataFrame(
                best_model_obj.scaler.transform(X_purchase), 
                columns=X_purchase.columns
            )
            
            shap_result = explainer.explain_model(purchase_model, X_purchase_scaled, model_type=m_type)
            
            if shap_result:
                purchase_feature_importance = explainer.get_feature_importance(X_purchase_scaled)
                
                # Save SHAP visualizations
                shap_summary_file = f"shap_summary_{file_id}.png"
                shap_importance_file = f"shap_importance_{file_id}.png"
                explainer.plot_summary(X_purchase_scaled, output_path=os.path.join(STATIC_FOLDER, shap_summary_file))
                explainer.plot_feature_importance(X_purchase_scaled, output_path=os.path.join(STATIC_FOLDER, shap_importance_file))
                print("SHAP analysis completed successfully")
            else:
                print("SHAP analysis skipped: Could not generate explanations")
        except Exception as e:
            print(f"SHAP analysis failed (skipping): {str(e)}")
            # Don't crash the whole analysis if SHAP fails
        
        # Step 8: Generate Insights
        print("\nSTEP 8: Generating Insights")
        
        # Calculate key metrics
        total_customers = len(df)
        n_clusters = len(cluster_profiles)
        
        # High-value customers (top cluster by customer_value if available)
        if 'customer_value' in df.columns:
            high_value_threshold = df['customer_value'].quantile(0.75)
            high_value_customers = len(df[df['customer_value'] > high_value_threshold])
            high_value_pct = (high_value_customers / total_customers) * 100
        else:
            high_value_customers = total_customers // 4
            high_value_pct = 25.0
        
        # At-risk customers (predicted to churn)
        at_risk_customers = df['churn_target'].sum()
        at_risk_pct = (at_risk_customers / total_customers) * 100
        
        # Purchase probability
        purchase_likely = df['purchase_target'].sum()
        purchase_pct = (purchase_likely / total_customers) * 100
        
        # Prepare results
        results = {
            'file_id': file_id,
            'timestamp': datetime.now().isoformat(),
            'summary': {
                'total_customers': int(total_customers),
                'n_clusters': int(n_clusters),
                'high_value_customers': int(high_value_customers),
                'high_value_percentage': float(high_value_pct),
                'at_risk_customers': int(at_risk_customers),
                'at_risk_percentage': float(at_risk_pct),
                'purchase_likely': int(purchase_likely),
                'purchase_percentage': float(purchase_pct)
            },
            'clustering': {
                'metrics': {k: float(v) if isinstance(v, (int, float)) else v 
                           for k, v in cluster_metrics.items()},
                'profiles': {str(k): {
                    'size': int(v['size']),
                    'percentage': float(v['percentage'])
                } for k, v in cluster_profiles.items()},
                'names': {str(k): v for k, v in cluster_names.items()},
                'visualization': f"clusters_{file_id}.png"
            },
            'purchase_prediction': {
                'best_model': purchase_predictor.best_model_name,
                'results': {k: {key: float(val) for key, val in v.items()} 
                           for k, v in purchase_results.items()}
            },
            'churn_prediction': {
                'best_model': churn_predictor.best_model_name,
                'results': {k: {key: float(val) for key, val in v.items()} 
                           for k, v in churn_results.items()}
            },
            'clv_analysis': {
                'segments': {k: {
                    'count': int(v['count']),
                    'percentage': float(v['percentage']),
                    'avg_clv': float(v['avg_clv']),
                    'total_clv': float(v['total_clv'])
                } for k, v in clv_segments.items()},
                'prediction_metrics': clv_prediction_results,
                'top_customers': top_customers.to_dict('records'),
                'avg_clv': float(df['clv'].mean()),
                'total_clv': float(df['clv'].sum())
            },
            'explainability': {
                'feature_importance': purchase_feature_importance.head(10).to_dict('records') if purchase_feature_importance is not None else [],
                'shap_summary_plot': shap_summary_file,
                'shap_importance_plot': shap_importance_file
            }
        }
        
        # Store results
        analysis_results[file_id] = results
        
        # Save results to JSON
        results_path = os.path.join(PROCESSED_FOLDER, f"results_{file_id}.json")
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n{'='*80}")
        print(f"Analysis Complete!")
        print(f"{'='*80}")
        
        return jsonify(results), 200
        
    except Exception as e:
        print(f"\nAnalysis Error: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


@app.route('/results/<file_id>', methods=['GET'])
def get_results(file_id):
    """
    Get analysis results for a specific file
    """
    try:
        # Check in-memory storage
        if file_id in analysis_results:
            return jsonify(analysis_results[file_id]), 200
        
        # Check file storage
        results_path = os.path.join(PROCESSED_FOLDER, f"results_{file_id}.json")
        if os.path.exists(results_path):
            with open(results_path, 'r', encoding='utf-8') as f:
                results = json.load(f)
            return jsonify(results), 200
        
        return jsonify({'error': 'Results not found'}), 404
        
    except Exception as e:
        print(f"Error retrieving results: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat()
    }), 200


if __name__ == '__main__':
    print("\n" + "="*80)
    print("Customer Behavior Prediction API Server")
    print("="*80)
    print(f"Upload folder: {UPLOAD_FOLDER}")
    print(f"Processed folder: {PROCESSED_FOLDER}")
    print(f"Models folder: {MODELS_FOLDER}")
    print(f"Static folder: {STATIC_FOLDER}")
    print("="*80)
    print("Starting server on http://localhost:5000")
    print("="*80 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
