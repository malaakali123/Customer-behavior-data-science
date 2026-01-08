/**
 * Dashboard JavaScript
 * Fetches and displays analysis results
 */

// API Configuration
const API_BASE_URL = 'http://localhost:5000';

// Get file_id from localStorage
const fileId = localStorage.getItem('current_file_id');

// DOM Elements
const loadingState = document.getElementById('loadingState');
const dashboardContent = document.getElementById('dashboardContent');

// Initialize dashboard
document.addEventListener('DOMContentLoaded', () => {
    if (!fileId) {
        alert('No analysis found. Please upload a file first.');
        window.location.href = 'index.html';
        return;
    }

    loadDashboard();
});

/**
 * Load dashboard data
 */
async function loadDashboard() {
    try {
        const response = await fetch(`${API_BASE_URL}/results/${fileId}`);

        if (!response.ok) {
            throw new Error('Failed to load results');
        }

        const data = await response.json();

        // Populate dashboard
        populateSummaryStats(data.summary);
        populateModelMetrics(data);

        // Hide loading, show content
        loadingState.classList.add('hidden');
        dashboardContent.classList.remove('hidden');

        // Initialize charts (charts.js will handle this)
        window.analysisData = data;
        initializeCharts(data);

    } catch (error) {
        console.error('Error loading dashboard:', error);
        alert('Failed to load dashboard. Please try again.');
        window.location.href = 'index.html';
    }
}

/**
 * Populate summary statistics
 */
function populateSummaryStats(summary) {
    document.getElementById('totalCustomers').textContent = summary.total_customers.toLocaleString();
    document.getElementById('numSegments').textContent = summary.n_clusters;
    document.getElementById('highValuePct').textContent = summary.high_value_percentage.toFixed(1) + '%';
    document.getElementById('atRiskPct').textContent = summary.at_risk_percentage.toFixed(1) + '%';
}

/**
 * Populate model performance metrics
 */
function populateModelMetrics(data) {
    // Purchase Model
    const purchaseModel = data.purchase_prediction.best_model;
    const purchaseResults = data.purchase_prediction.results[purchaseModel];

    document.getElementById('purchaseBestModel').textContent = purchaseModel.toUpperCase();
    document.getElementById('purchaseAccuracy').textContent = (purchaseResults.test_accuracy * 100).toFixed(1) + '%';
    document.getElementById('purchasePrecision').textContent = (purchaseResults.precision * 100).toFixed(1) + '%';
    document.getElementById('purchaseF1').textContent = (purchaseResults.f1_score * 100).toFixed(1) + '%';

    // Churn Model
    const churnModel = data.churn_prediction.best_model;
    const churnResults = data.churn_prediction.results[churnModel];

    document.getElementById('churnBestModel').textContent = churnModel.toUpperCase();
    document.getElementById('churnAccuracy').textContent = (churnResults.test_accuracy * 100).toFixed(1) + '%';
    document.getElementById('churnPrecision').textContent = (churnResults.precision * 100).toFixed(1) + '%';
    document.getElementById('churnF1').textContent = (churnResults.f1_score * 100).toFixed(1) + '%';

    // Clustering Metrics
    const clusterMetrics = data.clustering.metrics;

    if (clusterMetrics.silhouette_score) {
        document.getElementById('silhouetteScore').textContent = clusterMetrics.silhouette_score.toFixed(3);
    }

    if (clusterMetrics.davies_bouldin_score) {
        document.getElementById('daviesBouldin').textContent = clusterMetrics.davies_bouldin_score.toFixed(3);
    }

    document.getElementById('numClusters').textContent = data.summary.n_clusters;
}

console.log('Dashboard initialized');
