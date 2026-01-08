/**
 * Charts JavaScript
 * Creates Chart.js visualizations for the dashboard
 */

/**
 * Initialize all charts
 */
function initializeCharts(data) {
    createSegmentChart(data);
    createPurchaseChart(data);
    createChurnChart(data);

    // Note: Cluster scatter plot would need actual data points
    // For now, we'll create a simple representation
    createClusterVisualization(data);
}

/**
 * Create Segment Distribution Pie Chart
 */
function createSegmentChart(data) {
    const ctx = document.getElementById('segmentChart').getContext('2d');

    const profiles = data.clustering.profiles;
    const names = data.clustering.names;

    const labels = Object.keys(profiles).map(key => names[key] || `Cluster ${key}`);
    const values = Object.values(profiles).map(p => p.size);

    new Chart(ctx, {
        type: 'pie',
        data: {
            labels: labels,
            datasets: [{
                data: values,
                backgroundColor: [
                    'rgba(66, 99, 235, 0.8)',
                    'rgba(139, 92, 246, 0.8)',
                    'rgba(16, 185, 129, 0.8)',
                    'rgba(245, 158, 11, 0.8)',
                    'rgba(239, 68, 68, 0.8)'
                ],
                borderColor: [
                    'rgba(66, 99, 235, 1)',
                    'rgba(139, 92, 246, 1)',
                    'rgba(16, 185, 129, 1)',
                    'rgba(245, 158, 11, 1)',
                    'rgba(239, 68, 68, 1)'
                ],
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        color: '#e5e7eb',
                        font: {
                            size: 12,
                            family: 'Inter'
                        },
                        padding: 15
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(0, 0, 0, 0.8)',
                    titleColor: '#fff',
                    bodyColor: '#e5e7eb',
                    borderColor: 'rgba(255, 255, 255, 0.2)',
                    borderWidth: 1,
                    padding: 12,
                    displayColors: true,
                    callbacks: {
                        label: function (context) {
                            const label = context.label || '';
                            const value = context.parsed || 0;
                            const total = context.dataset.data.reduce((a, b) => a + b, 0);
                            const percentage = ((value / total) * 100).toFixed(1);
                            return `${label}: ${value} (${percentage}%)`;
                        }
                    }
                }
            }
        }
    });
}

/**
 * Create Purchase Likelihood Bar Chart
 */
function createPurchaseChart(data) {
    const ctx = document.getElementById('purchaseChart').getContext('2d');

    const purchasePct = data.summary.purchase_percentage;
    const noPurchasePct = 100 - purchasePct;

    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Likely to Purchase', 'Unlikely to Purchase'],
            datasets: [{
                label: 'Customers (%)',
                data: [purchasePct, noPurchasePct],
                backgroundColor: [
                    'rgba(16, 185, 129, 0.8)',
                    'rgba(107, 114, 128, 0.5)'
                ],
                borderColor: [
                    'rgba(16, 185, 129, 1)',
                    'rgba(107, 114, 128, 1)'
                ],
                borderWidth: 2,
                borderRadius: 8
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    ticks: {
                        color: '#e5e7eb',
                        font: {
                            size: 11,
                            family: 'Inter'
                        },
                        callback: function (value) {
                            return value + '%';
                        }
                    },
                    grid: {
                        color: 'rgba(255, 255, 255, 0.1)'
                    }
                },
                x: {
                    ticks: {
                        color: '#e5e7eb',
                        font: {
                            size: 11,
                            family: 'Inter'
                        }
                    },
                    grid: {
                        display: false
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    backgroundColor: 'rgba(0, 0, 0, 0.8)',
                    titleColor: '#fff',
                    bodyColor: '#e5e7eb',
                    borderColor: 'rgba(255, 255, 255, 0.2)',
                    borderWidth: 1,
                    padding: 12,
                    callbacks: {
                        label: function (context) {
                            return `${context.parsed.y.toFixed(1)}% of customers`;
                        }
                    }
                }
            }
        }
    });
}

/**
 * Create Churn Risk Doughnut Chart
 */
function createChurnChart(data) {
    const ctx = document.getElementById('churnChart').getContext('2d');

    const atRiskPct = data.summary.at_risk_percentage;
    const safePct = 100 - atRiskPct;

    new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['At Risk', 'Safe'],
            datasets: [{
                data: [atRiskPct, safePct],
                backgroundColor: [
                    'rgba(239, 68, 68, 0.8)',
                    'rgba(16, 185, 129, 0.8)'
                ],
                borderColor: [
                    'rgba(239, 68, 68, 1)',
                    'rgba(16, 185, 129, 1)'
                ],
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            cutout: '60%',
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        color: '#e5e7eb',
                        font: {
                            size: 12,
                            family: 'Inter'
                        },
                        padding: 15
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(0, 0, 0, 0.8)',
                    titleColor: '#fff',
                    bodyColor: '#e5e7eb',
                    borderColor: 'rgba(255, 255, 255, 0.2)',
                    borderWidth: 1,
                    padding: 12,
                    callbacks: {
                        label: function (context) {
                            const label = context.label || '';
                            const value = context.parsed || 0;
                            return `${label}: ${value.toFixed(1)}%`;
                        }
                    }
                }
            }
        }
    });
}

/**
 * Create Cluster Visualization (Simplified)
 */
function createClusterVisualization(data) {
    const ctx = document.getElementById('clusterChart').getContext('2d');

    const profiles = data.clustering.profiles;
    const names = data.clustering.names;

    // Create simplified scatter plot representation
    const datasets = Object.keys(profiles).map((key, index) => {
        const profile = profiles[key];
        const name = names[key] || `Cluster ${key}`;

        // Generate some sample points for visualization
        const points = [];
        const numPoints = Math.min(profile.size, 50); // Limit to 50 points per cluster

        for (let i = 0; i < numPoints; i++) {
            points.push({
                x: 30 + index * 20 + (Math.random() - 0.5) * 15,
                y: 30 + index * 15 + (Math.random() - 0.5) * 15
            });
        }

        const colors = [
            'rgba(66, 99, 235, 0.7)',
            'rgba(139, 92, 246, 0.7)',
            'rgba(16, 185, 129, 0.7)',
            'rgba(245, 158, 11, 0.7)',
            'rgba(239, 68, 68, 0.7)'
        ];

        return {
            label: name,
            data: points,
            backgroundColor: colors[index % colors.length],
            borderColor: colors[index % colors.length].replace('0.7', '1'),
            borderWidth: 1,
            pointRadius: 6,
            pointHoverRadius: 8
        };
    });

    new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: datasets
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                x: {
                    type: 'linear',
                    position: 'bottom',
                    title: {
                        display: true,
                        text: 'Feature 1 (Income/Spending)',
                        color: '#e5e7eb',
                        font: {
                            size: 12,
                            family: 'Inter',
                            weight: 'bold'
                        }
                    },
                    ticks: {
                        color: '#e5e7eb',
                        font: {
                            size: 10,
                            family: 'Inter'
                        }
                    },
                    grid: {
                        color: 'rgba(255, 255, 255, 0.1)'
                    }
                },
                y: {
                    title: {
                        display: true,
                        text: 'Feature 2 (Engagement)',
                        color: '#e5e7eb',
                        font: {
                            size: 12,
                            family: 'Inter',
                            weight: 'bold'
                        }
                    },
                    ticks: {
                        color: '#e5e7eb',
                        font: {
                            size: 10,
                            family: 'Inter'
                        }
                    },
                    grid: {
                        color: 'rgba(255, 255, 255, 0.1)'
                    }
                }
            },
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        color: '#e5e7eb',
                        font: {
                            size: 11,
                            family: 'Inter'
                        },
                        padding: 10,
                        usePointStyle: true
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(0, 0, 0, 0.8)',
                    titleColor: '#fff',
                    bodyColor: '#e5e7eb',
                    borderColor: 'rgba(255, 255, 255, 0.2)',
                    borderWidth: 1,
                    padding: 12
                }
            }
        }
    });
}

console.log('Charts module loaded');
