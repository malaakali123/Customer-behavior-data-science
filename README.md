# Customer Behavior Prediction Web App

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-2.3.0-green.svg)
![Machine Learning](https://img.shields.io/badge/ML-Scikit--learn%20%7C%20XGBoost-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🎯 Project Overview

An **advanced data science web application** that combines machine learning, customer analytics, and modern web development to create a complete business intelligence system. Upload customer data and get AI-powered insights about purchasing behavior, customer segments, and churn risk.

### ✨ Key Features

- 📊 **Automatic Data Cleaning** - Handles missing values, outliers, and data type conversions
- 🎨 **Customer Segmentation** - K-Means clustering to identify distinct customer groups
- 🛒 **Purchase Prediction** - ML models to predict purchase likelihood
- ⚠️ **Churn Detection** - Identify at-risk customers before they leave
- 📈 **Interactive Dashboard** - Beautiful visualizations with Chart.js
- 🚀 **Premium UI/UX** - Modern design with glassmorphism and smooth animations

## 🏗️ Project Structure

```
customer-behavior-app/
├── backend/
│   ├── app.py                    # Flask API server
│   ├── data_processor.py         # Data cleaning & preprocessing
│   ├── feature_engineering.py    # Feature creation
│   ├── clustering.py             # Customer segmentation
│   ├── prediction.py             # ML prediction models
│   ├── model_evaluator.py        # Model evaluation
│   └── requirements.txt          # Python dependencies
├── frontend/
│   ├── index.html               # Upload page
│   ├── dashboard.html           # Analytics dashboard
│   ├── css/
│   │   └── style.css           # Premium styling
│   └── js/
│       ├── upload.js           # File upload logic
│       ├── dashboard.js        # Dashboard logic
│       └── charts.js           # Chart.js visualizations
├── data/
│   ├── uploads/                # User uploaded files
│   ├── processed/              # Cleaned data
│   └── generate_sample_data.py # Sample data generator
├── models/
│   └── saved_models/           # Trained ML models
└── static/
    └── images/                 # Generated charts
```

## 🛠️ Technology Stack

| Layer | Technologies |
|-------|-------------|
| **Frontend** | HTML5, CSS3, JavaScript (ES6+) |
| **Backend** | Flask, Python 3.8+ |
| **Data Processing** | Pandas, NumPy, SciPy |
| **Machine Learning** | Scikit-learn, XGBoost |
| **Visualization** | Chart.js, Matplotlib, Seaborn |
| **Clustering** | K-Means, DBSCAN |
| **Prediction Models** | Logistic Regression, Random Forest, XGBoost |

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Modern web browser (Chrome, Firefox, Edge)

### Installation

1. **Clone or navigate to the project directory**
   ```bash
   cd customer-behavior-app
   ```

2. **Install Python dependencies**
   ```bash
   cd backend
   pip install -r requirements.txt
   ```

3. **Generate sample data (optional)**
   ```bash
   cd ../data
   python generate_sample_data.py
   ```

### Running the Application

1. **Start the Flask backend**
   ```bash
   cd backend
   python app.py
   ```
   The server will start on `http://localhost:5000`

2. **Open the frontend**
   - Open `frontend/index.html` in your web browser
   - Or navigate to `http://localhost:5000` if Flask is serving static files

3. **Upload customer data**
   - Drag and drop a CSV file or click to browse
   - Click "Analyze Data" to start the ML pipeline
   - View results on the interactive dashboard

## 📊 Data Format

Your CSV file should contain customer information with columns like:

| Column | Description | Example |
|--------|-------------|---------|
| `CustomerID` | Unique identifier | CUST000001 |
| `Age` | Customer age | 35 |
| `Gender` | Male/Female | Male |
| `Annual_Income` | Yearly income | 75000 |
| `Spending_Score` | Spending rating (1-100) | 68 |
| `Purchase_History` | Number of purchases | 25 |
| `Visit_Frequency` | Visits per month | 12 |
| `Last_Purchase_Date` | Date of last purchase | 2024-01-15 |

**Note:** The system is flexible and will adapt to different column names.

## 🧠 Machine Learning Pipeline

### 1. Data Preprocessing
- **Missing Value Handling**: Median for numerical, mode for categorical
- **Outlier Detection**: IQR method
- **Data Type Conversion**: Automatic type inference

### 2. Feature Engineering
- Age groups (Young, Adult, Senior)
- Income brackets (Low, Medium, High, Very High)
- Customer value score (Income × Spending)
- Engagement level (based on visit frequency)
- Recency and frequency scores

### 3. Customer Segmentation
- **Algorithm**: K-Means clustering
- **Optimal K Selection**: Elbow method + Silhouette analysis
- **Evaluation**: Silhouette score, Davies-Bouldin index
- **Output**: 4 customer segments with meaningful names

### 4. Prediction Models

**Purchase Prediction:**
- Logistic Regression (baseline)
- Random Forest (ensemble)
- XGBoost (advanced)

**Churn Prediction:**
- Same algorithms as purchase prediction
- Identifies at-risk customers

### 5. Model Evaluation
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- ROC-AUC Score
- Cross-validation

## 📈 Dashboard Features

- **Summary Statistics**: Total customers, segments, high-value %, at-risk %
- **Cluster Visualization**: Scatter plot of customer segments
- **Segment Distribution**: Pie chart showing segment sizes
- **Purchase Likelihood**: Bar chart of purchase probability
- **Churn Risk**: Doughnut chart with risk levels
- **Model Performance**: Detailed metrics for all models

## 🎨 Design Highlights

- **Modern UI**: Glassmorphism effects, vibrant gradients
- **Smooth Animations**: Fade-in, slide-up, hover effects
- **Responsive Design**: Works on desktop, tablet, and mobile
- **Premium Colors**: Curated HSL color palette
- **Interactive Charts**: Tooltips, legends, smooth transitions

## 📝 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Upload page |
| `/upload` | POST | Upload CSV file |
| `/analyze` | POST | Run ML pipeline |
| `/results/<file_id>` | GET | Get analysis results |
| `/dashboard` | GET | Dashboard page |
| `/health` | GET | Health check |

## 🔧 Configuration

Edit `backend/app.py` to customize:
- `UPLOAD_FOLDER`: Where uploaded files are stored
- `MAX_CONTENT_LENGTH`: Maximum file size (default: 16MB)
- `ALLOWED_EXTENSIONS`: Allowed file types (default: CSV)

## 📚 Project Report Structure

For academic submissions, organize your report as follows:

1. **Introduction** - Problem statement, objectives
2. **Literature Review** - Customer segmentation techniques, ML in analytics
3. **Methodology** - System architecture, algorithms used
4. **Implementation** - Code structure, technology stack
5. **Results & Analysis** - Model performance, insights
6. **Conclusion** - Summary, limitations, future work

## 🎓 Educational Value

This project demonstrates:
- ✅ End-to-end ML pipeline development
- ✅ Full-stack web application
- ✅ Real-world business problem solving
- ✅ Multiple ML algorithms comparison
- ✅ Data visualization best practices
- ✅ Modern web design principles

## 🚀 Future Enhancements

- [ ] Real-time predictions via API
- [ ] More clustering algorithms (DBSCAN, Hierarchical)
- [ ] Deep learning models (Neural Networks)
- [ ] User authentication and multi-tenancy
- [ ] Database integration (PostgreSQL, MongoDB)
- [ ] Deployment to cloud (AWS, Azure, Heroku)
- [ ] Mobile app version
- [ ] Export reports to PDF

## 📄 License

This project is licensed under the MIT License.

## 👨‍💻 Author

Created as an advanced data science and web development project.

## 🙏 Acknowledgments

- Scikit-learn for ML algorithms
- Flask for web framework
- Chart.js for beautiful visualizations
- Google Fonts for Inter typeface

---

**Made with ❤️ for Data Science and Web Development**
