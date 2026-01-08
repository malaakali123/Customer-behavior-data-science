# Quick Start Guide - Customer Behavior Prediction App

## 🚀 5-Minute Setup

### Step 1: Install Dependencies (2 minutes)

```bash
cd customer-behavior-app/backend
pip install -r requirements.txt
```

### Step 2: Start the Server (1 minute)

```bash
python app.py
```

You should see:
```
🚀 Customer Behavior Prediction API Server
🌐 Starting server on http://localhost:5000
```

### Step 3: Open the App (30 seconds)

Open `frontend/index.html` in your web browser.

### Step 4: Upload Data (1 minute)

1. **Use the sample data**: `data/customer_segmentation.csv`
2. **Drag and drop** the file or click to browse
3. **Click "Analyze Data"**
4. **Wait** for analysis to complete (~30-60 seconds)

### Step 5: View Results (30 seconds)

The dashboard will automatically open showing:
- Customer segments
- Purchase predictions
- Churn risk analysis
- Model performance metrics

---

## 📊 What You'll See

### Summary Stats
- Total customers analyzed
- Number of customer segments
- High-value customer percentage
- At-risk customer percentage

### Visualizations
- **Cluster Scatter Plot**: Visual representation of customer segments
- **Segment Distribution**: Pie chart showing segment sizes
- **Purchase Likelihood**: Bar chart of purchase probability
- **Churn Risk**: Doughnut chart with risk levels

### Model Performance
- Purchase prediction accuracy (typically 75-85%)
- Churn prediction accuracy (typically 70-80%)
- Clustering quality metrics

---

## 🎯 Using Your Own Data

Your CSV should have columns like:
- `CustomerID` - Unique identifier
- `Age` - Customer age
- `Gender` - Male/Female
- `Annual_Income` - Yearly income
- `Spending_Score` - Spending rating (1-100)
- `Purchase_History` - Number of purchases
- `Visit_Frequency` - Visits per month

**Note**: Column names are flexible - the system will auto-detect similar columns.

---

## ⚠️ Troubleshooting

### Server won't start
- Make sure Python 3.8+ is installed
- Check if port 5000 is available
- Verify all dependencies are installed

### Upload fails
- Ensure file is CSV format
- Check file size (max 10MB)
- Verify CSV has proper headers

### Analysis takes too long
- Normal for large datasets (>10,000 rows)
- Check console for progress messages
- Wait at least 2-3 minutes for completion

---

## 📞 Need Help?

Check the full [README.md](file:///d:/all%20data%20science%20project/project1/customer-behavior-app/README.md) for detailed documentation.

---

**Ready to analyze customer behavior? Let's go! 🚀**
