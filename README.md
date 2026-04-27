# 🚆 Train Delay Prediction System

A comprehensive machine learning application that predicts train delays using Belgium train data. The system includes data analysis, preprocessing, model training, and a beautiful Streamlit frontend.

## 📋 Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Data Source](#data-source)
- [Models](#models)
- [Screenshots](#screenshots)

## ✨ Features

- **📊 Data Overview**: Explore the Belgium train dataset with interactive visualizations
- **🔧 Data Processing**: Automated data cleaning and feature engineering
- **🤖 Model Training**: Train multiple ML models (Random Forest, XGBoost, Gradient Boosting, Linear Regression)
- **📈 Results & Analysis**: Compare model performance and view feature importance
- **🎯 Predictions**: Make predictions on new data
- **🚀 Quick Start**: Run complete analysis with one click
- **📱 Beautiful UI**: Modern Streamlit interface with interactive charts

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- uv (Python package manager)

### Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd Train-delay-prediction-main
   ```

2. **Create virtual environment and install dependencies**:
   ```bash
   uv venv
   source .venv/bin/activate.fish  # For fish shell
   # OR
   source .venv/bin/activate       # For bash/zsh
   uv pip install -r requirements.txt
   ```

## 🚀 Usage

### Running the Streamlit App

1. **Start the application**:
   ```bash
   streamlit run streamlit_app.py
   ```

2. **Open your browser** and navigate to `http://localhost:8501`

3. **Follow the workflow**:
   - Start with "Data Overview" to explore the dataset
   - Use "Data Processing" to clean and prepare the data
   - Train models in "Model Training"
   - View results in "Results & Analysis"
   - Make predictions in "Predictions"

### Quick Start

Use the "🚀 Quick Start - Run Complete Analysis" button on the home page to run the entire pipeline automatically.

### Running Individual Components

You can also run the analysis directly using Python:

```python
from train_delay_analysis import run_complete_analysis

# Run complete analysis
df, models, results, X_train, X_test, y_train, y_test, scaler = run_complete_analysis()

# Print results
for model_name, metrics in results.items():
    print(f"{model_name}: RMSE = {metrics['RMSE']:.2f}, R² = {metrics['R2']:.3f}")
```

## 📁 Project Structure

```
Train-delay-prediction-main/
├── streamlit_app.py          # Main Streamlit application
├── train_delay_analysis.py   # Core analysis functions
├── case_study.ipynb         # Original Jupyter notebook
├── case_study_converted.py  # Converted notebook to Python
├── requirements.txt         # Python dependencies
├── README.md               # This file
└── images/                 # Generated visualizations
```

## 📊 Data Source

The application uses the **Belgium Train Times** dataset from DataCamp, which contains:

- **Train schedules and delays**
- **Railway operators** (SNCB/NMBS)
- **Departure and arrival times**
- **Various train routes and lines**
- **Delay information** (arrival and departure delays)

**Dataset URL**: [Belgium Train Times Dataset](https://raw.githubusercontent.com/datacamp/careerhub-data/master/Belgium%20Train%20Times/belgium-train-times.csv)

## 🤖 Models

The system includes four machine learning models:

1. **Random Forest**: Ensemble method using multiple decision trees
2. **XGBoost**: Gradient boosting framework optimized for performance
3. **Gradient Boosting**: Sequential ensemble learning method
4. **Linear Regression**: Baseline linear model

### Model Performance

The models are evaluated using:
- **RMSE (Root Mean Square Error)**: Lower is better
- **R² Score**: Higher is better (0-1 scale)

## 🔧 Data Processing Pipeline

1. **Data Loading**: Fetch data from the Belgium train times dataset
2. **Data Cleaning**: Handle missing values and format inconsistencies
3. **Feature Engineering**: Create new features like:
   - Hour of arrival
   - Rush hour classification
   - Delay difference (departure - arrival)
   - Same line indicator
4. **Preprocessing**: Scale numerical features and handle outliers
5. **Model Training**: Train multiple ML models
6. **Evaluation**: Compare model performance

## 📈 Key Features

### Data Analysis
- Missing value analysis
- Data type exploration
- Statistical summaries
- Interactive visualizations

### Feature Engineering
- Time-based features (hour, rush hour)
- Delay calculations
- Categorical encoding
- Outlier detection and treatment

### Model Evaluation
- Cross-validation
- Performance metrics comparison
- Feature importance analysis
- Prediction vs actual plots

## 🎯 Making Predictions

The prediction interface allows you to input:
- Delay at arrival
- Delay difference
- Hour of arrival
- Rush hour status
- Train line information
- Railway operator

## 📱 Screenshots

The application features a modern, responsive interface with:
- Interactive navigation sidebar
- Real-time progress indicators
- Beautiful data visualizations
- Comprehensive model comparison
- User-friendly prediction interface

## 🔍 Technical Details

### Dependencies

- **Data Processing**: pandas, numpy
- **Machine Learning**: scikit-learn, xgboost
- **Visualization**: matplotlib, seaborn, plotly
- **Web Interface**: streamlit
- **Data Conversion**: nbformat, nbconvert

### Performance

- **Data Loading**: ~2-3 seconds
- **Data Processing**: ~5-10 seconds
- **Model Training**: ~30-60 seconds (depending on model selection)
- **Prediction**: Real-time

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- **DataCamp** for providing the Belgium train times dataset
- **Streamlit** for the amazing web framework
- **scikit-learn** and **XGBoost** for the machine learning capabilities

---

**🚆 Happy predicting!** 🚆
