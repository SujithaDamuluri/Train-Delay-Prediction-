# 🚆 Train Delay Prediction System - Setup Guide

## Quick Start

### 1. Environment Setup
```bash
# Create virtual environment
uv venv

# Activate virtual environment (fish shell)
source .venv/bin/activate.fish

# Install dependencies
uv pip install -r requirements.txt
```

### 2. Run the Application
```bash
# Option 1: Use the launcher script
python run_app.py

# Option 2: Run directly with streamlit
streamlit run streamlit_app.py

# Option 3: Use uv run
uv run streamlit run streamlit_app.py
```

### 3. Access the Application
Open your browser and go to: **http://localhost:8501**

## 📁 Project Files

| File | Description |
|------|-------------|
| `streamlit_app.py` | Main Streamlit web application |
| `train_delay_analysis.py` | Core analysis functions |
| `case_study.ipynb` | Original Jupyter notebook |
| `case_study_converted.py` | Converted notebook to Python |
| `requirements.txt` | Python dependencies |
| `run_app.py` | Application launcher script |
| `test_app.py` | Test script for validation |
| `README.md` | Project documentation |

## 🔧 Features

### Data Processing
- ✅ Automatic data loading from Belgium train times dataset
- ✅ Missing value handling and data cleaning
- ✅ Feature engineering (rush hour, delay differences, etc.)
- ✅ Outlier detection and treatment
- ✅ Data scaling and preprocessing

### Machine Learning Models
- ✅ Random Forest Regressor
- ✅ XGBoost Regressor
- ✅ Gradient Boosting Regressor
- ✅ Linear Regression (baseline)

### Web Interface
- ✅ Interactive data exploration
- ✅ Real-time model training
- ✅ Performance comparison
- ✅ Feature importance visualization
- ✅ Prediction interface

## 🎯 Usage Workflow

1. **Home Page**: Quick start with complete analysis
2. **Data Overview**: Explore the dataset structure
3. **Data Processing**: Clean and prepare the data
4. **Model Training**: Train and compare ML models
5. **Results & Analysis**: View performance metrics
6. **Predictions**: Make predictions on new data

## 🧪 Testing

Run the test suite to verify everything works:
```bash
python test_app.py
```

## 📊 Dataset Information

- **Source**: Belgium Train Times dataset from DataCamp
- **Records**: ~72,609 train records
- **Features**: 18 original features
- **Target**: Delay at departure (seconds)
- **URL**: https://raw.githubusercontent.com/datacamp/careerhub-data/master/Belgium%20Train%20Times/belgium-train-times.csv

## 🚀 Performance

- **Data Loading**: ~2-3 seconds
- **Data Processing**: ~5-10 seconds
- **Model Training**: ~30-60 seconds
- **Predictions**: Real-time

## 🔍 Troubleshooting

### Common Issues

1. **Virtual Environment Not Activated**
   ```bash
   source .venv/bin/activate.fish  # For fish shell
   ```

2. **Missing Dependencies**
   ```bash
   uv pip install -r requirements.txt
   ```

3. **Port Already in Use**
   ```bash
   streamlit run streamlit_app.py --server.port 8502
   ```

4. **Data Loading Issues**
   - Check internet connection
   - Verify the dataset URL is accessible

### System Requirements

- Python 3.8+
- 4GB+ RAM
- Internet connection (for data loading)
- Modern web browser

## 📈 Expected Results

The system typically achieves:
- **Best RMSE**: ~85-150 seconds
- **Best R²**: ~0.3-0.5
- **Best Model**: Usually XGBoost or Random Forest

## 🎉 Success!

Once the application is running, you should see:
- A beautiful web interface with train-themed design
- Interactive navigation sidebar
- Real-time progress indicators
- Comprehensive data visualizations
- Model performance comparisons

Enjoy exploring train delay predictions! 🚆
