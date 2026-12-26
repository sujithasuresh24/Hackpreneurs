# WasteWise360 – AI-Based Retail Waste Management System

## 1. Project Overview

WasteWise360 is an AI-powered retail waste management system developed to reduce product wastage and improve inventory management in retail stores using Machine Learning and Data Analytics.

The system analyzes historical sales and inventory data to forecast product demand, identify stock risks, recommend optimal stock replenishment, and predict potential product wastage.

It provides an interactive web dashboard built using Streamlit with PostgreSQL database integration.

## 2. Problem Statement

Retail stores face challenges such as:

- Overstocking and understocking of products.
- Unpredictable customer demand.
- Poor inventory planning.
- Product wastage due to excess stock.
- Difficulty in making accurate purchase decisions.

WasteWise360 addresses these challenges through data-driven predictions and intelligent inventory recommendations.

## 3. Key Modules

### 1. Demand Forecasting

- Predicts future product demand using historical sales data.
- Analyzes sales patterns and demand trends.
- Helps retailers plan inventory efficiently.

### 2. Stock Risk Identification

- Identifies potential stock-related risks.
- Helps detect overstocking and stockout situations.
- Supports better inventory monitoring.

### 3. Smart Order Recommendation

- Generates intelligent stock replenishment recommendations.
- Uses demand predictions and inventory information.
- Helps retailers make informed ordering decisions.

### 4. Waste Savings and Prediction

- Predicts potential product wastage.
- Identifies products with higher waste risk.
- Supports better waste management decisions.

## 4. Technology Stack

**Programming Language**

- Python

**Frontend**

- Streamlit

**Database**

- PostgreSQL

**Machine Learning**

- Scikit-learn
- XGBoost
- Joblib

**Data Processing**

- Pandas
- NumPy

**Data Visualization**

- Plotly

**Development Environment**

- Visual Studio Code
- Python Virtual Environment

## 5. Dataset and Data Processing

The project uses retail sales and inventory data.

Data processing includes:

- Data cleaning and preprocessing.
- Missing value handling.
- Feature engineering.
- Historical sales analysis.
- Preparation of model-ready datasets.

Processed datasets are stored in CSV format.

## 6. Machine Learning Models

The project includes trained model files for:

- Demand Forecasting
- Stock Risk Identification
- Waste Risk Prediction

Model evaluation and comparison reports are maintained to analyze model performance.

Generated predictions and recommendations are stored in CSV files.

## 7. Database Integration

WasteWise360 uses PostgreSQL for database integration.

The application supports database connectivity for retrieving retail sales information and related application data.

Database credentials are configured separately using environment variables.

## 8. Project Structure

```text
Hackpreneurs/
│
├── app.py
├── assets/
│   └── images/
│
├── config/
├── dashboard/
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── modules/
├── outputs/
│   ├── predictions/
│   └── reports/
│
├── utils/
├── .streamlit/
├── requirements.txt
├── .gitignore
└── README.md
```

## 9. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/sujithasuresh24/Hackpreneurs.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Hackpreneurs
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Environment

For Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 6: Configure Database

Configure the PostgreSQL connection details using environment variables in a local `.env` file.

Do not upload database passwords or secret credentials to GitHub.

### Step 7: Run the Application

```bash
streamlit run app.py
```

## 10. Expected Benefits

- Reduces potential retail product wastage.
- Improves demand forecasting.
- Supports efficient inventory management.
- Helps identify stock-related risks.
- Improves stock replenishment planning.
- Enables data-driven retail decisions.

## 11. Future Enhancements

- Festival and seasonal demand forecasting.
- Near-expiry product alerts.
- Smart discount recommendations.
- Real-time inventory monitoring.
- Integration with additional retail systems.

---

**WasteWise360 – Smarter Inventory, Less Waste.**
