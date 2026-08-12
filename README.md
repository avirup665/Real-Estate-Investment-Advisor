# Real Estate Investment Advisor

A machine-learning-based real estate analytics project that helps users evaluate whether a property may be a good investment and estimates its future value after 5 years.

This project was developed as a Data Science capstone using Python, Scikit-learn, XGBoost, Streamlit, Plotly, and MLflow-oriented model tracking.

## Project Objectives

The application solves two machine learning problems:

1. **Classification** — Predict whether a property is a `Good_Investment`
2. **Regression** — Predict the estimated `Future_Price_5Y`

The final models are integrated into a Streamlit dashboard where users can explore the housing dataset, compare market trends, enter property details, and receive investment predictions.

## Dataset

The project uses the India Housing Prices dataset.

- Records: **250,000 properties**
- States: **20**
- Cities: **42**
- Original features: **23**

Main columns include:

- State
- City
- Locality
- Property_Type
- BHK
- Size_in_SqFt
- Price_in_Lakhs
- Price_per_SqFt
- Year_Built
- Furnished_Status
- Nearby_Schools
- Nearby_Hospitals
- Public_Transport_Accessibility
- Parking_Space
- Security
- Amenities
- Facing
- Owner_Type
- Availability_Status

The full dataset is stored at:

```text
data/raw/india_housing_prices.csv
```

## Project Workflow

```text
Raw Housing Dataset
        |
        v
Data Validation
        |
        v
Data Preprocessing
        |
        v
Feature Engineering
        |
        +----------------------+
        |                      |
        v                      v
Good_Investment          Future_Price_5Y
Classification           Regression
        |                      |
        v                      v
Model Comparison         Model Comparison
        |                      |
        +----------+-----------+
                   |
                   v
            Best ML Pipelines
                   |
                   v
            Streamlit Dashboard
```

## Data Preprocessing

The preprocessing stage includes:

- Missing value checks
- Duplicate detection
- Data type validation
- Removal of non-useful identifiers from model training
- Categorical encoding
- Numerical preprocessing
- Feature validation
- Handling inconsistent floor information

A major data-quality issue found in the dataset was that many records contained:

```text
Floor_No > Total_Floors
```

Because this field was unreliable for a large number of rows, the floor-related fields were not allowed to dominate the final model.

## Feature Engineering

Additional features were created to improve model usefulness and interpretability.

Examples include:

- Amenity Count
- Infrastructure Score
- Property Age
- Transport-based score
- Local price comparison
- Investment Score
- Expected 5-year return

### Good Investment Target

The original dataset did not contain a ready-made `Good_Investment` label.

A reproducible multi-factor investment score was therefore created using available property information such as:

- Expected appreciation
- Local price value
- Transport accessibility
- Nearby schools and hospitals
- Security
- Parking
- Amenities
- Property age
- Availability status

The final classification target is:

```text
Good_Investment
```

### Future Price Target

The original dataset also did not contain observed property prices five years in the future.

Therefore, `Future_Price_5Y` is treated as a **proxy target** derived from the available property characteristics and an estimated annual appreciation rate.

This makes the project suitable as a machine learning prototype, but the future-price prediction should not be interpreted as a guaranteed real-world market forecast without historical resale data.

## Machine Learning Models

### Classification Models

The project compares multiple classification algorithms, including:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier
- XGBoost Classifier

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

### Regression Models

The project compares multiple regression algorithms, including:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

Evaluation metrics include:

- MAE
- RMSE
- R² Score
- Actual vs Predicted Plot
- Residual Analysis

The trained deployment pipelines are stored in:

```text
models/
├── classification_pipeline.joblib
├── regression_pipeline.joblib
└── model_metadata.json
```

## Streamlit Dashboard

The Streamlit application contains the following sections:

### Overview

Displays:

- Total properties
- Number of states
- Number of cities
- Summary statistics
- High-level market information

### Market Analysis

Includes visual analysis of:

- Property prices
- Property sizes
- Property types
- Cities and states
- Furnishing
- Amenities
- Transport accessibility
- Parking
- Investment-related factors

### Investment Advisor

Users can enter property details and receive:

- Good Investment prediction
- Model confidence
- Estimated 5-year property value
- Estimated ROI
- Annualized return
- Investment recommendation

### Property Explorer

Allows users to filter properties by:

- State
- City
- Locality
- Property type
- BHK
- Price
- Other property characteristics

### Model Performance

Displays:

- Classification model comparison
- Regression model comparison
- Confusion matrix
- ROC curve
- Feature importance
- Actual vs predicted values
- Residual analysis

## Project Structure

```text
RealEstateInvestmentAdvisor/
│
├── app.py
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   └── raw/
│       └── india_housing_prices.csv
│
├── models/
│   ├── classification_pipeline.joblib
│   ├── regression_pipeline.joblib
│   └── model_metadata.json
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_pipeline.py
│   ├── feature_engineering.py
│   └── modeling.py
│
├── scripts/
│   ├── prepare_data.py
│   ├── train_models.py
│   └── check_project.py
│
└── tests/
    ├── conftest.py
    ├── test_feature_engineering.py
    ├── test_project_contract.py
    └── test_saved_models.py
```

## Installation

Clone the repository:

```bash
git clone https://github.com/avirup665/Real-Estate-Investment-Advisor.git
cd Real-Estate-Investment-Advisor
```

Create a virtual environment:

```bash
python -m venv .venv
```

### Windows PowerShell

If PowerShell allows script activation:

```powershell
.venv\Scripts\Activate.ps1
```

If script execution is disabled, activation is not required. Use the virtual environment Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Streamlit App

From the project root:

```bash
streamlit run app.py
```

or:

```bash
python -m streamlit run app.py
```

For Windows without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The application should open at:

```text
http://localhost:8501
```

## Model Training

Install the development dependencies:

```bash
pip install -r requirements-dev.txt
```

Prepare the data:

```bash
python scripts/prepare_data.py
```

Train and compare models:

```bash
python scripts/train_models.py
```

## Testing

Run:

```bash
pytest
```

or:

```bash
python -m pytest
```

## Streamlit Deployment

This repository is ready for Streamlit Community Cloud.

Use:

```text
Repository:
avirup665/Real-Estate-Investment-Advisor

Main file:
app.py
```

Make sure these files are present in GitHub before deployment:

```text
app.py
requirements.txt
data/raw/india_housing_prices.csv
models/classification_pipeline.joblib
models/regression_pipeline.joblib
models/model_metadata.json
src/
.streamlit/
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Plotly
- Streamlit
- Joblib
- MLflow
- Git
- GitHub
- VS Code

## Important Note

This project is intended for educational and analytical purposes.

The `Good_Investment` and `Future_Price_5Y` targets are engineered proxy targets because the supplied dataset does not contain verified historical investment outcomes or future transaction prices.

Real investment decisions should also consider factors such as legal verification, loan cost, taxes, location development, market cycles, rental yield, and actual transaction history.

## Author

**Avirup Ghosh**

Data Science / Computer Science Student

---

If you find this project useful, feel free to explore the code, run the Streamlit dashboard, and review the model-development workflow.
