# Prediction-of-Medical-Insurance-Expenses


## Project Overview

This project focuses on analyzing medical insurance data and developing machine learning regression models to predict **medical expenses and insurance premiums**.

The project combines statistical analysis, exploratory data analysis (EDA), data preprocessing, feature engineering, and machine learning to understand the factors associated with medical expenses and build predictive models.

Two separate regression tasks are performed:

- **Medical Expenses Prediction:** Predicting medical expenses based on demographic and insurance-related characteristics.
- **Insurance Premium Prediction:** Predicting insurance premiums using demographic and insurance-related characteristics.

The performance of multiple regression algorithms is compared to identify the most suitable model for each prediction task.

## Objectives

- Perform exploratory data analysis to understand the dataset and identify patterns.
- Examine relationships between numerical and categorical variables.
- Identify potential outliers using the 3-standard-deviation method.
- Transform categorical variables into numerical features using One-Hot Encoding.
- Develop and tune multiple regression models.
- Evaluate model performance using appropriate regression metrics.
- Compare models and identify the best-performing algorithm for each target variable.

## Dataset Description

The dataset contains information about individuals, their demographic characteristics, medical expenses, and insurance premiums.

**Dataset dimensions:**
- Original observations: 1,338
- Original features: 8
- Duplicate records identified: 1
- Records after duplicate removal: 1,337
- Records after outlier removal: 1,333

### Features

| Feature | Description |
|---|---|
| age | Age of the individual |
| gender | Gender of the individual |
| bmi | Body Mass Index |
| children | Number of children |
| discount_eligibility | Discount eligibility status |
| region | Residential region |
| expenses | Medical expenses |
| premium | Insurance premium |

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Workflow

### 1. Data Preprocessing

The following preprocessing steps were performed:

- Loaded and inspected the dataset.
- Checked data types and missing values.
- Identified and removed duplicate records.
- Examined descriptive statistics and unique values.
- Prepared the dataset for exploratory analysis.


### 2. Exploratory Data Analysis (EDA)

EDA was performed to understand the distribution of variables and relationships among features.

The analysis included:

- Univariate analysis using countplots and distribution plots.
- Descriptive statistical analysis.
- Skewness analysis of numerical variables.
- Boxplots and violin plots for identifying potential outliers.
- Correlation heatmaps to examine relationships between numerical variables.
- Pairplots and scatterplots to explore relationships among features.
- Regional comparisons of numerical variables.

**Key observations:**

- Expenses showed a positive skewness of approximately 1.515.
- Premium showed a positive skewness of approximately 2.522.
- Expenses and premium had a strong positive correlation of approximately 0.854.
- Age and premium showed a positive correlation of approximately 0.530.

### 3. Outlier Detection and Treatment

The 3-Standard-Deviation method was implemented to identify potential outliers.

The method uses the following limits:

- Lower Limit = Mean − 3 × Standard Deviation
- Upper Limit = Mean + 3 × Standard Deviation

Observations outside these limits were flagged as potential outliers.

To avoid removing observations based on a single feature, rows identified as outliers in more than one numerical feature were selected.

**Results:**
- Total individual outlier points detected: 54
- Unique rows selected for removal: 4
- Final dataset size: 1,333 observations

### 4. Feature Engineering

Categorical variables were converted into numerical features using One-Hot Encoding.


The processed dataset was saved as `data_out.csv`.

### 5. Model Development

Two independent regression modeling tasks were performed.

**Task 1: Medical Expenses Prediction**

Target variable: `expenses`

**Task 2: Insurance Premium Prediction**

Target variable: `premium`

The following algorithms were implemented:

1. Ridge Regression
2. Lasso Regression
3. ElasticNet
4. Decision Tree Regressor
5. Random Forest Regressor
6. Gradient Boosting Regressor
7. AdaBoost Regressor
8. K-Nearest Neighbors (KNN)
9. XGBoost Regressor

### 6. Model Training and Hyperparameter Tuning

For both prediction tasks:

- The dataset was split into 80% training and 20% testing data.
- `random_state=42` was used for reproducibility.
- StandardScaler was applied to the input features.
- GridSearchCV with 5-fold cross-validation was used for hyperparameter tuning.
- Negative Mean Squared Error was used as the cross-validation scoring metric.

### 7. Model Evaluation

The models were evaluated using:

- **Mean Squared Error (MSE):** Measures the average squared prediction error.
- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted values.
- **R² Score:** Measures the proportion of variance in the target variable explained by the model.
- **Adjusted R²:** Accounts for the number of predictors relative to the number of observations.

Additional diagnostic visualizations included:

- Actual vs. Predicted plots
- Residual distribution plots
- Training vs. Testing performance comparisons
- Model performance comparison charts

---

## Results and Performance

### Task 1: Medical Expenses Prediction

The following table presents the test performance of the regression models.

| Model | Test MAE | Test R² |
|---|---:|---:|
| Gradient Boosting | 2,277.26 | **0.8967** |
| AdaBoost | 2,771.70 | 0.8834 |
| XGBoost | 2,384.91 | 0.8814 |
| Random Forest | 2,472.50 | 0.8706 |
| KNN | 3,262.89 | 0.8153 |
| Lasso Regression | 4,117.21 | 0.7932 |
| Ridge Regression | 4,139.58 | 0.7921 |
| ElasticNet | 4,141.10 | 0.7920 |
| Decision Tree | 3,102.88 | 0.7457 |

**Best Model: Gradient Boosting Regressor**

Best hyperparameters:
- `n_estimators = 500`
- `learning_rate = 0.01`

Performance:
- Test R²: **0.8967**
- Test MAE: **2,277.26**

The Gradient Boosting model achieved the highest test R² among the evaluated models, indicating that it explained approximately 89.67% of the variation in medical expenses on the test dataset.

### Task 2: Insurance Premium Prediction

| Model | Test MAE | Test R² |
|---|---:|---:|
| XGBoost | 40.74 | **0.9315** |
| Gradient Boosting | 47.39 | 0.9314 |
| Random Forest | 46.10 | 0.9171 |
| AdaBoost | 80.28 | 0.8601 |
| Decision Tree | 55.30 | 0.8360 |
| KNN | 84.84 | 0.8022 |
| Lasso Regression | 112.08 | 0.7000 |
| Ridge Regression | 112.20 | 0.6989 |
| ElasticNet | 112.16 | 0.6988 |

**Best Model: XGBoost Regressor**

Best hyperparameters:
- `n_estimators = 500`
- `learning_rate = 0.01`

Performance:
- Test R²: **0.9315**
- Test MAE: **40.74**

XGBoost achieved the highest test R² and the lowest test MAE among the evaluated models for premium prediction.

### Overall Model Selection

| Prediction Task | Best Model | Test R² | Test MAE |
|---|---|---:|---:|
| Medical Expenses | Gradient Boosting | 0.8967 | 2,277.26 |
| Insurance Premium | XGBoost | 0.9315 | 40.74 |

The results indicate that ensemble-based models performed better than the evaluated linear regression models for both prediction tasks.




## Conclusion

This project demonstrates an end-to-end regression workflow involving data preprocessing, exploratory data analysis, statistical outlier detection, feature engineering, model development, hyperparameter tuning, and performance evaluation.

Among the evaluated algorithms:

- Gradient Boosting performed best for medical expenses prediction.
- XGBoost performed best for insurance premium prediction.

The project highlights how different machine learning algorithms can capture relationships in medical insurance data and how model evaluation helps identify suitable predictive approaches.

