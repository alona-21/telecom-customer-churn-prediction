
# Telecom Customer Churn Prediction

A data analytics and machine learning project focused on identifying customers who are likely to leave a telecommunications company using Exploratory Data Analysis (EDA) and XGBoost classification.

## Project Overview

Customer churn is a major challenge in the telecommunications industry. Losing existing customers can result in lost revenue and increased customer acquisition costs.

This project analyzes customer information and call-record data from Company A to identify patterns associated with customer churn, develop a predictive model, and provide data-driven recommendations for improving customer retention.

### Objectives

- Explore customer data and identify patterns associated with churn.
- Investigate the relationship between customer behavior, handset age, usage, and churn.
- Develop a machine learning model to predict customer churn.
- Identify the most influential features contributing to churn predictions.
- Provide actionable recommendations to support customer retention.

## Dataset

The project uses two datasets provided for the assignment:

- `Client.csv.gz` – Contains customer-related information.
- `Record.csv.gz` – Contains customer usage, billing, and call-record information.

The two datasets were combined using `Customer_ID` as the common key.

### Dataset Overview

| Description | Value |
|---|---:|
| Total Customers | 100,000 |
| Total Features | 100 |
| Churned Customers | 49,562 |
| Retained Customers | 50,438 |
| Churn Rate | 49.56% |

The dataset includes customer usage, billing, handset details, account characteristics, and service quality.

*Note: The datasets are provided in GZIP-compressed format to reduce repository storage requirements.*

## Tools and Technologies

- **Python** – Programming language
- **Pandas** – Data manipulation and analysis
- **NumPy** – Numerical operations
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical data visualization
- **Scikit-learn** – Data preprocessing and model evaluation
- **XGBoost** – Machine learning classification algorithm
- **Google Colab / Jupyter Notebook** – Development environment

## Project Methodology

### 1. Data Preparation

- Loaded the customer and call-record datasets.
- Merged both datasets using `Customer_ID`.
- Examined data structure, data types, and missing values.
- Prepared categorical variables using Label Encoding.
- Removed the customer identifier and intermediate analysis columns before model training.

### 2. Exploratory Data Analysis (EDA)

Analyzed customer churn patterns by examining:

- Handset age (`eqpdays`)
- Customer tenure (`months`)
- Average minutes of use (`mou_Mean`)
- Changes in usage (`change_mou`)
- Customer care calls (`custcare_Mean`)
- Handset price (`hnd_price`)

Customers were grouped into quantiles to compare churn rates across different feature ranges.

### 3. Hypothesis Development

Three primary hypotheses were investigated:

**H1: Phone Age**

Customers with older handsets are more likely to churn.

**H2: Customer Tenure**

Churn increases around the end of the first year of customer tenure.

**H3: Usage Behavior**

Customers with lower usage are more likely to leave the service.

The exploratory analysis provided supporting evidence for these patterns.

### 4. Model Development

An XGBoost Classifier was developed to predict customer churn.

| Parameter | Value |
|---|---|
| Algorithm | XGBoost Classifier |
| Number of Estimators | 300 |
| Learning Rate | 0.05 |
| Maximum Depth | 6 |
| Training Set | 70,000 customers |
| Testing Set | 30,000 customers |
| Target Variable | `churn` |

A stratified train-test split was used to maintain the churn distribution across both datasets.

### 5. Model Evaluation

The model was evaluated using Accuracy, ROC-AUC, Precision, Recall, and a Confusion Matrix.

#### Model Performance

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 63.6% |
| ROC-AUC | 0.69 |
| Precision | 62.9% |
| Recall | 64.7% |

#### Confusion Matrix

| | Predicted: Stayed | Predicted: Churned |
|---|---:|---:|
| Actually Stayed | 9,454 | 5,677 |
| Actually Churned | 5,252 | 9,617 |

The model demonstrated better-than-chance predictive performance and can help rank customers according to their likelihood of churning. However, its predictions should not be treated as certain outcomes for individual customers.

### 6. Feature Importance Analysis

The model identified the following top five predictors:

1. `eqpdays` – Phone age in days
2. `months` – Customer tenure
3. `refurb_new` – Refurbished or new handset
4. `mou_Mean` – Average monthly minutes of use
5. `hnd_price` – Handset price

These findings suggest that handset characteristics and customer lifecycle information play important roles in predicting churn.

## Key Findings

- The overall churn rate in the dataset was approximately 49.6%.
- Customers with handset ages between 300 and 395 days had the highest observed churn rate at approximately 59.5%.
- Churn peaked at 57.2% among customers with 11 to 14 months of tenure.
- Customers in the lowest usage group had a 55.2% churn rate, compared with 45.7% among the highest usage group.
- The model achieved approximately 62.9% precision, compared with the overall dataset churn rate of 49.6%.

## Business Recommendations

Based on the analysis, the following retention strategies are proposed:

1. **Target handset upgrade opportunities:** Prioritize customers with older devices who may benefit from handset upgrade offers.
2. **Focus on first-year customers:** Strengthen engagement and retention efforts around the 11-to-14-month customer tenure period.
3. **Re-engage low-usage customers:** Identify customers with declining or consistently low usage and provide relevant engagement offers.
4. **Use predictive churn scoring:** Allow the retention team to prioritize customers based on their predicted churn risk.
5. **Monitor retention campaign performance:** Compare contacted customers against an untouched control group to measure the actual effectiveness of retention efforts.

## Limitations and Future Improvements

### Limitations

- The model achieved moderate predictive performance (ROC-AUC of 0.69).
- The observed relationships represent associations and do not establish causation.
- The dataset's churn rate may not reflect the company's actual overall churn rate.
- Revenue and campaign cost information was unavailable, limiting financial impact estimation.

### Future Improvements

- Engineer additional features based on customer tenure and handset age.
- Compare XGBoost with other classification algorithms.
- Tune model hyperparameters to improve predictive performance.
- Evaluate the model using additional classification metrics.
- Conduct a controlled retention campaign to validate business impact.
- Retrain the model regularly using updated customer data.

## Repository Structure

```text
telecom-customer-churn-prediction/
│
├── Telecom_Customer_Churn.ipynb
├── README.md
│
└── telecom/
    ├── Client.csv.gz
    └── Record.csv.gz
```

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/telecom-customer-churn-prediction.git
```

### 2. Install the Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
```

### 3. Load the Datasets

The datasets are stored in GZIP-compressed CSV format. Pandas can read them directly without manually extracting the files.

```python
import pandas as pd

client = pd.read_csv("telecom/Client.csv.gz", compression="gzip")
record = pd.read_csv("telecom/Record.csv.gz", compression="gzip")
```

### 4. Run the Notebook

Open `Telecom_Customer_Churn.ipynb` using Google Colab or Jupyter Notebook.

Ensure that the dataset paths point to the `telecom` directory, then run the notebook cells sequentially to reproduce the analysis and model.

## Conclusion

This project demonstrates how exploratory data analysis and machine learning can be applied to a real-world business problem. By identifying customer churn patterns and developing an XGBoost classification model, the analysis provides a foundation for more targeted customer retention strategies.

---

**Project Focus:** Data Analysis | Exploratory Data Analysis | Machine Learning | Predictive Modeling | Business Intelligence
