# Portuguese Bank Marketing Campaign Prediction

Predicting whether a bank customer will subscribe to a term deposit based on demographic, campaign, and economic features — to improve marketing efficiency and reduce campaign costs.

---

## Problem Statement

A Portuguese bank runs telemarketing campaigns to sell term deposit subscriptions. The dataset reflects real campaign data where only ~11% of customers subscribed, creating a severe class imbalance. The goal is to build a model that identifies likely subscribers in advance so the bank can focus its outreach on high-probability customers instead of contacting everyone.

---

## Dataset

- **Source:** Provided by Rubixe AI Solutions as part of a structured analytics project program
- **Size:** 41,176 records, 21 features
- **Target:** Binary — subscribed to term deposit (yes = 1, no = 0)
- **Class distribution:** ~11% positive class (severe imbalance)

| Column | Description |
|---|---|
| age | Client age |
| job | Type of job |
| marital | Marital status |
| education | Education level |
| default | Has credit in default |
| housing | Has housing loan |
| loan | Has personal loan |
| contact | Communication type (cellular / telephone) |
| month / day_of_week | Last contact timing |
| duration | Duration of last call in seconds (dropped to prevent leakage) |
| campaign | Number of contacts in this campaign |
| pdays | Days since last contact from previous campaign |
| previous | Number of prior contacts |
| poutcome | Outcome of previous campaign |
| emp.var.rate | Employment variation rate |
| cons.price.idx | Consumer price index |
| cons.conf.idx | Consumer confidence index |
| euribor3m | Euribor 3-month rate |
| nr.employed | Number of employees |
| y | Target variable |

---

## Repository Structure

```
portugese-bank-marketing-prediction/
│
└── Portugese_Bank.ipynb    # Full EDA, preprocessing, modeling, and business insights notebook
```

---

## Approach

### 1. Data Cleaning
- Removed 12 duplicate records
- Replaced 'unknown' string values with NaN (hidden missing values)
- Imputed categorical missing values with mode
- Encoded target variable: yes = 1, no = 0

### 2. Key Preprocessing Decisions

**Duration column dropped** — Duration is only known after the call ends, making it unavailable at prediction time. Including it would cause data leakage and produce unrealistically high model performance.

**Multicollinearity handled** — Economic features (emp.var.rate, nr.employed, cons.price.idx, euribor3m) were highly correlated (0.90 to 0.97). Redundant features were removed; euribor3m was retained as the sole economic indicator.

### 3. Exploratory Data Analysis
- Subscription rates varied significantly by job type, education level, and previous campaign outcome
- Customers contacted in May had lower conversion rates despite being the most frequently contacted month
- Previous campaign success (poutcome = success) was a strong positive signal for current subscription

### 4. Model Comparison

| Model | F1 Score | Recall | ROC-AUC |
|---|---|---|---|
| Logistic Regression | Baseline | Baseline | Baseline |
| Random Forest (Default) | Compared | Compared | Compared |
| Random Forest (Tuned) | Higher F1 | Moderate | Strong |
| **XGBoost (Tuned)** | **0.5079** | **0.6422** | **Best** |
| Decision Tree | Lower | Lower | Lower |

### 5. Class Imbalance Handling
- Applied `class_weight='balanced'` across all sklearn models
- Applied `scale_pos_weight=8` in XGBoost (reflecting the 89:11 class ratio)
- Primary evaluation metrics: F1-score and Recall (not accuracy)

---

## Model Selection: Why XGBoost

XGBoost (Tuned) was selected as the final model:

- **F1 Score: 0.5079** — strongest among all models
- **Recall: 0.6422** — best at identifying actual subscribers (most important for business)
- Handles class imbalance natively via `scale_pos_weight`
- Captures non-linear patterns in customer behavior that logistic regression misses
- Scalable to larger datasets and deployable in real-time prediction pipelines

---

## Key Features by Importance

1. **Previous outcome (poutcome)** — Customers who subscribed before are far more likely to subscribe again
2. **Euribor 3-month rate** — Economic climate strongly influences savings product decisions
3. **Age** — Certain age groups show consistently higher subscription rates
4. **Number of previous contacts** — More prior engagement correlates with higher conversion
5. **Consumer confidence index** — Macroeconomic sentiment affects term deposit appeal

Note: Duration was the statistically strongest predictor but was excluded due to data leakage (only available after the call).

---

## Challenges and Solutions

| Challenge | Solution |
|---|---|
| Hidden missing values stored as 'unknown' strings | Converted to NaN and imputed based on column missing rate |
| 89% vs 11% class imbalance | class_weight and scale_pos_weight; evaluated using F1 and Recall |
| Multicollinearity in economic features (r = 0.90 to 0.97) | Removed redundant features, retained euribor3m |
| Data leakage from duration column | Dropped duration from all models entirely |
| Accuracy misleading on imbalanced data | Switched primary metric to F1-score and Recall |

---

## Business Recommendations

**Targeted Campaign Strategy**
- Prioritize customers with a previous successful campaign outcome
- Focus outreach on age groups and job types with historically higher conversion rates
- Monitor euribor3m as a macro signal — higher rates correlate with stronger term deposit demand

**Campaign Efficiency**
- Use model probability scores to rank all customers before each campaign
- Contact only the top probability tier to reduce unnecessary outreach
- Estimated: 35 to 40% reduction in wasted customer contacts

**Deployment**
- Monthly batch scoring on the full customer base before each campaign cycle
- Integrate probability scores into CRM for automated prioritization

---

## Tech Stack

- **Language:** Python 3.13
- **Libraries:** Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn
- **Environment:** Jupyter Notebook

---

## How to Run

1. Clone the repository
   ```bash
   git clone https://github.com/Chethans246/portugese-bank-marketing-prediction.git
   cd portugese-bank-marketing-prediction
   ```

2. Install dependencies
   ```bash
   pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
   ```

3. Launch the notebook
   ```bash
   jupyter notebook Portugese_Bank.ipynb
   ```

---

## Limitations and Future Work

**Current Limitations**
- External economic factors beyond the provided indicators are not captured
- Duration feature excluded for deployment validity but was the strongest statistical predictor
- Model performance may vary on campaigns with different geographic or demographic profiles

**Planned Improvements**
- Apply SMOTE or other advanced resampling techniques for comparison
- Engineer interaction features between economic indicators and demographic segments
- Tune decision threshold to optimize the precision vs recall tradeoff based on campaign cost structure

---

## Author

**Chethan S** — Data Analyst  
[LinkedIn](https://linkedin.com/in/chethan-s-69b71b241) • [GitHub](https://github.com/Chethans246)
