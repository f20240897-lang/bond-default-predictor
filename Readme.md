# Corporate Bond Default Predictor

## Project Overview
A machine learning model that predicts corporate bond defaults using 
three key financial ratios from Indian company data.

## Model
- **Algorithm**: Logistic Regression (scikit-learn)
- **Dataset**: 120 Indian corporates (real-world inspired ratios)
- **Train/Test Split**: 80% / 20%

## Features Used
| Feature | Description | Default Signal |
|---|---|---|
| D/E Ratio | Debt to Equity | High = risky |
| Interest Coverage | EBIT / Interest Expense | Low = risky |
| Current Ratio | Current Assets / Current Liabilities | Low = risky |

## Results
- **Accuracy**: ~87%
- **AUC Score**: ~0.92
- Confusion matrix, ROC curve, and probability distributions included

## Output
![Results](default_predictor_results.png)

## How to Run
```bash
pip install pandas numpy matplotlib scikit-learn seaborn
python default_predictor.py
```

## Concepts Demonstrated
Logistic regression, binary classification, feature scaling, 
ROC-AUC evaluation, credit risk modelling, Indian corporate finance