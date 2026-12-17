# MTH204 – Shopping Trends Statistical Analysis & Regression

## Overview
Probability and Statistics course project analyzing `shopping_trends.csv` (3,900 transactions, 19 variables) using Python. The objective was to test whether demographic, seasonal, and promotional variables can predict customer purchase amount.

## Tools & Libraries
- Python 3
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- Ollama (bonus LLM experiment)

## Project Summary

### 1. Data Preparation
- 3,900 rows, 19 columns
- 0 missing values, 0 duplicate rows
- Mixed numerical (`Age`, `Purchase Amount (USD)`, `Review Rating`, `Previous Purchases`) and categorical (`Category`, `Season`, `Discount Applied`, `Payment Method`, etc.) variables

### 2. Exploratory Data Analysis (EDA)
- **Descriptive statistics:** Purchase Amount mean = $59.76, median = $60.00, std dev = $23.69 → symmetric distribution
- **Boxplots:** Median spending stays ~$60 across all categories and seasons
- **Discounts:** Identical distributions for Yes/No — discounts do not increase transaction value
- **Subscription & Payment:** Average spend ~$60 across all groups
- **Scatterplots:** Age and Previous Purchases vs. Purchase Amount form random clouds — zero linear trend
- **Correlation matrix:** All correlations with Purchase Amount ≈ 0 (-0.01 to 0.03)

### 3. Linear Regression
- Predict `Purchase Amount (USD)` from `Age`
- 80/20 train-test split
- Result: slope ≈ -0.016, R² ≈ 0.0001
- Conclusion: Age has essentially no predictive power for spending in this dataset

### 4. Bonus Analysis: Generative AI vs. Traditional Statistics
We compared Linear Regression against a locally hosted `llama3.1:8b` model via Ollama on 20 random customers using Age only:

| Model | Mean Absolute Error (MAE) |
|-------|---------------------------|
| Linear Regression | **$20.83** |
| Local LLM (Llama 3.1 8B) | **$1,333.10** |

The LLM hallucinated implausible values (e.g., predicted $2,357 for a $31 purchase), demonstrating that generative AI lacks numerical reasoning for tabular regression tasks.

## Files
- `mth204_project.ipynb` – complete Jupyter Notebook with code, outputs, and plots
- `MTH204_Project_Report.pdf` – full written report with figures and conclusions
- `shopping_trends.csv` – dataset
- `llm_vs_regression.py` – bonus LLM vs. Linear Regression benchmark script

## Running the Notebook
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook mth204_project.ipynb
