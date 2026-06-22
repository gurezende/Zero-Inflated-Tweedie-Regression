# Zero-Inflated-Tweedie-Regression
Predicting insurance claims with skewed, zero-inflated data using advanced regression models.

![](Gemini_Generated_Image_p2smljp2smljp2sm.png)

## Project Overview
This notebook explores various regression models to predict ClaimAmount in an insurance dataset, which is characterized by a high number of zero claims and a heavily skewed distribution for non-zero claims. The goal is to compare traditional Ordinary Least Squares (OLS) models against specialized Generalized Linear Models (GLMs) like Tweedie Regression and a Zero-Inflated model, which are better suited for such data.

## Dataset

The project utilizes the French Motor Third-Party Liability Claims dataset (`freMTPL2freq` and `freMTPL2sev` from OpenML). Key features include: 

*   `ClaimNb`: Number of claims (target for frequency models, used as a feature here)
*   `Exposure`: Duration of exposure (used as sample weight/offset)
*   `ClaimAmount`: Total claim amount (primary target variable)
*   Various categorical and numerical features related to policyholders and vehicles.

The dataset exhibits a large proportion of zero `ClaimAmount` values, making it challenging for standard regression approaches.

## Methodology

Three main modeling approaches are evaluated:

1.  **Ordinary Least Squares (OLS) Regression**: A baseline model assuming normally distributed errors.
2.  **OLS with Interaction Terms**: An extension of the baseline OLS to capture more complex relationships.
3.  **Tweedie Regression**: A Generalized Linear Model (GLM) specifically designed for non-negative, skewed data with a mass at zero, which includes the compound Poisson distribution (suitable for claim amounts).
4.  **Zero-Inflated Model**: A two-part model combining:
    *   A classification model (LightGBM) to predict the probability of a claim occurring (`ClaimAmount > 0`).
    *   A regression model (Tweedie Regression) to predict the claim `Severity` given that a claim occurs (`ClaimAmount > 0`).

Model performance is primarily assessed using Mean Absolute Error (MAE).

## Key Findings

*   **OLS Limitations**: Both OLS models performed poorly, indicated by low R-squared values and highly non-normal residuals, consistent with the skewed, zero-inflated nature of the `ClaimAmount`.
*   **Tweedie Regression Improvement**: The Tweedie Regression model showed a significant improvement in MAE compared to OLS, demonstrating its suitability for this type of data distribution.
*   **Zero-Inflated Model Superiority**: The Zero-Inflated model achieved the lowest MAE, providing the most accurate predictions by explicitly modeling the claim occurrence and claim severity separately.

**MAE Comparison:**
*   OLS Model: 174.17
*   OLS Model w/ Interaction Terms: 172.24
*   Tweedie Model: 111.97
*   Zero-Inflated Model: 87.79

This shows that the Tweedie and Zero-Inflated models are substantially better at handling the characteristics of the insurance claim data.

## How to Run

1.  **Environment**: The notebook is designed to run in a Google Colab environment.
2.  **Dependencies**: All necessary libraries are installed via `!pip install` commands within the notebook.
3.  **Execution**: Simply run all cells sequentially. The data loading, preprocessing, model training, and evaluation steps are all contained within the notebook.
