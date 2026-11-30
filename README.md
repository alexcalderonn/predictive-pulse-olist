# Predicting Low Customer Review Scores for Olist Orders

## Project Summary

Predictive Pulse is a business analytics project focused on identifying Olist orders that are most likely to receive low customer review scores (1 or 2).

The goal is to help Olist's Customer Experience team prioritize proactive customer service outreach by identifying the highest-risk 5% of eligible orders.

The project uses historical Olist order, review, and order-item data stored in PostgreSQL. Each observation represents one order (`order_id`).

A Logistic Regression classification model estimates the likelihood of a low customer review score using information available before delivery. Model performance is evaluated using recall and precision among the highest-risk 5% of orders.

The project supports human decision-making. Model predictions help prioritize orders for review, while any customer outreach message drafted with AI requires human verification and approval.

## Executive Summary

Predictive Pulse identifies Olist orders most likely to receive low customer review scores (1–2 stars) before delivery, so the Customer Experience team can prioritize proactive outreach where it matters most.

Approach. Using historical order, review, item, product, and payment data from the BAN5003 PostgreSQL database, we built one modeling record per order (SQL in sql/01_build_modeling_dataset.sql) and trained a Logistic Regression classifier on the first 80% of orders chronologically, tuning on validation data and evaluating on the final 20% (19,149 test orders). Only information available before delivery was used, so predictions can be made while intervention is still possible.

Results. Low-review orders make up about 9.7% of the test set. When outreach capacity is limited to the highest-risk 5% of orders (958 orders), the model identified 274 low-review orders — a precision of 28.6%, roughly three times the base rate. In practical terms, about 1 in 3.5 outreach contacts would reach a customer who would otherwise leave a low score, versus about 1 in 10 under random selection. Overall discrimination is modest (ROC AUC 0.574), so the model is best used to rank and prioritize orders for human review, not to make automated decisions.

Business use. The CX team reviews the flagged orders and approves any outreach before it is sent; AI-drafted messages require human verification (see ai/prompts/). Prioritizing the riskiest 5% focuses limited outreach capacity where dissatisfaction is most likely, creating a chance to resolve issues before a low review is posted.

Limitations & next steps. The model relies on pre-delivery signals only and cannot capture delivery-experience factors that occur later. Future work could add richer features (such as seller history) and test additional model types to improve ranking quality.

## Installation

1. Clone the project repository.
2. Install Python 3.12.
3. Create a virtual environment:

   ```bash
   py -3.12 -m venv .venv
   ```

4. Activate the virtual environment on Windows:

   ```bash
   .venv\Scripts\activate
   ```

5. Install the required packages:

   ```bash
   python -m pip install -r requirements.txt
   ```

## Data Load

The project uses the Olist PostgreSQL database provided for BAN 5003.

1. Open `sql/01_build_modeling_dataset.sql`.
2. Connect to the BAN5003 database in DBeaver.
3. Execute the SQL query.
4. Export the results as `olist_modeling_dataset.csv`.
5. Save the CSV file in `data/processed/`.

Database credentials must be configured locally and must not be committed to GitHub.

## Run Analysis

Run the Python scripts from the project root directory in the following order:

1. Check the dataset:

   ```bash
   python src/01_load_data.py
   ```

2. Prepare the data and create chronological training, validation, and testing sets:

   ```bash
   python src/02_prepare_data.py
   ```

3. Train the Logistic Regression model:

   ```bash
   python src/03_train_model.py
   ```

4. Tune model settings using validation data:

   ```bash
   python src/04_tune_model.py
   ```

5. Evaluate the final model on the test data and generate outputs:

   ```bash
   python src/05_evaluate_model.py
   ```

## Where Results Live

The project saves its results in the `outputs/` folder.

- `outputs/figures/` contains the model evaluation charts:
  - `top_5_precision_comparison.png`
  - `confusion_matrix.png`

- `outputs/tables/` contains the model evaluation results:
  - `final_model_results.csv`
  - `high_risk_orders.csv` (generated locally and not committed to GitHub)

- `ai/prompts/` contains the documented AI outreach prompt and response.

The processed modeling dataset is stored locally in `data/processed/` and is not included in the Git repository.

## Database Requirements

The SQL extraction script requires access to the BAN5003 PostgreSQL database containing the Olist tables.

The following tables are required:

- `olist.orders`
- `olist.order_reviews`
- `olist.order_items`
- `olist.products`
- `olist.order_payments`

The database is provided for the BAN 5003 course. Users must have their own authorized database connection to execute the SQL script and recreate the modeling dataset.
