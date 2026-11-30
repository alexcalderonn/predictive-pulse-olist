# Predicting Low Customer Review Scores for Olist Orders

## Project Summary

Predictive Pulse is a business analytics project focused on identifying Olist orders that are most likely to receive low customer review scores (1 or 2).

The goal is to help Olist's Customer Experience team prioritize proactive customer service outreach by identifying the highest-risk 5% of eligible orders.

The project uses historical Olist order, review, and order-item data stored in PostgreSQL. Each observation represents one order (`order_id`).

A Logistic Regression classification model estimates the likelihood of a low customer review score using information available before delivery. Model performance is evaluated using recall and precision among the highest-risk 5% of orders.

The project supports human decision-making. Model predictions help prioritize orders for review, while any customer outreach message drafted with AI requires human verification and approval.

## Executive Summary

Decision. Olist's Customer Experience team cannot contact every customer before delivery, so it must decide where limited outreach capacity will do the most good. This project supports that decision: which orders should receive proactive, human-reviewed outreach because they are most likely to result in a low review score (1–2 stars)? We recommend contacting the highest-risk 5% of orders identified by the model.

Method. We built one record per order for 95,745 historical Olist orders from the BAN5003 PostgreSQL database (SQL in sql/01_build_modeling_dataset.sql), using 17 predictors available before delivery: item, product, and seller counts; price and freight; product weight and dimensions; payment behavior; and estimated delivery time. A logistic regression model was trained on the first 60% of orders chronologically, tuned on the next 20% (class weight {0: 1, 1: 2}; threshold 0.30), and evaluated on the final 20% (19,149 orders).

Result. Low-review orders were 9.7% of the test set. Flagging the highest-risk 5% (958 orders) identified 274 of them — a precision of 28.6%, roughly three times the base rate, and a recall of 14.8%. Overall discrimination was modest (ROC AUC 0.574; accuracy 86.5%), so the model's value is in ranking orders for review, not in predicting any single order with certainty.

Recommendation. Use the model's ranked list to prioritize outreach to the top 5% of orders. At that capacity, about 1 in 3.5 contacts reaches a customer who would otherwise leave a low score, versus about 1 in 10 under random selection. Every outreach message should be reviewed and approved by a person before sending; our AI-drafted example and its human review are documented in ai/prompts/.

Limits. The model uses only pre-delivery information and cannot capture delivery-experience factors that occur later, which likely limits its accuracy. Performance may drift if the low-review rate shifts (it was 13.3% in training versus 9.7% in testing). Finally, reproducing the analysis requires regenerating the modeling dataset from the BAN5003 database, as the processed CSV is not stored in the repository.

A one-page PDF version of this summary is available in executive_summary.pdf.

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
