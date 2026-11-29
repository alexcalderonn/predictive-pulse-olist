# Predicting Low Customer Review Scores for Olist Orders

## Project Summary

Predictive Pulse is a business analytics project focused on identifying Olist orders that are most likely to receive low customer review scores (1 or 2).

The goal is to help Olist's Customer Experience team prioritize proactive customer service outreach by identifying the highest-risk 5% of eligible orders.

The project uses historical Olist order, review, and order-item data stored in PostgreSQL. Each observation represents one order (`order_id`).

A Logistic Regression classification model will estimate the likelihood of a low customer review score using information available before delivery. Model performance will be evaluated using recall and precision among the highest-risk 5% of orders.

The project is designed to support human decision-making. Model predictions will help prioritize orders for review, while any customer outreach message drafted with AI will require human verification and approval.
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
  - `high_risk_orders.csv`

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
# predictive-pulse-olist
BAN 5003 Final Project - Predicting Low Customer Review Scores for Olist Orders
