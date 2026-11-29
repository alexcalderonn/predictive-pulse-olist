
-- =====================================================
-- Predictive Pulse
-- File: 01_build_modeling_dataset.sql
-- Purpose: Build an order-level modeling dataset
-- =====================================================

-- Step 1: Create one review outcome per order.

WITH review_summary AS (
    SELECT
        order_id,
        COUNT(*) AS review_count,
        MIN(
            CASE WHEN review_score IN (1, 2) THEN 1 ELSE 0 END
        ) AS min_low_review,
        MAX(
            CASE WHEN review_score IN (1, 2) THEN 1 ELSE 0 END
        ) AS max_low_review
    FROM olist.order_reviews
    GROUP BY order_id
),

review_target AS (
    SELECT
        order_id,
        max_low_review AS low_review
    FROM review_summary
    WHERE min_low_review = max_low_review
),

-- Step 2: Combine item information into one row per order.

item_summary AS (
    SELECT
        oi.order_id,
        COUNT(*) AS item_count,
        COUNT(DISTINCT oi.product_id) AS unique_product_count,
        COUNT(DISTINCT oi.seller_id) AS seller_count,
        SUM(oi.price) AS total_price,
        SUM(oi.freight_value) AS total_freight,
        AVG(p.product_weight_g) AS avg_product_weight_g,
        AVG(p.product_length_cm) AS avg_product_length_cm,
        AVG(p.product_height_cm) AS avg_product_height_cm,
        AVG(p.product_width_cm) AS avg_product_width_cm
    FROM olist.order_items oi
    LEFT JOIN olist.products p
        ON oi.product_id = p.product_id
    GROUP BY oi.order_id
),

-- Step 3: Combine payment information into one row per order.

payment_summary AS (
    SELECT
        order_id,
        COUNT(*) AS payment_count,
        SUM(payment_value) AS total_payment_value,
        MAX(payment_installments) AS max_installments,
        MAX(CASE WHEN payment_type = 'credit_card' THEN 1 ELSE 0 END)
            AS used_credit_card,
        MAX(CASE WHEN payment_type = 'boleto' THEN 1 ELSE 0 END)
            AS used_boleto,
        MAX(CASE WHEN payment_type = 'voucher' THEN 1 ELSE 0 END)
            AS used_voucher,
        MAX(CASE WHEN payment_type = 'debit_card' THEN 1 ELSE 0 END)
            AS used_debit_card
    FROM olist.order_payments
    GROUP BY order_id
)

-- Step 4: Combine everything into one order-level dataset.

SELECT
    o.order_id,
    o.order_purchase_timestamp,
    o.order_estimated_delivery_date,
    rt.low_review,
    i.item_count,
    i.unique_product_count,
    i.seller_count,
    i.total_price,
    i.total_freight,
    i.avg_product_weight_g,
    i.avg_product_length_cm,
    i.avg_product_height_cm,
    i.avg_product_width_cm,
    p.payment_count,
    p.total_payment_value,
    p.max_installments,
    p.used_credit_card,
    p.used_boleto,
    p.used_voucher,
    p.used_debit_card
FROM olist.orders o
INNER JOIN review_target rt
    ON o.order_id = rt.order_id
LEFT JOIN item_summary i
    ON o.order_id = i.order_id
INNER JOIN payment_summary p
    ON o.order_id = p.order_id
WHERE o.order_status = 'delivered'
ORDER BY o.order_purchase_timestamp;
