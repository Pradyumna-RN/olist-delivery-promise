-- =============================================================================
-- 01_build_orders.sql
-- Builds one order-level analysis table from the raw Olist CSVs.
-- Run through src/build_dataset.py (it replaces {{RAW}} with data/raw).
--
-- Grain: one row per order_id, delivered orders only, with at least one item
-- and at least one review. Filters are counted in 02_quality_checks.sql.
-- =============================================================================

-- ---------------------------------------------------------------- staging ---
CREATE OR REPLACE VIEW stg_orders AS
SELECT * FROM read_csv_auto('{{RAW}}/olist_orders_dataset.csv', header = true);

CREATE OR REPLACE VIEW stg_items AS
SELECT * FROM read_csv_auto('{{RAW}}/olist_order_items_dataset.csv', header = true);

CREATE OR REPLACE VIEW stg_payments AS
SELECT * FROM read_csv_auto('{{RAW}}/olist_order_payments_dataset.csv', header = true);

-- The reviews file contains a handful of malformed lines (unbalanced quotes in
-- free-text comments). ignore_errors skips them; 02_quality_checks.sql counts
-- them so the loss is disclosed rather than hidden.
CREATE OR REPLACE VIEW stg_reviews AS
SELECT * FROM read_csv_auto('{{RAW}}/olist_order_reviews_dataset.csv',
                            header = true, ignore_errors = true);

CREATE OR REPLACE VIEW stg_customers AS
SELECT * FROM read_csv_auto('{{RAW}}/olist_customers_dataset.csv', header = true);

CREATE OR REPLACE VIEW stg_products AS
SELECT * FROM read_csv_auto('{{RAW}}/olist_products_dataset.csv', header = true);

CREATE OR REPLACE VIEW stg_sellers AS
SELECT * FROM read_csv_auto('{{RAW}}/olist_sellers_dataset.csv', header = true);

CREATE OR REPLACE VIEW stg_geo AS
SELECT * FROM read_csv_auto('{{RAW}}/olist_geolocation_dataset.csv', header = true);

CREATE OR REPLACE VIEW stg_category AS
SELECT * FROM read_csv_auto('{{RAW}}/product_category_name_translation.csv', header = true);

-- ------------------------------------------------------------- reviews ------
-- Gotcha #2: some orders carry several reviews. Keep the latest answer per
-- order; review_id breaks ties so the result is deterministic.
CREATE OR REPLACE TABLE reviews_latest AS
SELECT order_id, review_id, review_score
FROM (
    SELECT order_id,
           review_id,
           review_score,
           row_number() OVER (
               PARTITION BY order_id
               ORDER BY review_answer_timestamp DESC, review_id DESC
           ) AS rn
    FROM stg_reviews
)
WHERE rn = 1;

-- --------------------------------------------------------------- items ------
-- Gotcha #3: several items and several sellers per order. Aggregate to order
-- level here; orders with one seller are flagged for route analysis.
CREATE OR REPLACE TABLE order_items_agg AS
SELECT order_id,
       count(*)                                   AS n_items,
       count(DISTINCT seller_id)                  AS n_sellers,
       min(seller_id)                             AS seller_id,
       sum(price)                                 AS item_price,
       sum(freight_value)                         AS freight_value,
       count(DISTINCT product_id)                 AS n_products
FROM stg_items
GROUP BY order_id;

-- Product weight / volume / dominant category, aggregated per order.
-- Dominant category = category of the highest-priced item on the order.
CREATE OR REPLACE TABLE order_products_agg AS
SELECT i.order_id,
       sum(p.product_weight_g)                                       AS weight_g,
       sum(p.product_length_cm * p.product_height_cm * p.product_width_cm) AS volume_cm3,
       count(DISTINCT p.product_category_name)                       AS n_categories,
       arg_max(p.product_category_name, i.price)                     AS category_pt
FROM stg_items i
LEFT JOIN stg_products p ON p.product_id = i.product_id
GROUP BY i.order_id;

-- ------------------------------------------------------------ payments ------
CREATE OR REPLACE TABLE order_payments_agg AS
SELECT order_id,
       sum(payment_value)                                AS payment_total,
       max(payment_installments)                         AS max_installments,
       arg_max(payment_type, payment_value)              AS payment_type
FROM stg_payments
GROUP BY order_id;

-- --------------------------------------------------------- geolocation ------
-- Gotcha #5: many rows per zip prefix. Use the median coordinate per prefix and
-- count how many orders end up without a distance further down.
CREATE OR REPLACE TABLE geo_prefix AS
SELECT geolocation_zip_code_prefix        AS zip_prefix,
       median(geolocation_lat)            AS lat,
       median(geolocation_lng)            AS lng,
       count(*)                           AS n_geo_rows
FROM stg_geo
GROUP BY geolocation_zip_code_prefix;

-- ------------------------------------------------------- order-level table --
-- Gotcha #4: estimated delivery is a date with no meaningful time. Every day
-- metric below compares dates, so a same-day delivery is 0 days late.
CREATE OR REPLACE TABLE orders_clean AS
SELECT
    o.order_id,
    o.customer_id,
    c.customer_unique_id,
    c.customer_state,
    c.customer_zip_code_prefix,
    i.seller_id,
    s.seller_state,
    s.seller_zip_code_prefix,
    i.n_items,
    i.n_sellers,
    i.n_products,
    i.item_price,
    i.freight_value,
    p.weight_g,
    p.volume_cm3,
    p.n_categories,
    coalesce(t.product_category_name_english, p.category_pt, 'unknown') AS category,
    pay.payment_total,
    pay.max_installments,
    pay.payment_type,
    r.review_score,
    o.order_purchase_timestamp                 AS purchased_at,
    o.order_delivered_customer_date            AS delivered_at,
    o.order_estimated_delivery_date            AS estimated_at,
    -- metric definitions (documented in the README)
    date_diff('day', o.order_purchase_timestamp::DATE,
                     o.order_estimated_delivery_date::DATE)      AS promised_days,
    date_diff('day', o.order_purchase_timestamp::DATE,
                     o.order_delivered_customer_date::DATE)      AS actual_days,
    date_diff('day', o.order_estimated_delivery_date::DATE,
                     o.order_delivered_customer_date::DATE)      AS delay_days,
    date_diff('day', o.order_estimated_delivery_date::DATE,
                     o.order_delivered_customer_date::DATE) > 0  AS is_late,
    r.review_score <= 2                                          AS low_review,
    (s.seller_state = c.customer_state)                          AS same_state,
    strftime(o.order_purchase_timestamp, '%Y-%m')                 AS purchase_month,
    -- great-circle distance in km between zip-prefix medians
    CASE WHEN gc.lat IS NULL OR gs.lat IS NULL THEN NULL ELSE
        6371 * 2 * asin(sqrt(
            pow(sin(radians(gc.lat - gs.lat) / 2), 2) +
            cos(radians(gs.lat)) * cos(radians(gc.lat)) *
            pow(sin(radians(gc.lng - gs.lng) / 2), 2)
        ))
    END                                                          AS distance_km
FROM stg_orders o
JOIN stg_customers c     ON c.customer_id = o.customer_id
JOIN order_items_agg i   ON i.order_id = o.order_id
JOIN stg_sellers s       ON s.seller_id = i.seller_id
JOIN reviews_latest r    ON r.order_id = o.order_id
LEFT JOIN order_products_agg p  ON p.order_id = o.order_id
LEFT JOIN order_payments_agg pay ON pay.order_id = o.order_id
LEFT JOIN geo_prefix gc  ON gc.zip_prefix = c.customer_zip_code_prefix
LEFT JOIN geo_prefix gs  ON gs.zip_prefix = s.seller_zip_code_prefix
LEFT JOIN stg_category t ON t.product_category_name = p.category_pt
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date IS NOT NULL
  AND o.order_estimated_delivery_date IS NOT NULL
  AND r.review_score IS NOT NULL;
