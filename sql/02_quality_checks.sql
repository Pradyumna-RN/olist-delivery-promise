-- =============================================================================
-- 02_quality_checks.sql
-- Every check writes a small table so src/build_dataset.py can export it into
-- reports/tables/ and the README funnel can quote it. Nothing here changes
-- orders_clean; these are diagnostics.
-- =============================================================================

-- 1. Duplicate order_ids in the final table (must be 0).
CREATE OR REPLACE TABLE qc_duplicates AS
SELECT count(*)                                  AS rows_total,
       count(DISTINCT order_id)                  AS distinct_order_ids,
       count(*) - count(DISTINCT order_id)       AS duplicate_rows
FROM orders_clean;

-- 2. Impossible dates: delivered before purchased, or promised before purchased.
CREATE OR REPLACE TABLE qc_bad_dates AS
SELECT count(*) FILTER (WHERE delivered_at < purchased_at)        AS delivered_before_purchase,
       count(*) FILTER (WHERE estimated_at < purchased_at)        AS estimate_before_purchase,
       count(*) FILTER (WHERE actual_days < 0)                    AS negative_actual_days,
       count(*) FILTER (WHERE promised_days < 0)                  AS negative_promised_days
FROM orders_clean;

-- 3. Review scores outside the documented 1-5 scale (checked on the raw file,
--    before the join, so dropping rows cannot hide a coding error).
CREATE OR REPLACE TABLE qc_bad_reviews AS
SELECT count(*)                                              AS reviews_raw,
       count(*) FILTER (WHERE review_score NOT BETWEEN 1 AND 5) AS reviews_out_of_range,
       count(*) FILTER (WHERE review_score IS NULL)          AS reviews_null
FROM stg_reviews;

-- 4. Null counts per analysis column.
CREATE OR REPLACE TABLE qc_nulls AS
SELECT 'weight_g'    AS column_name, count(*) FILTER (WHERE weight_g IS NULL)    AS n_null, count(*) AS n_rows FROM orders_clean
UNION ALL SELECT 'volume_cm3',      count(*) FILTER (WHERE volume_cm3 IS NULL),      count(*) FROM orders_clean
UNION ALL SELECT 'freight_value',   count(*) FILTER (WHERE freight_value IS NULL),   count(*) FROM orders_clean
UNION ALL SELECT 'item_price',      count(*) FILTER (WHERE item_price IS NULL),      count(*) FROM orders_clean
UNION ALL SELECT 'distance_km',     count(*) FILTER (WHERE distance_km IS NULL),     count(*) FROM orders_clean
UNION ALL SELECT 'review_score',    count(*) FILTER (WHERE review_score IS NULL),    count(*) FROM orders_clean
UNION ALL SELECT 'category (unknown)', count(*) FILTER (WHERE category = 'unknown'), count(*) FROM orders_clean
UNION ALL SELECT 'seller_state',    count(*) FILTER (WHERE seller_state IS NULL),    count(*) FROM orders_clean;

-- 5. Orders per month, so odd spikes or gaps are visible before modelling.
CREATE OR REPLACE TABLE qc_monthly AS
SELECT purchase_month, count(*) AS orders, round(avg(delay_days), 2) AS mean_delay_days
FROM orders_clean
GROUP BY purchase_month
ORDER BY purchase_month;

-- 6. Row-count funnel from the raw file to the analysis table.
CREATE OR REPLACE TABLE qc_funnel AS
WITH o AS (SELECT * FROM stg_orders),
     base AS (
        SELECT o.order_id,
               o.order_status,
               o.order_delivered_customer_date,
               i.order_id IS NOT NULL AS has_items,
               r.order_id IS NOT NULL AS has_review
        FROM o
        LEFT JOIN (SELECT DISTINCT order_id FROM stg_items) i   ON i.order_id = o.order_id
        LEFT JOIN (SELECT DISTINCT order_id FROM stg_reviews) r ON r.order_id = o.order_id
     )
SELECT 1 AS step_no, 'All orders in olist_orders_dataset.csv' AS step, count(*) AS n FROM base
UNION ALL
SELECT 2, 'Status = delivered', count(*) FROM base WHERE order_status = 'delivered'
UNION ALL
SELECT 3, '+ delivered and estimated dates present',
       count(*) FROM base WHERE order_status = 'delivered'
             AND order_delivered_customer_date IS NOT NULL
UNION ALL
SELECT 4, '+ has at least one order item',
       count(*) FROM base WHERE order_status = 'delivered' AND order_delivered_customer_date IS NOT NULL AND has_items
UNION ALL
SELECT 5, '+ has at least one review (latest kept)',
       count(*) FROM base WHERE order_status = 'delivered' AND order_delivered_customer_date IS NOT NULL AND has_items AND has_review
UNION ALL
SELECT 6, 'Final orders_clean rows (one row per order, all months)',
       count(*) FROM orders_clean
UNION ALL
SELECT 7, '+ inside 2017-01 to 2018-08 analysis window',
       count(*) FROM orders_clean WHERE purchase_month BETWEEN '2017-01' AND '2018-08'
ORDER BY step_no;

-- 7. Multi-review orders removed by the dedupe, for the README caveat.
CREATE OR REPLACE TABLE qc_review_dedupe AS
SELECT count(*)                                        AS review_rows_raw,
       count(DISTINCT order_id)                        AS orders_with_review,
       count(*) - count(DISTINCT order_id)             AS extra_review_rows_dropped
FROM stg_reviews;

-- 8. How many raw review lines the CSV reader could not parse. The scan has to
-- run before the rejects table exists, so it is materialised in two steps.
CREATE OR REPLACE TABLE _reviews_scan AS
SELECT * FROM read_csv_auto('{{RAW}}/olist_order_reviews_dataset.csv', header = true,
                            ignore_errors = true, store_rejects = true,
                            rejects_table = '_rejects_reviews');

CREATE OR REPLACE TABLE qc_review_rejects AS
SELECT count(*) AS rejected_lines FROM _rejects_reviews;
