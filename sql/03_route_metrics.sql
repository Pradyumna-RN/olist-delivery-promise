-- =============================================================================
-- 03_route_metrics.sql
-- Route = seller_state -> customer_state, on single-seller orders only, so the
-- promise can be attributed to one origin. Routes need >= 100 orders so that a
-- 90th percentile is a usable estimate (with 100 orders the p90 sits between
-- the 89th and 90th order; fewer than that and one late parcel moves the line).
-- =============================================================================

CREATE OR REPLACE TABLE route_metrics AS
WITH single_seller AS (
    SELECT *
    FROM orders_clean
    WHERE n_sellers = 1
      AND purchase_month BETWEEN '2017-01' AND '2018-08'
),
route AS (
    SELECT seller_state || ' -> ' || customer_state AS route,
           seller_state,
           customer_state,
           count(*)                                                   AS orders,
           median(promised_days)                                      AS median_promised_days,
           median(actual_days)                                        AS median_actual_days,
           quantile_cont(actual_days, 0.90)                           AS p90_actual_days,
           quantile_cont(actual_days, 0.95)                           AS p95_actual_days,
           avg(is_late::INT)                                          AS late_rate,
           avg(review_score)                                          AS mean_review,
           avg(low_review::INT)                                       AS low_review_rate,
           median(delay_days)                                         AS median_delay_days
    FROM single_seller
    GROUP BY seller_state, customer_state
)
SELECT route,
       seller_state,
       customer_state,
       orders,
       median_promised_days,
       median_actual_days,
       p90_actual_days,
       p95_actual_days,
       -- positive buffer = promise is padded beyond the p90 delivery
       median_promised_days - p90_actual_days          AS buffer_days,
       -- positive = promise is longer than the typical delivery
       median_promised_days - median_actual_days       AS promise_gap_days,
       round(late_rate * 100, 2)                       AS late_rate_pct,
       round(mean_review, 3)                           AS mean_review,
       round(low_review_rate * 100, 2)                 AS low_review_rate_pct,
       median_delay_days
FROM route
WHERE orders >= 100
ORDER BY orders DESC;

-- Time trend used in the quality notebook: is lateness drifting by month?
CREATE OR REPLACE TABLE monthly_delivery AS
SELECT purchase_month,
       count(*)                              AS orders,
       round(avg(is_late::INT) * 100, 2)     AS late_rate_pct,
       round(avg(delay_days), 2)             AS mean_delay_days,
       round(median(actual_days), 1)         AS median_actual_days,
       round(median(promised_days), 1)       AS median_promised_days,
       round(avg(low_review::INT) * 100, 2)  AS low_review_rate_pct
FROM orders_clean
WHERE purchase_month BETWEEN '2017-01' AND '2018-08'
GROUP BY purchase_month
ORDER BY purchase_month;
