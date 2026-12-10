
-- ============================================================
-- Predictive Maintenance & Failure Analytics System
-- Sprint 4: SQL Analytics
-- ============================================================

-- 1. Dataset overview
SELECT
    COUNT(*) AS total_readings,
    SUM(actual_failure) AS actual_failures,
    COUNT(*) - SUM(actual_failure) AS non_failure_records,
    ROUND(AVG(actual_failure::numeric) * 100, 2)
        AS failure_percentage
FROM machine_readings;


-- 2. Actual versus predicted failures
SELECT
    COUNT(*) AS total_predictions,
    SUM(CASE WHEN mr.actual_failure = 1 THEN 1 ELSE 0 END)
        AS actual_failures,
    SUM(CASE WHEN fp.predicted_failure = 1 THEN 1 ELSE 0 END)
        AS predicted_failures
FROM failure_predictions fp
JOIN machine_readings mr
    ON mr.reading_id = fp.reading_id;


-- 3. Confusion matrix
SELECT
    mr.actual_failure,
    fp.predicted_failure,
    COUNT(*) AS record_count
FROM failure_predictions fp
JOIN machine_readings mr
    ON mr.reading_id = fp.reading_id
GROUP BY
    mr.actual_failure,
    fp.predicted_failure
ORDER BY
    mr.actual_failure,
    fp.predicted_failure;


-- 4. Prediction performance metrics
WITH prediction_results AS (
    SELECT
        mr.actual_failure,
        fp.predicted_failure
    FROM failure_predictions fp
    JOIN machine_readings mr
        ON mr.reading_id = fp.reading_id
),
confusion AS (
    SELECT
        COUNT(*) FILTER (
            WHERE actual_failure = 1 AND predicted_failure = 1
        ) AS true_positives,

        COUNT(*) FILTER (
            WHERE actual_failure = 0 AND predicted_failure = 0
        ) AS true_negatives,

        COUNT(*) FILTER (
            WHERE actual_failure = 0 AND predicted_failure = 1
        ) AS false_positives,

        COUNT(*) FILTER (
            WHERE actual_failure = 1 AND predicted_failure = 0
        ) AS false_negatives,

        COUNT(*) AS total
    FROM prediction_results
)
SELECT
    true_positives,
    true_negatives,
    false_positives,
    false_negatives,

    ROUND(
        (true_positives + true_negatives)::numeric / total,
        4
    ) AS accuracy,

    ROUND(
        true_positives::numeric /
        NULLIF(true_positives + false_positives, 0),
        4
    ) AS precision,

    ROUND(
        true_positives::numeric /
        NULLIF(true_positives + false_negatives, 0),
        4
    ) AS recall

FROM confusion;


-- 5. Highest predicted failure probabilities
SELECT
    mr.source_record_index,
    mr.product_type,
    mr.actual_failure,
    fp.predicted_failure,
    fp.predicted_probability
FROM failure_predictions fp
JOIN machine_readings mr
    ON mr.reading_id = fp.reading_id
ORDER BY fp.predicted_probability DESC
LIMIT 20;


-- 6. Average predicted probability by product type
SELECT
    mr.product_type,
    COUNT(*) AS prediction_count,
    ROUND(
        AVG(fp.predicted_probability)::numeric,
        4
    ) AS average_predicted_probability
FROM failure_predictions fp
JOIN machine_readings mr
    ON mr.reading_id = fp.reading_id
GROUP BY mr.product_type
ORDER BY average_predicted_probability DESC;


-- 7. Registered model performance
SELECT
    model_name,
    training_date,
    cv_average_precision,
    evaluation_metrics ->> 'accuracy' AS test_accuracy,
    evaluation_metrics ->> 'precision' AS test_precision,
    evaluation_metrics ->> 'recall' AS test_recall,
    evaluation_metrics ->> 'f1' AS test_f1,
    evaluation_metrics ->> 'roc_auc' AS test_roc_auc,
    evaluation_metrics ->> 'average_precision' AS test_average_precision
FROM model_runs;
