-- Share of loans with each feature missing, by issue month.
-- Input view: loan_features (issue_d plus one column per approved model feature).

WITH flags AS (
    -- Turn every feature into TRUE (missing) / FALSE (present), keeping its name.
    SELECT
        issue_d AS issue_month,
        COLUMNS(* EXCLUDE (issue_d)) IS NULL AS "\0"
    FROM loan_features
),

long_form AS (
    -- One row per loan and feature, so a single GROUP BY covers all features.
    UNPIVOT flags
    ON COLUMNS(* EXCLUDE (issue_month))
    INTO NAME feature VALUE is_missing
)

SELECT
    issue_month,
    feature,
    count(*)             AS n_loans,
    count_if(is_missing) AS n_missing,
    avg(is_missing::INT) AS share_missing
FROM long_form
GROUP BY issue_month, feature
ORDER BY feature, issue_month;
