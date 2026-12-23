-- Vintage curves: cumulative default rate by months on book, one cohort per issue year.
--
-- Definitions
--   default month   = last_pymnt_d, or issue_d if the borrower never paid
--   months on book  = default month - issue_d, in whole months
--   denominator     = ALL loans issued in that year (paid, running and defaulted)
--
-- Censoring rule
--   A loan is only marked "Charged Off" about $lag months after its last payment. So a default
--   at month m is visible only if issue_d + m + $lag <= $snapshot. A cohort is drawn only up to
--   the month where that holds for its YOUNGEST loan, so every loan counted in the denominator
--   had the same chance to show up in the numerator.

WITH cohort_loans AS (
    SELECT
        year(issue_d) AS cohort,
        issue_d,
        CASE
            WHEN "default" = 1
            THEN date_diff('month', issue_d, coalesce(last_pymnt_d, issue_d))
        END AS default_mob
    FROM loans
),

cohorts AS (
    SELECT
        cohort,
        count(*) AS n_loans,
        date_diff('month', max(issue_d), $snapshot::DATE) - $lag AS observable_mob
    FROM cohort_loans
    GROUP BY cohort
),

-- One row per cohort and month on book that may be shown (none if observable_mob < 0).
grid AS (
    SELECT
        cohort,
        n_loans,
        observable_mob,
        unnest(range(0, least(observable_mob, $max_mob) + 1)) AS mob
    FROM cohorts
),

defaults_per_month AS (
    SELECT cohort, default_mob AS mob, count(*) AS n_defaults
    FROM cohort_loans
    WHERE default_mob IS NOT NULL
    GROUP BY cohort, default_mob
)

SELECT
    g.cohort,
    g.mob,
    g.n_loans,
    g.observable_mob,
    -- running total of defaults up to this month, as a share of the whole cohort
    sum(coalesce(d.n_defaults, 0)) OVER (PARTITION BY g.cohort ORDER BY g.mob) / g.n_loans
        AS cumulative_default_rate
FROM grid AS g
LEFT JOIN defaults_per_month AS d USING (cohort, mob)
ORDER BY g.cohort, g.mob;
