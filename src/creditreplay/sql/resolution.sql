-- For each issue month: how many loans have a known outcome at the snapshot, and what default
-- rate you get from them.
--
--   resolved              = Fully Paid or defaulted ("default" is not NULL)
--   resolved_default_rate = defaults / resolved   (what "drop unfinished loans" would report)
--   rate_lower            = defaults / all        (no unfinished loan ever defaults)
--   rate_upper            = (defaults + unresolved) / all   (every unfinished loan defaults)
--
-- A month is "known" if it, and every earlier month, is at least $min_resolved resolved.
-- Only then is the resolved rate treated as the eventual default rate.

WITH monthly AS (
    SELECT
        issue_d                                   AS issue_month,
        count(*)                                  AS n_loans,
        count("default")                          AS n_resolved,
        count(*) FILTER (WHERE "default" = 1)     AS n_defaults
    FROM loans
    GROUP BY issue_d
),

rates AS (
    SELECT
        *,
        n_resolved / n_loans                             AS share_resolved,
        n_defaults / nullif(n_resolved, 0)               AS resolved_default_rate,
        n_defaults / n_loans                             AS rate_lower,
        (n_defaults + n_loans - n_resolved) / n_loans    AS rate_upper
    FROM monthly
)

SELECT
    *,
    bool_and(share_resolved >= $min_resolved) OVER (ORDER BY issue_month) AS is_known
FROM rates
ORDER BY issue_month;
