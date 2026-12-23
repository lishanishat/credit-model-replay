-- The same counts pooled over one window of issue months (both ends included).

SELECT
    count(*)                                            AS n_loans,
    count(*) - count("default")                         AS n_unresolved,
    count("default") / count(*)                         AS share_resolved,
    count(*) FILTER (WHERE "default" = 1) / nullif(count("default"), 0)
                                                        AS resolved_default_rate,
    count(*) FILTER (WHERE "default" = 1) / count(*)    AS rate_lower,
    (count(*) FILTER (WHERE "default" = 1) + count(*) - count("default")) / count(*)
                                                        AS rate_upper
FROM loans
WHERE issue_d BETWEEN $first_month::DATE AND $last_month::DATE;
