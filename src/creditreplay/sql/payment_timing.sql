-- Why resolved-only data is unrepresentative: defaults and payoffs finish at different speeds.
-- Among loans issued up to $last_known_month (outcomes known), the share of each outcome group
-- whose LAST PAYMENT had happened by month on book m.

WITH finished AS (
    SELECT
        "default" AS outcome,
        date_diff('month', issue_d, coalesce(last_pymnt_d, issue_d)) AS last_payment_mob
    FROM loans
    WHERE issue_d <= $last_known_month::DATE
      AND "default" IS NOT NULL
),

checkpoints AS (
    SELECT unnest([6, 12, 24, 36]) AS mob
)

SELECT
    c.mob,
    avg((f.last_payment_mob <= c.mob)::INT) FILTER (WHERE f.outcome = 1) AS share_of_defaults,
    avg((f.last_payment_mob <= c.mob)::INT) FILTER (WHERE f.outcome = 0) AS share_of_payoffs
FROM checkpoints AS c
CROSS JOIN finished AS f
GROUP BY c.mob
ORDER BY c.mob;
