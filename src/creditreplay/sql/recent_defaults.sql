-- Evidence for the charge-off lag: defaults by month of last payment, up to the snapshot.
-- The count falls away in the last few months because those loans are not charged off yet.

SELECT
    last_pymnt_d AS last_payment_month,
    count(*)     AS n_defaults
FROM loans
WHERE "default" = 1
  AND last_pymnt_d > $snapshot::DATE - INTERVAL 12 MONTH
GROUP BY last_pymnt_d
ORDER BY last_pymnt_d;
