-- Representative read-only SELECT queries for use with samples/sample_schema.sql.
-- Run any single query below individually via the CLI (single-statement safety enforced).

-- 1. Potential full table scan (unindexed total_cents filter -> SQL001)
SELECT id, customer_id, total_cents
FROM orders
WHERE total_cents > 5000;

-- 2. Index-assisted filtering (uses idx_orders_customer_placed -> SQL004)
SELECT id, placed_at, total_cents
FROM orders
WHERE customer_id = 42 AND placed_at >= '2026-01-01';

-- 3. Temporary B-tree for ORDER BY on unindexed column (SQL001 + SQL002)
SELECT id, customer_id, total_cents
FROM orders
ORDER BY total_cents DESC;

-- 4. JOIN operation combining index search and sorting
SELECT c.email, o.id AS order_id, o.total_cents
FROM customers AS c
INNER JOIN orders AS o ON o.customer_id = c.id
WHERE o.status = 'paid'
ORDER BY o.placed_at DESC;

-- 5. Compound query plan with UNION deduplication (SQL005)
SELECT customer_id
FROM orders
WHERE status = 'paid'
UNION
SELECT id
FROM customers
WHERE country_code = 'US';
