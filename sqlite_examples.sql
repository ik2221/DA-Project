-- Group by tertiles
SELECT
    CASE
        WHEN price < 50000 THEN '0 - 49K'
        WHEN price >= 50000 AND price < 100000 THEN '50 - 99K'
        ELSE '100K+'
    END AS price_range,
    COUNT(*)
FROM listings
GROUP BY price_range;

-- Group by every $100,000 increment
SELECT
    (price / 100_000) * 100_000 AS minPrice,
    ((price / 100_000) + 1) * 100_000 - 1 AS maxPrice,
    COUNT(*)
FROM listings
GROUP BY price / 100_000;

