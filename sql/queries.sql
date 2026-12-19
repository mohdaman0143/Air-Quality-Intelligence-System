-- SQL analysis queries


-- ==========================================
-- AIR QUALITY POLLUTION ANALYSIS
-- ==========================================


-- 1. View monitoring stations

SELECT *
FROM monitoring_stations
LIMIT 10;


-- 2. View daily pollution data

SELECT *
FROM daily_measurements
LIMIT 10;


-- 3. Total monitoring stations by city

SELECT
    city,
    COUNT(*) AS total_stations
FROM monitoring_stations
GROUP BY city
ORDER BY total_stations DESC;


-- 4. Overall PM2.5 statistics

SELECT
    COUNT(*) AS total_records,
    ROUND(AVG(pm25)::numeric, 2) AS average_pm25,
    MIN(pm25) AS minimum_pm25,
    MAX(pm25) AS maximum_pm25
FROM daily_measurements;


-- 5. Average pollution by city
-- Equal weight for each observed city-day

WITH city_daily AS (
    SELECT
        s.city,
        d.date,
        AVG(d.pm25) AS daily_pm25
    FROM daily_measurements d
    JOIN monitoring_stations s
        ON d.station_id = s.station_id
    GROUP BY s.city, d.date
)

SELECT
    city,
    ROUND(AVG(daily_pm25)::numeric, 2) AS average_pm25,
    COUNT(*) AS observed_days
FROM city_daily
GROUP BY city
ORDER BY average_pm25 DESC;


-- 6. Monthly pollution trends

WITH city_daily AS (
    SELECT
        s.city,
        d.date,
        AVG(d.pm25) AS daily_pm25
    FROM daily_measurements d
    JOIN monitoring_stations s
        ON d.station_id = s.station_id
    GROUP BY s.city, d.date
)

SELECT
    city,
    DATE_TRUNC('month', date)::date AS month,
    ROUND(AVG(daily_pm25)::numeric, 2) AS average_pm25,
    COUNT(*) AS observed_days
FROM city_daily
GROUP BY city, DATE_TRUNC('month', date)
ORDER BY city, month;


-- 7. Top 10 stations by average pollution
-- Minimum 90 observed days

SELECT
    s.station_name,
    s.city,
    ROUND(AVG(d.pm25)::numeric, 2) AS average_pm25,
    COUNT(*) AS observed_days
FROM daily_measurements d
JOIN monitoring_stations s
    ON d.station_id = s.station_id
GROUP BY
    s.station_id,
    s.station_name,
    s.city
HAVING COUNT(*) >= 90
ORDER BY average_pm25 DESC
LIMIT 10;


-- 8. PM2.5 concentration categories
-- Custom analytical bands, NOT official AQI

SELECT
    CASE
        WHEN pm25 <= 30 THEN '0-30'
        WHEN pm25 <= 60 THEN '30-60'
        WHEN pm25 <= 90 THEN '60-90'
        WHEN pm25 <= 120 THEN '90-120'
        ELSE 'Above 120'
    END AS concentration_band,
    COUNT(*) AS total_records
FROM daily_measurements
GROUP BY 1
ORDER BY total_records DESC;


-- 9. Seven-calendar-day rolling average
-- Require all seven days to be present

WITH rolling AS (
    SELECT
        station_id,
        date,
        pm25,

        AVG(pm25) OVER (
            PARTITION BY station_id
            ORDER BY date::timestamp
            RANGE BETWEEN INTERVAL '6 days' PRECEDING
            AND CURRENT ROW
        ) AS rolling_avg,

        COUNT(*) OVER (
            PARTITION BY station_id
            ORDER BY date::timestamp
            RANGE BETWEEN INTERVAL '6 days' PRECEDING
            AND CURRENT ROW
        ) AS available_days

    FROM daily_measurements
)

SELECT
    station_id,
    date,
    pm25,
    CASE
        WHEN available_days = 7
        THEN ROUND(rolling_avg::numeric, 2)
    END AS rolling_7_day_avg
FROM rolling
ORDER BY station_id, date;


-- 10. City pollution ranking using CTE

WITH city_daily AS (
    SELECT
        s.city,
        d.date,
        AVG(d.pm25) AS daily_pm25
    FROM daily_measurements d
    JOIN monitoring_stations s
        ON d.station_id = s.station_id
    GROUP BY s.city, d.date
),

city_average AS (
    SELECT
        city,
        AVG(daily_pm25) AS average_pm25
    FROM city_daily
    GROUP BY city
)

SELECT
    city,
    ROUND(average_pm25::numeric, 2) AS average_pm25,

    DENSE_RANK() OVER (
        ORDER BY average_pm25 DESC
    ) AS pollution_rank

FROM city_average;


-- 11. Day-over-day pollution change

WITH previous_reading AS (
    SELECT
        station_id,
        date,
        pm25,

        LAG(pm25) OVER (
            PARTITION BY station_id
            ORDER BY date
        ) AS previous_pm25,

        LAG(date) OVER (
            PARTITION BY station_id
            ORDER BY date
        ) AS previous_date

    FROM daily_measurements
)

SELECT
    station_id,
    date,
    pm25,
    previous_pm25,

    CASE
        WHEN date - previous_date = 1
        THEN ROUND(
            (pm25 - previous_pm25)::numeric, 2
        )
    END AS daily_change

FROM previous_reading
ORDER BY station_id, date;


-- 12. Yearly pollution trends

WITH city_daily AS (
    SELECT
        s.city,
        d.date,
        AVG(d.pm25) AS daily_pm25
    FROM daily_measurements d
    JOIN monitoring_stations s
        ON d.station_id = s.station_id
    GROUP BY s.city, d.date
)

SELECT
    city,
    EXTRACT(YEAR FROM date) AS year,
    ROUND(AVG(daily_pm25)::numeric, 2) AS average_pm25,
    COUNT(*) AS observed_days
FROM city_daily
GROUP BY city, EXTRACT(YEAR FROM date)
ORDER BY city, year;

