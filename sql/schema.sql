-- Database schema


CREATE TABLE IF NOT EXISTS monitoring_stations (
    station_id BIGINT PRIMARY KEY,
    station_name TEXT NOT NULL,
    city VARCHAR(100) NOT NULL,
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS pollutant_measurements (
    measurement_id BIGSERIAL PRIMARY KEY,
    station_id BIGINT NOT NULL,
    sensor_id BIGINT NOT NULL,
    date DATE NOT NULL,
    parameter VARCHAR(20) NOT NULL,
    value DOUBLE PRECISION NOT NULL,
    unit VARCHAR(20),
    percent_coverage DOUBLE PRECISION,

    FOREIGN KEY (station_id)
        REFERENCES monitoring_stations(station_id),

    UNIQUE (sensor_id, date),

    CHECK (value >= 0),

    CHECK (percent_coverage BETWEEN 0 AND 100)
);

CREATE TABLE IF NOT EXISTS daily_measurements (
    station_id BIGINT NOT NULL,
    date DATE NOT NULL,
    pm25 DOUBLE PRECISION NOT NULL,
    sensor_count INTEGER,
    mean_coverage DOUBLE PRECISION,

    PRIMARY KEY (station_id, date),

    FOREIGN KEY (station_id)
        REFERENCES monitoring_stations(station_id),

    CHECK (pm25 >= 0)
);

CREATE INDEX IF NOT EXISTS idx_measurement_date
ON pollutant_measurements(date);

CREATE INDEX IF NOT EXISTS idx_station_city
ON monitoring_stations(city);

CREATE INDEX IF NOT EXISTS idx_daily_date
ON daily_measurements(date);
