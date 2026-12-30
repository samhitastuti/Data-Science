# NYC Taxi Demand Analysis Pipeline

## Overview

This project analyses NYC Yellow Taxi trip data using
PySpark to identify high-demand zones, unusual demand
patterns and earnings opportunities.

## Dataset

- Yellow Taxi January 2025
- Yellow Taxi February 2025
- Yellow Taxi March 2025
- Taxi Zone Lookup

## Technologies

- Python
- PySpark
- Pandas
- Matplotlib
- Seaborn
- Parquet

## Data Processing

1. Loaded monthly Parquet datasets.
2. Reconciled schemas using unionByName.
3. Validated trip duration, distance, fare and dates.
4. Stored accepted and rejected records separately.
5. Joined taxi zone information using broadcast join.

## Demand Analysis

Trips were aggregated by pickup zone, date and hour.
Zone-hour summaries were generated to identify
high-demand locations and time periods.

## Anomaly Detection

Window functions were used to calculate the mean and
standard deviation for each zone, hour and weekday.

Observations outside three standard deviations were
flagged as anomalies.

## Earnings Analysis

Gross trip revenue was calculated using fare and tip.

Gross revenue per trip-time hour was calculated for
each pickup zone and hour.

## Performance Analysis

Python UDF and built-in Spark expressions were compared.

Execution plans were inspected using explain("formatted").

## Visualisations

- Zone-by-hour demand heatmap
- Earnings per hour chart
- Anomaly timeline

## Findings

Add actual findings after running the pipeline.

## Recommendations

Add three data-supported recommendations based on the
highest-demand and highest-earning zone-hour pairs.

## Runtime Measurements

Record baseline and optimised pipeline execution times.

## Conclusion

The project demonstrates distributed data processing,
data quality validation, aggregation, window functions,
anomaly detection and Spark performance optimisation.