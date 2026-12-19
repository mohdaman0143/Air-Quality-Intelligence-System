
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/processed/daily_measurements.csv"

REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Chart styling
sns.set_theme(style="whitegrid")

plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["figure.dpi"] = 120


def save_chart(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved chart: {filename}")


def main():

    if not INPUT_FILE.exists():
        print("ERROR: Cleaned dataset not found.")
        return

    # Load dataset
    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["pm25"] = pd.to_numeric(
        df["pm25"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", "city", "pm25"]
    ).copy()

    if df.empty:
        print("ERROR: No valid data available.")
        return

    # Create date features
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.month_name()
    df["day_of_week"] = df["date"].dt.day_name()

    season_mapping = {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Summer",
        4: "Summer",
        5: "Summer",
        6: "Monsoon",
        7: "Monsoon",
        8: "Monsoon",
        9: "Monsoon",
        10: "Post-Monsoon",
        11: "Post-Monsoon"
    }

    df["season"] = df["month"].map(season_mapping)

    # Dataset overview
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print("\nDataset shape:", df.shape)

    print("\nDataset information:")
    df.info()

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nStatistical summary:")
    print(df["pm25"].describe())

    print("\nTotal cities:", df["city"].nunique())
    print("Total stations:", df["station_id"].nunique())

    print("\nDate range:")
    print(df["date"].min(), "to", df["date"].max())

    # City-day averages
    city_daily = df.groupby(
        ["city", "date"],
        as_index=False
    ).agg(
        pm25=("pm25", "mean"),
        station_count=("station_id", "nunique")
    )

    city_daily["year"] = city_daily["date"].dt.year
    city_daily["month"] = city_daily["date"].dt.month

    city_daily["season"] = (
        city_daily["month"].map(season_mapping)
    )

    # 1. City-wise pollution comparison
    city_summary = city_daily.groupby(
        "city"
    )["pm25"].agg(
        ["mean", "median", "min", "max", "count"]
    ).round(2)

    city_summary = city_summary.sort_values(
        "mean",
        ascending=False
    )

    city_summary.to_csv(
        REPORT_DIR / "city_pollution_summary.csv"
    )

    print("\nCity-wise pollution summary:")
    print(city_summary)

    plt.figure()

    sns.barplot(
        data=city_summary.reset_index(),
        x="city",
        y="mean",
        hue="city",
        palette="Reds_r",
        legend=False
    )

    plt.title("Average PM2.5 by City")
    plt.xlabel("City")
    plt.ylabel("PM2.5 (µg/m³)")

    save_chart("01_city_pollution_comparison.png")

    # 2. Monthly pollution trends
    monthly = city_daily.groupby(
        [
            "city",
            pd.Grouper(key="date", freq="MS")
        ],
        as_index=False
    )["pm25"].mean()

    plt.figure(figsize=(15, 7))

    sns.lineplot(
        data=monthly,
        x="date",
        y="pm25",
        hue="city",
        marker="o"
    )

    plt.title("Monthly PM2.5 Pollution Trends")
    plt.xlabel("Date")
    plt.ylabel("PM2.5 (µg/m³)")
    plt.xticks(rotation=45)

    save_chart("02_monthly_pollution_trends.png")

    # 3. Seasonal pollution analysis
    plt.figure()

    sns.barplot(
        data=city_daily,
        x="season",
        y="pm25",
        hue="city",
        order=[
            "Winter",
            "Summer",
            "Monsoon",
            "Post-Monsoon"
        ],
        errorbar=None
    )

    plt.title("Seasonal PM2.5 Analysis")
    plt.xlabel("Season")
    plt.ylabel("Average PM2.5 (µg/m³)")

    save_chart("03_seasonal_pollution.png")

    # 4. Pollution distribution
    plt.figure()

    sns.histplot(
        data=df,
        x="pm25",
        bins=50,
        kde=True,
        color="steelblue"
    )

    plt.title("Distribution of PM2.5 Concentration")
    plt.xlabel("PM2.5 (µg/m³)")
    plt.ylabel("Frequency")

    save_chart("04_pm25_distribution.png")

    # 5. City-wise boxplot
    plt.figure()

    sns.boxplot(
        data=city_daily,
        x="city",
        y="pm25",
        hue="city",
        palette="Set2",
        legend=False
    )

    plt.title("PM2.5 Distribution by City")
    plt.xlabel("City")
    plt.ylabel("PM2.5 (µg/m³)")

    save_chart("05_city_boxplot.png")

    # 6. Monthly pollution heatmap
    heatmap_data = city_daily.pivot_table(
        index="city",
        columns="month",
        values="pm25",
        aggfunc="mean"
    )

    heatmap_data = heatmap_data.reindex(
        columns=range(1, 13)
    )

    heatmap_data.columns = [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]

    plt.figure(figsize=(15, 6))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.5
    )

    plt.title("City-wise Monthly PM2.5 Heatmap")
    plt.xlabel("Month")
    plt.ylabel("City")

    save_chart("06_monthly_heatmap.png")

    # 7. Yearly pollution comparison
    yearly = city_daily.groupby(
        ["year", "city"],
        as_index=False
    )["pm25"].mean()

    plt.figure()

    sns.barplot(
        data=yearly,
        x="year",
        y="pm25",
        hue="city",
        errorbar=None
    )

    plt.title("Yearly PM2.5 Comparison")
    plt.xlabel("Year")
    plt.ylabel("Average PM2.5 (µg/m³)")

    save_chart("07_yearly_pollution.png")

    # 8. Top 10 monitoring stations
    stations = df.groupby(
        ["station_id", "city"],
        as_index=False
    )["pm25"].agg(
        average_pm25="mean",
        observed_days="count"
    )

    # Require at least 90 observed days
    stations = stations[
        stations["observed_days"] >= 90
    ].copy()

    stations["station"] = (
        stations["city"]
        + " - "
        + stations["station_id"].astype(str)
    )

    top_stations = stations.nlargest(
        10,
        "average_pm25"
    )

    if not top_stations.empty:

        plt.figure(figsize=(12, 7))

        sns.barplot(
            data=top_stations,
            x="average_pm25",
            y="station",
            color="indianred"
        )

        plt.title("Top 10 Stations by Average PM2.5")
        plt.xlabel("Average PM2.5 (µg/m³)")
        plt.ylabel("Monitoring Station")

        save_chart("08_top_polluted_stations.png")

    # 9. Interactive Plotly chart
    fig = px.line(
        monthly,
        x="date",
        y="pm25",
        color="city",
        title="Interactive Monthly PM2.5 Trends",
        labels={
            "pm25": "PM2.5 (µg/m³)",
            "date": "Date",
            "city": "City"
        },
        markers=True
    )

    fig.write_html(
        FIGURE_DIR / "09_interactive_pollution.html"
    )

    # Save analytical datasets
    city_daily.to_csv(
        REPORT_DIR / "city_daily_summary.csv",
        index=False
    )

    monthly.to_csv(
        REPORT_DIR / "monthly_pollution_summary.csv",
        index=False
    )

    yearly.to_csv(
        REPORT_DIR / "yearly_pollution_summary.csv",
        index=False
    )

    stations.to_csv(
        REPORT_DIR / "station_pollution_summary.csv",
        index=False
    )

    # Final summary
    print("\n" + "=" * 60)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nHighest average PM2.5 city:")
    print(city_summary.head(1))

    print("\nLowest average PM2.5 city:")
    print(city_summary.tail(1))

    print("\nOverall average PM2.5:")
    print(round(df["pm25"].mean(), 2))

    print("\nCharts saved in:", FIGURE_DIR)
    print("Reports saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
