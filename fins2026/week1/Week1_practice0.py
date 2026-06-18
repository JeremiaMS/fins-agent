import pandas as pd
import duckdb
import matplotlib.pyplot as plt

# --------------------------------------------------
# STEP 1: Load CSV
# --------------------------------------------------

panel = pd.read_csv(
    "data/week1_workshop_panel.csv",
    parse_dates=["Date"],
    dayfirst=True
)

# Verify Date datatype
print("Date dtype:")
print(panel["Date"].dtype)

# --------------------------------------------------
# STEP 2: Remove duplicates and sort
# --------------------------------------------------

print("Duplicate rows:",
      panel.duplicated(subset=["Date", "Ticker"]).sum())

panel = (
    panel
    .drop_duplicates(subset=["Date", "Ticker"])
    .sort_values(["Ticker", "Date"])
    .reset_index(drop=True)
)

print("Shape after cleaning:")
print(panel.shape)

# Save as Parquet
panel.to_parquet(
    "data/week1_workshop_panel.parquet"
)

# --------------------------------------------------
# STEP 3: DuckDB summary
# --------------------------------------------------

ranks_sql = duckdb.sql("""
SELECT
    Ticker,
    AVG(Price) AS mean_price,
    STDDEV_POP(Price) AS sd_price,
    COUNT(*) AS n_days
FROM 'data/week1_workshop_panel.parquet'
GROUP BY Ticker
ORDER BY mean_price DESC
""").df()

print("\nDuckDB summary:")
print(ranks_sql)

# --------------------------------------------------
# STEP 3 (same thing in pandas)
# --------------------------------------------------

ranks_pd = (
    panel.groupby("Ticker")["Price"]
    .agg(
        mean_price="mean",
        sd_price=lambda s: s.std(ddof=0),
        n_days="size"
    )
    .sort_values("mean_price", ascending=False)
    .reset_index()
)

print("\nPandas summary:")
print(ranks_pd)

# --------------------------------------------------
# STEP 4: Time series
# --------------------------------------------------

aapl_timeseries = (
    panel[panel["Ticker"] == "AAPL"]
    .sort_values("Date")
)

print("\nAAPL time-series shape:")
print(aapl_timeseries.shape)

# --------------------------------------------------
# STEP 4: Cross-section
# --------------------------------------------------

cross_section = panel[
    panel["Date"] == pd.Timestamp("2020-03-16")
]

print("\nCOVID crash day:")
print(
    cross_section[
        ["Ticker", "Price", "TotalReturn"]
    ]
)

# --------------------------------------------------
# STEP 5: Pivot returns
# --------------------------------------------------

wide_return = (
    panel.pivot(
        index="Date",
        columns="Ticker",
        values="TotalReturn"
    )
    .dropna()
)

# --------------------------------------------------
# STEP 6: Growth of $1
# --------------------------------------------------

growth = (1 + wide_return).cumprod()

print("\nFinal growth values:")
print(growth.tail(1).round(2))

# --------------------------------------------------
# Plot
# --------------------------------------------------

growth.plot(
    title="Tech 4 Growth of $1 (2000-2025)",
    logy=True,
    ylabel="Value of $1 (log scale)"
)

plt.tight_layout()
plt.show()
