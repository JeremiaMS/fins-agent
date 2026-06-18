import pandas as pd
import duckdb
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# TASK 1: Load and inspect
# --------------------------------------------------

df = pd.read_csv(
    "data/week1_assignment_data.txt",
    sep="\t"
)

df["DlyCalDt"] = pd.to_datetime(df["DlyCalDt"], format="%Y%m%d")

df.to_parquet("data/week1_assignment_data.parquet", index=False)

print(f"Shape: {df.shape}")
print(f"Date range: {df['DlyCalDt'].min()} to {df['DlyCalDt'].max()}")
print(
    "Unique tickers:\n",
    df.groupby("Ticker")[["DlyPrc", "DlyCap", "DlyRet", "DlyPrcVol"]]
    .first()
)
print("\nDtypes:")
print(df.dtypes)

# --------------------------------------------------
# TASK 2: Stage 1 sanity check
# --------------------------------------------------

print("\n=== Sanity Checks ===")
dup_count = df.duplicated(subset=["DlyCalDt", "Ticker"]).sum()
print(f"Duplicate (Date, Ticker) rows: {dup_count}")

nulls = df.isna().sum()
print("Nulls per column:")
print(nulls)

counts = df.groupby("Ticker").size()
print("Per-ticker row counts:")
print(counts)

if dup_count == 0 and nulls.sum() == 0 and counts.nunique() == 1:
    print("The panel is clean enough to use as is.")
else:
    print("The panel needs cleaning.")

# --------------------------------------------------
# TASK 3: Per-ticker summary, two ways
# --------------------------------------------------

print("\n=== DuckDB Summary ===")
duckdb.sql("""
    SELECT
        Ticker,
        AVG(DlyPrc) AS mean_price,
        STDDEV_POP(DlyPrc) AS sd_price,
        AVG(DlyCap) / 1000 AS mean_cap_million_usd,
        COUNT(*) AS n_days
    FROM 'data/week1_assignment_data.parquet'
    GROUP BY Ticker
    ORDER BY mean_price DESC
""").show()

print("\n=== Pandas Summary ===")
pd_summary = (
    df.groupby("Ticker")
    .agg(
        mean_price=("DlyPrc", "mean"),
        sd_price=("DlyPrc", lambda s: s.std(ddof=0)),
        mean_cap_million_usd=("DlyCap", lambda s: s.mean() / 1000),
        n_days=("DlyPrc", "size"),
    )
    .sort_values("mean_price", ascending=False)
    .reset_index()
)
print(pd_summary)

# --------------------------------------------------
# TASK 4: Two slices
# --------------------------------------------------

print("\n=== Cross-section: 2020-03-16 ===")
cs = df[df["DlyCalDt"] == "2020-03-16"]
print(cs)

ret_ko = cs[cs["Ticker"] == "KO"]["DlyRet"].values[0]
ret_pep = cs[cs["Ticker"] == "PEP"]["DlyRet"].values[0]
diff = (ret_pep - ret_ko) * 100
better = "PEP" if ret_pep > ret_ko else "KO"
print(f"{better} performed better by {abs(diff):.2f} percentage points.")

print("\n=== KO time-series ===")
ko = df[df["Ticker"] == "KO"].sort_values("DlyCalDt")
print("First two rows:")
print(ko.head(2))
print("\nLast two rows:")
print(ko.tail(2))
print(f"\nKO shape: {ko.shape}")

# --------------------------------------------------
# TASK 5: KO vs PEP, $1 invested
# --------------------------------------------------

wide = df.pivot(
    index="DlyCalDt",
    columns="Ticker",
    values="DlyRet"
).dropna()

growth = (1 + wide).cumprod()

print("\n=== Final value of $1 ===")
print(growth.tail(1).round(4))

ax = growth.plot(
    title="KO vs PEP: Growth of $1 (2000–2025)",
    logy=True,
    ylabel="Value of $1 (log scale)"
)
ax.figure.tight_layout()
ax.figure.savefig("data/ko_vs_pep_growth.pdf")

better_ret = growth.iloc[-1]
winner_name = better_ret.idxmax()
loser_name = better_ret.idxmin()
win_val = better_ret[winner_name]
lose_val = better_ret[loser_name]
factor = win_val / lose_val
print(
    f"\n{winner_name} won with ${win_val:.4f} vs ${loser_name}'s ${lose_val:.4f} "
    f"({factor:.2f}x). KO and PEP are in the same industry (beverages), so the "
    f"comparison controls for sector-level shocks and highlights firm-specific "
    f"performance. Comparing KO vs AAPL would conflate sector effects with stock "
    f"selection, making attribution much harder."
)

plt.show()
