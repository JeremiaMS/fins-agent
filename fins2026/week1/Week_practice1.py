import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Load CSV
# --------------------------------------------------

panel = pd.read_csv(
    "data/week1_workshop_panel.csv",
    parse_dates=["Date"],
    dayfirst=True
)

print("Date dtype:", panel["Date"].dtype)

# Drop duplicates (3 known dupes)
panel = (
    panel
    .drop_duplicates(subset=["Date", "Ticker"])
    .sort_values(["Ticker", "Date"])
    .reset_index(drop=True)
)

# --------------------------------------------------
# 2. Annualised total return per ticker
# --------------------------------------------------

mean_returns = panel.groupby("Ticker")["TotalReturn"].mean()
annualised_return = (1 + mean_returns) ** 252 - 1

print("\n=== Annualised Total Return ===")
print(annualised_return.round(6))
print(f"\nWinner: {annualised_return.idxmax()}")

# --------------------------------------------------
# 3. Cross-section on 2020-03-16 (COVID crash)
# --------------------------------------------------

cross = panel[panel["Date"] == "2020-03-16"][
    ["Ticker", "Price", "TotalReturn"]
].set_index("Ticker")

print("\n=== COVID Crash (2020-03-16) ===")
print(cross)
print(f"Best performer: {cross['TotalReturn'].idxmax()}")

# --------------------------------------------------
# 4. NVDA 60-day rolling volatility
# --------------------------------------------------

nvda = (
    panel[panel["Ticker"] == "NVDA"]
    .sort_values("Date")
    .copy()
)

nvda["RollingVol"] = (
    nvda["TotalReturn"]
    .rolling(60)
    .std()
    .mul(np.sqrt(252))
)

# Find the two highest-volatility periods
top2 = nvda.nlargest(2, "RollingVol")

print("\n=== NVDA 60-Day Rolling Vol (annualised) ===")
print("Two highest-volatility periods:")
for _, row in top2.iterrows():
    print(f"  {row['Date'].date()}  Vol={row['RollingVol']:.4f}")

# Plot
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(nvda["Date"], nvda["RollingVol"], label="60-day rolling vol")
ax.scatter(top2["Date"], top2["RollingVol"],
           color="red", zorder=5, label="Peak volatility")
ax.set_title("NVDA 60-Day Rolling Annualised Volatility")
ax.set_ylabel("Annualised Volatility")
ax.legend()
fig.tight_layout()
plt.show()
