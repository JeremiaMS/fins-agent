import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
dates = pd.date_range('2000-01-31', '2026-05-31', freq='ME')
n = len(dates)
drift = 0.005
vol = 0.02
log_returns = rng.normal(drift, vol, n)
log_returns[0] = np.log(100)
price = np.exp(np.cumsum(log_returns))

df = pd.DataFrame({'date': dates, 'price': price})
df.to_csv('fins2026/week0/scratch/data/prices.csv', index=False)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(dates, price, linewidth=1.5)
ax.set_title('Synthetic Monthly Prices (Random Walk with Drift)')
ax.set_xlabel('Date')
ax.set_ylabel('Price')
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig('fins2026/week0/scratch/figures/prices.png', dpi=150)
fig.savefig('fins2026/week0/scratch/figures/prices.pdf')
plt.close(fig)
