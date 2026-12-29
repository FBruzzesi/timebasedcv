from __future__ import annotations

import numpy as np

rng = np.random.default_rng(seed=42)

# 3 shops, and one sample for each shop and day of 2023
time = np.repeat(np.arange("2023-01-01", "2024-01-01", dtype="datetime64[D]"), 3).astype("datetime64[us]")
price = rng.uniform(5, 15, size=time.size)

# From July, customers are more sensitive to the price
effect = np.where(time < np.datetime64("2023-07-01"), -2, -5)
orders = 100 + effect * price + rng.normal(scale=3, size=time.size)
