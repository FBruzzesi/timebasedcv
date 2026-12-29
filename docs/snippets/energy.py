from __future__ import annotations

import numpy as np

rng = np.random.default_rng(seed=42)
size = 1500

minutes = np.sort(rng.integers(0, 90 * 24 * 60, size=size))
time = np.datetime64("2023-01-01", "us") + minutes.astype("timedelta64[m]")

hour = (minutes % (24 * 60)) / 60
temperature = 10 - 5 * np.cos(2 * np.pi * hour / 24) + rng.normal(scale=3, size=size)
demand = 50 + 15 * np.sin(np.pi * hour / 12) ** 2 - 1.5 * temperature + rng.normal(scale=4, size=size)
