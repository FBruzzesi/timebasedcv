from __future__ import annotations

import numpy as np

rng = np.random.default_rng(seed=42)
size = 400

minutes = np.sort(rng.integers(0, 30 * 24 * 60, size=size))
time = np.datetime64("2023-01-01", "us") + minutes.astype("timedelta64[m]")
a, b = rng.normal(size=(2, size))
y = a + b + rng.normal(size=size)
