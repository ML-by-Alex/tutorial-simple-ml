
# tutorial simple ML

A minimal, beginner-friendly tutorial for linear regression with batch gradient descent. Clear math. Clean NumPy code. Plots included.

## Why this repo
Many learners in quantitative analysis want hands-on ML material that is minimal yet complete. This repo provides:
- A clean NumPy implementation
- Visual diagnostics
- A short path from math to code

## Mathematics
See **docs/MATH.md** for the full derivations. Quick summary:

Hypothesis (single feature):
`h_θ(x) = θ₀ + θ₁ x`

Cost (MSE):
`J(θ) = (1/(2m)) Σ (h_θ(x^(i)) − y^(i))²`

Gradient descent updates:
`θ₀ ← θ₀ − α * (1/m) Σ (h_θ(x^(i)) − y^(i))`
`θ₁ ← θ₁ − α * (1/m) Σ (h_θ(x^(i)) − y^(i)) * x^(i)`

Stop when the cost change < `tolerance` or `max_iters` is reached.

## Install
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quickstart
```bash
python -m src.demo
```

Or use it in Python:
```python
from src.linear_regression import LinearRegression
import numpy as np

X = np.linspace(0, 2, 100)
y = 10.0 + 3.5 * X + np.random.default_rng(0).normal(0, 2.0, size=X.size)

model = LinearRegression(learning_rate=0.1, max_iters=1000, tolerance=1e-6)
model.fit(X, y, verbose=True)
pred = model.predict([0.5, 1.0, 1.5])
print(pred)
```

## Plots
The demo shows:
- Scatter plot with fitted line
- Cost vs iteration
- Learning-rate comparison subplots

## Tests
```bash
pytest
```

## Structure
```
tutorial simple ML/
  src/
    linear_regression.py
    demo.py
  tests/
    test_linear_regression.py
  docs/
    MATH.md
  notebooks/
    README.md
  requirements.txt
  pyproject.toml
  LICENSE
  .gitignore
  README.md
```

## License
MIT
