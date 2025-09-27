
import numpy as np
from src.linear_regression import LinearRegression

def test_fit_on_perfect_line():
    X = np.linspace(0, 5, 80)
    y = 2.0 + 4.0 * X  # noiseless
    model = LinearRegression(learning_rate=0.05, max_iters=2000, tolerance=1e-12)
    model.fit(X, y)
    assert np.isclose(model.theta[0], 2.0, atol=1e-2)
    assert np.isclose(model.theta[1], 4.0, atol=1e-2)

def test_predict_shape():
    X = np.array([0.0, 1.0, 2.0])
    y = 1.0 + 3.0 * X
    model = LinearRegression(learning_rate=0.1, max_iters=5000)
    model.fit(X, y)
    preds = model.predict([0.5, 1.5])
    assert preds.shape == (2,)
