
import numpy as np
from typing import Tuple, List, Optional

class LinearRegression:
    """
    Linear regression with batch gradient descent for a single feature.
    """

    def __init__(self, learning_rate: float = 0.01, max_iters: int = 1000, tolerance: float = 1e-6):
        self.learning_rate = learning_rate
        self.max_iters = max_iters
        self.tolerance = tolerance
        self.theta = None  # np.ndarray of shape (2,)
        self.cost_history: List[float] = []
        self.theta_history: List[np.ndarray] = []

    def hypothesis(self, X: np.ndarray) -> np.ndarray:
        return self.theta[0] + self.theta[1] * X

    def compute_cost(self, X: np.ndarray, y: np.ndarray) -> float:
        m = y.size
        residuals = self.hypothesis(X) - y
        return float((residuals @ residuals) / (2 * m))

    def compute_gradients(self, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        m = y.size
        residuals = self.hypothesis(X) - y
        g0 = float(residuals.sum() / m)
        g1 = float((residuals * X).sum() / m)
        return g0, g1

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = False) -> None:
        X = np.asarray(X).reshape(-1)
        y = np.asarray(y).reshape(-1)
        if X.size != y.size:
            raise ValueError("X and y must have the same length.")

        self.theta = np.array([0.0, 0.0], dtype=float)
        self.cost_history.clear()
        self.theta_history.clear()

        prev = np.inf
        for t in range(self.max_iters):
            cost = self.compute_cost(X, y)
            g0, g1 = self.compute_gradients(X, y)
            self.theta[0] -= self.learning_rate * g0
            self.theta[1] -= self.learning_rate * g1
            self.cost_history.append(cost)
            self.theta_history.append(self.theta.copy())
            if verbose and t % 100 == 0:
                print(f"iter={t} theta0={self.theta[0]:.6f} theta1={self.theta[1]:.6f} cost={cost:.6f}")
            if abs(prev - cost) < self.tolerance:
                if verbose:
                    print(f"converged at iter={t}")
                break
            prev = cost

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.theta is None:
            raise ValueError("Call fit() before predict().")
        X = np.asarray(X).reshape(-1)
        return self.hypothesis(X)
