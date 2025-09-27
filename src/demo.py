
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple
from src.linear_regression import LinearRegression

def generate_sample_data(
    m: int = 100,
    true_theta0: float = 10.0,
    true_theta1: float = 3.5,
    noise_std: float = 2.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = 2 * rng.random(m)
    y = true_theta0 + true_theta1 * X + rng.normal(0.0, noise_std, size=m)
    return X, y

def main() -> None:
    print("Linear Regression demo\n")

    X, y = generate_sample_data(m=120, true_theta0=10.0, true_theta1=3.5, noise_std=2.0)
    print(f"samples: {len(X)}")
    print(f"true model: y = 3.5x + 10 + noise")

    model = LinearRegression(learning_rate=0.1, max_iters=1000, tolerance=1e-6)
    model.fit(X, y, verbose=True)

    print("\ntrained parameters:")
    print(f"theta0 = {model.theta[0]:.4f}, theta1 = {model.theta[1]:.4f}")
    print(f"final cost = {model.cost_history[-1]:.6f}")

    xs = np.linspace(X.min(), X.max(), 200)
    ys = model.predict(xs)

    plt.figure(figsize=(6, 4))
    plt.scatter(X, y, alpha=0.6, label="data")
    plt.plot(xs, ys, label=f"fit: y = {model.theta[1]:.2f}x + {model.theta[0]:.2f}")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Linear Regression Fit")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    lrs = [0.001, 0.01, 0.1, 0.5]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.ravel()
    for ax, lr in zip(axes, lrs):
        m2 = LinearRegression(learning_rate=lr, max_iters=500)
        m2.fit(X, y)
        ax.plot(m2.cost_history)
        ax.set_title(f"learning rate = {lr}")
        ax.set_xlabel("iteration")
        ax.set_ylabel("cost")
        ax.grid(True)
    fig.suptitle("Learning rate comparison")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
