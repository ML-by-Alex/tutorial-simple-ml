
# Mathematical Foundation of Linear Regression

## 1. Problem setup
Given training pairs \((x^{(i)}, y^{(i)})\) for \(i=1,\dots,m\) with a single real-valued feature \(x\) and target \(y\),
model the relationship as a line with parameters \(\theta_0\) (intercept) and \(\theta_1\) (slope):
\[
  h_\theta(x) = \theta_0 + \theta_1 x.
\]

For multiple features \(x \in \mathbb{R}^n\), write \(h_\theta(x) = \theta_0 + \sum_{j=1}^n \theta_j x_j = \theta^\top \tilde{x}\),
where \(\tilde{x} = [1, x_1, \dots, x_n]^\top\). This tutorial implements the single-feature case for clarity.

## 2. Cost function (MSE)
Measure fit quality with the mean squared error:
\[
  J(\theta_0, \theta_1) = \frac{1}{2m} \sum_{i=1}^m \big(h_\theta(x^{(i)}) - y^{(i)}\big)^2.
\]
The factor \(1/2\) simplifies derivatives.

## 3. Gradients
Compute partial derivatives:
\[
  \\frac{\\partial J}{\\partial \\theta_0} = \\frac{1}{m} \\sum_{i=1}^{m} \\big(h_\\theta(x^{(i)}) - y^{(i)}\\big),\\qquad
  \\frac{\\partial J}{\\partial \\theta_1} = \\frac{1}{m} \\sum_{i=1}^{m} \\big(h_\\theta(x^{(i)}) - y^{(i)}\\big) x^{(i)}.
\]

## 4. Batch gradient descent
With learning rate \(\\alpha > 0\):
\[
  \\theta_0 \\leftarrow \\theta_0 - \\alpha \\frac{\\partial J}{\\partial \\theta_0},\\qquad
  \\theta_1 \\leftarrow \\theta_1 - \\alpha \\frac{\\partial J}{\\partial \\theta_1}.
\]
Iterate until the decrease in \(J\\) is below a tolerance or a maximum number of iterations is reached.

**Convergence notes.**
Large \(\\alpha\) can cause divergence. Small \(\\alpha\) slows learning. Monitor \(J\\) per iteration.

## 5. Vectorized view (multi-feature preview)
Let \(X \\in \\mathbb{R}^{m\\times(n+1)}\) be the design matrix with a column of ones. Let \(\\theta \\in \\mathbb{R}^{n+1}\) and \(y \\in \\mathbb{R}^m\\).
\[
  J(\\theta) = \\frac{1}{2m}\\lVert X\\theta - y \\rVert_2^2,\\quad
  \\nabla J(\\theta) = \\frac{1}{m} X^{\\top}(X\\theta - y).
\]
Update: \(\\theta \\leftarrow \\theta - \\alpha \\nabla J(\\theta)\\).

## 6. Normal equation (closed form)
When \(X^{\\top}X\) is invertible and \(m\\) is moderate:
\[
  \\theta^* = (X^{\\top} X)^{-1} X^{\\top} y.
\]
Gradient descent is preferred for large \(m\\) or when streaming data.

## 7. Practical tips
- **Feature scaling** improves conditioning and speeds convergence when features have different scales.
- **Bias term** must not be scaled like other features when hand-crafting scaling.
- **Diagnostics:** plot \(J\\) vs iteration; inspect residuals; validate on a holdout set.
- **Pitfalls:** outliers distort least squares; nonlinearity suggests feature engineering or different models.

## 8. From math to code
The implementation in `src/linear_regression.py` follows the formulas above exactly:
- `compute_cost` implements \(J\\).
- `compute_gradients` implements the partial derivatives.
- `fit` performs batch gradient descent with a stop criterion based on cost improvement.

This keeps the path from equations to Python short and auditable.
