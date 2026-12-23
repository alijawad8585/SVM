# SVM Notebook — Simple Code Guide

This README explains the **code** in `svm.ipynb` in simple words. It does not cover notebook design or styling.

Notebook path: `svm.ipynb`

---

## 1. What this notebook does

- Builds an SVM from scratch using NumPy and SciPy.
- Explains linear SVM and non-linear SVM (RBF kernel).
- Shows how non-linear data can be lifted to 3D and separated by a plane.
- Shows the kernel trick: using a kernel function without building high-dimensional features.
- Uses scikit-learn for practical examples: `Pipeline`, `SVC`, `GridSearchCV`, multiclass SVM, and `SVR`.

---

## 2. How to run

```bash
pip install -r requirements.txt
jupyter notebook svm.ipynb
```

Run cells from top to bottom.

---

## 3. Code sections in the notebook

| Section | Main code | Simple purpose |
|---|---|---|
| Setup | imports | Load NumPy, pandas, SciPy, scikit-learn, matplotlib |
| Plotting helpers | `make_mesh`, `plot_binary_boundary`, `plot_multiclass_boundary` | Only for drawing graphs; not part of SVM training |
| Part 1 | small examples | Shows margin, support vectors, C, hinge loss |
| Part 2 | `ScratchSVM` class | SVM from scratch using the dual problem and SLSQP |
| Part 3 | `phi_circles`, kernel matrices, `ScratchSVM(kernel='rbf')` | Non-linear data, 3D lift, kernel trick |
| Part 4 | `Pipeline`, `SVC`, `GridSearchCV`, `SVR` | Practical scikit-learn usage |
| Part 5 | markdown only | Formula cheat sheet and tips |

---

## 4. Most important code explained

### 4.1 Labels must be converted first

```python
y_signed = np.where(np.asarray(y) <= 0, -1.0, 1.0)
self.X_train = X
self.y_train = y_signed
```

SVM math uses labels `-1` and `+1`. Convert labels **before** saving `self.y_train`. If you save `0/1` labels first, predictions become wrong.

---

### 4.2 Kernel matrix

```python
def _kernel_matrix(self, A, B):
    if self.kernel == 'linear':
        return A @ B.T

    if self.kernel == 'poly':
        return (self.gamma * (A @ B.T) + self.coef0) ** self.degree

    if self.kernel == 'rbf':
        sq_dist = (
            np.sum(A ** 2, axis=1)[:, None]
            + np.sum(B ** 2, axis=1)[None, :]
            - 2.0 * (A @ B.T)
        )
        return np.exp(-self.gamma * np.maximum(sq_dist, 0.0))
```

`K[i, j]` is the similarity between point `i` and point `j`.

- Linear kernel: dot product.
- Polynomial kernel: polynomial of the dot product.
- RBF kernel: `exp(-gamma * distance^2)`.

---

### 4.3 Dual optimization in `fit()`

```python
K = self._kernel_matrix(X, X)
Q = np.outer(y_signed, y_signed) * K

def objective(alpha):
    return 0.5 * alpha @ Q @ alpha - np.sum(alpha)

def gradient(alpha):
    return Q @ alpha - 1.0

constraints = [{
    'type': 'eq',
    'fun': lambda alpha: float(alpha @ y_signed),
    'jac': lambda alpha: y_signed,
}]

res = minimize(
    objective,
    np.zeros(n),
    jac=gradient,
    method='SLSQP',
    bounds=[(0.0, self.C)] * n,
    constraints=constraints,
)
```

This solves the SVM dual problem:

- `alpha` is one value per training point.
- `0 <= alpha <= C`.
- `sum(alpha * y) = 0`.
- Points with `alpha > tol` are **support vectors**.

---

### 4.4 Bias and support vectors

```python
alpha = np.clip(res.x, 0.0, self.C)
self.support_ = alpha > self.tol
self.support_vectors_ = X[self.support_]

f = K @ (alpha * y_signed)
free = (alpha > self.tol) & (alpha < self.C - self.tol)

if free.any():
    self.b = float(np.mean(y_signed[free] - f[free]))
```

Bias `b` is calculated from the **free support vectors** (`0 < alpha < C`). If there are none, the code falls back to all support vectors.

---

### 4.5 Prediction

```python
def decision_function(self, X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    K = self._kernel_matrix(X, self.X_train)
    return K @ (self.alpha * self.y_train) + self.b

def predict(self, X):
    return np.where(self.decision_function(X) >= 0, 1, -1)
```

Prediction formula:

```text
f(x) = sum(alpha_i * y_i * K(x_i, x)) + b
```

For kernel SVM, we do **not** need to calculate `w` directly.

---

### 4.6 Linear weights and margin

```python
def linear_weights(self):
    w = (self.alpha * self.y_train) @ self.X_train
    return w, self.b
```

For a linear kernel:

```text
w = sum(alpha_i * y_i * x_i)
margin width = 2 / ||w||
```

---

### 4.7 Explicit 3D lift for circles

```python
def phi_circles(X):
    x1, x2 = X[:, 0], X[:, 1]
    return np.c_[x1, x2, x1 ** 2 + x2 ** 2]
```

This adds a new feature:

```text
z = x1^2 + x2^2
```

Inner circle points have small `z`; outer ring points have large `z`. Then a linear SVM in 3D can separate them with a flat plane.

---

### 4.8 Kernel trick

Instead of building `phi(x)` explicitly, we only compute `K(x, z)`:

```python
K_rbf = np.exp(-gamma * np.linalg.norm(x - z) ** 2)
```

The dual and prediction formulas only need `K`, so the high-dimensional space is never created explicitly.

---

### 4.9 scikit-learn pipeline

```python
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='rbf', C=1.0, gamma='scale')),
])

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
accuracy = pipe.score(X_test, y_test)
```

Always scale features before SVM.

---

### 4.10 Tuning C and gamma

```python
param_grid = {
    'svm__C': [0.1, 1.0, 10.0, 100.0],
    'svm__gamma': [0.01, 0.1, 0.5, 1.0, 5.0],
}

gs = GridSearchCV(pipe, param_grid, cv=5, scoring='accuracy')
gs.fit(X_train, y_train)

print(gs.best_params_)
print(gs.best_score_)
```

- `C` controls penalty for mistakes.
- `gamma` controls how local the RBF kernel is.
- `GridSearchCV` tests combinations using cross-validation on training data.

---

### 4.11 SVR (SVM for regression)

```python
svr = SVR(kernel='rbf', C=10.0, epsilon=0.25, gamma=0.5)
svr.fit(X_train, y_train)
```

SVR fits a tube of width `±epsilon` around the data. Points inside the tube have zero loss.

---

## 5. Important parameters

| Parameter | Meaning |
|---|---|
| `C` | Penalty for margin violations. Small C = tolerant/wide margin; large C = strict/narrow margin. |
| `gamma` | RBF kernel reach. Small gamma = smooth boundary; large gamma = local/wiggly boundary. |
| `kernel` | `linear`, `poly`, `rbf`, or `sigmoid`. |
| `degree` | Polynomial degree (for `poly` kernel). |
| `epsilon` | SVR tube width. |
| `tol` | Threshold for `alpha > tol` to count as a support vector. |

---

## 6. Expected results from the notebook

- From-scratch linear SVM matches sklearn: **100% prediction agreement**.
- From-scratch RBF SVM matches sklearn: **100% prediction agreement**.
- 3D lifted circles: **1.000 accuracy**.
- Scaled RBF pipeline on moons: **0.98 test accuracy**.
- GridSearchCV best parameters: `C=1.0`, `gamma=1.0`, CV accuracy **0.98**.

---

## 7. Common mistakes

1. Do not store `y_train` before converting labels to `-1/+1`.
2. Always scale features for SVM.
3. `decision_function()` returns a score, not a probability.
4. Do not tune parameters using the test set; use cross-validation.
5. For very large datasets, kernel `SVC` can be slow; use `LinearSVC` or `SGDClassifier`.
6. Very high `gamma` with high `C` can overfit noisy data.
