# LR_8_task_2.py
# Завдання 8.2 — Самостійна побудова регресії (варіант 3)

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# === 1. Генеруємо випадкові дані для варіанту 3 ===
m = 100
X = 6 * np.random.rand(m, 1) - 4
y = 0.5 * X**2 + X + 2 + np.random.randn(m, 1)

# === 2. Побудова простої лінійної регресії ===
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_pred_lin = lin_reg.predict(X)

# === 3. Побудова поліноміальної регресії (2-го ступеня) ===
poly_features = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly_features.fit_transform(X)

lin_reg_poly = LinearRegression()
lin_reg_poly.fit(X_poly, y)
y_pred_poly = lin_reg_poly.predict(X_poly)

# === 4. Виведення коефіцієнтів ===
print("Коефіцієнти лінійної регресії:")
print("  intercept:", lin_reg.intercept_)
print("  coef:", lin_reg.coef_)

print("\nКоефіцієнти поліноміальної регресії (ступінь 2):")
print("  intercept:", lin_reg_poly.intercept_)
print("  coef:", lin_reg_poly.coef_)

# === 5. Приклад значень X і X_poly ===
print("\nПриклад перших значень:")
print("X[0] =", X[0])
print("X_poly[0] =", X_poly[0])

# === 6. Побудова графіків ===
plt.figure(figsize=(12, 5))

# Лінійна регресія
plt.subplot(1, 2, 1)
plt.scatter(X, y, color='blue', label='Вихідні дані')
plt.plot(np.sort(X, axis=0),
         y_pred_lin[np.argsort(X, axis=0)].ravel(),
         color='red', linewidth=2, label='Лінійна регресія')
plt.title('Лінійна регресія')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()

# Поліноміальна регресія
plt.subplot(1, 2, 2)
plt.scatter(X, y, color='blue', label='Вихідні дані')
plt.plot(np.sort(X, axis=0),
         y_pred_poly[np.argsort(X, axis=0)].ravel(),
         color='green', linewidth=2, label='Поліноміальна регресія (2 ступінь)')
plt.title('Поліноміальна регресія')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()

plt.tight_layout()
plt.show()



