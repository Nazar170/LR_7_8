import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

# --- 1. Генеруємо дані (варіант 3) ---
m = 100
X = 6 * np.random.rand(m, 1) - 4
y = 0.5 * X ** 2 + X + 2 + np.random.randn(m, 1)

# --- 2. Функція для побудови кривих навчання ---
def plot_learning_curves(model, X, y, title):
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)
    train_errors, val_errors = [], []

    for m in range(2, len(X_train)):
        model.fit(X_train[:m], y_train[:m])
        y_train_predict = model.predict(X_train[:m])
        y_val_predict = model.predict(X_val)

        train_errors.append(mean_squared_error(y_train[:m], y_train_predict))
        val_errors.append(mean_squared_error(y_val, y_val_predict))

    plt.figure(figsize=(7, 5))
    plt.plot(np.sqrt(train_errors), "r-+", linewidth=2, label="Навчальна помилка")
    plt.plot(np.sqrt(val_errors), "b-", linewidth=3, label="Перевірочна помилка")
    plt.title(title)
    plt.xlabel("Кількість навчальних прикладів")
    plt.ylabel("RMSE")
    plt.legend()
    plt.grid(True)
    plt.show()

# --- 3. Лінійна регресія ---
lin_reg = LinearRegression()
plot_learning_curves(lin_reg, X, y, "Криві навчання для лінійної регресії")

# --- 4. Поліноміальна регресія (2-го ступеня) ---
poly_reg_2 = Pipeline([
    ("poly_features", PolynomialFeatures(degree=2, include_bias=False)),
    ("lin_reg", LinearRegression())
])
plot_learning_curves(poly_reg_2, X, y, "Криві навчання для поліноміальної регресії (ступінь 2)")

# --- 5. Поліноміальна регресія (10-го ступеня) ---
poly_reg_10 = Pipeline([
    ("poly_features", PolynomialFeatures(degree=5, include_bias=False)),
    ("lin_reg", LinearRegression())
])
plot_learning_curves(poly_reg_10, X, y, "Криві навчання для поліноміальної регресії (ступінь 10)")
