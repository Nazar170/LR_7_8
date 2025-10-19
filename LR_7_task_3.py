# LR_7_task_3.py
# Завдання 7.3. Створення багатовимірного регресора

import os
import pickle
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import sklearn.metrics as sm
import matplotlib.pyplot as plt

# Функція для зручного виводу метрик якості моделі
def print_metrics(y_true, y_pred, prefix=""):
    print(f"{prefix}Mean absolute error (MAE) =", round(sm.mean_absolute_error(y_true, y_pred), 4))
    print(f"{prefix}Mean squared error (MSE) =", round(sm.mean_squared_error(y_true, y_pred), 4))
    print(f"{prefix}Median absolute error =", round(sm.median_absolute_error(y_true, y_pred), 4))
    print(f"{prefix}Explained variance score =", round(sm.explained_variance_score(y_true, y_pred), 4))
    print(f"{prefix}R2 score =", round(sm.r2_score(y_true, y_pred), 4))
    print()

def main():
    # Назва файлу з вхідними даними
    input_file = "data_multivar_regr.txt"

    # Перевіряємо, чи існує файл
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Файл '{input_file}' не знайдено. Помістіть його в ту ж папку, де скрипт.")

    # ===============================
    # 1. ЗАВАНТАЖЕННЯ ТА ПІДГОТОВКА ДАНИХ
    # ===============================
    # Дані у форматі CSV (роздільник — кома)
    data = np.loadtxt(input_file, delimiter=',')

    # Останній стовпець — це цільова змінна y, решта — це ознаки X
    X, y = data[:, :-1], data[:, -1]

    # Розділення на навчальну (80%) та тестову (20%) вибірки
    num_training = int(0.8 * len(X))
    X_train, y_train = X[:num_training], y[:num_training]
    X_test, y_test = X[num_training:], y[num_training:]

    # ===============================
    # 2. ЛІНІЙНА РЕГРЕСІЯ
    # ===============================
    # Створюємо та навчаємо лінійну модель
    linear_reg = LinearRegression()
    linear_reg.fit(X_train, y_train)

    # Прогнозуємо результати для тестових даних
    y_test_pred_lin = linear_reg.predict(X_test)

    print("Linear Regressor performance:")
    print_metrics(y_test, y_test_pred_lin, prefix="  ")

    # Зберігаємо лінійну модель у файл
    with open("multivar_linear.pkl", "wb") as f:
        pickle.dump(linear_reg, f)

    # ===============================
    # 3. ПОЛІНОМІАЛЬНА РЕГРЕСІЯ (ступінь 10)
    # ===============================
    degree = 10  # ступінь полінома

    # Створюємо об’єкт для генерації поліноміальних ознак
    poly = PolynomialFeatures(degree=degree, include_bias=False)

    # Перетворюємо початкові ознаки у поліноміальні
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    # Створюємо та навчаємо модель лінійної регресії на поліноміальних ознаках
    poly_reg = LinearRegression()
    poly_reg.fit(X_train_poly, y_train)

    # Прогноз для тестових даних
    y_test_pred_poly = poly_reg.predict(X_test_poly)

    print(f"Polynomial Regressor (degree={degree}) performance:")
    print_metrics(y_test, y_test_pred_poly, prefix="  ")

    # Зберігаємо поліноміальну модель і трансформатор у файл
    with open("multivar_poly_deg10.pkl", "wb") as f:
        pickle.dump({"poly_transform": poly, "model": poly_reg}, f)

    # ===============================
    # 4. ПРОГНОЗ ДЛЯ ВИБІРКОВОЇ ТОЧКИ
    # ===============================
    # Точка, яку потрібно перевірити (згідно з умовою завдання)
    sample_point = np.array([7.66, 6.29, 5.66]).reshape(1, -1)

    # Прогноз лінійної моделі
    pred_lin_sample = linear_reg.predict(sample_point)[0]

    # Прогноз поліноміальної моделі
    sample_poly = poly.transform(sample_point)
    pred_poly_sample = poly_reg.predict(sample_poly)[0]

    print("Прогнози для точки [7.66, 6.29, 5.66]:")
    print("  Лінійна регресія прогнозує:", round(pred_lin_sample, 4))
    print("  Поліноміальна регресія (deg=10) прогнозує:", round(pred_poly_sample, 4))
    print("  Очікуване (еталонне) значення за умовою:", 41.35)
    print()

    # ===============================
    # 5. ВІЗУАЛІЗАЦІЯ ПОМИЛОК
    # ===============================
    # Для наочності будуємо гістограми розподілу помилок (різниці між реальними та прогнозними значеннями)
    errors_lin = y_test - y_test_pred_lin
    errors_poly = y_test - y_test_pred_poly

    plt.figure(figsize=(10, 5))

    # Гістограма для лінійної моделі
    plt.subplot(1, 2, 1)
    plt.hist(errors_lin, bins=15)
    plt.title("Помилки лінійної регресії (y_test - y_pred)")
    plt.xlabel("Помилка")
    plt.ylabel("Частота")

    # Гістограма для поліноміальної моделі
    plt.subplot(1, 2, 2)
    plt.hist(errors_poly, bins=15)
    plt.title(f"Помилки поліноміальної регресії (ступінь={degree})")
    plt.xlabel("Помилка")
    plt.ylabel("Частота")

    plt.tight_layout()
    plt.show()


# Точка входу в програму
if __name__ == "__main__":
    main()
