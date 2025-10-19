# LR_8_task_4.py
# Завдання 8.1. Регресія багатьох змінних

import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets, linear_model
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# Завантажуємо набір даних про діабет
diabetes = datasets.load_diabetes()

# Змінні (всі 10 атрибутів)
X = diabetes.data

# Цільова змінна (кількісний показник прогресування хвороби)
y = diabetes.target

# Поділ даних на навчальну та тестову вибірки (50/50)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=0)

# Створюємо модель лінійної регресії
regr = linear_model.LinearRegression()

# Навчаємо модель
regr.fit(X_train, y_train)

# Робимо прогноз на тестових даних
y_pred = regr.predict(X_test)

# Виводимо коефіцієнти регресії та інтерсепт
print("Коефіцієнти регресії:", regr.coef_)
print("Інтерсепт:", regr.intercept_)

# Розраховуємо метрики якості моделі
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

# Виводимо результати на екран
print("R² score:", r2)
print("Середня абсолютна помилка (MAE):", mae)
print("Середньоквадратична помилка (MSE):", mse)

# Побудова графіка залежності між реальними та передбаченими значеннями
fig, ax = plt.subplots()
ax.scatter(y_test, y_pred, edgecolors=(0, 0, 0))
ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=4)

# Підписи осей
ax.set_xlabel('Виміряно')
ax.set_ylabel('Передбачено')
ax.set_title('Лінійна регресія багатьох змінних (набір даних про діабет)')

# Відображаємо графік
plt.show()
