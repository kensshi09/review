import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier

# анализ оттока клиентов (Customer Churn Analysis)
# импорт данных → предобработка → визуализация → анализ → базовая ML-модель

"""
Анализ оттока клиентов (Customer Churn Analysis) на основе датасета Telco Customer Churn(open source dataset).
Проведена очистка данных, исследовательский анализ (EDA) и визуализация ключевых зависимостей.
Выполнено кодирование категориальных признаков и обучение модели Random Forest для предсказания оттока клиентов.
Оценены метрики точности и определены наиболее важные факторы, влияющие на уход клиентов.
Результаты анализа позволяют понять, какие категории клиентов чаще уходят и как можно снизить уровень оттока.
"""

# 1
# Загрузка данных
df = pd.read_csv('Telco-Customer-Churn.csv')

print("Размер данных:", df.shape)
print("Первые строки:")
print(df.head())

# 2
# Проверка пропущенных значений
print("\nПропущенные значения:")
print(df.isnull().sum())

# 3
# Очистка данных
# В колонке TotalCharges могут быть пробелы, заменим их на NaN и приведем к float
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# 4
# Анализ распределений
plt.figure(figsize=(6,4))
sns.countplot(x='Churn', data=df, palette='coolwarm')
plt.title('Распределение клиентов по оттоку')
plt.show()

# Посмотрим корреляцию числовых признаков
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Корреляция числовых признаков')
plt.show()

# 5
# Категориальные признаки
categorical = df.select_dtypes(include=['object']).columns
print("\nКатегориальные признаки:", list(categorical))

# Пример: посмотрим зависимость оттока от типа контракта
plt.figure(figsize=(7,4))
sns.countplot(x='Contract', hue='Churn', data=df)
plt.title('Отток по типу контракта')
plt.show()

# 6
# Кодирование категориальных признаков
label_enc = LabelEncoder()
for col in categorical:
    df[col] = label_enc.fit_transform(df[col])

# 7
# Разделение на признаки и целевую переменную
X = df.drop('Churn', axis=1)
y = df['Churn']

# 8
# Разделение на train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 9
# Модель RandomForest
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# 10
# Оценка модели
print("\nОтчет о классификации:")
print(classification_report(y_test, y_pred))

print("\nROC-AUC:", roc_auc_score(y_test, y_pred))

# 11
# Важность признаков
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x=importances[:10], y=importances.index[:10], palette='magma')
plt.title('ТОП-10 наиболее важных признаков')
plt.show()

print("\nНаиболее важные признаки для оттока:")
print(importances.head(10))
