# Шаг 1. Подготовьте свой набор для чётности
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

X, digit = load_digits(return_X_y=True)
X = X/16
Xs, Xr, ds, dr = train_test_split(
    X, digit, test_size=0.4, stratify=digit, random_state=42)
Xa, Xt, da, dt = train_test_split(
    Xr, dr, test_size=0.5, stratify=dr, random_state=42)
ya, yt = da%2, dt%2
print('Размеры:', len(Xs),len(Xa),len(Xt))
custom = pd.DataFrame(Xa, columns=[f'p{i}' for i in range(64)])
custom['parity'] = ya
custom.to_csv('custom_parity.csv', index=False)

# Шаг 2. Обучите исходную сеть
base = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300,
                     random_state=42, early_stopping=True)
base.fit(Xs, ds)
W = base.coefs_[0].copy()
b = base.intercepts_[0].copy()
print('Форма слоя:', W.shape, b.shape)
def features(data):
    return np.maximum(0, data @ W + b)
print('Новые признаки:', features(Xa).shape)
np.savez('frozen_weights.npz', W=W, b=b)

# Шаг 3. Сравните с обучением с нуля
baseline = LogisticRegression(max_iter=1000, random_state=42)
head = LogisticRegression(max_iter=1000, random_state=42)
baseline.fit(Xa, ya)
head.fit(features(Xa), ya)
print('Без переноса:', round(accuracy_score(yt,baseline.predict(Xt)),3))
print('С переносом:', round(accuracy_score(yt,head.predict(features(Xt))),3))
joblib.dump(head, 'parity_head.joblib')
loaded = np.load('frozen_weights.npz')
assert np.array_equal(W, loaded['W'])
print('Веса сохранены')

# Задание 1. Меньше данных
Xa100, ya100 = Xa[:100], ya[:100]
cls = np.unique(ya100, return_counts=True)
print('Классы в 100 строках:', dict(zip(cls[0], cls[1])))
assert len(cls[0]) == 2, 'В 100 строках нет обоих классов!'

baseline100 = LogisticRegression(max_iter=1000, random_state=42)
head100 = LogisticRegression(max_iter=1000, random_state=42)
baseline100.fit(Xa100, ya100)
head100.fit(features(Xa100), ya100)
print('Без переноса (100 строк):',
      round(accuracy_score(yt, baseline100.predict(Xt)), 3))
print('С переносом (100 строк):',
      round(accuracy_score(yt, head100.predict(features(Xt))), 3))

# Задание 2. Новая сеть с нуля
mlp_parity = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300,
                           random_state=42, early_stopping=True)
mlp_parity.fit(Xa, ya)
print('MLP с нуля:', round(accuracy_score(yt, mlp_parity.predict(Xt)), 3))

# Задание 3. Проверка сохранения
loaded = np.load('frozen_weights.npz')
W2, b2 = loaded['W'], loaded['b']
head2 = joblib.load('parity_head.joblib')
assert np.array_equal(W, W2) and np.array_equal(b, b2)

def features_loaded(data):
    return np.maximum(0, data @ W2 + b2)

pred_new = head2.predict(features_loaded(Xt[:3]))
pred_old = head.predict(features(Xt[:3]))
print('Признаки Xt[:3]:', features_loaded(Xt[:3]).shape)
print('Прогнозы из загруженных файлов:', pred_new)
print('Прогнозы прежней головы:        ', pred_old)
assert np.array_equal(pred_new, pred_old)
print('Задание 3: три прогноза совпадают, assert прошёл')

# Мини-челлендж
# Мой прогноз ДО запуска: при 50 строках разрыв в пользу переноса вырастет,
# потому что бейслайну не хватит данных, а признаки переноса уже выучены
baseline50 = LogisticRegression(max_iter=1000, random_state=42)
head50 = LogisticRegression(max_iter=1000, random_state=42)
baseline50.fit(Xa[:50], ya[:50])
head50.fit(features(Xa[:50]), ya[:50])
print('Без переноса (50):',
      round(accuracy_score(yt, baseline50.predict(Xt)), 3))
print('С переносом (50):',
      round(accuracy_score(yt, head50.predict(features(Xt))), 3))
