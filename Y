import numpy as np
from scipy.optimize import linprog

A = np.array([[1.50, 4.77], [3.31, -3.30], [-2.40, 4.48]])

# Нижняя и верхняя цена игры
print(A.min(axis=1).max())   # 1.5
print(A.max(axis=0).min())   # 3.31 -> не равны, чистого равновесия нет

# Первый игрок: сдвигаем матрицу, чтобы все элементы были > 0
shift = 4

c = np.full(A.shape[0], 1.0)
b = np.full(A.shape[1], -1.0)

res = linprog(c, A_ub=-A.T-shift, b_ub=b)

# равновесная стратегия первого игрока
P_star = res.x/res.x.sum()
# цена игры
value = 1/res.x.sum()-shift

print(np.round(P_star, 2))   # [0.67 0.33 0.  ]
print(round(value, 2))       # 2.1
