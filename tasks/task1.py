import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

# настройка отображения маленьких чисел
np.set_printoptions(suppress=True, precision=4, floatmode='fixed')

np.random.seed(42)
n, m = 13, 17
A = np.random.randint(-100, 101, size=(n, m))
print(f"Размер матрицы: {n} x {m}")
print("Матрица:")
print(A)

def brown_robinson(A, iterations=5000):
    n, m = A.shape
    # Накопленные суммы:
    row_cumulative = np.zeros(n)
    col_cumulative = np.zeros(m)

    # Счётчики использований стратегий
    count_row = np.zeros(n)
    count_col = np.zeros(m)

    V_min_history = []
    V_max_history = []

    for k in range(1, iterations + 1):
        if k == 1:
            # На первой ходу берём строку с макс. средним
            i = np.argmax(A.mean(axis=1))
        else:
            i = np.argmax(row_cumulative)

        col_cumulative += A[i, :]
        count_row[i] += 1

        j = np.argmin(col_cumulative)

        row_cumulative += A[:, j]
        count_col[j] += 1

        V_min = np.max(row_cumulative) / k
        V_max = np.min(col_cumulative) / k

        V_min_history.append(V_min)
        V_max_history.append(V_max)

    p_br = count_row / iterations
    q_br = count_col / iterations

    V_br = (V_min_history[-1] + V_max_history[-1]) / 2

    return p_br, q_br, V_br, V_min_history, V_max_history

p_br, q_br, V_br, V_min_hist, V_max_hist = brown_robinson(A, iterations=5000)

print("\nРезультаты метода Брауна-Робинсон (5000 итераций):")
print(f"Приближённая цена игры: {V_br:.4f}")
print("Оптимальная смешанная стратегия Игрока 1 (частоты строк):")
print(np.round(p_br, 4))
print("Оптимальная смешанная стратегия Игрока 2 (частоты столбцов):")
print(np.round(q_br, 4))


plt.figure(figsize=(10, 6))
plt.plot(V_min_hist, label='Нижняя цена игры (V_min)', alpha=0.8)
plt.plot(V_max_hist, label='Верхняя цена игры (V_max)', alpha=0.8)
plt.axhline(y=V_br, color='r', linestyle='--', label=f'Оценка цены (V_br) = {V_br:.2f}')
plt.xlabel('Итерация')
plt.ylabel('Цена игры')
plt.title('Сходимость метода Брауна-Робинсона')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('task1.png', dpi=150) # сохранение без отображения,
                                  # чтобы выполнение кода не останавливалось
print("График сохранён в task1.png")


def solve_game_lp(A):
    n, m = A.shape

    c = np.zeros(n + 1)
    c[-1] = -1

    A_ub = np.hstack([-A.T, np.ones((m, 1))])
    b_ub = np.zeros(m)

    A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    b_eq = np.array([1.0])

    bounds = [(0, None)] * n + [(None, None)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method='highs')

    if not res.success:
        raise Exception("LP для игрока 1 не сошлась")
    p_lp = res.x[:n]
    v_lp = res.x[-1]

    c2 = np.zeros(m + 1)
    c2[-1] = 1

    A_ub2 = np.hstack([A, -np.ones((n, 1))])
    b_ub2 = np.zeros(n)

    A_eq2 = np.hstack([np.ones((1, m)), np.zeros((1, 1))])
    b_eq2 = np.array([1.0])

    bounds2 = [(0, None)] * m + [(None, None)]

    res2 = linprog(c2, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq2, b_eq=b_eq2,
                   bounds=bounds2, method='highs')

    if not res2.success:
        raise Exception("LP для игрока 2 не сошлась")
    q_lp = res2.x[:m]
    w_lp = res2.x[-1]

    return p_lp, q_lp, v_lp, w_lp

p_lp, q_lp, v_lp, w_lp = solve_game_lp(A)

print("\nРешения методами линейного программирования")
print(f"Цена игры (v) = {v_lp:.4f}")
print(f"Проверка двойственности: v_lp = {v_lp:.4f}, w_lp = {w_lp:.4f}")
print("Оптимальная стратегия Игрока 1 (вероятности строк):")
print(np.round(p_lp, 4))
print("Оптимальная стратегия Игрока 2 (вероятности столбцов):")
print(np.round(q_lp, 4))

print("\nСравнение")
print(f"Цена игры (Браун-Робинсон): {V_br:.4f}")
print(f"Цена игры (LP):             {v_lp:.4f}")
print(f"Абсолютная разность:         {abs(V_br - v_lp):.6f}")
print("Евклидово расстояние между стратегиями Игрока 1:",
      np.linalg.norm(p_br - p_lp))
print("Евклидово расстояние между стратегиями Игрока 2:",
      np.linalg.norm(q_br - q_lp))