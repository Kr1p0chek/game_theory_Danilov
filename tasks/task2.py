import numpy as np
from scipy.optimize import linprog

np.random.seed(109)
rng = np.random.default_rng()

# кол-во узлов
N = 8

# Ценность узлов (от 50 до 200)
V = np.random.randint(50, 201, size=N)

# Стоимость защиты (от 10 до 50)
C = np.random.randint(10, 51, size=N)

# Вероятность успеха атаки при защите (от 0,05 до 0,2 округ. до 2 зн. после ,)
p_succ_def = round(rng.uniform(low=0.05, high=0.2, size=None), 2)
# Вероятность успеха атаки без защиты (от 0,8 до 0,95 округ. до 2 зн. после ,)
p_succ_no_def = round(rng.uniform(low=0.8, high=0.95, size=None), 2)

# Средняя цена защиты
avg_cost = np.mean(C)

# Бюджет на ~3 защиты
B = 3 * avg_cost

print("Входные данные")
print(f"Количество узлов N = {N}")
print(f"Бюджет B = {B:.2f}")
print("Узлы:")
for i in range(N):
    print(f"  Узел {i+1}: ценность V={V[i]:3d}, стоимость защиты C={C[i]:2d}")
print(f"p_succ_no_def = {p_succ_no_def}, p_succ_def = {p_succ_def}\n")

# Переменные: x_1..x_n, t
c = np.zeros(N + 1)
c[-1] = 1.0  # t

# Ограничения-неравенства
A_ub = []
b_ub = []

# V_j * (p_succ_def - p_succ_no_def) * x_j - t <= -V_j * p_succ_no_def
for j in range(N):
    coeffs = np.zeros(N + 1)
    coeffs[j] = V[j] * (p_succ_def - p_succ_no_def)
    coeffs[-1] = -1.0
    A_ub.append(coeffs)
    b_ub.append(-V[j] * p_succ_no_def)

# Бюджетное ограничение
coeff_budget = np.zeros(N + 1)
coeff_budget[:N] = C
A_ub.append(coeff_budget)
b_ub.append(B)

# Границы переменных
bounds = [(0, 1) for _ in range(N)] + [(None, None)]


res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

if not res.success:
    print("Линейное программирование не сошлось:", res.message)
else:
    x_opt = res.x[:N]
    t_opt = res.x[-1]
    
    # Ожидаемые ущербы по каждому узлу при оптимальной стратегии
    U_opt = V * (p_succ_no_def + x_opt * (p_succ_def - p_succ_no_def))
    best_target = np.argmax(U_opt)  # узел, который атакует ведомый
    
    print("\nРезультаты")
    print("Оптимальные вероятности защиты x_i:")
    for i in range(N):
        print(f"  Узел {i+1}: x = {x_opt[i]:.4f}, ожидаемый ущерб U = {U_opt[i]:.2f}")
    print(f"\nМинимальный гарантированный ожидаемый ущерб (цена игры): {t_opt:.2f}")
    print(f"Атакующий выберет узел {best_target+1} (U_max = {U_opt[best_target]:.2f})")
    
    budget_used = np.dot(C, x_opt)
    print(f"Использовано бюджета: {budget_used:.2f} (из {B:.2f})")
    
    print("\nАнализ")
    print("Защищённые узлы (x_i > 0.5) и их ценность/стоимость:")
    for i in range(N):
        if x_opt[i] > 0.5:
            print(f"  Узел {i+1}: V={V[i]}, C={C[i]}, x={x_opt[i]:.2f}")
    print("Узлы с пренебрежимой защитой (x_i ≈ 0):")
    for i in range(N):
        if x_opt[i] < 1e-6:
            print(f"  Узел {i+1}: V={V[i]}, C={C[i]}")