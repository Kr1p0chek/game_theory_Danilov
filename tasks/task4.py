import numpy as np


# Случайные индексы согласованности (RI) для матриц размером от 1 до 10 (по Саати)
RI_TABLE = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49
}

def get_ri(n):
    return RI_TABLE.get(n, np.nan)

def input_matrix(size, name="", labels=None):
    mat = np.eye(size)
    print(f"\nВвод матрицы '{name}' ({size}x{size})")
    print("Шкала важности: 1 — равная важность, 9 — абсолютное превосходство.")
    print("Для каждой пары сначала укажите, что важнее, затем во сколько раз.")
    for i in range(size):
        for j in range(i + 1, size):
            if labels:
                left = labels[i]
                right = labels[j]
            else:
                left = f"Элемент {i+1}"
                right = f"Элемент {j+1}"
            
            while True:
                choice = input(
                    f"\n  Сравниваем: (1) {left}  vs  (2) {right}\n"
                    f"  Что важнее? (1 - {left}, 2 - {right}, 0 - одинаково): "
                ).strip()
                if choice in ('0', '1', '2'):
                    break
                print("Пожалуйста, введите 0, 1 или 2.")
            
            if choice == '0':
                mat[i, j] = 1.0
                mat[j, i] = 1.0
                continue
            
            while True:
                try:
                    val = int(input("  Во сколько раз важнее? (1-9): "))
                    if 1 <= val <= 9:
                        break
                    print("Значение должно быть от 1 до 9.")
                except ValueError:
                    print("Введите целое число от 1 до 9.")
            
            if choice == '1':
                mat[i, j] = val
                mat[j, i] = 1.0 / val
            else:
                mat[j, i] = val
                mat[i, j] = 1.0 / val
    return mat

def input_consistent_matrix(size, name="", labels=None):
    """Запрашивает матрицу до тех пор, пока CR <= 0.1 (если возможно)."""
    while True:
        mat = input_matrix(size, name, labels)
        pv, lmax = compute_priority_vector(mat)
        ci, cr = compute_ci_cr(mat, lmax)
        print(f"\nCI = {ci:.4f}, CR = {cr:.4f}")
        if cr <= 0.1 or np.isnan(cr):
            print("Согласованность приемлема (CR <= 0.1).")
            return mat, pv, lmax, ci, cr
        else:
            print(f"Несогласованность CR = {cr:.4f} > 0.1. Повторите ввод матрицы '{name}'.")

def compute_priority_vector(matrix):
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    max_idx = np.argmax(np.real(eigenvalues))
    lambda_max = np.real(eigenvalues[max_idx])
    principal_eigenvector = np.real(eigenvectors[:, max_idx])
    priority_vector = principal_eigenvector / np.sum(principal_eigenvector)
    return priority_vector, lambda_max

def compute_ci_cr(matrix, lambda_max):
    n = matrix.shape[0]
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri = get_ri(n)
    if ri is None or np.isnan(ri):
        cr = np.nan
    else:
        cr = ci / ri if ri != 0 else 0.0
    return ci, cr

def main():
    print("Метод анализа иерархий (АНР) для выбора СУБД")
    print("Цель: Выбор базы данных для нового микросервиса")

    alternatives = [
        "PostgreSQL",
        "MongoDB",
        "Microsoft SQL Server",
        "Cassandra",
        "MySQL",
        "SQLite"
    ]

    criteria = [
        "Производительность",
        "Стоимость",
        "Масштабируемость",
        "Простота поддержки"
    ]

    n_alts = len(alternatives)
    n_crit = len(criteria)

    print("\nАльтернативы:")
    for i, alt in enumerate(alternatives, 1):
        print(f"  {i}. {alt}")
    print("\nКритерии:")
    for i, cr in enumerate(criteria, 1):
        print(f"  {i}. {cr}")

    # Матрица парных сравнений критериев относительно цели
    print("Ввод матрицы сравнения КРИТЕРИЕВ относительно ЦЕЛИ")
    crit_matrix, crit_weights, crit_lmax, crit_ci, crit_cr = input_consistent_matrix(
        n_crit, "Критерии", labels=criteria)
    print("\nВеса критериев (приоритеты):")
    for cr, w in zip(criteria, crit_weights):
        print(f"  {cr}: {w:.4f}")

    # Матрицы сравнения альтернатив относительно каждого критерия
    alt_weights_by_crit = {}  # ключ: критерий, значение: вектор приоритетов
    for crit_idx, crit_name in enumerate(criteria):
        print(f"\nВвод матрицы сравнения альтернатив относительно критерия '{crit_name}'")
        mat, pv, lmax, ci, cr = input_consistent_matrix(
            n_alts, f"Альтернативы по '{crit_name}'", labels=alternatives)
        alt_weights_by_crit[crit_name] = pv
        print(f"Локальные приоритеты альтернатив по критерию '{crit_name}':")
        for alt, w in zip(alternatives, pv):
            print(f"  {alt}: {w:.4f}")
        print(f"CI = {ci:.4f}, CR = {cr:.4f}")

    # Вычисление глобальных приоритетов
    global_weights = np.zeros(n_alts)
    for crit_idx, crit_name in enumerate(criteria):
        global_weights += crit_weights[crit_idx] * alt_weights_by_crit[crit_name]

    # Вывод итогов
    print("\nИтоговые глобальные приоритеты альтернатив")
    ranking = sorted(zip(alternatives, global_weights), key=lambda x: x[1], reverse=True)
    for rank, (alt, weight) in enumerate(ranking, 1):
        print(f"  {rank}. {alt}: {weight:.4f}")
    best_alt, best_weight = ranking[0]
    print(f"\nЛучшая альтернатива: {best_alt} (приоритет {best_weight:.4f})")

if __name__ == "__main__":
    main()