import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

strategies = ['Быстрый релиз', 'Тестирование', 'Отмена']
states = ['Стабильная нагрузка', 'Пиковая нагрузка', 'Сбой зависимости']

tree = {
    'Быстрый релиз': {
        'prob_states': [0.4, 0.4, 0.2],
        'Стабильная нагрузка': {
            'prob_results': [0.7, 0.2, 0.1],
            'payoffs': [250, 100, -100]
        },
        'Пиковая нагрузка': {
            'prob_results': [0.3, 0.4, 0.3],
            'payoffs': [200, 50, -150]
        },
        'Сбой зависимости': {
            'prob_results': [0.1, 0.2, 0.7],
            'payoffs': [50, -50, -200]
        }
    },
    'Тестирование': {
        'prob_states': [0.3, 0.4, 0.3],
        'Стабильная нагрузка': {
            'prob_results': [0.85, 0.1, 0.05],
            'payoffs': [200, 50, -150]
        },
        'Пиковая нагрузка': {
            'prob_results': [0.6, 0.3, 0.1],
            'payoffs': [150, 0, -200]
        },
        'Сбой зависимости': {
            'prob_results': [0.3, 0.4, 0.3],
            'payoffs': [25, -50, -250]
        }
    },
    'Отмена': {
        'prob_states': [0.3, 0.4, 0.3],
        'Стабильная нагрузка': {
            'prob_results': [0.0, 0.0, 1.0],
            'payoffs': [0, 0, -10]
        },
        'Пиковая нагрузка': {
            'prob_results': [0.0, 0.0, 1.0],
            'payoffs': [0, 0, -25]
        },
        'Сбой зависимости': {
            'prob_results': [0.0, 0.0, 1.0],
            'payoffs': [0, 0, -50]
        }
    }
}

def print_decision_tree(tree):
    # Порядок состояний и их отображаемые названия
    state_keys = [
        'Стабильная нагрузка',
        'Пиковая нагрузка',
        'Сбой зависимости'
    ]
    state_display = {
        'Стабильная нагрузка': 'Стабильная нагрузка',
        'Пиковая нагрузка': 'Пиковая загрузка',
        'Сбой зависимости': 'Сбой зависимостей'
    }
    outcome_labels = ['Успех', 'Частичный успех', 'Провал']

    for action, data in tree.items():
        print(f"{action}:")
        prob_states = data['prob_states']

        for i, state_key in enumerate(state_keys):
            state_info = data[state_key]
            p_state = prob_states[i]
            print(f"    {state_display[state_key]}(p={p_state})")

            probs = state_info['prob_results']
            payoffs = state_info['payoffs']

            for j, label in enumerate(outcome_labels):
                p_res = probs[j]
                payoff = payoffs[j]
                print(f"        {label}: p={p_res} Выплата: {payoff} тыс. $")

print_decision_tree(tree)

def compute_emv_sigma(strategy_data):
    outcomes = []
    for s, p_s in zip(states, strategy_data['prob_states']):
        probs = strategy_data[s]['prob_results']
        pays = strategy_data[s]['payoffs']
        for prob_r, pay in zip(probs, pays):
            outcomes.append((p_s * prob_r, pay))
    emv = sum(p * v for p, v in outcomes)
    variance = sum(p * (v - emv) ** 2 for p, v in outcomes)
    sigma = np.sqrt(variance)
    return emv, sigma

results = {}
print("\nEMV и риск для каждой стратегии")
for strat in strategies:
    emv, sigma = compute_emv_sigma(tree[strat])
    results[strat] = (emv, sigma)
    print(f"{strat:15s}: EMV = {emv:8.2f} тыс. $, Риск σ = {sigma:8.2f} тыс. $")


# Визуализация дерева решений
fig, ax = plt.subplots(figsize=(20, 14))
ax.set_xlim(-1, 10)
ax.set_ylim(-1, 13)
ax.axis('off')

ROOT = (1.0, 6.5)
STRAT_X = 3.5
STATE_X = 6.5
RESULT_X = 9.0

strat_y = {
    'Быстрый релиз': 10.5,
    'Тестирование': 6.5,
    'Отмена': 2.5
}

state_offsets = [2.0, 0.0, -2.0]
result_offsets = [0.6, 0.0, -0.6]

ax.text(*ROOT, 'Решение менеджера\n(выбор стратегии)', ha='center', va='center',
        bbox=dict(boxstyle='round', facecolor='lightblue'), fontsize=10)

for strat, sy in strat_y.items():
    strat_point = (STRAT_X, sy)
    ax.plot([ROOT[0], STRAT_X], [ROOT[1], sy], 'k-', lw=1)
    ax.text(*strat_point, strat, ha='center', va='center',
            bbox=dict(boxstyle='round', facecolor='lightgrey'), fontsize=9)
    
    prob_states = tree[strat]['prob_states']
    for i, state in enumerate(states):
        state_y = sy + state_offsets[i]
        state_point = (STATE_X, state_y)
        
        ax.plot([STRAT_X, STATE_X], [sy, state_y], 'k-', lw=0.8)
        ax.text(*state_point, f'{state}\np={prob_states[i]}', ha='center', va='center',
                bbox=dict(boxstyle='round', facecolor='lightyellow'), fontsize=8)
        
        probs = tree[strat][state]['prob_results']
        payoffs = tree[strat][state]['payoffs']
        result_labels = ['Успех', 'Частичный\nуспех', 'Провал']
        for j, (rlabel, p_res, pay) in enumerate(zip(result_labels, probs, payoffs)):
            res_y = state_y + result_offsets[j]
            res_point = (RESULT_X, res_y)
            
            ax.plot([STATE_X, RESULT_X], [state_y, res_y], 'k-', lw=0.5)
            
            mid_x, mid_y = (STATE_X + RESULT_X) / 2, (state_y + res_y) / 2
            ax.text(mid_x, mid_y, f'p={p_res}', fontsize=7, color='darkred', ha='center', va='center',
                    bbox=dict(facecolor='white', edgecolor='none', pad=0))
            
            ax.text(*res_point, f'{rlabel}\n{pay} тыс. $', ha='center', va='center',
                    fontsize=8, bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray'))

plt.title('Дерево решений', fontsize=14, pad=20)
plt.tight_layout()
plt.savefig('task3.png', dpi=150) # Сохранение дерева без отображения

print("\nТаблица сравнения")
print("Стратегия        | EMV (тыс. $) | σ (тыс. $) | EMV/σ")
print("-" * 50)
for strat, (emv, sigma) in results.items():
    ratio = emv / sigma if sigma != 0 else float('inf')
    print(f"{strat:15s}  | {emv:12.2f} | {sigma:10.2f} | {ratio:6.2f}")

# Парето-оптимальные стратегии
pareto = []
for s1 in strategies:
    emv1, sigma1 = results[s1]
    dominated = False
    for s2 in strategies:
        emv2, sigma2 = results[s2]
        if (emv2 >= emv1 and sigma2 <= sigma1) and (emv2 > emv1 or sigma2 < sigma1):
            dominated = True
            break
    if not dominated:
        pareto.append(s1)

print(f"\nПарето-оптимальные стратегии: {pareto}")