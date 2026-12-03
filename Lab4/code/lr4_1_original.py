"""4.1. Вариант 20. lr4_1_original. Запуск: python lr4_1_original.py."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / 'results'
A, B = 2.0, 3.0

# 1. КАК ДАНО: сохраняем и y(2)=sqrt(2), и напечатанную функцию x^(3/2).
# Поэтому расхождение с таблицей видно уже в начальной точке и не исчезает при уменьшении шага.
Y0 = math.sqrt(2)
Z0 = 1.5*math.sqrt(2)
OUTPUT_STEM = 'lr4_1_original'
VERSION_LABEL = 'Как дано в условии'
REFERENCE_LABEL = 'Функция из таблицы'
ERROR_TITLE = 'Расхождение с функцией из таблицы'
NOTES = ['БЕЗ ПОПРАВОК: y(2)=sqrt(2), напечатанная функция y=x^(3/2).',
         'Эта функция при x=2 равна 2sqrt(2), поэтому не является точным решением заданной задачи Коши.',
         'Расхождение в начале равно sqrt(2). Большие отклонения от таблицы не означают ошибку методов.']
SUMMARY_NOTE = 'Столбцы отклонений от таблицы НЕ являются истинными ошибками численного метода.'
SUMMARY_HEADER = 'Метод             p      Отклонение h     Отклонение h/2    Оценка RR        Откл. уточнения'

# Решаем x(x-1)y'' + y'/2 - 3y/4 = 0 на [2,3].
def exact_solution(x):
    # В обоих файлах используем именно напечатанную функцию x^(3/2).
    # В версии «как дано» это функция для сравнения, а не точное решение её задачи Коши.
    x = np.asarray(x, dtype=float)
    return x**1.5


def make_grid(a, b, step):
    if not math.isfinite(step) or step <= 0 or b <= a:
        raise ValueError('Нужен положительный конечный шаг и a < b')
    n = round((b-a)/step)
    if n < 1 or not math.isclose(a+n*step, b, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError('Шаг должен делить длину отрезка нацело')
    return np.linspace(a, b, n+1)


def rhs(x, state):
    # 1. Вводим z=y'. Вместо одного уравнения второго порядка решаем систему:
    # y'=z, а z' выражаем из исходного уравнения. Продвигаем обе величины вместе.
    y, z = state
    return np.array([z, (0.75*y-0.5*z)/(x*(x-1))])


def euler_method(func, a, b, step, initial):
    x = make_grid(a, b, step)
    values = np.zeros((len(x), len(initial)))
    values[0] = initial
    for k in range(len(x)-1):
        # ЭЙЛЕР: берём наклон в начале шага и прибавляем шаг, умноженный на наклон.
        # Повторяем переход от начальных условий до правого конца. Порядок — первый.
        values[k+1] = values[k] + step*func(x[k], values[k])
    return x, values


def rk4_step(func, x, state, step):
    # РУНГЕ–КУТТА: оцениваем приращения в начале, дважды в середине и в конце шага.
    # Промежуточные значения y и z уточняем предыдущим приращением.
    k1 = step*func(x, state)
    k2 = step*func(x+step/2, state+k1/2)
    k3 = step*func(x+step/2, state+k2/2)
    k4 = step*func(x+step, state+k3)
    # Объединяем четыре приращения с весами 1,2,2,1. Порядок метода — четвёртый.
    return state+(k1+2*k2+2*k3+k4)/6


def runge_kutta_method(func, a, b, step, initial):
    x = make_grid(a, b, step)
    values = np.zeros((len(x), len(initial)))
    values[0] = initial
    for k in range(len(x)-1):
        values[k+1] = rk4_step(func, x[k], values[k], step)
    return x, values


def adams_method(func, a, b, step, initial):
    x = make_grid(a, b, step)
    if len(x) < 5:
        raise ValueError('Для применения Адамса нужны минимум 4 интервала: на [2,3] шаг <=0.25')
    values = np.zeros((len(x), len(initial)))
    values[0] = initial
    # АДАМС четвёртого порядка использует наклоны в последних четырёх узлах.
    # Поэтому первые три шага считаем Рунге–Куттой; начальная точка уже известна.
    for k in range(3):
        values[k+1] = rk4_step(func, x[k], values[k], step)
    slopes = np.zeros_like(values)
    for k in range(4):
        slopes[k] = func(x[k], values[k])
    for k in range(3, len(x)-1):
        # По четырём прежним наклонам прогнозируем следующее значение системы.
        values[k+1] = values[k] + step*(55*slopes[k]-59*slopes[k-1]
                                        +37*slopes[k-2]-9*slopes[k-3])/24
        slopes[k+1] = func(x[k+1], values[k+1])
    return x, values


def runge_romberg(coarse, fine, order):
    coarse, fine = np.asarray(coarse), np.asarray(fine)
    if len(fine) != 2*(len(coarse)-1)+1:
        raise ValueError('Нужны вложенные сетки с шагами h и h/2')
    # РУНГЕ–РОМБЕРГ: сравниваем решения только в совпадающих узлах двух сеток.
    # Поправка оценивает ошибку мелкой сетки; её добавление даёт уточнённое решение.
    correction = (fine[::2]-coarse)/(2**order-1)
    return np.abs(correction), fine[::2]+correction


def draw_plots(x, solutions, exact, output, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    dense = np.linspace(x[0], x[-1], 600)
    axes[0].plot(dense, exact(dense), color='black', label=REFERENCE_LABEL, linewidth=2)
    colors = ['tab:orange', 'tab:blue', 'tab:green']
    for (name, y), color in zip(solutions.items(), colors):
        axes[0].plot(x, y, 'o--', markersize=3, color=color, label=name)
        error = np.abs(y-exact(x))
        axes[1].semilogy(x, np.maximum(error, 1e-16), 'o-', markersize=3, color=color, label=name)
    # Слева сравниваем напечатанную функцию и численные кривые. Точки — узлы сетки.
    # Справа — модули различий. В версии «как дано» они включают несогласованность условия.
    # Логарифмический масштаб позволяет видеть ошибки разных порядков величины.
    # Для отображения нулевых ошибок на этой шкале используется нижний порог 1e-16.
    axes[0].set(title=title, xlabel='x', ylabel='y')
    axes[1].set(title=ERROR_TITLE+'\n(логарифмическая шкала)', xlabel='x', ylabel='Абсолютное отклонение')
    for ax in axes:
        ax.grid(alpha=.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step', type=float, default=0.1, help='Шаг h (по умолчанию 0.1)')
    args = parser.parse_args()
    step = args.step
    initial = np.array([Y0, Z0])
    methods = [('Эйлер', euler_method, 1), ('Рунге–Кутта 4', runge_kutta_method, 4),
               ('Адамс 4', adams_method, 4)]
    solutions, fine_solutions, summaries = {}, {}, []
    # 2. Каждый метод начинает с одних и тех же начальных данных выбранного файла.
    try:
        for name, method, order in methods:
            x, values = method(rhs, A, B, step, initial)
            xf, fine = method(rhs, A, B, step/2, initial)
            estimate, refined = runge_romberg(values[:,0], fine[:,0], order)
            solutions[name] = values
            fine_solutions[name] = fine
            summaries.append((name, order, np.max(abs(values[:,0]-exact_solution(x))),
                              np.max(abs(fine[:,0]-exact_solution(xf))), np.max(estimate),
                              np.max(abs(refined-exact_solution(x)))))
    except ValueError as error:
        parser.error(str(error))
    lines = ['4.1. Задача Коши, вариант 20. '+VERSION_LABEL,
             "x(x-1)y'' + y'/2 - 3y/4 = 0; x в [2,3].",
             f"y(2)={Y0:.12f}; y'(2)={Z0:.12f}; h={step}; h/2={step/2}."]
    lines.extend(NOTES)
    names = list(solutions)
    lines += ['', 'Решение y на сетке h:', '      x        Из таблицы        Эйлер          РК4            Адамс4']
    for i,xi in enumerate(x):
        lines.append(f'{xi:8.4f} {exact_solution(xi):15.10f} '+' '.join(f'{solutions[n][i,0]:15.10f}' for n in names))
    # 3. RR оценивает ошибку мелкой сетки в общих узлах. Начальные данные на двух сетках одинаковые.
    lines += ['', 'RR относится к мелкой сетке в ОБЩИХ узлах; сравниваются точки i и 2*i.',
              SUMMARY_NOTE, SUMMARY_HEADER]
    for name,order,ec,ef,rr,er in summaries:
        lines.append(f'{name:16} {order} {ec:16.8e} {ef:16.8e} {rr:16.8e} {er:16.8e}')
    text='\n'.join(lines)+'\n'
    print(text,end='')
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/f'{OUTPUT_STEM}.txt').write_text(text,encoding='utf-8')
    with (RESULTS/f'{OUTPUT_STEM}.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream)
        writer.writerow(['x','y_from_table']+[f'{n}_{v}' for n in names for v in ['y_h','z_h','y_h2_common','RR_estimate','y_RR']])
        for i,xi in enumerate(x):
            row=[xi,exact_solution(xi)]
            for name,_,order in methods:
                estimate,refined=runge_romberg(solutions[name][:,0],fine_solutions[name][:,0],order)
                row += [solutions[name][i,0],solutions[name][i,1],fine_solutions[name][2*i,0],estimate[i],refined[i]]
            writer.writerow(row)
    draw_plots(x,{n:v[:,0] for n,v in solutions.items()},exact_solution,
               RESULTS/f'{OUTPUT_STEM}.png',f'{VERSION_LABEL}, h={step}')


if __name__ == '__main__':
    main()
