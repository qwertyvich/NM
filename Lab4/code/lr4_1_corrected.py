"""4.1. Вариант 20. lr4_1_corrected. Запуск: python lr4_1_corrected.py."""
# Что вообще решаем в задании 4.1.
# Дано дифференциальное уравнение второго порядка: оно связывает y, y' и y''.
# То есть мы знаем, как связаны функция, её наклон и изменение этого наклона.
# В начальной точке x=2 известны значение функции y(2)=2sqrt(2)
# и значение её производной y'(2)=3sqrt(2)/2.
# Ищем приближённые значения этой функции на всём отрезке от 2 до 3.
# Для этого строим сетку с шагом 0.1: 2; 2.1; 2.2; ...; 3.
# В первом узле записываем известные начальные значения, а остальные считаем по порядку.
# Одну и ту же задачу решаем методами Эйлера, Рунге–Кутты и Адамса.
# Должны получить таблицу: в каждом узле x — приближённые значения y и её производной.
# Затем повторяем расчёт с шагом 0.05, оцениваем погрешность по Рунге–Ромбергу
# и строим графики, чтобы сравнить результаты методов.
import argparse
import csv
import math
from pathlib import Path
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / 'results'
A, B = 2.0, 3.0

# Здесь используем скорректированные данные: в начальном значении добавлен множитель 2.
# Производную сохраняем. Теперь оба начальных условия согласованы с точным решением.
Y0 = 2*math.sqrt(2)
Z0 = 1.5*math.sqrt(2)
OUTPUT_STEM = 'lr4_1_corrected'
VERSION_LABEL = 'С поправкой y(2)=2sqrt(2)'
REFERENCE_LABEL = 'Точное решение'
ERROR_TITLE = 'Абсолютная ошибка в узлах'
NOTES = ['С ПОПРАВКОЙ: y(2)=2sqrt(2); производная сохранена.',
         'Точное решение y=x^(3/2) удовлетворяет уравнению и обоим начальным условиям.']
SUMMARY_NOTE = 'Истинные ошибки — максимумы отличий от согласованного точного решения.'
SUMMARY_HEADER = 'Метод             p      Истинная h       Истинная h/2     Оценка RR        Ошибка уточнения'

# Это точное решение скорректированной задачи: берём его для сравнения и графика.
# Для самого численного расчёта точное решение не используем.
def exact_solution(x):
    # При x=2 получаем 2sqrt(2), а её производная даёт 3sqrt(2)/2.
    # Теперь функция удовлетворяет уравнению и обоим нашим начальным условиям.
    # Поэтому разность с ней показывает истинную ошибку численного решения.
    x = np.asarray(x, dtype=float)
    return x**1.5


# Строим равномерную сетку: от начальной точки каждый раз прибавляем один и тот же шаг.
# При шаге 0.1 получаем узлы 2; 2.1; 2.2; ...; 3.
# Проверяем, чтобы отрезок делился на шаг нацело и последний узел попал в конец отрезка.
def make_grid(a, b, step):
    if not math.isfinite(step) or step <= 0 or b <= a:
        raise ValueError('Нужен положительный конечный шаг и a < b')
    n = round((b-a)/step)
    if n < 1 or not math.isclose(a+n*step, b, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError('Шаг должен делить длину отрезка нацело')
    return np.linspace(a, b, n+1)


# Общая подготовка для всех трёх методов.
# 1. Вводим z=y'. Тогда z'=y'', и вместо одного уравнения получаем систему из двух.
# 2. Первую правую часть называем f: она равна z и показывает скорость изменения функции.
# Вторую правую часть называем g: её выражаем из исходного уравнения,
# она показывает скорость изменения наклона: g=(3y/4-z/2)/(x(x-1)).
# В коде rhs возвращает сразу обе правые части: сначала f, затем g.
# На вход подаём x и пару значений [y, z], на выходе получаем пару их производных.
def rhs(x, state):
    y, z = state
    return np.array([z, (0.75*y-0.5*z)/(x*(x-1))])


# Метод Эйлера.
# Идея: берём скорость изменения в текущем узле и считаем её постоянной на одном шаге.
# Получается, что на этом маленьком участке идём по касательной к кривой.
def euler_method(func, a, b, step, initial):
    x = make_grid(a, b, step)
    values = np.zeros((len(x), len(initial)))
    # В начальном узле записываем известные y и z из условия.
    values[0] = initial
    for k in range(len(x)-1):
        # 1. Вычисляем в текущем узле обе правые части системы: f и g.
        # 2. Умножаем их на шаг: получаем приближённые приращения y и z.
        # 3. Прибавляем приращения к текущим значениям и получаем следующий узел.
        # Для y используем f, а для z — g. Обе считаем по одним и тем же старым y и z.
        values[k+1] = values[k] + step*func(x[k], values[k])
        # 4. Переходим к следующему узлу и повторяем, пока не дойдём до конца отрезка.
    # Получаем таблицу значений y и z. Порядок точности метода — первый.
    return x, values


# Метод Рунге–Кутты четвёртого порядка.
# Используем ту же систему, но на одном шаге делаем четыре оценки приращений.
# В тетради K — приращение y, L — приращение z.
# В коде они объединены в пару: k1 хранит K и L первой оценки, k2 — второй и так далее.
# Номера 1, 2, 3, 4 здесь обозначают этапы одного шага, а не четыре узла сетки.
def rk4_step(func, x, state, step):
    # 1. Первая оценка: берём текущие x, y, z, считаем f и g и умножаем на шаг.
    k1 = step*func(x, state)
    # 2. Вторая оценка: переходим в середину шага, для первого шага это x=2.05.
    # К текущим y и z прибавляем половины ПЕРВЫХ приращений и снова считаем f и g.
    k2 = step*func(x+step/2, state+k1/2)
    # 3. Третья оценка: x остаётся в середине того же шага.
    # Теперь к исходным y и z прибавляем половины ВТОРЫХ приращений и повторяем расчёт.
    k3 = step*func(x+step/2, state+k2/2)
    # 4. Четвёртая оценка: переходим в конец шага, для первого шага это x=2.1.
    # К исходным y и z прибавляем ТРЕТЬИ приращения целиком и снова считаем f и g.
    k4 = step*func(x+step, state+k3)
    # 5. Складываем четыре оценки: первую и четвёртую берём один раз, вторую и третью — два раза.
    # Делим сумму на шесть и получаем итоговые приращения y и z.
    # Прибавляем их к текущим значениям: получили значения в следующем узле.
    return state+(k1+2*k2+2*k3+k4)/6


# Начинаем с известных начальных данных и повторяем эти четыре оценки на каждом шаге.
# Сначала из 2 получаем 2.1, затем из 2.1 получаем 2.2 и так до правого конца.
# Промежуточные оценки в середине шага нужны только для расчёта очередного узла.
def runge_kutta_method(func, a, b, step, initial):
    x = make_grid(a, b, step)
    values = np.zeros((len(x), len(initial)))
    values[0] = initial
    for k in range(len(x)-1):
        values[k+1] = rk4_step(func, x[k], values[k], step)
    return x, values


# Метод Адамса четвёртого порядка.
# Идея: следующее значение считаем по правым частям системы в четырёх последних узлах.
# Если объяснять откуда берётся формула: по этим правым частям строим кубический многочлен
# и интегрируем его на следующем участке. Получаем коэффициенты 55, -59, 37, -9.
def adams_method(func, a, b, step, initial):
    x = make_grid(a, b, step)
    if len(x) < 5:
        raise ValueError('Для применения Адамса нужны минимум 4 интервала: на [2,3] шаг <=0.25')
    values = np.zeros((len(x), len(initial)))
    values[0] = initial
    # 1. Берём известную начальную точку x=2 и её значения y, z.
    # 2. Выполняем три шага Рунге–Кутты и получаем значения в 2.1, 2.2, 2.3.
    # Теперь есть четыре узла: 2; 2.1; 2.2; 2.3. С ними уже можно начать метод Адамса.
    for k in range(3):
        values[k+1] = rk4_step(func, x[k], values[k], step)
    # 3. Для каждого из этих четырёх узлов вычисляем f и g и сохраняем их в slopes.
    # Это именно правые части системы, а не сами y и z.
    # В записях обозначаем их f_k и g_k: g_k — производная z, а z_k — само значение z в узле.
    slopes = np.zeros_like(values)
    for k in range(4):
        slopes[k] = func(x[k], values[k])
    for k in range(3, len(x)-1):
        # 4. Берём четыре последние пары f, g: текущую и три предыдущие.
        # Индексы этих узлов: k, k-1, k-2, k-3. Значение с индексом k+1 мы ещё только ищем.
        # Умножаем их на 55, -59, 37, -9, складываем и умножаем на шаг, делённый на 24.
        # Полученные приращения прибавляем к текущим y, z: из узлов 2; 2.1; 2.2; 2.3 получаем 2.4.
        values[k+1] = values[k] + step*(55*slopes[k]-59*slopes[k-1]
                                        +37*slopes[k-2]-9*slopes[k-3])/24
        # 5. По найденным y, z в 2.4 вычисляем новые f и g.
        slopes[k+1] = func(x[k+1], values[k+1])
        # 6. Сдвигаемся на один узел: для 2.5 берём уже 2.1; 2.2; 2.3; 2.4.
        # Повторяем те же действия до конца отрезка.
    return x, values


# Уточнение по Рунге–Ромбергу.
# 1. Каждый метод запускаем два раза: с шагом 0.1 и с шагом 0.05.
# 2. Сравниваем два численных результата между собой, без сравнения с точным решением.
# Так оцениваем погрешность результата с меньшим шагом и получаем поправку к нему.
def runge_romberg(coarse, fine, order):
    coarse, fine = np.asarray(coarse), np.asarray(fine)
    if len(fine) != 2*(len(coarse)-1)+1:
        raise ValueError('Нужны вложенные сетки с шагами h и h/2')
    # 3. Сравниваем только одинаковые x: например, значение в 2.1 на одной сетке со значением в 2.1 на другой.
    # Для этого на мелкой сетке берём каждый второй узел.
    # 4. Из результата с шагом 0.05 вычитаем результат с шагом 0.1 и делим на 2**p-1.
    # Здесь p — порядок метода: у Эйлера 1, у Рунге–Кутты и Адамса 4.
    correction = (fine[::2]-coarse)/(2**order-1)
    # 5. Модуль поправки берём как оценку погрешности в общих узлах.
    # Саму поправку, сохраняя её знак, прибавляем к результату с шагом 0.05 — получаем уточнение.
    return np.abs(correction), fine[::2]+correction


# На левом графике показываем полученные решения, на правом — их абсолютные ошибки.
# Чёрная линия — точное решение, оранжевая — Эйлер, синяя — Рунге–Кутта, зелёная — Адамс.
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
    # Точки обозначают узлы, в которых считали решение; линии помогают сравнить ход кривых.
    # Все методы и точное решение начинают с одного и того же значения.
    # Рунге–Кутта и Адамс почти совпадают с точной кривой, но небольшие ошибки остаются.
    # Справа показан модуль ошибки: чем ниже линия, тем точнее результат в этом узле.
    # Логарифмическая шкала позволяет показать на одном рисунке малые и большие различия.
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
    # Все три метода решают одну задачу с одинаковыми начальными данными.
    # Каждый запускаем на двух сетках, чтобы затем оценить погрешность по Рунге–Ромбергу.
    try:
        for name, method, order in methods:
            x, values = method(rhs, A, B, step, initial)
            xf, fine = method(rhs, A, B, step/2, initial)
            # Из таблицы состояний берём первый столбец — значения искомой функции.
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
    # Выводим таблицу решений и оценки точности для каждого метода.
    # Для Эйлера учитываем первый порядок, для Рунге–Кутты и Адамса — четвёртый.
    # Здесь точное решение согласовано с начальными данными, поэтому сравнение даёт истинные ошибки.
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
