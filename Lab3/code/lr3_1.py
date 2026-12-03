"""3.1. Интерполяция Лагранжа и Ньютона, вариант 20."""
#По четырём узлам строим многочлен третьей степени, проходящий через заданные точки
from pathlib import Path
import math
import numpy as np
from numpy.polynomial import polynomial as poly
#fx- исходная функция
#оранджевй - интепорляционный многочлен
#точки- узлы интерполяции
X_STAR = 0.1
NODE_SETS = {'a': [-0.4, -0.1, 0.2, 0.5], 'b': [-0.4, 0.0, 0.2, 0.5]}
RESULTS = Path(__file__).resolve().parents[1] / 'results'
# суть алгоритма в построение приближенной фнукции
# и ее представления в виде многочлена

#arcsos(x) + x
def f(x):
    return math.acos(x) + x

#для кажлого набора узлов строим многочлен влияния Лагранжа
#который равен единице в узле и нулю в остальных узлах
def lagrange_polynomial(x, y):
    """Коэффициенты в порядке a0, a1, ..., an."""
    result = np.zeros(len(x))
    for i in range(len(x)):
        # он прелставляет собой произведение всех узлов x-xj, кроме собственного
        # то есть i!=j 
        #вида x -xj / xi - xj
        basis = np.array([1.0])
        for j in range(len(x)):
            if i != j:
                # собираем полином
                #сумма значчений функции на ее многочлен влияния
                basis = poly.polymul(basis, [-x[j], 1.0]) / (x[i] - x[j])
        result = poly.polyadd(result, y[i] * basis)
    return result

#метод ньютона строит многочлен по разделенным разностям
#где в первом столбце - значение функции 
#а каждый последующий порядок разделенных разностей строится как
def divided_differences(x, y):
    """В столбце k находятся разделённые разности порядка k."""
    n = len(x)
    table = np.zeros((n, n))
    #разница соседних разностей предыдущего порядка деленная на растояние между край. узлами
    table[:, 0] = y
    for k in range(1, n):
        for i in range(n-k):
            #
            table[i, k] = (table[i+1, k-1] - table[i, k-1]) / (x[i+k] - x[i])
    return table

#строим полином ньютона как сумму произведений  
#коэффициентов разделенных разностей на произведение обнуляющих множителей
def newton_polynomial(x, y):
    coefficients = divided_differences(x, y)[0]
    result = np.array([coefficients[0]])
    basis = np.array([1.0])
    for k in range(1, len(x)):
        basis = poly.polymul(basis, [-x[k-1], 1.0])
        result = poly.polyadd(result, coefficients[k] * basis)
    return result


def newton_value(x, coefficients, point):
    result = coefficients[-1]
    for k in range(len(coefficients)-2, -1, -1):
        result = result * (point - x[k]) + coefficients[k]
    return float(result)


def polynomial_string(coefficients):
    result = ''
    for i, a in enumerate(coefficients):
        if abs(a) < 1e-14:
            continue
        term = f'{abs(a):.12g}' + (f'*x^{i}' if i > 1 else '*x' if i else '')
        result += (' - ' if a < 0 else ' + ') + term if result else ('-' if a < 0 else '') + term
    return result or '0'


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    RESULTS.mkdir(exist_ok=True)
    print('3.1. Вариант 20. f(x) = arccos(x) + x; X* = 0.1')
    print(f'Точное значение f(X*) = {f(X_STAR):.12f}')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (label, nodes) in zip(axes, NODE_SETS.items()):
        x = np.array(nodes)
        y = np.array([f(t) for t in x])
        lagrange = lagrange_polynomial(x, y)
        newton = newton_polynomial(x, y)
        dd = divided_differences(x, y)
        print(f'\nНабор {label}:')
        print('      x_i           y_i')
        for xi, yi in zip(x, y):
            print(f'{xi:10.4f} {yi:16.12f}')
        print('Многочлен Лагранжа:', polynomial_string(lagrange))
        print('Многочлен Ньютона: ', polynomial_string(newton))
        print('Коэффициенты формы Ньютона:', ', '.join(f'{v:.12g}' for v in dd[0]))
        print('Таблица разделённых разностей:')
        #Далее в точке Х* вычисляем значение многочлена Лагранжа и Ньютона
        #и абсолютную погрешность |P(X*)-f(X*)|
        #
        for i in range(len(x)):
            print(' '.join(f'{dd[i,k]:16.12f}' for k in range(len(x)-i)))
        for name, value in [('Лагранж', poly.polyval(X_STAR, lagrange)),
                            ('Ньютон', newton_value(x, dd[0], X_STAR))]:
            print(f'{name}: P(X*) = {value:.12f}; |P(X*)-f(X*)| = {abs(value-f(X_STAR)):.12g}')
        grid = np.linspace(x[0], x[-1], 500)
        ax.plot(grid, [f(t) for t in grid], label='f(x)')
        ax.plot(grid, poly.polyval(grid, lagrange), '--', label='L3(x) = N3(x)')
        ax.scatter(x, y, color='black', label='Узлы')
        ax.scatter([X_STAR], [poly.polyval(X_STAR, lagrange)], marker='x', color='red', label='X*')
        ax.set(title=f'Набор {label}', xlabel='x', ylabel='y')
        ax.grid(alpha=.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / 'lr3_1.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
