"""3.3. Нормальная система МНК, вариант 20."""
#Метод не требует проходждения через точки 
from pathlib import Path
import numpy as np
#Что ищем. Прямую и параболу, которые приближают табличные данные с
#минимальной суммой квадратов отклонений:


from numpy.polynomial import polynomial as poly

#строим нормальную систему МНК для аппроксимации табличной функции 
#многочленом 1-й и 2-й степени, решаем её методом LU-разложения
X = np.array([-0.7, -0.4, -0.1, 0.2, 0.5, 0.8])
Y = np.array([1.6462, 1.5823, 1.5710, 1.5694, 1.5472, 1.4435])
RESULTS = Path(__file__).resolve().parents[1] / 'results'
#и находим коэффсициенты ai
#lu разложение 
def lu_solve(matrix, rhs):
    """LU с частичным выбором главного элемента: P*A=L*U."""
    u = np.array(matrix, dtype=float, copy=True)
    n = len(u)
    #решив систему построим многочлен 
    #приближающий функцию fx и минимизирующий квадартичное отклонение
    lower = np.eye(n)
    permutation = np.arange(n)
    for k in range(n):
        pivot = k+int(np.argmax(abs(u[k:, k])))
        if abs(u[pivot, k]) < 1e-14:
            raise ValueError('Вырожденная система')
        if pivot != k:
            u[[k,pivot], :] = u[[pivot,k], :]
            # Меняются только уже заполненные столбцы L.
            lower[[k,pivot], :k] = lower[[pivot,k], :k]
            permutation[[k,pivot]] = permutation[[pivot,k]]
        for i in range(k+1, n):
            lower[i,k] = u[i,k]/u[k,k]
            u[i,k:] -= lower[i,k]*u[k,k:]
    pb = np.asarray(rhs, dtype=float)[permutation]
    z = np.zeros(n)
    for i in range(n):
        z[i] = pb[i]-np.dot(lower[i,:i], z[:i])
    result = np.zeros(n)
    for i in range(n-1,-1,-1):
        result[i] = (z[i]-np.dot(u[i,i+1:], result[i+1:]))/u[i,i]
    return result


def least_squares(x, y, degree):
    """Строим нормальную систему через суммы степеней x и решаем её."""
    x,y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    normal = np.array([[np.sum(x**(i+j)) for j in range(degree+1)] for i in range(degree+1)])
    rhs = np.array([np.sum(y*x**i) for i in range(degree+1)])
    return lu_solve(normal, rhs), normal, rhs


def sum_squared_errors(x, y, coefficients):
    residuals = poly.polyval(np.asarray(x), coefficients)-np.asarray(y)
    return float(np.dot(residuals, residuals))


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    RESULTS.mkdir(exist_ok=True)
    print('3.3. Вариант 20. Метод наименьших квадратов')
    grid = np.linspace(X[0], X[-1], 500)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(X,Y,'o:',color='black',label='Табличная функция')
    for degree in [1,2]:
        a, normal, rhs = least_squares(X,Y,degree)
        print(f'\nСтепень {degree}. Нормальная система [A | b]:')
        for row, value in zip(normal,rhs):
            print(' '.join(f'{v:13.8f}' for v in row)+f' | {value:.10f}')
        print('Коэффициенты a0, a1, ...:', ', '.join(f'{v:.12f}' for v in a))
        print(f'Сумма квадратов ошибок = {sum_squared_errors(X,Y,a):.12f}')
        print('  x_i          y_i             F(x_i)          F(x_i)-y_i')
        for xi,yi in zip(X,Y):
            value = poly.polyval(xi,a)
            print(f'{xi:6.2f} {yi:15.10f} {value:15.10f} {value-yi:15.10f}')
        ax.plot(grid,poly.polyval(grid,a),label=f'Многочлен степени {degree}')
    ax.set(xlabel='x',ylabel='y',title='Приближение методом наименьших квадратов')
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / 'lr3_3.png',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
