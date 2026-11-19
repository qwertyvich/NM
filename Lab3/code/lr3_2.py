"""3.2. Естественный кубический сплайн, вариант 20."""
from bisect import bisect_right
from pathlib import Path
import numpy as np

X = np.array([-0.4, -0.1, 0.2, 0.5, 0.8])
Y = np.array([1.5823, 1.5710, 1.5694, 1.5472, 1.4435])
X_STAR = 0.1
RESULTS = Path(__file__).resolve().parents[1] / 'results'


def tridiagonal_solve(lower, diagonal, upper, rhs):
    """Метод прогонки. Крайние lower[0] и upper[-1] равны нулю."""
    n = len(rhs)
    p = np.zeros(n)
    q = np.zeros(n)
    for i in range(n):
        denominator = diagonal[i] + (lower[i] * p[i-1] if i else 0)
        if abs(denominator) < 1e-14:
            raise ValueError('Нулевой знаменатель в методе прогонки')
        p[i] = -upper[i] / denominator
        q[i] = (rhs[i] - (lower[i] * q[i-1] if i else 0)) / denominator
    solution = np.zeros(n)
    solution[-1] = q[-1]
    for i in range(n-2, -1, -1):
        solution[i] = p[i] * solution[i+1] + q[i]
    return solution


def build_spline(x, y):
    """S_i(x)=a_i+b_i*t+c_i*t²+d_i*t³, t=x-x_i, i=0,...,n-2."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    h = np.diff(x)
    if len(x) != len(y) or len(x) < 3 or np.any(h <= 0):
        raise ValueError('Нужны минимум три строго возрастающих узла и соответствующие значения')
    m = len(x)-2
    lower, diagonal, upper, rhs = (np.zeros(m) for _ in range(4))
    for row in range(m):
        i = row+1
        lower[row] = h[i-1] if row else 0.0
        diagonal[row] = 2*(h[i-1]+h[i])
        upper[row] = h[i] if row < m-1 else 0.0
        rhs[row] = 3*((y[i+1]-y[i])/h[i] - (y[i]-y[i-1])/h[i-1])
    # c в узлах; естественные условия c[0]=c[-1]=0.
    c = np.zeros(len(x))
    c[1:-1] = tridiagonal_solve(lower, diagonal, upper, rhs)
    a = y[:-1].copy()
    b = np.diff(y)/h - h*(2*c[:-1]+c[1:])/3
    d = np.diff(c)/(3*h)
    return np.column_stack((a, b, c[:-1], d))


def spline_value(x, coefficients, point):
    if point < x[0] or point > x[-1]:
        raise ValueError('Точка находится вне отрезка интерполяции')
    i = min(bisect_right(x, point)-1, len(x)-2)
    t = point-x[i]
    a,b,c,d = coefficients[i]
    return float(a+t*(b+t*(c+t*d)))


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    RESULTS.mkdir(exist_ok=True)
    coefficients = build_spline(X, Y)
    print('3.2. Вариант 20. S_i = a_i+b_i*t+c_i*t²+d_i*t³, t=x-x_i')
    print('Условия: S\'\'(-0.4) = S\'\'(0.8) = 0')
    print(' i       интервал             a               b               c               d')
    for i, row in enumerate(coefficients):
        print(f'{i:2} [{X[i]:5.1f}, {X[i+1]:5.1f}] ' + ' '.join(f'{v:15.11f}' for v in row))
    print(f'S({X_STAR}) = {spline_value(X, coefficients, X_STAR):.12f}')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i in range(len(X)-1):
        grid = np.linspace(X[i], X[i+1], 120)
        a,b,c,d = coefficients[i]
        t = grid-X[i]
        ax.plot(grid, a+b*t+c*t*t+d*t*t*t, color='tab:blue', label='Сплайн' if i==0 else None)
    ax.scatter(X, Y, color='black', label='Табличные значения')
    ax.scatter([X_STAR], [spline_value(X, coefficients, X_STAR)], color='red', label='S(X*)')
    ax.set(xlabel='x', ylabel='y', title='Естественный кубический сплайн')
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / 'lr3_2.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
