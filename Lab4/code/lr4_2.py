"""4.2. Краевая задача, вариант 20. Запуск: python lr4_2.py --step 0.1."""
# Что вообще решаем в задании 4.2.
# Дано уравнение второго порядка и условия на двух концах отрезка от 0 до 1.
# Слева известна производная y'(0)=4, справа — связь производной и функции: y'(1)-2y(1)=-4.
# Ищем значения функции в узлах сетки так, чтобы выполнялись и уравнение, и оба условия.
# Решаем двумя способами: методом стрельбы и методом конечных разностей.
# В результате получаем по таблице значений y для каждого метода и сравниваем их с точным решением.
# Каждый метод повторяем с шагом вдвое меньше и оцениваем погрешность по Рунге–Ромбергу.
import argparse
import csv
from pathlib import Path
import numpy as np
# Сетку, шаги Рунге–Кутты и Рунге–Ромберга берём из первого задания.
from lr4_1 import make_grid, runge_kutta_method, runge_romberg

RESULTS = Path(__file__).resolve().parents[1] / 'results'
A, B = 0.0, 1.0


# Точное решение берём для проверки результата и для графика.
# Сами значения численными методами считаем без его использования.
def exact_solution(x):
    x = np.asarray(x, dtype=float)
    return np.exp(2*x)+2*x+1


# Подготовка системы для стрельбы.
# В нашем уравнении перед второй производной стоит x, а начинать нужно с x=0.
# Если просто выразить вторую производную, в начале получится деление на ноль.
# Поэтому сначала подставляем x=0 в исходное уравнение: остаётся -y'(0)+2y(0)=0.
# Производная слева равна 4, отсюда находим y(0)=2.
# Затем дифференцируем исходное уравнение и для гладкого решения получаем y'''=2y''.
# Вводим z=y' и w=y'': получаем систему из трёх уравнений без деления на x.
def regular_rhs(x, state):
    # Первая правая часть — z, вторая — w, третья — удвоенное w.
    # Теперь методом Рунге–Кутты можем считать сразу тройку [y, z, w] от 0 до 1.
    # Наши начальные y и z обеспечивают выполнение исходного уравнения в нуле;
    # вдоль этой системы оно тоже сохраняется.
    y, z, w = state
    return np.array([z, w, 2*w])


# Метод стрельбы.
# Идея: подбираем начальные данные так, чтобы попасть в условие на другом конце отрезка.
# 1. Получили начальные значения: y(0)=2 и y'(0)=4.
# 2. Выбираем параметр стрельбы — неизвестную начальную вторую производную eta=y''(0).
# Когда зададим eta, будут известны все три начальных значения и можно решить задачу Коши.
def shooting_method(step, tolerance=1e-10, eta0=0.0, eta1=5.0, max_iterations=30):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Точность стрельбы должна быть положительной и конечной')
    history = []

    def shoot(eta):
        # 3. Для выбранного eta решаем задачу Коши методом Рунге–Кутты до x=1.
        # На вход подаём [2, 4, eta], на выходе получаем y, y' и y'' во всех узлах.
        x, state = runge_kutta_method(regular_rhs, A, B, step, [2.0, 4.0, eta])
        # 4. Считаем невязку: подставляем полученные y(1) и y'(1) в правое условие.
        # Переносим -4 влево, поэтому невязка равна y'(1)-2y(1)+4.
        # Она показывает, насколько мы не попали в правое условие при выбранном eta.
        residual = state[-1,1]-2*state[-1,0]+4
        history.append((eta, float(residual)))
        return x, state, float(residual)

    # Для метода секущих нужны две пробы. Здесь сначала берём eta=0, затем eta=5.
    # Для каждой пробы заново решаем задачу Коши и получаем свою невязку.
    x, values0, phi0 = shoot(eta0)
    if abs(phi0) <= tolerance:
        return x, values0, eta0, history
    x, values1, phi1 = shoot(eta1)
    for _ in range(max_iterations):
        # 6. Останавливаемся, когда модуль невязки не больше заданной точности.
        # Это значит, что подобрали начальные данные, при которых выполнено правое условие.
        if abs(phi1) <= tolerance:
            return x, values1, eta1, history
        if abs(phi1-phi0) < 1e-14:
            raise ValueError('Не удаётся уточнить параметр: невязки почти одинаковые')
        # 5. Уточняем параметр методом секущих.
        # Берём две пары «параметр — невязка» и проводим через них прямую.
        # Где эта прямая пересекает нулевую невязку, там берём новый пробный параметр.
        eta2 = eta1-phi1*(eta1-eta0)/(phi1-phi0)
        x, values2, phi2 = shoot(eta2)
        # С новым параметром снова выполняем шаги 3 и 4: решаем задачу Коши и считаем невязку.
        # Оставляем две последние пробы и повторяем, пока не выполнится условие остановки.
        # В нашей задаче получаем eta примерно 4. Искомое решение — столбец y последнего выстрела.
        eta0, phi0 = eta1, phi1
        eta1, phi1, values1 = eta2, phi2, values2
    raise ValueError('Стрельба не сошлась за допустимое число итераций')


# Метод прогонки: им решаем трёхдиагональную систему из метода конечных разностей.
# В каждой строке есть текущая неизвестная и её соседи, поэтому храним только три диагонали.
def tridiagonal_solve(lower, diagonal, upper, rhs):
    n = len(rhs)
    p, q = np.zeros(n), np.zeros(n)
    # 1. Прямой ход: из первой строки выражаем первое значение через второе.
    # Подставляем это выражение во вторую строку и выражаем второе значение через третье.
    # Так идём до последней строки; p и q хранят коэффициенты полученных выражений.
    for i in range(n):
        denominator = diagonal[i]+(lower[i]*p[i-1] if i else 0)
        if abs(denominator) < 1e-14:
            raise ValueError('Нулевой знаменатель прогонки')
        p[i] = -upper[i]/denominator
        q[i] = (rhs[i]-(lower[i]*q[i-1] if i else 0))/denominator
    solution = np.zeros(n)
    # 2. В последней строке следующего неизвестного уже нет: находим последнее значение.
    solution[-1] = q[-1]
    # 3. Обратный ход: подставляем последнее значение в предпоследнюю строку, находим предпоследнее.
    # Затем находим предыдущее и так возвращаемся к первому узлу.
    for i in range(n-2,-1,-1):
        solution[i] = p[i]*solution[i+1]+q[i]
    return solution


# Метод конечных разностей.
# Идея: значения функции во всех узлах считаем неизвестными.
# Производные заменяем выражениями через соседние значения и получаем систему уравнений для этих узлов.
def finite_difference_method(step):
    # 1. Строим сетку от 0 до 1. При шаге 0.1 получаем узлы 0; 0.1; ...; 1.
    # В каждом узле есть своё неизвестное значение y. Всего их 11, значит, нужно 11 уравнений.
    x = make_grid(A, B, step)
    if len(x) < 3:
        raise ValueError('Для разностной схемы нужны минимум два интервала')
    n = len(x)-1
    lower, diagonal, upper, right = (np.zeros(n+1) for _ in range(4))
    # 2. Первое уравнение получаем из левого условия y'(0)=4.
    # Производную заменяем разностью второго и первого значений, делённой на шаг.
    # Умножаем на шаг и получаем связь первых двух неизвестных.
    diagonal[0], upper[0], right[0] = -1.0, 1.0, 4*step
    for i in range(1,n):
        # 3. Для каждого внутреннего узла записываем исходное дифференциальное уравнение.
        # Первую производную заменяем разностью правого и левого соседей, делённой на два шага.
        # Для второй берём левое значение минус удвоенное текущее плюс правое и делим на квадрат шага.
        # Подставляем это в уравнение и умножаем на квадрат шага, чтобы убрать знаменатели.
        # Собираем коэффициенты при левом, текущем и правом значениях в lower, diagonal, upper.
        # Так получаем по одному уравнению на каждый внутренний узел; правая часть равна нулю.
        # На x исходное уравнение не делим, поэтому деления на ноль здесь тоже нет.
        lower[i] = x[i]+(2*x[i]+1)*step/2
        diagonal[i] = -2*x[i]+2*step**2
        upper[i] = x[i]-(2*x[i]+1)*step/2
    # 4. Последнее уравнение получаем из правого условия y'(1)-2y(1)=-4.
    # Производную заменяем разностью последнего и предпоследнего значений, делённой на шаг.
    # Учитываем ещё -2y в последнем узле и тоже умножаем всё на шаг.
    lower[-1], diagonal[-1], right[-1] = -1.0, 1-2*step, -4*step
    # 5. Все уравнения вместе дают трёхдиагональную систему: в строке связаны только соседние узлы.
    # 6. Решаем её прогонкой и получаем сразу всю таблицу значений y от 0 до 1.
    # Внутри использовали разности второго порядка, а на концах — первого.
    # Поэтому для этой схемы в целом берём первый порядок и при оценке Рунге–Ромберга ставим p=1.
    y = tridiagonal_solve(lower, diagonal, upper, right)
    return x, y, (lower, diagonal, upper, right)


# Чёрная кривая — точное решение, синяя — стрельба, оранжевая — конечные разности.
# Слева сравниваем сами функции, справа — их абсолютные ошибки в узлах.
def draw_plots(x, shooting, differences, step):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    dense = np.linspace(A, B, 600)
    axes[0].plot(dense, exact_solution(dense), color='black', linewidth=2, label='Точное решение')
    axes[0].plot(x, shooting, 'o--', color='tab:blue', markersize=3, label='Стрельба (РК4)')
    axes[0].plot(x, differences, 's--', color='tab:orange', markersize=3, label='Конечные разности')
    # Стрельба на левом рисунке почти совпадает с точной кривой, но это не означает нулевую ошибку.
    # Правый график показывает небольшие различия на логарифмической шкале: ниже линия — меньше ошибка.
    # У разностного метода на этой сетке отклонение заметнее из-за первого порядка краевых формул.
    for name, values, color in [('Стрельба',shooting,'tab:blue'),('Конечные разности',differences,'tab:orange')]:
        axes[1].semilogy(x, np.maximum(abs(values-exact_solution(x)),1e-16), 'o-', color=color, markersize=3,label=name)
    axes[0].set(title=f'Краевая задача, h={step}',xlabel='x',ylabel='y')
    axes[1].set(title='Абсолютная ошибка в узлах (логарифмическая шкала)',xlabel='x',ylabel='|y − y точное|')
    for ax in axes:
        ax.grid(alpha=.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS/'lr4_2.png',dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step',type=float,default=.1,help='Шаг h (по умолчанию 0.1)')
    parser.add_argument('--tol',type=float,default=1e-10,help='Допуск невязки стрельбы')
    args=parser.parse_args()
    # Проверка обоих методов.
    # 1. Каждый метод запускаем с шагом 0.1 и заново с шагом 0.05.
    try:
        x, shooting, eta, history = shooting_method(args.step,args.tol)
        xf, shooting_fine, eta_fine, _ = shooting_method(args.step/2,args.tol)
        _, differences, system = finite_difference_method(args.step)
        _, differences_fine, _ = finite_difference_method(args.step/2)
    except ValueError as error:
        parser.error(str(error))
    lines=['4.2. Краевая задача, вариант 20.',"xy''-(2x+1)y'+2y=0; x в [0,1].",
           "y'(0)=4; y'(1)-2y(1)=-4. Точное решение: y=exp(2x)+2x+1.",
           f'h={args.step}; h/2={args.step/2}; точность невязки стрельбы={args.tol}.',
           "Особенность x=0 устранена в стрельбе: y(0)=2, подбираем eta=y''(0).",
           "Система стрельбы: y'=z, z'=w, w'=2w; каждую задачу Коши решаем РК4.",
           'Конечные разности: центральные внутри; односторонние первого порядка на краях.',
           '', 'Пристрелка на сетке h: eta, невязка правого условия']
    for parameter, residual in history:
        lines.append(f'{parameter:18.12f} {residual:18.10e}')
    lines += [f'Найдено eta={eta:.12f}; на мелкой сетке eta={eta_fine:.12f}.',
              '', '      x          Точное          Стрельба        Конечные разности']
    for xi, ys, yd in zip(x, shooting[:,0], differences):
        lines.append(f'{xi:8.4f} {exact_solution(xi):16.10f} {ys:16.10f} {yd:18.10f}')
    lines += ['', 'Погрешности: максимумы; RR оценивает мелкую сетку в общих узлах.',
              'Метод                 p     Истинная h       Истинная h/2      Оценка RR        Ошибка уточнения']
    # 2. Сравниваем два численных результата в одинаковых точках по Рунге–Ромбергу.
    # Сама оценка работает так же, как в первом задании, и не использует точное решение.
    # Для стрельбы с Рунге–Куттой берём p=4, для нашей схемы конечных разностей — p=1.
    # 3. Отдельно сравниваем полученные значения с известным точным решением — это истинная ошибка.
    rr_columns=[]
    for name,coarse,fine,order in [('Стрельба',shooting[:,0],shooting_fine[:,0],4),
                                  ('Конечные разности',differences,differences_fine,1)]:
        estimate,refined=runge_romberg(coarse,fine,order)
        rr_columns.append((estimate,refined))
        lines.append(f'{name:22} {order} {np.max(abs(coarse-exact_solution(x))):16.8e} '
                     f'{np.max(abs(fine-exact_solution(xf))):16.8e} {np.max(estimate):16.8e} '
                     f'{np.max(abs(refined-exact_solution(x))):16.8e}')
    # 4. Проверяем, что на концах выполнились краевые условия.
    # Невязка на концах и ошибка всего решения — разные проверки.
    # Даже если разностные краевые условия выполнены точно, сами разности приближают производные с ошибкой.
    lines += ['', f"Невязки стрельбы: слева y'(0)-4={shooting[0,1]-4:.3e}; справа={history[-1][1]:.3e}.",
              f'Невязки разностных краевых условий: слева={(differences[1]-differences[0])/args.step-4:.3e}; '
              f'справа={(differences[-1]-differences[-2])/args.step-2*differences[-1]+4:.3e}.']
    text='\n'.join(lines)+'\n'
    print(text,end='')
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/'lr4_2.txt').write_text(text,encoding='utf-8')
    with (RESULTS/'lr4_2.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream)
        writer.writerow(['x','y_exact','shooting_h','shooting_z_h','fd_h','shooting_h2_common','fd_h2_common',
                         'RR_shooting','refined_shooting','RR_fd','refined_fd'])
        for i,xi in enumerate(x):
            writer.writerow([xi,exact_solution(xi),shooting[i,0],shooting[i,1],differences[i],shooting_fine[2*i,0],
                             differences_fine[2*i],rr_columns[0][0][i],rr_columns[0][1][i],rr_columns[1][0][i],rr_columns[1][1][i]])
    with (RESULTS/'lr4_2_system.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream)
        writer.writerow(['i','x','lower','diagonal','upper','rhs'])
        for i,xi in enumerate(x):
            writer.writerow([i,xi]+[array[i] for array in system])
    draw_plots(x,shooting[:,0],differences,args.step)


if __name__ == '__main__':
    main()
