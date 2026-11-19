"""3.4. Производные квадратичного интерполяционного многочлена, вариант 20."""
import numpy as np

X = np.array([-1.0, 0.0, 1.0, 2.0, 3.0])
Y = np.array([1.3562, 1.5708, 1.7854, 2.4636, 3.3218])
X_STAR = 1.0


def derivatives(x, y, point):
    """Три соседних узла. В узле выбирается центральная тройка, если возможно."""
    x,y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x)<3 or len(x)!=len(y) or np.any(np.diff(x)<=0):
        raise ValueError('Нужны минимум три строго возрастающих узла')
    if not x[0] <= point <= x[-1]:
        raise ValueError('Точка находится вне таблицы')
    center = int(np.argmin(abs(x-point)))
    start = min(max(center-1,0),len(x)-3)
    x0,x1,x2 = x[start:start+3]
    y0,y1,y2 = y[start:start+3]
    first_difference = (y1-y0)/(x1-x0)
    second_difference = ((y2-y1)/(x2-x1)-first_difference)/(x2-x0)
    first = first_difference+second_difference*(2*point-x0-x1)
    second = 2*second_difference
    return float(first),float(second),start


def main():
    print('3.4. Вариант 20. X* = 1.0')
    first,second,start = derivatives(X,Y,X_STAR)
    print('Узлы квадратичной интерполяции:',X[start:start+3].tolist())
    print('Значения в этих узлах:',Y[start:start+3].tolist())
    print(f"f'({X_STAR}) ≈ {first:.12f}")
    print(f"f''({X_STAR}) ≈ {second:.12f}")


if __name__ == '__main__':
    main()
