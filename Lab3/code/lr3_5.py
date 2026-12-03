"""3.5. Квадратурные формулы и Рунге–Ромберг, вариант 20."""
import math


#общая идея заменяем площадь под графиком на сумму площадей простых фигур
# метод средних прямоугольников, трапеций и формула Симпсона
A,B = 1.0,5.0
H1,H2 = 1.0,0.5# шаги


def f(x):
    return math.sqrt(x)/(4+3*x)


def interval_count(a,b,h):
    if h<=0 or b<=a:
        raise ValueError('Требуются h>0 и b>a')
    n = round((b-a)/h)
    if n<1 or not math.isclose(a+n*h,b,rel_tol=1e-12,abs_tol=1e-12):
        raise ValueError('Шаг должен делить длину отрезка нацело')
    return n

# разбиваем отрезок на равныеу участки 
#на каждом участке находим середину
#вычисляем значение функции в середине и умножаем на ширину участка
# сумммираем все площади прямоугольников
def midpoint_method(func,a,b,h):# суммма интерпоционных многочленов 0 степени через середину отрезков
    n = interval_count(a,b,h)
    return h*sum(func(a+(i+0.5)*h) for i in range(n))
    #т.о. получаем приближение интеграла

# разбиваем отрезок на равные участки
#вычисляем значение функции в концах каждого отрезка
#соединяем эти точки прямой так получаем трапеции
# считаем плоащь и складываем 
def trapezoid_method(func,a,b,h):# суммма интерпоционных многочленов 1 степени через концы отрезков
    n = interval_count(a,b,h)
    return h*((func(a)+func(b))/2+sum(func(a+i*h) for i in range(1,n)))

#заменяем интеграл на сумму итерационных многочленов

#отеррзок инеграла разбиваем на 2N равных частей                        #Приближаем функцию параболой
#на каждом участке строим параболу через 3 точки
#площадь под параболой вычисляем и складываем 
def simpson_method(func,a,b,h):
    """Составная формула Симпсона. h — расстояние между соседними узлами."""
    n = interval_count(a,b,h)
    if n%2:
        raise ValueError('Для формулы Симпсона нужно чётное число интервалов')
    value = func(a)+func(b)
    value += 4*sum(func(a+i*h) for i in range(1,n,2))
    value += 2*sum(func(a+i*h) for i in range(2,n,2))
    return h*value/3

#Метод Рунге–Ромберга позвволяет получить более высокий порядок точности
#если имеется результат вычисления интеграла с шагом h и с шагом kh
def runge_romberg(coarse,fine,ratio,order):
    """Возвращает модуль поправки тонкой сетки и уточнённый интеграл."""
    if ratio<=1 or order<=0:
        raise ValueError('Требуются отношение шагов >1 и порядок >0')
    correction = (fine-coarse)/(ratio**order-1)
    return abs(correction),fine+correction
# из результата с меньшим шагом вычитаем результат с большим шагом и делим на
#разность степеней
#получаем поправку к результату с меньшим шагом

def primitive(x):
    return 2*math.sqrt(x)/3-4/(3*math.sqrt(3))*math.atan(math.sqrt(3*x)/2)


def main():
    print('3.5. Вариант 20. Интеграл sqrt(x)/(4+3*x) на [1,5]')
    print('Шаги h1=1.0 и h2=0.5. Для Симпсона h — шаг узлов, n=4 и n=8.')
    exact = primitive(B)-primitive(A)
    print(f'Контрольное значение по первообразной: {exact:.14f}')
    print('Метод               I(h1)             I(h2)             Оценка RR          Уточнение RR       Истинная ошибка I(h2)')
    for name,method,order in [('Прямоугольники',midpoint_method,2),('Трапеции',trapezoid_method,2),('Симпсон',simpson_method,4)]:
        coarse,fine = method(f,A,B,H1),method(f,A,B,H2)
        error,refined = runge_romberg(coarse,fine,H1/H2,order)
        print(f'{name:16} {coarse:.12f} {fine:.12f} {error:.12g} {refined:.12f} {abs(fine-exact):.12g}')


if __name__ == '__main__':
    main()
