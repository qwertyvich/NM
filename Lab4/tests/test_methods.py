"""Проверки условий задачи, точности методов и согласованности разностной схемы."""
from pathlib import Path
import math
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import lr4_1 as ivp
import lr4_1_corrected as corrected
import lr4_2 as bvp


class NumericalMethodsTests(unittest.TestCase):
    def test_grid_and_invalid_step(self):
        x=ivp.make_grid(2,3,.1)
        self.assertEqual(len(x),11)
        self.assertEqual(x[0],2)
        self.assertEqual(x[-1],3)
        for step in [0,-.1,.3,float('nan')]:
            with self.assertRaises(ValueError):ivp.make_grid(2,3,step)
        with self.assertRaises(ValueError):ivp.adams_method(ivp.rhs,2,3,.5,[1,2])

    def test_reference_solutions_and_initial_conditions(self):
        r=math.sqrt(2)
        self.assertAlmostEqual(ivp.Y0,r,places=13)
        self.assertAlmostEqual(corrected.Y0,2*r,places=13)
        self.assertAlmostEqual(ivp.Z0,1.5*r,places=13)
        self.assertAlmostEqual(corrected.Z0,1.5*r,places=13)
        # В исходной версии несовпадение намеренно сохранено, в исправленной его нет.
        self.assertAlmostEqual(float(ivp.exact_solution(2))-ivp.Y0,r,places=13)
        self.assertAlmostEqual(float(corrected.exact_solution(2)),corrected.Y0,places=13)
        x=np.array([2.,2.3,2.7,3.])
        table_y=x**1.5
        np.testing.assert_allclose(x*(x-1)*(.75/np.sqrt(x))+.5*(1.5*np.sqrt(x))-.75*table_y,0,atol=1e-14)

    def test_as_given_discrepancy_persists(self):
        for h in [.1,.05]:
            x,v=ivp.runge_kutta_method(ivp.rhs,2,3,h,[ivp.Y0,ivp.Z0])
            self.assertAlmostEqual(v[0,0],math.sqrt(2),places=13)
            self.assertGreater(np.max(abs(v[:,0]-ivp.exact_solution(x))),1.5)
            # Собственно численное решение проверяем по согласованной аналитической формуле.
            reference=math.sqrt(2)*(2*x+1)*np.sqrt(x-1)-2*x**1.5
            self.assertLess(np.max(abs(v[:,0]-reference)),1e-6)

    def test_integrators_constant_system(self):
        func=lambda x,v:np.array([2.,-3.])
        for method in [ivp.euler_method,ivp.runge_kutta_method,ivp.adams_method]:
            x,v=method(func,0,1,.1,[1.,4.])
            np.testing.assert_allclose(v[:,0],1+2*x,atol=2e-14)
            np.testing.assert_allclose(v[:,1],4-3*x,atol=2e-14)

    def test_ivp_convergence(self):
        for module in [ivp,corrected]:
            initial=[module.Y0,module.Z0]
            for method,minimum,maximum in [(module.euler_method,1.7,2.3),(module.runge_kutta_method,12,20),(module.adams_method,10,20)]:
                errors=[]
                for step in [.025,.0125]:
                    x,v=method(module.rhs,2,3,step,initial)
                    reference=(math.sqrt(2)*(2*x+1)*np.sqrt(x-1)-2*x**1.5) if module is ivp else x**1.5
                    errors.append(np.max(abs(v[:,0]-reference)))
                ratio=errors[0]/errors[1]
                self.assertGreater(ratio,minimum)
                self.assertLess(ratio,maximum)

    def test_runge_romberg_alignment_and_cancellation(self):
        xc=np.linspace(0,1,11);xf=np.linspace(0,1,21)
        for p in [1,4]:
            estimate,refined=ivp.runge_romberg(xc**2+3*.1**p,xf**2+3*.05**p,p)
            np.testing.assert_allclose(refined,xc**2,atol=3e-16)
            np.testing.assert_allclose(estimate,3*.05**p,atol=3e-16)
        with self.assertRaises(ValueError):ivp.runge_romberg([1,2],[1,2,3,4],2)

    def test_shooting_without_exact_solution(self):
        with patch.object(bvp,'exact_solution',side_effect=AssertionError('Точное решение нельзя использовать в стрельбе')):
            x,v,eta,history=bvp.shooting_method(.1)
        self.assertAlmostEqual(eta,4,places=11)
        self.assertLess(abs(history[-1][1]),1e-10)
        self.assertEqual(v[0,0],2.)
        self.assertEqual(v[0,1],4.)
        original_residual=x*v[:,2]-(2*x+1)*v[:,1]+2*v[:,0]
        self.assertLess(np.max(abs(original_residual)),1e-3)

    def test_finite_differences_matrix_and_boundaries(self):
        x,y,(lo,d,up,rhs)=bvp.finite_difference_method(.1)
        matrix=np.diag(d)+np.diag(lo[1:],-1)+np.diag(up[:-1],1)
        np.testing.assert_allclose(matrix@y,rhs,atol=1e-14)
        np.testing.assert_allclose(y,np.linalg.solve(matrix,rhs),atol=1e-12)
        self.assertAlmostEqual((y[1]-y[0])/.1,4,places=12)
        self.assertAlmostEqual((y[-1]-y[-2])/.1-2*y[-1],-4,places=12)

    def test_boundary_problem_convergence(self):
        shooting_errors=[];fd_errors=[]
        for step in [.1,.05]:
            x,v,eta,history=bvp.shooting_method(step)
            _,y,_=bvp.finite_difference_method(step)
            shooting_errors.append(np.max(abs(v[:,0]-bvp.exact_solution(x))))
            fd_errors.append(np.max(abs(y-bvp.exact_solution(x))))
        self.assertGreater(shooting_errors[0]/shooting_errors[1],12)
        self.assertGreater(fd_errors[0]/fd_errors[1],1.8)
        self.assertLess(fd_errors[0]/fd_errors[1],2.4)


if __name__=='__main__':
    unittest.main(verbosity=2)
