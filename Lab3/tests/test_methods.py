"""Проверки определяющих свойств численных методов. SciPy не требуется."""
import sys
import unittest
from pathlib import Path
import numpy as np
from numpy.polynomial import polynomial as poly

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import lr3_1 as interpolation
import lr3_2 as spline
import lr3_3 as mnk
import lr3_4 as differentiation
import lr3_5 as integration


class MethodsTests(unittest.TestCase):
    def test_interpolation_nodes_and_forms(self):
        for nodes in interpolation.NODE_SETS.values():
            x=np.array(nodes)
            y=np.array([interpolation.f(t) for t in x])
            a=interpolation.lagrange_polynomial(x,y)
            b=interpolation.newton_polynomial(x,y)
            np.testing.assert_allclose(poly.polyval(x,a),y,atol=1e-12,rtol=0)
            np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)
            expected=np.linalg.solve(np.vander(x,increasing=True),y)
            np.testing.assert_allclose(a,expected,atol=1e-12,rtol=0)

    def test_spline_interpolation_smoothness_and_boundaries(self):
        x,y=spline.X,spline.Y
        coefficients=spline.build_spline(x,y)
        for xi,yi in zip(x,y):
            self.assertAlmostEqual(spline.spline_value(x,coefficients,xi),yi,places=12)
        self.assertAlmostEqual(2*coefficients[0,2],0,places=12)
        h=x[-1]-x[-2]
        self.assertAlmostEqual(2*coefficients[-1,2]+6*coefficients[-1,3]*h,0,places=12)
        for i in range(len(x)-2):
            a,b,c,d=coefficients[i]
            h=x[i+1]-x[i]
            self.assertAlmostEqual(b+2*c*h+3*d*h*h,coefficients[i+1,1],places=12)
            self.assertAlmostEqual(2*c+6*d*h,2*coefficients[i+1,2],places=12)
        self.assertAlmostEqual(spline.spline_value(x,coefficients,0.1),1.5694391534391534,places=12)

    def test_mnk_orthogonality_and_reference_solution(self):
        errors=[]
        for degree in (1,2):
            a,normal,rhs=mnk.least_squares(mnk.X,mnk.Y,degree)
            design=np.vander(mnk.X,degree+1,increasing=True)
            reference=np.linalg.lstsq(design,mnk.Y,rcond=None)[0]
            np.testing.assert_allclose(a,reference,atol=1e-12,rtol=0)
            np.testing.assert_allclose(design.T@(design@a-mnk.Y),0,atol=1e-12)
            errors.append(mnk.sum_squared_errors(mnk.X,mnk.Y,a))
        self.assertLess(errors[1],errors[0])

    def test_lu_with_multiple_row_swaps(self):
        matrix=np.array([[0.,1.,2.],[1.,0.,1.],[3.,4.,1.]])
        rhs=np.array([1.,2.,3.])
        original=rhs.copy()
        np.testing.assert_allclose(mnk.lu_solve(matrix,rhs),np.linalg.solve(matrix,rhs),atol=1e-12)
        np.testing.assert_array_equal(rhs,original)

    def test_derivatives_quadratic_exactness_and_variant(self):
        x=np.array([-1.,0.,1.,2.,3.])
        y=3*x*x-2*x+5
        for point in [-1.,0.3,1.,3.]:
            first,second,_=differentiation.derivatives(x,y,point)
            self.assertAlmostEqual(first,6*point-2,places=12)
            self.assertAlmostEqual(second,6,places=12)
        first,second,_=differentiation.derivatives(differentiation.X,differentiation.Y,1.)
        self.assertAlmostEqual(first,.4464,places=12)
        self.assertAlmostEqual(second,.4636,places=12)

    def test_quadrature_exactness_and_step_validation(self):
        for h in [1.,.5]:
            self.assertAlmostEqual(integration.midpoint_method(lambda x:2*x+1,1,5,h),28,places=12)
            self.assertAlmostEqual(integration.trapezoid_method(lambda x:2*x+1,1,5,h),28,places=12)
            self.assertAlmostEqual(integration.simpson_method(lambda x:x**3,1,5,h),156,places=12)
        with self.assertRaises(ValueError):
            integration.simpson_method(lambda x:x,0,3,1)
        with self.assertRaises(ValueError):
            integration.interval_count(0,1,.3)

    def test_runge_romberg_order_and_refinement(self):
        exact=integration.primitive(5)-integration.primitive(1)
        self.assertAlmostEqual(exact,.5312191613497429,places=12)
        for method,order in [(integration.midpoint_method,2),(integration.trapezoid_method,2),(integration.simpson_method,4)]:
            coarse=method(integration.f,1,5,1)
            fine=method(integration.f,1,5,.5)
            error,refined=integration.runge_romberg(coarse,fine,2,order)
            self.assertGreaterEqual(error,0)
            self.assertLess(abs(refined-exact),abs(fine-exact))


if __name__=='__main__':
    unittest.main(verbosity=2)
