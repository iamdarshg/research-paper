import unittest
import numpy as np
from section_loft import loft,errors
class LoftTest(unittest.TestCase):
    def test_linear_input_recovers_hidden_contours(self):
        t=np.linspace(0,np.pi*2,64,endpoint=False)
        def reference(s):return np.column_stack(((1+s)*np.cos(t),np.full_like(t,s),np.sin(t)*.2))
        stations=np.array([0.,.5,1.])
        hidden=np.array([.25,.75])
        for m in ('linear','cubic'):
            p=loft(stations,np.array([reference(s) for s in stations]),hidden,m)
            for v,s in zip(p,hidden):
                self.assertLess(errors(v,reference(s),1)['p95_fraction_of_input_span'],1e-12)
if __name__=='__main__':unittest.main()
