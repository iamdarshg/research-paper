import unittest
import numpy as np
from cfd_validation import coordinate_sha,score,summaries,mapped_bins,temporal_average
class ValidationTest(unittest.TestCase):
    def setUp(self):
        x=np.array([[0,0,0],[1,0,0],[2,0,0]],dtype=float)
        self.case=(x,np.array([12.,14.,16.]),np.ones((3,3)))
        self.id={'case':61,'geometry_sha256':'native','condition':{'speed_mps':180.,'altitude_m':None},'coordinate_sha256':coordinate_sha(x)}
    def test_identity_and_perturb(self):
        x,p,u=self.case
        self.assertEqual(score(self.case,self.case,self.id,self.id)['pressure_mae_pa'],0.)
        self.assertAlmostEqual(score(self.case,(x,p+5.,u+1.),self.id,self.id)['velocity_vector_mean_abs_error_mps'],3**.5)
    def test_reject_changed_geometry_or_point_order(self):
        with self.assertRaises(ValueError):
            score(self.case,self.case,self.id,dict(self.id,geometry_sha256='loft'))
        x,p,u=self.case
        with self.assertRaises(ValueError):
            score(self.case,(x[::-1],p,u),self.id,self.id)
    def test_speed_altitude_and_trace_are_separate(self):
        r={'case':61,'condition':self.id['condition'],'values':{'cd':.02}}
        self.assertEqual(mapped_bins([r],'speed_mps',(0.,180.,200.),('cd',))['bins'][1]['case_count'],1)
        self.assertEqual(mapped_bins([r],'altitude_m',(0.,1000.),('cd',))['unknown_case_ids'],[61])
        self.assertEqual(temporal_average(np.ones(8))['sample_std'],0.)
        with self.assertRaises(ValueError):temporal_average(np.ones(4))
    def test_weighting_and_nonfinite(self):
        _,p,u=self.case
        self.assertAlmostEqual(summaries(p,u,np.array([1,1,4]))['mean_pressure_pa'],15.)
        with self.assertRaises(ValueError):summaries(p,u,np.zeros(3))
if __name__=='__main__':unittest.main()
