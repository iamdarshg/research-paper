import unittest
import numpy as np
from cfd_validation import coordinate_sha,score,summaries,mapped_bins,temporal_average,coefficient_outputs,coefficient_error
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
    def test_coefficient_outputs_and_ratio_denominator(self):
        self.assertAlmostEqual(coefficient_outputs(.5,.025)['CD_over_CL'],.05)
        for cl in [0.,1e-8,-.2]:
            self.assertIsNone(coefficient_outputs(cl,.02)['CD_over_CL'])
        cases=[{'case':1,'condition':{'speed_mps':190.},'values':coefficient_outputs(.5,.025)},
               {'case':2,'condition':{'speed_mps':190.},'values':coefficient_outputs(-.2,.03)}]
        row=mapped_bins(cases,'speed_mps',(175.,200.),('CL','CD','CD_over_CL'))['bins'][0]
        self.assertEqual(row['case_count'],2)
        self.assertEqual(row['metric_counts']['CD_over_CL'],1)
        self.assertAlmostEqual(row['metrics']['CD_over_CL'],.05)
    def test_coefficient_errors_keep_geometry_identity(self):
        known={'CL':.5,'CD':.025}
        pred={'CL':.4,'CD':.024}
        err=coefficient_error(known,pred,self.id,self.id)
        self.assertAlmostEqual(err['CD_over_CL'],.01)
        with self.assertRaises(ValueError):
            coefficient_error(known,pred,self.id,dict(self.id,geometry_sha256='generated'))
    def test_weighting_and_nonfinite(self):
        _,p,u=self.case
        self.assertAlmostEqual(summaries(p,u,np.array([1,1,4]))['mean_pressure_pa'],15.)
        with self.assertRaises(ValueError):summaries(p,u,np.zeros(3))
if __name__=='__main__':unittest.main()
