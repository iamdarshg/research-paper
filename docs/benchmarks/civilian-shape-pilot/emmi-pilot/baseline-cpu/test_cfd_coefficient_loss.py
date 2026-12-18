import unittest
import torch
from cfd_coefficient_loss import add_cfd_coefficient_loss,positive_lift_drag_ratio
class TestCFDLoss(unittest.TestCase):
    def setUp(self):
        self.g=torch.tensor(.3,requires_grad=True)
        self.m={'publisher':'https://huggingface.co/datasets/mistralai/Emmi-Wing','case':123,
                'geometry_sha256':'0'*64,'publisher_split':'train','condition':{'speed_mps':190.,'altitude_m':None}}
        self.y=dict(self.m,archive_and_geometry_verified=True,source_archive_sha256='a'*64,CL=.3,CD=.08)
    def test_geometry_only_is_identical(self):
        self.assertIs(add_cfd_coefficient_loss(self.g)[0],self.g)
    def test_one_eligible_row_and_gradient(self):
        x=torch.tensor([[.5,.13],[.5,.13],[.5,.13],[.5,.13]],requires_grad=True)
        rows=[self.m,dict(self.m,geometry_sha256='1'*64),dict(self.m,publisher_split='test'),self.m]
        y=[self.y,self.y,dict(self.y,publisher_split='test'),None]
        t,stats=add_cfd_coefficient_loss(self.g,x,rows,y,weight=.25)
        self.assertEqual(stats['coefficient_rows'],1)
        t.backward()
        self.assertGreater(float(x.grad[0].abs().sum()),0)
        self.assertEqual(float(x.grad[1:].abs().sum()),0)
        self.assertEqual(float(self.g.grad),1)
    def test_mismatched_conditions_and_unknown_source_are_skipped(self):
        row=dict(self.m,condition={'speed_mps':193.})
        bad=dict(self.y,archive_and_geometry_verified=False)
        for m,y in [(row,self.y),(self.m,bad)]:
            self.assertIs(add_cfd_coefficient_loss(self.g,torch.tensor([[.2,.1]]),[m],[y],weight=1)[0],self.g)
    def test_ratio_reporting_only(self):
        out=positive_lift_drag_ratio(torch.tensor([[.5,.05],[0,.03],[-.4,.03]]))
        self.assertAlmostEqual(float(out[0]),.1)
        self.assertTrue(torch.isnan(out[1:]).all())
if __name__=='__main__':unittest.main()
