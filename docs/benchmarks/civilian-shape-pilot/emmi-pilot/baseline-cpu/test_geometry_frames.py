import unittest
import numpy as np
from geometry_frames import to_training_frame

class FrameTest(unittest.TestCase):
    def test_axis_orientation_and_counts(self):
        v=np.zeros((9,9,9),dtype=np.int8)
        v[4,6,4]=1;v[4,4,6]=2;v[6,4,4]=3
        got=to_training_frame(v,source_frame="aeroverse_g99_y_up")
        self.assertEqual((got[4,4,6],got[4,2,4],got[6,4,4]),(1,2,3))
        self.assertEqual(np.count_nonzero(got),3)
        self.assertEqual(np.linalg.det([[1,0,0],[0,0,-1],[0,1,0]]),1)
    def test_four_rotations(self):
        v=np.arange(27).reshape(3,3,3);g=v
        for _ in range(4):g=to_training_frame(g,source_frame="aeroverse_g99_y_up")
        np.testing.assert_array_equal(v,g)
    def test_explicit_passthrough(self):
        v=np.arange(27).reshape(3,3,3)
        np.testing.assert_array_equal(v,to_training_frame(v,source_frame="emmi_z_up"))
    def test_unknown_invalid(self):
        for v,frame in [(np.zeros((3,3,3)),"guess"),(np.zeros((3,3)),"emmi_z_up")]:
            with self.assertRaises(ValueError):to_training_frame(v,source_frame=frame)

if __name__=='__main__':unittest.main()
