"""Explicit grid-frame contract for the civilian surface-reconstruction pilot."""
import numpy as np

def to_training_frame(grid, *, source_frame):
    if grid.ndim != 3 or len(set(grid.shape)) != 1:
        raise ValueError("Expected a cubic 3D surface grid")
    if source_frame == "emmi_z_up":
        return grid.copy()
    if source_frame == "aeroverse_g99_y_up":
        # Proper +90° rotation about X, centered on the grid.
        return grid.transpose(0,2,1)[:,::-1,:].copy()
    raise ValueError(f"No verified training-frame transform for {source_frame!r}")
