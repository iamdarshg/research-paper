"""Resolution-aware access to the leakage-free family split.

The split is a FUNCTION of resolution: `stage_a.family_split` pools each shape to a 12^3
signature and clusters on that, so 32^3 gives 743 families (1482 train / 831 val) and 48^3
gives 852 (1966 / 347). Writing or reading the unqualified names
`data/split_train.npy` / `data/split_val.npy` from a non-32 run therefore silently pairs a
model with a split computed for a different grid.

`load_split` prefers `split_<which>_<res>.npy` and falls back to the legacy unqualified name,
which preserves the pre-existing 32^3 artefacts bit-for-bit while making every other
resolution safe. All six modules that read a split go through this function so the rule
lives in one place.
"""
import os

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def split_path(which: str, res: int) -> str:
    """Return the path `load_split` will read, without loading it.

    Exposed separately so a caller can log or assert which file was used.
    """
    if which not in ("train", "val"):
        raise ValueError(f"which must be 'train' or 'val', got {which!r}")
    scoped = os.path.join(DATA, f"split_{which}_{int(res)}.npy")
    if os.path.exists(scoped):
        return scoped
    legacy = os.path.join(DATA, f"split_{which}.npy")
    if int(res) != 32 and not os.path.exists(scoped):
        # A non-32 run must never fall back to the legacy file: that file belongs to 32^3 and
        # using it would pair the model with the wrong split without any error.
        raise FileNotFoundError(
            f"no split for res={res}: expected {scoped}. The legacy {legacy} belongs to a "
            f"32^3 split and would silently mispair the model if reused."
        )
    return legacy


def load_split(which: str, res: int = 32) -> np.ndarray:
    """Load the train or val index array for `res`."""
    return np.load(split_path(which, res))
