"""Batch 3: corrected IDs for key methodological citations + novelty-threat papers."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arx import fetch_ids, fetch_search  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

IDS = [
    "2410.08727",   # Losing dimensions: geometric memorization
    "2605.22691",   # Latent Spectroscopy: posterior collapse as a feature
    "2212.12611",   # diffusion model secretly knows dimension of data manifold
    "2404.02954",   # Deep generative models through manifold hypothesis survey
    "2605.30153",   # diffusion statistically optimal low-dim multi-modal
    "2603.20645",   # diffusion for manifold data
    "2410.09046",   # linear convergence under manifold hypothesis
    "2509.26560",   # estimating dimensionality of neural representations
    "1002.2050",    # ID estimation by PCA (participation ratio)
    "2206.14882",   # LIDL
    "2109.02596",   # scikit-dimension
    "2606.26408",   # intrinsic geometry of diffusion models
    "2311.09952",   # score-based models learn manifold-like structures
    "2406.08070",   # CFG++ manifold constrained
    "2610.35963",   # Condition-enhanced GAN commercial aircraft
    "2605.20763",   # ShapeBench
    "2512.12867",   # OptiWing3D
    "2602.02735",   # TabPFN parametric engineering design
    "2512.19469",   # GLUE system-level design
    "2606.08957",   # diffusion over superquadrics
    "2405.00998",   # part-aware latent 3D diffusion neural voxel fields
    "2104.03670",   # point-voxel diffusion
    "2401.15563",   # BrepGen
    "2504.14257",   # HoLa B-rep
    "2604.02847",   # HiDiGen
    "2511.14870",   # BR-DF
    "2305.04461",   # LAS-Diffusion
    "2101.02744",   # Deep generative 3D airfoil parameterization
    "2502.10712",   # FuncGenFoil
    "2507.23443",   # adjoint + manifold constraint diffusion
    "2604.11263",   # signal-aware conditional diffusion transonic wing
    "2605.19565",   # HiLiftAeroML
    "2606.03578",   # VIV latent diffusability (dup, ok)
    "2407.06365",   # (control: unrelated, to confirm filter works)
]

SEARCHES = {
    "H1_twonn": 'ti:"minimal neighborhood information"',
    "H2_levina_bickel": 'ti:"Maximum Likelihood Estimation of Intrinsic Dimension"',
    "H3_participation_ratio_dim": 'abs:"participation ratio" AND abs:"intrinsic dimension"',
    "H4_latent_truncation_3d": 'abs:"latent" AND abs:"truncat" AND abs:"3D" AND abs:"generation"',
    "H5_shape_collapse": 'abs:"mode collapse" AND abs:"3D shape"',
    "H6_voxel_modes": 'abs:"voxel" AND abs:"generative" AND abs:"diversity"',
    "H7_ldm_3d_engineering": 'abs:"latent diffusion" AND abs:"3D" AND abs:"engineering"',
    "H8_whitening_diffusion": 'abs:"whiten" AND abs:"diffusion model"',
    "H9_latent_normalization": 'abs:"latent" AND abs:"normalization" AND abs:"diffusion" AND abs:"variance"',
    "H10_lidar_cad_dataset": 'abs:"CAD" AND abs:"dataset" AND abs:"generative" AND abs:"parametric"',
}


def main():
    rows = fetch_ids(IDS)
    with open(os.path.join(HERE, "ids_batch3.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("IDS", len(rows), flush=True)

    out = {}
    for k, q in SEARCHES.items():
        try:
            out[k] = {"query": q, "rows": fetch_search(q, 20)}
        except Exception as e:  # noqa: BLE001
            out[k] = {"query": q, "rows": [{"ERROR": str(e)}]}
        print(k, len(out[k]["rows"]), flush=True)
        time.sleep(3.2)
    with open(os.path.join(HERE, "batch3.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("DONE")


if __name__ == "__main__":
    main()