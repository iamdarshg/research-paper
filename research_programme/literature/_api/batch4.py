"""Batch 4: canonical method/data/physics anchors."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arx import fetch_ids, fetch_search, fetch_doi  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

IDS = [
    "1803.06992",   # TwoNN: minimal neighborhood information (Facco et al.)
    "1504.04909",   # MAP-Elites / Multi-dimensional archive of phenotypic elites
    "1803.10974",   # PointFlow
    "1612.00593",   # PointNet
    "1610.07584",   # 3D-GAN
    "1812.06216",   # ABC dataset
    "1901.05103",   # DeepSDF
    "1812.03828",   # Occupancy Networks
    "2003.04618",   # (control) ?
    "1406.2661",    # GAN
    "1706.03762",   # (control transformer, known)
    "2104.13478",   # (control) Geometric Deep Learning grid
    "2505.10311",   # Whitened Score Diffusion
    "2610.07206",   # Energy-conditioned noise schedule and whitening
    "2306.08183",   # ZeroForge
    "2609.01740",   # ZipTok3D
    "2512.23628",   # Memorization in 3D shape generation
    "2301.13188",   # Carlini extracting training data
    "2412.17646",   # rate of model collapse
    "2505.13947",   # probabilistic perspective on model collapse
    "2404.05090",   # Seddik statistical analysis of LM collapse
    "1806.05865",   # Gaier surrogate-assisted illumination
    "2102.12463",   # QD in VAE latent space
    "2007.05674",   # Illuminating Mario scenes in GAN latent space
    "2605.20303",   # AirfoilGen
    "2408.15898",   # Airfoil diffusion
    "2609.00812",   # Aerodynamic shape design space exploration deep LDM
    "2601.16228",   # Diffusion model driven airfoil design
    "2503.07056",   # CFG-DDPM aero optimisation
    "2611.33719",   # Understanding mode collapse under CFG
    "2310.17347",   # CADS condition annealed sampling
    "1903.10145",   # cyclical annealing
    "1901.05534",   # lagging inference networks
    "1912.10702",   # usual suspects
    "2607.05531",   # lambda-VAE
]

SEARCHES = {
    "K1_lid-driven_cavity_lbm3d": 'abs:"lid-driven cavity" AND abs:"lattice Boltzmann" AND abs:"three-dimensional"',
    "K2_lbm_re_validation": 'abs:"lattice Boltzmann" AND abs:"Reynolds" AND abs:"convergence" AND abs:"grid"',
    "K3_asm_vv": 'abs:"verification and validation" AND abs:"computational fluid dynamics"',
    "K4_reference_area": 'abs:"reference area" AND abs:"aerodynamic coefficients"',
    "K5_drag_coefficient_normalisation": 'abs:"drag coefficient" AND abs:"frontal area"',
    "K6_abc_dataset": 'ti:"ABC" AND abs:"CAD" AND abs:"dataset"',
    "K7_pointflow": 'ti:"PointFlow"',
    "K8_1nna": 'abs:"1-nearest-neighbor" AND abs:"generative" AND abs:"3D"',
    "K9_voxel_iou": 'abs:"intersection over union" AND abs:"voxel" AND abs:"generation"',
    "K10_d3q27_lbm": 'all:"D3Q27" AND all:"lattice Boltzmann"',
}

DOIS = [
    "10.1038/s41586-024-07566-y",   # Shumailov Nature
    "10.2514/1.J066320",            # Aerodynamic shape design space exploration deep LDM
    "10.2514/1.J066962",            # Diffusion model driven airfoil design
    "10.1109/ICCV48922.2021.00035", # (control) DeepCAD? unverified guess - will report if wrong
    "10.1145/566654.566612",        # (control) old CAD paper
    "10.1038/s41598-017-11873-y",   # TwoNN Scientific Reports
]


def main():
    rows = fetch_ids(IDS)
    with open(os.path.join(HERE, "ids_batch4.json"), "w", encoding="utf-8") as f:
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
    with open(os.path.join(HERE, "batch4.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    dois = fetch_doi(DOIS)
    with open(os.path.join(HERE, "doi_batch4.json"), "w", encoding="utf-8") as f:
        json.dump(dois, f, ensure_ascii=False, indent=1)
    print("DOIS", len(dois), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()