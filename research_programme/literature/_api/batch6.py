"""Batch 6: close the last holes — rank-reduction VAE, latent-dim theory, CFD V&V."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arx import fetch_ids, fetch_search, fetch_doi  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

IDS = [
    "2509.08515",   # Variational Rank Reduction Autoencoders for Generative Thermal Design
    "2608.10599",   # beta-VAEs as Effective Theories: Tolerance-Dependent Dimension
    "2606.28854",   # Latent factor indeterminacy
    "1906.00446",   # VQ-VAE-2
    "1812.05676",   # probe towards understanding GAN and VAE models
    "2610.11257",   # residual spectral instabilities in representation learning
    "2207.10541",   # latent space geometry of push-forward generative models
    "2206.06014",   # hubness priors GAN latent sampling
    "2109.10217",   # shape inference and grammar induction
    "2502.05038",   # FlightForge procedural UAV
]

SEARCHES = {
    "N1_rank_reduction_vae": 'abs:"rank" AND abs:"reduction" AND abs:"autoencoder"',
    "N2_low_rank_latent_gen": 'abs:"low-rank" AND abs:"latent" AND abs:"generative design"',
    "N3_variance_collapse_latent": 'abs:"variance collapse" AND abs:"latent"',
    "N4_engineering_design_metrics": 'abs:"generative models" AND abs:"engineering design" AND abs:"metrics"',
    "N5_design_novelty_metric": 'abs:"novelty" AND abs:"generative design" AND abs:"metric"',
    "N6_voxel_iou_generative_3d": 'abs:"IoU" AND abs:"3D generation" AND abs:"evaluation"',
    "N7_d3q27_validation": 'abs:"D3Q27" AND abs:"validation"',
    "N8_lbm_aero_coefficients": 'abs:"lattice Boltzmann" AND abs:"drag coefficient" AND abs:"airfoil"',
    "N9_asme_vv20": 'abs:"ASME" AND abs:"V&V" AND abs:"CFD"',
    "N10_uncertainty_aware_acquisition": 'abs:"uncertainty-aware" AND abs:"acquisition" AND abs:"design"',
}

DOIS = [
    "10.52202/075280-1928",        # AircraftVerse NeurIPS 2023
    "10.1109/iccv48922.2021.00670",  # DeepCAD
    "10.1016/j.cad.2023.103609",   # Beyond Statistical Similarity
]


def main():
    rows = fetch_ids(IDS)
    with open(os.path.join(HERE, "ids_batch6.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("IDS", len(rows), flush=True)

    out = {}
    for k, q in SEARCHES.items():
        try:
            out[k] = {"query": q, "rows": fetch_search(q, 15)}
        except Exception as e:  # noqa: BLE001
            out[k] = {"query": q, "rows": [{"ERROR": str(e)}]}
        print(k, len(out[k]["rows"]), flush=True)
        time.sleep(3.2)
    with open(os.path.join(HERE, "batch6.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    d = fetch_doi(DOIS)
    with open(os.path.join(HERE, "doi_batch6.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    print("DOIS", len(d), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()