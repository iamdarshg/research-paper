"""Batch arXiv searches for the identifiability-gap programme.

One process, many queries, polite sleeps, everything into _api/batch1.json.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arx import fetch_search  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

QUERIES = {
    # --- A. spectral / whitening / truncation of latents (novelty-critical) ---
    "A1_trunc_latent": 'abs:"truncated" AND abs:"latent" AND abs:"diffusion" AND abs:"principal"',
    "A2_whiten_vae": 'abs:"whitening" AND abs:"variational autoencoder"',
    "A3_pca_latent_diff": 'abs:"principal component" AND abs:"latent diffusion"',
    "A4_eigspectrum_latent": 'abs:"eigenspectrum" AND abs:"latent" AND abs:"diffusion"',
    "A5_lowdim_manifold_diff": 'abs:"low-dimensional manifold" AND abs:"diffusion model"',
    "A6_offmanifold": 'abs:"off-manifold" AND abs:"diffusion"',
    "A7_latent_geometry": 'abs:"geometry of latent" AND abs:"diffusion"',
    "A8_riemannian_diff": 'abs:"Riemannian" AND abs:"diffusion" AND abs:"manifold"',
    "A9_latent_pca_truncation": 'all:"PCA" AND all:"latent" AND all:"diffusion" AND all:"truncation"',
    "A10_active_dims": 'abs:"active dimensions" AND abs:"latent"',
    # --- B. posterior collapse / prior mismatch ---
    "B1_postcoll": 'ti:"posterior collapse"',
    "B2_vamp": 'ti:"VampPrior" OR abs:"variational mixture of posteriors"',
    "B3_twostage_vae": 'ti:"two-stage" AND abs:"VAE"',
    "B4_betavae": 'ti:"beta-VAE" OR ti:"β-VAE"',
    "B5_aggregate_post": 'abs:"aggregate posterior"',
    "B6_holes_prior": 'abs:"holes in the prior" OR abs:"prior hole"',
    # --- C. intrinsic dimension ---
    "C1_twonn": 'ti:"TwoNN" OR abs:"TwoNN"',
    "C2_levina": 'ti:"Levina" AND ti:"Bickel"',
    "C3_partratio": 'abs:"participation ratio" AND abs:"dimensionality"',
    "C4_id_realdata": 'ti:"intrinsic dimension" AND abs:"estimation"',
    "C5_id_diffusion": 'abs:"intrinsic dimension" AND abs:"diffusion model"',
    "C6_id_representations": 'abs:"intrinsic dimension" AND abs:"neural representations"',
    # --- D. 3D / CAD generative ---
    "D1_diffsdf": 'ti:"Diffusion-SDF"',
    "D2_meshdiff": 'ti:"MeshDiffusion"',
    "D3_polydiff": 'ti:"PolyDiff"',
    "D4_deepcad": 'ti:"DeepCAD"',
    "D5_skexgen": 'ti:"SkexGen"',
    "D6_cadsignet": 'ti:"CAD-SIGNet"',
    "D7_lion": 'ti:"LION" AND abs:"latent"',
    "D8_vecset": 'ti:"3DShape2VecSet"',
    "D9_text2cad": 'abs:"text-to-CAD"',
    "D10_brep_gen": 'abs:"B-rep" AND abs:"generation" AND abs:"diffusion"',
    "D11_voxel_diff": 'abs:"voxel" AND abs:"diffusion" AND abs:"shape generation"',
    "D12_3d_eval": 'abs:"1-NNA" OR abs:"1-NN accuracy"',
    "D13_3d_eval2": 'abs:"coverage" AND abs:"MMD" AND abs:"3D" AND abs:"generation"',
    # --- E. aircraft / UAV ---
    "E1_aircraftverse": 'ti:"AircraftVerse"',
    "E2_uav_gen": 'abs:"UAV" AND abs:"generative" AND abs:"design"',
    "E3_aircraft_gen": 'abs:"aircraft" AND abs:"generative design"',
    "E4_aero_ml": 'abs:"aerodynamic shape optimization" AND abs:"generative"',
    "E5_nasa_crm": 'abs:"Common Research Model"',
    # --- F. collapse / QD ---
    "F1_shumailov": 'ti:"AI models collapse"',
    "F2_qd": 'ti:"quality-diversity" OR ti:"quality diversity"',
    "F3_mapelites": 'ti:"MAP-Elites"',
    "F4_multifid": 'abs:"multi-fidelity" AND abs:"optimization" AND abs:"aerodynamic"',
}


def main():
    out = {}
    for k, q in QUERIES.items():
        try:
            rows = fetch_search(q, 20)
        except Exception as e:  # noqa: BLE001
            rows = [{"ERROR": str(e)}]
        out[k] = {"query": q, "n": len(rows), "rows": rows}
        print(k, len(rows), flush=True)
        time.sleep(3.2)
    with open(os.path.join(HERE, "batch1.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("DONE")


if __name__ == "__main__":
    main()