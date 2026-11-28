"""Batch 2: authoritative ID lookups for canonical papers + gap-filling searches."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arx import fetch_ids, fetch_search  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

IDS = [
    # --- VAE / posterior collapse / prior mismatch ---
    "1312.6114", "1511.06349", "1711.00464", "1903.05789", "1705.07120",
    "1804.03599", "1911.02469", "2301.00537", "2510.01621", "2311.07693",
    "2610.27322", "1511.05644", "1809.05284",
    # --- diffusion fundamentals ---
    "2006.11239", "2011.13456", "2112.10752", "2202.02763", "1809.11096",
    "2207.12598", "2305.08891",
    # --- latent geometry / manifold ---
    "1711.08014", "1710.11379", "1310.0425", "2004.09984",
    # --- intrinsic dimension ---
    "1703.00585", "2210.02885", "2604.20276", "2606.19268",
    # --- 3D shape generation ---
    "1512.03012", "1604.00449", "1810.03272", "1707.02392",
    "2105.09492", "2207.04632", "2303.08133", "2312.11417",
    "2210.06978", "2301.11445", "2402.17678", "2212.04493",
    "2211.13757", "2212.03293", "2408.14732", "2307.01831",
    # --- CAD / text-to-CAD ---
    "2409.17106", "2405.12917",
    # --- aircraft / UAV ---
    "2306.05562", "2504.08981",
    # --- latent spectral / diffusability ---
    "2512.05394", "2606.03578", "2605.07915", "2603.21085", "2611.13955",
    "2611.12852", "2602.08620",
    # --- model collapse ---
    "2305.17493", "2404.01413", "2311.12202", "2410.12954",
]

SEARCHES = {
    "G1_pca_latent_compress": 'abs:"PCA" AND abs:"latent space" AND abs:"diffusion model"',
    "G2_truncation_trick": 'abs:"truncation trick"',
    "G3_voxel_iou": 'abs:"voxel" AND abs:"IoU" AND abs:"generative"',
    "G4_shape_id": 'abs:"intrinsic dimension" AND abs:"3D shape"',
    "G5_d3q27": 'abs:"D3Q27"',
    "G6_lbm_validation": 'abs:"lattice Boltzmann" AND abs:"validation" AND abs:"three-dimensional"',
    "G7_multirotor_gen": 'abs:"multirotor" AND abs:"design"',
    "G8_grammar_shape": 'abs:"shape grammar" AND abs:"generative"',
    "G9_procedural_vs_learned": 'abs:"procedural" AND abs:"generative model" AND abs:"comparison"',
    "G10_manifold_hypothesis": 'ti:"manifold hypothesis"',
    "G11_diversity_metrics": 'abs:"generative model" AND abs:"precision" AND abs:"recall" AND abs:"density" AND abs:"coverage"',
    "G12_2d_ldm_design": 'abs:"latent diffusion" AND abs:"engineering design"',
    "G13_airfoil_vae": 'abs:"airfoil" AND abs:"variational autoencoder"',
    "G14_topology_opt_gen": 'abs:"topology optimization" AND abs:"generative" AND abs:"diffusion"',
    "G15_effective_rank_collapse": 'abs:"effective rank" AND abs:"collapse"',
}


def main():
    rows = fetch_ids(IDS)
    got = {r["arxiv_id"].split("v")[0]: r for r in rows}
    missing = [i for i in IDS if i not in got]
    with open(os.path.join(HERE, "ids_canonical.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("IDS got", len(rows), "missing", missing, flush=True)

    out = {}
    for k, q in SEARCHES.items():
        try:
            out[k] = {"query": q, "rows": fetch_search(q, 20)}
        except Exception as e:  # noqa: BLE001
            out[k] = {"query": q, "rows": [{"ERROR": str(e)}]}
        print(k, len(out[k]["rows"]), flush=True)
        time.sleep(3.2)
    with open(os.path.join(HERE, "batch2.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("DONE")


if __name__ == "__main__":
    main()