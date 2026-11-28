"""Batch 5: final gap closure — metrics provenance, DeepCAD DOI, truncation queries."""
import json
import os
import sys
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arx import fetch_ids, fetch_search, get  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

IDS = [
    "1906.12320",   # PointFlow (1-NNA / COV / MMD / JSD provenance)
    "1707.02392",   # Achlioptas point clouds
    "2312.07231",   # fast training DiT point clouds
    "1503.03337",   # 14/18-velocity MRT LBM 3D
    "2006.10487",   # NACA0012 low-Re hybrid LBM
    "2411.02058",   # participation ratio / ID manifold learning
    "2604.20276",   # rethinking ID estimation in neural representations
    "2606.19268",   # Patnaik-Pearson ID
    "2510.01621",   # posterior collapse phase transition
    "2605.22691",   # latent spectroscopy
    "2402.04412",   # VampPrior mixture model
    "2412.01373",   # hierarchical VAE diffusion VampPrior
    "1809.05284",   # implicit optimal priors
    "1905.13452",   # learning the prior of VAE
    "2311.07693",   # matching aggregate posteriors
    "1810.01118",   # Sinkhorn autoencoders
    "2211.00321",   # density gap regularization
    "2306.02565",   # coupled VAE
]

SEARCHES = {
    "M1_truncated_latent": 'abs:"truncated latent"',
    "M2_latent_trunc": 'abs:"latent" AND abs:"truncation" AND abs:"generative"',
    "M3_spectral_vae": 'abs:"spectral" AND abs:"VAE" AND abs:"latent" AND abs:"dimension"',
    "M4_mode_collapse_vae": 'abs:"mode collapse" AND abs:"variational autoencoder"',
    "M5_latent_dims_generation": 'abs:"latent dimension" AND abs:"generation quality"',
    "M6_3d_latent_collapse": 'abs:"latent" AND abs:"collapse" AND abs:"3D shape"',
    "M7_shape_grammar": 'abs:"shape grammar"',
    "M8_procedural_grammar_uav": 'abs:"procedural" AND abs:"UAV"',
    "M9_rotorcraft_gen": 'abs:"rotor" AND abs:"generative design"',
    "M10_voxel_occupancy_gen": 'abs:"occupancy" AND abs:"voxel" AND abs:"generative" AND abs:"dataset"',
    "M11_beta_vae_pca_link": 'abs:"beta-VAE" AND abs:"principal component"',
    "M12_latent_whitening_3d": 'abs:"whiten" AND abs:"3D shape"',
    "M13_pca_latent_3d_gen": 'abs:"PCA" AND abs:"latent" AND abs:"3D shape generation"',
    "M14_intrinsic_dim_generative": 'abs:"intrinsic dimension" AND abs:"generative model" AND abs:"collapse"',
}

CROSSREF_TITLES = [
    "DeepCAD: A Deep Generative Network for Computer-Aided Design Models",
    "MeshDiffusion: Score-based Generative 3D Mesh Modeling",
    "AircraftVerse: A Large-Scale Multimodal Dataset of Aerial Vehicle Designs",
]


def crossref_title(t, rows=2):
    url = ("https://api.crossref.org/works?query.bibliographic=%s&rows=%d"
           % (urllib.parse.quote(t), rows))
    j = json.loads(get(url))
    out = []
    for m in j["message"]["items"]:
        out.append({
            "doi": m.get("DOI"),
            "title": (m.get("title") or [""])[0],
            "container": (m.get("container-title") or [""])[0],
            "year": (m.get("issued", {}).get("date-parts") or [[None]])[0][0],
            "page": m.get("page", ""),
            "authors": [(a.get("family", "") + ", " + a.get("given", "")).strip(", ")
                        for a in m.get("author", [])][:6],
        })
    return out


def main():
    rows = fetch_ids(IDS)
    with open(os.path.join(HERE, "ids_batch5.json"), "w", encoding="utf-8") as f:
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
    with open(os.path.join(HERE, "batch5.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    cr = {}
    for t in CROSSREF_TITLES:
        try:
            cr[t] = crossref_title(t)
        except Exception as e:  # noqa: BLE001
            cr[t] = [{"ERROR": str(e)}]
        time.sleep(1.5)
    with open(os.path.join(HERE, "crossref_titles.json"), "w", encoding="utf-8") as f:
        json.dump(cr, f, ensure_ascii=False, indent=1)
    print("DONE")


if __name__ == "__main__":
    main()