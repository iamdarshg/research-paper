"""PROBE D: does the descriptor ablation really recompile the shipped `describe`,
and does its block assertion fire under perturbation of the source?

Three perturbations, each on a scratch copy of gd/descriptors.py (tracked file untouched):
  P1  whitespace/comment change inside the reduction block  -> must raise
  P2  semantic change that KEEPS the block byte-identical but breaks invariance
      (e.g. `describe` no longer reduces because the reduction is applied to a copy)
  P3  a rename of an unrelated descriptor line -> must NOT raise (ablation still honest)
Also verifies the committed artefact's headline "10 of 11 move".
"""
import json
import os
import shutil
import sys
import textwrap

import numpy as np

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")
GD = os.path.join(PROG, "gd")
sys.path.insert(0, PROG)

BLOCK = ("    # the largest 3D body defines the shape; ignore detached debris below\n"
         "    if n3 > 1:\n"
         "        sizes = np.bincount(lab3.ravel())[1:]\n"
         "        big = int(np.argmax(sizes)) + 1\n"
         "        v = (lab3 == big).astype(np.uint8)\n")


def build_from(src, label):
    """Mirror gd/desc_ablation.py::_build_noreduce against arbitrary source text."""
    from gd import descriptors as D
    if BLOCK not in src:
        return f"{label}: RuntimeError (block gone) -- assertion FIRES"
    out = src.replace(BLOCK, "    # [ABLATION] removed\n")
    ns = dict(D.__dict__)
    try:
        exec(compile(out, "<x>", "exec"), ns)
        return f"{label}: compiled OK, ablation proceeds"
    except Exception as e:  # noqa: BLE001
        return f"{label}: exec failed {type(e).__name__}: {e}"


src = open(os.path.join(GD, "descriptors.py"), encoding="utf-8").read()

p1 = src.replace("# the largest 3D body defines the shape; ignore detached debris below",
                 "# largest body only")
print(build_from(p1, "P1 comment edit inside block"))

p2 = src.replace("        v = (lab3 == big).astype(np.uint8)\n",
                 "        v = (lab3 == big).astype(np.uint8)\n        v = (v > 0).astype(np.uint8)  # noop-looking\n")
print(build_from(p2, "P2 extra line appended inside block (block no longer exact)"))

p3 = src.replace('d["aspect_xy"] = float(ext[0] / max(ext[1], 1))',
                 'd["aspect_xy"] = float(ext[1] / max(ext[0], 1))  # PERTURBED, unrelated line')
print(build_from(p3, "P3 unrelated semantic flip (aspect ratio inverted)"))

p4 = src.replace("    top = v.max(axis=2)",
                 "    v = (v > 0).astype(np.uint8)  # re-widen: reduction undone afterwards\n    top = v.max(axis=2)")
print(build_from(p4, "P4 reduction silently undone right after the block"))

# does P4 actually change behaviour?  run both on a fragmented shape
from gd.descriptors import describe  # noqa: E402
from gd.blindness import sever  # noqa: E402

X = np.asarray(np.load(os.path.join(DATA, "cache32.npy"), mmap_mode="r"))
if X.ndim == 5:
    X = X[:, 0]
va = np.load(os.path.join(DATA, "split_val.npy"))
x0 = (np.asarray(X[va[0]], dtype=np.uint8) > 0).astype(np.uint8)
x1 = sever(x0, 1)
from scipy import ndimage  # noqa: E402
lab, n = ndimage.label(x1, structure=np.ones((3, 3, 3)))
sizes = np.bincount(lab.ravel())[1:]
proj = (lab == (int(np.argmax(sizes)) + 1)).astype(np.uint8)
d_frag, d_proj = describe(x1), describe(proj)
print("\nfragmented ncomp=", n, " describe(frag)==describe(proj):",
      all(abs(d_frag[k] - d_proj[k]) < 1e-12 for k in d_frag))
if not all(abs(d_frag[k] - d_proj[k]) < 1e-12 for k in d_frag):
    for k in d_frag:
        if abs(d_frag[k] - d_proj[k]) >= 1e-12:
            print(f"   DIFFERS {k}: frag={d_frag[k]} proj={d_proj[k]}")

# P4 semantic: does the shipped invariance survive if the reduction is undone afterwards?
ns = dict(__import__("gd.descriptors", fromlist=["x"]).__dict__)
exec(compile(p4, "<p4>", "exec"), ns)
dp = ns["describe"]
d_frag4, d_proj4 = dp(x1), dp(proj)
same4 = all(abs(d_frag4[k] - d_proj4[k]) < 1e-12 for k in d_frag4)
print("under P4 perturbation describe(frag)==describe(proj):", same4,
      "   <- if False, the invariance is breakable while the block text is untouched")

print("\n=== committed artefact: which post-reduction descriptors move without the reduction? ===")
A = json.load(open(os.path.join(DATA, "descriptor_ablation.json")))
POST = A["post_reduction_names"]
for tag, sec in (("arms", A["arms"]), ("res32", A["synthetic"]["res32"]), ("res48", A["synthetic"]["res48"])):
    sh = sec["shipped"]; nr = sec["no_reduction"]
    bad = [k for k in POST if sh[k]["frac_identical"] < 1.0]
    moved = [k for k in POST if nr[k]["frac_identical"] < 1.0]
    print(f"{tag}: n={sec.get('n_samples', sec.get('n_fragmented'))} "
          f"shipped-moved={bad} no-reduction-moved={len(moved)}/{len(POST)} -> {moved}")
    for k in ("rotor_r", "arm_width", "n_arms", "solidity", "sym_score"):
        print(f"   {k:<10} mean|d|={nr[k]['mean_abs_delta']:.4f} max|d|={nr[k]['max_abs_delta']:.4f}")