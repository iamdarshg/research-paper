"""Probe A: 48^3 checkpoint provenance and architecture identity."""
import json, os, glob, torch, numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
for d in sorted(glob.glob(os.path.join(ROOT, "runs", "res48_*")))[:4] + \
         sorted(glob.glob(os.path.join(ROOT, "runs", "res32_*")))[:2]:
    ck = os.path.join(d, "vae.pt")
    obj = torch.load(ck, map_location="cpu", weights_only=False)
    meta = {k: obj[k] for k in obj if not hasattr(obj[k], "shape")}
    shapes = {k: tuple(v.shape) for k, v in obj.items() if hasattr(v, "shape")}
    print(os.path.basename(d), "| meta:", meta)
    print("   first-level params:", list(shapes.items())[:4])
    print("   n params:", len(shapes))

print()
print("=" * 70)
print("Does the 48^3 checkpoint declare res=48 and base? Look for 'res' keys:")
for d in sorted(glob.glob(os.path.join(ROOT, "runs", "res48_*"))):
    obj = torch.load(os.path.join(d, "vae.pt"), map_location="cpu", weights_only=False)
    print(os.path.basename(d), {k: v for k, v in obj.items() if not hasattr(v, "shape")})