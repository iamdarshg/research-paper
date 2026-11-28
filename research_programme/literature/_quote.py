import io, json, re
A = json.load(open('_api/ALL_VERIFIED.json', encoding='utf-8'))
norm = lambda s: re.sub(r'\s+', ' ', s).lower()

CHECKS = [
 ('2611.13955', "After whitening, forward diffusion corrupts every direction at the same signal-to-noise ratio"),
 ('2611.13955', "aligns with the decoder's expected pullback metric"),
 ('2512.05394', "channel-wise eigenspectrum dominated by a few modes"),
 ('2512.05394', "spectral properties essential for diffusion training"),
 ('2410.08727', "smooth collapse where their capacity to vary across independent directions diminishes"),
 ('2410.08727', "near point-wise replication"),
 ('2606.03578', "does not necessarily translate into better generation quality"),
 ('2605.07915', "more consistent with downstream generation quality than reconstruction fidelity"),
 ('2603.21085', "overly compact latent manifolds"),
 ('2602.08620', "excessive decoder responses along directions off the data manifold"),
 ('2505.09458', "applying a truncated SVD"),
 ('2505.09458', "reduces the possibility of posterior collapse"),
 ('2510.01621', "decoder variance exceeds the largest eigenvalue of the data covariance matrix"),
 ('2605.22691', "given by the corresponding PCA eigenvalue"),
 ('2610.11257', "decoder variance falls below the residual spectral upper edge"),
 ('2509.26560', "highly biased with small sample sizes"),
 ('2604.20276', "not tracking the true underlying ID"),
 ('2301.00537', ""),
 ('2311.07693', "pockets/holes"),
 ('2306.02565', "holes in the prior"),
 ('10.1016/j.cad.2023.103609', "seldom translate well to design problems"),
 ('2605.20303', "valid-by-construction"),
]

print("%-16s %-5s %s" % ("record", "ok?", "quoted fragment"))
print("-"*95)
for rid, frag in CHECKS:
    if not frag:
        continue
    if rid in A:
        src = norm(A[rid]['abstract'])
    else:
        src = None
    if src is None:
        print("%-16s SKIP  (non-arXiv record, checked separately)" % rid)
        continue
    ok = norm(frag) in src
    print("%-16s %-5s %s" % (rid, "OK" if ok else "FAIL", frag[:60]))
