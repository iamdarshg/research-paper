[0m
> dsh · deepseek-v4.1-flash-1017
I'll start by reading the four files in scope.
[0m$ [0mls -la; echo "---"; ls -la *.tex *.pdf *.md 2>/dev/null
Get-ChildItem : A parameter cannot be found that matches parameter name 'la'.
At line:1 char:4
+ ls -la; echo "---"; ls -la *.tex *.pdf *.md 2>/dev/null
+    ~~~
    + CategoryInfo          : InvalidArgument: (:) [Get-ChildItem], ParameterBindingException
    + FullyQualifiedErrorId : NamedParameterNotFound,Microsoft.PowerShell.Commands.GetChildItemCommand
 
---
out-file : Access to the path 'D:\dev\null' is denied.
At line:1 char:21
+ ls -la; echo "---"; ls -la *.tex *.pdf *.md 2>/dev/null
+                     ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : OpenError: (:) [Out-File], UnauthorizedAccessException
    + FullyQualifiedErrorId : FileOpenFailure,Microsoft.PowerShell.Commands.OutFileCommand
> dsh · deepseek-v4.1-flash-1017
[0m$ [0mGet-ChildItem -Force | Select-Object Name,Length,LastWriteTime | Format-Table -AutoSize
Name                           Length LastWriteTime      
----                           ------ -------------      
claim-evidence-generator-v2.md  11014 09-12-2026 21:02:06
M01-claim-consistency.md            0 09-12-2026 21:15:35
M02-statistics.md                   0 09-12-2026 21:15:35
M03-reject-report.md                0 09-12-2026 21:15:36
manuscript-working.pdf         243411 09-12-2026 21:13:38
manuscript-working.tex          38578 09-12-2026 21:13:02
submission-gonogo-v2.md          5654 09-12-2026 21:06:11
supplement-working.tex          21216 09-12-2026 21:01:33
> dsh · deepseek-v4.1-flash-1017
[0m→ [0mRead manuscript-working.tex 
> dsh · deepseek-v4.1-flash-1017
[0m$ [0m$l = Get-Content -Path manuscript-working.tex; $s = $l[120]; Write-Output ("LEN=" + $s.Length); Write-Output $s.Substring(1900)
LEN=6165
nforced self-test: real shapes scored against the real pool must reproduce the pool's own similarity, otherwise the metric is declared unfit and no generated figure is reported. The self-test gives 0.395, so the metric is fit, and the generated population reaches 0.241 - below the comparability floor of 80\% of the self-test value - with 34 of 40 connected and median occupancy 1.04\%. On that scale the generated population sits below the self-test, but the next paragraph shows why that comparison must be interpreted cautiously. A same-metric comparison changes how this gap should be read. Taking the nearest real design to a generated sample and perturbing it by five per cent scores 0.132 and 0.511 on the same aligned metric, against 0.131 and 0.437 for the generated samples themselves. The generated shapes are therefore about as similar, and about as different, from the corpus as a perturbed real design would be on this metric, and the metric returns a wide spread even for real designs (0.379 and 0.552 in the same sample). The absolute deficit is real but the metric carries large per-sample variance, so the gap should not be read as evidence that the generator is qualitatively incapable of producing novel on-distribution designs. What the evidence does support is narrower: no generated geometry has been shown to be aircraft-like by any measure with a validated self-test, and none has been passed to the fluid evaluator. The failures localise precisely: flatness matches the corpus (median 0.321 against 0.333), every sample carries a radial harmonic of at least two so no sample is an undifferentiated blob, and 34 of 40 are connected. What fails is structural overlap, meaning the generated shapes are flat radial objects of the right overall character but are not the particular arrangements real designs take. C9 therefore remains unsupported, and no generated geometry has been passed to the fluid evaluator. A latent-level diagnostic explains why tuning did not help. Interpolating linearly between two real training latents does not morph one design into the other: decoded occupancy falls from 1.83\% at the first endpoint to 0.94\% at the midpoint, and the midpoint resembles neither endpoint (IoU 0.27 with each). The latent space is therefore not locally convex - the region between two real designs is empty - and a low-temperature sampler, which deliberately pulls the trajectory toward that region, lands in empty space. Guidance and temperature sweeps from 1.5 to 8 and 0.7 to 0.9 all leave the best overlap between 0.18 and 0.23, so the limitation is not a tuning deficiency. Reconciling the two results, connectivity and density are achieved at tuned settings, but the shapes sit between designs rather than on them, which is the residual gap between 'flat, connected, radial object' and 'the arrangement a real design takes'. Closing it requires a latent space or objective that keeps modes separated among the training samples themselves, not another sampler setting. A control settles what "aircraft-like" should mean in practice. Taking a real design and perturbing its latent slightly, which yields a novel but on-mode shape, reaches a best overlap of 0.462 - equal to the corpus's own nearest-neighbour statistic of 0.461 - with 100\% connectivity. The diffusion sampler at its best setting reaches 0.350. So the ceiling is not imposed by the decoder or by the latent space in isolation: a latent-space neighbourhood of a real design does produce a typical novel airframe. What the learned sampler does not do is return to that neighbourhood, which is consistent with the non-convexity finding above. Six independent remedies were tested and refuted, namely guidance sweeps, decoder-threshold sweeps, latent rescaling, ensemble averaging, a smoothness regulariser on the implied clean volume (which produced filament-like artefacts), and longer training with layout conditioning. A loss acting on the binarised volume was priced at roughly 370 times the cost of a training step on this hardware, because the decoder expands three octaves to $48^3$, and was not run. We therefore do not claim that this pipeline produces aircraft-like airframes, and no generated geometry has been submitted to the fluid-evaluation stage.
> dsh · deepseek-v4.1-flash-1017
[0m→ [0mRead claim-evidence-generator-v2.md 
> dsh · deepseek-v4.1-flash-1017
[0m→ [0mRead submission-gonogo-v2.md 
> dsh · deepseek-v4.1-flash-1017
[0m$ [0mpython -c "
from math import comb
def binom_p(k,n,p):
    return sum(comb(n,i)*p**i*(1-p)**(n-i) for i in range(k,n+1))
def cp(k,n,a=0.05):
    from scipy.stats import beta
    lo = 0.0 if k==0 else beta.ppf(a/2,k,n-k+1)
    hi = 1.0 if k==n else beta.ppf(1-a/2,k+1,n-k)
    return lo,hi
for k,n in [(16,20),(11,40),(32,40),(31,40),(12,20),(17,20),(15,20),(3,20),(34,40)]:
    lo,hi=cp(k,n); print(f'{k}/{n} = {k/n:.4f}  CP95=({lo*100:.1f},{hi*100:.1f})')
print('P(X>=16|n=20,p=.25) =', binom_p(16,20,0.25))
p=[0.41,0.25,0.17,0.12]
print('marginal chance (sum p^2) =', sum(x*x for x in p), 'renormalized:', sum(x*x for x in p)/sum(p)**2)
print('P(X>=16|n=20,p=.274) =', binom_p(16,20,0.274))
"
16/20 = 0.8000  CP95=(56.3,94.3)
11/40 = 0.2750  CP95=(14.6,43.9)
32/40 = 0.8000  CP95=(64.4,90.9)
31/40 = 0.7750  CP95=(61.5,89.2)
12/20 = 0.6000  CP95=(36.1,80.9)
17/20 = 0.8500  CP95=(62.1,96.8)
15/20 = 0.7500  CP95=(50.9,91.3)
3/20 = 0.1500  CP95=(3.2,37.9)
34/40 = 0.8500  CP95=(70.2,94.3)
P(X>=16|n=20,p=.25) = 3.865316102746874e-07
marginal chance (sum p^2) = 0.2739 renormalized: 0.30349030470914123
P(X>=16|n=20,p=.274) = 1.4869981319397062e-06
> dsh · deepseek-v4.1-flash-1017
[0m$ [0mpython -c "
import math
def diff_ci(k1,n1,k2,n2,z=1.96):
    p1,p2=k1/n1,k2/n2
    se=math.sqrt(p1*(1-p1)/n1+p2*(1-p2)/n2)
    d=p1-p2
    return d, d-z*se, d+z*se, se
d,lo,hi,se=diff_ci(32,40,31,40)
print(f'gen-real diff={d*100:.1f}pp  95%CI=({lo*100:.1f},{hi*100:.1f})  SE={se*100:.1f}pp')
d2,lo2,hi2,se2=diff_ci(32,40,11,40)
print(f'0.7 vs 1.0 diff={d2*100:.1f}pp 95%CI=({lo2*100:.1f},{hi2*100:.1f})')
# power: n=40 each, detectable difference at 80%
import math
print('n=40/40 MDE at 80% power, p~0.8:', 2.8*math.sqrt(2*0.8*0.2/40)*100, 'pp')
print('n=20 MDE ~', 2.8*math.sqrt(2*0.5*0.5/20)*100,'pp at p=0.5')
# pooled 0.7 runs
print('pooled 0.7:', (32+17)/(40+20))
"
gen-real diff=2.5pp  95%CI=(-15.4,20.4)  SE=9.1pp
0.7 vs 1.0 diff=52.5pp 95%CI=(33.9,71.1)
n=40/40 MDE at 80% power, p~0.8: 25.043961347997644 pp
n=20 MDE ~ 44.27188724235731 pp at p=0.5
pooled 0.7: 0.8166666666666667
> dsh · deepseek-v4.1-flash-1017
[0m$ [0mpython -c "
import sys
try:
    import fitz
except ImportError:
    print('no pymupdf'); sys.exit()
d=fitz.open('manuscript-working.pdf')
print('pages',d.page_count)
import re
txt='\n'.join(p.get_text() for p in d)
open('C:/Users/Darsh Gupta/AppData/Local/Temp/opencode/ms.txt','w',encoding='utf8').write(txt)
for pat in ['80.0','0.241','0.395','32 of 40','77.5','16 of 20','0.877','0.016','168','0.088','0.72','12 of 20','0.95','0.71','27.5','34 of 40','54']:
    print(pat, txt.count(pat))
" 2>&1 | Select-Object -First 25
warning: The `fitz` API is deprecated and will be removed in future. Use `import pymupdf` instead.
pages 11
80.0 5
0.241 3
0.395 3
32 of 40 1
77.5 2
16 of 20 1
0.877 2
0.016 2
168 2
0.088 1
0.72 1
12 of 20 1
0.95 1
0.71 1
27.5 2
34 of 40 2
54 2
> dsh · deepseek-v4.1-flash-1017
[0m$ [0mpython -c "
txt=open('C:/Users/Darsh Gupta/AppData/Local/Temp/opencode/ms.txt',encoding='utf8').read()
i=txt.find('Connectivity rises'); print(txt[i-1200:i+900].replace(chr(10),' '))
"
res with Diffusion Models and CFD-Informed Evaluation Darsh Gupta Working manuscript for internal scientific review 9 December 2026 Working draft, not submission-ready. Independent review of the generator evidence was run and its findings are incorporated; the residual gaps are connectivity-to-craft and the absence of any fluid evaluation of generated geometry. No publication or submission is authorized. Abstract We rebuild and retrain the spatial generator rather than inherit it, and report what survives measurement. Three defects accounted for the earlier failure to produce free samples: classifier- free guidance was disabled in sampling, a half-precision autocast path made the convolutions 168 times slower than necessary on the study GPU, and a dihedral augmentation was invalid for a corpus whose latents are near-isotropic. Correcting these gives a fast prior that decodes to corpus-scale density. Generator behaviour is then established against criteria fixed before each measurement. Conditioning on the arm count of the planform is a property of the target rather than a prediction, and reproduces the requested count in 80.0% of twenty draws with all four requested classes modal. Connectivity rises from 27.5% single-component at unit sampling temperature to 80.0% at a temperature of 0.7, overlapping the 77.5% reached by real latents decoded the same way. Similarity to the corpus, measured with an alignment-invariant metric that first reproduces real-to-real similarity (0.395), reaches 0.241 for generated shapes, and a retrieval-matched control shows this metric has large per-sample variance. No generated geometry has been submitted to the fluid evaluator, so the pipeline’s final claim remains unestablished. The contribution is a measured account of which defects cost the earlier system, what a corrected prior can and cannot do, and the specific evidence still required. 1 Introduction: the design question A useful generative design system would let a civilian aircraft designer ask for a longer-endurance hovering vehicle, a faster vehicle, or a vehicle with greater
> dsh · deepseek-v4.1-flash-1017
Read all four files; recomputed every interval. The reported intervals are Clopper–Pearson and all reproduce exactly (16/20 → 56.3–94.3; 32/40 → 64.4–90.9; 31/40 → 61.5–89.2; 11/40 → 14.6–43.9; 12/20 → 36.1–80.9). The arithmetic is sound; the inference built on it is not.

**1. Steering (n=20) reports no interval at all.** The abstract and §5.4 give "80.0% of twenty draws" while connectivity gets a CP interval. 16/20 is 56.3–94.3%. Against p=0.25, P(X≥16)=3.9e-7 — the effect is real. But a marginal-matched null on the corpus priors (0.41/0.25/0.17/0.12) gives Σp²=27.4%, not 25%; the paper's stated null is the weakest admissible one and understates chance by ~2.4 pp. "All four requested classes modal" is near-vacuous at ~5 draws/class: the 2-fold class has a 17% base rate, so modality there is decided by one draw. No multiplicity control is stated across four classes × three criteria (S1–S3). The headline is the lower bound 56%, not 80%.

**2. Density is claimed, not demonstrated.** 12/20 in band = 60% (36.1–80.9) is reported as a pass, but no acceptance fraction is stated — and a 40-draw run gave median 0.71%, outside the band. One median of 20 passes; the n=40 replication fails. The abstract's "decodes to corpus-scale density" rests on the single 20-draw median. Worse, the band is decoded-real p10–p90, which by construction excludes 20% of real designs, so "inside band" is strictly weaker than "corpus-scale". And `submission-gonogo-v2.md` Gate 1 declares this same measurement **FAIL** against 1.05–3.45% — the raw-cache band §5.4 says is invalid. Two documents, opposite verdicts, same number.

**3. Connectivity treats interval overlap as equivalence.** 32/40 vs 31/40: difference 2.5 pp, 95% CI **−15.4 to +20.4 pp**. With 40 per arm the design only resolves differences ≈25 pp, so overlap is expected and uninformative. "Connectivity is in the range real designs occupy" needs TOST against a declared margin; none is declared, and a 15 pp deficit survives. Also the reference is decoded-real (77.5%), not corpus (100%) — the decoder destroys 22.5% of real connectivity, so "comparable to real designs" means "comparable after our decoder breaks a quarter of them."

**4. Aircraft-likeness is decided by an underived constant.** 0.241/0.395 = 0.610 against an "80% comparability floor" whose 80% is never derived. The paper elsewhere reports real-vs-real scores of 0.13–0.55; 0.241 lies inside that spread, so a mean-vs-mean threshold cannot adjudicate per-shape aircraft-likeness. The correct statistic is a distributional one (fraction of generated above real's lower decile, or AUC). Separately, the perturbation control is benchmarked at 0.462 "equal to the corpus's 0.461" — 0.461 is the **withdrawn v1** number, and exceeds the v3 self-test 0.395. That control is scored against a retracted baseline.

**5. The variance reframing rests on n=2.** "A retrieval-matched control shows this metric has large per-sample variance" compares 0.131/0.437 against 0.132/0.511. Two samples cannot support the claim that the 40-shape deficit is variance rather than signal; report the full real-real distribution or drop it.

**6. Post-hoc selection is acknowledged but not priced.** Temperature 0.7 was picked from a sweep {1.0, 0.9, 0.8, 0.7, 0.5, 0.3}; the n=40 run is a fresh-seed confirm at a *selected* parameter, so its interval omits selection. The steering pass follows a denominator fix, a band correction, and checkpoint selection (858 vs 4,840 epochs) — three decisions, then one forward test. Six refuted remedies plus guidance 1.5–8 sweeps mean the one positive is the maximum of a search. Forward testing mitigates but does not remove the checkpoint choice.

**7. Minor.** Guidance 54× = 0.877/0.016 is a ratio of two rounded small numbers (±rounding → 53–57×) and still only ~half corpus density. The augmentation A/B is a single seed with no replication (Δloss 0.32) yet marked SUPPORTED. "Every member single-component" on n=200 permits a 1.5% failure rate, not zero. Four defects are counted as three.

Verified all quoted intervals and p-values by recomputation; the failures are of inference and criterion provenance, not of arithmetic.
