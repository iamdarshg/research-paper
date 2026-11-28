p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()
old=r"""applied}; this matters because corpus connectivity is our reference, and a dilating
rasteriser would manufacture it. We verified the reference directly at full resolution:
$98.3\%$ of a 60-file random sample are single-component, and an independent 200-file sample
gives $1.000$ with $\max c = 1$."""
new=r"""applied}; this matters because corpus connectivity is our reference, and a dilating
rasteriser would manufacture it. We verified the reference \emph{exhaustively} at full
resolution rather than by sampling: all $2{,}313$ volumes were censused at $96^3$, giving
$2{,}307/2{,}313 = 99.74\%$ single-component with exactly six volumes carrying two
components and none carrying more (\texttt{data/corpus96\_census.json}). At the analysis
resolution of $32^3$ all $2{,}313$ are single-component; block-max pooling can only merge
components, never split them, so the two figures are consistent and the paper quotes which
one applies where.

Two properties of this corpus constrain every claim we make, and we state both rather than
let a reader discover them. First, it is \textbf{rejection-filtered}: the builder admits a
mesh only when its validity check passes (\texttt{CLI/build\_aircraftverse\_corpus.py:495}),
and that check requires the largest connected component to be at least $70\%$ of the solid
(\texttt{CLI/aircraft\_validity.py:707}). Corpus connectivity is therefore partly a property
of an acceptance gate and not only of the aircraft, which is exactly why the matched-sampler
comparison of \S\ref{sec:results:oracle} is the load-bearing evidence rather than the raw
corpus fraction. Second, \textbf{manifest coverage is incomplete}: the shipped
\texttt{corpus\_report.json} records $2{,}000$ accepted assemblies and the manifest has
$2{,}000$ lines, but the voxel directory contains $2{,}313$ arrays, so $313$ volumes
($13.5\%$; $10.6\%$ of the training split and $18.8\%$ of the held-out split) have no
manifest row and therefore no recorded design specification, performance label, source
identifier or voxel hash. No connectivity number in this paper depends on the missing
metadata---every measurement is computed from the arrays themselves---but any future use of
this corpus for conditioning or performance modelling must resolve the gap first."""
assert old in s
s=s.replace(old,new,1)
open(p,"w",encoding="utf-8").write(s)
print("dataset section updated with 96^3 census + rejection filter + manifest gap")
