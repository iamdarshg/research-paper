p="manuscript/main.tex"
s=open(p,encoding="utf-8").read()
old="""We show that this battery is structurally incapable of detecting the failure mode that
voxel-based latent generators actually exhibit: the destruction of \\emph{topological
integrity}."""
new="""We show that the members of this battery which factor through the confusion-matrix counts
are structurally incapable of detecting the failure mode that voxel-based latent generators
actually exhibit---the destruction of \\emph{topological integrity}---and we prove it rather
than assert it (Proposition~\\ref{prop:arrangement})."""
assert old in s, "line44 not found"
s=s.replace(old,new,1)
open(p,"w",encoding="utf-8").write(s)
print("abstract blindness sentence now cites the proposition")
