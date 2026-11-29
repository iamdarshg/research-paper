s=open("gd/desc_topo.py",encoding="utf-8").read()
import sys
sys.path.insert(0,".")
import importlib.util
spec=importlib.util.spec_from_file_location("m","tmp_mut_topo.py")
# just re-read the anchors as the mutation script defines them
src=open("tmp_mut_topo.py",encoding="utf-8").read()
i=src.index("MUTATIONS = [")
print(src[i:i+400])
