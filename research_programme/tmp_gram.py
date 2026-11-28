import numpy as np, sys
sys.path.insert(0,".")
from gd import grammar
stats = grammar.fit_grammar(np.load("data/cache32.npy", mmap_mode="r").__array__()[:200], seed=0) if hasattr(grammar,"fit_grammar") else None
print("has fit_grammar:", hasattr(grammar,"fit_grammar"))
print([n for n in dir(grammar) if not n.startswith("_")])
