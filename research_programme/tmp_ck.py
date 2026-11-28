import json
d=json.load(open("data/corpus96_census.json"))
print("confirmed corpus96:",d["n"],round(d["frac_single"],5),d["n_multi_component"])
