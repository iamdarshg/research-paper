import json
d=json.load(open("data/corpus96_census.json"))
m=d["manifest"]
print("manifest_lines",m["manifest_lines"])
print("voxel_files",m["voxel_files"])
print("not_in_manifest",m["voxel_files_not_in_manifest"])
print("frac_unmanifested",round(m["frac_voxel_files_not_in_manifest"],4))
print("report",m.get("corpus_report"))
print("examples",m.get("example_unmanifested"))
