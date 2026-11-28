import json
d=json.load(open("data/topo_stats.json"))
pv=d["projection_verdict"]
print("VERDICT:",pv["verdict"])
print("frac_substantial_del:",pv["frac_samples_with_substantial_deletion"])
print("mean_deleted_frac:",pv["mean_deleted_frac"])
print("disc_likeness:",pv["deleted_component_disc_likeness"])
print("can_test: ",pv["descriptor_suite_can_test_this"])
print("why_not:",pv["descriptor_suite_why_not"])
print()
da=d["descriptor_invariance_audit"]
print("instrument_verdict:",da["instrument_verdict"])
print("qd_collision:",da["qd_cell_collision_rate"])
print("qd_note:",da["qd_cell_collision_note"])
print("peek_verified:",da["peek_before_measuring_verified"])
print("tautological:",da["tautological_descriptors"])
print("structural:",da["structural_descriptors"])
print("detail:",json.dumps(da["detail"],indent=1)[:800])
print()
print("VERDICTS:",json.dumps(d["verdicts"],indent=1))
print()
po=d["projection_deletion"]
print("del size_frac:",po["size_frac"])
print("del per_arm:",json.dumps(po["per_arm"],indent=1)[:1500])
