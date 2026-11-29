p="tmp_mut_topo.py"
s=open(p,encoding="utf-8").read()
s=s.replace('''    (
        "constant offset so the suite moves everywhere",
        \'    d["label_fill"] = float(np.mean(fills)) if fills else 0.0\\n    return d\',
        \'    d["label_fill"] = float(np.mean(fills)) if fills else 0.0\\n\'
        \'    d["n_comp"] = d["n_comp"] + 1.0\\n    return d\',
        "test_suite_responds_on_every_removal_case",
    ),''','''    (
        # A constant OFFSET is not a meaningful defect here: the tests compare before against
        # after, so an offset cancels and every one of them still passes.  That is correct
        # behaviour, not a gap -- a suite that is shifted by a constant is still a valid
        # difference measurement.  The mutation that must die is a suite which is CONSTANT,
        # because that is what "moves on everything / moves on nothing" looks like.
        "constant vector (the suite detects nothing)",
        \'    d["label_fill"] = float(np.mean(fills)) if fills else 0.0\\n    return d\',
        \'    d["label_fill"] = float(np.mean(fills)) if fills else 0.0\\n\'
        \'    return {k: 1.0 for k in TOPO_NAMES}\',
        "test_suite_responds_on_every_removal_case",
    ),''')
open(p,"w",encoding="utf-8").write(s)
print("mutation 2 replaced with a constant-vector mutation")
