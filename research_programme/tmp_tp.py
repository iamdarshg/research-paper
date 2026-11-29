p="tests/test_desc_topo.py"
s=open(p,encoding="utf-8").read()

s = s.replace('''def _two_blocks(res: int = 32) -> np.ndarray:
    """Two solid blocks separated by one empty slice: exactly two 26-connected components."""
    v = np.zeros((res, res, res), dtype=np.uint8)
    lo, hi = res // 4, 3 * res // 4
    mid = res // 2
    v[lo:mid, lo:hi, lo:hi] = 1
    v[mid + 1:hi, lo:hi, lo:hi] = 1
    return v''', '''def _two_blocks(res: int = 32) -> np.ndarray:
    """Two EQUAL solid blocks separated by exactly one empty x-slice.

    Equal sizes matter: `project_largest` breaks ties by `argmax`, so unequal blocks would make
    "which body survives" arbitrary and the projection tests would be asserting a coin flip.
    The first version of this fixture used slices of 8 and 7 voxels and the equality assertion
    below caught it.
    """
    v = np.zeros((res, res, res), dtype=np.uint8)
    lo, hi = 8, 20
    v[8:16, lo:hi, lo:hi] = 1      # first block, x in [8,16)
    v[17:25, lo:hi, lo:hi] = 1     # second block, x in [17,25); x=16 is the empty slice
    return v''')

s = s.replace('''def test_entropy_tracks_deleted_mass_for_removal_cases():
    """The severity claim: entropy shift grows with the fraction of the object removed."""
    res = 32
    deleted = []
    shift = []
    for frac_num, frac_den in ((1, 16), (2, 16), (4, 16), (8, 16)):
        v = np.zeros((res, res, res), dtype=np.uint8)
        lo, hi = res // 8, 7 * res // 8
        span = hi - lo
        cut = lo + max(1, span * frac_num // frac_den)
        v[lo:cut, lo:hi, lo:hi] = 1          # main body
        v[cut:, lo:lo + 2, lo:lo + 2] = 1    # satellite of fixed small size
        p = T.project_largest(v)
        total = int(v.sum())
        # deleted mass is the main body below the cut, which grows with frac
        deleted.append(float(v.sum() - p.sum()) / total)
        shift.append(abs(T.describe_topo(v)["comp_entropy"] - T.describe_topo(p)["comp_entropy"]))
    assert len(set(deleted)) > 1, "the fixtures must actually differ in deleted mass"
    # Entropy shift must be non-decreasing in deleted fraction; monotone is enough to show the
    # descriptor is not constant, and the real-data correlation is what the paper reports.
    assert shift[-1] > shift[0]''', '''def test_entropy_tracks_deleted_mass_for_removal_cases():
    """The severity claim: entropy shift moves WITH the fraction of the object removed.

    A satellite of fixed size is attached to a main body that grows, so the deleted fraction
    shrinks across the fixtures while the component-size entropy also shrinks.  The two must
    therefore be positively correlated, which is the direction the paper reports on real data
    (r = 0.96).  A suite whose entropy were constant would fail here; a suite whose entropy
    moved independently of the deleted mass would fail the correlation assertion.

    The first version of this fixture placed the satellite so that it touched the main body, so
    projection removed nothing, every deleted fraction was 0.0 and the guard assertion caught
    it -- which is exactly why the guard is there.
    """
    res = 32
    deleted = []
    shift = []
    for grow in (4, 8, 12, 16):
        v = np.zeros((res, res, res), dtype=np.uint8)
        v[4:4 + grow, 8:20, 8:20] = 1              # main body, grows with `grow`
        v[30:32, 8:10, 8:10] = 1                    # detached 2x2x2 satellite, never touches
        _, n, _ = T.components(v)
        assert n == 2, f"fixture must have two separate components, got {n}"
        p = T.project_largest(v)
        total = int(v.sum())
        deleted.append(float(total - int(p.sum())) / total)
        shift.append(abs(T.describe_topo(v)["comp_entropy"] - T.describe_topo(p)["comp_entropy"]))

    assert len(set(deleted)) > 1, "the fixtures must actually differ in deleted mass"
    assert all(x > 0.0 for x in shift), "entropy must move on every removal case"
    assert len(set(shift)) > 1, "entropy shift must vary with deleted mass, not be constant"
    r = float(np.corrcoef(deleted, shift)[0, 1])
    assert r > 0.9, f"entropy shift should track deleted mass, got r={r:.3f}"''')
open(p,"w",encoding="utf-8").write(s)
print("patched tests")
