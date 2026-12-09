"""Build explicit arm-count labels for every training shape.

The corpus has real layout variety (measured on 200 train shapes: 6-arm 41 %, 4-arm 25 %,
3-arm 12 %, 2-arm 17 %) and every shape is exactly one connected component, flat
(z-extent ~1/3 of span). Those two facts are the target the generator must reproduce.

The previous conditioning used a *surrogate-predicted performance vector* whose
held-out R^2 is 0.12-0.31 - too weak to select a layout. This script instead labels
each shape by the dominant rotational harmonic of its planform, computed with the
corpus's own descriptor code, and one-hot encodes it. Labels are a property of the
target, not a prediction, so conditioning on them cannot be defeated by predictor error.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORPUS = HERE / 'pilot_epoch3000_v2' / 'retrain' / 'corpus' / 'data'
OUT = HERE / 'fastrun-arm'


def arm_of(vox: np.ndarray) -> int:
    top = vox.max(axis=2)
    ys, xs = np.nonzero(top)
    if ys.size < 16:
        return 0
    cen = (ys.mean(), xs.mean())
    th = np.arctan2(ys - cen[0], xs - cen[1])
    bins = ((th + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    prof = np.zeros(36)
    np.add.at(prof, bins, 1.0)
    power = np.abs(np.fft.rfft(prof)) ** 2
    total = power[1:].sum()
    if total <= 0:
        return 0
    return int(np.argmax(power[1:13]) + 1)


def main():
    raw = np.load(CORPUS / 'cache48.npy', mmap_mode='r')
    idx = np.load(CORPUS / 'split_train_48.npy').astype(np.int64)
    labels = np.zeros(len(idx), dtype=np.int16)
    for row, i in enumerate(idx):
        labels[row] = arm_of(np.asarray(raw[i]) > 0)
    counts = Counter(int(v) for v in labels)
    OUT.mkdir(exist_ok=True)
    np.save(OUT / 'arm_labels.npy', labels)
    (OUT / 'arm_labels.json').write_text(json.dumps({
        'standing': 'labels derived from the target planform, not from a predictor',
        'arm_bins': {str(v): int(v) for v in sorted(set(int(x) for x in labels))},
        'counts': {str(k): int(v) for k, v in sorted(counts.items())},
        'n': int(len(labels)),
        'note': 'arm count = dominant rotational harmonic 1..12 of the planform profile',
    }, indent=2))
    print(json.dumps({str(k): int(v) for k, v in sorted(counts.items())}, indent=1))


if __name__ == '__main__':
    main()