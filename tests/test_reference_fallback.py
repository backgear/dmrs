"""Without the extension, the public modules fall back to `dmrs.reference` and give the same answers."""

import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SMALL = dict(reach=1.0, step=0.5, degrees=(-2.0, 0.0), scales=(1.0,), aspects=(0.84, 1.0), shears=(-0.15, 0.0),
             starts=4, keep=3)

SCRIPT = f"SMALL = {SMALL!r}\n" + textwrap.dedent("""
    import sys
    sys.modules["dmrs._native"] = None  # make `import dmrs._native` raise ImportError
    import cv2, json, numpy as np
    from dmrs import phase, spec, steps
    from dmrs.reference import phase as ref_phase, steps as ref_steps
    assert steps.step_evidence is ref_steps.step_evidence
    assert steps.step_border is ref_steps.step_border
    assert phase.edge_phases is ref_phase.edge_phases
    try:
        import dmrs.rust
    except ImportError:
        pass
    else:
        raise AssertionError("dmrs.rust imported without the extension")
    image = cv2.imread(sys.argv[1])
    A = np.array([[8.729, 0.0, 91.83], [0.0, 8.729, 86.76]])
    w = steps.step_weights(image, A, 18, spec(18).border())
    p = phase.phases(image, 91.83, 86.76, 8.7, half=10)
    from dmrs import affine
    from dmrs.sampling import Maps
    bins = cv2.imread(sys.argv[2])
    found = affine.affine_places(Maps(bins, 5.6, chroma_max=28.0), 10, (120, 120), **SMALL)
    b = steps.border_scores(bins, np.array([a for _, _, a in found]), 10)
    print(json.dumps({"w": w.tolist(), "p": list(p), "found": [[s, t, a.tolist()] for s, t, a in found], "b": b.tolist()}))
""")


def test_without_rust_the_reference_answers_the_same():
    import json

    import cv2
    import numpy as np

    from dmrs import phase, spec, steps

    fixture = ROOT / "tests" / "fixtures" / "images" / "blue-tape.png"
    bins = ROOT / "tests" / "fixtures" / "images" / "bins-f.png"
    out = subprocess.run([sys.executable, "-c", SCRIPT, str(fixture), str(bins)], capture_output=True, text=True,
                         check=True)
    got = json.loads(out.stdout)
    image = cv2.imread(str(fixture))
    A = np.array([[8.729, 0.0, 91.83], [0.0, 8.729, 86.76]])
    np.testing.assert_allclose(got["w"], steps.step_weights(image, A, 18, spec(18).border()), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(got["p"], phase.phases(image, 91.83, 86.76, 8.7, half=10), rtol=1e-6, atol=1e-6)

    from dmrs import affine
    from dmrs.sampling import Maps

    image = cv2.imread(str(bins))
    found = affine.affine_places(Maps(image, 5.6, chroma_max=28.0), 10, (120, 120), **SMALL)
    assert len(found) == len(got["found"])
    for (s, t, a), (gs, gt, ga) in zip(found, got["found"]):
        assert t == gt and abs(s - gs) < 1e-8
        np.testing.assert_allclose(a, ga, atol=1e-9)
    b = steps.border_scores(image, np.array([a for _, _, a in found]), 10)
    np.testing.assert_allclose(got["b"], b, rtol=1e-9, atol=1e-9)
