"""
pdynamo.dyff_toolkit.prepare_system() (src/dyff-1.0eh/pdynamo/dyff_toolkit.py, 2026-11-25):
the residue-library + xTB-for-the-rest + guanidinium-correction + charges + non-bonded
model sequence, once, with no EasyHybrid/Vismol/GUI dependency -- the same pipeline
session.py::define_MMModel and main_window.py::_run_dyff_library used to each duplicate
inline.

Methanol (not in the residue library at all): every atom is a "rest" atom, so this
exercises the real residue_library.rest_parameters() path (a real xTB CM5 + Hessian run,
gas phase for speed) -- not just the library-matching shortcut.
"""
import os
import sys

import pytest

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_TESTS_DIR)
_PDYNAMO = os.environ.get("PDYNAMO3_HOME", os.path.expanduser("~/programs/pDynamo3"))
for p in (_PDYNAMO, os.path.join(_REPO, "src"), os.path.join(_REPO, "fraglib")):
    if p not in sys.path:
        sys.path.insert(0, p)
pytest.importorskip("pBabel")


def _methanol():
    import pBabel  # noqa: F401 -- pDynamo import order
    from pdynamo.subsystem import pdynamo_system
    Z = [6, 8, 1, 1, 1, 1]
    bonds = [(0, 1, 1, False), (0, 2, 1, False), (0, 3, 1, False), (0, 4, 1, False), (1, 5, 1, False)]
    xyz = [[0, 0, 0], [1.43, 0, 0], [-0.5, 0.9, 0], [-0.5, -0.9, 0], [-0.5, 0, 1.0], [2.0, 0.9, 0]]
    return pdynamo_system(Z, bonds, xyz, [0] * len(Z)), Z


def test_prepare_system_native_lj():
    from pdynamo.dyff_toolkit import prepare_system
    system, Z = _methanol()
    report = prepare_system(system, solvent=None)
    assert report["rest_atoms"] == len(Z)
    assert report["rest"] is not None and report["rest"]["report"]["bonds"] == 5
    # . charges landed directly on mmState, no Vismol object involved, and are real CM5
    charges = [float(system.mmState.charges[i]) for i in range(len(Z))]
    assert abs(sum(charges) - round(sum(charges))) < 1e-6          # redistributed to an exact integer
    assert charges[1] < -0.5                                       # methanol O is clearly negative
    assert report["n_polar_h"] == 1                                # the O-H hydrogen
    full = system.mmState.ljParameters.__getstate__()
    assert "H.polar" in full["parameterKeys"]
    system.Energy(log=None)                                        # does not raise


def test_prepare_system_apply_native_lj_false_leaves_plain_native_lj():
    from pdynamo.dyff_toolkit import prepare_system
    system, Z = _methanol()
    prepare_system(system, apply_native_lj=False, solvent=None)
    keys = system.mmState.ljParameters.__getstate__()["parameterKeys"]
    assert "H.polar" not in keys and "OW.tip3p" not in keys
    system.Energy(log=None)
