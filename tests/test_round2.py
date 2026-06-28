"""Round-2 features: super-resolution generate_sr + tokenizer-free leaf geometry."""
import os

import numpy as np
import pytest
import torch

from conftest import DATA_ROOT
from foar.data import shapenetpart as sp
from foar.data.octree_dataset import collate_octrees
from foar import octree_utils as ou
from foar import eval_metrics as em
from foar.models.foar import FOAR
from foar.models.flat_baseline import FlatAR

pytestmark = pytest.mark.skipif(not os.path.isdir(DATA_ROOT), reason="data missing")


def _real(depth=5, full_depth=2, n=3):
    octs = []
    for p in sp.load_split(DATA_ROOT, split="val")[:n]:
        xyz, nr = sp.load_pointcloud(p)
        octs.append(ou.build_octree(sp.normalize(xyz), nr, depth, full_depth))
    return collate_octrees(octs)


@pytest.mark.parametrize("Model,kw", [
    (FOAR, dict(dim=64, layers=2, heads=4, use_coarse_attn=True, use_global=False, use_guiding=False)),
    (FlatAR, dict(dim=64, layers=2, heads=4)),
])
def test_generate_sr_reproduces_real_at_K_equals_D(Model, kw):
    """start_depth=D teacher-forces all occupancy -> reproduces the real tree exactly."""
    real = _real(depth=5)
    m = Model(base_depth=1, depth=5, **kw).eval()
    gen = m.generate_sr(real, start_depth=5, temperature=1.0)
    for d in range(2, 6):
        assert int(gen.nnum_nempty[d]) == int(real.nnum_nempty[d])


@pytest.mark.parametrize("Model,kw", [
    (FOAR, dict(dim=64, layers=2, heads=4)),
    (FlatAR, dict(dim=64, layers=2, heads=4)),
])
def test_leaf_geometry_forward_and_generate(Model, kw):
    real = _real(depth=5)
    m = Model(base_depth=1, depth=5, use_leaf_geometry=True, **kw)
    out = m(real)
    assert "geo" in out and out["geo"] >= 0 and torch.isfinite(out["loss"])
    out["loss"].backward()
    m.eval()
    gen = m.generate(2, "cpu", 0.7)
    feat = gen.features[5]
    assert feat is not None and feat.shape == (int(gen.nnum_nempty[5]), 4)
    pos, nrm = ou.leaves_to_oriented_points(gen, 5, feat, batch_idx=0)
    assert pos.shape[1] == 3 and abs(np.linalg.norm(nrm, axis=1).mean() - 1.0) < 1e-3


def test_paired_chamfer_and_fscore():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 256, 3)).astype(np.float32)
    assert em.paired_chamfer(a, a.copy(), device="cpu") < 1e-5     # identical -> 0
    assert em.fscore(a, a.copy(), tau=0.05, device="cpu") > 0.99   # identical -> 1
