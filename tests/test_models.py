"""Model smoke tests: octant convention, forward loss, generation validity."""
import os

import pytest
import torch

from conftest import DATA_ROOT
from foar.data import shapenetpart as sp
from foar.data.octree_dataset import collate_octrees
from foar import octree_utils as ou
from foar.models.blocks import octant_offsets
from foar.models.flat_baseline import FlatAR
from foar.models.foar import FOAR

pytestmark = pytest.mark.skipif(
    not os.path.isdir(DATA_ROOT), reason="data not extracted")


def _batch(depth=5, full_depth=2, n=4):
    paths = sp.load_split(DATA_ROOT, split="train")[:n]
    octs = []
    for p in paths:
        xyz, nrm = sp.load_pointcloud(p)
        xyz = sp.normalize(xyz)
        octs.append(ou.build_octree(xyz, nrm, depth, full_depth))
    return collate_octrees(octs)


def test_octant_offsets_match_ocnn():
    """The (x,y,z) offset we assign to octant k must equal ocnn's actual child
    coords (parent*2 + offset), else positional encoding is geometrically wrong."""
    oct = _batch(depth=4, full_depth=2, n=1)
    off = octant_offsets()
    d = 2  # a parent depth with non-empty nodes
    pcoords = ou.nonempty_octant_coords(oct, d)             # (M,3)
    # child coords from ocnn at d+1, grouped by parent (8 per parent, z-order):
    cx, cy, cz, _ = oct.xyzb(d + 1, nempty=False)
    child = torch.stack([cx, cy, cz], 1).view(-1, 8, 3)      # (nnum_nempty[d],8,3)
    expected = pcoords[:, None, :] * 2 + off[None]           # (M,8,3)
    assert torch.equal(child, expected)


@pytest.mark.parametrize("Model,kw", [
    (FlatAR, dict(dim=96, layers=2, heads=4)),
    (FOAR, dict(dim=96, layers=2, heads=4)),
])
def test_forward_loss_finite(Model, kw):
    oct = _batch(depth=5, full_depth=2, n=4)
    base = 2 - 1
    model = Model(base_depth=base, depth=5, **kw)
    out = model(oct)
    assert torch.isfinite(out["loss"]) and out["loss"].item() > 0
    out["loss"].backward()  # gradients flow
    assert 0.0 <= out["acc"].item() <= 1.0


@pytest.mark.parametrize("Model,kw", [
    (FlatAR, dict(dim=96, layers=2, heads=4)),
    (FOAR, dict(dim=96, layers=2, heads=4)),
])
def test_generate_valid(Model, kw):
    base = 2 - 1
    model = Model(base_depth=base, depth=5, **kw).eval()
    oct = model.generate(batch_size=2, device="cpu", temperature=1.0)
    assert int(oct.nnum_nempty[5]) > 0
    pts = ou.octree_to_points(oct, depth=5, n=512, seed=0)
    assert pts.shape == (512, 3)
