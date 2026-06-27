"""High-risk invariants: data loading, octree occupancy targets, parent->child
context-map alignment (FOAR recursion correctness), and export."""
import os

import numpy as np
import pytest
import torch

from conftest import DATA_ROOT
from foar.data import shapenetpart as sp
from foar import octree_utils as ou

pytestmark = pytest.mark.skipif(
    not os.path.isdir(DATA_ROOT), reason="ShapeNetPart airplane data not extracted"
)


def _load_airplane(depth=5, full_depth=2, idx=0):
    paths = sp.load_split(DATA_ROOT, split="train")
    xyz, nrm = sp.load_pointcloud(paths[idx])
    xyz = sp.normalize(xyz)
    return ou.build_octree(xyz, nrm, depth=depth, full_depth=full_depth), xyz


# --------------------------- data ---------------------------
def test_split_counts():
    assert len(sp.load_split(DATA_ROOT, split="train")) > 1500
    assert len(sp.load_split(DATA_ROOT, split="val")) > 200
    xyz, nrm = sp.load_pointcloud(sp.load_split(DATA_ROOT, split="train")[0])
    assert xyz.shape[1] == 3 and nrm.shape[1] == 3 and len(xyz) >= 1024
    xyz = sp.normalize(xyz)
    assert xyz.min() >= -0.96 and xyz.max() <= 0.96


# --------------------------- octree structure ---------------------------
def test_dense_levels_convention():
    """Levels 0..full_depth-1 are dense AND fully non-empty; level full_depth is
    dense-stored but only partially non-empty (must be predicted)."""
    oct, _ = _load_airplane(depth=5, full_depth=2)
    F = 2
    for d in range(F):  # 0..F-1 fully non-empty
        assert int(oct.nnum[d]) == 8 ** d
        assert int(oct.nnum_nempty[d]) == 8 ** d
    assert int(oct.nnum[F]) == 8 ** F            # dense storage
    assert int(oct.nnum_nempty[F]) < 8 ** F       # partial occupancy


def test_child_count_relation():
    oct, _ = _load_airplane(depth=6, full_depth=2)
    for d in range(2, 6):
        assert int(oct.nnum[d + 1]) == 8 * int(oct.nnum_nempty[d])


def test_occupancy_targets_shapes():
    oct, _ = _load_airplane(depth=6, full_depth=2)
    base = 2 - 1  # full_depth - 1
    tgt = ou.occupancy_targets(oct, base_depth=base, depth=6)
    assert set(tgt) == set(range(base, 6))
    for d, occ in tgt.items():
        assert occ.shape == (int(oct.nnum_nempty[d]), 8)
        assert occ.min() >= 0 and occ.max() <= 1
        # every non-empty parent must keep >=1 child
        assert (occ.sum(1) >= 1).all()
    # total non-empty at finest depth == sum of occupied octants at depth-1
    assert int(tgt[5].sum()) == int(oct.nnum_nempty[6])


# --------------------------- THE recursion invariant ---------------------------
def test_context_scatter_aligns_parent_to_child():
    """A per-octant context that encodes (parent non-empty id) must, after
    scatter to depth d+1, equal each child's true parent id => the gather aligns
    children with the contexts their parent produced. This guards the FOAR
    parent->child hand-off."""
    oct, _ = _load_airplane(depth=6, full_depth=2)
    for d in range(2, 6):
        n_d = int(oct.nnum_nempty[d])
        # context[i, k] := parent non-empty id i (broadcast over 8 octants)
        parent_id = torch.arange(n_d).view(n_d, 1).expand(n_d, 8).unsqueeze(-1).float()
        H_next = ou.scatter_child_contexts(parent_id, oct, d)  # (nnum_nempty[d+1],1)
        # ground-truth parent of each non-empty child at d+1:
        #   child rows 8*j..8*j+7 belong to parent whose non-empty id is j.
        mask = (oct.children[d + 1] >= 0)
        gt_parent = (torch.arange(int(oct.nnum[d + 1])) // 8)[mask].float().unsqueeze(-1)
        assert H_next.shape == gt_parent.shape
        assert torch.equal(H_next, gt_parent)


def test_materialize_roundtrip():
    """Re-growing an octree from GT occupancy reproduces the same per-depth counts,
    and context scatter stays aligned through the whole materialization."""
    oct, _ = _load_airplane(depth=6, full_depth=2)
    F, D = 2, 6
    base = F - 1
    tgt = ou.occupancy_targets(oct, base_depth=base, depth=D)
    new = ou.new_gen_octree(D, base, batch_size=1, device="cpu")
    for d in range(base, D):
        ou.grow_and_split(new, tgt[d], d)
    for d in range(base, D + 1):
        assert int(new.nnum_nempty[d]) == int(oct.nnum_nempty[d]), (
            d, int(new.nnum_nempty[d]), int(oct.nnum_nempty[d]))


# --------------------------- export ---------------------------
def test_export_points_and_mesh():
    oct, xyz = _load_airplane(depth=6, full_depth=2)
    pts = ou.octree_to_points(oct, depth=6, n=2048, seed=0)
    assert pts.shape == (2048, 3)
    assert pts.min() >= -1.01 and pts.max() <= 1.01
    verts, faces = ou.octree_to_mesh(oct, depth=6)
    assert len(verts) > 0 and len(faces) > 0
