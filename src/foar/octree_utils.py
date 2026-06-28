"""Octree primitives shared by both generators.

Key fact (ocnn): for depths d >= full_depth, ``nnum[d+1] == 8 * nnum_nempty[d]``;
the 8 children of each non-empty parent are 8 contiguous rows (z-order) at depth
``d+1``. So the per-parent child-occupancy is::

    (octree.children[d+1] >= 0).view(-1, 8)        # (nnum_nempty[d], 8)

and a per-octant tensor ``Z`` of shape (nnum_nempty[d], 8, C) scatters to the
non-empty children at depth d+1 by the SAME mask::

    H_next = Z.reshape(-1, C)[octree.children[d+1] >= 0]   # (nnum_nempty[d+1], C)

This alignment is the recursion's parent->child context hand-off and is verified
in tests/test_foar_context_maps.py.
"""
from __future__ import annotations

import numpy as np
import torch

import ocnn
from ocnn.octree import Octree, Points


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #
def build_octree(
    xyz: np.ndarray | torch.Tensor,
    normals: np.ndarray | torch.Tensor,
    depth: int,
    full_depth: int,
    device: str | torch.device = "cpu",
) -> Octree:
    """Build a single (merged, neighbor-constructed) octree from a point cloud.

    xyz must already be inside [-1, 1]^3.
    """
    if isinstance(xyz, np.ndarray):
        xyz = torch.from_numpy(np.ascontiguousarray(xyz)).float()
    if isinstance(normals, np.ndarray):
        normals = torch.from_numpy(np.ascontiguousarray(normals)).float()
    normals = torch.nn.functional.normalize(normals, dim=1)
    pc = Points(xyz, normals)
    pc.clip(min=-1.0, max=1.0)  # in-place; drops out-of-box points, returns a mask
    octree = Octree(depth=depth, full_depth=full_depth)
    octree.build_octree(pc)
    octree = ocnn.octree.merge_octrees([octree])
    octree.construct_all_neigh()
    return octree.to(device)


def merge_octrees(octrees: list[Octree], device: str | torch.device = "cpu") -> Octree:
    """Merge a list of single-sample octrees into a batched octree."""
    octree = ocnn.octree.merge_octrees(octrees)
    octree.construct_all_neigh()
    return octree.to(device)


# --------------------------------------------------------------------------- #
# Occupancy targets and per-node attributes
# --------------------------------------------------------------------------- #
def child_occupancy(octree: Octree, d: int) -> torch.Tensor:
    """(nnum_nempty[d], 8) {0,1}: which of each non-empty parent's children exist."""
    occ = (octree.children[d + 1] >= 0).view(-1, 8).long()
    assert occ.shape[0] == int(octree.nnum_nempty[d]), (
        occ.shape, int(octree.nnum_nempty[d]))
    return occ


def occupancy_targets(octree: Octree, base_depth: int, depth: int) -> dict[int, torch.Tensor]:
    """Per parent-depth d in [base_depth, depth-1] -> (nnum_nempty[d], 8) occupancy.

    ``base_depth`` is the coarsest *parent* level; it must be a fully-dense,
    fully-non-empty level (i.e. ``full_depth - 1`` for an octree built with
    ocnn ``full_depth``). The recursion then predicts the occupancy of levels
    ``base_depth+1 .. depth``.
    """
    return {d: child_occupancy(octree, d) for d in range(base_depth, depth)}


def nonempty_octant_coords(octree: Octree, d: int) -> torch.Tensor:
    """(nnum_nempty[d], 3) integer voxel coords of non-empty nodes at depth d."""
    x, y, z, _ = octree.xyzb(d, nempty=True)
    return torch.stack([x, y, z], dim=1).long()


def nonempty_batch_id(octree: Octree, d: int) -> torch.Tensor:
    """(nnum_nempty[d],) batch index per non-empty node at depth d."""
    return octree.batch_id(d, nempty=True).long()


def leaf_geometry_targets(octree: Octree, depth: int) -> torch.Tensor:
    """(nnum_nempty[depth], 4) per-leaf [unit normal(3), signed displacement(1)],
    the tokenizer-free surface target (ocnn 'ND' feature)."""
    return octree.get_input_feature("ND", nempty=True)


def leaves_to_oriented_points(octree: Octree, depth: int, signal: torch.Tensor,
                              batch_idx: int = 0):
    """Decode predicted per-leaf (normal, displacement) -> sub-voxel oriented points.

    signal: (nnum_nempty[depth], 4) = [n(3), disp(1)]. Returns (pos[M,3], nrm[M,3])
    in [-1,1] for one batch element. Surface point = voxel_center + disp*normal.
    """
    import torch.nn.functional as F

    x, y, z, b = octree.xyzb(depth, nempty=True)
    center = torch.stack([x, y, z], dim=1).float() + 0.5     # voxel center, [0,2^d]
    n = F.normalize(signal[:, :3], dim=1)
    disp = signal[:, 3:4]
    surf = center + disp * n                                  # sub-voxel surface point
    surf = surf / (2 ** depth) * 2.0 - 1.0                    # -> [-1,1]
    sel = (b == batch_idx)
    return surf[sel].cpu().numpy(), n[sel].cpu().numpy()


def new_gen_octree(depth: int, base_depth: int, batch_size: int,
                   device: str | torch.device = "cpu") -> Octree:
    """Empty octree, dense & fully non-empty up to ``base_depth`` — the start of
    generation (parents at ``base_depth`` predict level ``base_depth+1``)."""
    return ocnn.octree.init_octree(depth, base_depth, batch_size, device)


def grow_and_split(octree: Octree, occ8: torch.Tensor, parent_depth: int) -> torch.Tensor:
    """Grow level ``parent_depth+1`` and mark occupancy from per-octant bits.

    occ8: (nnum_nempty[parent_depth], 8) {0,1}. Returns the split mask used at
    ``parent_depth+1`` (so callers can scatter contexts with the same mask).
    """
    octree.octree_grow(parent_depth + 1)
    split = occ8.reshape(-1).int()
    octree.octree_split(split, parent_depth + 1)
    return split.bool()


def scatter_child_contexts(Z: torch.Tensor, octree: Octree, d: int) -> torch.Tensor:
    """Gather per-octant contexts Z (n_d, 8, C) to the non-empty children at d+1.

    Returns (nnum_nempty[d+1], C), aligned to the non-empty node order at d+1.
    """
    C = Z.shape[-1]
    mask = (octree.children[d + 1] >= 0)
    return Z.reshape(-1, C)[mask]


# --------------------------------------------------------------------------- #
# Export: octree -> points / voxels / mesh
# --------------------------------------------------------------------------- #
def octree_to_points(octree: Octree, depth: int, n: int = 2048, batch_idx: int = 0,
                     jitter: float = 0.0, seed: int | None = None) -> np.ndarray:
    """Sample n points from occupied leaf voxel centers at `depth` for one batch
    element, in [-1, 1]^3."""
    x, y, z, b = octree.xyzb(depth, nempty=True)
    xyz = torch.stack([x, y, z], dim=1).float()
    scale = 2 ** depth
    xyz = (xyz + 0.5) / scale * 2.0 - 1.0  # voxel center -> [-1,1]
    xyz = xyz.cpu().numpy()
    bnp = b.cpu().numpy()
    xyz = xyz[bnp == batch_idx]
    rng = np.random.default_rng(seed)
    if len(xyz) == 0:
        return np.zeros((n, 3), np.float32)
    if jitter > 0:
        xyz = xyz + rng.normal(0, jitter / scale, xyz.shape).astype(np.float32)
    idx = rng.choice(len(xyz), n, replace=len(xyz) < n)
    return xyz[idx].astype(np.float32)


def octree_to_points_clean(octree: Octree, depth: int, n: int = 2048,
                           batch_idx: int = 0, seed: int | None = None) -> np.ndarray:
    """Like octree_to_points but keeps only the LARGEST 26-connected component of
    the occupancy grid (removes floating speckle). Fair cleanup applied to both
    generated and reference shapes (real shapes are connected -> ~no-op)."""
    from scipy import ndimage

    grid = octree_to_voxel_grid(octree, depth, batch_idx)  # (R,R,R) {0,1}
    if grid.sum() == 0:
        return np.zeros((n, 3), np.float32)
    lab, k = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    if k > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        grid = (lab == sizes.argmax()).astype(np.float32)
    coords = np.argwhere(grid > 0).astype(np.float32)  # (M,3) in [0,R)
    R = 2 ** depth
    xyz = (coords + 0.5) / R * 2.0 - 1.0
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xyz), n, replace=len(xyz) < n)
    return xyz[idx].astype(np.float32)


def octree_points_all(octree: Octree, depth: int, n: int = 2048,
                      seed: int | None = None, clean: bool = True) -> np.ndarray:
    """(B, n, 3) point clouds, one per batch element of a batched octree."""
    B = octree.batch_size
    fn = octree_to_points_clean if clean else octree_to_points
    return np.stack([fn(octree, depth, n, batch_idx=i,
                        seed=(None if seed is None else seed + i))
                     for i in range(B)])


def octree_to_voxel_grid(octree: Octree, depth: int, batch_idx: int = 0) -> np.ndarray:
    """Dense occupancy grid (R,R,R) at `depth` for one batch element."""
    occ = (octree.children[depth] >= 0).float().unsqueeze(1)  # (nnum,1)
    vox = ocnn.nn.octree2voxel(occ, octree, depth, nempty=False)  # (B,R,R,R,1)
    return vox[batch_idx, ..., 0].cpu().numpy()


def octree_to_smooth_mesh(octree: Octree, depth: int, signal, batch_idx: int = 0,
                          poisson_depth: int = 8):
    """Screened-Poisson mesh from predicted per-leaf oriented points (verts in
    [-1,1]). Requires open3d (set LD_LIBRARY_PATH to a libGL dir if headless)."""
    import open3d as o3d

    pos, nrm = leaves_to_oriented_points(octree, depth, signal, batch_idx)
    if len(pos) < 8:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pos.astype(np.float64))
    pcd.normals = o3d.utility.Vector3dVector(nrm.astype(np.float64))
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=poisson_depth, scale=1.1)
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.03))
    return np.asarray(mesh.vertices), np.asarray(mesh.triangles)


def octree_to_mesh(octree: Octree, depth: int, batch_idx: int = 0):
    """Marching-cubes mesh (verts, faces) from the occupancy grid; verts in [-1,1]."""
    from skimage import measure

    grid = octree_to_voxel_grid(octree, depth, batch_idx)
    if grid.max() < 0.5:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    # pad to close boundary surfaces
    grid = np.pad(grid, 1, mode="constant")
    verts, faces, _, _ = measure.marching_cubes(grid, level=0.5)
    R = 2 ** depth
    verts = (verts - 1.0) / R * 2.0 - 1.0  # undo pad + [0,R]->[-1,1]
    return verts.astype(np.float32), faces.astype(np.int64)
