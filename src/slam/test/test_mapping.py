"""Cartes du SLAM : voxels incrementaux et grille d'occupation 2D."""
import numpy as np

from slam.mapping import OccupancyGrid2D, VoxelMap, voxel_map
from stereovision.lie import make_T, so3_exp


def _clouds(seed=0, n=5):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        T = make_T(so3_exp([0, 0, 0.1 * k]), [k, 0.5 * k, 0])
        out.append((T, rng.uniform(-5, 5, (2000, 3)).astype(np.float32), rng.integers(0, 255, (2000, 3), np.uint8)))
    return out


def test_incremental_voxel_map_matches_batch():
    cl = _clouds()
    v = VoxelMap(0.5, capacity=16)                              # force les agrandissements
    for c in cl:
        v.add(*c)
    P, C = v.arrays()
    P2, C2 = voxel_map(cl, 0.5)
    assert len(P) == len(P2)
    o1, o2 = np.lexsort(P.T), np.lexsort(P2.T)
    assert np.allclose(P[o1], P2[o2], atol=1e-4)
    assert np.abs(C[o1].astype(int) - C2[o2].astype(int)).max() <= 1
    v.rebuild(cl[:2])
    assert len(v.arrays()[0]) == len(voxel_map(cl[:2], 0.5)[0])


def test_occupancy_grid_wall_and_free_space():
    # camera optique (z avant) tournee pour regarder +x du repere map (z haut) ; mur a x = 10 m
    R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    T = make_T(R, [0, 0, 1.0])
    y, z = np.meshgrid(np.linspace(-3, 3, 60), np.linspace(-1.0, 2.0, 40))
    wall_map = np.c_[np.full(y.size, 10.0), y.ravel(), z.ravel()]
    gx, gy = np.meshgrid(np.linspace(1, 9.5, 40), np.linspace(-3, 3, 30))
    ground_map = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    pts_map = np.vstack([wall_map, ground_map])
    pts_cam = (pts_map - T[:3, 3]) @ R
    g, origin, res = OccupancyGrid2D(0.25, 0.3, 2.5, 25.0).build([(T, pts_cam, None)])

    def cell(x, yy):
        return g[int((yy - origin[1]) / res), int((x - origin[0]) / res)]
    assert cell(10.05, 0.0) > 50                               # mur occupe
    assert 0 <= cell(5.0, 0.0) < 50                            # libre devant
    assert cell(-10.0, 0.0) == -1                              # inconnu derriere la camera
