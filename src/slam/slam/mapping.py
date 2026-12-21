"""
Cartes du SLAM (sans ROS), reconstruites a partir des nuages des images-cles et de leurs poses optimisees
(donc corrigees apres chaque fermeture de boucle).

  * Nuage 3D : fusion en voxels (moyenne des points et des couleurs par voxel).
  * Grille d'occupation 2D (sol = plan z = 0 du repere map) : pour chaque image-cle, balayage polaire
    (1 degre) des points du nuage : l'obstacle le plus proche (hauteur grid_min..grid_max) marque une
    cellule occupee, les cellules traversees jusqu'a lui (ou jusqu'au sol vu le plus loin) sont libres.
    Occupation = log-odds cumulees.
"""
import numpy as np


def voxel_map(clouds, voxel):
    """clouds : liste (T_map_cam, points camera (N, 3), rgb (N, 3) ou None) -> (points (M, 3), rgb (M, 3))."""
    P, C = [], []
    for T, pts, rgb in clouds:
        if pts is None or len(pts) == 0:
            continue
        P.append(pts @ T[:3, :3].T + T[:3, 3])
        C.append(rgb if rgb is not None else np.full((len(pts), 3), 200, np.uint8))
    if not P:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    P = np.vstack(P)
    C = np.vstack(C).astype(np.float64)
    key = np.floor(P / voxel).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.zeros((len(cnt), 3))
    col = np.zeros((len(cnt), 3))
    for k in range(3):
        out[:, k] = np.bincount(inv, P[:, k]) / cnt
        col[:, k] = np.bincount(inv, C[:, k]) / cnt
    return out.astype(np.float32), col.astype(np.uint8)


class VoxelMap:
    """Carte de voxels incrementale (moyenne des points et couleurs par voxel). add() par image-cle en
    quelques ms ; rebuild() complet apres une fermeture de boucle (poses corrigees)."""

    def __init__(self, voxel=0.2, capacity=1 << 16):
        self.voxel = voxel
        self.index = {}
        self.sum = np.zeros((capacity, 3))
        self.col = np.zeros((capacity, 3))
        self.cnt = np.zeros(capacity)
        self.n = 0

    def clear(self):
        self.index.clear()
        self.sum[:] = 0.0
        self.col[:] = 0.0
        self.cnt[:] = 0.0
        self.n = 0

    def _grow(self, need):
        cap = len(self.cnt)
        if need <= cap:
            return
        while cap < need:
            cap *= 2
        for name in ('sum', 'col'):
            a = np.zeros((cap, 3))
            a[:self.n] = getattr(self, name)[:self.n]
            setattr(self, name, a)
        c = np.zeros(cap)
        c[:self.n] = self.cnt[:self.n]
        self.cnt = c

    def add(self, T, pts, rgb=None):
        if pts is None or len(pts) == 0:
            return
        P = pts @ T[:3, :3].T + T[:3, 3]
        C = rgb.astype(np.float64) if rgb is not None else np.full((len(P), 3), 200.0)
        keys, inv = np.unique(np.floor(P / self.voxel).astype(np.int64), axis=0, return_inverse=True)
        inv = inv.ravel()
        idx = np.empty(len(keys), np.int64)
        self._grow(self.n + len(keys))
        for i, k in enumerate(map(tuple, keys)):
            j = self.index.get(k)
            if j is None:
                j = self.index[k] = self.n
                self.n += 1
            idx[i] = j
        tgt = idx[inv]
        np.add.at(self.sum, tgt, P)
        np.add.at(self.col, tgt, C)
        np.add.at(self.cnt, tgt, 1.0)

    def rebuild(self, clouds):
        self.clear()
        for T, pts, rgb in clouds:
            self.add(T, pts, rgb)

    def arrays(self):
        """-> (points (M, 3) float32, rgb (M, 3) uint8)."""
        c = self.cnt[:self.n, None]
        return (self.sum[:self.n] / c).astype(np.float32), (self.col[:self.n] / c).astype(np.uint8)


class OccupancyGrid2D:

    L_OCC, L_FREE, L_MIN, L_MAX = 0.85, -0.4, -2.0, 3.5

    def __init__(self, resolution=0.25, min_height=0.3, max_height=2.5, max_range=25.0):
        self.res, self.hmin, self.hmax, self.max_range = resolution, min_height, max_height, max_range

    def build(self, clouds):
        """-> (grille int8 [-1 inconnu, 0..100], origine (x, y) du coin bas-gauche, resolution)."""
        scans = []
        for T, pts, _ in clouds:
            if pts is None or len(pts) == 0:
                continue
            Pw = pts @ T[:3, :3].T + T[:3, 3]
            o = T[:2, 3]
            d = Pw[:, :2] - o
            r = np.hypot(d[:, 0], d[:, 1])
            ang = np.round(np.degrees(np.arctan2(d[:, 1], d[:, 0]))).astype(int) % 360
            z = Pw[:, 2]
            obst = (z > self.hmin) & (z < self.hmax) & (r < self.max_range)
            ground = (z <= self.hmin) & (r < self.max_range)
            r_obs = np.full(360, np.inf)
            np.minimum.at(r_obs, ang[obst], r[obst])
            r_gnd = np.zeros(360)
            np.maximum.at(r_gnd, ang[ground], r[ground])
            scans.append((o, r_obs, r_gnd))
        if not scans:
            return None, None, self.res
        allx = [o[0] for o, _, _ in scans]
        ally = [o[1] for o, _, _ in scans]
        x0 = min(allx) - self.max_range - 1
        y0 = min(ally) - self.max_range - 1
        W = int((max(allx) + self.max_range + 1 - x0) / self.res) + 1
        H = int((max(ally) + self.max_range + 1 - y0) / self.res) + 1
        L = np.zeros((H, W), np.float32)
        th = np.radians(np.arange(360))
        cs, sn = np.cos(th), np.sin(th)
        for o, r_obs, r_gnd in scans:
            hit = np.isfinite(r_obs)
            r_free = np.where(hit, r_obs - self.res, r_gnd)
            n_s = int(self.max_range / self.res)
            s = np.arange(n_s) * self.res
            m = s[None, :] < r_free[:, None]
            xs = o[0] + cs[:, None] * s[None, :]
            ys = o[1] + sn[:, None] * s[None, :]
            ix = ((xs[m] - x0) / self.res).astype(int)
            iy = ((ys[m] - y0) / self.res).astype(int)
            free = np.zeros((H, W), bool)
            free[iy, ix] = True
            L[free] += self.L_FREE
            hx = ((o[0] + cs[hit] * r_obs[hit] - x0) / self.res).astype(int)
            hy = ((o[1] + sn[hit] * r_obs[hit] - y0) / self.res).astype(int)
            occ = np.zeros((H, W), bool)
            occ[hy, hx] = True
            L[occ] += self.L_OCC
            np.clip(L, self.L_MIN, self.L_MAX, out=L)
        grid = np.full((H, W), -1, np.int8)
        known = L != 0
        grid[known] = (100.0 / (1.0 + np.exp(-L[known]))).astype(np.int8)
        return grid, (x0, y0), self.res
