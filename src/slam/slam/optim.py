"""
Optimisations du SLAM (sans ROS) : ajustement de faisceaux local stereo et graphe de poses.

* BA local (comme LocalBundleAdjustment d'ORB-SLAM3) : poses des images-cles de la fenetre + points de
  carte qu'elles voient ; les autres images-cles qui voient ces points sont fixes. Observations stereo
  (u, v, u_droite) ou monoculaires (u, v), erreur ponderee par l'octave du point, perte de Huber,
  jacobiennes analytiques creuses.
* Graphe de poses (EssentialGraph / OptimizeEssentialGraph) : apres une fermeture de boucle, toutes les
  poses sont corrigees en respectant les mouvements relatifs (aretes sequentielles et de covisibilite)
  et la contrainte de boucle ; perte de Cauchy (robuste a une fausse boucle).
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from stereovision.lie import inv_T, make_T, skew, so3_exp, so3_log

HUBER_3DOF = np.sqrt(7.815)        # chi2 95 % a 3 ddl (en unites de sigma)


def levenberg_marquardt(fun, jac, x0, iterations=10, huber=None, block=1, lam0=1e-3, n_robust=None):
    """Levenberg-Marquardt creux (equations normales resolues directement), poids de Huber par IRLS
    calcules par bloc de `block` residus (une observation). Seuls les `n_robust` premiers residus
    sont robustes (les suivants, ex. facteurs odometriques, sont quadratiques). -> (x, residus)."""
    x = x0.copy()
    lam = lam0

    def split(r):
        n = len(r) if n_robust is None else n_robust
        return r[:n], r[n:]

    def weights(r):
        a, b = split(r)
        e = np.sqrt(np.sum(a.reshape(-1, block) ** 2, axis=1))
        wb = np.where(e <= huber, 1.0, huber / np.maximum(e, 1e-12))
        return np.concatenate([np.repeat(wb, block), np.ones(len(b))])

    def cost(r):
        if huber is None:
            return 0.5 * float(r @ r)
        a, b = split(r)
        e = np.sqrt(np.sum(a.reshape(-1, block) ** 2, axis=1))
        return float(np.sum(np.where(e <= huber, 0.5 * e ** 2, huber * e - 0.5 * huber ** 2))) \
            + 0.5 * float(b @ b)

    r = fun(x)
    c = cost(r)
    for _ in range(iterations):
        J = jac(x)
        if huber is not None:
            W = diags(weights(r))
            H = (J.T @ W @ J).tocsc()
            g = J.T @ (W @ r)
        else:
            H = (J.T @ J).tocsc()
            g = J.T @ r
        d = H.diagonal()
        for _ in range(8):
            dx = spsolve(H + diags(lam * np.maximum(d, 1e-9)), -g)
            x_new = x + dx
            r_new = fun(x_new)
            c_new = cost(r_new)
            if c_new < c:
                x, r, c = x_new, r_new, c_new
                lam = max(lam / 3.0, 1e-9)
                break
            lam *= 4.0
        else:
            break
        if np.max(np.abs(dx)) < 1e-7:
            break
    return x, r


# ---------------------------------------------------------------------- BA local
def bundle_adjust(poses_cw, fixed, points, obs, K, baseline, sigmas, iterations=10, rel=()):
    """poses_cw : (P, 4, 4) T_cam_monde ; fixed : (P,) bool ; points : (L, 3) monde ;
    obs : (O, 5) [index pose, index point, u, v, u_droite (NaN = mono)] ; sigmas : (O,) px ;
    rel : facteurs de mouvement relatif (odometrie / inertiel, comme le BA visuel-inertiel d'ORB-SLAM3)
          [(i, j, Z = T_monde_cam_i^-1 T_monde_cam_j, sigma_t, sigma_r [rad])].
    -> (poses optimisees, points optimises, erreur chi2 par observation)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    fb = fx * baseline
    P, L = len(poses_cw), len(points)
    opt_idx = -np.ones(P, int)
    free = np.where(~fixed)[0]
    opt_idx[free] = np.arange(len(free))
    n_pose = 6 * len(free)
    pi = obs[:, 0].astype(int)
    li = obs[:, 1].astype(int)
    meas = obs[:, 2:5]
    stereo = np.isfinite(meas[:, 2])
    w = 1.0 / sigmas
    n_obs = len(obs)
    R0, t0 = poses_cw[:, :3, :3], poses_cw[:, :3, 3]

    def unpack(x):
        R, t = R0.copy(), t0.copy()
        for k, i in enumerate(free):
            xi = x[6 * k:6 * k + 6]
            dR = so3_exp(xi[3:])
            R[i] = dR @ R0[i]
            t[i] = dR @ t0[i] + xi[:3]
        return R, t, points + x[n_pose:].reshape(L, 3)

    def project(x):
        R, t, X = unpack(x)
        Xc = np.einsum('nij,nj->ni', R[pi], X[li]) + t[pi]
        z = np.maximum(Xc[:, 2], 1e-3)
        u = fx * Xc[:, 0] / z + cx
        v = fy * Xc[:, 1] / z + cy
        return R, Xc, z, np.stack([u, v, u - fb / z], 1)

    rel = list(rel)
    n_rel = len(rel)
    Zinv = [inv_T(f[2]) for f in rel]

    def rel_res(R, t, k):
        i, j, _, st, sr = rel[k]
        Twi_inv = make_T(R[i], t[i])                    # = T_cam_i_monde
        Twj = inv_T(make_T(R[j], t[j]))
        E = Zinv[k] @ Twi_inv @ Twj
        return np.concatenate([E[:3, 3] / st, so3_log(E[:3, :3]) / sr])

    def fun(x):
        _, _, _, pr = project(x)
        r = (meas - pr) * w[:, None]
        r[~stereo, 2] = 0.0
        if not n_rel:
            return r.ravel()
        R, t, _ = unpack(x)
        return np.concatenate([r.ravel()] + [rel_res(R, t, k) for k in range(n_rel)])

    def jac(x):
        R, Xc, z, _ = project(x)
        xx, yy = Xc[:, 0], Xc[:, 1]
        Jp = np.zeros((n_obs, 3, 3))                       # d(u, v, ur) / d Xc
        Jp[:, 0, 0] = fx / z
        Jp[:, 0, 2] = -fx * xx / z ** 2
        Jp[:, 1, 1] = fy / z
        Jp[:, 1, 2] = -fy * yy / z ** 2
        Jp[:, 2, 0] = fx / z
        Jp[:, 2, 2] = -fx * (xx - baseline) / z ** 2
        Jp[~stereo, 2, :] = 0.0
        Jp *= -w[:, None, None]
        rows, cols, vals = [], [], []
        base_r = (np.arange(n_obs) * 3)[:, None, None] + np.arange(3)[None, :, None]
        # pose : dXc/drho = I, dXc/dphi = -[Xc]x
        has_pose = opt_idx[pi] >= 0
        if has_pose.any():
            Jx = np.zeros((n_obs, 3, 6))
            Jx[:, :, :3] = np.eye(3)
            Jx[:, :, 3:] = -np.array([skew(c) for c in Xc])
            Jpose = (Jp @ Jx)[has_pose]
            rr = np.broadcast_to(base_r[has_pose], Jpose.shape)
            cc = np.broadcast_to((6 * opt_idx[pi[has_pose]])[:, None, None] + np.arange(6)[None, None, :],
                                 Jpose.shape)
            rows.append(rr.ravel())
            cols.append(cc.ravel())
            vals.append(Jpose.ravel())
        # point : dXc/dX = R
        Jpt = Jp @ R[pi]
        rr = np.broadcast_to(base_r, Jpt.shape)
        cc = np.broadcast_to((n_pose + 3 * li)[:, None, None] + np.arange(3)[None, None, :], Jpt.shape)
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        vals.append(Jpt.ravel())
        # facteurs relatifs : jacobienne numerique (12 colonnes par facteur)
        h = 1e-6
        for k in range(n_rel):
            i, j = rel[k][0], rel[k][1]
            R, t, _ = unpack(x)
            r0 = rel_res(R, t, k)
            for n in (i, j):
                if opt_idx[n] < 0:
                    continue
                for a in range(6):
                    xp = x.copy()
                    xp[6 * opt_idx[n] + a] += h
                    Rp, tp, _ = unpack(xp)
                    rows.append(3 * n_obs + 6 * k + np.arange(6))
                    cols.append(np.full(6, 6 * opt_idx[n] + a))
                    vals.append((rel_res(Rp, tp, k) - r0) / h)
        return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(3 * n_obs + 6 * n_rel, n_pose + 3 * L)).tocsr()

    x, r = levenberg_marquardt(fun, jac, np.zeros(n_pose + 3 * L), iterations, HUBER_3DOF, block=3,
                               n_robust=3 * n_obs)
    R, t, X = unpack(x)
    out = poses_cw.copy()
    out[:, :3, :3] = R
    out[:, :3, 3] = t
    r = r[:3 * n_obs].reshape(n_obs, 3)
    return out, X, np.sum(r ** 2, axis=1)


# ---------------------------------------------------------------------- pose seule (stereo)
def refine_pose_stereo(T_cw, X, meas, K, baseline, sigmas, iterations=10):
    """Optimisation de la pose seule (motion-only BA d'ORB-SLAM) avec residus stereo (u, v, u_droite) :
    le residu u_droite contraint la profondeur, ce qui leve l'ambiguite lacet / translation laterale du PnP
    sur points lointains. X : (N, 3) monde fixes ; meas : (N, 3) [u, v, u_droite ou NaN] ; sigmas (N,) px.
    -> (T_cw raffinee, chi2 par observation)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    fb = fx * baseline
    stereo = np.isfinite(meas[:, 2])
    w = 1.0 / sigmas
    R0, t0 = T_cw[:3, :3], T_cw[:3, 3]
    N = len(X)

    def pose(x):
        dR = so3_exp(x[3:])
        return dR @ R0, dR @ t0 + x[:3]

    def proj(x):
        R, t = pose(x)
        Xc = X @ R.T + t
        z = np.maximum(Xc[:, 2], 1e-3)
        return Xc, z, np.stack([fx * Xc[:, 0] / z + cx, fy * Xc[:, 1] / z + cy, fx * Xc[:, 0] / z + cx - fb / z], 1)

    def fun(x):
        _, _, pr = proj(x)
        r = (meas - pr) * w[:, None]
        r[~stereo, 2] = 0.0
        return r.ravel()

    def jac(x):
        Xc, z, _ = proj(x)
        xx, yy = Xc[:, 0], Xc[:, 1]
        Jp = np.zeros((N, 3, 3))
        Jp[:, 0, 0] = fx / z
        Jp[:, 0, 2] = -fx * xx / z ** 2
        Jp[:, 1, 1] = fy / z
        Jp[:, 1, 2] = -fy * yy / z ** 2
        Jp[:, 2, 0] = fx / z
        Jp[:, 2, 2] = -fx * (xx - baseline) / z ** 2
        Jp[~stereo, 2, :] = 0.0
        Jp *= -w[:, None, None]
        Jx = np.zeros((N, 3, 6))
        Jx[:, :, :3] = np.eye(3)
        Jx[:, :, 3:] = -np.array([skew(c) for c in Xc])
        return coo_matrix((Jp @ Jx).reshape(-1, 6)).tocsr()

    x, r = levenberg_marquardt(fun, jac, np.zeros(6), iterations, HUBER_3DOF, block=3)
    R, t = pose(x)
    chi2 = np.sum(r.reshape(N, 3) ** 2, axis=1)
    # information de la pose (perturbation [rho, phi]) avec les poids de Huber finaux
    e = np.sqrt(chi2)
    wb = np.repeat(np.where(e <= HUBER_3DOF, 1.0, HUBER_3DOF / np.maximum(e, 1e-12)), 3)
    Jf = jac(x).toarray()
    info = Jf.T @ (wb[:, None] * Jf)
    return make_T(R, t), chi2, info


# ---------------------------------------------------------------------- graphe de poses
def pose_graph_optimize(poses, edges, fixed=(0,), iterations=30):
    """poses : (N, 4, 4) T_map_cam ; edges : liste (i, j, T_ij mesure = T_i^-1 T_j, sigma_t, sigma_r [rad])
    ou (i, j, T_ij, L) avec L (6, 6) racine de l'information sur [t, rot] (ex. covariance d'une boucle).
    Perturbation a droite T_i = T_i0 exp(xi_i). -> poses optimisees."""
    N = len(poses)
    fixed = set(int(f) for f in fixed)
    free = [i for i in range(N) if i not in fixed]
    col = -np.ones(N, int)
    col[free] = np.arange(len(free))
    E = len(edges)
    Ii = np.array([e[0] for e in edges])
    J = np.array([e[1] for e in edges])
    Zinv = np.array([inv_T(e[2]) for e in edges])
    Ls = np.array([np.asarray(e[3]) if len(e) == 4 else
                   np.diag([1.0 / e[3]] * 3 + [1.0 / e[4]] * 3) for e in edges])
    R0, t0 = poses[:, :3, :3], poses[:, :3, 3]

    def unpack(x):
        R, t = R0.copy(), t0.copy()
        for k, i in enumerate(free):
            xi = x[6 * k:6 * k + 6]
            t[i] = t0[i] + R0[i] @ xi[:3]
            R[i] = R0[i] @ so3_exp(xi[3:])
        return R, t

    def edge_res(Ri, ti, Rj, tj, k):
        Rij = Ri.T @ Rj
        tij = Ri.T @ (tj - ti)
        Re = Zinv[k][:3, :3] @ Rij
        te = Zinv[k][:3, :3] @ tij + Zinv[k][:3, 3]
        return Ls[k] @ np.concatenate([te, so3_log(Re)])

    def fun(x):
        R, t = unpack(x)
        return np.concatenate([edge_res(R[Ii[k]], t[Ii[k]], R[J[k]], t[J[k]], k) for k in range(E)])

    def jac(x):
        R, t = unpack(x)
        h = 1e-6
        rows, cols, vals = [], [], []
        for k in range(E):
            r0 = edge_res(R[Ii[k]], t[Ii[k]], R[J[k]], t[J[k]], k)
            for side, n in ((0, Ii[k]), (1, J[k])):
                if col[n] < 0:
                    continue
                for a in range(6):
                    Rn, tn = R[n], t[n]
                    if a < 3:
                        tn = tn + Rn[:, a] * h
                    else:
                        e = np.zeros(3)
                        e[a - 3] = h
                        Rn = Rn @ so3_exp(e)
                    if side == 0:
                        rp = edge_res(Rn, tn, R[J[k]], t[J[k]], k)
                    else:
                        rp = edge_res(R[Ii[k]], t[Ii[k]], Rn, tn, k)
                    rows.append(6 * k + np.arange(6))
                    cols.append(np.full(6, 6 * col[n] + a))
                    vals.append((rp - r0) / h)
        return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(6 * E, 6 * len(free))).tocsr()

    # perturbation a droite composee : t = t0 + R0 rho, R = R0 exp(phi) (jacobienne evaluee au point courant)
    x, r = levenberg_marquardt(fun, jac, np.zeros(6 * len(free)), iterations)
    res = r
    R, t = unpack(x)
    return np.array([make_T(R[i], t[i]) for i in range(N)]), res
