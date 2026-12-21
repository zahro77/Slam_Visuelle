"""
IMM (Interacting Multiple Model) de filtres ESKF, un par mode de vehicule.  Sans ROS.

Chaque mode est un ESKF complet (IMU + VO + ZUPT) avec son propre modele de vehicule
(eskf.VehicleMode) : par defaut "adherence" (bicyclette cinematique, faible glissement proportionnel a
l'acceleration laterale) et "derapage" (contrainte laterale relachee, dynamique non modelisee).

Cycle IMM (a chaque mesure VO, ~10-30 Hz) :
  1. probabilites de mode  mu_j ∝ c_j * exp(somme des log-vraisemblances des mesures du cycle) ;
  2. interaction : chaque filtre repart d'un melange des etats ponderes par mu_i|j (matrice de Markov) ;
  3. sortie : estimation combinee (moments) de tous les modes.
Les etats d'erreur vivent sur SO(3) : melange dans l'espace tangent du filtre le plus probable.

Meme interface que ESKF pour imu_odom_node (initialize, propagate, clone, update_*, p, v, R, ...).
"""
import numpy as np

from stereovision.eskf import ESKF, GRIP, N, SKID
from stereovision.lie import so3_exp, so3_log


class _State:
    pass


def _delta(f, ref):
    return np.concatenate([f.p - ref.p, f.v - ref.v, so3_log(ref.R.T @ f.R), f.ba - ref.ba, f.bg - ref.bg,
                           f.pc - ref.pc, so3_log(ref.Rc.T @ f.Rc)])


def _apply(dst, ref, d):
    dst.p = ref.p + d[0:3]
    dst.v = ref.v + d[3:6]
    dst.R = ref.R @ so3_exp(d[6:9])
    dst.ba = ref.ba + d[9:12]
    dst.bg = ref.bg + d[12:15]
    dst.pc = ref.pc + d[15:18]
    dst.Rc = ref.Rc @ so3_exp(d[18:21])
    dst.last_w, dst.last_a, dst.t = ref.last_w.copy(), ref.last_a.copy(), ref.t


def _snapshot(f):
    c = _State()
    for k in ('p', 'v', 'R', 'ba', 'bg', 'pc', 'Rc', 'last_w', 'last_a'):
        setattr(c, k, getattr(f, k).copy())
    c.t = f.t
    return c


def _mix(filters, w):
    """Etat (p, v, R, ...) et covariance moyens d'un ensemble de filtres ponderes par w.
    -> (copie de l'etat de reference, ecart moyen dans son espace tangent, covariance)."""
    ref = _snapshot(filters[int(np.argmax(w))])
    D = np.array([_delta(f, ref) for f in filters])
    d_mean = w @ D
    P = np.zeros((N, N))
    for wi, f, di in zip(w, filters, D):
        e = di - d_mean
        P += wi * (f.P + np.outer(e, e))
    return ref, d_mean, 0.5 * (P + P.T)


class IMMFilter:

    def __init__(self, noise=None, gravity=9.81, accel_body_derivative=False, modes=(GRIP, SKID),
                 transition=((0.99, 0.01), (0.10, 0.90)), mu0=(0.95, 0.05), mu_min=1e-3):
        self.modes = list(modes)
        self.filters = [ESKF(noise, gravity, accel_body_derivative, m) for m in self.modes]
        self.Pi = np.asarray(transition, float)
        self.mu = np.asarray(mu0, float) / np.sum(mu0)
        self.mu_min = mu_min
        self.loglik = np.zeros(len(self.modes))
        self.noise, self.gravity, self.g = self.filters[0].noise, gravity, self.filters[0].g
        self.accel_body_derivative = accel_body_derivative
        self._comb = None

    # ------------------------------------------------------------------ acces (estimation combinee)
    @property
    def initialized(self):
        return self.filters[0].initialized

    @property
    def t(self):
        return self.filters[0].t

    @t.setter
    def t(self, value):
        for f in self.filters:
            f.t = value

    def _combined(self):
        if self._comb is None:
            ref, d, P = _mix(self.filters, self.mu)
            c = _State()
            _apply(c, ref, d)
            c.P = P
            self._comb = c
        return self._comb

    p = property(lambda self: self._combined().p)
    v = property(lambda self: self._combined().v)
    R = property(lambda self: self._combined().R)
    ba = property(lambda self: self._combined().ba)
    bg = property(lambda self: self._combined().bg)
    P = property(lambda self: self._combined().P)

    def std(self):
        return np.sqrt(np.clip(np.diag(self.P), 0.0, None))

    def pose(self):
        c = self._combined()
        return c.p.copy(), c.R.copy()

    @property
    def mode_probabilities(self):
        return {m.name: float(u) for m, u in zip(self.modes, self.mu)}

    propagate_nominal = staticmethod(ESKF.propagate_nominal)

    # ------------------------------------------------------------------ filtrage
    def initialize(self, *args, **kwargs):
        for f in self.filters:
            f.initialize(*args, **kwargs)
        self._comb = None

    def propagate(self, acc, gyro, dt, extra_acc_var=0.0):
        for f in self.filters:
            f.propagate(acc, gyro, dt, extra_acc_var)
        self._comb = None

    def clone(self):
        for f in self.filters:
            f.clone()
        self._comb = None

    def inflate(self, sigma_v, sigma_att):
        for f in self.filters:
            f.inflate(sigma_v, sigma_att)
        self._comb = None

    def _each(self, method, *args, **kwargs):
        res = []
        for k, f in enumerate(self.filters):
            res.append(getattr(f, method)(*args, **kwargs))
            self.loglik[k] += f.last_loglik
        self._comb = None
        return res[int(np.argmax(self.mu))]

    def update_relative_pose(self, *args, **kwargs):
        return self._each('update_relative_pose', *args, **kwargs)

    def update_vehicle(self, *args, **kwargs):
        return self._each('update_vehicle', *args, **kwargs)

    def update_zero_velocity(self, *args, **kwargs):
        res = [f.update_zero_velocity(*args, **kwargs) for f in self.filters]   # ne discrimine pas les modes
        self._comb = None
        return res[0]

    def lateral_accel(self):
        return self.filters[int(np.argmax(self.mu))].lateral_accel()

    def cycle(self):
        """Fin d'un cycle IMM : probabilites de mode (vraisemblances accumulees), puis interaction."""
        c_bar = self.Pi.T @ self.mu                       # probabilite predite de chaque mode
        L = self.loglik - self.loglik.max()
        mu = c_bar * np.exp(L)
        mu = np.maximum(mu / mu.sum(), self.mu_min)
        self.mu = mu / mu.sum()
        self.loglik[:] = 0.0
        # interaction : etat initial de chaque filtre = melange conditionnel mu_i|j
        c_bar = self.Pi.T @ self.mu
        new = []
        for j in range(len(self.filters)):
            w = self.Pi[:, j] * self.mu / c_bar[j]
            new.append(_mix(self.filters, w))
        for f, (ref, d, P) in zip(self.filters, new):
            _apply(f, ref, d)
            f.P = P
        self._comb = None
