"""
Filtre de Kalman a etat d'erreur (ESKF) : IMU + mouvement relatif de l'odometrie visuelle.  Sans ROS.

Etat nominal (repere de navigation n : z vers le haut, gravite (0, 0, -g)) :
    p, v  : position / vitesse de l'IMU dans n         R : orientation IMU -> n
    ba, bg: biais accelerometre / gyrometre             pc, Rc : "clone" de la pose a la derniere image VO
Etat d'erreur (21) : [dp, dv, dtheta, dba, dbg, dpc, dthetac], dtheta en perturbation a droite.

  * Prediction a chaque echantillon IMU (240 Hz) : integration de a - ba, w - bg avec la gravite.
  * Correction VO par "clonage stochastique" : la VO mesure le mouvement relatif entre deux images
    (et non une pose absolue qui deriverait) ; on garde la pose a l'image precedente dans l'etat
    (clone) pour exprimer correctement cette mesure relative et ses correlations.
  * Contrainte non holonome (voiture) : au centre de l'essieu arriere, vitesse laterale et verticale
    nulles (pas de glissement). Rend la vitesse, le tangage et les biais observables entre images.
  * ZUPT a l'arret : vitesse nulle et vitesse de rotation nulle (-> biais gyro).
  * Test de Mahalanobis (chi2) : les mesures aberrantes sont rejetees.

Option accel_body_derivative (IMU d'Isaac Sim 5.1) : le capteur simule renvoie la derivee de la vitesse
EXPRIMEE DANS LE REPERE CAPTEUR, d(R^T v)/dt + R^T g, au lieu de la force specifique R^T (a + g) d'un vrai
accelerometre : il lui manque le terme centripete w x v_corps (0.8 m/s^2 a 8 m/s en virage de 0.1 rad/s).
Modele utilise alors : R^T (a + g) = a_mes + w x (R^T v), soit a_n = R a_mes + (R w) x v + g.
"""
from dataclasses import dataclass

import numpy as np

from stereovision.lie import skew, so3_exp, so3_log

N = 21
P_, V_, TH_, BA_, BG_, PC_, THC_ = (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15),
                                    slice(15, 18), slice(18, 21))
CHI2_99_9 = {2: 13.82, 3: 16.27, 6: 22.46}


@dataclass
class ImuNoise:
    """Densites spectrales continues (unites Kalibr)."""
    acc_noise_density: float = 1.7e-3    # m/s^2/sqrt(Hz)
    gyro_noise_density: float = 2.4e-4   # rad/s/sqrt(Hz)
    acc_random_walk: float = 3.0e-4      # m/s^3/sqrt(Hz)
    gyro_random_walk: float = 2.0e-5     # rad/s^2/sqrt(Hz)
    inflation: float = 3.0               # marge : erreurs d'echelle / alignement / filtre 50 Hz non modelises


@dataclass
class VehicleMode:
    """Modele de vehicule d'un mode (contrainte non holonome "molle" au centre de l'essieu arriere).

    Bicyclette cinematique avec glissement : vitesse laterale attendue a l'essieu arriere
    v_lat = slip_coef * a_y (a_y = v_x w_z, acceleration laterale), incertitude
    sigma_lat + sigma_lat_per_ay |a_y| (le glissement des pneus croit en virage) ; vitesse verticale nulle
    a sigma_vert pres (debattement de suspension). extra_acc_std : dynamique non modelisee ajoutee au
    bruit de prediction (mode derapage / choc)."""
    name: str = 'adherence'
    sigma_lat: float = 0.05
    sigma_lat_per_ay: float = 0.04
    sigma_vert: float = 0.07
    slip_coef: float = -0.025
    extra_acc_std: float = 0.0


GRIP = VehicleMode()
SKID = VehicleMode('derapage', sigma_lat=2.0, sigma_lat_per_ay=0.0, sigma_vert=0.3, slip_coef=0.0, extra_acc_std=3.0)


class ESKF:

    def __init__(self, noise=None, gravity=9.81, accel_body_derivative=False, mode=None):
        self.noise = noise or ImuNoise()
        self.mode = mode or GRIP
        self.last_loglik = 0.0
        self.accel_body_derivative = accel_body_derivative
        self.g = np.array([0.0, 0.0, -gravity])
        self.gravity = gravity
        self.initialized = False
        self.t = None
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.R = np.eye(3)
        self.ba = np.zeros(3)
        self.bg = np.zeros(3)
        self.pc = np.zeros(3)
        self.Rc = np.eye(3)
        self.P = np.eye(N) * 1e-6
        self.last_w = np.zeros(3)
        self.last_a = np.array([0.0, 0.0, gravity])

    # ------------------------------------------------------------------ initialisation
    def initialize(self, t, acc_mean, gyro_mean, static=True, sigma_ba=0.05, sigma_bg=None):
        """Roulis/tangage depuis l'accelerometre (vehicule immobile), lacet = 0, biais gyro = moyenne."""
        a = np.asarray(acc_mean, float)
        up = a / np.linalg.norm(a)                      # direction "haut" vue dans le repere IMU
        roll = np.arctan2(up[1], up[2])
        pitch = np.arctan2(-up[0], np.hypot(up[1], up[2]))
        cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
        Ry = np.array([[cp, 0, sp], [0, 1.0, 0], [-sp, 0, cp]])
        Rx = np.array([[1.0, 0, 0], [0, cr, -sr], [0, sr, cr]])
        self.R = Ry @ Rx
        self.p[:] = 0.0
        self.v[:] = 0.0
        self.ba[:] = 0.0
        self.bg = np.asarray(gyro_mean, float).copy() if static else np.zeros(3)
        self.pc, self.Rc = self.p.copy(), self.R.copy()
        P = np.zeros((N, N))
        P[P_, P_] = np.eye(3) * 1e-8                     # origine definie ici
        P[V_, V_] = np.eye(3) * (1e-4 if static else 1.0)
        tilt = sigma_ba / self.gravity                   # erreur d'horizontalite due au biais acc
        P[TH_, TH_] = np.diag([tilt ** 2, tilt ** 2, 1e-8])   # lacet : 0 par definition
        P[BA_, BA_] = np.eye(3) * sigma_ba ** 2
        sbg = sigma_bg if sigma_bg is not None else (1e-3 if static else 0.01)
        P[BG_, BG_] = np.eye(3) * sbg ** 2
        P[PC_, PC_] = P[P_, P_]
        P[THC_, THC_] = P[TH_, TH_]
        P[PC_, P_] = P[P_, P_]
        P[P_, PC_] = P[P_, P_]
        P[THC_, TH_] = P[TH_, TH_]
        P[TH_, THC_] = P[TH_, TH_]
        self.P = P
        self.t = t
        self.last_w = np.asarray(gyro_mean, float) - self.bg
        self.last_a = a
        self.initialized = True

    # ------------------------------------------------------------------ prediction
    def propagate(self, acc, gyro, dt, extra_acc_var=0.0):
        """extra_acc_var : variance (m/s^2)^2 d'acceleration non modelisee sur ce pas (choc, vibration)."""
        if dt <= 0:
            return
        n = self.noise
        a = np.asarray(acc, float) - self.ba
        w = np.asarray(gyro, float) - self.bg
        R = self.R
        F = np.eye(N)
        k = n.inflation ** 2
        q = np.zeros(N)
        if self.accel_body_derivative:
            vb = R.T @ self.v
            a_sf = a + np.cross(w, vb)                    # force specifique reconstituee (repere IMU)
            F[V_, V_] += R @ skew(w) @ R.T * dt
            F[V_, TH_] = (-R @ skew(a_sf) + R @ skew(w) @ skew(vb)) * dt
            F[V_, BG_] = R @ skew(vb) * dt
            q[V_] = k * (n.gyro_noise_density * np.linalg.norm(vb)) ** 2 * dt   # bruit gyro via w x v
        else:
            a_sf = a
            F[V_, TH_] = -R @ skew(a) * dt
        acc_n = R @ a_sf + self.g
        self.p = self.p + self.v * dt + 0.5 * acc_n * dt * dt
        self.v = self.v + acc_n * dt
        self.R = R @ so3_exp(w * dt)
        F[P_, V_] = np.eye(3) * dt
        F[V_, BA_] = -R * dt
        F[TH_, TH_] = so3_exp(-w * dt)
        F[TH_, BG_] = -np.eye(3) * dt
        extra = extra_acc_var + self.mode.extra_acc_std ** 2
        q[V_] += k * n.acc_noise_density ** 2 * dt + extra * dt * dt
        q[TH_] = k * n.gyro_noise_density ** 2 * dt
        q[BA_] = k * n.acc_random_walk ** 2 * dt
        q[BG_] = k * n.gyro_random_walk ** 2 * dt
        self.P = F @ self.P @ F.T + np.diag(q)
        self.last_w, self.last_a = w, np.asarray(acc, float)
        if self.t is not None:
            self.t += dt

    @staticmethod
    def propagate_nominal(p, v, R, ba, bg, acc, gyro, dt, g, accel_body_derivative=False):
        """Propagation sans covariance (sortie haute frequence a partir de l'etat filtre)."""
        a = np.asarray(acc, float) - ba
        w = np.asarray(gyro, float) - bg
        if accel_body_derivative:
            a = a + np.cross(w, R.T @ v)
        acc_n = R @ a + g
        p = p + v * dt + 0.5 * acc_n * dt * dt
        v = v + acc_n * dt
        R = R @ so3_exp(w * dt)
        return p, v, R

    # ------------------------------------------------------------------ correction generique
    def _update(self, r, H, Rm, gate_dof=None):
        S = H @ self.P @ H.T + Rm
        Si = np.linalg.inv(S)
        d2 = float(r @ Si @ r)
        _, logdet = np.linalg.slogdet(2 * np.pi * S)
        self.last_loglik = -0.5 * (d2 + logdet)              # log-vraisemblance de la mesure (IMM)
        if gate_dof is not None and d2 > CHI2_99_9[gate_dof]:
            return False, d2
        K = self.P @ H.T @ Si
        dx = K @ r
        I_KH = np.eye(N) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ Rm @ K.T          # forme de Joseph (stable)
        self.P = 0.5 * (self.P + self.P.T)
        self._inject(dx)
        return True, d2

    def _inject(self, dx):
        self.p = self.p + dx[P_]
        self.v = self.v + dx[V_]
        self.R = self.R @ so3_exp(dx[TH_])
        self.ba = self.ba + dx[BA_]
        self.bg = self.bg + dx[BG_]
        self.pc = self.pc + dx[PC_]
        self.Rc = self.Rc @ so3_exp(dx[THC_])

    def inflate(self, sigma_v, sigma_att):
        """Le filtre se declare incertain (vitesse, roulis/tangage, lacet) : reprise apres un evenement
        non modelise (choc), pour que les mesures suivantes le recalent au lieu d'etre rejetees."""
        self.P[V_, V_] += np.eye(3) * sigma_v ** 2
        self.P[TH_, TH_] += np.eye(3) * sigma_att ** 2

    # ------------------------------------------------------------------ mesures
    def clone(self):
        """Memorise la pose courante (instant d'une image VO) pour la prochaine mesure relative."""
        self.pc, self.Rc = self.p.copy(), self.R.copy()
        J = np.eye(N)
        J[PC_, :] = 0.0
        J[PC_, P_] = np.eye(3)
        J[THC_, :] = 0.0
        J[THC_, TH_] = np.eye(3)
        self.P = J @ self.P @ J.T

    def update_relative_pose(self, R_meas, t_meas, cov, gate=True):
        """Mouvement relatif de l'IMU entre le clone et maintenant : x_clone = R_meas x_now + t_meas.
        cov : 6x6 (translation, rotation). -> (accepte, distance de Mahalanobis^2)."""
        Rc = self.Rc
        R_hat = Rc.T @ self.R
        t_hat = Rc.T @ (self.p - self.pc)
        r = np.concatenate([np.asarray(t_meas, float) - t_hat, so3_log(R_hat.T @ R_meas)])
        H = np.zeros((6, N))
        H[0:3, P_] = Rc.T
        H[0:3, PC_] = -Rc.T
        H[0:3, THC_] = skew(t_hat)
        H[3:6, TH_] = np.eye(3)
        H[3:6, THC_] = -R_hat.T
        return self._update(r, H, np.asarray(cov, float), 6 if gate else None)

    def update_nonholonomic(self, r_point, sigma_lat=0.1, sigma_vert=0.1, gate=True):
        """Vitesse laterale (y) et verticale (z) nulles au point r_point (repere IMU) du vehicule."""
        w = self.last_w
        vb = self.R.T @ self.v
        vpt = vb + np.cross(w, r_point)
        r = -vpt[1:3]
        Hf = np.zeros((3, N))
        Hf[:, V_] = self.R.T
        Hf[:, TH_] = skew(vb)
        Hf[:, BG_] = skew(r_point)
        return self._update(r, Hf[1:3], np.diag([sigma_lat ** 2, sigma_vert ** 2]), 2 if gate else None)

    def lateral_accel(self):
        """Acceleration laterale courante a_y = v_x w_z (repere IMU = axes de base_link)."""
        vb = self.R.T @ self.v
        return float(vb[0] * self.last_w[2])

    def update_vehicle(self, r_point, gate=True):
        """Contrainte du modele de vehicule de ce filtre (voir VehicleMode) au point r_point (repere IMU)."""
        m = self.mode
        w = self.last_w
        vb = self.R.T @ self.v
        ay = float(vb[0] * w[2])
        vpt = vb + np.cross(w, r_point)
        r = np.array([m.slip_coef * ay - vpt[1], -vpt[2]])
        Hf = np.zeros((3, N))
        Hf[:, V_] = self.R.T
        Hf[:, TH_] = skew(vb)
        Hf[:, BG_] = skew(r_point)
        s_lat = m.sigma_lat + m.sigma_lat_per_ay * abs(ay)
        return self._update(r, Hf[1:3], np.diag([s_lat ** 2, m.sigma_vert ** 2]), 2 if gate else None)

    def update_zero_velocity(self, gyro_mean, sigma_v=0.01, sigma_w=2e-3):
        """ZUPT : vehicule immobile -> v = 0 et gyro moyen = biais gyro."""
        r = np.concatenate([-self.v, np.asarray(gyro_mean, float) - self.bg])
        H = np.zeros((6, N))
        H[0:3, V_] = np.eye(3)
        H[3:6, BG_] = np.eye(3)
        return self._update(r, H, np.diag([sigma_v ** 2] * 3 + [sigma_w ** 2] * 3), None)

    # ------------------------------------------------------------------ acces
    def pose(self):
        return self.p.copy(), self.R.copy()

    def std(self):
        return np.sqrt(np.clip(np.diag(self.P), 0.0, None))
