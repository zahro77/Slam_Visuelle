"""Modele longitudinal d'une voiture a boite automatique (sans ROS ni Qt).

Le modele transforme les commandes du conducteur (accelerateur, frein, volant,
levier P/R/N/D/S, frein d'urgence) en une consigne Ackermann (vitesse, angle de
braquage) envoyee a l'Action Graph d'Isaac Sim, qui la convertit en vitesses de
roues / angles de direction pour le SUV articule.

Elements simules :
  * moteur : courbe de couple, ralenti, zone rouge, inertie du regime ;
  * convertisseur de couple : multiplication de couple au demarrage, "creep" en D/R ;
  * boite auto 6 rapports : lois de passage dependant de la charge (kick-down),
    mode S (passages plus hauts, frein moteur plus fort, accelerateur plus vif),
    interruption de couple pendant le passage ;
  * resistances : aerodynamique, roulement, frein moteur, freins ;
  * levier : P et R seulement a l'arret, sortie de P pied sur le frein ;
  * frein d'urgence (Espace) : deceleration maximale jusqu'a l'arret complet.
"""
import math
from dataclasses import dataclass, field

G = 9.81

P, R, N, D, S = "P", "R", "N", "D", "S"
SELECTOR_ORDER = (P, R, N, D, S)


@dataclass
class VehicleParams:
    mass: float = 1950.0                 # kg (voiture + passagers)
    wheel_radius: float = 0.3272         # m (rayon des roues du SUV)
    max_steer: float = 0.50              # rad, angle "roue virtuelle" (Ackermann)
    steer_speed_ref: float = 30.0        # m/s : a cette vitesse le braquage max est divise par 2
    wheelbase: float = 2.568             # m
    max_lateral_accel: float = 10.5      # m/s2 (~1.07 g) : "ESP", sous l'adherence (mu = 1.3)
    max_steer_rate: float = 1.2          # rad/s : vitesse max de la cremaillere (butee en ~0.4 s)
    # cercle d'adherence (ABS + ESP) : freinage + virage <= grip_accel ; le virage est
    # prioritaire, le freinage prend le reste -> la voiture tourne encore en freinant fort
    grip_accel: float = 12.3             # m/s2 (~1.25 g : pneus sport mu 1.3, 4 x 2100 N.m)
    # moteur
    peak_torque: float = 320.0           # N.m (plat de 1500 a 4000 tr/min, ~185 ch)
    idle_rpm: float = 800.0
    redline_rpm: float = 6500.0
    stall_rpm: float = 2400.0            # regime max convertisseur bloque (pied au plancher a l'arret)
    torque_curve: tuple = ((0.0, 0.5), (0.23, 1.0), (0.62, 1.0), (1.0, 0.6))
    engine_lag: float = 8.0              # 1/s, inertie du regime
    engine_brake_coeff: float = 0.025    # N.m par tr/min sans accelerateur
    # transmission
    gear_ratios: tuple = (4.2, 2.5, 1.7, 1.25, 1.0, 0.8)
    reverse_ratio: float = 3.3
    final_drive: float = 3.6
    efficiency: float = 0.90
    tc_max_multiplication: float = 1.7
    shift_time_d: float = 0.35           # s
    shift_time_s: float = 0.20
    creep_accel: float = 0.6             # m/s2 de "creep" a l'arret en D/R
    creep_speed: float = 1.8             # m/s (~6.5 km/h)
    # resistances
    cd_a: float = 0.95                   # Cd * surface frontale (m2)
    air_density: float = 1.2
    rolling_coeff: float = 0.012
    max_brake_decel: float = 12.0        # m/s2, pedale a fond (pneus sport)
    traction_coeff: float = 1.2          # adherence max en motricite (4 roues motrices)
    emergency_decel: float = 12.3        # m/s2, frein d'urgence (limite d'adherence)
    # limiteur de vitesse (touche L) : crans en km/h, puis desactive ; la GUI demarre au 1er cran
    limiter_steps: tuple = (50.0, 70.0, 90.0)
    limiter_cut_band: float = 1.5        # m/s : marge de coupure progressive de l'accelerateur
    limiter_decel: float = 3.0           # m/s2 : freinage doux en cas de depassement
    # securite levier
    shift_standstill_kmh: float = 3.0    # P et R autorises en dessous de cette vitesse
    # recalage sur la vitesse mesuree (odometrie Isaac) : ecart max tolere
    max_model_error: float = 1.5         # m/s


@dataclass
class Telemetry:
    speed: float = 0.0          # m/s (consigne, signee)
    speed_kmh: float = 0.0
    rpm: float = 800.0
    gear: int = 0               # -1 = R, 0 = N/P, 1..6
    selector: str = P
    throttle: float = 0.0       # ouverture effective apres cartographie
    brake: float = 0.0
    steering_angle: float = 0.0  # rad
    accel: float = 0.0          # m/s2
    shifting: bool = False
    emergency: bool = False
    message: str = ""


@dataclass
class Powertrain:
    p: VehicleParams = field(default_factory=VehicleParams)

    def __post_init__(self):
        self.v = 0.0
        self.rpm = self.p.idle_rpm
        self.selector = P
        self.gear = 1
        self.shift_timer = 0.0
        self.since_shift = 10.0
        self.emergency = False
        self.message = ""
        self._accel = 0.0
        self.steer = 0.0
        self.speed_limit_kmh = None          # km/h ; la GUI l'active a 50 au demarrage

    # ------------------------------------------------------------------ limiteur
    def cycle_limiter(self):
        """Cran suivant du limiteur (50 -> 70 -> 90 -> desactive -> 50). Retourne le message."""
        steps = list(self.p.limiter_steps) + [None]
        i = steps.index(self.speed_limit_kmh) if self.speed_limit_kmh in steps else -1
        self.speed_limit_kmh = steps[(i + 1) % len(steps)]
        if self.speed_limit_kmh is None:
            self.message = "Limiteur desactive"
        else:
            self.message = f"Limiteur {self.speed_limit_kmh:.0f} km/h"
        return self.message

    # ------------------------------------------------------------------ levier
    def request_selector(self, target, brake_pedal, measured_speed=None):
        """Change la position du levier. Retourne (ok, message)."""
        if target not in SELECTOR_ORDER or target == self.selector:
            return False, ""
        v = self.v if measured_speed is None else measured_speed
        kmh = abs(v) * 3.6
        if self.selector == P and brake_pedal < 0.15:
            return self._msg(False, "Appuyez sur le frein (fleche bas) pour quitter P")
        if target == P and kmh > self.p.shift_standstill_kmh:
            return self._msg(False, "Arretez le vehicule avant de passer en P")
        if target == R and v > self.p.shift_standstill_kmh / 3.6:
            return self._msg(False, "Arretez le vehicule avant de passer en R")
        if target in (D, S) and v < -self.p.shift_standstill_kmh / 3.6:
            return self._msg(False, "Arretez le vehicule avant de passer en marche avant")
        self.selector = target
        if target in (D, S) and self.gear < 1:
            self.gear = 1
        if target in (D, S):
            self.gear = max(1, self._best_gear(abs(self.v), 0.3))
        return self._msg(True, f"Levier en {target}")

    def _msg(self, ok, text):
        self.message = text
        return ok, text

    # ------------------------------------------------------------------ urgence
    def trigger_emergency(self):
        self.emergency = True
        self.message = "FREIN D'URGENCE"

    def release_emergency(self):
        if self.emergency and abs(self.v) < 0.15:
            self.emergency = False
            self.message = "Frein d'urgence relache"
            return True
        return False

    # ------------------------------------------------------------------ outils
    def _total_ratio(self, gear):
        if gear < 0:
            return self.p.reverse_ratio * self.p.final_drive
        return self.p.gear_ratios[gear - 1] * self.p.final_drive

    def _wheel_rpm_in_gear(self, speed_abs, gear):
        return speed_abs / self.p.wheel_radius * self._total_ratio(gear) * 60.0 / (2.0 * math.pi)

    def _torque_curve(self, rpm):
        x = max(0.0, min(1.0, rpm / self.p.redline_rpm))
        pts = self.p.torque_curve
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x <= x1:
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return pts[-1][1]

    def _shift_map(self, throttle, braking):
        """Regimes (tr/min) de montee / descente en fonction de la charge."""
        if self.selector == S:
            up = 3200.0 + 2800.0 * throttle
            down = 1800.0 + 1400.0 * throttle + (800.0 if braking else 0.0)
        else:
            up = 1700.0 + 4100.0 * throttle
            down = 1100.0 + 1900.0 * throttle
        return min(up, self.p.redline_rpm - 300.0), down

    def _best_gear(self, speed_abs, throttle):
        up, down = self._shift_map(throttle, False)
        target = 0.5 * (up + down)
        best = 1
        for g in range(1, len(self.p.gear_ratios) + 1):
            if self._wheel_rpm_in_gear(speed_abs, g) >= down:
                best = g
            if abs(self._wheel_rpm_in_gear(speed_abs, g) - target) < abs(
                    self._wheel_rpm_in_gear(speed_abs, best) - target):
                best = g
        return best

    def _tcu(self, dt, throttle, braking):
        """Boite automatique : decide des passages de rapports."""
        self.since_shift += dt
        if self.shift_timer > 0.0:
            return
        min_interval = 0.4 if self.selector == S else 0.8
        if self.since_shift < min_interval:
            return
        n = len(self.p.gear_ratios)
        up, down = self._shift_map(throttle, braking)
        speed = abs(self.v)
        rpm_now = self._wheel_rpm_in_gear(speed, self.gear)
        if self.gear < n and rpm_now > up and self._wheel_rpm_in_gear(speed, self.gear + 1) > down + 150.0:
            self._shift(self.gear + 1)
        elif self.gear > 1 and rpm_now < down and \
                self._wheel_rpm_in_gear(speed, self.gear - 1) < min(up, self.p.redline_rpm - 400.0):
            self._shift(self.gear - 1)

    def _shift(self, new_gear):
        self.gear = new_gear
        self.shift_timer = self.p.shift_time_s if self.selector == S else self.p.shift_time_d
        self.since_shift = 0.0

    # ------------------------------------------------------------------ pas de simulation
    def step(self, dt, throttle_pedal, brake_pedal, steer_input, measured_speed=None):
        p = self.p
        throttle_pedal = max(0.0, min(1.0, throttle_pedal))
        brake_pedal = max(0.0, min(1.0, brake_pedal))
        steer_input = max(-1.0, min(1.0, steer_input))
        if self.emergency:
            throttle_pedal, brake_pedal = 0.0, 1.0

        # cartographie accelerateur : douce en D, vive en S
        if self.selector == S:
            throttle = throttle_pedal ** 0.7
        elif self.selector in (D, R):
            throttle = throttle_pedal ** 1.5
        else:
            throttle = throttle_pedal

        v_limit = None
        if self.speed_limit_kmh is not None and self.selector in (D, S):
            v_limit = self.speed_limit_kmh / 3.6
            throttle *= max(0.0, min(1.0, (v_limit - self.v) / p.limiter_cut_band))

        if self.selector in (D, S):
            direction, gear = 1.0, self.gear
            self._tcu(dt, throttle, brake_pedal > 0.2)
            gear = self.gear
        elif self.selector == R:
            direction, gear = -1.0, -1
        else:
            direction, gear = 0.0, 0

        if self.shift_timer > 0.0:
            self.shift_timer = max(0.0, self.shift_timer - dt)

        speed_abs = abs(self.v)
        # ---------------- regime moteur
        if gear != 0:
            wheel_rpm = self._wheel_rpm_in_gear(speed_abs, gear)
            tc_rpm = p.idle_rpm + throttle * (p.stall_rpm - p.idle_rpm)   # convertisseur qui glisse
            rpm_target = max(wheel_rpm, tc_rpm)
        else:
            wheel_rpm = 0.0
            rpm_target = p.idle_rpm + throttle * (p.redline_rpm - p.idle_rpm) * 0.95  # moteur libre
        self.rpm += (rpm_target - self.rpm) * min(1.0, p.engine_lag * dt)
        self.rpm = max(p.idle_rpm * 0.95, min(p.redline_rpm, self.rpm))

        # ---------------- force motrice
        f_drive = 0.0
        if gear != 0:
            torque = throttle * p.peak_torque * self._torque_curve(self.rpm)
            if self.rpm >= p.redline_rpm - 1.0:
                torque = 0.0                                            # rupteur
            slip = max(0.0, 1.0 - wheel_rpm / max(self.rpm, 1.0))
            tc_mult = 1.0 + (p.tc_max_multiplication - 1.0) * slip
            if self.shift_timer > 0.0:
                torque *= 0.3                                           # coupure pendant le passage
            f_drive = direction * torque * tc_mult * self._total_ratio(gear) * p.efficiency / p.wheel_radius
            # creep du convertisseur (pied leve, voiture qui avance seule au pas)
            creep = p.mass * p.creep_accel * max(0.0, 1.0 - speed_abs / p.creep_speed)
            f_drive += direction * creep * (1.0 - throttle)
            f_max = p.traction_coeff * p.mass * G                   # limite d'adherence
            f_drive = max(-f_max, min(f_max, f_drive))

        # ---------------- forces resistantes (toujours opposees au mouvement)
        decel = p.emergency_decel if self.emergency else p.max_brake_decel
        # cercle d'adherence : le virage consomme une partie du grip, le freinage prend le reste
        a_lat = self.v * self.v * math.tan(abs(self.steer)) / p.wheelbase
        decel = min(decel, math.sqrt(max(p.grip_accel ** 2 - a_lat ** 2, (0.3 * decel) ** 2)))
        f_brake = brake_pedal * decel * p.mass
        if v_limit is not None and self.v > v_limit + 0.3:
            over = min(1.0, (self.v - v_limit) / 2.0)
            f_brake = max(f_brake, p.mass * p.limiter_decel * over)
        f_roll = p.rolling_coeff * p.mass * G
        f_aero = 0.5 * p.air_density * p.cd_a * self.v * self.v
        f_engine_brake = 0.0
        if gear != 0 and throttle < 0.05 and wheel_rpm > p.idle_rpm:
            f_engine_brake = p.engine_brake_coeff * wheel_rpm * self._total_ratio(gear) / p.wheel_radius
        if self.selector == P:
            f_brake = max(f_brake, p.max_brake_decel * p.mass)          # verrou de parking

        f_res = f_brake + f_roll + f_aero + f_engine_brake
        if speed_abs < 1e-3:
            if abs(f_drive) > f_brake + f_roll:
                a = (f_drive - math.copysign(f_brake + f_roll, f_drive)) / p.mass
            else:
                a = 0.0
            v_new = self.v + a * dt
        else:
            a = (f_drive - math.copysign(f_res, self.v)) / p.mass
            v_new = self.v + a * dt
            if v_new * self.v < 0.0 and not (f_drive * v_new > 0.0 and abs(f_drive) > f_brake + f_roll):
                v_new = 0.0                                             # les freins arretent, ne font pas reculer
        # recalage sur la vitesse reelle (voiture bloquee par un obstacle, pente...)
        if measured_speed is not None:
            err = v_new - measured_speed
            if abs(err) > p.max_model_error:
                v_new = measured_speed + math.copysign(p.max_model_error, err)
        self._accel = (v_new - self.v) / dt if dt > 0 else 0.0
        self.v = v_new
        if self.emergency and abs(self.v) < 0.05:
            self.v = 0.0

        # ---------------- direction : moins de braquage a haute vitesse
        # vitesse la plus defavorable : modele ou mesure (le modele peut etre en avance)
        v_ref = abs(self.v)
        if measured_speed is not None:
            v_ref = max(v_ref, abs(measured_speed))
        limit = p.max_steer / (1.0 + (v_ref / p.steer_speed_ref) ** 2)
        # limiteur d'acceleration laterale : v^2 * tan(angle) / empattement <= a_lat max
        v2 = v_ref * v_ref
        if v2 > 1e-3:
            limit = min(limit, math.atan(p.max_lateral_accel * p.wheelbase / v2))
        target = steer_input * limit
        rate = p.max_steer_rate * dt
        self.steer += max(-rate, min(rate, target - self.steer))
        steer = self.steer

        return Telemetry(
            speed=self.v, speed_kmh=self.v * 3.6, rpm=self.rpm,
            gear=(gear if self.selector in (D, S) else (-1 if self.selector == R else 0)),
            selector=self.selector, throttle=throttle, brake=brake_pedal, steering_angle=steer,
            accel=self._accel, shifting=self.shift_timer > 0.0, emergency=self.emergency,
            message=self.message)
