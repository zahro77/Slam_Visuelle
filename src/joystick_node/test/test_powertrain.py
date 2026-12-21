"""Tests du modele de groupe motopropulseur (sans ROS)."""
import math

from joystick_node.powertrain import D, N, R, S, Powertrain

DT = 0.01


def drive(pt, seconds, throttle=0.0, brake=0.0, steer=0.0):
    tel = None
    for _ in range(int(seconds / DT)):
        tel = pt.step(DT, throttle, brake, steer)
    return tel


def to_drive(pt, mode=D):
    assert pt.request_selector(mode, brake_pedal=1.0)[0]


def time_to_kmh(pt, kmh, throttle=1.0, limit=60.0):
    t = 0.0
    while pt.v * 3.6 < kmh and t < limit:
        pt.step(DT, throttle, 0.0, 0.0)
        t += DT
    return t


def test_leaving_park_needs_brake():
    pt = Powertrain()
    ok, msg = pt.request_selector(D, brake_pedal=0.0)
    assert not ok and "frein" in msg
    assert pt.request_selector(D, brake_pedal=0.5)[0]


def test_park_holds_car():
    pt = Powertrain()
    tel = drive(pt, 2.0, throttle=1.0)
    assert tel.speed == 0.0
    assert tel.rpm > 5000          # le moteur monte dans les tours au neutre / P


def test_creep_in_drive():
    pt = Powertrain()
    to_drive(pt)
    tel = drive(pt, 8.0)
    assert 4.0 < tel.speed_kmh < 8.0


def test_acceleration_0_100():
    pt = Powertrain()
    to_drive(pt)
    t = time_to_kmh(pt, 100.0)
    assert 7.0 < t < 12.0, t       # SUV de ~350 N.m
    assert pt.gear >= 3


def test_sport_mode_is_quicker_and_revs_higher():
    pd, ps = Powertrain(), Powertrain()
    to_drive(pd, D)
    to_drive(ps, S)
    td = time_to_kmh(pd, 50.0, throttle=0.5)
    ts = time_to_kmh(ps, 50.0, throttle=0.5)
    assert ts < td
    assert ps.rpm > pd.rpm


def test_light_throttle_upshifts_early():
    pt = Powertrain()
    to_drive(pt)
    tel = drive(pt, 15.0, throttle=0.25)
    assert tel.gear >= 3
    assert tel.rpm < 3000


def test_top_speed_reasonable():
    pt = Powertrain()
    to_drive(pt)
    tel = drive(pt, 120.0, throttle=1.0)
    assert 180.0 < tel.speed_kmh < 240.0, tel.speed_kmh


def test_braking_distance_from_100():
    pt = Powertrain()
    to_drive(pt)
    time_to_kmh(pt, 100.0)
    dist = 0.0
    while pt.v > 0.0:
        pt.step(DT, 0.0, 1.0, 0.0)
        dist += pt.v * DT
    assert 25.0 < dist < 38.0, dist     # pneus sport (~1.25 g)


def test_emergency_stops_and_stays_stopped():
    pt = Powertrain()
    to_drive(pt)
    time_to_kmh(pt, 50.0)
    pt.trigger_emergency()
    t = 0.0
    while pt.v > 0.0:
        pt.step(DT, 1.0, 0.0, 0.0)    # meme pied sur l'accelerateur
        t += DT
    assert t < 1.8, t
    tel = drive(pt, 2.0, throttle=1.0)
    assert tel.speed == 0.0 and tel.emergency
    assert pt.release_emergency()
    assert drive(pt, 1.0, throttle=0.5).speed > 0.0


def test_reverse_only_when_stopped():
    pt = Powertrain()
    to_drive(pt)
    time_to_kmh(pt, 20.0)
    ok, msg = pt.request_selector(R, brake_pedal=1.0)
    assert not ok and "Arretez" in msg
    while pt.v > 0.0:
        pt.step(DT, 0.0, 1.0, 0.0)
    assert pt.request_selector(R, brake_pedal=1.0)[0]
    tel = drive(pt, 3.0, throttle=0.5)
    assert tel.speed < -1.0 and tel.gear == -1


def test_neutral_coasts():
    pt = Powertrain()
    to_drive(pt)
    time_to_kmh(pt, 60.0)
    assert pt.request_selector(N, brake_pedal=0.0)[0]
    v0 = pt.v
    tel = drive(pt, 3.0, throttle=1.0)     # accelerateur sans effet au neutre
    assert 0.0 < tel.speed < v0


def test_steering_reduced_at_speed():
    pt = Powertrain()
    to_drive(pt)
    low = drive(pt, 1.5, steer=1.0).steering_angle
    drive(pt, 1.5, steer=0.0)
    time_to_kmh(pt, 90.0)
    high = drive(pt, 1.5, throttle=0.4, steer=1.0).steering_angle
    assert high < 0.6 * low


def test_measured_speed_limits_model_drift():
    pt = Powertrain()
    to_drive(pt)
    for _ in range(500):
        tel = pt.step(DT, 1.0, 0.0, 0.0, measured_speed=0.0)   # voiture bloquee contre un mur
    assert tel.speed <= pt.p.max_model_error + 1e-6


def test_lateral_acceleration_is_limited_in_turns():
    pt = Powertrain()
    to_drive(pt)
    for kmh in (30.0, 50.0, 90.0):
        time_to_kmh(pt, kmh)
        tel = drive(pt, 1.5, throttle=0.3, steer=1.0)      # braquage a fond
        v = abs(tel.speed)
        a_lat = v * v * math.tan(abs(tel.steering_angle)) / pt.p.wheelbase
        assert a_lat <= pt.p.max_lateral_accel + 0.2, (kmh, a_lat)
        drive(pt, 2.0, throttle=0.3, steer=0.0)


def test_steering_rate_is_limited():
    pt = Powertrain()
    to_drive(pt)
    tel = pt.step(DT, 0.0, 0.0, 1.0)
    assert tel.steering_angle <= pt.p.max_steer_rate * DT + 1e-9


def test_braking_in_a_turn_keeps_steering():
    """Cercle d'adherence : en virage, le freinage cede le grip deja pris par le virage."""
    pt = Powertrain()
    to_drive(pt)
    time_to_kmh(pt, 40.0)
    tel = drive(pt, 1.5, throttle=0.25, steer=1.0)
    steer_before = abs(tel.steering_angle)
    v0 = pt.v
    tel = pt.step(DT, 0.0, 1.0, 1.0)
    decel = (v0 - pt.v) / DT
    a_lat = pt.v ** 2 * math.tan(abs(tel.steering_angle)) / pt.p.wheelbase
    assert abs(tel.steering_angle) >= 0.95 * steer_before
    assert math.hypot(decel, a_lat) <= pt.p.grip_accel + 0.6, (decel, a_lat)


def test_speed_limiter_holds_speed():
    pt = Powertrain()
    to_drive(pt)
    pt.speed_limit_kmh = 50.0
    drive(pt, 20.0, throttle=1.0)
    assert 46.0 < pt.v * 3.6 <= 51.0, pt.v * 3.6


def test_speed_limiter_brakes_when_lowered():
    pt = Powertrain()
    to_drive(pt)
    pt.speed_limit_kmh = 90.0
    time_to_kmh(pt, 85.0)
    pt.cycle_limiter()                      # 90 -> desactive
    assert pt.speed_limit_kmh is None
    pt.cycle_limiter()                      # -> 50
    assert pt.speed_limit_kmh == 50.0
    drive(pt, 15.0, throttle=1.0)
    assert pt.v * 3.6 <= 51.0, pt.v * 3.6
