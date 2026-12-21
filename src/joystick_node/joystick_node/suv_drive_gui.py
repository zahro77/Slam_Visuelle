#!/usr/bin/env python3
"""Interface Qt de conduite du SUV de Slam_City (Isaac Sim).

Clavier (la fenetre doit avoir le focus) :
    Fleche haut     accelerateur (progressif tant qu'on appuie)
    Fleche bas      frein (progressif)
    Fleche gauche   braquer a gauche   /   Fleche droite   braquer a droite
    Espace          FREIN D'URGENCE (arret immediat, verrouille jusqu'a l'arret ;
                    se relache a l'arret avec Fleche haut ou Espace)
    P R N D S       levier de vitesses (P / R seulement a l'arret,
                    sortie de P pied sur le frein)
    L               limiteur de vitesse : 50 -> 70 -> 90 km/h -> desactive (50 au demarrage)

ROS 2 :
    publie   /suv/ackermann_cmd  (ackermann_msgs/AckermannDriveStamped)  -> Action Graph Isaac
    souscrit /suv/odom           (nav_msgs/Odometry)                     <- Action Graph Isaac
"""
import math
import sys

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from PyQt5 import QtCore, QtGui, QtWidgets
from rclpy.node import Node

from joystick_node.powertrain import D, N, P, R, S, SELECTOR_ORDER, Powertrain

TICK_MS = 10            # 100 Hz : dynamique du modele
PUBLISH_EVERY = 2       # 50 Hz : commande Ackermann

# vitesse des "pedales" clavier (unite / s)
THROTTLE_UP, THROTTLE_DOWN = 1.2, 2.5
BRAKE_UP, BRAKE_DOWN, BRAKE_INITIAL = 5.0, 4.0, 0.4    # frein a fond en ~0.12 s
STEER_RATE, STEER_RETURN = 2.5, 2.5                    # volant en butee en 0.4 s

KEY_SELECTOR = {QtCore.Qt.Key_P: P, QtCore.Qt.Key_R: R, QtCore.Qt.Key_N: N,
                QtCore.Qt.Key_D: D, QtCore.Qt.Key_S: S}
DRIVE_KEYS = {QtCore.Qt.Key_Up, QtCore.Qt.Key_Down, QtCore.Qt.Key_Left,
              QtCore.Qt.Key_Right, QtCore.Qt.Key_Space, QtCore.Qt.Key_L} | set(KEY_SELECTOR)

BG = QtGui.QColor("#15171c")
PANEL = QtGui.QColor("#1f232b")
FG = QtGui.QColor("#e8eaed")
DIM = QtGui.QColor("#7d8590")
ACCENT = QtGui.QColor("#4fc3f7")
GREEN = QtGui.QColor("#66bb6a")
RED = QtGui.QColor("#ef5350")
ORANGE = QtGui.QColor("#ffa726")


# ============================================================== ROS
class SuvRosNode(Node):
    def __init__(self):
        super().__init__("suv_drive_gui")
        self.declare_parameter("cmd_topic", "/suv/ackermann_cmd")
        self.declare_parameter("odom_topic", "/suv/odom")
        self.declare_parameter("frame_id", "base_link")
        cmd_topic = self.get_parameter("cmd_topic").value
        odom_topic = self.get_parameter("odom_topic").value
        self.frame_id = self.get_parameter("frame_id").value
        self.pub = self.create_publisher(AckermannDriveStamped, cmd_topic, 10)
        self.create_subscription(Odometry, odom_topic, self._on_odom, 10)
        self.measured_speed = None
        self.last_odom = None
        self.get_logger().info(f"commande -> {cmd_topic} | odometrie <- {odom_topic}")

    def _on_odom(self, msg):
        self.measured_speed = msg.twist.twist.linear.x
        self.last_odom = self.get_clock().now()

    def odom_fresh(self):
        if self.last_odom is None:
            return False
        return (self.get_clock().now() - self.last_odom).nanoseconds < 0.5e9

    def publish(self, speed, steering_angle, accel=0.0):
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.drive.speed = float(speed)
        msg.drive.steering_angle = float(steering_angle)
        msg.drive.acceleration = float(accel)
        self.pub.publish(msg)


# ============================================================== widgets
class Gauge(QtWidgets.QWidget):
    """Cadran a aiguille (compteur / compte-tours)."""

    def __init__(self, title, unit, vmax, major, minor, red_from=None, scale_div=1.0, parent=None):
        super().__init__(parent)
        self.title, self.unit, self.vmax = title, unit, vmax
        self.major, self.minor, self.red_from, self.scale_div = major, minor, red_from, scale_div
        self.value = 0.0
        self.big_text = "0"
        self.setMinimumSize(260, 260)

    def set_value(self, value, big_text=None):
        self.value = value
        self.big_text = big_text if big_text is not None else f"{value:.0f}"
        self.update()

    def _angle(self, v):
        return 225.0 - 270.0 * max(0.0, min(1.0, v / self.vmax))   # degres, 0 = 3h, sens trigo

    def paintEvent(self, _):
        qp = QtGui.QPainter(self)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        side = min(self.width(), self.height())
        qp.translate(self.width() / 2, self.height() / 2)
        qp.scale(side / 300.0, side / 300.0)
        # fond
        qp.setPen(QtCore.Qt.NoPen)
        qp.setBrush(PANEL)
        qp.drawEllipse(QtCore.QPointF(0, 0), 145, 145)
        rect = QtCore.QRectF(-125, -125, 250, 250)
        qp.setPen(QtGui.QPen(QtGui.QColor("#2c313a"), 10, cap=QtCore.Qt.FlatCap))
        qp.drawArc(rect, int(-45 * 16), int(270 * 16))
        if self.red_from is not None:
            a0 = self._angle(self.vmax)
            a1 = self._angle(self.red_from)
            qp.setPen(QtGui.QPen(RED, 10, cap=QtCore.Qt.FlatCap))
            qp.drawArc(rect, int(a0 * 16), int((a1 - a0) * 16))
        # arc de valeur
        a_val = self._angle(self.value)
        col = RED if (self.red_from is not None and self.value >= self.red_from) else ACCENT
        qp.setPen(QtGui.QPen(col, 10, cap=QtCore.Qt.FlatCap))
        qp.drawArc(rect, int(a_val * 16), int((225.0 - a_val) * 16))
        # graduations
        font = QtGui.QFont("Sans", 11)
        qp.setFont(font)
        v = 0.0
        while v <= self.vmax + 1e-6:
            a = math.radians(self._angle(v))
            is_major = abs(round(v / self.major) * self.major - v) < 1e-6
            r0 = 100 if is_major else 108
            qp.setPen(QtGui.QPen(FG if is_major else DIM, 2.5 if is_major else 1.2))
            qp.drawLine(QtCore.QPointF(r0 * math.cos(a), -r0 * math.sin(a)),
                        QtCore.QPointF(116 * math.cos(a), -116 * math.sin(a)))
            if is_major:
                qp.setPen(DIM)
                txt = f"{v / self.scale_div:.0f}"
                qp.drawText(QtCore.QRectF(84 * math.cos(a) - 20, -84 * math.sin(a) - 10, 40, 20),
                            QtCore.Qt.AlignCenter, txt)
            v += self.minor
        # aiguille
        a = math.radians(a_val)
        qp.setPen(QtGui.QPen(ORANGE, 4, cap=QtCore.Qt.RoundCap))
        qp.drawLine(QtCore.QPointF(-14 * math.cos(a), 14 * math.sin(a)),
                    QtCore.QPointF(110 * math.cos(a), -110 * math.sin(a)))
        qp.setBrush(ORANGE)
        qp.setPen(QtCore.Qt.NoPen)
        qp.drawEllipse(QtCore.QPointF(0, 0), 8, 8)
        # textes
        qp.setPen(FG)
        qp.setFont(QtGui.QFont("Sans", 30, QtGui.QFont.Bold))
        qp.drawText(QtCore.QRectF(-90, 30, 180, 44), QtCore.Qt.AlignCenter, self.big_text)
        qp.setPen(DIM)
        qp.setFont(QtGui.QFont("Sans", 11))
        qp.drawText(QtCore.QRectF(-90, 72, 180, 20), QtCore.Qt.AlignCenter, self.unit)
        qp.drawText(QtCore.QRectF(-90, 92, 180, 20), QtCore.Qt.AlignCenter, self.title)


class GearDisplay(QtWidgets.QWidget):
    """Levier P R N D S + rapport engage."""
    selector_clicked = QtCore.pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.selector, self.gear, self.shifting = P, 0, False
        self.setMinimumSize(170, 260)

    def set_state(self, selector, gear, shifting):
        self.selector, self.gear, self.shifting = selector, gear, shifting
        self.update()

    def _letter_rects(self):
        w = self.width()
        top = 150
        return {s: QtCore.QRectF(w / 2 - 80 + i * 32, top, 30, 40) for i, s in enumerate(SELECTOR_ORDER)}

    def mousePressEvent(self, ev):
        for s, r in self._letter_rects().items():
            if r.contains(QtCore.QPointF(ev.pos())):
                self.selector_clicked.emit(s)

    def paintEvent(self, _):
        qp = QtGui.QPainter(self)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        w = self.width()
        qp.setPen(QtCore.Qt.NoPen)
        qp.setBrush(PANEL)
        qp.drawRoundedRect(QtCore.QRectF(w / 2 - 80, 10, 160, 130), 14, 14)
        big = self.selector
        if self.selector in (D, S):
            big = f"{self.selector}{self.gear}"
        qp.setPen(ORANGE if self.shifting else FG)
        qp.setFont(QtGui.QFont("Sans", 54, QtGui.QFont.Bold))
        qp.drawText(QtCore.QRectF(w / 2 - 80, 15, 160, 95), QtCore.Qt.AlignCenter, big)
        qp.setPen(DIM)
        qp.setFont(QtGui.QFont("Sans", 10))
        sub = {P: "Parking", R: "Marche arriere", N: "Neutre", D: "Drive", S: "Sport"}[self.selector]
        qp.drawText(QtCore.QRectF(w / 2 - 80, 105, 160, 24), QtCore.Qt.AlignCenter, sub)
        qp.setFont(QtGui.QFont("Sans", 16, QtGui.QFont.Bold))
        for s, r in self._letter_rects().items():
            active = s == self.selector
            qp.setPen(QtCore.Qt.NoPen)
            qp.setBrush(ACCENT if active else PANEL)
            qp.drawRoundedRect(r, 6, 6)
            qp.setPen(BG if active else DIM)
            qp.drawText(r, QtCore.Qt.AlignCenter, s)


class PedalBar(QtWidgets.QWidget):
    def __init__(self, label, color, parent=None):
        super().__init__(parent)
        self.label, self.color, self.value = label, color, 0.0
        self.setMinimumSize(60, 150)

    def set_value(self, v):
        self.value = max(0.0, min(1.0, v))
        self.update()

    def paintEvent(self, _):
        qp = QtGui.QPainter(self)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        bar = QtCore.QRectF(w / 2 - 14, 8, 28, h - 40)
        qp.setPen(QtCore.Qt.NoPen)
        qp.setBrush(PANEL)
        qp.drawRoundedRect(bar, 6, 6)
        fill = QtCore.QRectF(bar.left(), bar.bottom() - bar.height() * self.value, bar.width(),
                             bar.height() * self.value)
        qp.setBrush(self.color)
        qp.drawRoundedRect(fill, 6, 6)
        qp.setPen(DIM)
        qp.setFont(QtGui.QFont("Sans", 9))
        qp.drawText(QtCore.QRectF(0, h - 30, w, 14), QtCore.Qt.AlignCenter, self.label)
        qp.drawText(QtCore.QRectF(0, h - 16, w, 14), QtCore.Qt.AlignCenter, f"{self.value * 100:.0f} %")


class SteeringWheel(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.input, self.angle = 0.0, 0.0
        self.setMinimumSize(150, 150)

    def set_value(self, steer_input, wheel_angle_rad):
        self.input, self.angle = steer_input, wheel_angle_rad
        self.update()

    def paintEvent(self, _):
        qp = QtGui.QPainter(self)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        side = min(self.width(), self.height() - 20)
        qp.save()
        qp.translate(self.width() / 2, side / 2 + 2)
        qp.scale(side / 140.0, side / 140.0)
        qp.rotate(-self.input * 450.0)           # volant : 1.25 tour de butee a butee / 2
        qp.setPen(QtGui.QPen(FG, 9))
        qp.setBrush(QtCore.Qt.NoBrush)
        qp.drawEllipse(QtCore.QPointF(0, 0), 58, 58)
        qp.setPen(QtGui.QPen(FG, 7))
        qp.drawLine(QtCore.QPointF(-56, 4), QtCore.QPointF(56, 4))
        qp.drawLine(QtCore.QPointF(0, 4), QtCore.QPointF(0, 56))
        qp.setPen(QtGui.QPen(ORANGE, 7))
        qp.drawLine(QtCore.QPointF(-4, -62), QtCore.QPointF(4, -62))
        qp.restore()
        qp.setPen(DIM)
        qp.setFont(QtGui.QFont("Sans", 9))
        qp.drawText(QtCore.QRectF(0, self.height() - 18, self.width(), 16), QtCore.Qt.AlignCenter,
                    f"roues {math.degrees(self.angle):+.1f} deg")


# ============================================================== fenetre
class DriveWindow(QtWidgets.QWidget):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self.pt = Powertrain()
        self.pt.speed_limit_kmh = self.pt.p.limiter_steps[0]    # limiteur 50 km/h au demarrage
        self.keys = set()
        self.throttle = self.brake = self.steer = 0.0
        self.tick_count = 0
        self.last_tel = None

        self.setWindowTitle("SUV - Slam City : conduite")
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        pal = self.palette()
        pal.setColor(QtGui.QPalette.Window, BG)
        pal.setColor(QtGui.QPalette.WindowText, FG)
        self.setPalette(pal)
        self.setAutoFillBackground(True)

        self.speedo = Gauge("VITESSE", "km/h", 220, 20, 10)
        self.tacho = Gauge("REGIME", "x1000 tr/min", 7000, 1000, 500, red_from=6000, scale_div=1000)
        self.gears = GearDisplay()
        self.gears.selector_clicked.connect(self._select)
        self.throttle_bar = PedalBar("ACCEL", GREEN)
        self.brake_bar = PedalBar("FREIN", RED)
        self.wheel = SteeringWheel()

        self.status = QtWidgets.QLabel("Isaac : en attente de /suv/odom ...")
        self.status.setStyleSheet(f"color:{DIM.name()}; font-size:12px;")
        self.message = QtWidgets.QLabel("")
        self.message.setAlignment(QtCore.Qt.AlignCenter)
        self.message.setStyleSheet(f"color:{ORANGE.name()}; font-size:15px; font-weight:bold;")
        self.emergency = QtWidgets.QLabel("FREIN D'URGENCE")
        self.emergency.setAlignment(QtCore.Qt.AlignCenter)
        self.emergency.setStyleSheet(
            f"background:{RED.name()}; color:white; font-size:20px; font-weight:bold; border-radius:8px; padding:6px;")
        self.emergency.setVisible(False)
        self.limiter = QtWidgets.QLabel("")
        self.limiter.setAlignment(QtCore.Qt.AlignCenter)
        help_lbl = QtWidgets.QLabel(
            "↑ accelerer   ↓ freiner   ← → direction   ESPACE frein d'urgence   "
            "P R N D S levier (P/R a l'arret, quitter P pied sur le frein)   L limiteur")
        help_lbl.setAlignment(QtCore.Qt.AlignCenter)
        help_lbl.setStyleSheet(f"color:{DIM.name()}; font-size:12px;")

        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.speedo, 3)
        top.addWidget(self.gears, 2)
        top.addWidget(self.tacho, 3)
        bottom = QtWidgets.QHBoxLayout()
        bottom.addStretch(1)
        bottom.addWidget(self.brake_bar)
        bottom.addSpacing(30)
        bottom.addWidget(self.wheel)
        bottom.addSpacing(30)
        bottom.addWidget(self.throttle_bar)
        bottom.addStretch(1)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.status)
        lay.addWidget(self.limiter)
        lay.addLayout(top, 5)
        lay.addWidget(self.emergency)
        lay.addWidget(self.message)
        lay.addLayout(bottom, 2)
        lay.addWidget(help_lbl)
        self.resize(900, 620)

        QtWidgets.QApplication.instance().installEventFilter(self)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(TICK_MS)
        self.msg_timer = QtCore.QTimer(self)
        self.msg_timer.setSingleShot(True)
        self.msg_timer.timeout.connect(lambda: self.message.setText(""))

    # ---------------------------------------------------------- clavier
    def eventFilter(self, obj, ev):
        t = ev.type()
        if t in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease) and ev.key() in DRIVE_KEYS:
            if not ev.isAutoRepeat():
                if t == QtCore.QEvent.KeyPress:
                    self._key_down(ev.key())
                else:
                    self.keys.discard(ev.key())
            return True                                  # les fleches ne deplacent pas le focus
        if t == QtCore.QEvent.WindowDeactivate and obj is self:
            self.keys.clear()                            # securite : plus de touche "collee"
        return super().eventFilter(obj, ev)

    def _key_down(self, key):
        self.keys.add(key)
        if key == QtCore.Qt.Key_Space:
            if self.pt.emergency:
                self.pt.release_emergency()
            else:
                self.pt.trigger_emergency()
                self.throttle = 0.0
            self._flash(self.pt.message)
        elif key == QtCore.Qt.Key_Up and self.pt.emergency:
            if self.pt.release_emergency():
                self._flash(self.pt.message)
        elif key == QtCore.Qt.Key_Down:
            self.brake = max(self.brake, BRAKE_INITIAL)
        elif key == QtCore.Qt.Key_L:
            self._flash(self.pt.cycle_limiter())
        elif key in KEY_SELECTOR:
            self._select(KEY_SELECTOR[key])

    def _select(self, target):
        measured = self.node.measured_speed if self.node.odom_fresh() else None
        _, msg = self.pt.request_selector(target, self.brake, measured)
        if msg:
            self._flash(msg)

    def _flash(self, text, ms=2500):
        self.message.setText(text)
        self.msg_timer.start(ms)

    # ---------------------------------------------------------- boucle 100 Hz
    def _tick(self):
        rclpy.spin_once(self.node, timeout_sec=0.0)
        dt = TICK_MS / 1000.0
        up = QtCore.Qt.Key_Up in self.keys
        down = QtCore.Qt.Key_Down in self.keys
        left = QtCore.Qt.Key_Left in self.keys
        right = QtCore.Qt.Key_Right in self.keys

        # pedales : le frein a la priorite
        if up and not down and not self.pt.emergency:
            self.throttle = min(1.0, self.throttle + THROTTLE_UP * dt)
        else:
            self.throttle = max(0.0, self.throttle - THROTTLE_DOWN * dt)
        if down:
            self.brake = min(1.0, self.brake + BRAKE_UP * dt)
        else:
            self.brake = max(0.0, self.brake - BRAKE_DOWN * dt)
        # volant : rappel automatique au centre
        if left != right:
            target = 1.0 if left else -1.0
            rate = STEER_RATE if self.steer * target >= 0 else STEER_RETURN + STEER_RATE
            self.steer += max(-rate * dt, min(rate * dt, target - self.steer))
        else:
            self.steer += max(-STEER_RETURN * dt, min(STEER_RETURN * dt, -self.steer))

        fresh = self.node.odom_fresh()
        tel = self.pt.step(dt, self.throttle, self.brake, self.steer,
                           measured_speed=self.node.measured_speed if fresh else None)
        self.last_tel = tel
        self.tick_count += 1
        if self.tick_count % PUBLISH_EVERY == 0:
            self.node.publish(tel.speed, tel.steering_angle, tel.accel)
            self._refresh(tel, fresh)

    def _refresh(self, tel, fresh):
        shown_speed = self.node.measured_speed if fresh else tel.speed
        self.speedo.set_value(abs(shown_speed) * 3.6, f"{abs(shown_speed) * 3.6:.0f}")
        self.tacho.set_value(tel.rpm, f"{tel.rpm:.0f}")
        self.gears.set_state(tel.selector, tel.gear, tel.shifting)
        self.throttle_bar.set_value(self.throttle)
        self.brake_bar.set_value(tel.brake)
        self.wheel.set_value(self.steer, tel.steering_angle)
        lim = self.pt.speed_limit_kmh
        if lim is None:
            self.limiter.setText("LIMITEUR : desactive  (L)")
            self.limiter.setStyleSheet(f"color:{DIM.name()}; font-size:14px;")
        else:
            self.limiter.setText(f"LIMITEUR {lim:.0f} km/h  (L)")
            self.limiter.setStyleSheet(f"color:{ORANGE.name()}; font-size:16px; font-weight:bold;")
        self.emergency.setVisible(tel.emergency and (self.tick_count // 25) % 2 == 0 or
                                  (tel.emergency and abs(tel.speed) < 0.05))
        if fresh:
            self.status.setText(f"Isaac : connecte   |   vitesse mesuree {shown_speed * 3.6:+.1f} km/h   "
                                f"|   consigne {tel.speed * 3.6:+.1f} km/h")
            self.status.setStyleSheet(f"color:{GREEN.name()}; font-size:12px;")
        else:
            self.status.setText("Isaac : pas d'odometrie (/suv/odom) - lancez la simulation (Play)")
            self.status.setStyleSheet(f"color:{DIM.name()}; font-size:12px;")

    def closeEvent(self, ev):
        for _ in range(5):                                # arreter la voiture en quittant
            self.node.publish(0.0, 0.0)
        super().closeEvent(ev)


def main(args=None):
    rclpy.init(args=args)
    node = SuvRosNode()
    app = QtWidgets.QApplication(sys.argv)
    win = DriveWindow(node)
    win.show()
    win.activateWindow()
    rc = app.exec_()
    node.destroy_node()
    rclpy.shutdown()
    return rc


if __name__ == "__main__":
    sys.exit(main())
