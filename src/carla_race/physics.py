"""Vehicle limits derived from CARLA's physics model (VehiclePhysicsControl).

Obtained directly from the physics engine: max braking (brake torque / radius / mass),
available acceleration at each speed (torque curve x gears x final drive), top speed
(max rpm or balance with aerodynamic drag) and the reduction of the steering angle with
speed (steering_curve). Lateral grip cannot be derived reliably (tire_friction is a PhysX
factor, not a mu), so it is estimated online (see Driver).
"""
import math

import numpy as np

G = 9.81
RHO_AIR = 1.225


class VehicleLimits:
    def __init__(self, vehicle):
        pc = vehicle.get_physics_control()
        self.mass = pc.mass
        wheels = pc.wheels
        self.r = np.mean([w.radius for w in wheels]) / 100.0  # cm -> m
        self.brake_decel = sum(w.max_brake_torque / (w.radius / 100.0) for w in wheels) / pc.mass
        self.max_steer = math.radians(max(w.max_steer_angle for w in wheels))
        sc = sorted((p.x, p.y) for p in pc.steering_curve) or [(0.0, 1.0)]
        self._sc_v, self._sc_k = np.array([p[0] for p in sc]), np.array([p[1] for p in sc])

        # max acceleration at each speed, using the best possible gear
        tc = sorted((p.x, p.y) for p in pc.torque_curve) or [(0.0, 100.0)]
        rpm_c, trq_c = np.array([p[0] for p in tc]), np.array([p[1] for p in tc])
        gears = [g.ratio for g in pc.forward_gears if g.ratio > 0] or [1.0]
        ext = vehicle.bounding_box.extent
        area = (2 * ext.y) * (2 * ext.z) * 0.85  # approximate frontal area
        self._v = np.arange(0.0, 120.0, 0.5)
        acc = np.full_like(self._v, -np.inf)
        wheel_rpm = self._v / (2 * math.pi * self.r) * 60.0
        for g in gears:
            rpm = wheel_rpm * g * pc.final_ratio
            ok = rpm <= pc.max_rpm
            force = np.interp(rpm, rpm_c, trq_c) * g * pc.final_ratio / self.r
            acc = np.where(ok, np.maximum(acc, force / pc.mass), acc)
        acc = np.where(np.isfinite(acc), acc, 0.0)
        drag = 0.5 * RHO_AIR * pc.drag_coefficient * area * self._v ** 2 / pc.mass
        acc = np.minimum(acc, 1.0 * G) - drag  # traction cap ~1 g
        self._a = acc
        above = np.nonzero(acc <= 0.3)[0]
        self.v_top = float(self._v[above[0]]) if above.size else float(self._v[-1])

    def steer_factor(self, v):
        """Fraction of the max steering angle available at speed v (m/s)."""
        return float(np.interp(v * 3.6, self._sc_v, self._sc_k))

    def accel(self, v):
        """Max longitudinal acceleration (m/s^2) at speed v (m/s); accepts arrays."""
        return np.maximum(np.interp(v, self._v, self._a), 0.0)

    def summary(self):
        return (f"braking {self.brake_decel:.1f} m/s^2, accel (0/20/40 m/s) "
                f"{self.accel(0.0):.1f}/{self.accel(20.0):.1f}/{self.accel(40.0):.1f} m/s^2, "
                f"top speed {self.v_top * 3.6:.0f} km/h, max steer {math.degrees(self.max_steer):.0f} deg "
                f"(x{self.steer_factor(33.3):.2f} @ 120 km/h)")