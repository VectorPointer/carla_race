"""Piloto autónomo: seguimiento de ruta, perfil de velocidad y evasión de colisiones.

- Lateral: pure pursuit con look-ahead dependiente de la velocidad (lección 6).
- Longitudinal: PI sobre la velocidad objetivo = min(perfil de curvatura, velocidad segura).
- Evasión: se evalúan desplazamientos laterales de la ruta; se predice la posición de los
  obstáculos (velocidad constante) y se elige el desplazamiento sin conflicto de menor coste.
  La velocidad segura garantiza poder frenar antes del primer conflicto (tipo ACC).
"""
import math

import carla
import numpy as np


class Params:
    v_top = 40.0          # m/s, techo de velocidad
    a_lat = 5.0           # m/s^2, aceleración lateral admisible en curva
    a_acc = 3.5           # m/s^2, rampa de aceleración del perfil
    a_brk = 6.0           # m/s^2, frenada del perfil
    a_safe = 5.0          # m/s^2, frenada asumida para la velocidad segura
    d_min = 3.0           # m, hueco mínimo al parar tras un obstáculo
    margin = 0.7          # m, holgura lateral extra a obstáculos
    offsets = (0.0, -1.2, 1.2, -2.4, 2.4, -3.6, 3.6)
    lat_rate = 2.0        # m/s, velocidad máxima de cambio del desplazamiento


class Driver:
    def __init__(self, world, vehicle, path, params=None):
        self.world, self.map, self.car, self.path = world, world.get_map(), vehicle, path
        self.p = params or Params()
        phys = vehicle.get_physics_control()
        w = phys.wheels
        self.max_steer = math.radians(w[0].max_steer_angle)
        front = np.mean([[x.position.x, x.position.y] for x in w[:2]], axis=0) / 100.0
        rear = np.mean([[x.position.x, x.position.y] for x in w[2:]], axis=0) / 100.0
        self.L = float(np.hypot(*(front - rear)))
        bb = vehicle.bounding_box
        self.half_w, self.half_l = bb.extent.y, bb.extent.x
        self.idx, self.offset, self.target = 0, 0.0, 0.0
        self.integral = 0.0
        self.dbg = {}

    # ---------- percepción ----------
    def _obstacles(self, ego_xy, radius):
        obs = []
        for a in self.world.get_actors():
            if a.id == self.car.id or not a.type_id.startswith(("vehicle.", "walker.", "static.prop")):
                continue
            t = a.get_transform()
            if math.hypot(t.location.x - ego_xy[0], t.location.y - ego_xy[1]) > radius:
                continue
            bb, v = a.bounding_box, a.get_velocity()
            c = t.transform(bb.location)
            obs.append((np.array([c.x, c.y]), math.radians(t.rotation.yaw),
                        np.array([bb.extent.x, bb.extent.y]), np.array([v.x, v.y])))
        return obs

    # ---------- evaluación de un desplazamiento candidato ----------
    def _candidate(self, ii, off_tar, v, obs, z):
        p = self.p
        path = self.path
        d = (ii - ii[0]) * path.ds
        blend = np.clip(d / (8.0 + 1.2 * v), 0, 1)
        blend = blend * blend * (3 - 2 * blend)
        off = self.offset + (off_tar - self.offset) * blend
        pts = np.stack([path.xy[ii, 0] - np.sin(path.yaw[ii]) * off,
                        path.xy[ii, 1] + np.cos(path.yaw[ii]) * off], axis=1)
        v_pred = np.maximum(0.5 * (v + path.v_ref[ii]), 2.0)
        t = np.concatenate([[0.0], np.cumsum(path.ds / v_pred[:-1])])
        yaw = path.yaw[ii]
        r_ego = self.half_w + p.margin
        cost, gap, v_lead = 0.0, np.inf, 0.0
        # círculos a lo largo del coche: trasero, centro, delantero
        for sh in (-0.5 * self.half_l, 0.5 * self.half_l, self.half_l):
            cp = pts + sh * np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
            for c, oy, ext, ov in obs:
                pc = c[None, :] + t[:, None] * ov[None, :]
                lx = (cp - pc)
                co, si = math.cos(oy), math.sin(oy)
                ax = np.maximum(np.abs(lx[:, 0] * co + lx[:, 1] * si) - ext[0], 0)
                ay = np.maximum(np.abs(-lx[:, 0] * si + lx[:, 1] * co) - ext[1], 0)
                dist = np.hypot(ax, ay)
                bad = np.nonzero(dist < r_ego)[0]
                if bad.size and d[bad[0]] < gap:
                    gap = d[bad[0]] - sh - self.half_l
                    tan = np.array([math.cos(yaw[bad[0]]), math.sin(yaw[bad[0]])])
                    v_lead = max(0.0, float(ov @ tan))
        # el desplazamiento debe seguir siendo calzada de conducción
        wrong_way = False
        for k in range(0, len(ii), 4):
            wp = self.map.get_waypoint(carla.Location(pts[k, 0], pts[k, 1], z),
                                       project_to_road=False, lane_type=carla.LaneType.Driving)
            if wp is None:
                return None
            dyaw = (math.radians(wp.transform.rotation.yaw) - yaw[k] + math.pi) % (2 * math.pi) - math.pi
            wrong_way |= abs(dyaw) > math.pi / 2
        cost += abs(off_tar) + 0.7 * abs(off_tar - self.target) + (6.0 if wrong_way else 0.0)
        if np.isfinite(gap):
            cost += 60.0 + max(0.0, 100.0 - gap)
        return cost, pts, gap, v_lead

    # ---------- paso de control ----------
    def step(self, dt):
        p, path = self.p, self.path
        tr, vel = self.car.get_transform(), self.car.get_velocity()
        x, y, yaw = tr.location.x, tr.location.y, math.radians(tr.rotation.yaw)
        v = math.hypot(vel.x, vel.y)
        self.idx = path.nearest(x, y, self.idx)

        horizon = float(np.clip(4.0 * v + v * v / (2 * p.a_safe), 30.0, 130.0))
        n = int(horizon / path.ds)
        ii = np.arange(self.idx, min(self.idx + n, len(path)))
        if len(ii) < 3:
            return carla.VehicleControl(brake=1.0, hand_brake=True), True

        obs = self._obstacles((x, y), horizon + 20.0)
        best = None
        for o in p.offsets:
            res = self._candidate(ii, o, v, obs, tr.location.z)
            if res and (best is None or res[0] < best[1][0]):
                best = (o, res)
        if best is None:  # ningún desplazamiento válido: frenar sobre la ruta
            best = (0.0, (0.0, path.xy[ii], 0.0, 0.0))
        self.target, (_, pts, gap, v_lead) = best
        step = p.lat_rate * dt
        self.offset += float(np.clip(self.target - self.offset, -step, step))

        # lateral: pure pursuit hacia un punto a distancia l sobre la ruta elegida
        l = float(np.clip(2.5 + 0.30 * v, 4.0, 25.0))
        rel = pts - np.array([x, y])
        dist = np.hypot(rel[:, 0], rel[:, 1])
        k = int(np.argmax(dist >= l)) if np.any(dist >= l) else len(pts) - 1
        alpha = math.atan2(rel[k, 1], rel[k, 0]) - yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        delta = math.atan2(2 * self.L * math.sin(alpha), max(dist[k], 1e-3))
        steer = float(np.clip(delta / self.max_steer, -1, 1))

        # velocidad objetivo: perfil de curvatura vs. velocidad segura
        j = min(self.idx + int(v * 0.4 / path.ds) + 1, len(path) - 1)
        v_t = float(path.v_ref[self.idx:j + 1].min())
        if np.isfinite(gap):
            room = max(gap - p.d_min, 0.0)
            v_t = min(v_t, math.sqrt(v_lead ** 2 + 2 * p.a_safe * room))
        self.dbg = dict(v=v, v_t=v_t, gap=gap, off=self.offset, idx=self.idx)

        err = v_t - v
        throttle = brake = 0.0
        if err > 0:
            self.integral = float(np.clip(self.integral + err * dt, 0, 5))
            throttle = float(np.clip(0.35 * err + 0.08 * self.integral, 0, 1))
        else:
            self.integral = 0.0
            brake = float(np.clip(-0.25 * err, 0, 1)) if err < -0.3 else 0.0
        if np.isfinite(gap) and gap < p.d_min:
            throttle, brake = 0.0, 1.0
        done = self.idx >= len(path) - 3
        if done:
            throttle, brake = 0.0, 1.0
        return carla.VehicleControl(throttle=throttle, steer=steer, brake=brake), done
