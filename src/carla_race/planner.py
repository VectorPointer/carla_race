"""Ruta global y perfil de velocidad (lecciones 2 y 6 de TSFS12).

La ruta sale del planificador A* de CARLA, se remuestrea a paso fijo y se le
calcula la curvatura. El perfil de velocidad es el máximo que permiten el
límite lateral (v^2 * |k| <= a_lat) y las rampas de aceleración/frenada.
"""
import os
import sys

import numpy as np

_AGENTS = os.path.join(os.path.dirname(__file__), "..", "..", "PythonAPI", "carla")
if _AGENTS not in sys.path:
    sys.path.insert(0, os.path.abspath(_AGENTS))

from agents.navigation.global_route_planner import GlobalRoutePlanner  # noqa: E402


class Path:
    """Camino denso con abscisa curvilínea s, rumbo, curvatura y perfil de velocidad."""

    def __init__(self, xy, ds):
        self.ds = ds
        self.xy = xy
        d = np.diff(xy, axis=0)
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])
        self.yaw = np.unwrap(np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])))
        self.kappa = self._curvature()
        self.v_ref = None

    def _curvature(self):
        # k = d(yaw)/ds, suavizado con una media móvil de ~6 m para no disparar ruido
        k = np.gradient(self.yaw, self.s)
        w = max(1, int(round(6.0 / self.ds)))
        kernel = np.ones(2 * w + 1) / (2 * w + 1)
        return np.convolve(np.pad(k, w, mode="edge"), kernel, mode="valid")

    def __len__(self):
        return len(self.s)

    def nearest(self, x, y, hint=0, window=80):
        """Índice del punto más cercano, buscando alrededor de `hint` (avance monotónico)."""
        lo, hi = max(0, hint - 10), min(len(self), hint + window)
        d = np.hypot(self.xy[lo:hi, 0] - x, self.xy[lo:hi, 1] - y)
        return lo + int(np.argmin(d))

    def speed_profile(self, v_top, a_lat, a_acc, a_brk, v_end=0.0):
        v = np.minimum(v_top, np.sqrt(a_lat / np.maximum(np.abs(self.kappa), 1e-4)))
        v[-1] = min(v[-1], v_end)
        ds = np.diff(self.s)
        for i in range(len(v) - 2, -1, -1):  # frenada anticipada
            v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a_brk * ds[i]))
        for i in range(1, len(v)):  # límite de aceleración
            v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * a_acc * ds[i - 1]))
        self.v_ref = v
        return v

    def offset_xy(self, idx, offset):
        """Puntos del camino desplazados lateralmente `offset` m (izquierda > 0, CARLA y hacia la derecha)."""
        yaw = self.yaw[idx]
        return np.stack([self.xy[idx, 0] - np.sin(yaw) * offset,
                         self.xy[idx, 1] + np.cos(yaw) * offset], axis=-1)


def plan(world, start_loc, goal_loc, ds=1.0, v_top=40.0, a_lat=6.0, a_acc=3.0, a_brk=6.0):
    """Ruta A* de CARLA remuestreada a `ds` metros, con perfil de velocidad."""
    grp = GlobalRoutePlanner(world.get_map(), 2.0)
    route = grp.trace_route(start_loc, goal_loc)
    pts = np.array([[wp.transform.location.x, wp.transform.location.y] for wp, _ in route])
    keep = np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > 1e-3])
    pts = pts[keep]
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s_new = np.arange(0.0, s[-1], ds)
    xy = np.stack([np.interp(s_new, s, pts[:, 0]), np.interp(s_new, s, pts[:, 1])], axis=1)
    path = Path(xy, ds)
    path.speed_profile(v_top, a_lat, a_acc, a_brk)
    return path
