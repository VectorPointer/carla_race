"""Race telemetry: everything needed to analyse a run offline.

Recording is switched on and off during the race (key T in race.py), so only the stretches of
interest are saved; each one is a numbered segment (column `seg`, and `segments` in meta.json).
The run directory is created the first time recording starts. One directory per run with:
  meta.json     arguments, driver/LiDAR parameters, vehicles and their limits, props, results
  path.npz      route: s, xy, z, yaw, kappa, lateral bounds and each car's speed profile
                (v_ref_<car>, as planned when recording starts; the live one is in cars.csv)
  cars.csv      state and commands of every car at every step
  tracks.csv    objects perceived by each car (LiDAR tracks), at `track_hz`
  truth.csv     ground-truth pose of every vehicle, at `track_hz`. FOR EVALUATION ONLY: the
                drivers never read it; it is used to measure ghost and missed detections
  events.jsonl  collisions, mode changes (race / reverse / manual), replans, finish
"""
import csv
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np

CAR_COLS = ["seg", "t", "frame", "car", "mode", "s", "x", "y", "z", "yaw", "v", "v_t", "v_ref", "kappa",
            "gap", "v_lead", "offset", "target", "out", "beta", "a_lat", "brk",
            "throttle", "brake", "steer", "reverse", "hand_brake", "n_tracks", "n_threats", "n_avoided", "brake_reason"]
TRACK_COLS = ["seg", "t", "car", "id", "x", "y", "vx", "vy", "ext_s", "ext_e", "top", "ahead", "status"]
TRUTH_COLS = ["seg", "t", "id", "name", "type", "x", "y", "yaw", "vx", "vy", "ext_x", "ext_y"]


def _num(x, nd=3):
    if x is None:
        return ""
    x = float(x)
    return "inf" if math.isinf(x) else round(x, nd)


class Telemetry:
    def __init__(self, root, args, params, path, track_hz=10.0, dt=0.05):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.root, self.name, self.path = root, f"{stamp}_{args.map}_seed{args.seed}", path
        self.dir = None  # created when recording starts for the first time
        self.dt, self.every = dt, max(1, int(round(1.0 / (track_hz * dt))))
        self.n, self.seg, self.recording = 0, 0, False
        self._last_flush = 0.0
        self.meta = dict(args=vars(args), params=asdict(params), dt=dt, route_length=float(path.s[-1]),
                         started=stamp, racers={}, props=[], segments=[], results={})
        self._files = []
        self.prev = {}  # per car: last mode, replan count, logged collisions

    def _open(self, racers):
        self.dir = os.path.join(self.root, self.name)
        os.makedirs(self.dir, exist_ok=True)
        p = self.path
        v_ref = {f"v_ref_{r.name}": r.drv.v_ref for r in racers if r.drv is not None}
        np.savez_compressed(os.path.join(self.dir, "path.npz"), s=p.s, xy=p.xy, z=p.z, yaw=p.yaw,
                            kappa=p.kappa, rel_lo=p.rel_lo, rel_hi=p.rel_hi, **v_ref)
        self.cars = self._csv("cars.csv", CAR_COLS)
        self.tracks = self._csv("tracks.csv", TRACK_COLS)
        self.truth = self._csv("truth.csv", TRUTH_COLS)
        self.events = open(os.path.join(self.dir, "events.jsonl"), "w")
        self._files.append(self.events)

    def start(self, t, racers):
        """Start a new recorded segment."""
        if self.recording:
            return
        if self.dir is None:
            self._open(racers)
        self.seg += 1
        self.recording = True
        for r in racers:  # do not log what happened while not recording
            if r.name in self.prev and r.drv is not None:
                self.prev[r.name].update(mode=None, replan=r.drv.n_replan, hits=len(r.col_events))
        prog = {r.name: _num(r.path.s[r.drv.idx]) for r in racers if r.drv is not None and r.t_finish is None}
        self.meta["segments"].append(dict(seg=self.seg, t0=_num(t), t1=None, s0=prog, s1=None))
        self.event(t, None, "record_start", s=prog)
        self._flush(t)
        self._write_meta()

    def stop(self, t, racers):
        if not self.recording:
            return
        prog = {r.name: _num(r.path.s[r.drv.idx]) for r in racers if r.drv is not None and r.t_finish is None}
        self.meta["segments"][-1].update(t1=_num(t), s1=prog)
        self.event(t, None, "record_stop", s=prog)
        self.recording = False
        self._flush(t)
        self._write_meta()

    def _flush(self, t):
        """Push the buffered rows to disk, so a crash does not lose the recorded stretch."""
        for f in self._files:
            f.flush()
        self._last_flush = t

    def _write_meta(self):
        """meta.json written when recording starts/stops and at the end, so it survives a crash."""
        if self.dir is None:
            return
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(self.meta, f, indent=2, default=str)

    def toggle(self, t, racers):
        (self.stop if self.recording else self.start)(t, racers)

    def _csv(self, name, cols):
        f = open(os.path.join(self.dir, name), "w", newline="")
        self._files.append(f)
        w = csv.writer(f)
        w.writerow(cols)
        return w

    def event(self, t, car, kind, **data):
        self.events.write(json.dumps(dict(seg=self.seg, t=round(t, 3), car=car, kind=kind, **data)) + "\n")

    def add_racer(self, r):
        drv = r.drv
        self.meta["racers"][r.name] = dict(type=r.car.type_id, limits=drv.lim.summary(), mass=drv.lim.mass,
                                           brake_decel=drv.lim.brake_decel, v_top=drv.lim.v_top,
                                           lidars=[asdict(x) for x in drv.lidar.cfg.sensors])
        self.prev[r.name] = dict(mode=None, replan=drv.n_replan, hits=0)

    def add_props(self, props):
        for p in props:
            t, bb = p.get_transform(), p.bounding_box
            self.meta["props"].append(dict(id=p.id, type=p.type_id, x=t.location.x, y=t.location.y,
                                           yaw=t.rotation.yaw, ext_x=bb.extent.x, ext_y=bb.extent.y))

    def step(self, t, frame, racers, world, vehicles):
        """Log one simulation step (only while recording). `vehicles` = [(name, actor)] for the
        ground truth."""
        if not self.recording:
            return
        self.n += 1
        slow = self.n % self.every == 0
        for r in racers:
            if r.drv is None or r.name not in self.prev or self.prev[r.name].get("done"):  # finished
                continue
            self._car(t, frame, r, slow)
        if slow:
            snap = world.get_snapshot()
            for name, a in vehicles:
                s = snap.find(a.id) if a.is_alive else None
                if s is None:
                    continue
                tr, v, bb = s.get_transform(), s.get_velocity(), a.bounding_box
                self.truth.writerow([self.seg, _num(t), a.id, name, a.type_id, _num(tr.location.x), _num(tr.location.y),
                                     _num(tr.rotation.yaw), _num(v.x), _num(v.y), _num(bb.extent.x), _num(bb.extent.y)])
        if t - self._last_flush >= 1.0:  # at most 1 s of data lost if the client dies
            self._flush(t)

    def _car(self, t, frame, r, slow):
        drv, d, pv = r.drv, r.drv.dbg, self.prev[r.name]
        if not d:
            return
        ctl = r.last_ctl
        x, y, z, yaw = drv.pose
        i = d["idx"]
        self.cars.writerow([self.seg, _num(t), frame, r.name, d["mode"], _num(drv.path.s[i]), _num(x), _num(y), _num(z),
                            _num(math.degrees(yaw), 2), _num(d["v"]), _num(d["v_t"]), _num(drv.v_ref[i]),
                            _num(drv.path.kappa[i], 5), _num(d["gap"]), _num(d.get("v_lead")), _num(d["off"]),
                            _num(d.get("target")), _num(d["out"]), _num(d["beta"]), _num(d["a_lat"]),
                            _num(d["brk"]), _num(ctl.throttle if ctl else 0), _num(ctl.brake if ctl else 0),
                            _num(ctl.steer if ctl else 0), int(bool(ctl and ctl.reverse)),
                            int(bool(ctl and ctl.hand_brake)), len(drv.seen), len(drv.threats), len(drv.avoided), d.get("brake_reason", "none")])
        if d["mode"] != pv["mode"]:
            self.event(t, r.name, "mode", mode=d["mode"], prev=pv["mode"], s=_num(drv.path.s[i]))
            pv["mode"] = d["mode"]
        if drv.n_replan != pv["replan"]:
            self.event(t, r.name, "replan", a_lat=_num(drv.a_lat), brk=_num(drv.brake_decel), s=_num(drv.path.s[i]))
            pv["replan"] = drv.n_replan
        for c in r.col_events[pv["hits"]:]:
            self.event(t, r.name, "collision", other=c["other"], impulse=_num(c["impulse"], 1),
                       t0=_num(c["t0"]), v=_num(d["v"]), s=_num(drv.path.s[i]), mode=d["mode"])
        pv["hits"] = len(r.col_events)
        if r.t_finish is not None:
            self.event(t, r.name, "finish", time=_num(r.t_finish))
            pv["done"] = True
        elif r.dnf:
            self.event(t, r.name, "dnf", reason="stalled", s=_num(drv.path.s[i]))
            pv["done"] = True
        if slow:
            for o in drv.seen:
                status = ("threat" if o["id"] in drv.threats else "avoided" if o["id"] in drv.avoided
                          else "tracked" if o["ahead"] else "side")
                self.tracks.writerow([self.seg, _num(t), r.name, o["id"], _num(o["c"][0]), _num(o["c"][1]), _num(o["v"][0]),
                                      _num(o["v"][1]), _num(o["ext"][0]), _num(o["ext"][1]), _num(2 * o["ext"][2]),
                                      int(o["ahead"]), status])

    def close(self, t, racers):
        """Write meta.json; returns the run directory, or None if nothing was recorded."""
        if self.dir is None:
            return None
        self.stop(t, racers)
        for r in racers:
            self.meta["results"][r.name] = dict(
                finish=r.t_finish, avg_kmh=(self.meta["route_length"] / r.t_finish * 3.6) if r.t_finish else None,
                progress=float(r.path.s[r.drv.idx]) if r.drv else 0.0, vmax_kmh=r.vmax * 3.6,
                collisions=len(r.col_events))
        self.meta["sim_time"] = t
        self._write_meta()
        for f in self._files:
            f.close()
        return self.dir
