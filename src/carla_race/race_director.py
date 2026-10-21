"""Pace balancing for the cinematic race; comparison runs bypass it.

This organiser reads the racers' measured progress and sets smooth accelerator targets to
keep duels nearby. It never teleports cars, commands steering, bypasses perception or prescribes a winner.
Only the accelerator is reduced: braking remains controlled by the driver.
"""
import math


# Pace of each model relative to the slowest (measured finish times: Audi/Cybertruck ~132 s,
# Mustang/police ~146 s). Without it the field is 200-300 m long and nobody can fight.
BALANCE = {"audi.tt": 0.915, "tesla.cybertruck": 0.925}


def balance(racer):
    model = racer.car.type_id if isinstance(racer.car.type_id, str) else ""
    return next((f for k, f in BALANCE.items() if k in model), 1.0)


class PackPace:
    def __init__(self, racers, enabled=True, target_gap=26.0, close_finish=False):
        self.racers, self.enabled, self.target_gap = racers, enabled, target_gap
        self.caps = {}
        self.close_finish = close_finish
        self.max_boost = 0.10

    def _release_all(self):
        self.caps.clear()
        for r in self.racers:
            r.drv.race_speed_cap = math.inf
            r.drv.race_boost = 1.0

    def _boost_chasers(self, ordered, progress, dt):
        """Cars trailing the one ahead get up to `max_boost` more corner/straight pace, so gaps
        close and passes happen. Smoothed; zero when the gap is already a fight."""
        for rank, r in enumerate(ordered[:-1]):
            gap = progress[ordered[rank + 1].name] - progress[r.name]
            want = balance(r) * (1.0 + self.max_boost * min(max((gap - 15.0) / 60.0, 0.0), 1.0))
            cur = r.drv.race_boost
            r.drv.race_boost = cur + max(-.05 * dt, min(want - cur, .05 * dt))
        ordered[-1].drv.race_boost = balance(ordered[-1])

    def update(self, dt):
        active = [r for r in self.racers if not r.done and r.car.is_alive and r.manual is None]
        # A classified winner must not turn P2 into an artificially slowed
        # "leader of the remaining cars". All remaining positions race freely.
        if (not self.enabled or len(active) < 2
                or any(getattr(r, 't_finish', None) is not None for r in self.racers)):
            self._release_all()
            return
        progress = {r.name: float(r.path.s[r.drv.idx]) for r in active}
        previous_caps = self.caps.copy()
        ordered = sorted(active, key=lambda r: progress[r.name])
        leader = ordered[-1]
        for r in self.racers:
            if r is not leader:
                r.drv.race_speed_cap = math.inf
                self.caps.pop(r.name, None)
        finalists = ordered[-2:] if self.close_finish else []
        # One stuck racer must not hold the entire moving group.
        tail = ordered[1] if len(ordered) >= 3 else ordered[0]
        tail_speed = max(0.0, tail.drv.dbg.get("v", 0.0))
        desired_span = self.target_gap + min(tail_speed * .2, 8.0)
        for r in active:
            if r is not leader:
                continue
            if any(r is finalist for finalist in finalists):
                continue
            # The finish is always taken at the driver's own racing pace.
            if r.finish_s - progress[r.name] < 130:
                r.drv.race_speed_cap = math.inf
                continue
            lead = progress[r.name] - progress[tail.name]
            physical_top = min(r.drv.lim.v_top, r.drv.p.v_top)
            profile = min(float(r.drv.v_ref[r.drv.idx]), physical_top)
            # Let a powerful leader coast enough for different models to race.
            # On fast sections its target stays >=126 km/h and >=75% of its
            # profile. Below that floor the normal corner profile takes over.
            floor = min(profile, max(.75 * profile, 35.0))
            desired = physical_top
            if lead > .5 * desired_span and tail_speed > 10:
                desired = min(physical_top, max(floor, tail_speed + .9 * (desired_span - lead)))
            if desired == physical_top:
                self.caps.pop(r.name, None)
                r.drv.race_speed_cap = math.inf
                continue
            previous = self.caps.get(r.name, profile)
            change = max(-1.0 * dt, min(desired - previous, 3.0 * dt))
            cap = max(floor, previous + change)
            self.caps[r.name] = cap
            r.drv.race_speed_cap = cap
        if finalists:
            chaser, leader = finalists
            chaser.drv.race_speed_cap = math.inf
            self.caps.pop(chaser.name, None)
            gap = progress[leader.name] - progress[chaser.name]
            remaining = leader.finish_s - progress[leader.name]
            if remaining < 20 or (remaining < 100 and gap <= 8) or progress[leader.name] < 50 or gap < 5:
                leader.drv.race_speed_cap = math.inf
                self.caps.pop(leader.name, None)
            else:
                profile = float(leader.drv.v_ref[leader.drv.idx])
                # The last sector is an assisted cinematic duel: give a car
                # taking a defensive line room to be challenged, then release
                # the pair once grouped. No braking or winner is prescribed.
                # A percentage floor can exceed the chaser's maximum, making
                # regrouping impossible. Keep 108 km/h on fast road sections,
                # and never lower the normal corner target for cinematic pacing.
                floor = min(profile, 30.0)
                # Reunite the moving pack, rather than forming an isolated front
                # pair. P2 still has no limit and may pass a coasting P1 freely.
                reference = ordered[-3] if len(ordered) >= 3 and remaining > 600 else chaser
                pursuit_speed = max(0.0, reference.drv.dbg.get('v', 0.0))
                desired = min(profile, max(floor, pursuit_speed - .35 * max(gap - 6, 0)))
                if remaining < 600:
                    matched_arrival = pursuit_speed * remaining / max(remaining + gap,1)
                    desired = min(desired,max(floor,matched_arrival))
                previous = self.caps.get(leader.name, min(profile, leader.drv.dbg.get('v', profile)))
                cap = max(floor, previous + max(-1.0 * dt, min(desired - previous, 3 * dt)))
                self.caps[leader.name] = cap
                leader.drv.race_speed_cap = cap
        # If BOTH front cars have escaped, trimming P1 alone merely creates two
        # isolated pairs. Let the breakaway pair lift smoothly for the next moving
        # car. This never applies to the pursuing group or to an ordinary close
        # duel; every cap disappears at the finish and whenever the split closes.
        if self.close_finish and len(ordered) >= 3:
            second, third = ordered[-2], ordered[-3]
            split = progress[second.name] - progress[third.name]
            if (split > 24 and third.drv.dbg.get('v', 0) > 12
                    and leader.finish_s - progress[leader.name] > 350):
                for front in (second, leader):
                    profile = float(front.drv.v_ref[front.drv.idx])
                    floor = min(profile, 32.)
                    desired = min(profile, max(floor, third.drv.dbg['v'] - .12 * (split - 24)))
                    previous = previous_caps.get(front.name, min(profile, front.drv.dbg.get('v', profile)))
                    cap = max(floor, previous + max(-.6 * dt, min(desired - previous, 3 * dt)))
                    self.caps[front.name] = cap
                    front.drv.race_speed_cap = cap



class ChainPace(PackPace):
    """Every car waits for the one right behind it, so the field stays a pack.

    A car more than `gap_want` metres clear of the next car back gets a speed cap that falls
    with the excess gap (down to a floor); within it nobody is limited, so the cars behind
    can attack and pass. Caps only act on the accelerator (plus a light brake when well over
    the cap). Everything is released in the last 130 m and once anyone has finished.
    """
    gap_want = 22.0
    gain = 0.35       # 1/s, speed removed per metre of excess gap
    max_decel = 3.0   # m/s^2, how fast a cap may fall
    # Optional scripted storyline: (model substring, s0, s1, pace factor). A car that loses pace
    # between s0 and s1 (a mistake, a lift) gets passed by the car behind; a later stretch with a
    # factor above 1 lets it take the place back. Plain pace changes: no teleporting, no braking
    # of the others, the passes themselves are made by the drivers.
    scenario = ()

    def _scenario_factor(self, racer, s):
        model = racer.car.type_id if isinstance(racer.car.type_id, str) else ""
        for key, s0, s1, factor in self.scenario:
            if key in model and s0 <= s < s1:
                return factor
        return 1.0

    def _boost_chasers(self, ordered, progress, dt):
        for rank, r in enumerate(ordered):
            if rank == len(ordered) - 1:
                want = balance(r)
            else:
                gap = progress[ordered[rank + 1].name] - progress[r.name]
                want = balance(r) * (1.0 + self.max_boost * min(max((gap - 15.0) / 60.0, 0.0), 1.0))
            want *= self._scenario_factor(r, progress[r.name])
            cur = r.drv.race_boost
            r.drv.race_boost = cur + max(-.15 * dt, min(want - cur, .15 * dt))

    launch_time = 14.0  # s of standing-start rules: nobody overruns the car ahead in its lane
    t = 0.0

    def _launch_caps(self, ordered, dt):
        """Rear grid rows out-accelerate the front ones; the LiDAR tracker needs a moment to see
        that a car ahead has started to move, so cap each car to the speed of the one in front."""
        self.t += dt
        if self.t > self.launch_time:
            return {}
        caps = {}
        for rank, car in enumerate(ordered[:-1]):
            p = car.car.get_transform()
            fwd = p.get_forward_vector()
            for ahead in ordered[rank + 1:]:
                d = ahead.car.get_location() - p.location
                along, lateral = d.x * fwd.x + d.y * fwd.y, -d.x * fwd.y + d.y * fwd.x
                if 0 < along < 28 and abs(lateral) < 3.3:
                    v = max(0.0, ahead.drv.dbg.get("v", 0.0)) + 2.0 + .12 * along
                    caps[car.name] = min(caps.get(car.name, math.inf), v)
        return caps

    def update(self, dt):
        active = [r for r in self.racers if not r.done and r.car.is_alive and r.manual is None]
        if (not self.enabled or len(active) < 2
                or any(getattr(r, 't_finish', None) is not None for r in self.racers)):
            self._release_all()
            return
        progress = {r.name: float(r.path.s[r.drv.idx]) for r in active}
        ordered = sorted(active, key=lambda r: progress[r.name])
        self._boost_chasers(ordered, progress, dt)
        launch = self._launch_caps(ordered, dt)
        ordered[0].drv.race_speed_cap = launch.get(ordered[0].name, math.inf)
        for rank in range(1, len(ordered)):
            car, behind = ordered[rank], ordered[rank - 1]
            gap = progress[car.name] - progress[behind.name]
            profile = min(float(car.drv.v_ref[car.drv.idx]), car.drv.lim.v_top)
            if car.finish_s - progress[car.name] < 130 or gap <= self.gap_want:
                self.caps.pop(car.name, None)
                car.drv.race_speed_cap = launch.get(car.name, math.inf)
                continue
            floor = max(.72 * profile, 24.0)  # nobody should crawl: roughly 86 km/h at the very least
            v_behind = max(0.0, behind.drv.dbg.get("v", 0.0))
            desired = max(floor, v_behind - self.gain * (gap - self.gap_want))
            previous = self.caps.get(car.name, max(car.drv.dbg.get("v", profile), floor))
            cap = max(floor, previous + max(-self.max_decel * dt, min(desired - previous, 3.0 * dt)))
            self.caps[car.name] = cap
            car.drv.race_speed_cap = min(cap, launch.get(car.name, math.inf))


def closest_duel(racers, max_gap=42.0):
    """Pair for the camera, excluding opposite roads and different levels of a bridge."""
    active = [i for i, r in enumerate(racers) if not r.done and r.car.is_alive]
    pairs = []
    for index, first in enumerate(active):
        for second in active[index + 1:]:
            r1, r2 = racers[first], racers[second]
            if abs(r1.path.s[r1.drv.idx] - r2.path.s[r2.drv.idx]) > 50:
                continue
            a, b = r1.car.get_location(), r2.car.get_location()
            gap = a.distance(b)
            if gap < max_gap and abs(a.z - b.z) < 2.5:
                pairs.append((gap, first, second))
    return min(pairs) if pairs else None
