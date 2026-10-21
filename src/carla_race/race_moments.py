"""Measured race events for camera direction and editing, without commanding cars."""
import itertools
import math


class RaceMoments:
    def __init__(self):
        self.events = []
        self.leaders, self.pending, self.blocked, self.cooldowns = {}, {}, {}, {}

    @staticmethod
    def distance(a, b):
        return math.hypot(a['x'] - b['x'], a['y'] - b['y'])

    def add(self, event):
        for previous in reversed(self.events[-12:]):
            if (event['kind'] == previous['kind'] and set(event['cars']) == set(previous['cars'])
                    and abs(event['t'] - previous['t']) < .4):
                previous['impulse'] = max(previous.get('impulse', 0), event.get('impulse', 0))
                return
        self.events.append(event)

    def update(self, t, states, contacts=()):
        before = len(self.events)
        active = {name: s for name, s in states.items() if not s.get('finished') and not s.get('dnf')}
        for contact in contacts:
            if contact.get('impulse', 0) >= 80:
                self.add(dict(contact, kind='contact'))
        for first, second in itertools.combinations(sorted(active), 2):
            a, b = active[first], active[second]
            pair = first, second
            if abs(a.get('z', 0) - b.get('z', 0)) > 2.5 or math.cos(a.get('yaw', 0) - b.get('yaw', 0)) < .5:
                continue
            delta = a['s'] - b['s']
            leader = first if delta > 2 else second if delta < -2 else None
            previous = self.leaders.get(pair)
            if previous is None:
                if leader:
                    self.leaders[pair] = leader
                continue
            if leader is None:
                continue
            if leader == previous:
                self.pending.pop(pair, None)
                continue
            if self.distance(a, b) > 35 or min(a['v'], b['v']) < 4:
                self.leaders[pair] = leader
                self.pending.pop(pair, None)
                continue
            pending = self.pending.get(pair)
            if pending is None or pending[0] != leader:
                self.pending[pair] = leader, t
            elif t - pending[1] >= .65:
                self.add(dict(kind='overtake', t=round(pending[1], 3), cars=[leader, previous]))
                self.leaders[pair] = leader
                self.pending.pop(pair, None)
        for name, s in active.items():
            candidates = [(other['s'] - s['s'], other_name) for other_name, other in active.items()
                          if other_name != name and 0 < other['s'] - s['s'] < 22
                          and self.distance(s, other) < 22 and abs(s.get('z', 0) - other.get('z', 0)) < 2.5]
            constrained = (s.get('gap', math.inf) < 12 and s['v'] < 12
                           and s.get('v_ref', 0) > s['v'] + 3 and s.get('brake', 0) > .1)
            if not constrained or not candidates:
                self.blocked.pop(name, None)
                continue
            leader = min(candidates)[1]
            pending = self.blocked.get(name)
            if pending is None or pending[0] != leader:
                self.blocked[name] = leader, t
            elif t - pending[1] >= 1.0 and t - self.cooldowns.get(name, -100) > 6:
                self.add(dict(kind='block', t=round(pending[1], 3), cars=[name, leader]))
                self.cooldowns[name] = t
        return self.events[before:]
