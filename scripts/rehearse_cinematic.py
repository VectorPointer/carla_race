"""Run the cinematic drivers and telemetry without RGB encoders to assess the racing.

Uses race_cinematic's arguments, including --cinematic OUTPUT for metadata. These
are unrendered rehearsals, not footage: record a fresh race after selecting settings.
"""
import json
import os

import carla
import race_cinematic
import carla_race.cinematic as cinematic
from carla_race.race_director import closest_duel


class RehearsalDirector:
    def __init__(self, world, racers, args):
        self.world, self.racers, self.args = world, racers, args
        self.rows, self.cameras, self.duel = [], [None] * (len(racers)+2), None
        self.finish_mode, self.director_source = False, 1
        self.pair, self.until, self.mode = None, 0., 0
        os.makedirs(args.cinematic, exist_ok=True)

    def prepare(self, t):
        pair = self.pair
        if pair and (not all(self.racers[i].car.is_alive and not self.racers[i].done for i in pair[1:])
                     or self.racers[pair[1]].car.get_location().distance(self.racers[pair[2]].car.get_location()) > 55):
            pair = None
        if pair is None or t >= self.until:
            pair, self.until = closest_duel(self.racers), t+6
            self.mode += 1
        self.pair = pair
        if pair:
            pair = (self.racers[pair[1]].car.get_location().distance(self.racers[pair[2]].car.get_location()), *pair[1:])
        self.duel = (dict(gap=pair[0],cars=[self.racers[i].name for i in pair[1:]]) if pair else None)

    def capture(self, frame_id, write=True):
        # Update after physics; keep the selected rivals for a whole shot.
        if self.pair:
            pair = self.pair
            cars = [self.racers[i] for i in pair[1:]]
            if all(r.car.is_alive for r in cars):
                curvy = max(abs(r.path.kappa[r.drv.idx]) for r in cars) > .008
                self.world.get_spectator().set_transform(cinematic.duel_camera_pose(
                    cars[0].car,cars[1].car,self.mode,curvy=curvy))

    def focus_event(self, event, t):
        names = event.get('cars',[])
        indices = [i for i,r in enumerate(self.racers) if r.name in names and r.car.is_alive and not r.done]
        if len(indices)>=2 and t >= self.until-2:
            self.pair=(0.,indices[0],indices[1])
            self.until=t+6

    def close(self):
        path = os.path.join(self.args.cinematic,'film.json')
        with open(path) as f:
            meta=json.load(f)
        meta['capture']=dict(rendered=False,rgb_sensors=0,kind='Rehearsal; no video files')
        with open(path,'w') as f:
            json.dump(meta,f,indent=2)


if __name__ == '__main__':
    cinematic.Director = RehearsalDirector
    race_cinematic.main()
