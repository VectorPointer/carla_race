"""Attach 10 Hz measured race standings from an existing telemetry recording."""
import argparse
import csv
import json
from pathlib import Path


def enrich(recording, run):
    path = recording / 'film.json'
    meta = json.loads(path.read_text())
    cars = {c['name']: c for c in meta['cars']}
    state = {c['car']: dict(car=c['car'], s=c['s'], finished=None, dnf=False) for c in meta['samples'][0]['cars']}
    samples = [dict(t=0, cars=list(state.values()))]
    countdown = meta['args'].get('countdown', 3)
    retired_at = {}
    for sample in meta.get('samples', []):
        for car in sample['cars']:
            if car.get('dnf'):
                retired_at.setdefault(car['car'], sample['t'] - countdown)
    rows = csv.DictReader(open(run / 'cars.csv'))
    frame, tick, count = None, 0, 0
    def append(t):
        values = []
        for name, s in state.items():
            finish = cars[name].get('finish')
            values.append(dict(s, finished=finish if finish is not None and t >= finish else None,
                               dnf=name in retired_at and t >= retired_at[name]))
        samples.append(dict(t=round(countdown + t - .05, 3), cars=values))
    for row in rows:
        if frame is not None and row['frame'] != frame:
            if count % 2 == 0:
                append(tick)
            count += 1
        frame, tick = row['frame'], float(row['t'])
        state[row['car']] = dict(car=row['car'], s=float(row['s']), finished=None, dnf=False)
    append(tick)
    meta['standings_samples'] = samples
    meta['standings_source'] = str(run / 'cars.csv')
    path.write_text(json.dumps(meta, indent=2))
    print('Added %d measured scoreboard samples from %s' % (len(samples), run))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    enrich(args.recording, args.run)
