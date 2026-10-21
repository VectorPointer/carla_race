"""Measure race action before reviewing a cinematic take; metrics do not replace viewing it."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
from statistics import median


def pack_quality(meta):
    """Measure the WHOLE field; two separate duels do not make a compact race."""
    green = meta['args'].get('countdown', 3)
    spans, splits, stopped = [], 0, 0
    car_count = len(meta['cars'])
    for sample in meta.get('samples', []):
        cars = sample['cars']
        if (sample['t'] < green + 10 or len(cars) != car_count
                or any(c.get('finished') is not None or c.get('dnf') for c in cars)):
            continue
        ordered = sorted(cars, key=lambda c: c['s'])
        spans.append(ordered[-1]['s'] - ordered[0]['s'])
        if len(ordered) == 4:
            splits += (ordered[2]['s'] - ordered[1]['s'] > 45
                       and ordered[3]['s'] - ordered[2]['s'] < 30
                       and ordered[1]['s'] - ordered[0]['s'] < 30)
        stopped += any(c['speed'] < 10 for c in cars)
    n = max(1, len(spans))
    return dict(compact_field_fraction=round(sum(s <= 65 for s in spans)/n, 3),
                median_field_span_m=round(median(spans), 1) if spans else None,
                separated_pairs_fraction=round(splits/n, 3),
                stopped_field_fraction=round(stopped/n, 3))


def score(meta):
    green = meta['args'].get('countdown', 3)
    samples = meta.get('samples', [])
    times = [s['t'] for s in samples]
    duels, current = [], None
    for frame in meta.get('camera_samples', []):
        duel, t = frame.get('duel'), frame['t']
        state = samples[max(0, bisect_right(times, t)-1)]['cars'] if samples else []
        pair = tuple(sorted(duel['cars'])) if duel else ()
        speed = min((c['speed'] for c in state if c['car'] in pair), default=0)
        moving = duel and duel['gap'] <= 28 and speed >= 70 and t >= green+5 and not frame.get('finish')
        if moving:
            if current and current['cars'] == list(pair) and t-current['end'] <= .21:
                current['end'] = t
                current['min_speed_kmh'] = min(speed, current['min_speed_kmh'])
            else:
                if current:
                    duels.append(current)
                current = dict(start=t, end=t, cars=list(pair), min_speed_kmh=speed)
        elif current:
            duels.append(current); current = None
    if current:
        duels.append(current)
    duels = [dict(d, duration=round(d['end']-d['start']+.1, 2)) for d in duels
             if d['end']-d['start'] >= 1.9]
    passes = [e for e in meta.get('events', []) if e['kind'] == 'overtake']
    late = [e for e in passes if e['t'] >= green+10]
    contacts = [e for e in meta.get('events', []) if e['kind'] == 'contact'
                and len(e['cars']) > 1 and e.get('impulse', 0) >= 1000]
    finished = all(c.get('finish') is not None and not c.get('dnf') for c in meta['cars'])
    seconds = round(sum(d['duration'] for d in duels), 2)
    pack = pack_quality(meta)
    return dict(overtakes=len(passes), later_overtakes=len(late), substantial_car_contacts=len(contacts),
                all_finished=finished, moving_duel_seconds=seconds, moving_duels=duels, events=passes+contacts,
                pack=pack,
                candidate_for_review=(finished and len(late) >= 2 and seconds >= 12
                                      and pack['compact_field_fraction'] >= .25
                                      and pack['stopped_field_fraction'] < .02),
                note='Review visibility, camera obstructions and the complete manoeuvres before choosing the take.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    args = parser.parse_args()
    result = score(json.loads((args.recording/'film.json').read_text()))
    (args.recording/'quality.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('moving_duels', 'events')}, indent=2))
