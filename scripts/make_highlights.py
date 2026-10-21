"""Select actual close battles, including straights, without filling a fixed duration."""
import argparse
import json
import math
from pathlib import Path

from make_montage import length, region, run
from race_video_hud import speed_hud, finish_filter, NAMES

SHOT_SECONDS = 240.0 / 154.0 * 2


def race_footage(meta):
    """Moving race footage throughout the run, including cars still racing after P1."""
    countdown = meta.get("args", {}).get("countdown", 3)
    finishes = [c["finish"] + countdown for c in meta.get("cars", []) if c.get("finish") is not None]
    race_end = max(finishes) if finishes else meta["duration"]
    options = []
    for n in range(int(meta["duration"] / SHOT_SECONDS)):
        start, duration = n * SHOT_SECONDS + .15, 2.8
        if start < countdown + 3 or start + duration > min(race_end, meta["duration"]) - .5:
            continue
        samples = [s for s in meta.get("samples", []) if start <= s["t"] < start + duration]
        if len(samples) < 2:
            continue
        for racer in meta.get("cars", []):
            name = racer["name"]
            states = [next((c for c in sample["cars"] if c["car"] == name), None) for sample in samples]
            if any(c is None or c.get("dnf") or c.get("finished") is not None or c["speed"] < 75 for c in states):
                continue
            measured = [s["speeds"].get(name) for s in meta.get("speed_samples", [])
                        if start <= s["t"] < start + duration]
            if measured and any(v is None or v < 75 for v in measured):
                continue
            nearest = []
            for sample, own in zip(samples, states):
                frame_gap = math.inf
                for other in sample["cars"]:
                    if (other["car"] != name and not other.get("dnf") and other.get("finished") is None
                            and other.get('speed', 0) >= 55 and abs(own["s"] - other["s"]) < 50):
                        frame_gap = min(frame_gap, math.hypot(own["x"] - other["x"], own["y"] - other["y"]))
                nearest.append(frame_gap)
            gap = max(nearest)
            speed = min(c["speed"] for c in states)
            corner = max(abs(c["curvature"]) for c in states)
            # A fast or curving solo shot is still a solo shot. Require a moving
            # opponent nearby throughout the clip instead of padding the race.
            if gap > 32:
                continue
            phase = min(2, max(0, int(3 * (start - countdown) / max(race_end - countdown, 1))))
            score = speed * .1 + min(corner, .02) * 900 + max(0, 45 - gap)
            if gap < 30 and any(c.get('race_intent') in ('attack', 'defend') for c in states):
                score += 12
            options.append(dict(source=round(start, 3), duration=duration, camera=name,
                                pair=[name], area=region(states[0]), shot="race_footage",
                                phase=phase, speed=round(speed, 1), score=score))
    return options


def event_shots(meta):
    """Keep actual contacts and traffic events even when they reduce speed."""
    options = []
    for event in meta.get("events", []):
        kind = event["kind"]
        if kind not in ("contact", "overtake", "block"):
            continue
        t = float(event["t"])
        duration = {"contact": 3.6, "overtake": 6.4, "block": 4.2}[kind]
        preroll = 3.6 if kind == "overtake" else 1.4 if kind == "block" else 1.0
        start = max(0, min(t - preroll, meta["duration"] - duration - .05))
        names = event["cars"]
        views = [s for s in meta.get("camera_samples", []) if t - .2 <= s["t"] <= t + .2]
        pair_visible = (len(names) > 1 and len(views) >= 3 and all(s.get("duel") and not s.get("finish")
                        and set(names).issubset(s["duel"]["cars"]) for s in views))
        camera = "director" if pair_visible else names[0]
        score = {"contact": 115, "overtake": 200, "block": 150}[kind]
        if kind == "contact":
            score += min(30, math.log1p(event.get("impulse", 0)) * 3)
        options.append(dict(source=round(start, 3), duration=duration, camera=camera,
                            pair=names, area="RACE ACTION", shot=kind, score=score, event=event))
    return options


def select_highlights(meta, max_duration=55):
    candidates = []
    speed_samples = meta.get("speed_samples", [])
    for n in range(int(meta["duration"] / SHOT_SECONDS)):
        for clip_length in (2.4, 1.4):
            for offset in (.15, .55, .95, 1.35):
                if offset + clip_length > SHOT_SECONDS - .05:
                    continue
                start = n * SHOT_SECONDS + offset
                if start < meta["args"].get("countdown", 3) + 1:
                    continue
                samples = [s for s in meta["samples"] if start <= s["t"] < start + clip_length]
                if len(samples) < (2 if clip_length > 2 else 1) or any(not s.get("duel") for s in samples):
                    continue
                pair = samples[0]["duel"]["cars"]
                if any(s["duel"]["cars"] != pair or s["duel"]["gap"] > 32 for s in samples):
                    continue
                states = [[c for c in s["cars"] if c["car"] in pair] for s in samples]
                if any(len(cs) != 2 or min(c["speed"] for c in cs) < 55 for cs in states):
                    continue
                measured = [s for s in speed_samples if start <= s["t"] < start + clip_length]
                if any(any(s["speeds"].get(car) is None or s["speeds"][car] < 55 for car in pair) for s in measured):
                    continue
                gap = sum(s["duel"]["gap"] for s in samples) / len(samples)
                delta = min(abs(cs[0]["s"] - cs[1]["s"]) for cs in states)
                speeds = [c["speed"] for cs in states for c in cs]
                straight = max(abs(c["curvature"]) for cs in states for c in cs) < .006
                score = 32 - gap + max(0, 9 - delta) + (8 if straight and max(speeds) > 100 else 0)
                score += min(speeds) * .08 + clip_length * 8
                if any(c.get('race_intent') in ('attack', 'defend') for cs in states for c in cs):
                    score += 12
                candidates.append(dict(source=round(start, 3), duration=clip_length, pair=pair,
                                       gap=round(gap, 2), area=region(states[0][0]), straight=straight,
                                       score=score, shot="duel", angle=n % 4))
    candidates.extend(event_shots(meta))
    footage = race_footage(meta)
    if not candidates and not footage:
        raise RuntimeError("No race action or close moving duels; refusing to pad the edit with isolated cars")
    finishes = sorted(c["finish"] + meta["args"].get("countdown", 3)
                      for c in meta["cars"] if c.get("finish") is not None)
    ending = None
    if finishes:
        # Show the busiest real finish interval, rather than four isolated finish replays.
        crossing = max(finishes, key=lambda t: (sum(t <= other < t + 6.0 for other in finishes), t))
        source = max(0, crossing - .3)
        nearby = sum(source <= t < source + 6.8 for t in finishes)
        ending = dict(source=source, duration=min(6.8 if nearby > 1 else 3.2, meta["duration"] - source), shot="finish",
                      crossings=sum(source <= t < source + 6.8 for t in finishes))
        # The final crossing must follow the race footage on the source clock.
        candidates = [c for c in candidates if c['source'] + c['duration'] <= source]
        footage = [c for c in footage if c['source'] + c['duration'] <= source]
    body_budget = max_duration - (ending["duration"] if ending else 0)
    # Reserve roughly half the edit for the race itself, spread over its full
    # duration. Incidents at the start must not consume all the available time.
    opening_budget = 1.65 if meta.get("events") else 0
    coverage_budget = max(0, (body_budget - opening_budget) * .5) if footage else 0
    action_budget = body_budget - opening_budget - coverage_budget
    selected, pair_counts, area_counts = [], {}, {}
    while candidates and len(selected) < 20:
        remaining = action_budget - sum(c["duration"] for c in selected)
        candidates = [c for c in candidates if c["duration"] <= remaining]
        if not candidates:
            break
        def priority(c):
            pair_key = tuple(c["pair"])
            return c["score"] - pair_counts.get(pair_key, 0) * 1.7 - area_counts.get(c["area"], 0) * .6
        best = max(candidates, key=priority)
        selected.append(best)
        pair_key = tuple(best["pair"])
        pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1
        area_counts[best["area"]] = area_counts.get(best["area"], 0) + 1
        candidates = [c for c in candidates if c["source"] >= best["source"] + best["duration"] + .25
                      or c["source"] + c["duration"] + .25 <= best["source"]]
    phase_counts, car_counts, coverage = {}, {}, 0.0
    while footage:
        remaining = min(coverage_budget - coverage,
                        body_budget - opening_budget - sum(c["duration"] for c in selected))
        footage = [c for c in footage if c["duration"] <= remaining and all(
            c["source"] >= old["source"] + old["duration"] + .25
            or c["source"] + c["duration"] + .25 <= old["source"] for old in selected)]
        if not footage:
            break
        best = max(footage, key=lambda c: c["score"] - 100 * phase_counts.get(c["phase"], 0)
                   - 8 * car_counts.get(c["camera"], 0))
        selected.append(best)
        coverage += best["duration"]
        phase_counts[best["phase"]] = phase_counts.get(best["phase"], 0) + 1
        car_counts[best["camera"]] = car_counts.get(best["camera"], 0) + 1
    # Brief on-board attacks convey real racing speed between the close battles.
    # Each racer gets at most one; nothing is repeated to fill a target duration.
    first_finish = min(finishes) if finishes else meta["duration"]
    shots = ("aerial", "chase", "front", "side", "hood", "orbit", "chase", "aerial")
    for index, racer in enumerate(meta["cars"]):
        options = []
        for n in range(int(first_finish / SHOT_SECONDS)):
            start, duration = n * SHOT_SECONDS + .2, 1.8
            if start < meta["args"].get("countdown", 3) + 5 or start + duration > first_finish - 3:
                continue
            angle = shots[(n + index * 2) % len(shots)]
            if angle not in ("hood", "chase", "side", "front", "orbit"):
                continue
            states = [c for sample in meta["samples"] if start <= sample["t"] < start + duration
                      for c in sample["cars"] if c["car"] == racer["name"]]
            if not states or min(c["speed"] for c in states) < 140:
                continue
            measured = [s["speeds"].get(racer["name"]) for s in speed_samples if start <= s["t"] < start + duration]
            if measured and any(v is None or v < 140 for v in measured):
                continue
            if any(not (start >= c["source"] + c["duration"] + .3 or start + duration + .3 <= c["source"])
                   and (c.get("camera") == racer["name"] or racer["name"] in c.get("pair", [])) for c in selected):
                continue
            speed = sum(c["speed"] for c in states) / len(states)
            corner = max(abs(c["curvature"]) for c in states)
            if speed < 160 and corner < .003:
                continue
            score = speed + min(corner, .015) * 1200 + (12 if angle == "hood" else 0)
            options.append((score, dict(source=round(start, 3), duration=duration, camera=racer["name"],
                                       speed=round(speed, 1), shot="high_speed_attack", angle=angle)))
        if options and sum(c["duration"] for c in selected) + 1.8 <= body_budget:
            selected.append(max(options, key=lambda item: item[0])[1])
    # Two short corner shots establish the requested outer bends and town section.
    for area in ("OUTER CURVES", "TOWN STREETS"):
        options = []
        for index, racer in enumerate(meta["cars"]):
            for n in range(int(first_finish / SHOT_SECONDS)):
                start, duration = n * SHOT_SECONDS + .2, 1.6
                if start < 10 or start + duration > first_finish - 3:
                    continue
                states = [c for sample in meta["samples"] if start <= sample["t"] < start + duration
                          for c in sample["cars"] if c["car"] == racer["name"]]
                if not states or any(region(c) != area or c["speed"] < 80 for c in states):
                    continue
                measured = [s["speeds"].get(racer["name"]) for s in speed_samples if start <= s["t"] < start + duration]
                if measured and any(v is None or v < 80 for v in measured):
                    continue
                if any(not (start >= c["source"] + c["duration"] + .3 or start + duration + .3 <= c["source"]) for c in selected):
                    continue
                speed = sum(c["speed"] for c in states) / len(states)
                corner = max(abs(c["curvature"]) for c in states)
                score = min(corner, .02) * 1000 + speed * .1
                options.append((score, dict(source=round(start, 3), duration=duration, camera=racer["name"],
                                           speed=round(speed, 1), shot="circuit_corner", area=area)))
        if options and sum(c["duration"] for c in selected) + 1.6 <= body_budget:
            selected.append(max(options, key=lambda item: item[0])[1])
    opening = max(0, meta["args"].get("countdown", 3) - .25)
    if (meta.get("events") and sum(c["duration"] for c in selected) + 1.65 <= body_budget
            and all(opening + 1.65 <= c['source'] or opening >= c['source'] + c['duration'] for c in selected)):
        selected.append(dict(source=opening,
                             duration=1.65, shot="start", camera="director"))
    selected.sort(key=lambda c: c["source"])
    # One clearly labelled alternative-angle replay of the strongest real contact.
    contacts = [c for c in selected if c["shot"] == "contact" and c["event"].get("impulse", 0) >= 2000]
    if contacts and sum(c["duration"] for c in selected) + 2.4 <= body_budget:
        strongest = max(contacts, key=lambda c: c["event"]["impulse"])
        event = strongest["event"]
        replay = dict(source=max(0, event["t"] - .3), source_duration=1.2,
                      duration=2.4, rate=.5, camera=next((name for name in event["cars"] if name != strongest.get("camera")), event["cars"][0]), shot="replay", event=event)
        selected.insert(selected.index(strongest) + 1, replay)
    if ending:
        selected.append(ending)
    return selected


def edit_highlights(recording, output, audio=None, audio_start=75, max_duration=55, edl=None,
                    music_delay=0, countdown_beeps=False, results_card=None, results_duration=6):
    meta = json.loads((recording / "film.json").read_text())
    tail = results_duration if results_card else 0
    decisions = json.loads(edl.read_text()) if edl else select_highlights(meta, max_duration-tail)
    if not decisions or sum(c['duration'] for c in decisions) + tail > max_duration + .01:
        raise ValueError('Edit decision list is empty or exceeds the maximum duration')
    # a cut may name another recording ("recording": directory); its own metadata drives the HUD
    metas = {str(recording): meta}

    def meta_of(cut):
        key = cut.get('recording') or str(recording)
        if key not in metas:
            metas[key] = json.loads((Path(key) / "film.json").read_text())
        return metas[key]

    for cut in decisions:
        meta = metas[str(recording)]
        cmeta = meta_of(cut)
        cameras = {'director', 'finish'} | {c['name'] for c in cmeta['cars']}
        source_length = cut.get('source_duration', cut['duration'])
        if (cut['source'] < 0 or source_length <= 0 or cut['duration'] <= 0
                or cut['source'] + source_length > cmeta['duration'] + .05
                or cut.get('camera', 'director') not in cameras):
            raise ValueError('Invalid source interval or camera in edit decision list')
        if cut.get('crop'):
            x, y, width, height = cut['crop']
            if (min(x,y) < 0 or min(width,height) < 16 or x+width > meta['args'].get('film_width',1280)
                    or y+height > meta['args'].get('film_height',720)):
                raise ValueError('Crop exceeds the recorded frame')
    scratch = output.parent / (output.stem + "_edit")
    scratch.mkdir(parents=True, exist_ok=True)
    clips, at = [], 0.0
    for i, cut in enumerate(decisions):
        meta = meta_of(cut)
        source_dir = Path(cut.get('recording') or recording)
        start, duration = cut["source"], cut["duration"]
        source_duration = cut.get("source_duration", duration)
        cut["at"] = round(at, 3)
        at += duration
        # Positions and measured speeds; no repeated duel/corner captions.
        vf = ("scale=1280:720,setsar=1,fps=20,eq=contrast=1.04:saturation=1.08:brightness=-0.012,"
              "drawbox=x=0:y=0:w=iw:h=42:color=black:t=fill,"
              "drawbox=x=0:y=ih-42:w=iw:h=42:color=black:t=fill")
        if cut.get('crop'):
            x,y,width,height = cut['crop']
            vf = 'crop=%d:%d:%d:%d,' % (width,height,x,y) + vf
        if cut.get('photo_finish'):
            vf += ',trim=duration=0.05,setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration=%.3f' % duration
            all_results = sorted([r for r in meta['cars'] if r.get('finish') is not None], key=lambda r:r['finish'])
            photo_cars = cut.get('photo_cars')
            results = [r for r in all_results if not photo_cars or r['name'] in photo_cars]
            if len(results) < 2:
                raise ValueError('A finish comparison requires two classified cars')
            position = all_results.index(results[0]) + 1
            winner = NAMES.get(results[0]['model'], results[0]['name'].upper())
            margin = results[1]['finish'] - results[0]['finish']
            title = 'PHOTO FINISH' if margin <= .5 else 'FINISH REPLAY'
            if position > 1:
                title = 'P%d %s' % (position, title)
            vf += ",drawtext=fontfile='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf':text='%s':fontcolor=white:fontsize=32:x=(w-tw)/2:y=65:shadowcolor=black:shadowx=2:shadowy=2" % title
            text = '%s  %s  /  GAP  %.3f s' % ('WINNER' if position == 1 else 'P%d' % position, winner, margin)
            vf += ",drawtext=fontfile='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf':text='%s':fontcolor=white:fontsize=28:x=(w-tw)/2:y=620:shadowcolor=black:shadowx=2:shadowy=2:enable='gte(t,1)'" % text
            if position > 1:
                overall = NAMES.get(all_results[0]['model'], all_results[0]['name'].upper())
                vf += ",drawtext=fontfile='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf':text='RACE WINNER  %s':fontcolor=white:fontsize=24:x=(w-tw)/2:y=580:shadowcolor=black:shadowx=2:shadowy=2:enable='gte(t,2.2)'" % overall
        else:
            vf += "," + speed_hud(meta, start, source_duration, scratch / ("speeds_%02d.ass" % i),
                                   positions=not cut.get('hide_positions', False))
            if not cut.get('hide_positions'):
                vf += finish_filter(meta, start, source_duration)
        if cut.get('countdown'):
            green = cut['countdown'] - start
            for digit in (3,2,1):
                lo, hi = green-digit, green-digit+1
                vf += ",drawtext=fontfile='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf':text='%d':fontcolor=white:fontsize=90:x=(w-tw)/2:y=80:shadowcolor=black:shadowx=3:shadowy=3:enable='gte(t,%.3f)*lt(t,%.3f)'" % (digit,lo,hi)
            vf += ",drawtext=fontfile='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf':text='GO':fontcolor=0x53ff72:fontsize=72:x=(w-tw)/2:y=85:enable='gte(t,%.3f)'" % green
        if cut.get("reverse"):  # staged: the real pass played backwards, scoreboard included
            vf += ",trim=duration=%.3f,setpts=PTS-STARTPTS,reverse" % duration
        if cut.get("rate"):
            vf += ",setpts=PTS/%.3f,fps=20" % cut["rate"]
            vf += ",drawtext=fontfile='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf':text='REPLAY':fontcolor=white:fontsize=18:x=42:y=642:shadowcolor=black:shadowx=1:shadowy=1"
        if i == 0:
            vf += ",fade=t=in:st=0:d=0.15"
        if i == len(decisions) - 1 and not results_card:
            vf += ",fade=t=out:st=%.3f:d=0.6" % (duration - .6)
        clip = scratch / ("clip_%02d.mp4" % i)
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(start),
             "-i", str(source_dir / (cut.get("camera", "director") + "_raw.mp4")), "-t", str(duration), "-vf", vf,
             "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-threads", "2",
             "-pix_fmt", "yuv420p", str(clip)])
        clips.append(clip)
    if results_card:
        clip = scratch / 'results.mp4'
        run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-loop', '1', '-framerate', '20',
             '-i', str(results_card), '-t', str(results_duration), '-vf',
             'scale=1280:720,setsar=1,fade=t=in:st=0:d=0.15,fade=t=out:st=%.3f:d=0.6' % (results_duration-.6),
             '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-threads', '2',
             '-pix_fmt', 'yuv420p', str(clip)])
        clips.append(clip)
        at += results_duration
    listing = scratch / "concat.txt"
    listing.write_text("".join("file '%s'\n" % str(c.resolve()).replace("'", "'\\''") for c in clips))
    silent = scratch / "silent.mp4"
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-c", "copy", str(silent)])
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(silent)]
    if audio:
        if length(audio) < audio_start + at - music_delay:
            raise RuntimeError("Selected music excerpt is too short")
        command += ["-ss", str(audio_start), "-i", str(audio)]
        music = 'loudnorm=I=-14:TP=-1.5:LRA=8,adelay=%d|%d,afade=t=in:st=%.3f:d=0.1,afade=t=out:st=%.3f:d=1.2' % (round(music_delay*1000),round(music_delay*1000),music_delay,at-1.2)
        if countdown_beeps and music_delay >= 3:
            pulses = '+'.join('between(t,%.3f,%.3f)' % (music_delay-j,music_delay-j+.13) for j in (3,2,1))
            pulses += '+between(t,%.3f,%.3f)' % (music_delay,music_delay+.3)
            beeps = "aevalsrc='0.12*sin(2*PI*880*t)*(%s)':s=48000:d=%.3f" % (pulses,music_delay+.4)
            graph = '[1:a]%s[m];%s[b];[m][b]amix=inputs=2:duration=longest:normalize=0[a]' % (music,beeps)
            command += ['-filter_complex',graph,'-map','0:v:0','-map','[a]']
        else:
            command += ['-map','0:v:0','-map','1:a:0','-af',music]
        command += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    command += ["-c:v", "copy", "-t", str(at), "-movflags", "+faststart", str(output)]
    run(command)
    manifest = dict(recording=str(recording), output=str(output), duration=length(output),
                    audio=str(audio) if audio else None, audio_start=audio_start if audio else None,
                    source_url="https://www.youtube.com/watch?v=ljwUlY9WW1I" if audio else None,
                    speed_hud="Right-hand sorted scoreboard: position, vehicle and measured speed; English; crossing-only FINISH",
                    selection="Manually reviewed race battles and crossings" if edl else "Measured incidents plus fast race footage across the full run, including trailing racers after P1 finishes; alternate-angle replay and finish",
                    edl=str(edl) if edl else None, cuts=decisions)
    manifest['music_delay'] = music_delay
    manifest['results_card'] = str(results_card) if results_card else None
    manifest['results_duration'] = tail
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print("Exported", output, "(%.2f s, %d battle cuts)" % (manifest["duration"], sum(c["shot"] == "duel" for c in decisions)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recording", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--audio", type=Path)
    ap.add_argument("--audio-start", type=float, default=75)
    ap.add_argument("--max-duration", type=float, default=55)
    ap.add_argument("--edl", type=Path, help="optional reviewed JSON edit decision list")
    ap.add_argument('--music-delay', type=float, default=0)
    ap.add_argument('--countdown-beeps', action='store_true')
    ap.add_argument('--results-card', type=Path, help='English four-place photo classification appended to the edit')
    ap.add_argument('--results-duration', type=float, default=6)
    args = ap.parse_args()
    if not 8 <= args.max_duration <= 62:
        ap.error("max-duration must be between 8 and 62 seconds")
    if args.results_card and (not args.results_card.is_file() or not 4 <= args.results_duration <= 10):
        ap.error('results-card must exist and results-duration must be between 4 and 10 seconds')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    edit_highlights(args.recording, args.output, args.audio, args.audio_start, args.max_duration, args.edl,
                    args.music_delay,args.countdown_beeps,args.results_card,args.results_duration)


if __name__ == "__main__":
    main()
