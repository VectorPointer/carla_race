"""Right-hand race standings, aligned to the source interval of every edit."""
from bisect import bisect_right

MODEL_COLORS = {"vehicle.ford.mustang": "3539E5", "vehicle.audi.tt": "FF7929",
                "vehicle.tesla.cybertruck": "CCCCCC", "vehicle.dodge.charger_police_2020": "53C800"}
COLORS = {"car1": "3539E5", "car2": "FF7929", "car3": "00D6FF", "car4": "53C800"}
NAMES = {"vehicle.audi.tt": "AUDI TT", "vehicle.mercedes.coupe_2020": "MERCEDES",
         "vehicle.ford.mustang": "MUSTANG", "vehicle.tesla.model3": "TESLA MODEL 3",
         "vehicle.tesla.cybertruck": "CYBERTRUCK",
         "vehicle.dodge.charger_police_2020": "POLICE CHARGER",
         "vehicle.dodge.charger_police": "POLICE CHARGER",
         "vehicle.jeep.wrangler_rubicon": "JEEP WRANGLER"}


def stamp(t):
    ticks = int(round(max(0, t) * 100))
    return "%d:%02d:%02d.%02d" % (ticks // 360000, ticks // 6000 % 60, ticks // 100 % 60, ticks % 100)


def speed_hud(meta, start, duration, filename, positions=True):
    """A sorted scoreboard, with model names and measured speeds, on the right."""
    samples = meta.get("speed_samples") or [
        dict(t=s["t"], speeds={c["car"]: c["speed"] if c.get("finished") is None and not c.get("dnf") else None
                              for c in s["cars"]}) for s in meta["samples"]]
    times = [s["t"] for s in samples]
    standings = meta.get("standings_samples") or meta.get("samples", [])
    standing_times = [s["t"] for s in standings]
    same_model = len(set(c.get("model") for c in meta["cars"])) == 1
    boundaries = sorted(set([0.0] + [t - start for t in times + standing_times if start < t < start + duration] + [duration]))
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
WrapStyle: 2
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Speed,DejaVu Sans,22,&H00FFFFFF,&H00FFFFFF,&H90000000,&H90000000,1,0,0,0,100,100,0,0,1,1,0,7,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    def event(lo, hi, text, layer=1):
        return "Dialogue: %d,%s,%s,Speed,,0,0,0,,%s\n" % (layer, stamp(lo), stamp(hi), text)
    title = 'RACE STANDINGS' if positions else 'FINISH DUEL'
    car_header = 'POS / CAR' if positions else 'CAR'
    rows = [event(0, duration, r"{\an7\pos(0,0)\p1\bord0\shad0\1c&H111111&\alpha&H30&}m 900 60 l 1252 60 1252 306 900 306", 0),
            event(0, duration, r"{\pos(918,76)\fs19}" + title),
            event(0, duration, r"{\pos(918,108)\fs12\c&HBBBBBB&}" + car_header),
            event(0, duration, r"{\an9\pos(1235,108)\fs12\c&HBBBBBB&}KM/H")]
    for lo, hi in zip(boundaries, boundaries[1:]):
        sample = samples[max(0, bisect_right(times, start + lo + .001) - 1)]
        now = start + lo + .001
        # a car that has crossed the line keeps its classification for the rest of the video
        crossed = {}
        for racer in meta["cars"]:
            when = racer.get("finish_film_time")
            if when is None and racer.get("finish") is not None:
                when = racer["finish"] + meta["args"].get("countdown", 3)
            if when is not None and now >= when:
                crossed[racer["name"]] = when

        ranks = {}
        if standings:
            state = standings[max(0, bisect_right(standing_times, start + lo + .001) - 1)]["cars"]
            def order(c):
                if c["car"] in crossed:
                    return 0, crossed[c["car"]]
                if c.get("finished") is not None:
                    return 0, c["finished"] + meta["args"].get("countdown", 3)
                return (2 if c.get("dnf") else 1), -c.get("s", 0)
            ranks = {c["car"]: i + 1 for i, c in enumerate(sorted(state, key=order))}
        ordered = sorted(meta["cars"], key=lambda c: ranks.get(c["name"], int(c["name"][-1]))) if positions else meta['cars']
        for i, car in enumerate(ordered):
            name = car["name"]
            speed = sample["speeds"].get(name)
            model = NAMES.get(car.get("model"), car.get("model", name).split(".")[-1].replace("_", " ").upper())
            identity = "CAR " + name[-1:] if same_model else model
            value = "%3.0f" % speed if speed is not None else ("DNF" if car.get("dnf") else "--")
            if positions and name in crossed:
                value = "FINISHED"
            color = MODEL_COLORS.get(car.get("model")) or COLORS.get(name, "FFFFFF")
            y = 139 + 38 * i
            prefix = 'P%d ' % ranks.get(name, i+1) if positions else ''
            label = r"{\pos(918,%d)\c&H%s&}%s%s" % (y, color, prefix, identity)
            rows.append(event(lo, hi, label))
            size = r"\fs15" if value == "FINISHED" else ""
            rows.append(event(lo, hi, r"{\an9\pos(1235,%d)\c&HFFFFFF&%s}%s" % (y, size, value)))
    filename.write_text(header + "".join(rows))
    return "ass='%s'" % str(filename.resolve()).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")

def finish_filter(meta, start, duration, car=None):
    """One English crossing flash, never a persistent per-car finished status."""
    windows = []
    for racer in meta["cars"]:
        if racer.get("finish") is None or (car and racer["name"] != car):
            continue
        measured = racer.get('finish_film_time')
        relative = (measured if measured is not None else racer["finish"] + meta["args"].get("countdown", 3)) - start
        lo, hi = max(0, relative - .1), min(duration, relative + .85)
        if hi > lo:
            windows.append((lo, hi))
    if not windows:
        return ""
    enable = "+".join("between(t,%.3f,%.3f)" % (lo, hi) for lo, hi in windows)
    return (",drawtext=fontfile='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf':"
            "text='FINISH':fontcolor=white:fontsize=32:x=(w-tw)/2:y=112:"
            "shadowcolor=black:shadowx=2:shadowy=2:enable='%s'" % enable)
