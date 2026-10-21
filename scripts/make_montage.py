"""Edit a CARLA cinematic recording into a short music-backed film.

Run with the system Python: it needs ffmpeg/ffprobe, not the CARLA API.
Selections and source timecodes are saved next to each export for reproducibility.
"""
import argparse
import json
from pathlib import Path
import subprocess

from race_video_hud import speed_hud, finish_filter

LABELS = {"Driver": "PURE PURSUIT", "StateFeedbackDriver": "STATE FEEDBACK",
          "NonlinearStateFeedbackDriver": "NONLINEAR FEEDBACK", "MPCDriver": "MPC",
          "CinematicDriver": "PURE PURSUIT", "CinematicStateFeedbackDriver": "STATE FEEDBACK",
          "CinematicNonlinearStateFeedbackDriver": "NONLINEAR FEEDBACK", "CinematicMPCDriver": "MPC"}
COLORS = {"car1": "0xe53935", "car2": "0x2979ff", "car3": "0xffd600", "car4": "0x00c853"}
MODELS = {"vehicle.audi.tt": "AUDI TT", "vehicle.mercedes.coupe_2020": "MERCEDES COUPE",
          "vehicle.ford.mustang": "FORD MUSTANG", "vehicle.tesla.model3": "TESLA MODEL 3"}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def run(command):
    subprocess.run(command, check=True)


def length(filename):
    return float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(filename)
    ], text=True).strip())


def region(state):
    x, y = state.get("x", 0.0), state.get("y", 0.0)
    if 100 < x < 375 and -340 < y < -90:
        return "TOWN STREETS"
    if x < -60 and y < -35:
        return "OUTER CURVES"
    if abs(x) < 165 and abs(y) < 160:
        return "INTERCHANGE"
    return "RACE PACE"



def finish_endings(meta, car, clip_length):
    if not any(shot["shot"] == "finish" for shot in meta["shots"]):
        return []
    finishes = [r["finish"] + meta["args"].get("countdown", 3.0) for r in meta["cars"]
                if r["finish"] is not None and (car is None or r["name"] == car)]
    if not finishes:
        return []
    # Three seconds per crossing leave time to see each car clear the line and disappear.
    times = [t - .2 for t in sorted(finishes)]
    return [max(0.0, min(t, meta["duration"] - clip_length - .05)) for t in times]

def select_shots(meta, car, duration, clip_length):
    """Keep the launch, then balance outer curves, town streets and tight ramps."""
    count = int(round(duration / clip_length))
    starts = [float(s["t"]) for s in meta["shots"] if float(s["t"]) + clip_length < meta["duration"]]
    candidates = []
    finish_times = [r["finish"] for r in meta["cars"] if r["finish"] is not None]
    before_finish_camera = min(finish_times) + meta["args"].get("countdown", 3) - 5 if finish_times else float("inf")
    for start in starts:
        if car is None and start + clip_length > before_finish_camera:
            continue  # Empty finish-camera intervals belong only in the selected crossings.
        featured = car or max((s for s in meta["shots"] if s["t"] <= start + .01), key=lambda s: s["t"])["car"]
        nearby = [c for sample in meta["samples"] if start <= sample["t"] < start + clip_length
                  for c in sample["cars"] if c["car"] == featured and c["speed"] > 45
                  and not c["dnf"] and c["finished"] is None]
        if nearby:
            middle = nearby[len(nearby) // 2]
            candidates.append((start, region(middle)))
    if not candidates:
        raise RuntimeError("No moving race shots available")
    opening = [] if car else starts[:min(2, count)]
    available = [(t, r) for t, r in candidates if t not in opening]
    endings = finish_endings(meta, car, clip_length)[:max(0, count - len(opening) - 1)]
    wanted = count - len(opening) - len(endings)
    chosen = []
    if car is None and wanted >= len(meta["cars"]):
        # Give every competitor a hero shot, preferring a nearby rival to a solo straight.
        for competitor in meta["cars"]:
            options = []
            for t, area in available:
                shot = max((s for s in meta["shots"] if s["t"] <= t + .01), key=lambda s: s["t"])
                if shot["car"] != competitor["name"] or t < 6:
                    continue
                sample = min(meta["samples"], key=lambda s: abs(s["t"] - t - 1.5))
                ego = next(c for c in sample["cars"] if c["car"] == competitor["name"])
                rivals = [abs(c["s"] - ego["s"]) for c in sample["cars"] if c["car"] != ego["car"] and not c["dnf"]]
                options.append((min(rivals) if rivals else 1000.0, t))
            if options:
                chosen.append(min(options)[1])
    if meta["args"].get("circuit") == "scenic":
        for name in ("OUTER CURVES", "TOWN STREETS", "INTERCHANGE"):
            options = [t for t, r in available if r == name and t not in chosen]
            existing = sum(1 for t, r in available if r == name and t in chosen)
            n = min(len(options), max(0, wanted // 3 - existing), wanted - len(chosen))
            chosen.extend(options[int(round(i * (len(options) - 1) / max(n - 1, 1)))] for i in range(n))
    rest = [t for t, _ in available if t not in chosen]
    n = wanted - len(chosen)
    if not rest:
        rest = [t for t, _ in candidates]
    chosen.extend(rest[int(round(i * (len(rest) - 1) / max(n - 1, 1)))] for i in range(n))
    return opening + sorted(chosen) + endings


def edit(recording, output, audio=None, audio_start=75.0, car=None, duration=60.0, title=None):
    with open(recording / "film.json") as f:
        meta = json.load(f)
    raw = recording / ((car or "director") + "_raw.mp4")
    if not raw.is_file():
        raise FileNotFoundError(raw)
    clip_length = 3.0
    duration = round(duration / clip_length) * clip_length
    starts = select_shots(meta, car, duration, clip_length)
    scratch = output.parent / (output.stem + "_edit")
    scratch.mkdir(parents=True, exist_ok=True)
    cars = {r["name"]: r for r in meta["cars"]}
    clips, decisions = [], []
    for i, start in enumerate(starts):
        source_shot = max((s for s in meta["shots"] if s["t"] <= start + 0.01), key=lambda s: s["t"])
        featured = car or source_shot["car"]
        strategy = LABELS.get(cars[featured]["strategy"], cars[featured]["strategy"])
        finishing = start in finish_endings(meta, car, clip_length)
        if finishing:
            if car is None:
                crossing = start + .2 - meta["args"].get("countdown", 3.0)
                featured = min((r for r in meta["cars"] if r["finish"] is not None),
                               key=lambda r: abs(r["finish"] - crossing))["name"]
                strategy = LABELS.get(cars[featured]["strategy"], cars[featured]["strategy"])
            model = MODELS.get(cars[featured].get("model", ""), featured.upper())
            label, caption = model, strategy
        elif i == 0:
            label = title or (strategy if car else "TOWN04 / THE RACE")
            caption = "AUTONOMOUS RACING" if car else "4 CARS / ONE ALGORITHM"
        elif i == 1 and not car:
            label, caption = "LIGHTS OUT", "SYNCHRONIZED START"
        else:
            model = MODELS.get(cars[featured].get("model", ""), "")
            label = featured.upper().replace("CAR", "CAR ") + (" / " + model if model else "") + " / " + strategy
            close = min(meta["samples"], key=lambda sample: abs(sample["t"] - start - 1.5))
            state = next(c for c in close["cars"] if c["car"] == featured)
            caption = region(state)  # Live speeds are shown by the four measured HUD counters.
        (scratch / ("label_%02d.txt" % i)).write_text(label)
        (scratch / ("caption_%02d.txt" % i)).write_text(caption)
        label_path = str((scratch / ("label_%02d.txt" % i)).resolve())
        caption_path = str((scratch / ("caption_%02d.txt" % i)).resolve())
        vf = (
            "scale=1280:720,setsar=1,fps=20,"
            "eq=contrast=1.04:saturation=1.08:brightness=-0.012,"
            "drawbox=x=0:y=0:w=iw:h=42:color=black:t=fill,"
            "drawbox=x=0:y=ih-42:w=iw:h=42:color=black:t=fill,"
            "drawbox=x=42:y=574:w=5:h=64:color=%s:t=fill," % COLORS.get(featured, "white")
            + "drawtext=fontfile='%s':textfile='%s':fontcolor=white:fontsize=26:x=60:y=579:shadowcolor=black@0.7:shadowx=2:shadowy=2," % (FONT, label_path)
            + "drawtext=fontfile='%s':textfile='%s':fontcolor=white@0.8:fontsize=14:x=61:y=614:shadowcolor=black@0.7:shadowx=1:shadowy=1" % (FONT, caption_path)
        )
        vf += "," + speed_hud(meta, start, clip_length, scratch / ("speed_%02d.ass" % i))
        vf += finish_filter(meta, start, clip_length, car)
        if finishing and car is None:
            # Earlier recordings briefly returned to the chase camera on the finish tick.
            # Keep timestamps; fps fills that isolated missing frame from its neighbour.
            vf = "select='not(eq(n,3))'," + vf
        if i == 0 and not car:
            for second, number in enumerate(("3", "2", "1")):
                vf += (",drawtext=fontfile='%s':text='%s':fontcolor=white:fontsize=72:"
                       "x=(w-tw)/2:y=82:shadowcolor=black@0.8:shadowx=3:shadowy=3:"
                       "enable='between(t,%s,%s)'" % (FONT, number, second, second + 0.94))
        if i == 1 and not car:
            vf += (",drawtext=fontfile='%s':text='GO':fontcolor=0x69f0ae:fontsize=64:"
                   "x=(w-tw)/2:y=82:shadowcolor=black@0.8:shadowx=3:shadowy=3:enable='lt(t,0.7)'" % FONT)
        if i == 0:
            vf += ",fade=t=in:st=0:d=0.2"
        if i == len(starts) - 1:
            vf += ",fade=t=out:st=2.3:d=0.7"
        clip = scratch / ("clip_%02d.mp4" % i)
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", "%.3f" % start, "-i", str(raw),
             "-t", str(clip_length), "-vf", vf, "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
             "-threads", "2", "-pix_fmt", "yuv420p", str(clip)])
        clips.append(clip)
        decisions.append(dict(at=i * clip_length, source=start, camera=featured, strategy=strategy, shot="finish" if finishing else source_shot["shot"]))
    listing = scratch / "concat.txt"
    listing.write_text("".join("file '%s'\n" % str(c.resolve()).replace("'", "'\\''") for c in clips))
    silent = scratch / "silent.mp4"
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-c", "copy", str(silent)])
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(silent)]
    if audio:
        if length(audio) < audio_start + duration:
            raise RuntimeError("The selected music excerpt is too short")
        command += ["-ss", str(audio_start), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
                    "-af", "loudnorm=I=-14:TP=-1.5:LRA=8,afade=t=in:st=0:d=0.12,afade=t=out:st=%s:d=1.5" % (duration - 1.5),
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    command += ["-c:v", "copy", "-t", str(duration), "-movflags", "+faststart", str(output)]
    run(command)
    manifest = dict(recording=str(recording), output=str(output), duration=length(output),
                    audio=str(audio) if audio else None, audio_start=audio_start if audio else None,
                    source_url="https://www.youtube.com/watch?v=ljwUlY9WW1I" if audio else None, cuts=decisions)
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print("Exported", output, "(%.2f s)" % manifest["duration"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recording", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--audio", type=Path)
    ap.add_argument("--audio-start", type=float, default=75.0)
    ap.add_argument("--car", default=None)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    if args.duration < 3 or args.duration > 66:
        ap.error("duration must be between 3 and 66 seconds")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    edit(args.recording, args.output, args.audio, args.audio_start, args.car, args.duration, args.title)


if __name__ == "__main__":
    main()
