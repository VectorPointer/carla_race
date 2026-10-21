# carla_race

Driving algorithm for a race on a mountain road (CARLA 0.9.15, TSFS12).

## Environment
- CARLA 0.9.15 requires the Python 3.7 egg available in `/courses/tsfs12/CARLA_0.9.15/PythonAPI/carla/dist`.
- The compatible interpreter is `/opt/liu/poky/2023r/python3.7_linux/bin/python3.7`; its shared library requires `LD_LIBRARY_PATH`.
- Server: `./CarlaUE4.sh` in `/courses/tsfs12/CARLA_0.9.15` (port 2000).
  The server and Python API must match: this setup uses **0.9.15**. A 0.9.16 server
  requires its own matching Python API/environment. The connection checks versions
  before querying the world, because incompatible versions can crash the native client.
- Starting map: `Town04` (mountain roads). Available maps: Town01-07, 10HD, 11, 12, 13, 15.

## Usage
```bash
cd ~/carla_race
bash scripts/install_example_dependencies.sh  # once, installs race dependencies in .venv/
source scripts/carla_env.sh
python3 PythonAPI/examples/generate_traffic.py --number-of-vehicles 30 --number-of-walkers 10
```

### Autonomous race

`scripts/race.py` retains the original entry point from commit `e603f0e`.
Its driving policy in `driver.py` is also restored, including feedback gains
`k_y=0.6`, `k_psi=2.3` and the `0.2` speed factor. Shared route-planning fixes remain.
Video features live separately in `race_cinematic.py` and `cinematic_driver.py`.

```bash
python3 scripts/race.py --length 5000 --racers 2  # original race, random A* route
python3 scripts/race_cinematic.py --racers 4     # cinematic race, fixed Town04 circuit
python3 scripts/race.py --traffic 30 --obstacles 5 --speed 2
```
Keys in the pygame window:
- `C` CARLA camera free/follow
- `TAB` switch car
- `+`/`-` simulation speed (x0.1 … x8, max)
- `L` trajectories in the window
- `K` trajectories in CARLA,
- `A` A* route nodes (magenta, yellow in junctions)
- `S` sensors
- `M` autonomous/manual
- `T` record telemetry
- `P`/`SPACE` pause
- `ESC`/`Q` quit.

Manual driving (`M` on the selected car):
- arrows `UP` throttle
- `DOWN` brake
- `LEFT`/`RIGHT` steer
- `R` reverse gear
- `B` handbrake

`M` again (or `TAB` to another car) gives the car back to the
autonomous driver, which continues from wherever the car is. The sensors keep working while driving manually.

If a car gets stuck (wedged against a barrier, spun, blocked by a stopped car), the driver reverses a few metres turning the nose towards the free side and continues.

The cars perceive the other cars and obstacles only through five roof-mounted LiDARs
(`src/carla_race/perception.py`): a long-range front one (120 m, 50 deg), two at +-45 deg (80 m)
and two lateral ones (30 m) for cars alongside. The point cloud is filtered to the road, the ground is removed,
the remaining points are clustered into boxes and tracked over time to estimate their velocity.
No other actor is queried from the simulator.

With `S` (on by default) the window shows what the selected car perceives: obstacle points
(white), 3D boxes of the tracked objects with their predicted motion (constant velocity, 3 s),
and a top-down radar with the whole point cloud, the field of view of each LiDAR and the chosen
trajectory. Colours: red = in conflict with the chosen
trajectory (the car brakes for it), orange = blocks the racing line (the car swerves),
yellow = alongside, cyan = tracked ahead.

### Cinematic recording and short films

All options in this section belong to **`scripts/race_cinematic.py`**.
It uses Town04 exclusively and loads it if another map is open.
The default cinematic race uses `CinematicDriver` with the original pure-pursuit
steering: Ford Mustang and Audi TT on the front row, Tesla Cybertruck and
black/white Dodge Charger police car on the rear row. Police livery and warning
lights are preserved. Physics, LiDAR, grip adaptation and the lateral controllers
are shared with the original driver; cinematic launch, pedal, overtaking and
drive-on policies are isolated in `src/carla_race/cinematic_driver.py`.
`--cars` overrides this list (for example `--cars vehicle.tesla.model3` for equal vehicles).
`--drivers` repeats the supplied controllers across the grid; the default is `pursuit`.
`pursuit,state,nonlinear,mpc` assigns a distinct lateral controller to each of four cars.

`--race-mode race` is the default cinematic competition mode. A pace organiser
smoothly reduces the current leader's accelerator when it pulls away from the moving
group. If P1 and P2 both escape more than 24 m ahead of P3, the front pair can
coast together toward a target of at least 115 km/h on fast sections. The pursuing
cars remain unrestricted. This assistance never applies the brakes, teleports a car
or chooses a winner. Losing the lead clears the leader-only limit; a breakaway
pair limit ends as soon as P3 closes the split. Once anyone finishes, all remaining cars race without pace
limits: P2 is never slowed as a new "leader of the remaining cars".
Curves and real obstacle constraints can still require braking.
Drivers remain free to pass a coasting leader. `--race-mode comparison` disables this grouping; use it for
controller measurements and benchmarks. Race-mode lap times are not benchmark results.
Pack assistance (`--close-finish`, enabled by default) starts after
50 m. Its minimum target is 108 km/h on fast sections, bounded by the normal
corner profile. It follows the moving pack's pace before the final sector and
the nearest chaser in the last sector. The extra P2 limit applies only to a
breakaway pair, ends 350 m before the finish, and does not restrict an ordinary
close P1/P2 duel. A percentage
of the leader's own profile is deliberately avoided here: it can exceed a
slower rival's full speed and make regrouping impossible. `--no-close-finish`
selects the less compact baseline pacing. The final pair is released in the last
100 m once grouped, and always in the final 20 m. Baseline pacing instead keeps
at least 126 km/h and 75% of the profile on fast sections and releases 130 m
before the finish. Comparison mode bypasses both.

The cinematic driver requests a passing lane before reaching a slower rival.
An additional rear LiDAR detects an approaching attacker, allowing one defensive
move with a cooldown; the defender holds its line once the rival is alongside.
Road bounds, grip and collision costs still decide which requests are feasible.
These tactics and the rear sensor are disabled in comparison mode. The original
driver, physics and perception module are unchanged.

Braking by the leader creates an overtaking opportunity **only if there is a drivable,
clear route around it**. The cinematic driver evaluates lateral paths using LiDAR and
predicts their conflicts. It prefers a clear passing path to following a slower car;
when both sides are occupied, or road width/grip is insufficient, it brakes. Adjacent
car conflicts now cost more than waiting behind a leader, fixing a case where the
planner preferred cutting into an occupied lane. A rival avoided by the selected
passing path no longer imposes its slower approach profile. Emergency braking requires
closing on a nearby rival; inflated envelope overlap with a faster car pulling away
must not trigger full braking. Arrival prediction uses physically reachable acceleration,
which prevents unnecessary grid escape manoeuvres. Corner and emergency braking stay active.
Small overspeed is handled by coasting. Corner feedforward is used only near its own
speed profile, independently of a lower traffic target. `cars.csv` records `brake_reason`
(`corner`, `corner_near_rival`, `traffic`, `collision_risk`, `recovery`, or `none`)
for offline inspection. Pedal release can briefly leave a residual brake command after
the requested braking reason becomes `none`.

The default `--grid paired` places cars two abreast where the road permits, with 8 m
between rows (`--grid-row-gap 16` gives the rear row more launch room;
`--grid single` retains the 8 m single-file layout). All cars are held on
their brakes until a simultaneous release after `--countdown` (default 3 s). Drivers
keep their initial lane for the first 5 s when free; obstacle avoidance stays active.
A 4 s launch grace period uses the normal minimum obstacle clearance and delays reverse
recovery, avoiding the old cascade of stand-offs and reversing in the starting queue.

The cinematic executable always uses **Town04** and defaults to `--circuit scenic`:
approximately 3.2 km from spawn 205, through the outer S bends,
a short section of town (checkpoints 162, 167 and 192), the bridge and the tight
interchange ramps (300 and 135). It is a mixed circuit, rather than a tour of every
street. **This circuit already uses A***: each consecutive pair of fixed checkpoints
is connected by CARLA's A* planner. Keeping those checkpoints in order retains the
outer curves, town section and ramps; a single start-to-finish A* search could take
a shortcut. The retained checkpoints keep their original order. The finish is fixed by those
checkpoints; `--length` applies to the optional `flow`/`random` circuits.
`--circuit flow` follows the connected road ahead; `random` uses random A* destinations
and deliberately changes the circuit shape. Both options still use Town04.
The finish is followed by
`--runoff` metres of road (default 600). Finishing
records the result while the car keeps driving. A straight transverse stripe and finish gate
mark the crossing. Each car continues until it is at least `--despawn-distance` metres
beyond the line (default 60) and at least 2 s past its finish time, then disappears.
The speed profile has no forced zero at the end; cornering, vehicle limits and LiDAR
avoidance still determine the attainable speed. The simulation continues for
`--after-finish` seconds after everyone finishes (default 5). Both the interactive view
and cinematic director switch to a fixed finish camera as cars approach. The finish
markings are non-colliding, short-lived graphics refreshed only during the race.

```bash
source scripts/carla_env.sh
# Mixed race: Mustang/Audi in front; Cybertruck/police behind; all CinematicDriver.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/race_cinematic.py \
  --race-mode race --racers 4 --drivers pursuit --grid paired --circuit scenic \
  --runoff 2000 --obstacles 0 --countdown 3.1 \
  --cinematic out/cinematic/mixed_action_v4 --max-time 360 --record

# Equal Teslas, a different lateral controller for each car (comparison footage).
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/race_cinematic.py \
  --race-mode comparison --racers 4 --cars vehicle.tesla.model3 --drivers pursuit,state,nonlinear,mpc \
  --grid paired --circuit scenic --runoff 1600 --obstacles 0 --countdown 3.1 \
  --cinematic out/cinematic/comparison_cinematic_v4 --max-time 220 --record
```

`--cinematic DIRECTORY` writes `director_raw.mp4`, `car1_raw.mp4`, etc., plus `film.json`
with results, timecodes and camera selections. Five RGB sensors record synchronized frames
at 1280×720 and 20 fps by default (`--film-fps`, `--film-width`, `--film-height`). The
four vehicle cameras use rigid mounts; the director reuses their exact sensor frames
instead of separately moving a world camera before physics. The fifth sensor supplies
the grid opening and the fixed finish view. The viewport updates after capture.
Recording can run below real time on screen while preserving every fixed-step frame.
The race director frames a nearby pair in the same shot, keeps the pair for that shot, and
alternates chase, frontal, aerial and side views. Comparison cameras retain individual views. Car cameras
also change angle, giving separate footage for each strategy. The recording has no debug
HUD. Cinematic mode temporarily uses dry, low-sun lighting and restores the original
weather and simulation settings on exit. Camera access to actor poses is used only for
filming and pace organisation; the drivers continue to perceive rivals through LiDAR.
`film.json` records speeds, camera coverage and measured contacts/overtakes/blocks.
The director focuses on incidents as they occur. Contacts are kept even at low speed;
passing requires a sustained order change, nearby cars on the same level and compatible headings.
The event detector does not command a vehicle. Use `scripts/enrich_film_standings.py`
with the recording and telemetry directories to add measured standings at 10 Hz.

Install `ffmpeg`/`ffprobe` on the host. Edit with the system Python, which does not need CARLA:

```bash
/usr/bin/python3 scripts/make_highlights.py out/cinematic/mixed_action_v4 \
  out/cinematic/carrera_action_v4.mp4 --max-duration 55 \
  --audio out/cinematic/audio/gas_gas_gas.mp3 --audio-start 75
/usr/bin/python3 scripts/make_montage.py out/cinematic/comparison_cinematic_v4 \
  out/cinematic/04_mpc_24s.mp4 --car car4 --duration 24 \
  --audio out/cinematic/audio/gas_gas_gas.mp3 --audio-start 75

# Optional six-second photo classification, generated from this recording's actual cars/results.
/usr/bin/python3 scripts/make_results_grid.py out/cinematic/mixed_action_v4 \
  out/cinematic/final_results.png
/usr/bin/python3 scripts/make_highlights.py out/cinematic/mixed_action_v4 \
  out/cinematic/race_with_results.mp4 --max-duration 60 \
  --results-card out/cinematic/final_results.png \
  --audio out/cinematic/audio/gas_gas_gas.mp3 --audio-start 75
```

The highlights editor reserves roughly half of the available race section for moving
race footage spread across the beginning, middle and late race: approaching rivals,
fast attacks and challenging corners. Each ordinary race clip requires a moving
rival within 32 m throughout the clip; fast solo laps do not qualify as action.
It includes trailing pairs still racing after the first finisher and selects
measured contacts, overtakes and blocks. It uses a
car's own camera when the director did not cover the moment of impact, and can include
one alternate-angle slow-motion replay explicitly labelled `REPLAY`. It then selects
close racing, brief fast attacks, the outer bends, town section and a finish crossing.
There is no fixed-duration filler. The edit decision list records each event and source.
Use `scripts/score_race_take.py RECORDING_DIRECTORY` to compare overtakes and
close moving duels across takes before reviewing the camera footage.

The main overlay is a right-hand **RACE STANDINGS** scoreboard, sorted P1–P4, with vehicle
names and measured km/h. Everything visible is English. `FINISH` flashes only around a
crossing; removed cars show `--`. The individual strategy editor retains its controller
labels. Music, grading, letterboxing and fades are applied by the editor.

For real visual casting photos of a reproducible random vehicle sample (empty scene):

```bash
source scripts/carla_env.sh
python3 scripts/capture_vehicle_casting.py --seed 41 --count 16 \
  --output out/cinematic/vehicle_casting_v3
```

It uses the map currently open, makes group/individual RGB photographs, and restores
weather/settings and removes its actors. `casting.json` records models and seed. These
are visual trials, not lap-time benchmarks. All renders live in ignored `out/`.
Run regression checks with `python3 -m unittest discover -s tests -v`.

### Telemetry
Press `T` during the race to start recording and `T` again to stop: only the stretches you choose
are saved, each as a numbered segment. `--record` records from the start, `--no-telemetry`
disables it. Everything goes to `runs/<date>_<map>_seed<N>/` (ignored by git), created the first
time recording starts:

| file | content |
|---|---|
| `meta.json` | arguments, driver and LiDAR parameters, vehicles and limits, props, segments, results |
| `path.npz` | route (s, xy, z, yaw, curvature, lateral bounds) and the speed profile of each car |
| `cars.csv` | state and commands of every car at every step (20 Hz) |
| `tracks.csv` | objects perceived by each car's LiDARs (10 Hz) |
| `truth.csv` | real pose of every vehicle (10 Hz), for evaluation only: the drivers never read it |
| `events.jsonl` | collisions, race/reverse/manual changes, replans, finish, record start/stop |

`scripts/bench.py` records the whole run.

### Headless benchmark
```bash
python3 scripts/bench.py --start 10 --length 3000 --racers 1 --obstacles 0
```
Runs the race without a window as fast as the server allows and prints time, top speed,
collisions and how far each car left the road band. A car that stays in the same spot for
`--stall-time` simulated seconds (default 20) ends the run.

### Analysis of a recorded run (`analysis/`)
```bash
python3 analysis/analyze_run.py runs/<name> [--car car1]          # summary + report_<car>.png
python3 analysis/plot_stretch.py runs/<name> --s0 840 --s1 960    # close-up of one stretch
```
`analyze_run.py` prints where time is lost against the speed profile and why (obstacle, braking
with nothing ahead, sliding, leaving the band), collisions and tracking error, and saves a figure
with the map coloured by speed and the signals along the route. `plot_stretch.py` draws the road
band, edges, racing line and the cars' positions in one stretch.

The setup is done once per terminal. After that you can run any Python script
of the project with `python3`, and the `carla` module will be available.

The installer uses CARLA's Python 3.7 to create `.venv/`, reusing compatible scientific
packages from the course installation. It installs `pygame` (race window) and `casadi`
(MPC strategy), plus the runtime dependencies in `requirements.txt`. It does not modify
the shared interpreter. Downloads use the system Python (`/usr/bin/python3`, with pip)
over HTTPS, then installation runs offline under Python 3.7. This also works when the
course interpreter cannot load `libssl.so.1.1`. Override `CARLA_DOWNLOAD_PYTHON` to use
another system interpreter with pip and working HTTPS. Run it again to restore missing dependencies:

```bash
bash scripts/install_example_dependencies.sh
source scripts/carla_env.sh
python3 scripts/race.py --help
```

Always install packages with `python3 -m pip` **after** sourcing `carla_env.sh`:
the project wrappers select `.venv/` when present. A plain `pip` command can point to a
different Python. If that interpreter cannot use HTTPS or `pygame` is missing, rerun
the installer above.

The installer also configures Bash activation (`source .venv/bin/activate`) to load
`carla_env.sh`. A standard virtualenv alone does not set the native library path
required by the course Python. If Python fails to start with
`libpython3.7m.so.1.0: cannot open shared object file`, run
`source scripts/carla_env.sh` in that terminal. To update an existing virtualenv's
activation without reinstalling dependencies, run:

```bash
/usr/bin/python3 scripts/configure_venv_activation.py
source .venv/bin/activate
python3 scripts/race.py --help
```

## Structure
- `src/carla_race/` — algorithm code (connection, route, control).
- `scripts/` — executable scripts.
- `notebooks/` — experiments.

## Windows

### setup
install python 3.7 and Carla 0.9.15.  
`winget install Python.Python.3.7 --source winget`  
https://github.com/carla-simulator/carla/releases/tag/0.9.15/  

optional: create virtual enviorment  
`py -3.7 -m venv .venv`  
activate virtual enviorment  
`.venv\Source\activate`  
`python -m pip install --upgrade pip`  

install carla .whl  
`pip install C:\\...\WindowsNoEditor\PythonAPI\carla\dist\carla-0.9.15-cp37-cp37m-win_amd64.whl`  

install carla requirements  
shapely version does not exist for windows, modify requirements.txt from  
`Shapely==1.6.4.post2` to `Shapely`  
`pip install -r .\PythonAPI\carla\requirements.txt`  

### Initialize server
`cd "C:\CARLA_0.9.15\WindowsNoEditor"`  
`.\CarlaUE4.exe -quality-level=Low -carla-rpc-port=2000`  

### 
Before executing any script(CMD):
- `set "PYTHONPATH=%CD%\src"`  

Optional example - initialize traffic
`python PythonAPI/examples/generate_traffic.py --number-of-vehicles 30 --number-of-walkers 10`  

first race
```bash
python scripts/race.py --length 5000 --racers 2 
```
2 cars, ~5 km
```bash
python scripts/race.py --traffic 30 --obstacles 5 --speed 2
```
