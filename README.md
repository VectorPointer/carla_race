# carla_race

Driving algorithm for a race on a mountain road (CARLA 0.9.15, TSFS12).

[![Four autonomous cars racing in CARLA](docs/clips/fun-race.gif)](docs/clips/fun-race.mp4)

*A montage we made for fun, not a demo of how the project works.
Click it to watch [the full video](docs/clips/fun-race.mp4) (57 s, with sound).
It was filmed with the code in the [`fun-race`](https://github.com/VectorPointer/carla_race/tree/fun-race) branch.*

## Environment
- CARLA 0.9.15 requires the Python 3.7 egg available in `/courses/tsfs12/CARLA_0.9.15/PythonAPI/carla/dist`.
- The compatible interpreter is `/opt/liu/poky/2023r/python3.7_linux/bin/python3.7`; its shared library requires `LD_LIBRARY_PATH`.
- Server: `./CarlaUE4.sh` in `/courses/tsfs12/CARLA_0.9.15` (port 2000).
- Starting map: `Town04` (mountain roads). Available maps: Town01-07, 10HD, 11, 12, 13, 15.

## Usage
```bash
cd ~/carla_race
source scripts/carla_env.sh
python3 PythonAPI/examples/generate_traffic.py --number-of-vehicles 30 --number-of-walkers 10
```

### Autonomous race
```bash
python3 scripts/race.py --length 5000 --racers 2            # 2 cars, ~5 km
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

To install or rebuild the example dependencies with `uv`:

```bash
python3.12 -m pip install --user --break-system-packages uv
./scripts/install_example_dependencies.sh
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