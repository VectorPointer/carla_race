# carla_race

Algoritmo de conducción para una carrera en un tramo de montaña (CARLA 0.9.15, TSFS12).

## Entorno
- Python 3.10 con `carla`: `~/envs/carla310/bin/python` (kernel de Jupyter: "CARLA 0.9.15 (py3.10)").
- Servidor: `./CarlaUE4.sh` en `/courses/tsfs12/CARLA_0.9.15` (puerto 2000).
- Mapa de partida: `Town04` (carreteras de montaña). Mapas disponibles: Town01-07, 10HD, 11, 12, 13, 15.

## Uso
```bash
cd ~/carla_race
PYTHONPATH=src python scripts/hello_race.py --map Town04
```

## Estructura
- `src/carla_race/` — código del algoritmo (conexión, ruta, control).
- `scripts/` — scripts ejecutables.
- `notebooks/` — experimentos.
