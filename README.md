# carla_race

Algoritmo de conducción para una carrera en un tramo de montaña (CARLA 0.9.15, TSFS12).

## Entorno
- CARLA 0.9.15 requiere el egg de Python 3.7 disponible en `/courses/tsfs12/CARLA_0.9.15/PythonAPI/carla/dist`.
- El intérprete compatible es `/opt/liu/poky/2023r/python3.7_linux/bin/python3.7`; su biblioteca compartida requiere `LD_LIBRARY_PATH`.
- Servidor: `./CarlaUE4.sh` en `/courses/tsfs12/CARLA_0.9.15` (puerto 2000).
- Mapa de partida: `Town04` (carreteras de montaña). Mapas disponibles: Town01-07, 10HD, 11, 12, 13, 15.

## Uso
```bash
cd ~/carla_race
source scripts/carla_env.sh
python3 PythonAPI/examples/generate_traffic.py --number-of-vehicles 30 --number-of-walkers 10
```

La configuración se hace una vez por terminal. Después puedes ejecutar cualquier
script Python del proyecto con `python3`, y el módulo `carla` estará disponible.

Para instalar o reconstruir las dependencias de los ejemplos con `uv`:

```bash
python3.12 -m pip install --user --break-system-packages uv
./scripts/install_example_dependencies.sh
```

## Estructura
- `src/carla_race/` — código del algoritmo (conexión, ruta, control).
- `scripts/` — scripts ejecutables.
- `notebooks/` — experimentos.