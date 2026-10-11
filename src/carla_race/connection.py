import carla


def connect(host="127.0.0.1", port=2000, timeout=20.0, map_name=None):
    """Conecta con el servidor, opcionalmente carga un mapa y lo deja en modo asíncrono."""
    client = carla.Client(host, port)
    client.set_timeout(timeout)
    if map_name and not client.get_world().get_map().name.endswith(map_name):
        client.load_world(map_name)
    world = client.get_world()
    settings = world.get_settings()
    settings.synchronous_mode = False
    settings.fixed_delta_seconds = None
    world.apply_settings(settings)
    return client, world
