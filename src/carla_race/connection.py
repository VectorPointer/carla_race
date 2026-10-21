import carla


def connect(host="127.0.0.1", port=2000, timeout=20.0, map_name=None):
    """Connect to the server, optionally load a map, and leave it in asynchronous mode."""
    client = carla.Client(host, port)
    client.set_timeout(timeout)
    # Check before get_world(): incompatible RPC data can abort the native client.
    client_version = client.get_client_version()
    server_version = client.get_server_version()
    if client_version.split("-")[0] != server_version.split("-")[0]:
        raise RuntimeError(
            f"Incompatible CARLA versions at {host}:{port}: "
            f"Python API {client_version}, server {server_version}. "
            f"Start CARLA {client_version} or install the Python API matching the server."
        )
    if map_name and not client.get_world().get_map().name.endswith(map_name):
        client.load_world(map_name)
    world = client.get_world()
    settings = world.get_settings()
    settings.synchronous_mode = False
    settings.fixed_delta_seconds = None
    world.apply_settings(settings)
    return client, world
