"""Make Bash virtualenv activation load CARLA's native libraries and Python paths."""
from pathlib import Path
import shlex
import sys


def configure(venv):
    activation = venv / 'bin' / 'activate'
    text = activation.read_text()
    marker = '# CARLA race environment hook'
    if marker not in text:
        environment = Path(__file__).resolve().parent / 'carla_env.sh'
        text += '\n' + marker + '\nsource ' + shlex.quote(str(environment)) + '\n'
        activation.write_text(text)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    configure(Path(sys.argv[1]) if len(sys.argv) > 1 else root / '.venv')
