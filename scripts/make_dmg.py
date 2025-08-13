from pathlib import Path
import subprocess
import sys


def main() -> int:
    app = Path('dist/HB Packager.app').resolve()
    assert app.exists(), "Build the app first (make app)"
    settings = Path(__file__).resolve().parent / 'settings.py'
    subprocess.check_call([
        sys.executable, '-m', 'dmgbuild',
        '-s', str(settings),
        'HB Packager', 'dist/HB_Packager.dmg'
    ])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())


