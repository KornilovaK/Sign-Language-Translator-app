"""Offline bootstrap for the classroom demo."""
from pathlib import Path
import os
import subprocess
import sys
import threading
import webbrowser

os.chdir(Path(__file__).resolve().parent)
if sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
    sys.exit('Please install 64-bit Python 3.12 with venv and pip.')
python = Path('.venv/Scripts/python.exe' if os.name=='nt' else '.venv/bin/python')
if not python.exists():
    subprocess.check_call([sys.executable, '-m', 'venv', '.venv'])
subprocess.check_call([str(python), '-m', 'pip', 'install', '--no-index', '--find-links=wheels',
                       '--disable-pip-version-check', '-r', 'requirements.txt'])
if '--check' in sys.argv:
    subprocess.check_call([str(python), '-m', 'unittest', 'signscope.test_app'])
else:
    if '--no-browser' not in sys.argv:
        threading.Timer(2, webbrowser.open, args=['http://127.0.0.1:8770']).start()
    subprocess.run([str(python), '-m', 'uvicorn', 'signscope.app:app', '--host', '127.0.0.1', '--port', '8770'],check=True)
