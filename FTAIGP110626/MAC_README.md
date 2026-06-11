# Running Formula Trinity GP On Mac

These steps run the Python version of Formula Trinity GP (`AIGPV2`) from Terminal.

## 1. Open The Project Folder

Unzip the package, then open Terminal in the extracted `FTAIGP110626` folder.

If the folder is in Downloads:

```bash
cd ~/Downloads/FTAIGP110626
```

## 2. Install Python

Use Python 3.11 or newer.

Check what is installed:

```bash
python3 --version
```

If macOS says `python3` is not found, install Python from python.org or Homebrew, then open a new Terminal window and check again.

## 3. Create A Virtual Environment

Create a local Python environment for the simulator dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

After activation, your Terminal prompt usually starts with `(.venv)`.

## 4. Run The Viewer

Start the standard viewer:

```bash
python -m aigp
```

Start the advanced 3D viewer:

```bash
python -m aigp --advanced
```

On some Macs, MuJoCo windows may need the `mjpython` launcher installed with the `mujoco` package:

```bash
mjpython -m aigp
```

## 5. Run Headless Commands

Run a short no-window smoke test:

```bash
python -m aigp --headless --max-steps 600
```

Save race results:

```bash
python -m aigp --headless --lap-target 1 --results-json .rendered/results.json --results-csv .rendered/results.csv
```

Create a new driver file:

```bash
python -m aigp create-driver my_new_bot
```

Run tests:

```bash
python -m unittest discover -s tests -v
```

## Troubleshooting

If dependencies fail to install, make sure the virtual environment is active and update packaging tools:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

If Terminal says a command is not found after installing Python or Homebrew, close Terminal, open it again, and retry from the `FTAIGP110626` folder.

If the viewer opens slowly the first time, let it finish loading MuJoCo, pygame, and the track assets.
