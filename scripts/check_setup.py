"""
Check that everything is ready for the hackathon.

Run from the hackathon folder, with the environment active:

python scripts/check_setup.py

"""
import importlib
import sys
from pathlib import Path

BOOK = Path(__file__).resolve().parents[1]      # the hackathon folder (one level above scripts/)
ok = True

# check packages
print("Python", sys.version.split()[0])
for module in ["numpy", "scipy", "sklearn", "matplotlib", "pandas", "mne", "pyriemann", "jupyterlab"]:
    try:
        m = importlib.import_module(module)
        print(f"  OK       {module:12s} {m.__version__}")
    except Exception as e:                      # missing or broken package
        print(f"  PROBLEM  {module:12s} {e}")
        ok = False

# check data (not really important at this stage)
files = sorted((BOOK / "data").glob("sub-*.mat"))
print(f"\n{len(files)} data files in {BOOK / 'data'}")
if not files:
    print("  PROBLEM  put the sub-*.mat files in the 'data' folder")
    ok = False

# check fhe functions of the hackathon
sys.path.insert(0, str(BOOK))
try:
    import decoding_tools
    print("  OK       decoding_tools.py")
except Exception as e:
    print(f"  PROBLEM  decoding_tools.py: {e}")
    ok = False

print("\nEverything is ready: start JupyterLab with  jupyter lab" if ok
      else "\nSomething is missing (see PROBLEM above): ask the organisers.")
