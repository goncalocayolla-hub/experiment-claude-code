"""
Mercedes-AMG F1 W17 (2026) - Kimi Antonelli #12 - procedural 3D replica.
STANDALONE single-file version (body generator + scene + renderer).

HOW TO RUN
----------
1) Install the dependencies (once).  bpy = Blender as a Python module.
   bpy 5.x needs Python 3.13; bpy 4.x needs Python 3.11.  The easiest route:

       conda create -n f1 python=3.13 -y
       conda activate f1
       pip install bpy numpy scikit-image

2) Run it from that environment (terminal / Anaconda Prompt):

       python w17_replica.py                       # quick hero render (1280x720)
       python w17_replica.py --views hero side rear front top detail track --res 1920 1080 --samples 160
       python w17_replica.py --glb w17.glb --views # export the 3D model only, no render
       python w17_replica.py --save-blend w17.blend --views   # open in Blender afterwards

   Images are written to a "renders" folder next to this file.
   In Spyder: select the "f1" environment as the Python interpreter
   (Preferences > Python interpreter; it needs `pip install spyder-kernels` there),
   then Run > Configuration per file > command line options to pass arguments.

Rendering is CPU path tracing: ~1-6 min per image at 1280x720 on a laptop.
"""
import sys

_missing = []
for _mod, _pip in (("numpy", "numpy"), ("skimage", "scikit-image"), ("bpy", "bpy")):
    try:
        __import__(_mod)
    except ImportError:
        _missing.append(_pip)
if _missing:
    raise SystemExit(
        "\nMissing packages: " + ", ".join(_missing) +
        f"\nYou are running Python {sys.version.split()[0]} ({sys.executable})."
        "\nInstall with:   pip install " + " ".join(_missing) +
        "\nNote: 'bpy' 5.x requires Python 3.13 (bpy 4.x requires 3.11). If pip cannot find bpy,"
        "\ncreate an environment:  conda create -n f1 python=3.13 -y && conda activate f1"
        "\n                        pip install bpy numpy scikit-image\n")

import numpy as np
from skimage import measure


# ======================================================================
# PART 1 - bodywork signed-distance field (formerly sdf_body.py)
# ======================================================================
