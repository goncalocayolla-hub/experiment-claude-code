"""Merge sdf_body.py + build_w17.py into the single-file w17_replica.py."""
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
sdf = (ROOT / "sdf_body.py").read_text()
bld = (ROOT / "build_w17.py").read_text()

sdf_core = sdf[:sdf.index('if __name__ == "__main__":')]
sdf_core = sdf_core[sdf_core.index('"""', 3) + 3:]
sdf_core = sdf_core.replace("import numpy as np\nfrom skimage import measure\n", "")
sdf_core = sdf_core.replace("def build_body(h=0.004):", "def build_body_sdf(h=0.004):")

b = bld[bld.index("import argparse"):]
b = b.replace('''HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sdf_body  # noqa: E402
''', '''HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
''')
b = b.replace("sdf_body.build_body(", "build_body_sdf(").replace("sdf_body.", "")
b = b.replace('''FONT_BOLD = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
FONT_ITAL = "/usr/share/fonts/opentype/inter/InterDisplay-ExtraBoldItalic.otf"''', '''def _find_font(cands):
    for c in cands:
        if os.path.exists(c):
            return c
    return None  # Blender's built-in font is used as a fallback


FONT_BOLD = _find_font([
    "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf",
    "C:/Windows/Fonts/ariblk.ttf", "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"])
FONT_ITAL = _find_font([
    "/usr/share/fonts/opentype/inter/InterDisplay-ExtraBoldItalic.otf",
    "C:/Windows/Fonts/arialbi.ttf", "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
    "/Library/Fonts/Arial Bold Italic.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"]) or FONT_BOLD''')
b = b.replace('''        cu.font = bpy.data.fonts.load(font, check_existing=True)''', '''        if font:
            cu.font = bpy.data.fonts.load(font, check_existing=True)''')
b = b.replace('''    ap.add_argument("--res", nargs=2, type=int, default=[1920, 1080])
    ap.add_argument("--samples", type=int, default=256)''', '''    ap.add_argument("--res", nargs=2, type=int, default=[1280, 720])
    ap.add_argument("--samples", type=int, default=96)''')
b = b.replace('''    ap.add_argument("--views", nargs="+", default=["hero"])''', '''    ap.add_argument("--views", nargs="*", default=["hero"])''')
b = b.replace('''    args = ap.parse_args(argv)''', '''    args, _unknown = ap.parse_known_args(argv)  # tolerate IDE-injected args (Spyder/Jupyter)''')
b = b.replace('''    os.makedirs(args.out, exist_ok=True)''', '''    os.makedirs(args.out, exist_ok=True)
    if args.views:
        print(f"Rendering {args.views} at {args.res[0]}x{args.res[1]}, {args.samples} samples -> {args.out}", flush=True)''')
b = b.replace('''        print(f"rendered track in {time.time() - t:.0f}s", flush=True)''', '''        print(f"rendered track in {time.time() - t:.0f}s", flush=True)
    print("Done. Images are in:", args.out, flush=True)''')

header = (ROOT / "tools" / "standalone_header.py").read_text()
out = header + sdf_core + '''

# ======================================================================
# PART 2 - car parts, materials, environments, rendering
# ======================================================================
''' + b
(ROOT / "w17_replica.py").write_text(out)
print("wrote", ROOT / "w17_replica.py", len(out.splitlines()), "lines")
