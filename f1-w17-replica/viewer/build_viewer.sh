#!/usr/bin/env bash
# Builds viewer/w17_viewer.html: one self-contained, offline file
# (three.js + viewer code + meshopt-compressed model inlined).
# Needs node/npm. Run from anywhere:  bash viewer/build_viewer.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$(mktemp -d)}"
cd "$WORK"
[ -f package.json ] || npm init -y >/dev/null
npm i -s three@0.170.0 esbuild@0.24.0 @gltf-transform/cli@4.1.0 >/dev/null
npx gltf-transform meshopt "$HERE/../w17_antonelli.glb" w17_web.glb --level medium
cp "$HERE/main.js" ./main.js
npx esbuild main.js --bundle --minify --format=iife --target=es2020 --outfile=bundle.js
python3 - "$HERE" <<'PY'
import base64, sys, pathlib
here = pathlib.Path(sys.argv[1])
html = (here / "template.html").read_text()
glb = base64.b64encode(pathlib.Path("w17_web.glb").read_bytes()).decode()
js = pathlib.Path("bundle.js").read_text().replace("</script", "<\\/script")
html = html.replace("__GLB__", glb).replace("__BUNDLE__", js)
(here / "w17_viewer.html").write_text(html)
print("wrote", here / "w17_viewer.html", round(len(html) / 1e6, 1), "MB")
PY
