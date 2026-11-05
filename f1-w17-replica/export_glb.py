"""
Export the W17 replica as a plain glTF 2.0 binary (.glb) that opens anywhere
(Windows 3D Viewer, macOS Preview/Quick Look, Blender, online glTF viewers).

* no Draco or other extensions required
* procedural Cycles shaders are converted to standard PBR materials
* the livery (silver / black / Petronas-teal / stripes / shut-lines) and the
  helmet design are baked into vertex colours
* tyre compound bands become real geometry

    python export_glb.py [--out w17_antonelli.glb] [--ratio 0.10]
"""
import argparse
import math
import os
import sys

import numpy as np
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_w17 as B  # noqa: E402


def pbr(name, color, metal=0.0, rough=0.5, emit=None, estr=0.0, vcol=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = color
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    if emit:
        b.inputs["Emission Color"].default_value = emit
        b.inputs["Emission Strength"].default_value = estr
    if vcol:
        n = m.node_tree.nodes.new("ShaderNodeVertexColor")
        n.layer_name = vcol
        m.node_tree.links.new(n.outputs["Color"], b.inputs["Base Color"])
    return m


def set_vcol(me, cols, name="Col"):
    ca = me.color_attributes.new(name, "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.column_stack([cols, np.ones(len(cols))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    me.color_attributes.render_color_index = me.color_attributes.active_color_index


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "w17_antonelli.glb"))
    ap.add_argument("--ratio", type=float, default=0.20, help="body decimation ratio")
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    M = B.Mats()
    body = B.build_body(M)
    B.build_floor(M)
    B.build_front_wing(M)
    B.build_rear_wing(M)
    B.build_halo(M)
    helmet = B.build_driver(M)
    B.build_mirrors(M)
    B.build_suspension(M)
    B.build_wheels(M)
    B.build_details(M, body)

    lin = lambda h: B.srgb(h)  # noqa: E731
    silver_c = np.array(lin("#B9BCC0")[:3])
    black_c = np.array(lin("#0A0B0C")[:3])
    teal_c = np.array(lin("#00A19C")[:3])

    # ---------------------------------------------------------- body livery -> vertex colours
    me = body.data
    n = len(me.vertices)
    ds, dt, dg = (np.empty(n, np.float32) for _ in range(3))
    me.attributes["d_silver"].data.foreach_get("value", ds)
    me.attributes["d_teal"].data.foreach_get("value", dt)
    me.attributes["d_gap"].data.foreach_get("value", dg)
    col = np.where((ds > 0)[:, None], silver_c, black_c)
    col = np.where((dt > 0)[:, None], teal_c, col)
    col = np.where((dg > 0)[:, None], np.array([0.002, 0.002, 0.002]), col)
    set_vcol(me, col)
    body.data.materials[0] = pbr("W17_paint", (1, 1, 1, 1), metal=0.55, rough=0.25, vcol="Col")
    # Decimating before the colours would blur the paint edges, so subdivide-aware
    # collapse is applied after the colours are set (colours are interpolated).
    dec = body.modifiers.new("dec", "DECIMATE")
    dec.ratio = args.ratio

    # ---------------------------------------------------------- helmet design -> vertex colours
    hv = np.array([v.co[:] for v in helmet.data.vertices])  # unit sphere, object space
    stops = [(-1.0, "#0B0B0D"), (-0.20, "#009246"), (0.08, "#F4F5F0"), (0.22, "#CE2B37"),
             (0.36, "#5FB4E5"), (0.72, "#7CC7F0")]
    z = hv[:, 2]
    hc = np.zeros((len(hv), 3))
    for zs, c in stops:
        hc[z >= zs] = lin(c)[:3]
    visor = (hv[:, 0] > 0.45) & (z > -0.05) & (z < 0.40)
    hc[visor] = lin("#050607")[:3]
    set_vcol(helmet.data, hc)
    helmet.data.materials[0] = pbr("helmet", (1, 1, 1, 1), rough=0.15, vcol="Col")

    # ---------------------------------------------------------- procedural materials -> PBR
    swap = {
        "carbon": pbr("carbon", lin("#111214"), rough=0.32),
        "carbon_matte": pbr("carbon_matte", lin("#111214"), rough=0.6),
        "halo": pbr("halo", lin("#B9BCC0"), metal=1.0, rough=0.25),
        "tyre": pbr("tyre", lin("#161616"), rough=0.8),
    }
    for ob in bpy.data.objects:
        if ob.type not in ("MESH", "CURVE", "FONT"):
            continue
        mats = ob.data.materials
        for i, mt in enumerate(mats):
            if mt and mt.name in swap:
                mats[i] = swap[mt.name]

    # ---------------------------------------------------------- tyre compound bands as geometry
    red = pbr("pirelli_soft_band", lin("#E10600"), rough=0.5)
    for nm, cx, cy, R, W, s in (("FW1", 0.0, B.F_Y, B.F_R, B.F_W, 1), ("FW-1", 0.0, -B.F_Y, B.F_R, B.F_W, -1),
                                ("RW1", -B.WB, B.R_Y, B.R_R, B.R_W, 1), ("RW-1", -B.WB, -B.R_Y, B.R_R, B.R_W, -1)):
        wy = s * (W / 2 * 1.035 + 0.0008)
        prof = [(0.2695, wy - 0.0006), (0.2805, wy - 0.0006), (0.2805, wy + 0.0006), (0.2695, wy + 0.0006)]
        band = B.lathe(f"{nm}_band", prof if s > 0 else prof[::-1], red, seg=128)
        band.location = (cx, cy, R)

    # ---------------------------------------------------------- export
    for ob in bpy.data.objects:
        ob.select_set(ob.type in ("MESH", "CURVE", "FONT") and not ob.hide_render)
    bpy.ops.export_scene.gltf(
        filepath=args.out, export_format="GLB", use_selection=True, export_apply=True,
        export_vertex_color="ACTIVE", export_all_vertex_colors=False,
        export_draco_mesh_compression_enable=False, export_yup=True)
    print(f"wrote {args.out}  {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
