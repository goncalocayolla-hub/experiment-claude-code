"""
Export the W17 replica as a plain glTF 2.0 binary (.glb) that opens anywhere
(Windows 3D Viewer, macOS Preview/Quick Look, Blender, online glTF viewers).

* no Draco or other required extensions
* procedural Cycles shaders converted to standard PBR materials
* the body is decimated, then the livery is re-evaluated exactly on the new
  vertices and baked into vertex colours (RGB); ray-traced ambient occlusion
  is baked into the vertex-colour alpha (used by the 360 viewer, ignored by
  other viewers because the material is opaque)
* body normals are the analytic SDF gradient (no faceting on gloss paint)

    python export_glb.py [--out w17_antonelli.glb] [--ratio 0.20]
"""
import argparse
import os
import sys

import numpy as np
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_w17 as B  # noqa: E402
import sdf_body  # noqa: E402


def pbr(name, color, metal=0.0, rough=0.5, vcol=None, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = color
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = 0.03
    if vcol:
        n = m.node_tree.nodes.new("ShaderNodeVertexColor")
        n.layer_name = vcol
        m.node_tree.links.new(n.outputs["Color"], b.inputs["Base Color"])
    return m


def set_vcol(me, rgba, name="Col"):
    ca = me.color_attributes.new(name, "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.asarray(rgba, np.float32).ravel())
    me.color_attributes.active_color = ca
    me.color_attributes.render_color_index = me.color_attributes.active_color_index
    return ca


def bake_ao(body, distance=0.35, samples=48):
    """Ray-traced AO (all car parts occlude) baked to a vertex colour layer."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    if scene.world is None:
        scene.world = bpy.data.worlds.new("w")
    scene.world.light_settings.distance = distance
    me = body.data
    ao = me.color_attributes.new("AO", "FLOAT_COLOR", "POINT")
    me.color_attributes.active_color = ao
    scene.render.bake.target = "VERTEX_COLORS"
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.bake(type="AO")
    n = len(me.vertices)
    c = np.empty(n * 4, np.float32)
    ao.data.foreach_get("color", c)
    me.color_attributes.remove(ao)
    return c.reshape(-1, 4)[:, 0]


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "w17_antonelli.glb"))
    ap.add_argument("--ratio", type=float, default=0.20, help="body decimation ratio")
    args, _ = ap.parse_known_args(argv)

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

    lin = lambda h: np.array(B.srgb(h)[:3])  # noqa: E731
    silver_c, black_c, teal_c = lin("#B9BCC0"), lin("#08090B"), lin("#00A19C")

    # ---------------------------------------------------------- decimate the body, then paint it exactly
    dec = body.modifiers.new("dec", "DECIMATE")
    dec.ratio = args.ratio
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(body.evaluated_get(dg))
    body.modifiers.clear()
    old = body.data
    body.data = me
    bpy.data.meshes.remove(old)
    me.materials.clear()
    V = np.array([v.co[:] for v in me.vertices])
    me.normals_split_custom_set_from_vertices([tuple(g) for g in sdf_body.normals_at(V)])
    s_sil, d_teal, d_gap = sdf_body.livery_fields(V)
    col = black_c[None, :] * (1 - s_sil[:, None]) + silver_c[None, :] * s_sil[:, None]
    col = np.where((d_teal > 0)[:, None], teal_c, col)
    col = np.where((d_gap > 0)[:, None], np.array([0.002, 0.002, 0.002]), col)
    me.materials.append(pbr("W17_paint", (1, 1, 1, 1), metal=0.35, rough=0.22, vcol="Col", coat=1.0))

    # ---------------------------------------------------------- swap procedural shaders for PBR
    swap = {
        "carbon": pbr("carbon", B.srgb("#111214"), rough=0.32, coat=1.0),
        "carbon_matte": pbr("carbon_matte", B.srgb("#111214"), rough=0.6),
        "halo": pbr("halo", B.srgb("#08090B"), metal=0.35, rough=0.22, coat=1.0),
        "tyre": pbr("tyre", B.srgb("#161616"), rough=0.82),
    }
    for ob in bpy.data.objects:
        if ob.type not in ("MESH", "CURVE", "FONT"):
            continue
        for i, mt in enumerate(ob.data.materials):
            if mt and mt.name in swap:
                ob.data.materials[i] = swap[mt.name]

    # ---------------------------------------------------------- helmet design -> vertex colours
    hv = np.array([v.co[:] for v in helmet.data.vertices])
    stops = [(-1.0, "#0B0B0D"), (-0.20, "#009246"), (0.08, "#F4F5F0"), (0.22, "#CE2B37"),
             (0.36, "#5FB4E5"), (0.72, "#7CC7F0")]
    hc = np.zeros((len(hv), 3))
    for zs, c in stops:
        hc[hv[:, 2] >= zs] = lin(c)
    hc[(hv[:, 0] > 0.45) & (hv[:, 2] > -0.05) & (hv[:, 2] < 0.40)] = lin("#050607")
    set_vcol(helmet.data, np.column_stack([hc, np.ones(len(hc))]))
    helmet.data.materials[0] = pbr("helmet", (1, 1, 1, 1), rough=0.15, vcol="Col", coat=1.0)

    # ---------------------------------------------------------- tyre compound bands as geometry (yellow = medium)
    band = pbr("pirelli_medium_band", B.srgb("#F2C200"), rough=0.5)
    for nm, cx, cy, R, W, s in (("FW1", 0.0, B.F_Y, B.F_R, B.F_W, 1), ("FW-1", 0.0, -B.F_Y, B.F_R, B.F_W, -1),
                                ("RW1", -B.WB, B.R_Y, B.R_R, B.R_W, 1), ("RW-1", -B.WB, -B.R_Y, B.R_R, B.R_W, -1)):
        wy = s * (W / 2 * 1.035 + 0.0008)
        prof = [(0.2695, wy - 0.0006), (0.2805, wy - 0.0006), (0.2805, wy + 0.0006), (0.2695, wy + 0.0006)]
        b = B.lathe(f"{nm}_band", prof if s > 0 else prof[::-1], band, seg=128)
        b.location = (cx, cy, R)

    # ---------------------------------------------------------- AO -> alpha
    ao = bake_ao(body)
    set_vcol(me, np.column_stack([col, ao]))
    print(f"AO baked: mean {ao.mean():.2f}  min {ao.min():.2f}")

    for ob in bpy.data.objects:
        ob.select_set(ob.type in ("MESH", "CURVE", "FONT") and not ob.hide_render)
    bpy.ops.export_scene.gltf(
        filepath=args.out, export_format="GLB", use_selection=True, export_apply=True,
        export_vertex_color="ACTIVE", export_all_vertex_colors=False,
        export_draco_mesh_compression_enable=False, export_yup=True)
    print(f"wrote {args.out}  {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
