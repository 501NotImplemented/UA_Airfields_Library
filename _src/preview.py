"""Render OBJ8 files with bpy (reads the OBJ8 back, so the preview shows exactly what X-Plane gets).
usage: python3 preview.py out.png  obj[:x,y,z,heading] ...  --cams "x,y,z,tx,ty,tz;..."  (X-Plane-ish world: x east, y north, z up)"""
import bpy, sys, math, os, re
import numpy as np

def load_obj8(path, off=(0, 0, 0), hdg=0.0):
    txt = open(path).read().split('\n')
    vt, idx, tex, tris, lod = [], [], None, [], 0
    for l in txt:
        p = l.split()
        if not p: continue
        if p[0] == 'VT': vt.append(list(map(float, p[1:9])))
        elif p[0] in ('IDX', 'IDX10'): idx += list(map(int, p[1:]))
        elif p[0] == 'TEXTURE': tex = os.path.join(os.path.dirname(os.path.abspath(path)), p[1])
        elif p[0] == 'ATTR_LOD': lod += 1
        elif p[0] == 'TRIS' and lod <= 1: tris.append((int(p[1]), int(p[2])))
    # only the nearest LOD: near and far LODs overlap and coplanar walls render black in Cycles
    if tris: idx = [i for a, n in tris for i in idx[a:a + n]]
    vt = np.array(vt)
    # OBJ8 (x, y up, z south) -> blender (x, -z, y)
    P = np.stack([vt[:, 0], -vt[:, 2], vt[:, 1]], 1)
    N = np.stack([vt[:, 3], -vt[:, 5], vt[:, 4]], 1)
    a = math.radians(-hdg); R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    P = P @ R.T + np.array(off); N = N @ R.T
    tris = np.array(idx).reshape(-1, 3)[:, [0, 2, 1]]   # OBJ8 front = clockwise
    me = bpy.data.meshes.new(os.path.basename(path))
    me.from_pydata(P.tolist(), [], tris.tolist())
    uv = me.uv_layers.new()
    loops_v = np.zeros(len(me.loops), int); me.loops.foreach_get('vertex_index', loops_v)
    uv.data.foreach_set('uv', vt[loops_v][:, 6:8].ravel())
    me.normals_split_custom_set([tuple(N[i]) for i in loops_v]) if hasattr(me, 'normals_split_custom_set') else None
    ob = bpy.data.objects.new(me.name, me); bpy.context.scene.collection.objects.link(ob)
    mat = bpy.data.materials.get(tex) or bpy.data.materials.new(tex)
    mat.use_nodes = True; nt = mat.node_tree; bsdf = nt.nodes['Principled BSDF']
    ti = nt.nodes.new('ShaderNodeTexImage'); ti.image = bpy.data.images.load(tex); ti.interpolation = 'Closest' if 'closest' in sys.argv else 'Linear'
    nt.links.new(ti.outputs['Color'], bsdf.inputs['Base Color']); nt.links.new(ti.outputs['Alpha'], bsdf.inputs['Alpha']); bsdf.inputs['Roughness'].default_value = 0.8
    me.materials.append(mat)
    return ob

def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    out = argv[0]; cams = []; objs = []; res = (960, 720); ground = True
    i = 1
    while i < len(argv):
        if argv[i] == '--cams': cams = [list(map(float, c.split(','))) for c in argv[i + 1].split(';')]; i += 2; continue
        if argv[i] == '--res': res = tuple(map(int, argv[i + 1].split('x'))); i += 2; continue
        if argv[i] == '--noground': ground = False; i += 1; continue
        objs.append(argv[i]); i += 1
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    for o in objs:
        p = o.split(':'); off, hdg = (0, 0, 0), 0
        if len(p) > 1:
            v = list(map(float, p[1].split(','))); off = v[:3]; hdg = v[3] if len(v) > 3 else 0
        load_obj8(p[0], off, hdg)
    if ground:
        bpy.ops.mesh.primitive_plane_add(size=200); g = bpy.context.object
        gm = bpy.data.materials.new('grass'); gm.use_nodes = True
        gm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.16, 0.24, 0.08, 1); g.data.materials.append(gm)
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
    sky = w.node_tree.nodes.new('ShaderNodeTexSky')
    try:
        sky.sky_type = 'MULTIPLE_SCATTERING'
    except Exception:
        pass
    sky.sun_elevation = math.radians(38); sky.sun_rotation = math.radians(200)
    w.node_tree.links.new(sky.outputs[0], w.node_tree.nodes['Background'].inputs[0])
    w.node_tree.nodes['Background'].inputs[1].default_value = 0.18
    sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = 2.2; sun.angle = math.radians(1.5)
    so = bpy.data.objects.new('sun', sun); sc.collection.objects.link(so)
    so.rotation_euler = (math.radians(52), 0, math.radians(200 - 180 + 90))
    sc.render.engine = 'CYCLES'; sc.cycles.samples = 24; sc.cycles.device = 'CPU'
    try: sc.cycles.use_denoising = True
    except Exception: pass
    sc.view_settings.view_transform = 'AgX' if 'AgX' in [x.identifier for x in sc.view_settings.bl_rna.properties['view_transform'].enum_items] else 'Filmic'
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.view_settings.exposure = -0.4
    tiles = []
    for k, c in enumerate(cams):
        cd = bpy.data.cameras.new('c%d' % k); cd.lens = c[6] if len(c) > 6 else 28
        co = bpy.data.objects.new('c%d' % k, cd); sc.collection.objects.link(co)
        co.location = c[:3]
        d = np.array(c[3:6]) - np.array(c[:3]); rx = math.atan2(math.hypot(d[0], d[1]), -d[2]); rz = math.atan2(d[1], d[0]) - math.pi / 2
        co.rotation_euler = (rx, 0, rz); sc.camera = co
        fn = out.replace('.png', '_%d.png' % k); sc.render.filepath = fn
        bpy.ops.render.render(write_still=True); tiles.append(fn)
    from PIL import Image, ImageDraw, ImageFont
    ims = [Image.open(t) for t in tiles]; cols = 2 if len(ims) > 1 else 1; rows = (len(ims) + cols - 1) // cols
    W, H = ims[0].size; S = Image.new('RGB', (W * cols, H * rows), 'white')
    f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 34)
    for k, im in enumerate(ims):
        S.paste(im.convert('RGB'), ((k % cols) * W, (k // cols) * H)); d = ImageDraw.Draw(S)
        x, y = (k % cols) * W, (k // cols) * H; d.rectangle((x, y, x + 54, y + 50), fill='black'); d.text((x + 14, y + 6), str(k + 1), fill='white', font=f)
    S.save(out)
    for t in tiles: os.remove(t)

if __name__ == '__main__':
    main()
