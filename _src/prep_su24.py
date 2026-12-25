"""Етап Blender перед aircraft_bake.py для Су-24М: прибирає з моделі зірки, номери й емблеми (вони там окремою геометрією), зайві стулки,
дороблює шасі за фото Commons (Су-24М 7-ї бригади): амортизатори, розкоси, шланги, гальма, крило над носовими колесами.
Запуск: blender -b --factory-startup --python prep_su24.py -- робоча_тека модель.glb   (пише su24_clean.glb і cfg.json; далі aircraft_bake.py)"""
import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

WORK, GLB = sys.argv[sys.argv.index('--') + 1:][:2]; WORK = os.path.abspath(WORK)
PARTS = [['body', ['su24_paint_top', 'su24_paint_side', 'su24_paint_bottom'], 21000, 1], ['wing', ['su24_wing_paint_top', 'su24_wing_paint_bottom'], 7000, 1],
         ['misc', ['PaletteMaterial001', 'PaletteMaterial002', 'PaletteMaterial004', 'PaletteMaterial005', 'PaletteMaterial006'], 15000, .9], ['gear', ['Gear_grey', 'Gear_black', 'Gear_steel'], 7000, .8]]


def sign(mat, c, n, lo, hi):
    """знак або зайва деталь: c = номер кольору палітри, n = граней у зв'язному шматку (осі вихідної моделі, ніс на -y)"""
    if 'paint' in mat: return min(abs(lo.x), abs(hi.x)) > 1.45 and max(abs(lo.x), abs(hi.x)) < 1.49 and hi.z < 1.3       # стулки головних стійок: на стоянці вони закриті
    if mat != 'PaletteMaterial001': return False
    if c in (1, 2, 11): return True                                                                  # зірки, «44», кола на заглушках, емблема
    return (c == 15 and n == 40 and lo.y > .5 and hi.y > 2.6 and lo.z > .85) or (c == 15 and n == 12 and hi.x - lo.x > .6)      # стулки обабіч стійок; східчасте крило над колесами


bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=GLB)
for o in [o for o in bpy.data.objects if o.type == 'MESH']:
    me = o.data; mat = me.materials[0].name; w = o.matrix_world; bm = bmesh.new(); bm.from_mesh(me); uv = bm.loops.layers.uv.active; bm.verts.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    key = {}; vid = [key.setdefault(tuple(round(c, 4) for c in w @ v.co), len(key)) for v in bm.verts]; vf = {}                # шматки шукаємо за збігом точок, шви UV не заважають
    for f in bm.faces:
        for v in f.verts: vf.setdefault(vid[v.index], []).append(f)
    seen = set(); dead = []
    for f in bm.faces:
        if f.index in seen: continue
        st = [f]; seen.add(f.index); c = []
        while st:
            g = st.pop(); c.append(g)
            for v in g.verts:
                for h in vf[vid[v.index]]:
                    if h.index not in seen: seen.add(h.index); st.append(h)
        P = [w @ v.co for g in c for v in g.verts]; lo, hi = (Vector([k(p[i] for p in P) for i in range(3)]) for k in (min, max))
        if sign(mat, int(c[0].loops[0][uv].uv.x * 32), len(c), lo, hi): dead += c; print('PREP', mat, 'геть', len(c), [round(x, 2) for x in (*lo, *hi)])
        elif mat == 'PaletteMaterial001' and int(c[0].loops[0][uv].uv.x * 32) != 5 and lo.y > -6 and hi.y < -3.8 and lo.z > 2:          # крісла, дошка й борти кабіни пробивали ліхтар і обшивку
            dz = -.1 if lo.z > 2.1 and lo.y > -5.1 and hi.x - lo.x < .5 else 0; wi = w.inverted()
            for v in {v for g in c for v in g.verts}: q = w @ v.co; q.x *= .82; q.z += dz; v.co = wi @ q
    bmesh.ops.delete(bm, geom=dead, context='FACES'); bm.to_mesh(me); bm.free()

# ---------------------------------------------------------------- шасі
COL = {'Gear_grey': ((.46, .49, .50), .1, .5), 'Gear_black': ((.018, .018, .02), .1, .45), 'Gear_steel': ((.62, .63, .64), .9, .22)}; B = {k: bmesh.new() for k in COL}


def cyl(m, p, q, r, r2=None, n=16):
    p, q = Vector(p), Vector(q); d = q - p; bmesh.ops.create_cone(B[m], cap_ends=True, segments=n, radius1=r, radius2=r if r2 is None else r2, depth=d.length, matrix=Matrix.Translation((p + q) / 2) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4())


def box(m, c, s, rot=0): bmesh.ops.create_cube(B[m], size=1, matrix=Matrix.Translation(c) @ Matrix.Rotation(rot, 4, 'X') @ Matrix.Diagonal((*s, 1)))


def lerp(p, q, t): return Vector(p).lerp(Vector(q), t)


def shock(p, q, r):
    """амортизатор: чорний циліндр, хромований шток, кільця й вушка"""
    cyl('Gear_black', p, lerp(p, q, .62), r, n=20); cyl('Gear_steel', lerp(p, q, .6), lerp(p, q, .93), r * .62, n=18)
    for t in (.06, .34, .6): cyl('Gear_black', lerp(p, q, t), lerp(p, q, t + .035), r * 1.22, n=20)
    for e in (p, q): cyl('Gear_grey', Vector(e) - Vector((r * 1.25, 0, 0)), Vector(e) + Vector((r * 1.25, 0, 0)), r * .8)


def hose(pts, r=.011):
    P = [Vector(p) for p in pts]; P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]; L = []
    for i in range(1, len(P) - 2):
        for k in range(6):
            t = k / 6; a, b, c, d = P[i - 1:i + 3]; L.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    L.append(P[-2])
    for a, b in zip(L, L[1:]): cyl('Gear_black', a, b, r, n=8)


def scissors(x, y, z0, z1, d, s=.035):
    """двоважільний шарнір на стійці: вершина відставлена на d назад"""
    m = (x, y + d, (z0 + z1) / 2)
    for z in (z0, z1):
        for k in (-1, 1): cyl('Gear_grey', (x + k * s * 1.3, y + .05, z), (x + k * s * .5, m[1], m[2]), .016, n=8)
    cyl('Gear_steel', (x - s, m[1], m[2]), (x + s, m[1], m[2]), .02, n=10)


for k in (-1, 1):                                                                                     # головні стійки: вісь y 2.995, z 0.465, колеса x 1.45 і 1.86
    X = lambda x, y, z: (k * x, y, z)
    cyl('Gear_grey', X(1.30, 2.995, .465), X(2.0, 2.995, .465), .055); box('Gear_grey', X(1.655, 2.93, .50), (.13, .30, .17), math.radians(-38))
    cyl('Gear_grey', X(1.64, 2.86, .58), X(1.16, 2.02, 1.34), .078, n=20)
    for t in (.2, .5, .8): a = lerp(X(1.64, 2.86, .58), X(1.16, 2.02, 1.34), t); b = lerp(X(1.64, 2.86, .58), X(1.16, 2.02, 1.34), t + .05); cyl('Gear_grey', a, b, .095, n=20)
    shock(X(1.28, 2.56, 1.38), X(1.60, 3.02, .70), .062); shock(X(1.10, 2.50, 1.38), X(1.46, 2.86, .74), .05)
    cyl('Gear_black', X(1.50, 2.62, .80), X(1.02, 1.32, 1.33), .030); cyl('Gear_black', X(1.36, 2.36, 1.02), X(.96, 1.62, 1.33), .020)      # розкос і підкіс
    cyl('Gear_grey', X(1.24, 1.92, 1.30), X(.92, 1.92, 1.36), .05)
    for x in (1.52, 1.79):                                                                            # гальмівні диски й супорти
        cyl('Gear_steel', X(x - .022, 2.995, .465), X(x + .022, 2.995, .465), .185, n=28); box('Gear_black', X(x, 2.82, .56), (.07, .10, .16), math.radians(-25))
    hose([X(1.20, 2.12, 1.36), X(1.34, 2.16, 1.14), X(1.52, 2.50, .86), X(1.60, 2.70, .80), X(1.53, 2.80, .63)]); hose([X(1.26, 2.10, 1.36), X(1.42, 2.20, 1.16), X(1.66, 2.56, .90), X(1.72, 2.72, .80), X(1.79, 2.80, .64)]); hose([X(1.02, 2.44, 1.38), X(1.10, 2.56, 1.10), X(1.38, 2.78, .86), X(1.44, 2.82, .78)], .008)
Y = -5.46                                                                                             # носова стійка: вісь y -5.455, z 0.325
cyl('Gear_grey', (0, -5.52, 1.30), (0, -5.49, .74), .078, n=20); cyl('Gear_steel', (0, -5.49, .76), (0, -5.465, .44), .05, n=18); cyl('Gear_grey', (-.25, -5.455, .325), (.25, -5.455, .325), .04)
for z in (.76, .92, 1.12): cyl('Gear_grey', (0, -5.5, z), (0, -5.5, z + .035), .098, n=20)
box('Gear_grey', (0, -5.46, .40), (.10, .14, .16)); scissors(0, -5.49, .80, .42, .16)
for k in (-1, 1):
    cyl('Gear_grey', (k * .05, -5.48, .98), (k * .14, -4.78, 1.30), .026); cyl('Gear_black', (k * .10, -5.60, .86), (k * .10, -5.36, .86), .032); cyl('Gear_steel', (k * .10, -5.36, .86), (k * .06, -5.26, .86), .016, n=10)
    hose([(k * .07, -5.46, 1.28), (k * .11, -5.40, 1.06), (k * .085, -5.43, .84), (k * .10, -5.36, .62), (k * .05, -5.42, .46)], .009)
    cyl('Gear_grey', (k * .13, -5.66, 1.02), (k * .13, -5.57, 1.02), .075, n=20); cyl('Gear_steel', (k * .13, -5.672, 1.02), (k * .13, -5.66, 1.02), .068, n=20); cyl('Gear_grey', (0, -5.53, 1.02), (k * .13, -5.60, 1.02), .02)      # фари
f = []; n = 14                                                                                        # крило над і позаду коліс: дуга з бортиками
for i in range(n + 1):
    a = math.radians(102 - i * 112 / n); y, z = math.cos(a), math.sin(a); f.append([B['Gear_grey'].verts.new((x, -5.455 + y * r, .325 + z * r)) for x, r in ((-.315, .355), (-.315, .40), (.315, .40), (.315, .355), (.30, .385), (-.30, .385))])
for a, b in zip(f, f[1:]):
    for j in range(6): B['Gear_grey'].faces.new((a[j], b[j], b[(j + 1) % 6], a[(j + 1) % 6]))
for e in (f[0], f[-1]): B['Gear_grey'].faces.new(e)
for k in (-1, 1): cyl('Gear_grey', (k * .06, -5.47, .60), (k * .29, -5.30, .68), .013, n=8); cyl('Gear_grey', (k * .05, -5.44, .46), (k * .29, -5.08, .45), .013, n=8)
for m, bm in B.items():
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); me = bpy.data.meshes.new(m); bm.to_mesh(me); mt = bpy.data.materials.new(m); mt.use_nodes = True; p = mt.node_tree.nodes['Principled BSDF']; c, me_, ro = COL[m]
    p.inputs['Base Color'].default_value = (*c, 1); p.inputs['Metallic'].default_value = me_; p.inputs['Roughness'].default_value = ro; me.materials.append(mt); bpy.context.scene.collection.objects.link(bpy.data.objects.new(m, me)); print('PREP', m, len(me.polygons))
out = os.path.join(WORK, 'su24_clean.glb'); bpy.ops.export_scene.gltf(filepath=out, export_format='GLB')
os.makedirs(os.path.join(WORK, 'bake'), exist_ok=True)
json.dump(dict(glb=out, out=os.path.join(WORK, 'bake'), size=4096, turn=180, scale=1.0, drop=[], glass=[['PaletteMaterial003', 900]], clean={}, parts=PARTS, far=9000, save=1), open(os.path.join(WORK, 'cfg.json'), 'w'))
