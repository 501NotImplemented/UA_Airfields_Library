"""Етап Blender для Су-27 перед aircraft_bake.py: чужу ліврею прибрано разом із текстурами, модель у метрах, носом на +y, на випущеному шасі.
У джерелі шасі немає зовсім. Його згенеровано тут за фото Commons (Sukhoi Su-27 undercarriages; борти 58, 75): база 5,7 м, колія 4,34 м, колеса 1030x350 і 680x260 мм.
Додано також стулки, пілони й антени на кілях. Матеріали: skin_up (обшивка й обтікач), glass, m_RRGGBB (решта).
Запуск: blender -b --factory-startup --python prep_su27.py -- модель.glb вихід.glb"""
import math
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

src, out = sys.argv[sys.argv.index('--') + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
K, DY, DZ = .717, 2.795, .44; V = Vector; mats, geo = {}, {}


def lin(c): c = c / 255; return ((c + .055) / 1.055) ** 2.4 if c > .04045 else c / 12.92


def mat(key):
    if key not in mats:
        m = mats[key] = bpy.data.materials.new(key); m.use_nodes = True; p = next(q for q in m.node_tree.nodes if q.type == 'BSDF_PRINCIPLED'); rgb = (128, 13, 128) if key == 'skin_up' else (200, 210, 215) if key == 'glass' else [int(key[i:i + 2], 16) for i in (2, 4, 6)]
        p.inputs['Base Color'].default_value = [lin(v) for v in rgb] + [1]; p.inputs['Roughness'].default_value = .6; p.inputs['Metallic'].default_value = 0
    return mats[key]


# ---------------------------------------------------------------- джерело
KEY = {'Su27_R': 'skin_up', 'Su27_L': 'skin_up', 'frontal_cone': 'skin_up', 'glass.001': 'glass', 'darkenss': 'm_101112', 'base_i': 'm_2c2a28', 'material': 'm_4a4643', 'Material.001': 'm_20282c', 'Whitish_grey.002': 'm_4b5052', 'Whitish_grey.003': 'm_5d7a78', 'Darker_paint.001': 'm_2a2d2f', 'material_10': 'm_6a6248', 'Glowing_green.002': 'm_30383a', 'material_0': 'm_8a9a9c'}
R = Matrix.Translation((0, DY, DZ)) @ Matrix.Rotation(math.pi / 2, 4, 'Z') @ Matrix.Scale(K, 4)
for o in [o for o in bpy.data.objects if o.type == 'MESH']:
    w = R @ o.matrix_world; o.parent = None; o.matrix_world = Matrix(); o.data.transform(w); k = KEY[o.data.materials[0].name]; o.data.materials.clear(); o.data.materials.append(mat(k))


# у джерелі частина граней вивернута: кожну повертаємо туди, де променям вільніше; листи, видимі з обох боків, отримують зворотний бік
from mathutils.bvhtree import BVHTree
import random
random.seed(4); HEM = []
while len(HEM) < 40:
    v = V([random.uniform(-1, 1) for _ in range(3)])
    if .2 < v.length < 1 and v.normalized().z > .12: HEM.append(v.normalized())
SRC = [o for o in bpy.data.objects if o.type == 'MESH' and o.data.materials[0].name != 'glass']; nh = 0
for o in SRC:                                                                                            # вузькі відкриті торці (передня кромка підкільових гребенів) закриваємо
    if o.data.materials[0].name != 'skin_up': continue
    b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-4); new = bmesh.ops.holes_fill(b, edges=[e for e in b.edges if e.is_boundary], sides=12)['faces']; bad = []
    for f in new:
        P = [q.co for q in f.verts]; size = sorted(max(q[i] for q in P) - min(q[i] for q in P) for i in range(3))
        if size[0] > .10 or size[2] > 1.6: bad.append(f)
    nh += len(new) - len(bad); bmesh.ops.delete(b, geom=bad, context='FACES_ONLY'); b.to_mesh(o.data); b.free()
print('PREP закрито отворів', nh)
vs, fs = [], []
for o in SRC: k0 = len(vs); vs += [v.co.copy() for v in o.data.vertices]; fs += [[k0 + i for i in f.vertices] for f in o.data.polygons]
tree = BVHTree.FromPolygons(vs, fs); nf = nd = 0


def free(c, n):
    q = n.to_track_quat('Z', 'Y'); return sum(tree.ray_cast(c + n * .003, q @ h, 30)[0] is None for h in HEM) / len(HEM)


WIDE = []
while len(WIDE) < 110:
    v = V([random.uniform(-1, 1) for _ in range(3)])
    if .2 < v.length < 1 and v.normalized().z > .03: WIDE.append(v.normalized())


def seen(f, n):
    """чи видно грань зі сторони n: два вільні промені з п'яти точок досить"""
    q = n.to_track_quat('Z', 'Y'); c = f.calc_center_median(); D = [q @ h for h in WIDE]; k = 0
    for p in [c] + [c.lerp(w.co, .75) for w in f.verts]:
        for d in D:
            k += tree.ray_cast(p + n * .003, d, 30)[0] is None
            if k > 1: return True
    return False


for o in SRC:
    b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.triangulate(b, faces=b.faces); b.normal_update(); turn, both = [], []
    for f in list(b.faces):
        if f.calc_area() < 1e-9: continue
        c = f.calc_center_median(); a, z = free(c, f.normal), free(c, -f.normal)
        if z > a + .02: turn.append(f)
        if seen(f, f.normal if z > a + .02 else -f.normal): both.append(f)
    bmesh.ops.reverse_faces(b, faces=turn); d = bmesh.ops.duplicate(b, geom=both)['geom']; d = [f for f in d if isinstance(f, bmesh.types.BMFace)]; bmesh.ops.reverse_faces(b, faces=d); b.normal_update(); mv = {}
    for f in d:
        for q in f.verts: mv[q] = mv.get(q, V((0, 0, 0))) + f.normal
    for q, m in mv.items(): q.co += m.normalized() * .004 if m.length > 1e-6 else m
    nf += len(turn); nd += len(both)
    if o.data.has_custom_normals: bpy.context.view_layer.objects.active = o; bpy.ops.mesh.customdata_custom_splitnormals_clear()
    b.to_mesh(o.data); b.free()
for o in SRC:
    for q in bpy.context.selected_objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35))
print('PREP перевернуто граней', nf, 'двобічних', nd)


# ---------------------------------------------------------------- примітиви: усе за матеріалами в geo
def bm(key): return geo.setdefault(key, bmesh.new())


def skin(key, rings, closed=True, caps=True):
    """кільця точок з'єднуються в оболонку"""
    b = bm(key); L = [[b.verts.new(p) for p in r] for r in rings]; n = len(L[0]); fs = []
    for a, c in zip(L, L[1:]):
        for i in range(n if closed else n - 1): j = (i + 1) % n; fs.append(b.faces.new((a[i], a[j], c[j], c[i])))
    if caps: fs += [b.faces.new(L[0][::-1]), b.faces.new(L[-1])]
    bmesh.ops.recalc_face_normals(b, faces=fs)


def tube(key, p, q, r0, r1=None, n=12):
    p, q = V(p), V(q); d = (q - p).normalized(); u = d.cross(V((0, 0, 1)) if abs(d.z) < .9 else V((0, 1, 0))).normalized(); v = d.cross(u); r1 = r0 if r1 is None else r1
    skin(key, [[c + (u * math.cos(t) + v * math.sin(t)) * r for t in [i * 2 * math.pi / n for i in range(n)]] for c, r in ((p, r0), (q, r1))])


def lathe(key, c, prof, n=28, s=1, caps=True):
    """профіль (x уздовж осі, радіус) навколо осі x; перше й останнє кільце закриті"""
    skin(key, [[V((c[0] + x * s, c[1] + r * math.cos(t), c[2] + r * math.sin(t))) for t in [i * 2 * math.pi / n for i in range(n)]] for x, r in prof], caps=caps)


def box(key, c, size, rot=None):
    m = Matrix.Translation(c) @ (rot or Matrix()); x, y, z = (v / 2 for v in size); skin(key, [[m @ V((a * x, b * y, h)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for h in (-z, z)])


def bar(key, p, q, w, t):
    """плоска тяга шириною w (уздовж y) і товщиною t"""
    p, q = V(p), V(q); d = (q - p).normalized(); u = V((1, 0, 0)); v = d.cross(u).normalized(); skin(key, [[c + u * a * t / 2 + v * b * w / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for c in (p, q)])


def sheet(outer, inner, pts, y0, y1, t=.018):
    """вигнута стулка: pts - лінія перерізу (x, z) від петлі донизу, зовнішній бік outer, внутрішній inner"""
    P = [V((x, 0, z)) for x, z in pts]; N = []
    for i in range(len(P)): d = (P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]).normalized(); N.append(V((d.z, 0, -d.x)))
    for key, off, f in ((outer, 0, 1), (inner, t, .97)):
        skin(key, [[p + n * o + V((0, y, 0)) for y, o in ((y0 * f + y1 * (1 - f), off), (y1 * f + y0 * (1 - f), off), (y1 * f + y0 * (1 - f), off + t * .9), (y0 * f + y1 * (1 - f), off + t * .9))] for p, n in zip(P, N)])


LEG, STEEL, TYRE, HUB, ARM, RED, BLACK, LAMP, IN = 'm_a3b0b4', 'm_c8ccce', 'm_262627', 'm_4a8268', 'm_6a6c72', 'm_8a2a22', 'm_1c1d1e', 'm_dfe4e6', 'm_8c9a9e'


def wheel(c, R, w, rh, s):
    h = w / 2; lathe(TYRE, c, [(-h * .72, rh), (-h * .94, rh + .035), (-h, R * .80), (-h * .90, R * .93), (-h * .62, R * .985), (-h * .2, R), (h * .2, R), (h * .62, R * .985), (h * .90, R * .93), (h, R * .80), (h * .94, rh + .035), (h * .72, rh)], 36, caps=False)
    for d in (1, -1): lathe(HUB, c, [(h * .40, rh * .97), (h * .80, rh * 1.02), (h * .80, rh * .88), (h * .50, rh * .78), (h * .46, rh * .40), (h * .74, rh * .34), (h * .74, rh * .10)], 28, d)
    for i in range(8): t = i * math.pi / 4; tube(BLACK, V(c) + V((s * h * .44, rh * .6 * math.cos(t), rh * .6 * math.sin(t))), V(c) + V((s * h * .515, rh * .6 * math.cos(t), rh * .6 * math.sin(t))), .022, n=6)


# ---------------------------------------------------------------- передня стійка: важільна, з бризковиком і фарами
Y, Z0 = 3.0, .335; wheel((0, Y, Z0), .34, .25, .17, 1); S = Y + .23
tube(LEG, (0, S, 2.35), (0, S, 1.28), .082, n=16); tube(LEG, (0, S, 1.30), (0, S, 1.22), .10, n=16); tube(LEG, (0, S, 1.22), (0, S, .98), .070, n=16); tube(STEEL, (0, S, .99), (0, S, .80), .052, n=14); tube(LEG, (0, S, .84), (0, S, .74), .072, n=14)
box(LEG, (0, S + .06, .80), (.17, .17, .11)); tube(ARM, (-.17, S + .13, .78), (.17, S + .13, .78), .042); tube(STEEL, (-.21, Y, Z0), (.21, Y, Z0), .030)
for s in (1, -1):
    bar(ARM, (s * .165, S + .15, .80), (s * .175, Y + .17, .50), .11, .035); bar(ARM, (s * .175, Y + .18, .52), (s * .175, Y - .04, Z0 - .01), .10, .035)
    tube(LEG, (s * .11, S + .05, 2.3), (s * .11, S + .03, 1.42), .030, n=8); tube(STEEL, (s * .11, S + .03, 1.42), (s * .09, S + .02, 1.12), .018, n=8); box(LEG, (s * .10, S + .01, 1.10), (.09, .10, .09))
    tube(LEG, (s * .17, S - .10, 1.05), (s * .04, S - .13, 1.05), .042, n=10); tube(STEEL, (s * .07, S - .06, .98), (s * .13, Y - .235, .70), .013, n=8); box(LEG, (s * .13, Y - .235, .69), (.035, .10, .06)); tube(BLACK, (s * .055, S + .085, 2.25), (s * .06, S + .075, .86), .012, n=6)
    tube(BLACK, (s * .13, S + .11, 1.60), (s * .13, S + .19, 1.60), .085, .092, 16); tube(LAMP, (s * .13, S + .188, 1.60), (s * .13, S + .198, 1.60), .082, .078, 16)
tube(BLACK, (0, S + .10, 1.24), (0, S + .17, 1.24), .07, .078, 16); tube(LAMP, (0, S + .168, 1.24), (0, S + .178, 1.24), .069, .065, 16)
tube(LEG, (0, S - .06, 1.50), (0, S - 1.02, 2.36), .048, n=12); tube(LEG, (0, S - .02, 1.50), (0, S - .14, 1.50), .062, n=12); tube(LEG, (-.10, S - .10, 1.50), (.10, S - .10, 1.50), .035, n=10)
G = [math.radians(a) for a in range(100, 226, 14)]                                                       # бризковик позаду колеса
for key, r in ((IN, .385), (LEG, .400)): skin(key, [[V((x, Y + q * math.cos(t), Z0 + q * math.sin(t))) for x, q in ((-.165, r), (.165, r), (.165, r + .014), (-.165, r + .014))] for t in G if Z0 + r * math.sin(t) > .05])
for s in (1, -1): skin(LEG, [[V((x, Y + q * math.cos(t), Z0 + q * math.sin(t))) for x, q in ((s * .165, .20), (s * .165, .41), (s * .177, .41), (s * .177, .20))] for t in G[2:] if Z0 + .41 * math.sin(t) > .05])
sheet('skin_up', RED, [(.40, 2.26), (.455, 2.10), (.475, 1.90), (.46, 1.70), (.43, 1.56)], 2.65, 4.70)
for y in (2.95, 4.3): tube(LEG, (.36, y, 2.24), (.45, y, 1.92), .022, n=8)

# ---------------------------------------------------------------- основні стійки
for s in (1, -1):
    Y, R0, X, Q = -2.72, .515, s * 2.17, s * 1.88; wheel((X, Y, R0 - .01), R0, .34, .27, s)
    tube(LEG, (Q, Y + .02, 2.48), (Q, Y + .02, 1.38), .115, n=18); tube(LEG, (Q, Y + .02, 1.42), (Q, Y + .02, 1.32), .135, n=18); tube(STEEL, (Q, Y + .02, 1.33), (Q, Y + .02, .86), .078, n=16); tube(LEG, (Q, Y + .02, .90), (Q, Y + .02, .40), .092, .085, 16)
    tube(LEG, (Q, Y, R0 - .01), (s * 2.12, Y, R0 - .01), .07, n=14); lathe(ARM, (s * 2.02, Y, R0 - .01), [(-.05, .19), (.02, .215), (.05, .215)], 24, s)
    bar(LEG, (Q, Y + .12, 1.30), (Q, Y + .36, 1.02), .10, .12); bar(LEG, (Q, Y + .36, 1.04), (Q, Y + .10, .74), .09, .10); tube(STEEL, (Q - .08, Y + .36, 1.03), (Q + .08, Y + .36, 1.03), .03, n=10)
    tube(LEG, (Q, Y + .10, 1.52), (Q - s * .22, Y + .95, 2.45), .055, n=12); tube(LEG, (Q, Y - .10, 1.75), (Q - s * .10, Y - .62, 2.42), .050, n=12); tube(STEEL, (Q, Y - .12, 1.74), (Q - s * .05, Y - .36, 2.05), .034, n=10); tube(LEG, (Q - .15, Y + .06, 1.55), (Q + .15, Y + .06, 1.55), .04, n=10)
    for d in (-.05, .05): tube(BLACK, (Q + d, Y - .12, 2.45), (Q + d, Y - .11, .95), .013, n=6)
    tube(BLACK, (Q, Y - .11, .95), (s * 2.0, Y - .16, .62), .013, n=6)
    sheet('skin_up', RED, [(s * 2.28, 2.52), (s * 2.36, 2.36), (s * 2.40, 2.18), (s * 2.40, 2.02)][::1], Y + .30, Y + 1.38, .018 * s)
    tube(LEG, (s * 2.12, Y + .8, 2.50), (s * 2.37, Y + .8, 2.24), .02, n=8)
    box('skin_up', (s * 1.17, -1.38, 2.37), (.27, 3.05, .34))                                             # зализ між каналом і крилом: у джерелі там щілина наскрізь
    skin('skin_up', [[V((s * x, y + d, z)) for x, d in ((1.828, .012), (1.902, .012), (1.902, -.05), (1.828, -.05))] for y, z in ((-4.44, 2.0), (-5.27, 1.312))])      # передня кромка підкільового гребеня
    skin('skin_up', [[V((s * x, y, z)) for x, y in ((1.80, .70), (1.90, .62), (2.20, -.22), (2.20, -.60), (1.80, -.60))] for z in (2.485, 2.625)])                      # кут напливу й крила: у джерелі дірка
    # пілони під крилом і антени на кілі
    for x, y0, y1 in ((3.55, -2.75, -.95), (4.75, -3.55, -2.0)):
        skin('skin_up', [[V((s * x + a, y, z)) for a, y in ((-w, y0 + e), (w, y0 + e), (w, y1 - .22 - e), (0, y1 - e), (-w, y1 - .22 - e))] for z, w, e in ((2.60, .055, 0), (2.34, .055, 0), (2.29, .035, .05))]); box(IN, (s * x, (y0 + y1) / 2 - .08, 2.275), (.06, 1.0, .03))
    for z, l in ((5.62, .34), (5.48, .30), (5.34, .30)): tube('skin_up', (s * 1.875, -6.98 + (5.9 - z) * .10, z), (s * 1.875, -6.98 + (5.9 - z) * .10 - .12 - l, z), .022, .008, 8)
print('PREP шасі, трикутників', sum(len(f.verts) - 2 for b in geo.values() for f in b.faces))
for k, b in geo.items(): me = bpy.data.meshes.new('G_' + k); b.to_mesh(me); me.materials.append(mat(k)); bpy.context.scene.collection.objects.link(bpy.data.objects.new('G_' + k, me))
P = [v.co for o in bpy.data.objects if o.type == 'MESH' for v in o.data.vertices]; print('PREP межі', [round(min(p[i] for p in P), 3) for i in range(3)], [round(max(p[i] for p in P), 3) for i in range(3)], sorted(mats))
bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_vertex_color='NONE')
