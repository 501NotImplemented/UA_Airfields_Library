"""Етап Blender для Ан-74 перед aircraft_bake.py: чужу ліврею прибрано разом із текстурою, модель у метрах, носом на +y, колеса на z = 0.
Вивернуті деталі (колеса правого борту) повернуто, тонкі листи отримали зворотний бік. Чорне скло кабіни стало прозорим, нутро кабіни згенеровано тут
за фото Commons (Antonov An-74T AN1859025, JP7503031; Авіація НГУ IMG 9706): дошка з приладами, козирок, пульти, штурвали, три крісла.
Матеріали: skin_up (обшивка), glass, m_RRGGBB (решта).
Запуск: blender -b --factory-startup --python prep_an74.py -- модель.glb вихід.glb"""
import math
import random
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

src, out = sys.argv[sys.argv.index('--') + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
V = Vector; mats, geo = {}, {}; random.seed(4)
NOZZLE = 'm_3b3836'; STEEL, TYRE, HUB, BLACK, LAMP, LIP, FAN, INTAKE = 'm_8f9698', 'm_262627', 'm_4a8268', 'm_1c1d1e', 'm_dfe4e6', 'm_9a9da0', 'm_5a5e62', 'm_c2c5c6'
PANE, TEAL, SEAT, GREY, HOOD, DIAL, WHITE, RED = 'm_262c33', 'm_3f7680', 'm_2f4d86', 'm_9aa3a6', 'm_1a1b1c', 'm_0e0f10', 'm_d8dad8', 'm_b02a22'


def lin(c): c = c / 255; return ((c + .055) / 1.055) ** 2.4 if c > .04045 else c / 12.92


def mat(key):
    if key not in mats:
        m = mats[key] = bpy.data.materials.new(key); m.use_nodes = True; p = next(q for q in m.node_tree.nodes if q.type == 'BSDF_PRINCIPLED'); rgb = (128, 13, 128) if key == 'skin_up' else (200, 210, 215) if key == 'glass' else [int(key[i:i + 2], 16) for i in (2, 4, 6)]
        p.inputs['Base Color'].default_value = [lin(v) for v in rgb] + [1]; p.inputs['Roughness'].default_value = .9 if key in (TYRE, SEAT, HOOD) else .5; p.inputs['Metallic'].default_value = .5 if key in (STEEL, LIP, FAN) else 0
    return mats[key]


def key_of(o):
    n, m = o.name, o.data.materials[0].name
    if 'Rubber' in m: return TYRE
    if m == 'Glass_Lamp': return LAMP
    if m == 'Glass': return 'glass' if n.startswith('Fuselage.004') else BLACK if n.startswith('Fuselage.006') else PANE                 # .006 - склоочисники
    if n.startswith('Plane_'): return FAN
    if n.startswith('Roundcube'): return BLACK
    if n.startswith('Circle_White'): return INTAKE
    if n.startswith('Circle.002') or n.startswith(('Stab. Hor.001_Metal Silver', 'Cube.003_Metal Silver')): return LIP
    if m == 'Metal_Green': return HUB if n.startswith('Cylinder') else 'skin_up'
    if m in ('Airplane_Fuselage', 'Airplane_Engine', 'Material') or 'Wings' in m or 'Wings' in n: return 'skin_up'
    if m == 'White_Metalic': return LAMP if n.startswith('Anunya') else 'skin_up'
    if m == 'Metal_Black': return 'skin_up' if n.startswith('Fuselage') else BLACK
    if m == 'Circle.001__0' and n.startswith(('Cube.024', 'Cube.025')): return 'skin_up'
    if n.startswith('Circle.001'): return FAN
    if n.startswith('Circle_Metal Silver'): return NOZZLE
    return HUB if m == 'Circle.001__0' and n.startswith('Cylinder') else STEEL


R = Matrix.Translation((0, 0, 4.18)) @ Matrix.Rotation(math.pi, 4, 'Z'); SRC = []
for o in [o for o in bpy.data.objects if o.type == 'MESH']:
    w = R @ o.matrix_world; o.parent = None; o.matrix_world = Matrix(); o.data.transform(w); k = key_of(o); o.data.materials.clear(); o.data.materials.append(mat(k)); o['k'] = k; SRC.append(o)
P = [v.co.x for o in SRC if o.name.startswith('Cube.003') for v in o.data.vertices]; mid = (min(P) + max(P)) / 2; print('PREP вісь x', round(mid, 3))
for o in SRC: o.data.transform(Matrix.Translation((-mid, 0, 0)))
TIP = [v for o in SRC if o.name.startswith('Cube.023') for v in o.data.vertices]; e = max(v.co.x for v in TIP) + min(v.co.x for v in TIP)      # законцівки джерела несиметричні на 13 см
for v in TIP:
    if v.co.x * e > 0: v.co.x -= e

# ---------------------------------------------------------------- лицьовий бік: голосують промені з вибірки граней кожної деталі
vs, fs = [], []
for o in SRC: k0 = len(vs); vs += [v.co.copy() for v in o.data.vertices]; fs += [[k0 + i for i in f.vertices] for f in o.data.polygons]
tree = BVHTree.FromPolygons(vs, fs); HEM = []; nf = nd = 0
while len(HEM) < 24:
    v = V([random.uniform(-1, 1) for _ in range(3)])
    if .2 < v.length < 1 and v.normalized().z > .12: HEM.append(v.normalized())


def free(c, n): q = n.to_track_quat('Z', 'Y'); return sum(tree.ray_cast(c + n * .003, q @ h, 40)[0] is None for h in HEM)


for o in SRC:
    THIN = []; b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-5); b.normal_update(); todo = set(b.faces)
    while todo:                                                                                          # кожна суцільна частина окремо
        f = todo.pop(); part, st = [f], [f]
        while st:
            for e in st.pop().edges:
                for g in e.link_faces:
                    if g in todo: todo.discard(g); part.append(g); st.append(g)
        if len(part) < 4: continue
        big = sorted(part, key=lambda f: -f.calc_area())[:max(20, len(part) // 3)]; S = random.sample(big, min(160, len(big))); a = z = 0
        for f in S: c = f.calc_center_median(); a += free(c, f.normal); z += free(c, -f.normal)
        if z > a * 1.15 + 4 and o['k'] != 'skin_up': bmesh.ops.reverse_faces(b, faces=part); nf += 1; a, z = z, a
        if z > .22 * a and z > 1.2 * len(S) and any(e.is_boundary for f in part for e in f.edges): THIN += part
    if THIN and o['k'] not in ('skin_up', 'glass', TYRE, INTAKE):         # лише незамкнені тонкі листи видно з обох боків; зайве прибере aircraft_bake
        d = [f for f in bmesh.ops.duplicate(b, geom=THIN)['geom'] if isinstance(f, bmesh.types.BMFace)]; bmesh.ops.reverse_faces(b, faces=d); b.normal_update(); q = {v for f in d for v in f.verts}; mv = {v: v.normal * .002 for v in q}; nd += len(d)
        for v, m in mv.items(): v.co += m
    if o['k'] == 'glass': bmesh.ops.delete(b, geom=[f for f in b.faces if f.normal.dot(f.calc_center_median() - V((0, 10.4, 2.6))) < .02], context='FACES')      # лише зовнішній бік шибок
    if o.data.has_custom_normals: bpy.context.view_layer.objects.active = o; bpy.ops.mesh.customdata_custom_splitnormals_clear()
    b.to_mesh(o.data); b.free()
print('PREP перевернуто частин', nf, 'зворотних граней', nd)


# ---------------------------------------------------------------- примітиви
def bm(key): return geo.setdefault(key, bmesh.new())


def skin(key, rings, closed=True, caps=True):
    b = bm(key); L = [[b.verts.new(p) for p in r] for r in rings]; n = len(L[0]); F = []
    for a, c in zip(L, L[1:]):
        for i in range(n if closed else n - 1): j = (i + 1) % n; F.append(b.faces.new((a[i], a[j], c[j], c[i])))
    if caps: F += [b.faces.new(L[0][::-1]), b.faces.new(L[-1])]
    bmesh.ops.recalc_face_normals(b, faces=F)


def tube(key, p, q, r0, r1=None, n=10):
    p, q = V(p), V(q); d = (q - p).normalized(); u = d.cross(V((0, 0, 1)) if abs(d.z) < .9 else V((0, 1, 0))).normalized(); v = d.cross(u); r1 = r0 if r1 is None else r1
    skin(key, [[c + (u * math.cos(t) + v * math.sin(t)) * r for t in [i * 2 * math.pi / n for i in range(n)]] for c, r in ((p, r0), (q, r1))])


def box(key, c, size, rx=0, rz=0, taper=1.):
    m = Matrix.Translation(c) @ Matrix.Rotation(rz, 4, 'Z') @ Matrix.Rotation(rx, 4, 'X'); x, y, z = (v / 2 for v in size); skin(key, [[m @ V((a * x * k, b * y * k, h)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for h, k in ((-z, 1), (z, taper))])


# ---------------------------------------------------------------- кабіна: осі пілотів x = +-.52, підлога 1.95
b = bm(GREY)                                                                                             # обшивка зсередини: ті самі грані носа, зсунуті всередину
for o in SRC:
    if o['k'] != 'skin_up' or not o.name.startswith(('Fuselage.002', 'Front Dome')): continue
    N = [V((v.co.x, (v.co.y - 9.5) * .5, v.co.z - 2.55)).normalized() for v in o.data.vertices]; id_ = {}
    for f in o.data.polygons:
        c = f.center
        if not (9.3 < c.y < 13.3 and c.z > 1.9) or f.normal.dot(V((c.x, (c.y - 9.5) * .5, c.z - 2.55)).normalized()) < .45: continue      # без бічних стінок віконних отворів
        r = []
        for i in f.vertices:
            if i not in id_: id_[i] = b.verts.new(o.data.vertices[i].co - N[i] * .035)
            r.append(id_[i])
        b.faces.new(r[::-1])
F = 1.95; box(HOOD, (0, 11.0, F - .02), (2.3, 2.9, .04))
skin('m_7d8688', [[V((1.6 * math.copysign(abs(math.cos(t)) ** .85, math.cos(t)), y, 2.55 + 1.6 * math.sin(t))) for t in [i * math.pi / 14 for i in range(28)]] for y in (9.74, 9.78)]); box(HOOD, (0, 9.80, 2.85), (.62, .03, 1.7))
tilt = math.radians(-14); box(TEAL, (0, 11.60, 2.50), (1.78, .05, .60), tilt); box(HOOD, (0, 11.60, 2.835), (1.84, .40, .035), math.radians(5)); box(HOOD, (0, 11.52, 2.89), (.62, .26, .10), taper=.92)


T = V((0, 11.60, 2.50)); M = Matrix.Translation(T) @ Matrix.Rotation(tilt, 4, 'X')
def dial(x, h, r):
    p = M @ V((x, -.024, h)); n = (M.to_3x3() @ V((0, -1, 0))); tube('m_a9aeae', p, p + n * .010, r, n=14); tube(DIAL, p + n * .010, p + n * .013, r * .86, n=14); tube(WHITE, p + n * .0135, p + n * .0155, r * .10, n=6); u = M.to_3x3() @ V((math.sin(x * 9 + h * 5), 0, math.cos(x * 9 + h * 5))); tube(WHITE, p + n * .015, p + n * .015 + u * r * .7, .004, n=4)


for s in (1, -1):
    for i, (dx, dh, r) in enumerate(((-.26, .17, .052), (-.13, .17, .064), (.02, .17, .064), (.16, .17, .052), (-.26, .03, .052), (-.13, .02, .064), (.02, .02, .064), (.16, .04, .045), (-.20, -.12, .045), (-.08, -.13, .045))): dial(s * .52 + dx * .95, dh, r)
    # штурвал: колонка й «роги»
    x = s * .52; tube(HOOD, (x, 11.44, F), (x, 11.36, 2.42), .030); box(HOOD, (x, 11.34, 2.47), (.20, .06, .13), .25)
    for d in (1, -1): tube(HOOD, (x + d * .07, 11.34, 2.47), (x + d * .18, 11.32, 2.48), .019); tube(HOOD, (x + d * .18, 11.32, 2.47), (x + d * .20, 11.30, 2.66), .021)
    box(TEAL, (s * 1.10, 10.85, 2.32), (.22, 1.2, .74), 0, 0, .9); box(HOOD, (s * 1.10, 10.95, 2.71), (.16, .60, .03))
    for y in (10.45, 10.65, 10.85, 11.05): tube(DIAL, (s * 1.00, y, 2.48), (s * .97, y, 2.48), .055, n=12)
for x in (-.13, 0, .13):
    for h in (.19, .06, -.08): dial(x, h, .046)
box(TEAL, (0, 11.25, 2.17), (.42, 1.15, .44), 0, 0, .92); box(HOOD, (0, 11.40, 2.42), (.36, .26, .05), .5)
for x, c in ((-.09, WHITE), (-.03, RED), (.03, RED), (.09, WHITE)): tube('m_a9aeae', (x, 11.32, 2.38), (x, 11.24, 2.55), .010); tube(c, (x - .022, 11.235, 2.56), (x + .022, 11.235, 2.56), .020)
for x in (-.12, -.04, .04, .12):
    for y in (10.80, 10.92, 11.04): box(HOOD, (x, y, 2.405), (.045, .06, .03))
box(TEAL, (0, 10.80, 3.50), (1.15, .75, .05), math.radians(-16))                                           # верхній пульт
for x in range(-4, 5):
    for y in range(4): box(HOOD if (x + y) % 3 else WHITE, (x * .12, 10.56 + y * .15, 3.535 - (y * .15 - .24) * .287 - .055), (.055, .05, .035), math.radians(-16))


def seat(x, y, s=1.):
    box(HOOD, (x, y, F + .16), (.34, .40, .32)); box(SEAT, (x, y + .02, F + .40), (.50 * s, .50, .15), .06, 0, .94); box(SEAT, (x, y - .27, F + .80), (.48 * s, .13, .74), .16, 0, .88); box(SEAT, (x, y - .345, F + 1.25), (.30 * s, .11, .20), .16, 0, .85)
    for d in (1, -1): box('m_6e7678', (x + d * .28 * s, y - .02, F + .62), (.05, .38, .05)); tube('m_c9b98c', (x + d * .10, y - .20, F + 1.12), (x + d * .13, y - .16, F + .50), .018, n=6)


seat(.52, 10.86); seat(-.52, 10.86); seat(0, 10.14, .9)
vs, fs, nc = [], [], 0                                                                                    # деталі, що вилазять крізь ніс, притискаємо до обшивки зсередини
for o in SRC:
    if o['k'] == 'skin_up' and o.name.startswith(('Fuselage.002', 'Front Dome')): k0 = len(vs); vs += [v.co.copy() for v in o.data.vertices]; fs += [[k0 + i for i in f.vertices] for f in o.data.polygons]
hull = BVHTree.FromPolygons(vs, fs)
for k, b in geo.items():
    if k == GREY: continue
    for v in b.verts:
        c = V((0, v.co.y - .25, 2.30)); d = v.co - c; h = hull.ray_cast(c, d.normalized(), d.length + .06)
        if h[0] is not None: v.co = c + d.normalized() * max(h[3] - .06, .05); nc += 1
print('PREP притиснуто вершин', nc)
for d in (1, -1): box(HOOD, (d * 1.44, 2.35, 1.34), (.02, 2.6, .60))                                     # темні стінки ніш головних стійок
print('PREP кабіна, трикутників', sum(len(f.verts) - 2 for b in geo.values() for f in b.faces))
for k, b in geo.items(): me = bpy.data.meshes.new('G_' + k); b.to_mesh(me); me.materials.append(mat(k)); bpy.context.scene.collection.objects.link(bpy.data.objects.new('G_' + k, me))
P = [v.co for o in bpy.data.objects if o.type == 'MESH' for v in o.data.vertices]; print('PREP межі', [round(min(p[i] for p in P), 3) for i in range(3)], [round(max(p[i] for p in P), 3) for i in range(3)], sorted(mats))
bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_vertex_color='NONE')
