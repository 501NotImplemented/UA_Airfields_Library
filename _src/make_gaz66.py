"""ГАЗ-66: vehicles/gaz66_kung_khaki, gaz66_kung_grey (кузов-фургон), gaz66_truck_khaki, gaz66_truck_orange (бортовий), gaz66_tent_khaki (бортовий з тентом), mz66_khaki, mz66_orange (маслозаправник МЗ-66).

Основа: «GAZ-66» автора DJutyk (DJutyk145), CC BY 4.0, https://sketchfab.com/3d-models/gaz-66-b51082b6e0864ae4a6da033a3c697905
Зміни: масштаб за базою 3,30 м, праві двері поставлено на місце, додано бортову платформу, тент, склоочисники й задні ліхтарі, власні текстури.
Платформа й тент зроблені за фото з Вікісховища й паспортними розмірами (3,33 x 2,05 м). Кузов МЗ-66 - за габаритним кресленням (5,62 x 2,30 x 2,33 м) і фото, лише перегляд; деталі горловини й колонки підігріву узагальнені. Осі: x праворуч, y перед, z вгору; колеса на z = 0.
Запуск для кожного з kung, truck, tent, mz66: 1) blender -b --factory-startup --python make_gaz66.py -- mesh робоча_тека модель.glb kung
  2) blender ... aircraft_bake.py -- робоча_тека/kung/cfg.json   3) python make_gaz66.py paint робоча_тека/kung [тека виводу]
Після paint і gaz66_front.py: gaz66_round.py (кругла кришка бака й повторювачі), потім headlamps.py."""
import json
import math
import os
import sys

K = 3.30 / 4.86
#          колір у джерелі (за ним фарба впізнає матеріал), шорсткість
MAT = dict(body=((128, 13, 128), .5), rim=((13, 13, 128), .5), rail=((13, 128, 128), .5), chassis=((34, 34, 34), .6), rubber=((22, 60, 22), .85), seat=((90, 40, 30), .8), lamp=((205, 212, 214), .12),
           orange=((215, 100, 20), .25), red=((165, 18, 14), .25), kwin=((20, 40, 70), .08), wood=((140, 110, 60), .9), tarp=((90, 140, 60), .95), rope=((190, 180, 110), .9), dark=((8, 8, 8), .9), glass=((200, 250, 250), .05))


def oiler(box, tube, put):
    """кузов МЗ-66: цистерна з дуговим верхом, бокові шафи з відкидними кришками, горловина, колонка підігріву"""
    import bmesh
    from mathutils import Vector
    ys = lambda z: -2.60 - .275 * (2.11 - z) / 1.29          # похила задня площина
    def prism(mat, poly, x0, x1, r=.008):
        bm = bmesh.new(); A, B = ([bm.verts.new((x, y, z)) for y, z in poly] for x in (x0, x1)); n = len(poly); bm.faces.new(A[::-1]); bm.faces.new(B)
        for i in range(n): bm.faces.new((A[i], A[(i + 1) % n], B[(i + 1) % n], B[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        if r: bmesh.ops.bevel(bm, geom=bm.edges[:], offset=r, segments=2, profile=.5, affect='EDGES')
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4]); bm.verts.index_update(); put(mat, [v.co.copy() for v in bm.verts], [[v.index for v in f.verts] for f in bm.faces]); bm.free()
    def lathe(mat, c, prof, seg=32):
        V = [Vector((c[0] + r * math.cos(q), c[1] + r * math.sin(q), c[2] + z)) for r, z in prof for q in (2 * math.pi * j / seg for j in range(seg))]; N = len(prof)
        put(mat, V, [[i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j] for i in range(N - 1) for j in range(seg)] + [list(range(seg))[::-1], [(N - 1) * seg + j for j in range(seg)]])
    W, Z0, ZS, ZT, YF = .755, 1.17, 1.66, 2.11, .31; M = 28
    top = [(W * math.cos(a) if 0 < i < M else W * (1 if i == 0 else -1), ZS + (ZT - ZS) * math.sin(a) ** .85) for i, a in ((i, math.pi * i / M) for i in range(M + 1))]; sec = [(-W, Z0), (W, Z0)] + top; n = len(sec)
    def ring(d, f): return [Vector((x * (1 - d / W), f(z), z - d * (z - 1.5) / .6)) for x, z in sec]
    R = [ring(.03, lambda z: YF), ring(.009, lambda z: YF - .009), ring(0, lambda z: YF - .03), ring(0, lambda z: ys(z) + .03), ring(.009, lambda z: ys(z) + .009), ring(.03, ys)]
    put('body', [p for r in R for p in r], [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(5) for j in range(n)] + [list(range(n))[::-1], [5 * n + j for j in range(n)]])
    for y in (-.42, -1.15, -1.88): tube('rail', [Vector((x * 1.002, y, z + .002)) for x, z in top], .011, 8)          # бандажі цистерни
    prism('body', [(-2.24, Z0 - .004), (-2.30, .86), (ys(.82), .82), (ys(Z0), Z0 - .004)], -W, W)
    for s in (-1, 1):
        a, b = sorted((s * (W + .008), s * 1.10)); prism('body', [(YF, Z0), (-.84, Z0), (-.98, 1.30), (-2.06, 1.30), (-2.24, .86), (ys(.82) + .035, .82), (ys(1.585) + .035, 1.585), (YF, 1.585)], a, b)
        a, b = sorted((s * (W + .012), s * 1.118)); box('rail', (a, ys(1.6) + .02, 1.590), (b, YF + .012, 1.618), .007)          # кришка шафи
        for y in (-.35, -1.05, -1.75, -2.35):
            box('chassis', (s * (W + .03), y - .05, 1.614), (s * (W + .07), y + .05, 1.630), .004); box('rail', (s * 1.098, y - .030, 1.50), (s * 1.122, y + .030, 1.575), .005); tube('chassis', [(s * 1.128, y, 1.505), (s * 1.128, y, 1.60)], .007)
        for y in (.02, -.28, -1.62, -2.42): box('body', (s * 1.095, y - .025, 1.31 if -2.1 < y < -.9 else 1.19), (s * 1.112, y + .025, 1.58), .006)          # ребра стінки
        for y in (.20, -.60, -2.36): box('chassis', (s * .40, y - .03, .94), (s * .96, y + .03, Z0 + .004 if y > -1 else 1.0), .006)          # поперечні опори
        box('chassis', (s * .40, -2.62, .70), (s * .48, -2.44, .86))
        box('chassis', (s * .41, -2.50, .94), (s * .47, YF - .06, Z0 + .004), .006); tube('rail', [(s * .52, -.30, 2.005), (s * .52, -.30, 2.06), (s * .52, -2.35, 2.06), (s * .52, -2.35, 2.0)], .011, 10)
    box('chassis', (-.86, -2.70, .70), (.86, -2.60, .81), .012); box('chassis', (-.05, -2.76, .70), (.05, -2.68, .80)); tube('chassis', [(.035 * math.cos(q) , -2.80 + .045 * math.sin(q), .75) for q in (2 * math.pi * i / 16 for i in range(17))], .013)
    c = (0, -.91, 2.10)          # горловина з кришкою й затискачами
    lathe('body', c, [(.25, -.03), (.245, .015), (.20, .03), (.20, .13), (.222, .135), (.222, .165), (.21, .175), (.16, .205), (.06, .22)])
    for k in range(4): q = math.pi / 4 + k * math.pi / 2; u = Vector((math.cos(q), math.sin(q), 0)); p = Vector(c); tube('chassis', [p + u * .232 + Vector((0, 0, .06)), p + u * .232 + Vector((0, 0, .20)), p + u * .15 + Vector((0, 0, .215))], .011)
    tube('chassis', [(-.08, -.91, 2.31), (-.08, -.91, 2.345), (.08, -.91, 2.345), (.08, -.91, 2.31)], .010)
    lathe('rail', (0, -.18, 2.10), [(.07, -.02), (.07, .05), (.095, .055), (.095, .08), (.05, .11)], 24); lathe('chassis', (.28, -.55, 2.04), [(.03, -.02), (.03, .10), (.055, .11), (.055, .14), (.02, .17)], 18); tube('chassis', [(.28, -.55, 2.10), (.165, -.825, 2.15)], .016)
    lathe('rail', (0, .455, .96), [(.11, 0), (.115, .02), (.115, 1.18), (.095, 1.22), (.095, 1.34), (.135, 1.35), (.135, 1.375), (.03, 1.42)]); box('chassis', (-.15, .31, .93), (.15, .58, .965))          # колонка підігріву
    for z in (1.30, 1.85): box('chassis', (-.125, .30, z), (.125, .46, z + .035), .004)
    tube('chassis', [(.10, .455, 1.12), (.30, .455, 1.12), (.36, .40, 1.14), (.36, .29, 1.22)], .028, 12); tube('chassis', [(-.55, .30, 1.35), (-.55, .40, 1.35), (-.55, .42, 1.30), (-.55, .42, 1.02), (-.52, .42, .96), (-.45, .42, .91)], .022, 10)
    tube('body', [(.2, ys(1.12) + .02, 1.12), (.2, ys(1.12) - .02, 1.12)], .10, 28); tube('chassis', [(.2, ys(1.12) - .018, 1.12), (.2, ys(1.12) - .045, 1.12)], .045, 20)          # лючок заднього зливу
    for s in (-1, 1): tube('chassis', [(s * .66, ys(1.0) - .002, 1.0), (s * .66, ys(1.0) - .03, 1.0), (s * .66, ys(1.35) - .03, 1.35), (s * .66, ys(1.35) + .002, 1.35)], .010)


def build(work, glb, kind):
    import bmesh
    import bpy
    from mathutils import Matrix, Vector, noise
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb); acc = {k: bmesh.new() for k in MAT}; T = Matrix.Scale(K, 4) @ Matrix.Translation((-.275, 0, -.04)); glass_n = 0

    def put(mat, verts, faces):
        bm = acc[mat]; v = [bm.verts.new(p) for p in verts]
        for f in faces:
            try: bm.faces.new([v[i] for i in f])
            except ValueError: pass

    for o in [o for o in bpy.data.objects if o.type == 'MESH' and o.data.polygons]:
        bm = bmesh.new(); bm.from_mesh(o.data); bm.transform(o.matrix_world); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5); src = o.data.materials[0].name; seen = set()
        for v0 in bm.verts:
            if v0 in seen: continue
            st, P = [v0], []; seen.add(v0)
            while st:
                a = st.pop(); P.append(a)
                for e in a.link_edges:
                    w = e.other_vert(a)
                    if w not in seen: seen.add(w); st.append(w)
            lo = [min(p.co[i] for p in P) for i in range(3)]; hi = [max(p.co[i] for p in P) for i in range(3)]; c = [(a + b) / 2 for a, b in zip(lo, hi)]; d = [b - a for a, b in zip(lo, hi)]; mv = Vector()
            if src == '.004' or len(P) < 3: continue
            mat = {'.003': 'seat', '.015': 'orange', '.008': 'lamp', 'material_4': 'body', 'material_11': 'rubber'}.get(src, 'chassis')
            if src == '.002' and .6 < d[1] < 1 and d[2] > .6 or src == '.002' and c[1] < -3.8 and d[2] > .6: mat = 'rim'
            elif src == '.002' and c[1] > 3.4: mat = 'dark'
            if src == '12.001':
                mat = 'glass' if c[1] > 1.6 else 'kwin'
                if mat == 'glass':
                    glass_n += 1
                    if glass_n % 2: continue      # шибки подвійні
            if lo[0] > 2.1 and c[1] > 1.6: mv.x = -.637      # відчинені праві двері
            spare = c[1] < -3.75 and src in ('.002', 'material_11') and d[2] > .6 and len(P) > 500
            if kind != 'kung':
                if spare: mv += Vector((0, 5.30, -.36))
                elif c[1] < -3.75 or (lo[2] > 1.4 and hi[1] < 1.5) or (src == '.008' and c[1] < 1.2 and c[2] > 1.5): continue
            k = {v: i for i, v in enumerate(P)}; put(mat, [T @ (v.co + mv) for v in P], [[k[v] for v in f.verts] for f in {f for v in P for f in v.link_faces}])
        bm.free()

    def box(mat, a, b, r=.004):
        bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1); a, b = Vector(a), Vector(b)
        for v in bm.verts: v.co = Vector((a[i] + b[i]) / 2 + v.co[i] * abs(b[i] - a[i]) for i in range(3))
        if r: bmesh.ops.bevel(bm, geom=bm.edges[:], offset=min(r, min(abs(b[i] - a[i]) for i in range(3)) * .4), segments=2, profile=.5, affect='EDGES')
        bm.verts.index_update(); put(mat, [v.co.copy() for v in bm.verts], [[v.index for v in f.verts] for f in bm.faces]); bm.free()

    def tube(mat, pts, r, seg=8):
        V, F = [], []
        for i, p in enumerate(pts):
            t = (Vector(pts[min(i + 1, len(pts) - 1)]) - Vector(pts[max(i - 1, 0)])).normalized(); u = t.cross(Vector((0, 0, 1)) if abs(t.z) < .9 else Vector((1, 0, 0))).normalized(); w = t.cross(u)
            V += [Vector(p) + (u * math.cos(q) + w * math.sin(q)) * r for q in (2 * math.pi * j / seg for j in range(seg))]
        for i in range(len(pts) - 1): F += [[i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j] for j in range(seg)]
        put(mat, V, F + [list(range(seg))[::-1], [(len(pts) - 1) * seg + j for j in range(seg)]])

    pane = lambda x, z: T @ Vector((x, 3.315 - (z - 2.64) * .36, z))      # склоочисники на лобовому склі
    for x in (-.62, .60): tube('chassis', [pane(x, 2.60), pane(x + .10, 2.70), pane(x + .34, 2.95)], .006); tube('chassis', [pane(x + .22, 2.70), pane(x + .46, 3.20)], .008, 6)
    Y0, Y1 = .62, -2.68
    for s in (-1, 1):
        y = Y1 - .01 if kind != 'kung' else -2.62; z = .93 if kind != 'kung' else .86; y, z = (-2.83, .90) if kind == 'mz66' else (y, z); box('chassis', (s * .70, y - .02, z), (s * .99, y + .04, z + .12)); box('red', (s * .87, y - .045, z + .02), (s * .97, y - .01, z + .10), .012); box('orange', (s * .73, y - .045, z + .02), (s * .84, y - .01, z + .10), .012)
    if kind != 'kung':
        zf, zt, X = 1.10, 1.78, 1.09
        from mathutils.bvhtree import BVHTree
        acc['body'].faces.ensure_lookup_table(); acc['body'].normal_update(); wall = BVHTree.FromBMesh(acc['body']); old = {k: set(acc[k].verts) for k in ('rubber', 'kwin')}
        for s in (-1, 1): box('rubber', (s * .12, -.012, 1.72), (s * .66, .03, 2.12), .012); box('kwin', (s * .145, -.016, 1.745), (s * .635, .02, 2.095), .004)      # задні вікна кабіни лягають на її нахилену стінку
        Y = [wall.ray_cast(Vector((.4, .2, q)), Vector((0, 1, 0)))[0].y for q in (1.74, 2.10)]; print('MESH стінка', Y)
        for k, o in old.items():
            for v in acc[k].verts:
                if v not in o: v.co.y += Y[0] + (Y[1] - Y[0]) * (v.co.z - 1.74) / .36
        if kind == 'mz66': oiler(box, tube, put)
    if kind in ('truck', 'tent'):
        for y in (.50, .02, -.50, -2.22, -2.60): box('chassis', (-1.06, y - .035, .955), (1.06, y + .035, zf))
        for y in (-1.15, -1.80): box('chassis', (-.56, y - .035, .955), (.56, y + .035, zf))
        for x in (-.44, .44): box('chassis', (x - .04, Y1 + .02, .94), (x + .04, Y0 - .02, 1.0))
        n = 14
        for i in range(n): x = -X + (i + .5) * 2 * X / n; box('wood', (x - X / n + .003, Y1 + .03, zf), (x + X / n - .003, Y0 - .03, zf + .035), .005)

        def panel(f, L, z0, z1, posts):
            """f(u, w, z) - точка: u уздовж борту, w назовні"""
            def bx(mat, u0, u1, w0, w1, a, b, r=.005): box(mat, f(u0, w0, a), f(u1, w1, b), r)
            bx('body', 0, L, -.012, .012, z0, z1); bx('rail', 0, L, -.02, .032, z0 - .01, z0 + .065); bx('rail', 0, L, -.02, .032, z1 - .05, z1 + .012)
            for i in range(posts + 1): u = .032 + (L - .064) * i / posts; bx('rail', u - .03, u + .03, -.016, .04, z0, z1)
            for i in range(posts):
                a, b = (.032 + (L - .064) * j / posts for j in (i, i + 1))
                for q in (.36, .66): m = z0 + (z1 - z0) * q; bx('body', a + .07, b - .07, 0, .030, m - .035, m + .035, .014)
        for s in (-1, 1):
            panel(lambda u, w, z: (s * (X + w), Y1 + u, z), Y0 - Y1, zf, zt, 6)
            for u in (.5, 1.35, 2.2, 2.9): box('chassis', (s * (X + .02), Y1 + u - .035, zf - .05), (s * (X + .055), Y1 + u + .035, zf + .06))      # петлі
            for y in (Y1 + .02, Y0 - .02): box('chassis', (s * (X + .03), y - .03, zt - .16), (s * (X + .065), y + .03, zt - .06)); tube('chassis', [(s * (X + .07), y, zt - .2), (s * (X + .07), y, zt - .04)], .009)      # замки
        panel(lambda u, w, z: (-X + u, Y1 - w, z), 2 * X, zf, zt, 3); panel(lambda u, w, z: (-X + u, Y0 + w, z), 2 * X, zf, zt + .22, 3)
        box('chassis', (-.95, .70, .95), (.35, .78, 1.02)); box('chassis', (-.72, .66, 1.0), (-.34, .70, 1.75))      # кронштейн запаски
    if kind == 'tent':
        N, M, hem = 84, 36, 1.60; ys = [Y0 + .05 + (Y1 - .07 - Y0 - .05) * i / N for i in range(N + 1)]; sec = []
        for j in range(M + 1):      # пів перерізу: від подолу до гребеня
            t = j / M
            if t < .45: sec.append((X + .068 - .030 * max(0, t / .45 - .3) / .7, hem + (2.30 - hem) * t / .45))
            else: a = (t - .45) / .55 * math.pi / 2; sec.append(((X + .038) * math.cos(a) ** .62, 2.30 + .52 * math.sin(a) ** .8))
        full = [(-x, z) for x, z in sec] + [(x, z) for x, z in sec[-2::-1]]; V, F, W = [], [], len(full)
        for i, y in enumerate(ys):
            h = (i / N * 5) % 1; sag = math.sin(math.pi * h) ** 2 if 0 < i < N else 0
            for j, (x, z) in enumerate(full):
                e = abs(j / (W - 1) - .5) * 2; up = max(0, 1 - e * 1.6); w = noise.noise(Vector((x * 3, y * 5, z * 3))) * .010 + noise.noise(Vector((x * 8 + 4, y * 9, z * 4))) * .004; lo_ = max(0, min(1, (z - hem) / .25)); V.append((x * (1 - (.022 * sag + w) * lo_ * .9), y, z - (.030 * sag + w) * up * 1.2))
        for i in range(N): F += [[i * W + j, (i + 1) * W + j, (i + 1) * W + j + 1, i * W + j + 1] for j in range(W - 1)]
        put('tarp', V, F); C = 40
        for y, sg in ((ys[0], 1), (ys[-1], -1)):      # торці з вертикальними складками
            V, F = [], []
            for x, z in sec:
                for c in range(C + 1): s = -1 + 2 * c / C; e = (1 - s * s) ** .5; V.append((s * x, y + sg * (.014 * math.sin(s * 17 + math.sin(z * 2.2)) + .006 * noise.noise(Vector((s * 6, z * 5, y)))) * e, z))
            for r in range(M): F += [[r * (C + 1) + c, r * (C + 1) + c + 1, (r + 1) * (C + 1) + c + 1, (r + 1) * (C + 1) + c] for c in range(C)]
            put('tarp', V, F if sg < 0 else [f[::-1] for f in F])
        for s in (-1, 1):
            xs = s * (X + .078); U = [Y1 + .08 + (Y0 - Y1 - .16) * i / 20 for i in range(21)]; tube('rope', [(xs, u, hem + .035 if i % 2 else hem - .11) for i, u in enumerate(U)], .0055, 6)
            for u in U[::2]: box('chassis', (s * (X + .03), u - .012, hem - .13), (xs + s * .006, u + .012, hem - .105), 0)
        U = [-X + .1 + (2 * X - .2) * i / 12 for i in range(13)]; tube('rope', [(u, Y1 - .095, hem + .035 if i % 2 else hem - .11) for i, u in enumerate(U)], .0055, 6)
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    lin = lambda c: tuple(((v / 255 + .055) / 1.055) ** 2.4 if v > 10 else v / 255 / 12.92 for v in c) + (1,)
    for k, bm in acc.items():
        if not bm.faces: continue
        if k == 'tarp': bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=.012)
        me = bpy.data.meshes.new(k); bm.to_mesh(me); m = bpy.data.materials.new(k); m.use_nodes = True; p = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); p.inputs['Base Color'].default_value = lin(MAT[k][0]); p.inputs['Roughness'].default_value = MAT[k][1]; me.materials.append(m)
        o = bpy.data.objects.new(k, me); bpy.context.scene.collection.objects.link(o); bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.shade_smooth_by_angle(angle=math.radians(38)); print('MESH', k, len(me.polygons))
    out = os.path.abspath(os.path.join(work, kind)); os.makedirs(os.path.join(out, 'bake'), exist_ok=True); bpy.ops.export_scene.gltf(filepath=os.path.join(out, 'clean.glb'), export_format='GLB', export_apply=True)
    json.dump(dict(glb=os.path.join(out, 'clean.glb'), out=os.path.join(out, 'bake'), size=4096, turn=0, scale=1., drop=[], clean={}, cage=.012, ray=.03, far=4500, glass=[['glass', 400]], parts=[['all', [k for k in acc if acc[k].faces and k != 'glass'], 30000, 1]]), open(os.path.join(out, 'cfg.json'), 'w'))


def paint(work):
    import cv2
    import numpy as np

    import sf_aircraft as A
    kind = os.path.basename(os.path.abspath(work)); B = A.Baked(work); z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))); x, y, h, nx, ny, nz, ax = B.x, B.y, B.z, B.nx, B.ny, B.nz, B.ax; y0 = z['near'][..., 1].max() - 2.757
    y = y - y0      # рама креслення: перед кабіни біля y = 2.5
    names = [k for k in MAT if k != 'glass']; D = np.stack([np.abs(B.base - np.array(MAT[k][0], np.float32)).sum(2) for k in names], 2); near = D.argmin(2); M_ = {k: B.cover & (near == i) for i, k in enumerate(names)}; body = M_['body']; B.skin = body | M_['rail'] | M_['rim'] | M_['tarp']; B.d[:] = 1
    n3 = lambda s, seed: A.M.noise3(B.pos[B.cover].astype(np.float32), .004, s, seed)
    def full(v): o = np.zeros(h.shape, np.float32); o[B.cover] = v; return o
    big, mid, fine = full(n3((.6, .6, .5), 3)), full(n3((.16, .16, .12), 4)), full(n3((.035, .035, .03), 5)); side = np.abs(nx) > .7
    if kind == 'mz66':
        bx = body & (y < .4); B.rivets(bx & side & (np.abs(x) > 1.09), h, (1.555,), y, .08, .004, .5); B.rivets(bx & (ny < -.5), np.abs(x), (.725,), h, .08, .004, .5)
    if kind == 'kung':
        k = body & (y < 1.02); B.skin = B.skin | k
        for c in (-2.50, -1.62, -.74, .14, .90): B.seam(k & (np.abs(ny) < .5), np.abs(y - c), .004, .5); B.rivets(k & (np.abs(ny) < .5), y, (c - .025, c + .025), np.where(side, h, x), .06, .004, .5)
        B.rivets(k & side, h, (1.03, 2.36), y, .06, .004, .5)
    B.seam(body & (np.abs(nx) > .45) & (ax > .6) & (y > 1.06) & (y < 2.2) & (h < 2.2), np.abs(np.maximum(np.abs(y - 1.625) - .455, np.abs(h - 1.70) - .55)), .005, 1.)      # двері
    A.save_nml(B, 'gaz66_' + kind, np.where(M_['tarp'], 28, np.where(M_['rim'], 95, 130)), other=.3)
    dirt = np.clip((1.02 - h) / .75, 0, 1) * (.42 + .16 * mid) + np.clip(.05 * big + .04 * mid, 0, 1); dirt = np.clip(dirt, 0, .62); drip = np.clip(full(n3((.03, .03, .55), 7)) - .7, 0, 1) * .16 * (np.abs(nz) < .5)
    fixed = dict(chassis=(35, 36, 35), rubber=(38, 37, 35), seat=(74, 44, 34), lamp=(196, 202, 204), orange=(206, 92, 20), red=(150, 18, 14), kwin=(20, 27, 31), dark=(15, 15, 14), rope=(168, 158, 128))
    khaki, tarp = (68, 74, 51), (80, 84, 63)
    for name, main, rail, rim in dict(kung=[('gaz66_kung_khaki', khaki, khaki, khaki), ('gaz66_kung_grey', (142, 152, 156), None, (60, 64, 66))], truck=[('gaz66_truck_khaki', khaki, khaki, khaki), ('gaz66_truck_orange', (186, 78, 34), (222, 213, 180), (212, 204, 172))], tent=[('gaz66_tent_khaki', khaki, khaki, khaki)], mz66=[('mz66_khaki', khaki, khaki, khaki), ('mz66_orange', (186, 78, 34), (186, 78, 34), (212, 204, 172))])[kind]:
        t = np.zeros(h.shape + (3,), np.float32)
        for k, c in fixed.items(): t[M_[k]] = c
        t[M_['lamp']] *= (1 - .10 * np.clip(((x[M_['lamp']] / .022) % 1 < .12), 0, 1))[:, None]
        t[M_['kwin']] += (np.clip(h - 1.6, 0, 1)[..., None] * np.array((8, 12, 15), np.float32))[M_['kwin']]
        t[body], t[M_['rail']], t[M_['rim']] = main, rail or main, rim
        if 'orange' in name:
            rail = (222, 213, 180); cab = body & (y > .75); t[cab & (h > 2.10)] = rail; t[cab & (np.abs(nx) > .55) & (h > 1.22) & (h < 1.55) & (y < 2.02)] = rail; t[M_['chassis'] & (y > 2.45) & (ax > .0) & (h > .68) & (h < 1.0)] = rail
        if 'grey' in name: t[body & side & (y < 2.30) & (h > 1.20) & (h < 1.34)] = (40, 84, 140)
        if kind == 'mz66':          # напис на шафах і ззаду
            from PIL import Image, ImageDraw
            import make_atmz5 as T_
            im = Image.new('RGB', (1500, 200)); ink = T_.U.text('ВОГНЕНЕБЕЗПЕЧНО', (255, 255, 255), .70); ink(ImageDraw.Draw(im), 1500, 200); L_ = np.asarray(im, np.float32)[..., 0] / 255
            for m, u, v0 in ((body & side & (np.abs(x) > 1.08) & (np.abs(x) < 1.105), np.where(nx > 0, y + 1.55, -.35 - y), 1.335), (body & (ny < -.6) & (np.abs(x) < .75) & (y < -2.4), x + .6, 1.50)):
                a_ = np.clip((u / 1.2 * 1500).astype(int), 0, 1499); b_ = np.clip(((v0 + .15 - h) / .15 * 200).astype(int), 0, 199); q_ = m & (u > 0) & (u < 1.2) & (h > v0) & (h < v0 + .15); a_ = L_[b_, a_] * q_ * .9; t[:] = t * (1 - a_[..., None]) + np.array((206, 206, 192), np.float32) * a_[..., None]
        w = M_['wood']; b = (x + 1.09) / (2.18 / 14); g = 1 + .07 * np.sin(np.floor(b) * 37.7) + .05 * fine + .06 * full(n3((.02, .9, .05), 8)); t[w] = (np.array((122, 104, 80), np.float32) * g[..., None])[w]; t[M_['tarp']] = tarp
        f = 1 + .045 * big + .03 * mid + .02 * fine; p = B.skin; t[p] *= f[p][:, None]; t[M_['tarp']] *= (1 + .05 * mid + .05 * full(n3((.5, .05, .4), 9)))[M_['tarp']][:, None]; t[p] *= (1 - drip[p] - .5 * B.line[p])[:, None]
        soil = np.array((112, 100, 80), np.float32); q = B.cover & ~M_['lamp'] & ~M_['orange'] & ~M_['red']; a = (dirt * np.where(M_['rubber'], .75, 1))[..., None]; t[q] = (t * (1 - a) + soil * a)[q]
        A.save(B, name, t, 2048, .6); print(name)
    v = z['near'][..., :3]; print('розмір', (v.max((0, 1)) - v.min((0, 1))).round(2), 'м; пікселі', {k: int(m.sum()) for k, m in M_.items()})
    A.mesh_out(z, B.N, {'kung': [('gaz66_kung_khaki',) * 2, ('gaz66_kung_grey',) * 2], 'truck': [('gaz66_truck_khaki',) * 2, ('gaz66_truck_orange',) * 2], 'tent': [('gaz66_tent_khaki',) * 2], 'mz66': [('mz66_khaki',) * 2, ('mz66_orange',) * 2]}[kind], 'gaz66_%s_NML' % kind, 120, 1500, folder='vehicles')


if __name__ == '__main__':
    if '--' in sys.argv: a = sys.argv[sys.argv.index('--') + 1:]; build(*a[1:4])
    else: A_ = sys.argv[1:]; sys.argv = [sys.argv[0]] + A_[2:]; import make_gaz66 as me_; me_.paint(A_[1])
