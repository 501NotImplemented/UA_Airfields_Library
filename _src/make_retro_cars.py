"""Ретротехніка: vehicles/gaz69_tent_green, gaz69_tent_khaki, gaz69_tent_white, gaz67_tent_sand, gaz51_khaki (бортовий з нарощеними бортами),
gaz63_kung_khaki (станція Р-405 у кузові КУНГ-2М, kung2m.py), zis5_khaki (спрощена кабіна 1942 року);
списані машини без коліс біля майстерні: wreck_gaz69_rust, wreck_gaz51_cab_green, wreck_raf2203_white, wreck_luaz967_khaki (марки двох останніх визначено за обрисами).

Моделі власні: паспортні габарити й бази, форми - за фото Wikimedia Commons (ЗіС-5В: ZiS-5B in Gomel, ZIS-5V IMG 1592/1593, Moscow ZiS-5 monument, 2018-05-09 День Победы в Донецке 025) і машин музею ретротехніки в Радовичах (лише перегляд, у текстури нічого не скопійовано).
ГАЗ-51: кабіна, капот, решітка й крила - за фото Wikimedia Commons (ГАЗ-51 1955 Fire brigade version 03, ГАЗ-51 у профіль, Тешевицы ГАЗ-51, GAZ-63 front view, GAZ-63 1948 (68), ГАЗ-51 новая боковина);
масштаб від шини 0,92 м. Заводський напис на боковині капота пропущено, щиток і сидіння приблизні.
Припущення: низ рам і задні стінки узагальнені, номерів та емблем немає. Осі: x праворуч, y перед, z вгору; колеса на z = 0.
Запуск для кожного з gaz69, gaz67, gaz51, gaz63, zis5, wgaz69, wgaz51, raf, luaz: 1) blender -b --factory-startup --python make_retro_cars.py -- mesh робоча_тека gaz69
  2) blender ... aircraft_bake.py -- робоча_тека/gaz69/cfg.json   3) python make_retro_cars.py paint робоча_тека/gaz69 [тека виводу]"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kung2m

#          колір у джерелі (за ним фарба впізнає матеріал), шорсткість
MAT = dict(body=((128, 13, 128), .5), rim=((13, 13, 128), .5), box=((13, 128, 128), .5), board=((128, 128, 13), .7), chassis=((34, 34, 34), .6), rubber=((22, 60, 22), .85), seat=((90, 40, 30), .8), lamp=((205, 212, 214), .12), steel=((160, 160, 175), .35),
           orange=((215, 100, 20), .25), red=((165, 18, 14), .25), kwin=((20, 40, 70), .08), wood=((140, 110, 60), .9), tarp=((90, 140, 60), .95), rope=((190, 180, 110), .9), dark=((8, 8, 8), .9), glass=((200, 250, 250), .05))
SPEC = dict(gaz69=(1.265, 2.30, .38, .72, .72), gaz67=(1.125, 2.10, .38, .72, .72), gaz51=(2.04, 3.30, .46, .795, .825), gaz63=(2.04, 3.30, .53, .80, .80), zis5=(2.28, 3.81, .47, .77, .84),
            wgaz69=(1.265, 2.30, .38, .72, .72), wgaz51=(2.04, 3.30, .46, .795, .825), raf=(1.31, 2.62, .33, .72, .70), luaz=(.90, 1.80, .30, .66, .66))      # передній міст, база, радіус шини, пів колії
PI = math.pi
SINK = dict(wgaz69=.20, wgaz51=.27, raf=.16, luaz=.14)      # враки без коліс стоять на маточинах


def build(work, kind):
    import bmesh
    import bpy
    from mathutils import Vector as V, noise
    from mathutils.bvhtree import BVHTree
    if kind == 'gaz63': MAT.update(kung2m.MAT)
    bpy.ops.wm.read_factory_settings(use_empty=True); acc = {k: bmesh.new() for k in MAT}; FA, base, R, TF, TR = SPEC[kind]; RA = FA - base

    def put(mat, verts, faces, face=None, bevel=0, seg=2):
        """закрите тіло дістає нормалі назовні; відкритий лист - у бік face"""
        bm = bmesh.new(); v = [bm.verts.new(p) for p in verts]
        for f in faces:
            try: bm.faces.new([v[i] for i in f])
            except ValueError: pass
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.normal_update()
        if face is not None and sum((f.normal * f.calc_area() for f in bm.faces), V()).dot(V(face)) < 0: bmesh.ops.reverse_faces(bm, faces=bm.faces)
        if bevel: bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=seg, profile=.5, affect='EDGES', clamp_overlap=True)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4]); bm.verts.index_update(); d = acc[mat]; n = [d.verts.new(q.co) for q in bm.verts]
        for f in bm.faces:
            try: d.faces.new([n[q.index] for q in f.verts])
            except ValueError: pass
        bm.free()

    def obox(mat, c, ex, ey, ez, h, r=.004, seg=2):
        c, ex, ey, ez = V(c), V(ex).normalized(), V(ey).normalized(), V(ez).normalized(); P = [c + ex * h[0] * a + ey * h[1] * b + ez * h[2] * d for d in (-1, 1) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        put(mat, P, [(0, 1, 2, 3), (4, 5, 6, 7)] + [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], bevel=min(r, min(h) * .7), seg=seg)

    def box(mat, a, b, r=.004, seg=2): obox(mat, [(p + q) / 2 for p, q in zip(a, b)], (1, 0, 0), (0, 1, 0), (0, 0, 1), [abs(q - p) / 2 for p, q in zip(a, b)], r, seg)

    def tube(mat, pts, r, seg=8):
        P, F = [], []; pts = [V(p) for p in pts]; last = None
        for i, p in enumerate(pts):
            t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized(); u = last or t.orthogonal(); u = (u - t * u.dot(t)).normalized(); last = u; w = t.cross(u); P += [p + (u * math.cos(q) + w * math.sin(q)) * r for q in (2 * PI * j / seg for j in range(seg))]
        for i in range(len(pts) - 1): F += [[i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j] for j in range(seg)]
        put(mat, P, F + [list(range(seg)), [(len(pts) - 1) * seg + j for j in range(seg)]])

    def prism(mat, poly, x0, x1, r=.006, axis='x', seg=2):
        """poly - (y, z) для осі x, (x, z) для осі y"""
        f = (lambda t, a, b: V((t, a, b))) if axis == 'x' else (lambda t, a, b: V((a, t, b))); n = len(poly)
        put(mat, [f(t, a, b) for t in (x0, x1) for a, b in poly], [list(range(n)), list(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], bevel=r, seg=seg)

    def loft(mat, S, caps=True, face=None):
        n = len(S[0]); k = len(S); put(mat, [p for s in S for p in s], [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(k - 1) for j in range(n)] + ([list(range(n)), [(k - 1) * n + j for j in range(n)]] if caps else []), face)

    def lathe(mat, c, ax, prof, seg=32, open_=False):
        """open_ - лист без торцевих кришок, лицем уздовж осі"""
        c, ax = V(c), V(ax).normalized(); u = ax.orthogonal().normalized(); w = ax.cross(u); loft(mat, [[c + ax * a + (u * math.cos(q) + w * math.sin(q)) * max(r, 1e-4) for q in (2 * PI * j / seg for j in range(seg))] for r, a in prof], prof[0] != prof[-1] and not open_, ax if open_ else None)

    def smooth(P, n):
        """сплайн Кетмулла - Рома через точки, n точок рівномірно за довжиною"""
        P = [V((*p, 0)) for p in P]; Q = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]; D = []
        for i in range(1, len(Q) - 2):
            a, b, c, d = Q[i - 1:i + 3]
            for t in (j / 24 for j in range(24)): D.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
        return even(D + [P[-1]], n)

    def even(D, n):
        L = [0]
        for a, b in zip(D, D[1:]): L.append(L[-1] + (b - a).length)
        out, j = [], 0
        for i in range(n):
            s = L[-1] * i / (n - 1)
            while j < len(D) - 2 and L[j + 1] < s: j += 1
            out.append(D[j].lerp(D[j + 1], (s - L[j]) / max(L[j + 1] - L[j], 1e-9)))
        return out

    def rounded(P, r, k=5):
        out = []; n = len(P)
        for i in range(n):
            a, b, c = (V((*P[(i + d) % n], 0)) for d in (-1, 0, 1)); u, w = (a - b).normalized(), (c - b).normalized(); q = min(r, (a - b).length * .45, (c - b).length * .45); s, e = b + u * q, b + w * q
            out += [((1 - t) ** 2 * s + 2 * t * (1 - t) * b + t * t * e)[:2] for t in (j / k for j in range(k + 1))]
        return out

    def fender(P, A, xi, xo, r, n=44, hard=False, taper=lambda t: 0, mat='body'):
        """крило: P - верхній обвід, A - край арки, (y від моста, z); закруглення r по зовнішньому краю"""
        y0 = fender.y; P, A = ((even([V((*p, 0)) for p in q], n) if hard else smooth(q, n)) for q in (P, A))
        for s in (-1, 1):
            S = []
            for i, (p, a) in enumerate(zip(P, A)):
                t = (P[min(i + 1, n - 1)] - P[max(i - 1, 0)]).normalized(); nn = V((-t.y, t.x, 0)); nn = nn if nn.dot(p - a) >= 0 else -nn; x1 = xo - taper(i / (n - 1)); q = min(r, (p - a).length * .85); f = lambda x, c: V((s * x, y0 + c.x, c.y))
                S.append([f(xi, p), f((xi + x1 - q) / 2, p)] + [f(x1 - q + q * math.sin(g), p - nn * q * (1 - math.cos(g))) for g in (PI / 2 * j / 6 for j in range(7))] + [f(x1, a), f(x1 - .02, a), f(xi, a)])
            loft(mat, S)

    fender.y = FA

    def ring(y, w, z0, zs, z1, p=.55, q=.8, n=22, slant=0):
        """переріз капота чи тенту: стінки до zs, далі дуга до z1"""
        L = [(w, z0), (w, (z0 + zs) / 2)] + [(w * math.copysign(abs(math.cos(a)) ** p, math.cos(a)), zs + (z1 - zs) * math.sin(a) ** q) for a in (PI * i / n for i in range(n + 1))] + [(-w, (z0 + zs) / 2), (-w, z0)]
        return [V((x, y + slant * (z1 - z), z)) for x, z in L]

    def pane(mat, on, poly, d, lift=.004, r=.05, frame=None, fr=.010, seg=6, K=(1, .72, .4, .02)):
        """шибка по поверхні on: poly у площині, перпендикулярній до d ((x, z) для ±y, (y, z) для ±x)"""
        acc[on].faces.ensure_lookup_table(); acc[on].normal_update(); T = BVHTree.FromBMesh(acc[on]); d = V(d); O = rounded(poly, r, seg); cx, cz = (sum(p[i] for p in O) / len(O) for i in (0, 1)); P = []
        for k in K:
            for a, b in O:
                a, b = cx + (a - cx) * k, cz + (b - cz) * k; o = (V((0, a, b)) if abs(d.x) > .5 else V((a, 0, b))) + d * 6; h = T.ray_cast(o, -d)[0]
                if h is None: raise SystemExit('шибка повз поверхню %s %s' % (kind, (a, b)))
                P.append(h + d * lift)
        n = len(O); put(mat, P, [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(len(K) - 1) for j in range(n)] + [[(len(K) - 1) * n + j for j in range(n)]], face=d)
        if frame: tube(frame, P[:n] + P[:1], fr, 6)

    def wheel(c, s, w, rr, holes=0, dual=False, lugs=22):
        """шина з ґрунтозачепами, диск, маточина; s - бік"""
        c = V(c); ax = V((s, 0, 0)); H = R - rr; lathe('rubber', c, ax, [(rr, -w * .72), (rr + H * .12, -w * .92), (rr + H * .45, -w), (R - H * .18, -w * .92), (R - .022, -w * .74), (R - .014, 0), (R - .022, w * .74), (R - H * .18, w * .92), (rr + H * .45, w), (rr + H * .12, w * .92), (rr, w * .72), (rr, -w * .72)], 40)
        for i in range(lugs * 2):
            q = PI * i / lugs; e = V((0, math.cos(q), math.sin(q))); t = V((0, -math.sin(q), math.cos(q))); g = 1 if i % 2 else -1; obox('rubber', c + ax * g * w * .47 + e * (R - .017), ax * g + t * .30, t - ax * g * .30, e, (w * .44, PI * R / lugs * .30, .017), .004, 1)
        o = -w * .55 if dual else w * .30
        lathe('rim', c, ax, [(rr + .012, w * .74), (rr - .012, w * .76), (rr - .022, w * .55), (rr - .035, o + .01), (rr * .80, o), (rr * .62, o + .030), (rr * .42, o + .034), (rr * .40, o + .030)][::-1], 32, True); lathe('rim', c, ax, [(rr - .01, -w * .72), (rr - .012, -w * .5)], 24)
        lathe('rim', c, ax, [(.001, o + .125), (rr * .15, o + .125), (rr * .20, o + .110), (rr * .24, o + .05), (rr * .44, o + .034)][::-1], 20, True)
        for i in range(6): q = PI / 3 * i; e = V((0, math.cos(q), math.sin(q))); tube('steel', [c + e * rr * .34 + ax * (o + .03), c + e * rr * .34 + ax * (o + .058)], .012, 6)
        for i in range(holes): q = 2 * PI * (i + .5) / holes; e = V((0, math.cos(q), math.sin(q))); lathe('dark', c + e * rr * .71 + ax * (o + .0165), ax + e * .45, [(rr * .13, 0), (rr * .13, .004)], 14)

    def lamp(c, r, d=(0, 1, 0), depth=.12, shell='body', lens='lamp'):
        lathe(shell, c, d, [(r * .45, -depth), (r * .85, -depth * .55), (r * 1.10, -.02), (r * 1.14, .004), (r * 1.10, .016), (r * .98, .016)], 28); lathe(lens, c, d, [(r, .002), (r, .012), (r * .75, .024), (r * .4, .031), (.001, .033)], 28)

    def mirror(s, a, b, r=.07): tube('chassis', [a, b], .008); lathe('chassis', b, (0, 1, 0), [(r * .7, .02), (r, .008), (r, -.008)], 20); lathe('steel', V(b) - V((0, .009, 0)), (0, -1, 0), [(r * .93, 0), (r * .93, .003)], 20)

    def chassis(xr, z0, z1, y0, y1, w, tr):
        """рама, мости, ресори, кардан, глушник"""
        for s in (-1, 1):
            box('chassis', (s * xr, y0, z0), (s * (xr + .07), y1, z1), .008)
            for yc, L in ((FA, .52), (RA, .62)):
                tube('chassis', [(s * (xr + .06), yc + L * a, z0 - .01 - (z0 - R - .06) * (1 - a * a)) for a in (-1, -.7, -.35, 0, .35, .7, 1)], .028, 8); box('chassis', (s * (xr + .01), yc - .05, R - .06), (s * (xr + .11), yc + .05, max(R + .09, z0 - .12)), .01)
        for yc, tk in ((FA, TF), (RA, tr)): tube('chassis', [(-tk + w * .5, yc, R), (tk - w * .5, yc, R)], .045, 12); lathe('chassis', (.10, yc, R), (0, 1, 0), [(.04, -.20), (.12, -.15), (.155, 0), (.12, .13), (.04, .17)], 20)
        for k in range(5): y = y0 + (y1 - y0) * (k + .5) / 5; box('chassis', (-xr, y - .03, z0 + .01), (xr, y + .03, z1 - .01), .006)
        tube('chassis', [(.10, FA - .15, R + .02), (.05, (FA + RA) / 2 + .2, z0 + .02), (.10, RA + .15, R + .02)], .030, 10); box('chassis', (-.18, FA - .95, z0 - .12), (.18, FA + (.10 if kind == 'zis5' else .35), z1), .04); tube('chassis', [(.25, FA - .3, z0 - .02), (.27, RA + .9, z0 - .05)], .024, 8); lathe('chassis', (.27, RA + .95, z0 - .05), (0, 1, 0), [(.03, -.32), (.07, -.30), (.07, .30), (.03, .32)], 18)

    def wiper(p, q, a, b): tube('chassis', [p, q], .006, 6); tube('chassis', [a, b], .007, 6)

    def louvers(s, x, ys, z0, z1, dx=0):
        for i, y in enumerate(ys): box('body', (s * (x(y) - .012), y - .022, z0), (s * (x(y) + .010), y + .010, z1), .007)

    def hub(c, s, r=.15):
        """маточина з барабаном на місці знятого колеса"""
        c = V(c); ax = V((s, 0, 0)); lathe('rim', c, ax, [(.05, -.12), (r * .96, -.11), (r, -.08), (r, .01), (r * .93, .025), (r * .55, .03), (r * .50, .075), (r * .30, .085), (.001, .088)], 28)
        for i in range(6): q = PI / 3 * i; e = V((0, math.cos(q), math.sin(q))); tube('steel', [c + e * r * .74 + ax * .02, c + e * r * .74 + ax * .055], .009, 6)

    def cut(mat, shapes):
        """віднімає тіла (bmesh) від усього, що вже є в матеріалі"""
        def ob(bm, n): me = bpy.data.meshes.new(n); bm.to_mesh(me); o = bpy.data.objects.new(n, me); bpy.context.scene.collection.objects.link(o); return o
        A_ = ob(acc[mat], 'a')
        for i, b in enumerate(shapes):
            bmesh.ops.triangulate(b, faces=b.faces[:]); bmesh.ops.recalc_face_normals(b, faces=b.faces)
            if b.calc_volume(signed=True) < 0: bmesh.ops.reverse_faces(b, faces=b.faces)
            B_ = ob(b, 'b%d' % i); m = A_.modifiers.new('m%d' % i, 'BOOLEAN'); m.operation = 'DIFFERENCE'; m.solver = 'MANIFOLD' if 'MANIFOLD' in m.bl_rna.properties['solver'].enum_items.keys() and not any(not e.is_manifold for e in acc[mat].edges) else 'EXACT'; m.object = B_
        me = A_.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4]); acc[mat].free(); acc[mat] = bm
        for o in list(bpy.data.objects): bpy.data.objects.remove(o)

    def cyl(x0, x1, y, z, r, seg=40):
        b = bmesh.new(); q = [[b.verts.new((x, y + r * math.cos(2 * PI * i / seg), z + r * math.sin(2 * PI * i / seg))) for i in range(seg)] for x in (x0, x1)]; b.faces.new(q[0]); b.faces.new(q[1][::-1]); [b.faces.new((q[0][i], q[1][i], q[1][(i + 1) % seg], q[0][(i + 1) % seg])) for i in range(seg)]; return b

    def cube(a, c):
        b = bmesh.new(); bmesh.ops.create_cube(b, size=1); [setattr(v, 'co', V([(p + q) / 2 + (q - p) * t for p, q, t in zip(a, c, v.co)])) for v in b.verts]; return b

    def solid(S):
        """тіло-різець із перерізів"""
        b = bmesh.new(); n = len(S[0]); q = [[b.verts.new(v) for v in s_] for s_ in S]; b.faces.new(q[0]); b.faces.new(q[-1]); [b.faces.new((q[i][j], q[i][(j + 1) % n], q[i + 1][(j + 1) % n], q[i + 1][j])) for i in range(len(S) - 1) for j in range(n)]; return b

    def plug(poly, r, axis, t0, t1, k=8):
        """призма-виріз: poly у (x, z) для осі y, у (y, z) для осі x"""
        O = rounded(poly, r, k); f = (lambda t, a, b: V((t, a, b))) if axis == 'x' else (lambda t, a, b: V((a, t, b))); return solid([[f(t, a, b) for a, b in O] for t in (t0, t1)])

    def aside(mat):
        """відкладає вже зроблене з матеріалу, щоб вирізи не чіпали його"""
        old = acc[mat]; acc[mat] = bmesh.new()
        def back(): me = bpy.data.meshes.new('t'); old.to_mesh(me); acc[mat].from_mesh(me); old.free()
        return back

    def helm(c, tilt, r=.205):
        """кермо з трьома спицями й колонка; c - центр обода, tilt - нахил площини"""
        c = V(c); ax = V((0, -math.sin(tilt), math.cos(tilt))); u = V((1, 0, 0)); w = ax.cross(u); tube('dark', [c + (u * math.cos(q) + w * math.sin(q)) * r for q in (2 * PI * i / 28 for i in range(29))], .012, 8); tube('dark', [c - ax * .03, c - ax * .60], .018, 8); lathe('dark', c - ax * .03, ax, [(.045, -.02), (.045, .01), (.001, .018)], 16)
        for q in (PI / 2, PI * 7 / 6, PI * 11 / 6): tube('dark', [c - ax * .03, c + (u * math.cos(q) + w * math.sin(q)) * (r - .005)], .008, 6)

    Y = lambda *q: [(FA + a, b) for a, b in q]
    # ================================================================ ГАЗ-69
    if kind == 'gaz69':
        W = .095
        for s in (-1, 1): wheel((s * TF, FA, R), s, W, .225); wheel((s * TR, RA, R), s, W, .225)
        chassis(.30, .46, .56, -1.86, FA + .55, W, TR)
        st = ((.545, .335, .98, 1.055), (.535, .350, .99, 1.075), (.48, .357, 1.0, 1.095), (.20, .40, 1.04, 1.145), (-.20, .47, 1.08, 1.195), (-.64, .56, 1.12, 1.235))
        loft('body', [ring(FA + y, w, .60, zs, z1, .42, .9) for y, w, zs, z1 in st]); hx = lambda y: float(.357 + (.56 - .357) * min(1, max(0, (FA + .48 - y) / 1.12)))
        prism('dark', rounded([(-.300, .655), (.300, .655), (.300, 1.015), (-.300, 1.015)], .03), FA + .53, FA + .549, .002, 'y')
        for i in range(10): x = (i - 4.5) * .0655; box('body', (x - .0165, FA + .53, .645), (x + .0165, FA + .568, 1.025), .009)
        for z in (.640, 1.028): box('body', (-.325, FA + .53, z - .012), (.325, FA + .562, z + .012), .008)
        for s in (-1, 1): louvers(s, hx, [FA + .18 - .078 * i for i in range(10)], 1.0, 1.065); tube('body', [(s * (hx(FA + q) + .004), FA + q, 1.085 + .02 * (.48 - q)) for q in (.46, .1, -.3, -.6)], .008, 6)      # жалюзі й край капота
        fender([(.50, .60), (.545, .74), (.52, .87), (.42, .965), (.25, 1.02), (.02, 1.025), (-.22, .985), (-.42, .88), (-.58, .72), (-.68, .52)], [(.40, .59), (.385, .67), (.34, .745), (.24, .815), (.10, .85), (-.05, .85), (-.22, .80), (-.36, .69), (-.46, .56), (-.50, .47)], .34, .86, .13, taper=lambda t: .10 * max(0, 1 - t * 6) ** 1.5)
        for s in (-1, 1):
            lamp((s * .565, FA + .56, .80), .088, depth=.16); lathe('chassis', (s * .73, FA + .475, .80), (s * .35, 1, 0), [(.028, -.05), (.036, 0), (.030, .02), (.02, .026)], 16); lathe('lamp', (s * .73, FA + .475, .80), (s * .35, 1, 0), [(.029, .015), (.02, .030), (.001, .034)], 14)
            tube('chassis', [(s * .345, FA + .30, 1.02), (s * .375, FA + .30, 1.05), (s * .385, FA + .33, 1.10)], .010, 6)
            for y in (.70,): tube('chassis', [(s * .33, FA + .60, .60), (s * .33, FA + y, .625), (s * .33, FA + y + .045, .68), (s * .33, FA + y + .01, .715), (s * .33, FA + y - .02, .69)], .013, 8)
        prism('chassis', rounded([(-.86, .50), (.86, .50), (.86, .60), (-.86, .60)], .02), FA + .60, FA + .655, .008, 'y')
        a = [PI * i / 14 for i in range(15)]; arch = [(RA + .44 * math.cos(q), .44 + .40 * math.sin(q)) for q in a]
        back = aside('body'); prism('body', Y((-.60, .50), (-.60, 1.16))[::1] + [(RA - .84, 1.16), (RA - .84, .50)] + [(RA - .44, .47)] + arch[::-1][1:-1] + [(RA + .44, .47)], -.79, .79, .022, seg=3); cut('body', [cube((-.755, RA + .47, .62), (.755, FA - .66, 1.4)), cube((-.755, RA - .80, .90), (.755, RA + .50, 1.4))]); back()
        fender.y = RA; fender([(.55, .46), (.53, .66), (.44, .84), (.25, .955), (0, .985), (-.25, .955), (-.46, .84), (-.60, .66), (-.66, .48)], [(.45, .46), (.435, .60), (.36, .74), (.20, .835), (0, .86), (-.20, .835), (-.36, .74), (-.44, .60), (-.46, .47)], .70, .875, .045); fender.y = FA
        loft('body', [ring(FA + y, w, 1.0, zs, z1, .30, .7) for y, w, zs, z1 in ((-.56, .60, 1.13, 1.20), (-.60, .775, 1.15, 1.235), (-.79, .785, 1.19, 1.275), (-.82, .78, 1.19, 1.27))])      # торпедо перед лобовим склом
        n = V((0, .97, .24)); up = V((0, -.24, .97)); C = V((0, FA - .845, 1.50)); 
        for z, h_ in ((-.231, .024), (.231, .024)): obox('body', C + up * z, (1, 0, 0), n, up, (.715, .017, h_), .008)      # рамка лобового скла: два отвори, стояк посередині
        for x, w_ in ((-.688, .027), (0, .020), (.688, .027)): obox('body', C + V((x, 0, 0)), (1, 0, 0), n, up, (w_, .017, .255), .008)
        for s in (-1, 1):
            P = [C + V((s * x, 0, 0)) + up * z for x, z in ((.012, -.215), (.670, -.215), (.670, .215), (.012, .215))]; put('glass', P, [(0, 1, 2, 3)], face=(0, 1, 0)); q = [C + V((s * x, 0, .005)) + n * .021 + up * z for x, z in rounded([(.02, -.205), (.65, -.205), (.65, .205), (.02, .205)], .05)]; tube('rubber', q + q[:1], .009, 6)
            wiper(C + V((s * .30, 0, 0)) + n * .02 + up * .225, C + V((s * .24, 0, 0)) + n * .035 + up * .06, C + V((s * .31, 0, 0)) + n * .032 + up * .13, C + V((s * .17, 0, 0)) + n * .032 + up * -.02)
            tube('chassis', [(s * .20, FA + .02, 1.175), (s * .20, FA + .02, 1.205), (s * .10, FA + .02, 1.215), (s * .10, FA + .02, 1.18)], .008, 6)
        T = [ring(FA + y, w, 1.09, zs, z1, .42, .75, 28, sl) for y, w, zs, z1, sl in ((-.950, .722, 1.70, 1.785, .245), (-1.06, .765, 1.74, 1.885, .10), (-1.30, .800, 1.78, 1.985, 0), (-1.65, .806, 1.80, 2.02, 0), (-2.05, .803, 1.79, 2.015, 0), (-2.45, .808, 1.80, 2.03, 0), (-2.85, .803, 1.78, 2.01, 0), (-3.06, .795, 1.76, 1.985, 0), (-3.13, .765, 1.72, 1.94, 0))]; S = []
        for a_, b_ in zip(T, T[1:]):
            for k in range(6): S.append([p.lerp(q, k / 6) for p, q in zip(a_, b_)])
        S.append(T[-1]); wr = lambda p: noise.noise(p * 3.1) * .012 + noise.noise(V((p.x * 6, p.y * 11, p.z * 4))) * .005
        loft('tarp', [[p + V((math.copysign(1, p.x) * .7 if abs(p.x) > .3 else 0, 0, .7 if p.z > 1.6 else 0)) * wr(p) for p in s_] for s_ in S])
        SW, RWN = Y((-.985, 1.345), (-1.425, 1.345), (-1.425, 1.690), (-1.125, 1.690)), [(-.26, 1.42), (.26, 1.42), (.26, 1.68), (-.26, 1.68)]
        for s in (-1, 1): pane('glass', 'tarp', SW, (s, 0, 0), -.004, .04, 'tarp', .012)
        pane('glass', 'tarp', RWN, (0, -1, 0), -.004, .04, 'tarp', .012)
        # тент порожнистий і відкритий до лобового скла; рамки вікон лишаються
        keep_ = [solid([[p + V((0, .06, 0)) for p in ring(FA - .950, .692, 1.00, 1.69, 1.752, .42, .75, 28, .245)]] + [ring(FA + y, w - .030, 1.00, zs - .01, z1 - .032, .42, .75, 28, sl) for y, w, zs, z1, sl in ((-.950, .722, 1.70, 1.785, .245), (-1.06, .765, 1.74, 1.885, .10), (-1.30, .800, 1.78, 1.985, 0), (-1.65, .806, 1.80, 2.02, 0), (-2.05, .803, 1.79, 2.015, 0), (-2.45, .808, 1.80, 2.03, 0), (-2.85, .803, 1.78, 2.01, 0), (-3.09, .795, 1.76, 1.985, 0))])]
        cut('tarp', [plug(RWN, .04, 'y', -1.6, -2.1)] + [plug(SW, .04, 'x', s * .6, s * 1.0) for s in (-1, 1)] + keep_)
        # салон
        for x in (-.36, .36): box('seat', (x - .25, FA - 1.52, .74), (x + .25, FA - 1.06, .90), .045, 3); obox('seat', (x, FA - 1.60, 1.12), (1, 0, 0), (0, 1, .2), (0, -.2, 1), (.25, .05, .24), .045, 3); box('chassis', (x - .20, FA - 1.48, .62), (x + .20, FA - 1.10, .75), .01)
        box('seat', (-.62, RA - .40, .92), (.62, RA + .10, 1.06), .045, 3); obox('seat', (0, RA - .46, 1.24), (1, 0, 0), (0, 1, .14), (0, -.14, 1), (.62, .05, .20), .045, 3)
        helm((-.36, FA - 1.02, 1.30), .85); lathe('dark', (-.36, FA - .83, 1.17), (0, -1, 0), [(.07, -.01), (.07, .008), (.001, .012)], 20); tube('dark', [(.0, FA - .80, .66), (0, FA - .98, 1.02)], .011, 8); lathe('dark', (0, FA - .985, 1.03), (0, -.3, 1), [(.001, -.022), (.022, 0), (.001, .022)], 14)
        lathe('chassis', (0, -1.885, .56), (0, -1, 0), [(.055, 0), (.055, .012), (.030, .020), (.026, .045)], 20); tube('chassis', [(.0, -1.930, .56 + .038), (.030, -1.945, .56 + .025), (.038, -1.958, .56), (.030, -1.965, .56 - .025), (0, -1.965, .56 - .038), (-.030, -1.965, .56 - .025), (-.038, -1.958, .56), (-.030, -1.945, .56 + .025), (0, -1.930, .56 + .038)], .013, 8)      # буксирний прилад
        for s in (-1, 1):
            tube('rope', [(s * .822, y, 1.125 if i % 2 else 1.085) for i, y in enumerate([FA - 1.55 - 1.5 * j / 14 for j in range(15)])], .005, 6)
            tube('steel', [(s * .795, FA - 1.38, 1.02), (s * .83, FA - 1.38, 1.02), (s * .83, FA - 1.26, 1.015)], .009, 8); box('body', (s * .785, FA - .75, .60), (s * .800, FA - .735, 1.12), .004)
            for z in (.72, 1.02): tube('body', [(s * .797, FA - .80, z - .05), (s * .797, FA - .80, z + .05)], .013, 8)
            tube('body', [(s * .792, FA - 1.46, .60), (s * .792, FA - 1.42, .80), (s * .792, FA - 1.36, 1.06)], .010, 6); box('chassis', (s * .60, FA - 1.62, .43), (s * .84, FA - .70, .455), .008)
            # зад за фото GAZ-69 (rear), Bialystok Muzeum Wojska GAZ-69 03: круглі ліхтарі, відбивач, дугові бампери, тавровані фільонки борту
            lathe('chassis', (s * .690, -1.885, .945), (0, -1, 0), [(.060, 0), (.062, .030), (.058, .036)], 28); lathe('red', (s * .690, -1.885, .945), (0, -1, 0), [(.056, .030), (.050, .046), (.030, .055), (.001, .058)], 28); lathe('chassis', (s * .735, -1.895, .600), (0, -1, 0), [(.030, 0), (.030, .010), (.026, .012)], 20); lathe('red', (s * .735, -1.895, .600), (0, -1, 0), [(.026, .010), (.018, .014), (.001, .016)], 20)
            U_ = [V((s * x, y, 0)) for x, y in ((.420, -1.885), (.420, -1.930), (.432, -1.962), (.460, -1.982), (.500, -1.990), (.700, -1.990), (.740, -1.982), (.768, -1.962), (.780, -1.930), (.780, -1.885))]; Q_ = []
            for i, p_ in enumerate(U_): t_ = (U_[min(i + 1, len(U_) - 1)] - U_[max(i - 1, 0)]).normalized(); n_ = V((-t_.y, t_.x, 0)) * .003; Q_.append([p_ + n_ + V((0, 0, .490)), p_ - n_ + V((0, 0, .490)), p_ - n_ + V((0, 0, .590)), p_ + n_ + V((0, 0, .590))])
            loft('chassis', Q_); q_ = [(s * x, RA - .841, z) for x, z in rounded([(.06, .70), (.50, .70), (.50, 1.06), (.06, 1.06)], .05, 5)]; tube('body', q_ + q_[:1], .008, 6)
        for x in (-.55, .55): box('chassis', (x - .02, -1.925, 1.02), (x + .02, -1.895, 1.17), .005)
        wheel((-.915, FA - 1.80, .985), -1, W, .225); box('chassis', (-.90, FA - 1.86, .95), (-.78, FA - 1.74, 1.02), .01)
        lamp((-.80, FA - .72, 1.34), .075, depth=.09, shell='chassis'); tube('chassis', [(-.80, FA - .77, 1.12), (-.80, FA - .77, 1.30)], .012, 8); mirror(-1, (-.77, FA - .82, 1.40), (-.98, FA - .80, 1.42), .06); mirror(1, (.77, FA - .82, 1.40), (.96, FA - .80, 1.42), .06)
    # ================================================================ ГАЗ-67
    if kind == 'gaz67':
        W = .10
        for s in (-1, 1): wheel((s * TF, FA, R), s, W, .225); wheel((s * TR, RA, R), s, W, .225)
        chassis(.28, .46, .56, -1.55, FA + .42, W, TR)
        loft('body', [ring(FA + y, w, .60, zs, z1, .8, .75) for y, w, zs, z1 in ((.425, .255, .92, 1.055), (.415, .27, .93, 1.075), (.35, .28, .94, 1.09), (0, .36, 1.0, 1.125), (-.40, .46, 1.03, 1.155), (-.72, .56, 1.05, 1.175))]); hx = lambda y: .28 + .28 * (FA + .35 - y) / 1.07
        P = [(-.235, .64), (.235, .64)] + [(.235 * math.cos(q), .92 + .115 * math.sin(q)) for q in (PI * i / 12 for i in range(13))]; prism('dark', P, FA + .41, FA + .428, .002, 'y')
        for i in range(8): x = (i - 3.5) * .064; box('body', (x - .015, FA + .41, .63), (x + .015, FA + .446, .925 + .115 * math.sqrt(max(0, 1 - (x / .25) ** 2))), .009)
        tube('body', [(x, FA + .43, z) for x, z in P + P[:1]], .014, 8)
        for s in (-1, 1): louvers(s, hx, [FA + .05 - .075 * i for i in range(7)], .92, 1.0)
        H = [(.56, .74), (.50, .875), (-.30, .885), (-.86, .475), (-1.52, .465)]; fender(H, [(a - (.03 if i < 1 else 0), b - (.055 if i else .03)) for i, (a, b) in enumerate(H)], .26, .84, .018, 60, True)
        for s in (-1, 1):
            put('body', [(s * .27, FA + .42, .87), (s * .27, FA + .42, 1.0), (s * .50, FA + .30, .878), (s * .34, FA - .35, 1.0), (s * .60, FA - .35, .875), (s * .27, FA - .35, .87)], [(0, 1, 2), (1, 3, 4, 2), (0, 5, 3, 1), (0, 2, 4, 5), (3, 5, 4)])
            lamp((s * .43, FA + .44, 1.0), .085, depth=.14); lathe('tarp', (s * .43, FA + .44, 1.0), (0, 1, 0), [(.097, -.035), (.101, .02), (.085, .040), (.001, .048)], 24); box('dark', (s * .37, FA + .47, 1.005), (s * .49, FA + .492, 1.022), .004); tube('chassis', [(s * .43, FA + .36, .88), (s * .43, FA + .36, .95)], .018, 8)
            tube('chassis', [(s * .28, FA + .40, .52), (s * .28, FA + .60, .53)], .022, 8)
            # борт із низьким вирізом дверей, крило над заднім колесом
            prism('body', [(FA - .68, .48), (FA - .68, 1.13), (FA - .86, 1.16), (FA - .93, 1.02), (FA - 1.0, .68), (FA - 1.40, .68), (FA - 1.50, 1.0), (FA - 1.58, 1.04), (-1.62, 1.04), (-1.62, .48)], s * .600, s * .625, .008); box('tarp', (s * .627, FA - 1.47, .50), (s * .640, FA - .93, 1.02), .005)
            tube('chassis', [(s * .60, FA - 1.50, 1.05), (s * .60, FA - 1.50, 1.56)], .014, 8); tube('chassis', [(s * .60, -1.55, 1.05), (s * .61, -1.50, 1.54)], .014, 8); box('red', (s * .46, -1.655, .66), (s * .55, -1.62, .73), .01)
        fender.y = RA; fender([(.47, .47), (.45, .66), (.33, .82), (.12, .895), (-.12, .895), (-.33, .82), (-.46, .66), (-.50, .52)], [(.44, .46), (.42, .63), (.31, .775), (.11, .85), (-.11, .85), (-.31, .775), (-.43, .63), (-.47, .51)], .60, .84, .02); fender.y = FA
        box('body', (-.62, -1.635, .50), (.62, -1.61, 1.04), .008); box('body', (-.62, -1.62, .47), (.62, FA - .68, .50), .004); box('body', (-.60, FA - .74, .50), (.60, FA - .68, 1.13), .01); loft('body', [ring(FA + y, w, 1.0, 1.08, z1, .5, .7) for y, w, z1 in ((-.68, .575, 1.178), (-.84, .625, 1.19), (-.90, .625, 1.185))])
        for x in (-.32, .32): box('seat', (x - .25, FA - 1.55, .56), (x + .25, FA - 1.10, .76), .05, 3); obox('seat', (x, FA - 1.60, .98), (1, 0, 0), (0, 1, .2), (0, -.2, 1), (.25, .055, .24), .045, 3)
        box('seat', (-.56, -1.52, .54), (.56, -1.10, .74), .05, 3); obox('seat', (0, -1.54, .93), (1, 0, 0), (0, 1, .12), (0, -.12, 1), (.56, .05, .20), .045, 3)
        hub = V((-.32, FA - 1.06, 1.08)); ax = V((0, -.72, .69)); u, w_ = V((1, 0, 0)), ax.cross(V((1, 0, 0))); tube('dark', [hub + (u * math.cos(q) + w_ * math.sin(q)) * .20 for q in (2 * PI * i / 24 for i in range(25))], .012, 6); tube('dark', [hub - u * .2, hub + u * .2], .009, 6); tube('dark', [hub, hub - ax * .45], .018, 8)
        n = V((0, .98, .20)); up = V((0, -.20, .98)); C = V((0, FA - .915, 1.41))      # розкладна рамка на дві шибки
        for a_, b_ in (((-.64, -.225), (.64, -.225)), ((-.64, .225), (.64, .225)), ((-.64, -.225), (-.64, .225)), ((.64, -.225), (.64, .225)), ((0, -.225), (0, .225))): p, q = (C + V((x, 0, 0)) + up * z for x, z in (a_, b_)); tube('body', [p, q], .018, 8)
        for s in (-1, 1):
            q = [C + V((s * x, 0, 0)) + up * z for x, z in ((.012, -.215), (.63, -.215), (.63, .215), (.012, .215))]; put('glass', q, [(0, 1, 2, 3)], face=(0, 1, 0)); wiper(C + V((s * .3, 0, 0)) + n * .02 + up * .21, C + V((s * .22, 0, 0)) + n * .025 + up * .06, C + V((s * .28, 0, 0)) + n * .024 + up * .12, C + V((s * .16, 0, 0)) + n * .024 + up * -.03); tube('chassis', [C + V((s * .64, 0, 0)) + up * -.2, V((s * .625, FA - .84, 1.10))], .012, 6)
        S = []; ST = ((-.90, .645, 1.60, 1.665), (-1.2, .645, 1.60, 1.70), (-1.52, .645, 1.60, 1.72), (-1.9, .64, 1.575, 1.69), (-2.3, .64, 1.57, 1.69), (-2.62, .635, 1.56, 1.67), (-2.68, .62, 1.53, 1.64))
        for a_, b_ in zip(ST, ST[1:] + ST[-1:]):
            for k in range(6 if a_ != ST[-1] else 1):
                y, w, zs, z1 = (p + (q - p) * k / 6 for p, q in zip(a_, b_)); O = ring(FA + y, w, zs - (.10 if y > -1.6 else .20), zs, z1, .4, .7, 20); O = [p + V((0, 0, 1 if p.z > 1.5 else 0)) * (noise.noise(p * 3.2) * .018 + noise.noise(p * 8) * .005) + V((math.copysign(noise.noise(p * 5) * .012, p.x), 0, 0)) for p in O]; S.append(O + [p + V((-math.copysign(.010, p.x) if abs(p.x) > .55 else 0, 0, -.010 if abs(p.x) < .6 else 0)) for p in O[::-1]])
        loft('tarp', S); prism('tarp', [(-1.565, 1.62), (-1.578, 1.62), (-1.632, 1.0), (-1.619, 1.0)], -.62, .62, .003); pane('kwin', 'tarp', [(-.24, 1.26), (.24, 1.26), (.24, 1.46), (-.24, 1.46)], (0, -1, 0), .004, .03)
        prism('chassis', rounded([(-.72, .50), (.72, .50), (.72, .60), (-.72, .60)], .015), FA + .59, FA + .635, .008, 'y')
        lathe('rubber', (.18, -1.735, .86), (0, -1, 0), [(.225, -.07), (.30, -.095), (.355, -.08), (.366, 0), (.355, .08), (.30, .095), (.225, .07), (.225, -.07)], 40); lathe('rim', (.18, -1.735, .86), (0, -1, 0), [(.001, .03), (.09, .03), (.10, .0), (.18, .0), (.215, .05), (.235, .072)][::-1], 28, True)
        for i in range(44):
            q = PI * i / 22; e = V((math.cos(q), 0, math.sin(q))); t = V((-math.sin(q), 0, math.cos(q))); g = 1 if i % 2 else -1; obox('rubber', V((.18, -1.735, .86)) + V((0, g * .047, 0)) + e * .363, V((0, g, 0)) + t * .3, t - V((0, g * .3, 0)), e, (.044, .016, .017), .004, 1)
    # ================================================================ ГАЗ-51, ГАЗ-63
    if kind in ('gaz51', 'gaz63', 'wgaz51'):
        wr_ = kind == 'wgaz51'; hi = kind == 'gaz63'; U = .12 if hi else 0; W = .135 if hi else .105; rr = .25 if hi else .27
        for s in (-1, 1):
            if wr_: hub((s * TF, FA, R), s, .17); hub((s * .80, RA, R), s, .19); continue
            wheel((s * TF, FA, R), s, W, rr, 0 if hi else 6)
            if hi: wheel((s * TR, RA, R), s, W, rr)
            else: wheel((s * .955, RA, R), s, W, rr, 6, True); wheel((s * .715, RA, R), s, W, rr)
        chassis(.38, .66 + U, .82 + U, FA - 4.42 if hi else -2.78, FA + .66, W, TR); up_ = lambda q: [(a, b + U) for a, b in q]
        # кабіна за фото ГАЗ-51 (профіль, фас) і ГАЗ-63: горизонтальні зрізи, лобове скло кутом з двох пласких шибок, дах без козирка
        lin = lambda q, a, b: next((c + (d - c) * (q - e) / (f - e) for e, f, c, d in zip(a, a[1:], b, b[1:]) if e <= q <= f), b[-1] if q > a[-1] else b[0])
        def sec(z, dx=0, dy=0, k=1, zz=None, t=0):
            """зріз на висоті z; dx, dy - відступ усередину, t - товщина (для порожнини), k - стиск до центра даху"""
            w = lin(z, (.55, .74, 1.0, 1.40, 1.52, 1.80, 2.0), (.728, .742, .764, .770, .757, .708, .665)) - dx - t; yf = lin(z, (.55, 1.40, 1.50, 1.94, 2.13), (-.545, -.550, -.590, -.850, -.965)) - dy - t; yr = lin(z, (.55, 1.50, 1.85, 2.13), (-1.635, -1.635, -1.610, -1.575)) + dy + t; m = (yf - yr) / 2; rf, rb = min(.13, m * .7), min(.15, m * .7); P = []
            bow = lambda x: -.075 * math.sqrt((x / .6) ** 2 + .0016)
            for x in (-1, -.8, -.6, -.4, -.2, -.06, 0, .06, .2, .4, .6, .8, 1): x *= w - rf; P.append((x, yf + bow(x)))
            e = yf + bow(w - rf)
            for g in (PI / 2 * i / 8 for i in range(1, 9)): P.append((w - rf + rf * math.sin(g), e - rf + rf * math.cos(g)))
            for i in range(1, 6): P.append((w, e - rf + (yr + rb - e + rf) * i / 6))
            for g in (PI / 2 * i / 8 for i in range(9)): P.append((w - rb + rb * math.cos(g), yr + rb - rb * math.sin(g)))
            for i in range(1, 6): P.append((w - rb - 2 * (w - rb) * i / 6, yr))
            for g in (PI / 2 * i / 8 for i in range(9)): P.append((-w + rb - rb * math.sin(g), yr + rb - rb * math.cos(g)))
            for i in range(1, 6): P.append((-w, yr + rb + (e - rf - yr - rb) * i / 6))
            for g in (PI / 2 * i / 8 for i in range(8)): P.append((-w + rf - rf * math.cos(g), e - rf + rf * math.sin(g)))
            c = (yf + yr) / 2; return [V((x * k, FA + c + (y - c) * k, (zz or z) + U)) for x, y in P]
        def shell(z0, t, top):
            """стінки, плавний перехід у дах і пологий купол"""
            S = [sec(z, t=t) for z in [z0] + [z for z in (.62, .74, .9, 1.05, 1.2, 1.32, 1.40, 1.45, 1.50, 1.56, 1.62, 1.68, 1.74, 1.80) if z > z0 + .02]]
            for k in (.997, .985, .965, .935, .89, .83, .75, .65, .52, .36, .18, .03): q = (.33 - top) * (1 - k ** 2.5) ** .4; S.append(sec(1.80 + q, 0, 0, k, None, t))
            return S
        loft('body', shell(.55, 0, 0)); acc['body'].faces.ensure_lookup_table(); acc['body'].normal_update(); T_ = BVHTree.FromBMesh(acc['body'])
        fr_ = lambda x, z, l=0: T_.ray_cast(V((x, FA + 3, z + U)), V((0, -1, 0)))[0] + V((0, .87, .5)) * l; sd_ = lambda s, y, z, l=0: T_.ray_cast(V((s * 3, FA + y, z + U)), V((-s, 0, 0)))[0] + V((s * l, 0, 0))
        WS = [(-.585, 1.555), (0, 1.535), (.585, 1.555), (.525, 1.872), (0, 1.892), (-.525, 1.872)]; DW = [(-.770, 1.530), (-1.365, 1.530), (-1.365, 1.880), (-.965, 1.880)]; RW = [(-.40, 1.545), (.40, 1.545), (.385, 1.845), (-.385, 1.845)]
        gls = not wr_; cuts = [plug(up_(WS), .085, 'y', FA - .20, FA - 1.18), plug(up_(RW), .11, 'y', FA - 1.45, FA - 2.0)] + [plug([(FA + a, b + U) for a, b in DW], .045, 'x', s * .50, s * 1.2) for s in (-1, 1)] + [solid(shell(.80, .028, .028))]      # порожнина останньою: інакше розв'язувач плутає вкладені оболонки
        for s in (-1, 1):
            if gls: pane('glass', 'body', up_([(s * .012, 1.525), (s * .592, 1.545), (s * .535, 1.882), (s * .012, 1.902)]), (0, 1, 0), -.012, .08); pane('glass', 'body', [(FA + a, b + U) for a, b in ((-.760, 1.522), (-1.373, 1.522), (-1.373, 1.888), (-.960, 1.888))], (s, 0, 0), -.014, .045)
        if gls: pane('glass', 'body', up_([(-.41, 1.537), (.41, 1.537), (.395, 1.853), (-.395, 1.853)]), (0, -1, 0), -.012, .11)
        cut('body', cuts); O = [fr_(x, z, .004) for x, z in rounded(WS, .085, 8)]; tube('rubber', O + O[:1], .011, 8); O = [T_.ray_cast(V((x, -9, z + U)), V((0, 1, 0)))[0] + V((0, -.003, 0)) for x, z in rounded(RW, .11, 8)]; tube('rubber', O + O[:1], .010, 8); tube('body', [fr_(0, z, .004) for z in (1.535, 1.62, 1.71, 1.80, 1.892)], .013, 8)
        for s in (-1, 1):
            O = [sd_(s, y, z, .001) for y, z in rounded(DW, .045, 8)]; tube('rubber', O + O[:1], .007, 6); tube('body', [sd_(s, y, z, -.006) for y, z in ((-.985, 1.53), (-.985, 1.65), (-.985, 1.77), (-.985, 1.88))], .010, 8)      # стійка кватирки
            O = [sd_(s, y, z, .002) for y, z in smooth([(-.600, 1.50), (-.70, 1.66), (-.82, 1.86), (-.93, 1.940), (-1.10, 1.955), (-1.30, 1.950), (-1.405, 1.90), (-1.425, 1.78), (-1.425, 1.60)], 40) for y, z in [(y.x, y.y)]] if 0 else [sd_(s, q.x, q.y, .003) for q in smooth([(-.640, 1.52), (-.74, 1.69), (-.84, 1.855), (-.94, 1.925), (-1.10, 1.940), (-1.30, 1.935), (-1.400, 1.89), (-1.425, 1.78), (-1.425, 1.60)], 40)]; tube('body', O, .008, 6)      # водостік над дверима
        # салон
        box('seat', (-.62, FA - 1.42, .92 + U), (.62, FA - .98, 1.07 + U), .045, 3); obox('seat', (0, FA - 1.475, 1.32 + U), (1, 0, 0), (0, 1, .16), (0, -.16, 1), (.62, .055, .25), .045, 3); box('body', (-.60, FA - 1.40, .80 + U), (.60, FA - 1.02, .92 + U), .01)
        prism('body', [(FA - .60, 1.20 + U), (FA - .60, 1.50 + U), (FA - .69, 1.505 + U), (FA - .73, 1.47 + U), (FA - .70, 1.24 + U)], -.715, .715, .012)
        for x, r in ((-.36, .075), (-.19, .045), (.02, .045)): lathe('dark', (x, FA - .722, 1.385 + U), (0, -1, -.13), [(r, -.01), (r, .006), (r * .9, .010), (.001, .010)], 24)
        hb = V((-.36, FA - .93, 1.43 + U)); ax = V((0, -.62, .78)).normalized(); u = V((1, 0, 0)); w_ = ax.cross(u); tube('dark', [hb + (u * math.cos(q) + w_ * math.sin(q)) * .205 for q in (2 * PI * i / 28 for i in range(29))], .012, 8); tube('dark', [hb - ax * .03, hb - ax * .62], .018, 8)
        for q in (PI / 2, PI * 7 / 6, PI * 11 / 6): tube('dark', [hb - ax * .03, hb + (u * math.cos(q) + w_ * math.sin(q)) * .2], .008, 6)
        lathe('dark', hb - ax * .03, ax, [(.045, -.02), (.045, .01), (.001, .018)], 16); tube('dark', [(.02, FA - .72, .82 + U), (.02, FA - .84, 1.12 + U), (.03, FA - .92, 1.20 + U)], .011, 8); lathe('dark', (.03, FA - .925, 1.21 + U), (0, -.4, 1), [(.001, -.022), (.022, 0), (.001, .022)], 14)
        # капот і решітка: штампована панель, 10 наскрізних щілин із заокругленими кінцями
        ST = ((.500, .388, 1.300, 1.352), (.492, .400, 1.302, 1.366), (.470, .406, 1.304, 1.376), (.35, .443, 1.308, 1.402), (.15, .513, 1.314, 1.440), (-.08, .593, 1.320, 1.478), (-.30, .669, 1.328, 1.510), (-.47, .728, 1.336, 1.530), (-.60, .766, 1.345, 1.545), (-.66, .768, 1.350, 1.548)); keep = acc['body']; acc['body'] = bmesh.new()
        loft('body', [[p + V((0, 0, U)) for p in ring(FA + y, w, .64, zs, z1, .34, .80, 28)] for y, w, zs, z1 in ST])
        def hx(y):
            y -= FA
            for a_, b_ in zip(ST, ST[1:]):
                if a_[0] >= y >= b_[0]: return a_[1] + (b_[1] - a_[1]) * (a_[0] - y) / (a_[0] - b_[0])
            return ST[0][1]
        gx = [(i - 4.5) * .0690 for i in range(10)]; cut('body', [plug(up_([(x - .0175, .668), (x + .0175, .668), (x + .0175, 1.278), (x - .0175, 1.278)]), .0170, 'y', FA + .44, FA + .60, 5) for x in gx]); d = keep.copy(); me_ = bpy.data.meshes.new('t'); d.to_mesh(me_); d.free(); keep.free(); acc['body'].from_mesh(me_)
        box('dark', (-.345, FA + .4405, .655 + U), (.345, FA + .443, 1.29 + U), .0005, 1)
        for i in range(11): x = (i - 5) * .0690; prism('body', rounded([(x - .0135, .676 + U), (x + .0135, .676 + U), (x + .0135, 1.270 + U), (x - .0135, 1.270 + U)], .012, 4), FA + .495, FA + .509, .006, 'y', 3)      # випуклі ребра між щілинами
        tube('body', [(0, FA + y, z + U + .001) for y, _, _, z in ST[2:]], .006, 6)
        for s in (-1, 1):
            rib = lambda a, b, z: tube('body', [(s * (hx(FA + a + (b - a) * q / 5) - .002), FA + a + (b - a) * q / 5, z + U) for q in range(6)], .009, 8)
            for a, b, z in ((-.02, -.36, 1.245), (-.02, -.32, 1.205), (.32, -.28, 1.150), (.36, .10, 1.035), (.36, .14, .990), (.36, .18, .945)): rib(a, b, z)      # штамповані ребра боковин
            for y in (.425, -.445):
                for z in (.78, .95, 1.03, 1.12, 1.26): c = V((s * hx(FA + y), FA + y, z + U)); lathe('body', c, (s, .1, 0), [(.012, -.002), (.012, .005), (.007, .008), (.001, .008)], 8)
            c = V((s * (hx(FA + .36) + .012), FA + .36, 1.325 + U)); tube('chassis', [c, c + V((s * .02, .045, -.055)), c + V((s * .022, .085, -.105))], .008, 8); tube('chassis', [c + V((s * .022, .060, -.110)), c + V((s * .022, .112, -.098))], .010, 8); lathe('chassis', c - V((s * .004, 0, 0)), (s, 0, 0), [(.018, -.006), (.018, .004), (.001, .008)], 12)      # замок капота
            obox('body', (s * .33, FA - .40, 1.507 + U), (1, 0, 0), (0, 1, -.13), (0, .13, 1), (.075, .070, .012), .010, 3)      # забірник повітря
        k = 1.09 if hi else 1
        fender(up_([(.50, .60), (.585, .74), (.590, .89), (.50, 1.035), (.32, 1.125), (.06, 1.165), (-.18, 1.14), (-.41, 1.02), (-.575, .82), (-.69, .53)]), up_([(.47 * k, .60), (.455 * k, .73), (.385 * k, .87), (.25, .985), (.05, 1.04), (-.14, 1.015), (-.31 * k, .905), (-.43 * k, .745), (-.50 * k, .60), (-.545 * k, .51)]), .36, .965 if not hi else .985, .16, taper=lambda t: .14 * max(0, 1 - t * 5) ** 1.6)
        for s in (-1, 1):
            c = V((s * .590, FA + .600, .970 + U)); lathe('body', c, (0, 1, 0), [(.012, -.40), (.045, -.34), (.085, -.22), (.112, -.09), (.121, -.012), (.119, 0), (.100, .002)], 32); lathe('chassis', c, (0, 1, 0), [(.121, -.022), (.128, -.006), (.127, .010), (.116, .018), (.104, .012)], 32); lathe('lamp', c, (0, 1, 0), [(.106, .006), (.100, .016), (.075, .028), (.04, .035), (.001, .037)], 32)
            c = V((s * .795, FA + .560, .955 + U)); lathe('body', c, (0, 1, 0), [(.008, -.13), (.022, -.08), (.030, -.02), (.031, 0), (.026, .002)], 18); lathe('lamp', c, (0, 1, 0), [(.027, .0), (.021, .014), (.001, .020)], 16)
            box('body', (s * .60, FA - 1.60, .52 + U), (s * .96, FA - .64, .55 + U), .012)
            for y in (-.8, -1.0, -1.2, -1.4): box('chassis', (s * .64, FA + y - .01, .548 + U), (s * .94, FA + y + .01, .556 + U), .003)
            box('chassis', (s * .44, FA - 1.5, .55 + U), (s * .62, FA - .66, .80 + U), .01)
            c = sd_(s, -1.36, 1.365); tube('steel', [c, c + V((s * .040, 0, 0)), c + V((s * .046, .05, .004)), c + V((s * .042, .115, .010))], .009, 8); lathe('steel', c - V((s * .002, 0, 0)), (s, 0, 0), [(.022, 0), (.020, .008), (.010, .012)], 16)
            for z in (.93, 1.37): c = sd_(s, -.592, z); tube('body', [c + V((s * .008, 0, -.045)), c + V((s * .008, 0, .045))], .013, 10); obox('body', c + V((s * .003, .03, 0)), (s, 0, 0), (0, 1, 0), (0, 0, 1), (.004, .035, .032), .003)
            a = fr_(s * .24, 1.945, .012); b_ = fr_(s * .19, 1.72, .030); lathe('chassis', a, (0, .87, .5), [(.014, -.012), (.014, .012), (.001, .018)], 12); wiper(a, b_, fr_(s * .25, 1.83, .016), fr_(s * .13, 1.60, .016))
            a = sd_(s, -.60, 1.41, .012); mirror(s, a, (s * 1.03, FA - .47, 1.70 + U), .085)
        b = .86 if not hi else 1.0      # бампер: гнутий профіль із двома полицями, кінці загнуті назад
        loft('chassis', [[V((x, FA + b + y - .13 * max(0, (abs(x) - .78) / .24) ** 2, z + U)) for y, z in ((-.065, .580), (-.012, .580), (0, .592), (0, .622), (-.009, .634), (-.009, .681), (0, .693), (0, .723), (-.012, .735), (-.065, .735))] for x in (-1.02, -.98, -.94, -.90, -.86, -.82, -.78, -.4, 0, .4, .78, .82, .86, .90, .94, .98, 1.02)])
        for s in (-1, 1): box('chassis', (s * .38, FA + .60, .62 + U), (s * .45, FA + b - .05, .70 + U), .008); tube('chassis', [(s * .40, FA + b - .10, .70 + U), (s * .40, FA + b - .03, .79 + U), (s * .40, FA + b + .02, .80 + U), (s * .40, FA + b + .025, .745 + U)], .015, 8)
        if hi: lathe('chassis', (0, FA + .86, .80 + U), (1, 0, 0), [(.05, -.30), (.09, -.29), (.09, -.26), (.055, -.25), (.055, .12), (.09, .13), (.09, .16), (.05, .17)], 20); box('chassis', (.17, FA + .77, .70 + U), (.34, FA + .94, .90 + U), .03); box('chassis', (-.5, FA + .74, .69 + U), (.5, FA + .95, .715 + U), .005)
        for s in () if wr_ or hi else (-1, 1): box('chassis', (s * .52, -2.80, .84 + U), (s * .86, -2.74, .95 + U), .01); box('red', (s * .54, -2.822, .855 + U), (s * .68, -2.79, .935 + U), .01); box('orange', (s * .70, -2.822, .855 + U), (s * .84, -2.79, .935 + U), .01)
        if kind == 'gaz51':
            Y0, Y1, X, zf, zt = FA - 1.76, FA - 4.84, 1.07, 1.12, 1.98
            for y in [Y0 - .12 - (Y0 - Y1 - .24) * i / 6 for i in range(7)]: box('board', (-X + .02, y - .04, zf - .10), (X - .02, y + .04, zf), .008)
            for x in (-.41, .41): box('board', (x - .045, Y1 + .02, .82), (x + .045, Y0 - .02, zf - .09), .008)
            for i in range(12): x = -X + (i + .5) * 2 * X / 12; box('wood', (x - X / 12 + .003, Y1 + .02, zf), (x + X / 12 - .003, Y0 - .02, zf + .035), .005)
            def side(f, L, n, posts):
                """борт із дощок: f(u вздовж, w назовні, z)"""
                h = (zt - zf) / n
                for i in range(n): z = zf + i * h; d = noise.noise(V((i * 3.7, L, f(0, 0, 0).x))) * .004; a_, b_ = f(0, -.016 + d, z + .001), f(L, .016 + d, z + h - .001); box('board', a_, b_, .005)
                for u in posts: box('board', f(u - .035, .012, zf - .06), f(u + .035, .042, zt - .01), .006); [tube('chassis', [f(u, .040, zf + h * (i + .5)), f(u, .050, zf + h * (i + .5))], .011, 6) for i in range(n)]
            L = Y0 - Y1; pp = [.10 + (L - .20) * i / 5 for i in range(6)]
            for s in (-1, 1):
                side(lambda u, w, z, s=s: V((s * (X + w), Y1 + u, z)), L, 7, pp); box('board', (s * (X + .04), Y1 + .5, 1.70), (s * (X + .075), Y0 - .45, 1.75), .008); tube('chassis', [(s * (X + .024), Y0 - .05, zf + .1), (s * (X + .024), Y0 - .05, zt - .12), (s * (X + .02), Y0 + .01, zt - .10)], .011, 8); tube('chassis', [(s * (X + .024), Y1 + .05, zf + .1), (s * (X + .024), Y1 + .05, zt - .12), (s * (X + .02), Y1 - .01, zt - .10)], .011, 8)
                for u in pp: tube('chassis', [(s * (X + .035), Y1 + u - .05, zf - .03), (s * (X + .035), Y1 + u + .05, zf - .03)], .016, 8)
            for y, d in ((Y1, -1), (Y0, 1)): side(lambda u, w, z, y=y, d=d: V((-X + .02 + u, y + d * w, z)), 2 * X - .04, 7, (.18, .74, 1.36, 1.92))
            lathe('steel', (X + .045, Y0 - .22, 1.22), (1, 0, 0), [(.045, 0), (.045, .006), (.001, .010)], 18); box('chassis', (.50, FA - 2.95, .60), (.98, FA - 2.05, .98), .05, 3); lathe('rubber', (-.66, FA - 2.45, .92), (0, 0, 1), [(.25, -.07), (.36, -.10), (.43, -.085), (.45, 0), (.43, .085), (.36, .10), (.25, .07), (.25, -.07)], 36); lathe('rim', (-.66, FA - 2.45, .92), (0, 0, -1), [(.001, .02), (.15, .02), (.25, .06)][::-1], 24, True)
        elif hi:
            kung2m.build(dict(V=V, FA=FA, acc=acc, box=box, tube=tube, lathe=lathe, prism=prism, obox=obox, loft=loft, ring=ring, pane=pane, cut=cut, solid=solid, plug=plug, aside=aside, rounded=rounded))
    # ================================================================ ЗІС-5
    if kind == 'zis5':
        W = .105
        for s in (-1, 1): wheel((s * TF, FA, R), s, W, .28, 6); wheel((s * .955, RA, R), s, W, .28, 6, True); wheel((s * .715, RA, R), s, W, .28)
        chassis(.38, .68, .84, -2.95, FA + .55, W, TR)
        # ЗіС-5В за фото: радіатор плоский, крила пласкі й відкриті спереду, замість бампера - роги рами з поперечиною
        def shell_(y, w, z1, zc, r=.13):
            """переріз облицювання: прямі боки, круглі кути й пологий верх"""
            A = [(w, .74), (w, 1.0), (w, zc - r)] + [(w - r + r * math.cos(q), zc - r + r * math.sin(q)) for q in (PI / 2 * i / 8 for i in range(1, 8))]; T = [((w - r) * (1 - i / 5), zc + (z1 - zc) * (1 - (1 - i / 5) ** 2)) for i in range(6)]; H_ = A + T; return [V((x, y, z)) for x, z in H_ + [(-x, z) for x, z in H_[-2::-1]]]
        back = aside('body'); loft('body', [shell_(FA + y, w, z1, zc) for y, w, z1, zc in ((.290, .322, 1.508, 1.468), (.280, .334, 1.520, 1.480), (.145, .340, 1.525, 1.485), (.135, .330, 1.515, 1.475))]); GR = [(-.228, .865), (.228, .865), (.236, 1.375), (-.236, 1.375)]; cut('body', [plug(GR, .022, 'y', FA + .245, FA + .40), plug([(-.028, .772), (.028, .772), (.028, .828), (-.028, .828)], .028, 'y', FA + .25, FA + .4)]); back()
        O = [V((x, FA + .291, z)) for x, z in rounded(GR, .022, 5)]; tube('body', O + O[:1], .007, 6); box('dark', (-.24, FA + .2455, .76), (.24, FA + .2475, 1.39), .0005, 1); lathe('chassis', (0, FA + .215, 1.522), (0, 0, 1), [(.040, 0), (.040, .022), (.050, .026), (.050, .044), (.02, .050)], 16)
        for i in range(27): x = (i - 13) * .0172; tube('chassis', [(x, FA + .262, .868), (x * 1.03, FA + .262, 1.372)], .0042, 5)      # соти радіатора - вертикальні трубки
        for i in range(17): z = .885 + i * .0295; tube('chassis', [(-.232, FA + .257, z), (.232, FA + .257, z)], .003, 4)
        HD = ((.135, .312, 1.495, 1.452, .14), (-.20, .355, 1.505, 1.460, .15), (-.56, .405, 1.515, 1.468, .16)); loft('body', [shell_(FA + y, w, z1, zc, r_) for y, w, z1, zc, r_ in HD]); hx = lambda y: .312 + .093 * (FA + .135 - y) / .695
        loft('body', [shell_(FA + y, w, z1, zc, r_) for y, w, z1, zc, r_ in ((-.56, .410, 1.520, 1.473, .16), (-.60, .430, 1.525, 1.475, .16), (-.68, .54, 1.535, 1.48, .17), (-.75, .66, 1.545, 1.485, .16), (-.80, .705, 1.550, 1.49, .15))])      # перехід до кабіни
        for s in (-1, 1):
            louvers(s, hx, [FA - .10 - .046 * i for i in range(9)], 1.00, 1.25); e = [V((s * (hx(FA + q) + .004), FA + q, 1.340)) for q in (.125, -.1, -.33, -.555)]; tube('body', e, .009, 8); tube('body', [(s * (hx(FA + q) + .001), FA + q, .985 if 0 else .80) for q in (.12, -.55)], .006, 6)
            for q in (.03, -.45): c = V((s * (hx(FA + q) + .010), FA + q, 1.31)); lathe('chassis', c, (s, 0, 0), [(.014, -.012), (.014, .006), (.001, .012)], 12); tube('chassis', [c, c - V((0, 0, .055))], .006, 6)
        H = [(.395, 1.068), (.390, 1.080), (-.255, 1.085), (-.72, .572), (-2.03, .572)]; fender(H, [(a, b - .018) for a, b in H], .30, .93, .008, 70, True)
        for s in (-1, 1):
            box('body', (s * .905, FA - .25, 1.035), (s * .930, FA + .395, 1.075), .006); box('body', (s * .34, FA + .378, 1.035), (s * .925, FA + .398, 1.075), .006)      # відгин крила
            put('body', [(s * .335, FA + .13, .80), (s * .335, FA + .13, 1.075), (s * .50, FA + .13, 1.075), (s * .405, FA - .55, .80), (s * .405, FA - .55, .80 + .02), (s * .405, FA - .24, 1.075), (s * .5, FA - .24, 1.075)], [(0, 3, 5, 1), (1, 5, 6, 2), (0, 1, 2), (0, 2, 6, 3), (3, 6, 5)])      # фартух між крилом і капотом
            lamp((s * .435, FA + .405, 1.180), .098, depth=.16); tube('chassis', [(s * .435, FA + .335, 1.09), (s * .435, FA + .335, 1.16)], .015, 8)
            box('body', (s * .43, FA - 2.0, .585), (s * .455, FA - .70, .84), .004)
            # ріг рами й буксирний гак
            loft('chassis', [[V((s * (.385 + dx), FA + y, z + dz)) for dx, dz in ((-.026, -h_), (.026, -h_), (.026, h_), (-.026, h_))] for y, z, h_ in ((-.10, .755, .075), (.20, .745, .068), (.40, .700, .056), (.52, .645, .046), (.585, .600, .040), (.600, .585, .030))]); lathe('chassis', (s * .385, FA + .565, .615), (1, 0, 0), [(.030, -.045), (.038, -.040), (.038, .040), (.030, .045)], 16)
            tube('chassis', [(s * .335, FA + .50, .70), (s * .335, FA + .62, .69), (s * .335, FA + .690, .725), (s * .335, FA + .680, .785), (s * .335, FA + .640, .795)], .015, 8)
            box('chassis', (s * .40, FA - 1.9, .60), (s * .60, FA - .65, .82), .01); box('red', (s * .54, -2.985, .86), (s * .66, -2.95, .94), .01); box('chassis', (s * .40, -2.96, .84), (s * .68, -2.93, .95), .006)
        tube('chassis', [(-.385, FA + .505, .650), (.385, FA + .505, .650)], .024, 12); tube('chassis', [(-.435, FA + .335, 1.09), (-.3, FA + .315, 1.085), (.3, FA + .315, 1.085), (.435, FA + .335, 1.09)], .010, 8)
        # кабіна обшита вертикальною вагонкою: двері, глухий простінок за ними, плаский дах із пологим верхом
        cy0, cy1, X = FA - .79, FA - 1.86, .745; back = aside('body'); prism('body', [(cy0, .88), (cy0, 1.56), (cy0 - .035, 2.12), (cy1, 2.12), (cy1, .88)], -X, X, .010)
        DW = [(cy0 - .115, 1.605), (cy0 - .665, 1.605), (cy0 - .665, 2.045), (cy0 - .115, 2.045)]; FW = [[(.245, 1.625), (.680, 1.625), (.680, 2.055), (.245, 2.055)], [(-.680, 1.625), (.185, 1.625), (.185, 2.055), (-.680, 2.055)]]; RW = [(-.26, 1.62), (.26, 1.62), (.26, 1.86), (-.26, 1.86)]
        for s in (-1, 1): pane('glass', 'body', DW, (s, 0, 0), -.016, .012)
        for q in FW: pane('glass', 'body', q, (0, 1, 0), -.016, .012)
        pane('glass', 'body', RW, (0, -1, 0), -.012, .012)
        cut('body', [plug(q, .012, 'y', cy0 - .2, cy0 + .1, 3) for q in FW] + [plug(RW, .012, 'y', cy1 - .1, cy1 + .2, 3)] + [plug(DW, .012, 'x', s * .5, s * .9, 3) for s in (-1, 1)] + [solid([[V((x, y - (z - 1.56) * .062 * (y > cy1 + .5 and z > 1.56), z)) for x, z in ((-X + .035, zz), (X - .035, zz))] for zz in ()] or [[V((-X + .035, cy1 + .035, z)), V((X - .035, cy1 + .035, z)), V((X - .035, y, z)), V((-X + .035, y, z))] for z, y in ((.92, cy0 - .035), (1.56, cy0 - .035), (2.09, cy0 - .068))])]); back()
        tube('body', [(-.680, cy0 - .010, 1.835), (.185, cy0 - .010, 1.835)], .012, 6)      # нижній край відкидної шибки
        S = []
        for y, d in ((cy1 - .035, .012), (cy1 - .030, 0), (cy0 + .035, 0), (cy0 + .040, .012)): O = [((X + .030 - d) * (q / 8 - 1), 2.135 - d * .5 + .045 * (1 - (q / 8 - 1) ** 2)) for q in range(17)]; S.append([V((x, y, z)) for x, z in O] + [V((x, y, 2.100 + d * .5)) for x, z in O[::-1]])
        loft('body', S); obox('body', (0, cy0 + .055, 2.075), (1, 0, 0), (0, 1, -.42), (0, .42, 1), (.735, .060, .005), .002, 1)      # козирок
        for s in (-1, 1):
            x = s * (X + .002)
            for z, h_ in ((.915, .030), (1.560, .030), (2.075, .026)): box('body', (s * (X - .01), cy0 - .735, z - h_), (s * (X + .012), cy0 - .045, z + h_), .004)
            for y, h_ in ((cy0 - .080, .034), (cy0 - .700, .034)): box('body', (s * (X - .01), y - h_, .885), (s * (X + .013), y + h_, 2.10), .004)
            for z in (1.02, 1.52, 1.98): tube('body', [(s * (X + .014), cy0 - .035, z - .055), (s * (X + .014), cy0 - .035, z + .055)], .010, 8); box('body', (s * (X + .010), cy0 - .13, z - .018), (s * (X + .017), cy0 - .035, z + .018), .003)
            tube('steel', [(s * X, cy0 - .690, 1.47), (s * (X + .055), cy0 - .690, 1.47), (s * (X + .058), cy0 - .640, 1.485), (s * (X + .055), cy0 - .580, 1.495)], .009, 8); lathe('steel', (s * (X + .012), cy0 - .690, 1.47), (s, 0, 0), [(.022, 0), (.020, .008), (.010, .012)], 14); box('body', (s * (X - .02), cy1 - .004, .885), (s * (X + .006), cy1 + .030, 2.10), .004)
        mirror(-1, (-X, cy0 - .05, 1.62), (-(X + .22), cy0 + .10, 1.76), .080)
        wiper((-.25, cy0 - .012, 2.045), (-.23, cy0 + .018, 1.95), (-.25, cy0 + .010, 1.99), (-.17, cy0 + .008, 1.86))
        box('seat', (-.66, cy1 + .06, 1.02), (.66, cy1 + .50, 1.18), .04, 3); obox('seat', (0, cy1 + .085, 1.42), (1, 0, 0), (0, 1, .10), (0, -.10, 1), (.66, .045, .24), .04, 3); box('wood', (-.66, cy1 + .06, .92), (.66, cy1 + .46, 1.03), .006)
        helm((-.34, cy0 - .36, 1.56), .62, .215); box('body', (-.70, cy0 - .10, 1.36), (.70, cy0 - .036, 1.55), .010); lathe('dark', (-.05, cy0 - .10, 1.46), (0, -1, 0), [(.06, -.01), (.06, .008), (.001, .012)], 20); lathe('dark', (.12, cy0 - .10, 1.46), (0, -1, 0), [(.04, -.01), (.04, .008), (.001, .012)], 20); tube('dark', [(.02, cy0 - .10, .92), (.02, cy0 - .32, 1.28)], .011, 8); lathe('dark', (.02, cy0 - .325, 1.29), (0, -.4, 1), [(.001, -.022), (.022, 0), (.001, .022)], 14)
        Y0, Y1, X, zf, zt = FA - 1.92, FA - 5.02, 1.04, 1.16, 1.76
        for x in (-.41, .41): box('wood', (x - .05, Y1 + .02, .84), (x + .05, Y0 - .02, zf - .09), .008)
        for i in range(7): y = Y0 - .12 - (Y0 - Y1 - .24) * i / 6; box('board', (-X + .02, y - .045, zf - .10), (X - .02, y + .045, zf), .008)
        for i in range(12): x = -X + (i + .5) * 2 * X / 12; box('wood', (x - X / 12 + .003, Y1 + .02, zf), (x + X / 12 - .003, Y0 - .02, zf + .035), .005)
        for i in range(3):
            z0, z1 = zf + i * .2 + .001, zf + i * .2 + .199
            for s in (-1, 1): box('board', (s * (X - .018), Y1, z0), (s * (X + .018), Y0, z1), .005)
            for y in (Y0, Y1): box('board', (-X + .02, y - .018, z0), (X - .02, y + .018, z1), .005)
        for s in (-1, 1):
            for i in range(5): y = Y0 - .1 - (Y0 - Y1 - .2) * i / 4; box('chassis', (s * (X + .014), y - .025, zf - .08), (s * (X + .028), y + .025, zt - .02), .004); tube('chassis', [(s * (X + .03), y - .05, zf - .03), (s * (X + .03), y + .05, zf - .03)], .015, 8)
            for y, d in ((Y0, 1), (Y1, -1)): box('chassis', (s * (X - .06), y - .024, zt - .16), (s * (X + .028), y + .024, zt - .08), .006); [box('chassis', (s * x - .025, y + d * .014, zf - .08), (s * x + .025, y + d * .028, zt - .02), .004) for x in (.35, .85)]
        box('chassis', (.50, FA - 2.95, .60), (.95, FA - 2.10, .98), .05, 3)
    # ================================================================ враки: ГАЗ-69 без тента, крил і коліс
    if kind == 'wgaz69':
        for s in (-1, 1): hub((s * TF, FA, R), s); hub((s * TR, RA, R), s)
        chassis(.30, .46, .56, -1.86, FA + .55, .095, TR)
        st = ((.545, .335, .98, 1.055), (.535, .350, .99, 1.075), (.48, .357, 1.0, 1.095), (.20, .40, 1.04, 1.145), (-.20, .47, 1.08, 1.195), (-.64, .56, 1.12, 1.235)); hx = lambda y: float(.357 + (.56 - .357) * min(1, max(0, (FA + .48 - y) / 1.12)))
        loft('body', [ring(FA + y, w, .60, zs, z1, .42, .9) for y, w, zs, z1 in st]); cut('body', [cyl(.29, .9, FA - .03, .46, .40), cyl(-.9, -.29, FA - .03, .46, .40)])
        prism('dark', rounded([(-.300, .655), (.300, .655), (.300, 1.015), (-.300, 1.015)], .03), FA + .53, FA + .549, .002, 'y')
        for i in range(10): x = (i - 4.5) * .0655; box('body', (x - .0165, FA + .53, .645), (x + .0165, FA + .568, 1.025), .009)
        for z in (.640, 1.028): box('body', (-.325, FA + .53, z - .012), (.325, FA + .562, z + .012), .008)
        for s in (-1, 1):
            louvers(s, hx, [FA + .18 - .078 * i for i in range(10)], 1.0, 1.065); tube('body', [(s * (hx(FA + q) + .004), FA + q, 1.085 + .02 * (.48 - q)) for q in (.46, .1, -.3, -.6)], .008, 6)
            tube('body', [(s * (hx(FA - .03 + .40 * math.cos(q)) + .004), FA - .03 + .40 * math.cos(q), .46 + .40 * math.sin(q)) for q in (.36 + (PI - .72) * i / 18 for i in range(19))], .014, 8)      # відбортовка надколісної ніші
            tube('chassis', [(s * .345, FA + .30, 1.02), (s * .375, FA + .30, 1.05), (s * .385, FA + .33, 1.10)], .010, 6); tube('chassis', [(s * .20, FA + .02, 1.175), (s * .20, FA + .02, 1.205), (s * .10, FA + .02, 1.215), (s * .10, FA + .02, 1.18)], .008, 6)
        prism('chassis', rounded([(-.80, .47), (.80, .47), (.80, .57), (-.80, .57)], .02), FA + .60, FA + .66, .008, 'y'); box('chassis', (-.70, FA + .42, .50), (.70, FA + .60, .53), .006); tube('chassis', [(-.62, FA + .30, .34), (.62, FA + .30, .33)], .020, 8)
        a = [PI * i / 14 for i in range(15)]; arch = [(RA + .44 * math.cos(q), .44 + .40 * math.sin(q)) for q in a]
        for s in (-1, 1):
            prism('body', Y((-.60, .50), (-.60, 1.16)) + [(RA - .84, 1.16), (RA - .84, .50), (RA - .44, .47)] + arch[::-1][1:-1] + [(RA + .44, .47)], s * .755, s * .79, .010); tube('body', [(s * .772, FA - .80, 1.165), (s * .772, RA - .83, 1.165)], .020, 8)
            prism('body', [(RA - .46, .47)] + [(RA + .46 * math.cos(q), .47 + .40 * math.sin(q)) for q in a[::-1]] + [(RA + .46, .47)], s * .48, s * .76, .010)      # ніші задніх коліс у кузові
            tube('steel', [(s * .795, FA - 1.38, 1.02), (s * .83, FA - 1.38, 1.02), (s * .83, FA - 1.26, 1.015)], .009, 8); [tube('body', [(s * .797, FA - .80, z - .05), (s * .797, FA - .80, z + .05)], .013, 8) for z in (.72, 1.02)]; box('chassis', (s * .60, FA - 1.62, .43), (s * .82, FA - .72, .455), .008)
        fender.y = RA; fender([(.55, .46), (.53, .66), (.44, .84), (.25, .955), (0, .985), (-.25, .955), (-.46, .84), (-.60, .66), (-.66, .48)], [(.45, .46), (.435, .60), (.36, .74), (.20, .835), (0, .86), (-.20, .835), (-.36, .74), (-.44, .60), (-.46, .47)], .77, .875, .045); fender.y = FA
        box('body', (-.77, RA - .84, .50), (.77, RA - .81, 1.15), .010); box('body', (-.77, RA - .84, .50), (.77, FA - .60, .53), .004); box('body', (-.77, FA - .64, .50), (.77, FA - .60, 1.16), .008)
        box('seat', (-.62, FA - 1.72, .53), (.62, FA - 1.30, .60), .02); [tube('chassis', [(x, FA - 1.72, .58), (x, FA - 1.80, 1.12), (x + .40, FA - 1.80, 1.12), (x + .40, FA - 1.72, .58)], .013, 8) for x in (-.62, .20)]      # каркаси сидінь
        loft('body', [ring(FA + y, w, 1.0, zs, z1, .30, .7) for y, w, zs, z1 in ((-.56, .60, 1.13, 1.20), (-.60, .775, 1.15, 1.235), (-.79, .785, 1.19, 1.275), (-.82, .78, 1.19, 1.27))])
        n = V((0, .97, .24)); up = V((0, -.24, .97)); C = V((0, FA - .845, 1.50))
        for x0, x1, z0, z1 in ((-.715, .715, -.27, -.205), (-.715, .715, .205, .255), (-.715, -.655, -.25, .25), (.655, .715, -.25, .25), (-.022, .022, -.25, .25)): obox('body', C + V(((x0 + x1) / 2, 0, 0)) + up * ((z0 + z1) / 2), (1, 0, 0), n, up, ((x1 - x0) / 2, .015, (z1 - z0) / 2), .008)
        for s in (-1, 1): put('glass', [C + V((s * x, 0, 0)) + up * z for x, z in ((.02, -.21), (.66, -.21), (.66, .21), (.02, .21))], [(0, 1, 2, 3)], face=(0, 1, 0)); wiper(C + V((s * .30, 0, 0)) + n * .02 + up * .225, C + V((s * .24, 0, 0)) + n * .035 + up * .06, C + V((s * .31, 0, 0)) + n * .032 + up * .13, C + V((s * .17, 0, 0)) + n * .032 + up * -.02)
        hub_ = V((-.36, FA - 1.02, 1.17)); ax = V((0, -.80, .60)); u, w_ = V((1, 0, 0)), ax.cross(V((1, 0, 0))); tube('dark', [hub_ + (u * math.cos(q) + w_ * math.sin(q)) * .20 for q in (2 * PI * i / 24 for i in range(25))], .012, 6); tube('dark', [hub_ - u * .2, hub_ + u * .2], .009, 6); tube('dark', [hub_, hub_ - ax * .45], .018, 8)
    # ================================================================ РАФ-2203 без коліс
    if kind == 'raf':
        lin = lambda q, a, b: next((c + (d - c) * (q - e) / (f - e) for e, f, c, d in zip(a, a[1:], b, b[1:]) if e <= q <= f), b[-1] if q > a[-1] else b[0])
        def sec(z, d=0, g_=0):
            w = lin(z, (.32, .45, .85, 1.12, 1.80), (.93, .985, 1.0, .975, .845)) - d; yf = lin(z, (.32, .45, .75, 1.05, 1.13, 1.80), (2.34, 2.42, 2.45, 2.36, 2.29, 1.70)) - d * 1.3; yr = lin(z, (.32, .50, 1.05, 1.80), (-2.46, -2.52, -2.53, -2.40)) + d; rf, rb = .22, .16; P = []
            bow = lambda x: -.10 * (x / w) ** 2
            for x in (-1, -.66, -.33, 0, .33, .66, 1): x *= w - rf; P.append((x, yf + bow(x)))
            e = yf + bow(w - rf)
            for g in (PI / 2 * i / 7 for i in range(1, 8)): P.append((w - rf + rf * math.sin(g), e - rf + rf * math.cos(g)))
            for g in (PI / 2 * i / 7 for i in range(8)): P.append((w - rb + rb * math.cos(g), yr + rb - rb * math.sin(g)))
            for g in (PI / 2 * i / 7 for i in range(8)): P.append((-w + rb - rb * math.sin(g), yr + rb - rb * math.cos(g)))
            for g in (PI / 2 * i / 7 for i in range(7)): P.append((-w + rf - rf * math.cos(g), e - rf + rf * math.sin(g)))
            return [V((x, y, z + g_)) for x, y in P]
        S = [sec(z) for z in (.32, .36, .45, .60, .75, .85, .95, 1.05, 1.09, 1.13, 1.25, 1.40, 1.55, 1.70, 1.80)] + [sec(1.80, .30 * (1 - math.cos(g)) ** 1.15, .17 * math.sin(g)) for g in (PI / 2 * i / 8 for i in range(1, 9))]
        loft('body', S); cut('body', [cyl(x0, x1, y, .40, .40) for y in (FA, RA) for x0, x1 in ((.62, 1.2), (-1.2, -.62))])
        # порожній кузов: порожнина за обводом, над арками; вибиті лобове й бокові вікна кабіни - справжні отвори, середня бокова шибка ціла
        WS_ = [(-.72 + .12 * i, 1.17) for i in range(13)] + [(.67, 1.45)] + [(.62 - .124 * i, 1.73) for i in range(11)] + [(-.67, 1.45)]; SW_ = [(.80, 1.20), (1.92, 1.20), (1.52, 1.66), (.80, 1.68)]; MW_ = [(-.36, 1.20), (.50, 1.20), (.50, 1.68), (-.36, 1.68)]
        acc['body'].faces.ensure_lookup_table(); acc['body'].normal_update(); T0 = BVHTree.FromBMesh(acc['body']); [tube('rubber', O + O[:1], .013, 8) for O in ([T0.ray_cast(V((x, 6, z)), V((0, -1, 0)))[0] + V((0, .003, 0)) for x, z in rounded(WS_, .09)], *[[T0.ray_cast(V((s * 6, y, z)), V((-s, 0, 0)))[0] + V((s * .003, 0, 0)) for y, z in rounded(q, .05)] for s in (-1, 1) for q in (SW_, MW_)])]
        for s in (-1, 1): pane('glass', 'body', MW_, (s, 0, 0), -.012, .05)
        cut('body', [solid([sec(z, .035) for z in (.86, .95, 1.05, 1.09, 1.13, 1.25, 1.40, 1.55, 1.70, 1.80)] + [sec(1.80, .035 + .30 * (1 - math.cos(g)) ** 1.15, .14 * math.sin(g)) for g in (PI / 2 * i / 8 for i in range(1, 9))]), cube((-.58, -2.30, .50), (.58, 1.70, .90)), plug(WS_, .09, 'y', 1.45, 2.8)] + [plug(q, .05, 'x', s * .60, s * 1.3) for s in (-1, 1) for q in (SW_, MW_)])
        box('body', (-.30, .62, .50), (.30, 1.62, .96), .04, 3); tube('chassis', [(-.50, 1.98, .90), (-.50, 1.62, 1.24)], .02, 8); q = V((-.50, 1.62, 1.24)); a_ = V((0, -.36, .34)).normalized(); e_ = a_.cross(V((1, 0, 0))); tube('rubber', [q + (V((1, 0, 0)) * math.cos(PI * i / 14) + e_ * math.sin(PI * i / 14)) * .20 for i in range(29)], .013, 8); [tube('rubber', [q, q + (V((1, 0, 0)) * math.cos(t) + e_ * math.sin(t)) * .20], .010, 6) for t in (.5, PI - .5, -PI / 2)]
        for x in (-.55, .55): box('seat', (x - .22, .92, .88), (x + .22, 1.38, 1.02), .04, 3); obox('seat', (x, .90, 1.24), (1, 0, 0), (0, 1, .16), (0, -.16, 1), (.22, .05, .24), .04, 3)
        box('chassis', (-.84, 1.92, .98), (.84, 2.14, 1.12), .03, 3)      # торпедо
        for s in (-1, 1):
            hub((s * TF, FA, R), s); hub((s * TR, RA, R), s); lx = lambda y, z: s * (lin(z, (.32, .45, .85, 1.12, 1.80), (.93, .985, 1.0, .975, .845)) + .002)
            for y in (FA, RA): tube('body', [(lx(0, z), yy, z) for yy, z in ((y + .40 * math.cos(q), .40 + .40 * math.sin(q)) for q in (-.12 + (PI + .24) * i / 22 for i in range(23)))], .013, 8)
            for y0, y1, m in ((-2.18, -1.36, 'box'), (-1.33, -.52, 'box')): pane(m, 'body', [(y0, 1.20), (y1, 1.20), (y1, 1.68), (y0, 1.68)], (s, 0, 0), .004, .05, 'rubber', .013)
            tube('chassis', [(s * .955, 1.22, 1.22), (s * .915, 1.32, 1.64)], .010, 6)
            tube('body', [(lx(0, 1.10), y, 1.10) for y in (-2.30, -1, 0, 1, 2.0)], .009, 6); tube('body', [(s * .845, y, 1.815) for y in (-2.22, -1, 0, 1, 1.50)], .014, 8)      # підвіконна зиґівка й ринва
            for y, z in ((.66, 1.02), (-.44, 1.02)): tube('steel', [(lx(0, z), y - .07, z), (lx(0, z) + s * .03, y - .06, z), (lx(0, z) + s * .03, y + .06, z), (lx(0, z), y + .07, z)], .009, 8)
            lathe('chassis', (s * .68, 2.425, .80), (0, 1, 0), [(.13, -.06), (.135, .0), (.125, .035), (.11, .035), (.10, -.01)], 28); lathe('dark', (s * .68, 2.425, .80), (0, 1, 0), [(.108, .01), (.108, .02), (.001, .02)], 28)      # порожні гнізда фар
            box('orange', (s * .86, 2.24, .60), (s * .96, 2.31, .66), .01); box('red', (s * .82, -2.54, .78), (s * .93, -2.48, .98), .012); mirror(s, (s * .95, 1.86, 1.22), (s * 1.13, 1.98, 1.34), .08)
        [pane('box', 'body', [(a, 1.20), (b, 1.20), (b, 1.66), (a, 1.66)], (0, -1, 0), .004, .05, 'rubber', .013) for a, b in ((-.66, -.05), (.05, .66))]
        for z in (.70, .76, .82, .88): box('dark', (-.48, 2.36, z), (.48, 2.455 - .02, z + .025), .004)
        S = []
        for z, d in ((.42, .0), (.44, .05), (.54, .05), (.56, 0)): q = sec(.5); S.append([V((p.x * 1.0, p.y + d, z)) for p in q[:7]])
        put('chassis', [p for r_ in S for p in r_], [[i * 7 + j, i * 7 + j + 1, (i + 1) * 7 + j + 1, (i + 1) * 7 + j] for i in range(3) for j in range(6)] + [[j, 21 + j, 22 + j, j + 1] for j in range(6)] + [[0, 7, 14, 21], [6, 13, 20, 27]]); box('chassis', (-.88, -2.60, .40), (.88, -2.53, .52), .015)
        for yc in (FA, RA): tube('chassis', [(-.60, yc, R), (.60, yc, R)], .045, 12); [box('chassis', (s * .42, yc - .5, .27), (s * .50, yc + .5, .34), .01) for s in (-1, 1)]
        lathe('chassis', (.05, RA, R), (0, 1, 0), [(.04, -.18), (.12, -.13), (.14, 0), (.12, .11), (.04, .15)], 20); tube('chassis', [(0, FA - .3, .36), (.05, RA + .15, .34)], .028, 10)
    # ================================================================ ЛуАЗ-967: відкритий корпус без коліс
    if kind == 'luaz':
        prism('body', [(-1.78, .90), (-1.84, .62), (-1.60, .32), (1.22, .32), (1.76, .58), (1.86, .80), (1.80, .90)], -.80, .80, .018, seg=3)
        cut('body', [cyl(x0, x1, y, .34, .36) for y in (FA, RA) for x0, x1 in ((.50, 1.), (-1., -.50))] + [cube((-.72, -1.70, .80), (.72, .66, 1.2)), cube((-.48, -1.62, .40), (.48, .58, 1.2))])
        for s in (-1, 1):
            hub((s * TF, FA, R), s, .13); hub((s * TR, RA, R), s, .13); tube('chassis', [(s * .10, FA, R), (s * .60, FA, R)], .035, 10); tube('chassis', [(s * .10, RA, R), (s * .60, RA, R)], .035, 10)
            tube('body', [(s * .80, y, .895) for y in (-1.76, -.6, .6, 1.76)], .017, 8); [tube('body', [(s * .803, y + .36 * math.cos(q), .34 + .36 * math.sin(q)) for q in (PI * i / 18 for i in range(19))], .010, 8) for y in (FA, RA)]
            for y in (-.42, .0, .42): box('body', (s * .79, y - .012, .36), (s * .812, y + .012, .86), .004)
            box('body', (s * .79, -.50, .66), (s * .814, .50, .685), .005); tube('steel', [(s * .81, -1.62, .74), (s * .85, -1.62, .74), (s * .85, -1.50, .74)], .010, 8); lathe('chassis', (s * .58, 1.83, .72), (0, 1, 0), [(.085, -.05), (.09, .0), (.075, .03), (.001, .032)], 24)
            tube('chassis', [(s * .30, 1.72, .56), (s * .30, 1.98, .56), (s * .30, 2.02, .70), (s * .30, 1.84, .80)], .018, 8)
        lathe('chassis', (0, 1.95, .62), (1, 0, 0), [(.04, -.32), (.10, -.31), (.10, -.27), (.055, -.26), (.055, .26), (.10, .27), (.10, .31), (.04, .32)], 20)      # лебідка
        box('body', (-.62, 1.02, .88), (.30, 1.70, 1.04), .020, 3); [obox('dark', (-.16, 1.10 + .075 * i, 1.045), (1, 0, 0), (0, .9, .4), (0, -.4, .9), (.40, .022, .003), .001, 1) for i in range(8)]      # короб із жалюзі
        tube('chassis', [(.42, 1.60, .90), (.46, 1.2, .97), (.40, .80, .93), (.52, .5, .94)], .022, 8); obox('chassis', (.08, .78, .95), (1, .2, 0), (-.2, 1, 0), (0, 0, 1), (.22, .10, .05), .012)
        for x in (-.30, .30): box('seat', (x - .17, -.55, .40), (x + .17, -.10, .50), .03, 3)
        obox('chassis', (0, -1.05, .47), (1, 0, 0), (0, 1, 0), (0, 0, 1), (.30, .34, .07), .02); tube('dark', [V((0, .28, .86)) + V((math.cos(q), -.5 * math.sin(q), .86 * math.sin(q))) * .19 for q in (2 * PI * i / 24 for i in range(25))], .012, 6); tube('dark', [(0, .28, .86), (0, .52, .60)], .016, 8); tube('dark', [(-.19, .28, .86), (.19, .28, .86)], .009, 6)
    if kind in SINK:
        for bm in acc.values(): bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, -SINK[kind]))
    lin_ = lambda c: tuple(((v / 255 + .055) / 1.055) ** 2.4 if v > 10 else v / 255 / 12.92 for v in c) + (1,); tot = 0
    for k, bm in acc.items():
        if not bm.faces: continue
        me = bpy.data.meshes.new(k); bm.to_mesh(me); m = bpy.data.materials.new(k); m.use_nodes = True; p = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); p.inputs['Base Color'].default_value = lin_(MAT[k][0]); p.inputs['Roughness'].default_value = MAT[k][1]; me.materials.append(m)
        o = bpy.data.objects.new(k, me); bpy.context.scene.collection.objects.link(o); bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.shade_smooth_by_angle(angle=math.radians(38)); n = sum(len(f.vertices) - 2 for f in me.polygons); tot += n; print('MESH', k, n)
    P = [v.co for bm in acc.values() for v in bm.verts]; print('MESH разом', tot, 'межі', [(round(min(p[i] for p in P), 2), round(max(p[i] for p in P), 2)) for i in range(3)])
    out = os.path.abspath(os.path.join(work, kind)); os.makedirs(os.path.join(out, 'bake'), exist_ok=True); bpy.ops.export_scene.gltf(filepath=os.path.join(out, 'clean.glb'), export_format='GLB', export_apply=True); has = lambda k: bool(acc[k].faces); low = ['rubber', 'chassis', 'dark', 'steel', 'rope', 'wood', 'seat', 'rim']
    json.dump(dict(glb=os.path.join(out, 'clean.glb'), out=os.path.join(out, 'bake'), size=4096, turn=0, scale=1., drop=[], clean={}, cage=.004, ray=.012, keep=.02, far=3500, far_skin=.5, glass=[['glass', 60]] if has('glass') else [],
                   parts=[['skin', [k for k in acc if has(k) and k not in low + ['glass']], 24000, 1], ['trim', [k for k in low if has(k)], 20000, .7]]), open(os.path.join(out, 'cfg.json'), 'w'))
    json.dump([min(p[1] for p in P), max(p[1] for p in P)], open(os.path.join(out, 'y.json'), 'w'))


OLIVE, BLACK = (76, 80, 47), (31, 32, 32)
#           (об'єкт, кузов, диски, тент, фургон, борти)
OUT = dict(gaz69=[('gaz69_tent_green', OLIVE, BLACK, (32, 76, 66), None, None), ('gaz69_tent_khaki', (82, 80, 48), BLACK, (88, 86, 60), None, None), ('gaz69_tent_white', (72, 76, 48), BLACK, (196, 194, 184), None, None)],
           gaz67=[('gaz67_tent_sand', (112, 102, 66), (48, 48, 42), (198, 194, 180), None, None)], gaz51=[('gaz51_khaki', (66, 76, 48), BLACK, None, None, (24, 66, 52))],
           gaz63=[('gaz63_kung_khaki', (72, 78, 52), BLACK, (122, 114, 92), (72, 78, 52), (58, 58, 44))], zis5=[('zis5_khaki', (66, 70, 42), (56, 60, 38), None, None, (62, 66, 42))],
           wgaz69=[('wreck_gaz69_rust', (146, 86, 50), (92, 56, 40), None, None, None)], wgaz51=[('wreck_gaz51_cab_green', (62, 82, 52), (84, 54, 40), None, None, None)],
           raf=[('wreck_raf2203_white', (206, 208, 202), (92, 60, 44), None, (150, 182, 194), None)], luaz=[('wreck_luaz967_khaki', (70, 78, 62), (96, 62, 46), None, None, None)])
#            частка іржі, друга фарба (клаптями)
RUST = dict(wgaz69=(.75, (116, 128, 136)), wgaz51=(-.75, (34, 84, 74)), raf=(-.68, (178, 178, 168)), luaz=(-.80, (84, 90, 74)))


def paint(work):
    import numpy as np

    import sf_aircraft as A
    kind = os.path.basename(os.path.abspath(work)); MAT.update(kung2m.MAT if kind == 'gaz63' else {}); B = A.Baked(work); z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))); lo, hi = json.load(open(os.path.join(work, 'y.json'))); FA = SPEC[kind][0]; x, h, nx, ny, nz = B.x, B.z + SINK.get(kind, 0), B.nx, B.ny, B.nz; y = B.y + (lo + hi) / 2 - FA      # y від переднього моста
    names = [k for k in MAT if k != 'glass']; near = np.stack([np.abs(B.base - np.array(MAT[k][0], np.float32)).sum(2) for k in names], 2).argmin(2); M_ = {k: B.cover & (near == i) for i, k in enumerate(names)}; body = M_['body']; B.skin = body | M_['rim'] | M_['box'] | M_['board'] | M_['tarp']; B.d[:] = 1
    n3 = lambda s, seed: A.M.noise3(B.pos[B.cover].astype(np.float32), .004, s, seed)
    def full(v): o = np.zeros(h.shape, np.float32); o[B.cover] = v; return o
    big, mid, fine = full(n3((.6, .6, .5), 3)), full(n3((.16, .16, .12), 4)), full(n3((.035, .035, .03), 5)); side = np.abs(nx) > .6; rect = lambda u0, u1, v0, v1: np.abs(np.maximum(np.abs(y - (u0 + u1) / 2) - (u1 - u0) / 2, np.abs(h - (v0 + v1) / 2) - (v1 - v0) / 2)); U = .12 if kind == 'gaz63' else 0
    if kind == 'wgaz69': B.seam(body & side & (np.abs(x) > .74), rect(-1.44, -.78, .58, 1.14), .004, .9); B.seam(body & (ny < -.7) & (h > .6), np.abs(np.maximum(np.abs(x) - .58, np.abs(h - .84) - .24)), .004, .9)
    if kind == 'raf':
        k = body & side & (np.abs(x) > .8); B.seam(k & (y > -1.0), rect(-.62, .62, .40, 1.78), .005, 1.); B.seams(k & (h > .40) & (h < 1.78), y, (-.62,), .005, 1.); B.seam(k, rect(-1.80, -.72, .40, 1.76), .005, 1.); B.seam(body & (ny < -.7), np.abs(np.maximum(np.abs(x) - .74, np.abs(h - 1.10) - .64)), .005, 1.); B.seams(body & (ny < -.7) & (h > .46) & (h < 1.74), x, (0,), .005, 1.); B.seams(k, h, (.62,), .003, .5)
    if kind == 'luaz': B.rivets(body & side, h, (.40, .84), y, .09, .005, .5)
    if kind == 'gaz69': B.seam(body & side & (np.abs(x) > .74), rect(-1.44, -.78, .58, 1.14), .004, .9); B.seam(body & (ny < -.7) & (h > .6), np.abs(np.maximum(np.abs(x) - .58, np.abs(h - .88) - .24)), .004, .9); t_ = M_['tarp']; B.seams(t_ & side, y, (-.93, -1.47), .004, .8); B.seams(t_ & (nz > .5), y, (-1.30, -2.05, -2.80), .004, .5); B.seams(t_ & side, h, (1.16,), .003, .5)
    if kind in ('gaz51', 'gaz63', 'wgaz51'):
        k = body & side; B.seam(k & (np.abs(x) > .6), np.maximum(rect(-1.425, -.592, .755 + U, 1.95 + U), np.where(h > 1.50 + U, .02, 0)), .004, 1.); hd = body & (np.abs(x) < .67) & (y > -.60) & (y < .49)
        B.seams(hd & (np.abs(nx) > .3), h - .035 * np.clip(-y, -.5, .6), (1.312 + U,), .004, 1.); B.seams(hd & side & (y < .42) & (y > -.47), h, (1.075 + U,), .003, .8); B.seams(hd & (h > .75 + U), y, (-.47,), .004, 1.); B.seams(hd & side & (h < 1.31 + U), y, (.40,), .003, .8)
    if kind == 'gaz63':
        k = M_['box'] & (h > 1.20); w = k & side & (np.abs(x) > 1.05); B.seams(w & (y > -2.95), h, (2.03,), .003, .6); B.rivets(w, h, (1.285, 2.765), y, .08, .005, .5); B.seams(k & (np.abs(ny) > .7) & (np.abs(x) > .61), h, (2.02,), .003, .6)
        for c in (-1.91, -2.35, -2.95, -3.58, -4.20): B.rivets(w, y, (c - .008, c + .008), h, .08, .005, .5)
        B.rivets(k & (np.abs(ny) > .7), h, (2.775,), x, .08, .005, .5); B.rivets(k & (np.abs(ny) > .7), np.abs(x), (1.045,), h, .08, .005, .5); B.rivets(k & (nz > .2) & (h > 2.82), y, (-2.215, -2.185, -2.965, -2.935, -3.715, -3.685), x, .08, .005, .5)
    if kind == 'zis5':
        k = body & (h > .90) & (h < 2.09) & (y < -.795) & (y > -1.87); B.seams(k & side & (np.abs(x) > .738) & ((h < 1.53) | (y < -1.53)), y, [-.80 - .0565 * i for i in range(20)], .004, .9); B.seams(k & (ny < -.7) & (y < -1.84), x, [-.735 + .0565 * i for i in range(27)], .004, .9)
    A.save_nml(B, 'retro_' + kind, np.where(M_['tarp'], 22, np.where(M_['board'], 55, np.where(M_['rim'], 95, 135))), other=.3)
    dirt = np.clip(np.clip((.95 - h) / .75, 0, 1) * (.34 + .16 * mid) + np.clip(.04 * big + .035 * mid, 0, 1), 0, .6); drip = np.clip(full(n3((.03, .03, .55), 7)) - .7, 0, 1) * .13 * (np.abs(nz) < .5)
    fixed = dict(chassis=(33, 34, 34), rubber=(37, 36, 35), seat=(70, 46, 36), lamp=(200, 206, 208), steel=(150, 152, 152), orange=(206, 92, 20), red=(150, 18, 14), kwin=(24, 31, 36), dark=(12, 12, 11), rope=(150, 146, 128))
    if kind == 'gaz63': fixed.update(kung2m.PAINT)
    for name, main, rim, tarp, van, board in OUT[kind]:
        t = np.zeros(h.shape + (3,), np.float32)
        for k, c in fixed.items(): t[M_[k]] = c
        t[M_['lamp']] *= (1 - .10 * ((x[M_['lamp']] / .022) % 1 < .14))[:, None]; t[M_['kwin']] += (np.clip(h - 1.3, 0, 1)[..., None] * np.array((10, 15, 18), np.float32))[M_['kwin']]; t[body], t[M_['rim']], t[M_['tarp']], t[M_['box']], t[M_['board']] = main, rim, tarp or 0, van or 0, board or 0
        w = M_['wood']; g = 1 + .10 * np.sin(np.floor((x + 1.07) / .178) * 37.7) + .05 * fine + .06 * full(n3((.02, .9, .05), 8)); t[w] = (np.array((122, 104, 80), np.float32) * g[..., None])[w]
        f = 1 + .045 * big + .03 * mid + .018 * fine; p = B.skin; t[p] *= f[p][:, None]; q = M_['tarp']; t[q] *= (1 + .05 * mid + .05 * full(n3((.5, .05, .4), 9)))[q][:, None]; q = M_['board']; t[q] *= (1 + .07 * full(n3((.5, .5, .012), 10)) + .05 * mid)[q][:, None]; t[p] *= (1 - drip[p] - .5 * B.line[p])[:, None]
        if kind == 'gaz63':                                                                   # фарба, збита до жовтої ґрунтовки й старого шару, як на фото Р-405
            st_ = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1); q = M_['box'] & (h > 1.2); roof = np.clip(nz, 0, 1) * (h > 2.85); chip = st_(.75 * big + .55 * mid + .30 * fine + .35 * roof + .35 * B.line + .25 * np.exp(-((h - 1.26) / .05) ** 2), .98, 1.08) * q; t = t * (1 - chip[..., None] * .8) + np.array((138, 116, 64), np.float32) * (chip * .8)[..., None]
        if kind in RUST:
            k0, second = RUST[kind]; q = body | M_['rim']; st_ = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((v - a) / (b - a), 0, 1)); m2 = st_(full(n3((.45, .45, .35), 21)) + .5 * mid, .35, .60)[..., None]; t[q] = (t * (1 - m2) + np.array(second, np.float32) * f[..., None] * m2)[q]
            low_ = np.clip((.75 - h) / .5, 0, 1); v = .55 * big + .55 * mid + .35 * fine + .9 * low_ + 1.1 * B.line + .8 * np.clip(full(n3((.05, .05, .7), 23)), 0, 1) * (np.abs(nz) < .6) + k0; a = st_(v, -.05, .28)[..., None]; g = np.clip(.62 + .34 * full(n3((.09, .09, .08), 22)) + .16 * fine, 0, 1)[..., None]
            ru = np.array((84, 46, 30), np.float32) * (1 - g) + np.array((156, 92, 52), np.float32) * g; t[q] = (t * (1 - a) + ru * a)[q]; k = M_['chassis'] | M_['steel']; t[k] = (ru * .62)[k]
            if M_['box'].any(): k = M_['box']; t[k] *= (1 - .35 * st_(mid + .6 * fine, .3, .6))[k][:, None]
        soil = np.array((116, 104, 84), np.float32); q = B.cover & ~M_['lamp'] & ~M_['orange'] & ~M_['red']; a = (dirt * np.where(M_['rubber'], .8, 1))[..., None]; t[q] = (t * (1 - a) + soil * a)[q]; A.save(B, name, t, 2048, .62)
    if kind == 'gaz63':
        for k in z: z[k][..., 1] += .2716                                                     # кузов КУНГ-2М коротший ззаду; колеса й точка прив'язки лишаються, де були
    A.mesh_out(z, B.N, [(o[0],) * 2 for o in OUT[kind]], 'retro_%s_NML' % kind, 120, 1500, folder='vehicles')


if __name__ == '__main__':
    if '--' in sys.argv: a = sys.argv[sys.argv.index('--') + 1:]; build(*a[1:3])
    else: A_ = sys.argv[1:]; sys.argv = [sys.argv[0]] + A_[2:]; import make_retro_cars as me_; me_.paint(A_[1])
