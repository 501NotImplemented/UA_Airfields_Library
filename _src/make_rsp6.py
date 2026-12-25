"""Радіолокаційна система посадки РСП-6М2: причіп ПРЛС-6М2 з радарами (vehicles/rsp6_*, rsp6_rot_* - оглядова антена обертається) і причіп зв'язку ПЭП-6М2 (vehicles/rsp6_comms_*).

Пропорції зняті з підписаного бокового креслення навчального посібника РСП-6М2 і чотирьох фото (лише перегляд): фургон 7,2 x 2,5 м, дзеркало 8,4 x 3,4 м, глісадна антена 4,2 м, курсова 2,8 м.
Припущення: точних розмірів у джерелах немає, масштаб узято за колесом 1,05 м; борт із дверима, шахове фарбування й щогла зв'язку узагальнені. Написів і номерів немає.
Осі: x праворуч, y назад по ходу причепа (дишло з боку -y, там же оглядова антена), z вгору. Запуск: python make_rsp6.py [тека виводу]"""
import math

import numpy as np

import make_p37 as P
import make_skp11 as Z
import make_stand_equipment as E
from airframe import Skin, soft
from asset_kit import Kit, Mesh, face, moved, sheet, turn, wall
from library_paths import object_path
from make_stand_equipment import box, pipe
from xpobj import write_obj8

REG = {'cabL': (0, 0, 1024, 300), 'cabR': (1024, 0, 1024, 300), 'comL': (0, 304, 1024, 300), 'comR': (1024, 304, 1024, 300), 'roof': (0, 608, 1024, 356), 'cabE': (1028, 608, 356, 300), 'cabF': (1388, 608, 356, 300), 'panel': (1748, 608, 300, 300),
       'course': (0, 968, 768, 240), 'glide': (772, 968, 1024, 152), 'net': (1800, 968, 248, 248), 'chest': (0, 1212, 400, 260), 'frame': (0, 1476, 2048, 60), 'camo': (0, 1540, 2048, 60), 'black': (0, 1604, 2048, 56), 'steel': (404, 1212, 576, 40), 'bar': (404, 1256, 900, 60),
       'rubber': (1800, 1220, 64, 64), 'glass': (1868, 1220, 64, 64), 'dark': (1936, 1220, 64, 64), 'lred': (1800, 1288, 64, 64)}
K = Kit('rsp6', REG, 2048, 1664, ('camo', 'black', 'frame'), 66)
PAL = {'khaki': dict(body=(96, 92, 58), tube=(84, 82, 56), bar=(112, 104, 70)), 'camo': dict(body=(186, 160, 96), tube=(96, 88, 58), bar=(190, 150, 74)), 'checker': dict(body=(206, 204, 196), tube=(142, 40, 32), bar=(206, 204, 196))}
RED = (148, 38, 30)
L2, W2, ZB, ZF, ZT = 3.6, 1.25, .95, 1.17, 3.05                                                # півдовжина, півширина, низ спідниці, підлога, дах
AX, HB = -.70, 2.50                                                                           # середина бази причепа й півбаза
YD, YP = -3.90, 2.55                                                                          # осі оглядової антени та посадкової
RX, F, TILT = 4.2, 2.6, math.radians(-4)


# ---------------------------------------------------------------- текстура
def scheme(v, k, ppm):
    """друга фарба поверх основної: плями камуфляжу чи шахівниця"""
    x, y, w, h = REG[k]; S = Skin(K, k)
    if v == 'camo':
        a, b = K.n(k, 60, 34), K.n(k, 70, 30); S.area(soft(a - .30, .03) * .96, (128, 62, 44)); S.area(soft(b - .65, .03) * .96, (98, 106, 92))
    elif v == 'checker':
        u, t = np.meshgrid(np.arange(w) / w * round(w / ppm / 1.05), np.arange(h) / h * max(2, round(h / ppm / 1.05))); S.area(((u.astype(int) + t.astype(int)) % 2).astype(float) * .97, np.array(RED) * (1 + K.n(k, 18)[..., None] * .05))


def textures(v):
    p = PAL[v]; c = p['body']; K.name, K.nml = 'rsp6_' + v, 'rsp6'; K.alpha[:] = 255; K.rel[:] = 0; P.K, P.REG = K, REG; L, W, H = 2 * L2, 2 * W2, ZT - ZB
    plan = {'cabL': ([], [(1.0, 1.32, .55, .80), (3.5, 4.1, .30, .62)], [(.12, .50, .62, 1.75)], (.85, 2.1, 3.35, 4.6, 5.85), L),
            'cabR': ([(5.7, 6.45, .30, 1.95)], [(.4, 1.3, .45, 1.2), (2.4, 3.0, .35, .75), (4.2, 4.9, 1.1, 1.6)], [(1.7, 2.1, .5, 1.1)], (1.5, 3.2, 5.2), L),
            'comL': ([(.5, 1.2, .30, 1.95), (4.1, 4.75, .30, 1.9)], [(1.7, 2.3, .5, 1.1), (2.6, 3.7, .30, 1.35), (5.3, 6.4, .35, 1.1)], [(1.75, 2.25, 1.35, 1.75)], (1.45, 3.9, 5.0), L),
            'comR': ([], [(.6, 1.7, .4, 1.4), (2.3, 3.4, .4, 1.4), (5.0, 5.8, .6, 1.3)], [(4.0, 4.6, .5, 1.3), (6.2, 6.8, .5, 1.3)], (2.0, 3.7, 4.8), L),
            'cabE': ([], [(.35, 1.2, .35, 1.8), (1.3, 2.15, .35, 1.8)], [], (1.25,), W), 'cabF': ([], [(.2, .6, .5, 1.1), (1.9, 2.3, .5, 1.1)], [], (.7, 1.8), W)}
    for k, (doors, panels, louvres, seams, l) in plan.items():
        P.side(k, l, H, c, doors, panels, [], louvres, seams); S = Skin(K, k); w, h = REG[k][2:]; u, t = np.meshgrid((np.arange(w) + .5) / w * l, H - (np.arange(h) + .5) / h * H); al = K.cut(K.rgb, k).mean(-1) / np.mean(c)
        base = K.cut(K.rgb, k).copy(); scheme(v, k, 142); K.cut(K.rgb, k)[:] *= np.where(np.abs(K.cut(K.rgb, k) - base).max(-1) > 1, np.clip(al, .35, 1.15), 1)[..., None]          # шви видно і крізь плями
        S.area(soft(.022 - np.abs(t - 1.02), .004) * .25, (40, 38, 32)); S.rel[:] += soft(.022 - np.abs(t - 1.02), .006) * 1.4; S.dirt(np.clip((.45 - t) * .6 + K.n(k, 30, 12) * .06, 0, .34), (122, 112, 92))
    P.side('roof', L, W, c, [], [(1.2, 2.4, .7, 1.8), (4.3, 5.5, .7, 1.8)], [], [], (1.0, 2.6, 4.1, 5.7)); scheme(v, 'roof', 142); K.blend('roof', np.clip(K.n('roof', 14) * .10 + .12, 0, .35), (126, 116, 96))
    for k, l, h_ in (('panel', 1.0, 1.0), ('chest', 1.3, .55)):
        q = p['tube'] if v != 'checker' else c; P.side(k, l, h_, q, [], [(.08, l - .08, .08, h_ - .08)] if k == 'panel' else [(.08, .5, .08, .45), (.6, 1.2, .08, .45)], [], [(.25, .75, .30, .62)] if k == 'panel' else [], ())
    for k, l in (('course', 2.8), ('glide', 4.2)):
        K.paint(k, p['tube'] if v == 'khaki' else c, 2.3, .06, 70, 0, .2); S = Skin(K, k); w, h = REG[k][2:]; u = (np.arange(w)[None] + .5) / w * l * np.ones((h, 1)); t = (np.arange(h)[:, None] + .5) / h * np.ones((1, w))
        if v == 'checker': S.area((((u / l * (7 if k == 'course' else 9)).astype(int)) % 2 == 0) * .97, RED)
        elif v == 'camo': scheme(v, k, 142)
        for q in np.arange(1, 8) / 8 * l: S.line(u - q, .006, .3, 1.2); S.rivets(u - q - .03, t, .08, .008, .2)
    K.paint('camo', p['tube'], 2.2, .08, 75, 0, .2); K.paint('frame', (78, 76, 58) if v != 'checker' else (70, 72, 72), 2.1, .12, 60, 0, .2); K.paint('black', (40, 40, 38), 2.4, .06, 55); K.paint('steel', (128, 128, 124), 2, .06, 110, 110); K.paint('bar', p['bar'], 2.0, .08, 80, 0, .25)
    if v == 'checker': w = REG['bar'][2]; K.cut(K.rgb, 'bar')[:, (np.arange(w) * 7 // w) % 2 == 0] = RED
    for k, q, g in (('rubber', (32, 32, 30), 25), ('glass', (36, 44, 50), 235), ('dark', (16, 16, 15), 10), ('lred', (160, 26, 20), 200)): K.fill(k, q, g)
    K.fill('net', np.array(p['tube']) * .9, 45, 0, .02, .02); x = np.arange(248) % 31; K.cut(K.alpha, 'net')[:] = 14 + 241 * (x < 4)[None]; K.save(alpha=True)


# ---------------------------------------------------------------- фургон на причепі
def skirt(y):
    """низ борту: арка над задніми колесами й піднята передня частина"""
    d = abs(y - AX - HB); a = ZB + .21 * max(0, 1 - (d / .80) ** 2) ** .5 if d < .80 else ZB; s = min(max((-2.15 - y) / .40, 0), 1); return max(a, ZB + .22 * s * s * (3 - 2 * s))


def van(m, sides):
    """кузов зі спідницею, дах із бортиком, козирки вентиляції, ресорний двовісний причіп"""
    lo = Z.LOW; H = ZT - ZB; reg = dict(K.reg); Z.REG = E.REG = dict(reg, camo=reg['frame']); c = Mesh(); P.chassis(c, HB, 3.30, jack=1.18); m.tris += moved(c, y=AX).tris
    for s in (-1, 1): box(m, s * .46 - .05, s * .46 + .05, AX + 3.2, L2 - .05, .80, .94, 'camo', .012)
    box(m, -1.0, 1.0, L2 - .22, L2 - .10, .80, .93, 'camo', .012); box(m, -.95, -.35, -.75, .15, .46, .80, 'camo', .03); box(m, .35, .95, -.55, .45, .42, .80, 'camo', .03)      # ящики між мостами
    Z.REG = E.REG = reg
    Y = [-L2, -2.55, -2.35, -2.15, AX + HB - .80, AX + HB - .55, AX + HB, AX + HB + .55, AX + HB + .80, L2] if lo else sorted({-L2, L2, *np.linspace(-2.55, -2.15, 9), *(AX + HB + .80 * np.sin(np.linspace(-math.pi / 2, math.pi / 2, 19)))})
    for s, k in ((-1, sides[0]), (1, sides[1])):                                              # u росте від лівого краю, якщо дивитися на борт
        x = s * W2; uv = lambda y, z: Z.uv(k, (L2 + y if s > 0 else L2 - y) / (2 * L2), (z - ZB) / H)
        for a, b in zip(Y, Y[1:]):
            q = [(a, skirt(a)), (b, skirt(b)), (b, ZT), (a, ZT)]; q = q if s > 0 else q[::-1]; face(m, [(x, *e) for e in q], (s, 0, 0), [uv(*e) for e in q])
            if min(skirt(a), skirt(b)) < ZF - .01: r = [(a, ZF), (b, ZF), (b, skirt(b)), (a, skirt(a))]; r = r if s > 0 else r[::-1]; face(m, [(x - s * .012, *e) for e in r], (-s, 0, 0), [Z.uv('frame', e[0] / 10 + .5, .5) for e in r])
        pipe(m, [(x, y, skirt(y)) for y in Y], .022, 'camo', 6 if lo else 10, bend=0)
        pipe(m, [(x, -L2, 1.97), (x, L2, 1.97)], .012, 'camo', 6)
        for y in (-L2, L2): pipe(m, [(x, y, skirt(y)), (x, y, ZT)], .030, 'camo', 8)
        if lo: continue
        for y in np.linspace(-L2 + .45, L2 - .45, 9): sheet(m, [(x + s * .004, y - .13, ZT - .13), (x + s * .004, y + .13, ZT - .13), (x + s * .09, y + .13, ZT - .17), (x + s * .09, y - .13, ZT - .17)][::s], (s * .4, 0, .9), 'camo', .008, ((0, 0), (.06, 0), (.06, 1), (0, 1)))
    wall(m, (W2, L2, ZB), (-1, 0, 0), 2 * W2, H, 'cabE', (2 * W2, H)); z = skirt(-L2); face(m, [(-W2, -L2, z), (W2, -L2, z), (W2, -L2, ZT), (-W2, -L2, ZT)], (0, -1, 0), [Z.uv('cabF', *e) for e in ((0, (z - ZB) / H), (1, (z - ZB) / H), (1, 1), (0, 1))])
    face(m, [(-W2, L2, ZF), (W2, L2, ZF), (W2, -L2, ZF), (-W2, -L2, ZF)], (0, 0, -1), [Z.uv('frame', *e) for e in ((0, 0), (.6, 0), (.6, 1), (0, 1))])
    xs = np.linspace(-W2, W2, 3 if lo else 9); zr = lambda x: ZT + .05 * (1 - (x / W2) ** 2)      # ледь опуклий дах
    for a, b in zip(xs, xs[1:]):
        nn = lambda x: np.array([.1 * x / W2 / W2, 0, 1.]); q = [(a, -L2), (b, -L2), (b, L2), (a, L2)]; T = [((x, y, zr(x)), nn(x), Z.uv('roof', (y + L2) / (2 * L2), (W2 - x) / (2 * W2))) for x, y in q]
        for i in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, *zip(*[T[j] for j in i]))
    for y in (-L2, L2):
        pipe(m, [(x, y, zr(x)) for x in xs], .030, 'camo', 8, bend=0); pipe(m, [(-W2, y, skirt(y)), (W2, y, skirt(y))], .022, 'camo', 8)
        for a, b in zip(xs, xs[1:]): face(m, [(a, y, ZT), (b, y, ZT), (b, y, zr(b)), (a, y, zr(a))][::1 if y < 0 else -1], (0, math.copysign(1, y), 0), [Z.uv('camo', *e) for e in ((0, 0), (.05, 0), (.05, 1), (0, 1))][::1 if y < 0 else -1])
    for s in (-1, 1): pipe(m, [(s * W2, -L2, ZT), (s * W2, L2, ZT)], .030, 'camo', 8)
    if lo: return
    for y in (-1.6, .1): turn(m, [(.15, 0), (.15, .06), (.23, .09), (.23, .14), (.18, .18), (0, .20)], 'camo', (.35, y, ZT + .03), n=26)          # грибки вентиляції
    for s in (-1, 1): turn(m, [(.04, 0), (.04, .035), (.030, .05), (0, .055)], 'lred', (s * .95, L2, 1.25), (0, 1, 0), 14)


def ladder(m, x, y, n, z0, z1, half=.22, lean=0., step=.28):
    """приставна або навісна драбинка: n - напрям від борту, lean - винос низу"""
    t = np.array([-n[1], n[0], 0.]); d = np.array([*n, 0.]); o = np.array([x, y, 0.]); f = lambda z: d * (.06 + lean * (z1 - z) / (z1 - z0))
    for s in (-1, 1): pipe(m, [tuple(o + t * s * half + f(z0) + (0, 0, z0)), tuple(o + t * s * half + f(z1) + (0, 0, z1))], .018, 'camo', 8)
    for z in np.arange(z0 + .16, z1 - .04, step): a = o + f(z) + (0, 0, z); pipe(m, [tuple(a - t * half), tuple(a + t * half)], .014, 'camo', 8)


def cables(m, x, y, z, ends):
    if Z.LOW: return
    for k, (a, b) in enumerate(ends): x0 = x + .09 * (k - len(ends) / 2); pipe(m, [(x0, y, z), (x0, y - .12, z * .55), (x0 + (a - x0) * .25, y + (b - y) * .18, .03), (x0 + (a - x0) * .6, y + (b - y) * .5 + .12 * (-1) ** k, .022), (a, b, .02)], .019, 'black', 8, bend=.25)


# ---------------------------------------------------------------- оглядова антена
def hz(x): return .42 + 1.28 * max(0, 1 - (abs(x) / RX) ** 2.3) ** .62


O, CT, ST = np.array([0, -.62, 5.22]), math.cos(TILT), math.sin(TILT)


def rot(v): x, y, z = v; return np.array([x, y * CT - z * ST, y * ST + z * CT])


def D(x, z, back=0.): return O + rot((x, (x * x + z * z) / (4 * F) - back, z))


def search(m):
    """решітчасте дзеркало на поворотній раі: дивиться в +y, вісь обертання - початок координат"""
    lo = Z.LOW; X = np.linspace(-RX, RX, 7 if lo else 33); V = np.linspace(-RX, RX, 5 if lo else 11); bk = lambda x: .10 + .42 * (1 - (abs(x) / RX) ** 1.5); zc = lambda x, s: s * .46 * hz(x) / hz(0)
    for t in ((-1, 0, 1) if lo else (-1, -.6, -.2, .2, .6, 1)): pipe(m, [tuple(D(x, t * hz(x))) for x in X], .024 if abs(t) == 1 else .017, 'camo', 5 if lo else 8, bend=0)
    for x in V: pipe(m, [tuple(D(x, z)) for z in np.linspace(-hz(x), hz(x), 3 if lo else 9)], .020, 'camo', 5 if lo else 8, bend=0)
    for s in (-1, 1): pipe(m, [tuple(D(x, zc(x, s), bk(x))) for x in X], .024, 'camo', 5 if lo else 8, bend=0)                        # задні пояси ферми
    if not lo:
        for i, x in enumerate(V):
            for s in (-1, 1):
                a = D(x, zc(x, s), bk(x)); pipe(m, [tuple(a), tuple(D(x, s * .2 * hz(x)))], .013, 'camo', 6); pipe(m, [tuple(a), tuple(D(x, s * hz(x) * .97))], .013, 'camo', 6)
                if i < len(V) - 1: w = V[i + 1]; pipe(m, [tuple(a), tuple(D(w, zc(w, -s), bk(w)))], .012, 'camo', 6); pipe(m, [tuple(a), tuple(D(w, s * .6 * hz(w)))], .011, 'camo', 6)
            pipe(m, [tuple(D(x, zc(x, -1), bk(x))), tuple(D(x, zc(x, 1), bk(x)))], .013, 'camo', 6)
    z0 = 3.20; zt = 3.50; turn(m, [(.34, 3.10), (.34, 3.17), (.25, 3.19), (.20, 3.30), (.26, 3.38), (.26, zt)], 'camo', n=32)      # поворотна опора й рама
    C = [(-.80, -.48), (.80, -.48), (.80, .42), (-.80, .42)]
    for a, b in zip(C, C[1:] + C[:1]): pipe(m, [(*a, zt), (*b, zt)], .032, 'camo', 10); pipe(m, [(a[0] * .25, a[1] * .4, z0 + .05), (*a, zt)], .026, 'camo', 8); pipe(m, [(0, 0, zt - .02), (*a, zt)], .022, 'camo', 8)
    for s in (-1, 1):
        for a, b, r in (((s * .80, -.48, zt), D(s * .84, -hz(.84)), .030), ((s * .80, -.48, zt), D(s * 1.68, -.2 * hz(1.68)), .024), ((s * .80, -.48, zt), D(s * .84, zc(.84, 1), bk(.84)), .030), ((s * .30, -.48, zt), D(0, zc(0, -1), bk(0)), .028), ((s * .80, -.48, zt), D(s * 2.52, zc(2.52, -1), bk(2.52)), .022), ((s * .80, .42, zt), D(s * .84, -.6 * hz(.84)), .022)): pipe(m, [tuple(a), tuple(b)], r, 'camo', 8)
    f = D(0, .25, -F); y = f[1]; z = f[2]                                                      # опромінювач: стійка з трьома рупорами
    for s in (-1, 1): pipe(m, [(s * .55, .42, zt), (s * .13, y + .16, z - .95), (s * .13, y + .16, z + .62)], .026, 'camo', 8, bend=.08); pipe(m, [(s * .13, y + .16, z + .62), tuple(D(s * .84, hz(.84)))], .018, 'camo', 8); pipe(m, [(s * .13, y + .16, z - .95), tuple(D(s * 1.68, -.6 * hz(1.68)))], .016, 'camo', 8)
    for q in (z - .95, z + .62): pipe(m, [(-.13, y + .16, q), (.13, y + .16, q)], .02, 'camo', 8)
    for k, q in enumerate((z - .48, z, z + .42)):
        w = (.20, .24, .18)[k]; box(m, -w, w, y, y + .26, q - .15, q + .15, 'camo', .02)
        if not lo:
            A, B = [(-w * .7, y + .01, q - .10), (w * .7, y + .01, q - .10), (w * .7, y + .01, q + .10), (-w * .7, y + .01, q + .10)], [(-w, y - .15, q - .16), (w, y - .15, q - .16), (w, y - .15, q + .16), (-w, y - .15, q + .16)]
            for j in range(4): e = (j + 1) % 4; o = np.array(((0, 0, -1), (1, 0, 0), (0, 0, 1), (-1, 0, 0))[j], float); sheet(m, [A[j], A[e], B[e], B[j]], o, 'camo', .01, ((0, 0), (.08, 0), (.08, 1), (0, 1)))
            face(m, [(p[0] * .98, y - .012, p[2]) for p in A], (0, -1, 0), [Z.uv('dark', .5, .5)] * 4); pipe(m, [(w * .6, y + .26, q), (w * .6, y + .36, q), (.05 * (k - 1), y + .34, z - 1.0), (.05 * (k - 1), .30, zt + .02)], .020, 'black', 8, bend=.10)
    for s in (-1, 1):                                                                         # антени подавлення на краях дзеркала
        e = D(s * RX, 0); x = e[0] + s * .20; y = e[1]; zb = e[2] + .85; box(m, x - .075, x + .075, y - .065, y + .085, zb - 1.68, zb + 1.68, 'bar', .02); g = y - .24
        pipe(m, [(x, g, zb - 1.35), (x, g, zb + 1.10)], .020, 'camo', 8)
        for q in ((-1.35, 1.10) if lo else np.linspace(-1.35, 1.10, 8)): pipe(m, [(x, g, zb + q), (x, y - .05, zb + q)], .014, 'camo', 6)
        if not lo:
            for q, r in zip(np.linspace(-1.35, 1.10, 8), np.linspace(-1.35, 1.10, 8)[1:]): pipe(m, [(x, g, zb + q), (x, y - .05, zb + r)], .010, 'camo', 6)
        for a, q, r in ((D(s * RX, hz(RX)), .35, .020), (D(s * RX, -hz(RX)), -1.0, .020), (D(s * RX, 0), -.5, .018), (D(s * 3.36, hz(3.36)), 1.05, .010), (D(s * 3.36, -hz(3.36)), -1.3, .010)): pipe(m, [tuple(a), (x, g, zb + q)], r, 'camo', 8)


def net(g):
    """вертикальні прутки дзеркала прозорою текстурою з двох боків"""
    X = np.linspace(-RX, RX, 9 if Z.LOW else 35); T = np.linspace(-1, 1, 3 if Z.LOW else 9); nr = lambda x, z: (lambda n: rot(n / np.linalg.norm(n)))(np.array([-x / (2 * F), 1, -z / (2 * F)]))
    for i, (a, b) in enumerate(zip(X, X[1:])):
        u0, u1 = ((0, 1) if Z.LOW else (i % 4 / 4, (i % 4 + 1) / 4))
        for c, d in zip(T, T[1:]):
            q = [(a, c * hz(a)), (b, c * hz(b)), (b, d * hz(b)), (a, d * hz(a))]; Q = [D(*e) for e in q]; n = [nr(*e) for e in q]; U = [Z.uv('net', *e) for e in ((u0, .1), (u1, .1), (u1, .9), (u0, .9))]
            for j in ((0, 1, 2), (0, 2, 3)): Z.add_tri(g, [Q[e] for e in j], [n[e] for e in j], [U[e] for e in j]); Z.add_tri(g, [Q[e] for e in j[::-1]], [-n[e] for e in j[::-1]], [U[e] for e in j[::-1]])


# ---------------------------------------------------------------- посадкова антена
def dish(m, c, f, A, lo_, hi, reg, along, ribs, dep):
    """суцільне дзеркало лицем до +x: A - вузли вздовж довгої осі (частки -1..1), lo_/hi - краї впоперек, along - 'y' чи 'z'; dep - глибина ребер ззаду"""
    c = np.asarray(c, float); l = along[1]; T = np.linspace(0, 1, 3 if Z.LOW else 7)
    def V(a, t, back=0.):
        p, q = a * l, lo_(a) + (hi(a) - lo_(a)) * t; y, z = (p, q) if along[0] == 'y' else (q, p); return c + ((p * p + q * q) / (4 * f) - back, y, z), (lambda n: n / np.linalg.norm(n))(np.array([1, -y / (2 * f), -z / (2 * f)])), Z.uv(reg, (a + 1) / 2, t)
    for a, b in zip(A, A[1:]):
        for s, t in zip(T, T[1:]):
            q = [V(a, s), V(b, s), V(b, t), V(a, t)]; q = q if along[0] == 'y' else q[::-1]
            for i in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, *zip(*[q[j] for j in i])); Z.add_tri(m, *zip(*[(q[j][0] - q[j][1] * .02, -q[j][1], q[j][2]) for j in i[::-1]]))
    rim = [V(a, 0, .01)[0] for a in A] + [V(a, 1, .01)[0] for a in A[::-1]]; pipe(m, [tuple(p) for p in rim + rim[:1]], .018, 'camo', 5 if Z.LOW else 8, bend=0)
    if Z.LOW: return
    for a in ribs:                                                                            # ребра, задні пояси, розкоси
        for t0, t1 in zip(T, T[1:]): pipe(m, [tuple(V(a, t0, .03)[0]), tuple(V(a, t1, .03)[0])], .012, 'camo', 6, caps=False)
        for t in (.15, .85): pipe(m, [tuple(V(a, t, .03)[0]), tuple(V(a, .5, dep * (1 - .6 * abs(a)))[0])], .012, 'camo', 6)
    pipe(m, [tuple(V(a, .5, dep * (1 - .6 * abs(a)))[0]) for a in ribs], .022, 'camo', 8, bend=0)
    for a, b in zip(ribs, ribs[1:]):
        for t in (.15, .85): pipe(m, [tuple(V(a, t, .03)[0]), tuple(V(b, .5, dep * (1 - .6 * abs(b)))[0])], .009, 'camo', 6)


def landing(m):
    """курсова й глісадна антени на спільній поворотній платформі; вісь - початок координат, лице до +x"""
    lo = Z.LOW; z = ZT + .04; turn(m, [(.62, z), (.62, z + .05), (.48, z + .07), (.42, z + .16), (.50, z + .18), (.50, z + .24)], 'camo', n=40); z += .24
    def chest(x0, x1, y0, y1, z0, z1, e=.02):
        box(m, x0, x1, y0, y1, z0, z1, 'camo', e); d = .004
        for s, x in ((-1, x0), (1, x1)): q = [(x + s * d, y0 + .03, z0 + .03), (x + s * d, y1 - .03, z0 + .03), (x + s * d, y1 - .03, z1 - .03), (x + s * d, y0 + .03, z1 - .03)]; U = [Z.uv('chest', *e_) for e_ in ((0, 0), (1, 0), (1, 1), (0, 1))]; face(m, q if s > 0 else q[::-1], (s, 0, 0), U if s > 0 else [U[1], U[0], U[3], U[2]][::-1])
    chest(-.42, .36, -.62, .66, z, z + .44); chest(-.30, .28, .66, 1.22, z + .06, z + .36); box(m, -.50, .46, -1.15, -.62, z + .02, z + .06, 'camo', .01); chest(-.34, .20, -1.10, -.66, z + .06, z + .34)        # корпус, плече, полиця
    zg, yg = z + .30, 1.58; turn(m, [(.17, 1.20), (.17, 1.34), (.12, 1.36), (.12, 1.50)], 'camo', (-.12, 0, zg), (0, 1, 0), 24)
    A = np.linspace(-1, 1, 7 if lo else 25); w = lambda a: .31 * (1 - .42 * abs(a) ** 3.2); dish(m, (-.34, yg, zg), 1.5, A, lambda a: -w(a), w, 'glide', ('z', 2.1), np.linspace(-.92, .92, 13), .20)
    for s in (-1, 1): pipe(m, [(-.12, yg - .10, zg + s * .06), (-.50, yg, zg + s * .55)], .024, 'camo', 8); pipe(m, [(-.50, yg, zg + s * .55), (-.34, yg, zg + s * .95)], .018, 'camo', 8)
    for s in (-1, 1): pipe(m, [(-.30, yg + s * .24, zg - .05), (.95, yg + s * .09, zg - .05)], .020, 'camo', 8)
    box(m, .90, 1.14, yg - .15, yg + .15, zg - .20, zg + .12, 'camo', .02); face(m, [(.896, yg + .12, zg - .16), (.896, yg - .12, zg - .16), (.896, yg - .12, zg + .08), (.896, yg + .12, zg + .08)], (-1, 0, 0), [Z.uv('dark', .5, .5)] * 4)
    yc, zc = -.45, z + 1.02; hi = lambda a: .44 - .40 * max(0, (abs(a) - .42) / .58) ** 1.5; lw = lambda a: -.42 + .16 * max(0, (abs(a) - .72) / .28)
    turn(m, [(.15, z + .44), (.15, z + .56), (.22, z + .58), (.22, z + .64), (.12, z + .66), (.10, z + .98)], 'camo', (-.40, yc, 0), n=24); box(m, -.56, -.30, yc - .28, yc + .28, zc - .10, zc + .10, 'camo', .02)
    dish(m, (-.24, yc, zc), 1.3, A, lw, hi, 'course', ('y', 1.4), np.linspace(-.9, .9, 11), .20)
    for s in (-1, 1): pipe(m, [(-.34, yc + s * .2, zc - .45), (.40, yc + s * .12, zc - .50), (.98, yc + s * .08, zc - .34)], .020, 'camo', 8, bend=.06)
    pipe(m, [(-.40, yc, z + .62), (-.34, yc + .2, zc - .45)], .022, 'camo', 8); pipe(m, [(-.40, yc, z + .62), (-.34, yc - .2, zc - .45)], .022, 'camo', 8)
    box(m, .92, 1.12, yc - .17, yc + .17, zc - .36, zc - .10, 'camo', .02); face(m, [(.916, yc + .14, zc - .32), (.916, yc - .14, zc - .32), (.916, yc - .14, zc - .14), (.916, yc + .14, zc - .14)], (-1, 0, 0), [Z.uv('dark', .5, .5)] * 4)
    ys, zs = yc + .12, zc + .98; pipe(m, [(-.42, ys, zc), (-.46, ys, zs - .42), (-.36, ys, zs)], .024, 'camo', 8, bend=.05)                # мала антена подавлення каналу курсу
    dish(m, (-.30, ys, zs), .42, A[::2] if not lo else A, lambda a: -.16 + .03 * abs(a), lambda a: .16 - .03 * abs(a), 'glide', ('z', .45), np.linspace(-.8, .8, 5), .10); pipe(m, [(-.32, ys, zs - .30), (.02, ys, zs - .18), (.10, ys, zs)], .013, 'camo', 8, bend=.05); box(m, .06, .16, ys - .05, ys + .05, zs - .05, zs + .06, 'camo', .01)
    yb = .40; box(m, -.52, -.40, yb - .09, yb + .09, z + .30, z + 1.0, 'camo', .015); pipe(m, [(-.46, yb, z + 1.0), (-.46, yb, z + 1.12)], .012, 'steel', 8)                                          # антена відповідача
    if lo: return
    for k in range(3): pipe(m, [(.30 - .1 * k, -.50, z + .44), (.28 - .1 * k, -.42, z + .62), (-.30, yc + .1 * k - .1, z + .78)], .018, 'black', 8, bend=.10)
    pipe(m, [(.10, 1.0, z + .36), (.20, 1.28, z + .52), (.30, yg, zg + .02), (.92, yg, zg + .02)], .022, 'black', 8, bend=.12)
    for y in (-.95, -.70): pipe(m, [(.34, y, z + .06), (.34, y, z + .50)], .012, 'camo', 8)
    pipe(m, [(.34, -1.1, z + .50), (.34, -.62, z + .50)], .012, 'camo', 8); [turn(m, [(.07, 0), (.07, .10), (.05, .12), (0, .12)], 'steel', (x, y, z + .44), n=18) for x, y in ((.10, -.25), (.10, .05), (-.15, .25))]


def radar(m):
    """нерухома частина: фургон, шафа приводу, посадкова антена"""
    lo = Z.LOW; van(m, ('cabL', 'cabR')); y0, y1 = YD - .34, -L2 - .02
    box(m, -.50, .50, y0, y1, 1.20, 2.96, 'camo', .02)
    for o, d, n_ in (((-.46, y0 - .004, 1.30), (1, 0, 0), (0, -1, 0)),): wall(m, o, d, .92, 1.56, 'panel', (.92, 1.56), n=n_)
    for s in (-1, 1): wall(m, (s * .504, y0 + .04 if s > 0 else y1 - .02, 1.30), (0, s, 0), .50, 1.56, 'panel', (.50, 1.56)); pipe(m, [(s * .44, y0 + .03, 1.22), (s * .40, -L2 + .1, .90)], .03, 'camo', 8)
    turn(m, [(.40, 2.95), (.40, 3.00), (.32, 3.02), (.32, 3.10)], 'camo', (0, YD, 0), n=32); a = Mesh(); landing(a); m.tris += moved(a, y=YP).tris
    if lo: return
    turn(m, [(0, 0), (.09, .01), (.15, .05), (.16, .10), (.16, .34), (.13, .38), (.05, .40), (.05, .46), (0, .46)], 'camo', (.50, YD - .02, 2.62), (1, 0, 0), 28); box(m, .50, .70, YD - .12, YD + .08, 2.36, 2.46, 'camo', .01)     # двигун приводу
    ladder(m, -.50, YD + .02, (-1, 0), 1.25, 2.90, half=.16); ladder(m, W2, 2.46, (1, 0), .28, 1.28, half=.36, lean=.30, step=.25)
    for s in (-1, 1):                                                                         # похилі упори від верхнього краю до землі
        for y in (.55, -2.9): pipe(m, [(s * (W2 + .03), y, ZT - .20), (s * (W2 + .42), y + .05, .03)], .024, 'steel', 8); turn(m, [(.09, 0), (.09, .02), (.03, .05)], 'steel', (s * (W2 + .42), y + .05, 0), n=16)
    cables(m, .1, y0 - .02, 1.45, ((.9, -6.6), (.6, -6.9), (1.2, -6.3), (.3, -7.0)))


def broom(m, x, y, z):
    """дискоконусна антена: втулка з диском і дротяним конусом униз"""
    turn(m, [(.035, -.10), (.035, .05), (.16, .06), (.16, .085), (.05, .12), (0, .13)], 'camo', (x, y, z), n=20); n = 8 if Z.LOW else 20
    for k in range(n): a = 2 * math.pi * k / n; pipe(m, [(x + .03 * math.cos(a), y + .03 * math.sin(a), z + .04), (x + .40 * math.cos(a), y + .40 * math.sin(a), z - .32)], .007, 'steel', 5, caps=False)


def comms(m):
    """причіп зв'язку: такий самий фургон, щогла з трьома антенами радіостанцій, люки, бухти кабелю"""
    lo = Z.LOW; van(m, ('comL', 'comR')); x, y = -W2 - .12, 2.35; pipe(m, [(x, y, 1.05), (x, y, 6.05)], .050, 'camo', 14); broom(m, x, y, 6.15)
    for z in (1.12, 1.5, 2.85): box(m, x - .07, -W2 + .01, y - .08, y + .08, z - .04, z + .04, 'camo', .01)
    for s in (-1, 1): pipe(m, [(x, y, 5.55), (x, y + s * .45, 5.80), (x, y + s * .95, 6.20), (x, y + s * .95, 6.55)], .028, 'camo', 8, bend=.10); broom(m, x, y + s * .95, 6.65)
    box(m, -1.0, 1.0, -L2 - .42, -L2 - .02, 1.25, 2.05, 'camo', .02); wall(m, (-.95, -L2 - .424, 1.30), (1, 0, 0), 1.9, .70, 'chest', (.95, .70), n=(0, -1, 0))
    if lo: return
    for e in ((-.2, 6.6), (-4.2, 4.3), (-4.0, .4)): pipe(m, [(x, y, 5.45), (*e, 0)], .005, 'steel', 4, caps=False); pipe(m, [(*e, -.05), (e[0] * 1.02, e[1] * 1.02, .26)], .016, 'steel', 8)
    ladder(m, -W2, 1.20, (-1, 0), 1.15, ZT + .05, half=.18); ladder(m, -W2, 2.75, (-1, 0), .28, 1.28, half=.34, lean=.30, step=.25); ladder(m, -W2, -.82, (-1, 0), .28, 1.28, half=.32, lean=.30, step=.25)
    for k in range(9): q = .17 + .014 * k; pipe(m, [(-W2 - .05 - .013 * (k % 4), y - .50 + q * math.cos(a), 1.86 + q * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 25)], .014, 'black', 6, bend=0)         # бухта фідера на двох гаках
    for b in (-.14, .14): pipe(m, [(-W2, y - .50 + b, 1.96), (-W2 - .13, y - .50 + b, 1.96), (-W2 - .13, y - .50 + b, 2.00)], .010, 'steel', 8, bend=.01)
    cables(m, -.9, -L2 - .44, 1.45, ((-1.6, -6.2), (-2.0, -6.0), (-1.2, -6.5), (-.7, -6.4), (-2.3, -5.7)))
    for q in (-1.9, .9): turn(m, [(.16, 0), (.16, .07), (.24, .10), (.24, .16), (0, .20)], 'camo', (-.5, q, ZT + .03), n=22)


def main():
    for v in PAL: K.bind(); textures(v)
    R = {}
    for low in (False, True):
        Z.LOW = low; K.bind(); E._k[0] = 5; b, r, g, c = (Mesh() for _ in range(4)); radar(b); search(r); net(g); comms(c); R[low] = b, r, g, c
    Z.LOW = False; pin = Mesh(); face(pin, [(-.02, YD, 2.0), (.02, YD, 2.0), (0, YD + .02, 2.0)], (0, 0, -1), [Z.uv('dark', .5, .5)] * 3)
    spin = [P.SPIN[0], 'ANIM_trans\t0\t0\t%.2f\t0\t0\t%.2f\t0\t0\tno_ref' % (-YD, -YD), *P.SPIN[1:]]
    for v in PAL:
        tex = ['../../textures/rsp6_%s.png' % v, '../../textures/rsp6_NML.png']
        for name, sp in (('rsp6', False), ('rsp6_rot', True)):
            lods = []
            for low, a, b in ((False, 0, 250), (True, 250, 4000)):
                base, r, g, _ = R[low]
                if not sp: r, g = (moved(q, y=YD, yaw=math.radians(-72)) for q in (r, g))
                lods.append((a, b, [(base, ['ATTR_no_blend\t0.5']), (r, spin if sp else []), (g, ['ATTR_blend'])] + ([(pin, ['ANIM_end', 'ATTR_no_blend\t0.5'])] if sp else [])))
            write_obj8(object_path('vehicles/%s_%s.obj' % (name, v)), lods, *tex); print(name, v, [sum(len(p[0].tris) for p in q[2]) for q in lods])
        write_obj8(object_path('vehicles/rsp6_comms_%s.obj' % v), [(a, b, [(R[low][3], [])]) for low, a, b in ((False, 0, 200), (True, 200, 3000))], *tex); print('comms', v, [len(R[q][3].tris) for q in (False, True)])


if __name__ == '__main__': main()
