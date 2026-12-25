"""Аеродромна енергетика: КТП-кіоск, електрошафа, дизельна, залізобетонні опори 0,4 і 10 кВ з дротами, кабельні колодязі, лоток і пікет.

КТП - за фото Commons «Dvadtsat Tretyego Oktyabrya Str., Melitopol» (блакитний корпус, вежа високої напруги, синя шафа, бетонні блоки); опори з підкосами - за «panoramio (7541)»;
силікатна цегла дизельної - за «Distribution substations in Sludy». Розміри корпусу виведено з дверей, прийнятих 1,9 м; уся дизельна (план, вихлопи, бак) - припущення. Написів немає.
Опора з дротами: початок координат - вісь опори, дроти йдуть на північ (+y) рівно на крок лінії, тож такі об'єкти ставляться ланцюжком; останньою стоїть опора з підкосом.
Осі: x схід, y північ, z вгору. Запуск: python make_airfield_power.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
from asset_kit import Kit, face, made, moved, poly, put, sheet, solid, turn, wall
from library_paths import object_path
from make_stand_equipment import box, pipe

K = Kit('airfield_power', {'brick': (0, 0, 1024, 1024), 'conc': (1024, 0, 512, 512), 'slab': (1536, 0, 512, 512), 'kiosk': (1024, 512, 512, 512), 'door': (1536, 512, 512, 512), 'gate': (0, 1024, 512, 512), 'pole': (512, 1024, 128, 1024),
                           'roof': (640, 1024, 384, 384), 'iron': (640, 1408, 256, 256), 'sign': (896, 1408, 128, 128), 'glass': (640, 1664, 128, 128), 'dark': (768, 1664, 64, 64), 'lamp': (832, 1664, 64, 64), 'ins': (896, 1536, 64, 64), 'insw': (960, 1536, 64, 64),
                           'tag': (896, 1600, 128, 64), 'blue': (1024, 1024, 1024, 64), 'cab': (1024, 1088, 1024, 64), 'zinc': (1024, 1152, 1024, 64), 'steel': (1024, 1216, 1024, 64), 'black': (1024, 1280, 1024, 64), 'green': (1024, 1344, 1024, 64), 'soot': (1024, 1408, 1024, 64)},
        2048, 2048, ('blue', 'cab', 'zinc', 'steel', 'black', 'green', 'soot'), 31)
TURQ, CAB = (104, 150, 156), (34, 82, 138)


def textures():
    K.brick('brick', (186, 180, 168), (150, 146, 136), 256); K.concrete('conc', (148, 144, 134), .45, None, 0); K.concrete('slab', (134, 131, 123), .35, (256, 512), 0, .2); K.concrete('pole', (160, 156, 146), .35, None, 0, .3)
    for k, c in (('kiosk', TURQ), ('door', TURQ), ('blue', TURQ)): K.paint(k, c, 1.75, .12, 80, 0, .30)
    K.lines('door', (.01, .98), (.015, .98), 2, .7, 1.2); K.paint('cab', CAB, 1.9, .1, 90, 0, .2); K.paint('gate', (84, 96, 84), 1.4, .13, 70, 0, .45); K.lines('gate', (.02, .97), (.02, .33, .66, .97), 2, .7, 1.2, 16)
    K.fill('roof', (66, 64, 60), 22, 0, .09, .09); K.lines('roof', (.33, .66), (), 3, .75, -1.2)
    K.paint('iron', (74, 70, 64), 1.0, .16, 60, 90); s = K.cut(K.rel, 'iron'); yy, xx = np.mgrid[0:256, 0:256]; s += (((xx + yy) % 22 < 5) | ((xx - yy) % 22 < 5)) * 1.6
    K.fill('glass', (46, 54, 58), 225); K.fill('dark', (15, 15, 14), 12); K.fill('lamp', (226, 222, 204), 200); K.fill('ins', (46, 30, 24), 220); K.fill('insw', (206, 204, 196), 215); K.fill('tag', (224, 190, 44), 90, 0, .03, .05)
    for k, c, r, me in (('zinc', (150, 153, 151), 1.9, 110), ('steel', (104, 99, 92), 1.2, 80), ('black', (34, 34, 33), 2.4, 0), ('green', (86, 98, 74), 1.5, 0), ('soot', (62, 50, 42), .8, 40)): K.paint(k, c, r, .1, 75, me)
    K.fill('sign', (222, 182, 34), 110)
    def tri(d, w, h): d.polygon([(w * .5, h * .07), (w * .96, h * .92), (w * .04, h * .92)], outline=(22, 22, 22), width=6); d.polygon([(w * x, h * y) for x, y in ((.55, .26), (.36, .60), (.49, .60), (.42, .86), (.66, .50), (.52, .50), (.62, .30))], fill=(22, 22, 22))
    K.draw('sign', tri); K.save()


def bolt(m, x, y, z, s=.16, n=(0, -1, 0)):
    """трикутник «блискавка» на дверях (обличчям на -y)"""
    P = [(x - s / 2, y, z), (x + s / 2, y, z), (x, y, z + s * .9)]; face(m, P, n, [Z.uv('sign', *u) for u in ((.02, .07), (.98, .07), (.5, .95))])


def louvre(m, x0, x1, z0, z1, y, paint='blue', n=8):
    """жалюзі: рамка і похилі пластини, лице на -y"""
    face(m, [(x0, y - .012, z0), (x1, y - .012, z0), (x1, y - .012, z1), (x0, y - .012, z1)], (0, -1, 0), [Z.uv('dark', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    for a, b, c, d in ((x0 - .02, x0, z0 - .02, z1 + .02), (x1, x1 + .02, z0 - .02, z1 + .02), (x0, x1, z0 - .02, z0), (x0, x1, z1, z1 + .02)): box(m, a, b, y - .036, y, c, d, paint, .003)
    n = 3 if Z.LOW else n; h = (z1 - z0) / n; q = np.array([0, -h * .75, .018]); q /= np.linalg.norm(q)
    for k in range(n): z = z0 + k * h; face(m, [(x0, y - .034, z), (x1, y - .034, z), (x1, y - .015, z + h * .85), (x0, y - .015, z + h * .85)], (0, -.95, .3), [Z.uv(paint, u, v) for u, v in ((0, .2), ((x1 - x0) / 4, .2), ((x1 - x0) / 4, .8), (0, .8))])


def leaf(m, x0, x1, z0, z1, y, reg='door', paint='blue', hinge=-1, t=.028):
    """стулка: трохи виступає, рамка по краю, завіси з боку hinge"""
    face(m, [(x0, y - t, z0), (x1, y - t, z0), (x1, y - t, z1), (x0, y - t, z1)], (0, -1, 0), [Z.uv(reg, *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    for a, b, c, d in ((x0, x0 + .03, z0, z1), (x1 - .03, x1, z0, z1), (x0, x1, z0, z0 + .03), (x0, x1, z1 - .03, z1)): box(m, a, b, y - t - .006, y, c, d, paint, .003)
    if not Z.LOW:
        xh = x0 - .006 if hinge < 0 else x1 + .006
        for z in (z0 + .22, (z0 + z1) / 2, z1 - .22): pipe(m, [(xh, y - t - .002, z - .06), (xh, y - t - .002, z + .06)], .013, 'steel', 8)


def handle(m, x, y, z, s=1):
    """поворотна ручка зі штоком і вушком замка"""
    if Z.LOW: return
    turn(m, [(.035, 0), (.035, .012), (.018, .018), (.018, .04), (0, .04)], 'steel', (x, y, z), (0, -1, 0), 14); pipe(m, [(x, y - .035, z), (x + s * .10, y - .045, z - .07), (x + s * .13, y - .045, z - .16)], .009, 'steel', 8, bend=.03); box(m, x - .05, x - .02, y - .03, y, z - .14, z - .06, 'steel', .003); box(m, x - .055, x - .015, y - .045, y - .012, z - .19, z - .13, 'zinc', .004)


def insulator(m, at, h=.22, r=.07, ax=(0, 0, 1), reg='ins', skirts=3):
    """прохідний чи штировий ізолятор зі спідницями"""
    if Z.LOW: turn(m, [(r * .8, 0), (r * .7, h), (0, h)], reg, at, ax, 15); return
    P = [(.009, 0), (r * .45, 0)]; s = h * .86 / skirts
    for k in range(skirts): P += [(r * (1 - .10 * k), k * s + s * .25), (r * (1 - .10 * k), k * s + s * .38), (r * .48, k * s + s * .85)]
    P += [(r * .42, h * .9), (r * .42, h), (0, h)]; turn(m, P, reg, at, ax, 18)


def blocks(m, xs, y0, y1, z=.30):
    for x in xs: solid(m, x - .12, x + .12, y0, y1, -.4, z, 'conc', (2.4, 2.4), faces='nsewt')


# ---------------------------------------------------------------- КТП
def cabinet_body(m, w=1.05, d=.5, h=1.75, z=.22):
    """шафа низької напруги: двостулкова, дашок зі звисом"""
    solid(m, -w / 2, w / 2, -d / 2, d / 2, z, z + h, 'cab', (4, 1.0), faces='nsewb')
    for a, b, hg in ((-w / 2 + .03, -.004, -1), (.004, w / 2 - .03, 1)): leaf(m, a, b, z + .05, z + h - .04, -d / 2, 'cab', 'cab', hg, .02)
    box(m, -w / 2 - .035, w / 2 + .035, -d / 2 - .06, d / 2 + .03, z + h, z + h + .035, 'cab', .006); bolt(m, -w * .25, -d / 2 - .024, z + h * .72, .15); handle(m, .05, -d / 2 - .026, z + h * .52)


def cabinet(m):
    for x in (-.38, .38): solid(m, x - .10, x + .10, -.28, .28, -.4, .22, 'conc', (2.4, 2.4))
    cabinet_body(m)
    if not Z.LOW: [pipe(m, [(x, .12, -.2), (x, .12, .24)], .028, 'black', 10) for x in (-.14, -.04, .07)]


def kiosk(m):
    L, D, z0, z1 = 2.10, 1.05, .30, 2.55; T = (2.2, 2.2); blocks(m, (-1.85, -.65, .65, 1.85), -1.12, 1.12, z0 - .08)
    for s in (-1, 1): box(m, -L, L, s * (D - .06) - .05, s * (D - .06) + .05, z0 - .08, z0, 'steel', .006)
    solid(m, -L, L, -D, D, z0, z1, 'kiosk', T, faces='nsewb'); hp = .20; o = .09
    for s in (-1, 1):                                                                        # двосхилий дах зі щипцями
        poly(m, [(s * L, -D, z1), (s * L, D, z1), (s * L, 0, z1 + hp)], (s, 0, 0), 'kiosk', T, (0, 1, 0), (0, 0, 1), (0, -D, z1))
        n = np.array([0, s * hp, D]); n /= np.linalg.norm(n); e = -hp / D * .10; P = [(-L - o, 0, z1 + hp), (L + o, 0, z1 + hp), (L + o, s * (D + .10), z1 + e), (-L - o, s * (D + .10), z1 + e)]
        wallP = [np.array(p) + n * .02 for p in P]; poly(m, wallP, n, 'kiosk', (2.3, 2.3), (1, 0, 0), (0, 1, 0), (-L - o, -D - .1, 0)); poly(m, P, -n, 'kiosk', (2.3, 2.3), (1, 0, 0), (0, 1, 0), (-L - o, -D - .1, 0)); box(m, -L - o, L + o, s * (D + .10) - .012, s * (D + .10) + .012, z1 + e - .07, z1 + e + .025, 'blue', .004)
        for x in (-L - o, L + o): pipe(m, [(x, 0, z1 + hp - .01), (x, s * (D + .10), z1 + e - .015)], .03, 'blue', 8)
    for x in (-1.1, 1.1):
        if not Z.LOW: pipe(m, [(x - .05, 0, z1 + hp), (x - .05, 0, z1 + hp + .10), (x + .05, 0, z1 + hp + .10), (x + .05, 0, z1 + hp)], .012, 'steel', 8, bend=.045)      # вушка для крана
    a, b = z0 + .06, z1 - .07
    for s, yaw in ((-1, 0), (1, math.pi)):                                                   # довгі боки: панелі і двері трансформатора з жалюзі
        g = made(lambda g: ([leaf(g, p, q, a, b, -D, 'door', 'blue', h) for p, q, h in ((-.75, -.004, -1), (.004, .75, 1))], [louvre(g, x - .09, x + .09, z, z + .5, -D - .028) for x in (-.58, -.17, .17, .58) for z in (a + .12, b - .68)],
                             bolt(g, .37, -D - .034, 1.42, .17), handle(g, .07, -D - .034, 1.35), [box(g, x - .02, x + .02, -D - .012, -D, a, b, 'blue', .003) for x in (-1.42, 1.42)]))
        m.tris += moved(g, 0, 0, 0, yaw).tris
    for s in (-1, 1):                                                                        # торці: двостулкові двері
        g = made(lambda g: ([leaf(g, p, q, a, b, -L, 'door', 'blue', h) for p, q, h in ((-.95, -.004, -1), (.004, .95, 1))], bolt(g, .42, -L - .034, 1.42, .17), handle(g, .07, -L - .034, 1.35))); m.tris += moved(g, 0, 0, 0, s * math.pi / 2).tris
    xt = -1.55; tw, td, tz, th = .34, .62, z1 + .02, 1.10; solid(m, xt - tw, xt + tw, -td, td, tz, tz + th, 'kiosk', T, faces='nsew'); box(m, xt - tw - .04, xt + tw + .04, -td - .04, td + .04, tz + th, tz + th + .04, 'blue', .006)   # вежа вводу
    box(m, xt - tw - .02, xt + tw + .02, -td - .02, td + .02, tz + .10, tz + .22, 'blue', .004)
    g = made(lambda g: [louvre(g, x - .09, x + .09, tz + th - .62, tz + th - .40, -tw, n=5) for x in (-.28, .28)])
    for s in (-1, 1): m.tris += moved(g, xt, 0, 0, s * math.pi / 2).tris
    for y in (-.42, 0, .42):
        top = np.array([xt - .42, y, tz + th + .16]); ax = np.array([-.55, 0, .84]); insulator(m, top, .30, .075, ax); pipe(m, [(xt - .28, y, tz + th - .06), tuple(top)], .03, 'blue', 8)        # ввід і розрядник
        insulator(m, (xt + .16, y, tz + th + .04), .30, .06, (0, 0, 1), 'insw', 4)
        if not Z.LOW: pipe(m, [tuple(top + ax * .30), (xt - .30, y, tz + th + .62), (xt + .05, y, tz + th + .55), (xt + .16, y, tz + th + .34)], .008, 'black', 6, bend=.12)
    put(m, cabinet_body, 1.05, .42, 1.75, .28, at=(1.35, -D - .205, 0)); solid(m, .85, 1.85, -D - .42, -D, -.4, .28, 'conc', (2.4, 2.4))
    if not Z.LOW: pipe(m, [(L + .008, .85, .30), (L + .10, .85, .25), (L + .12, .85, -.2)], .010, 'steel', 6, bend=.05); box(m, 1.88, 1.94, -D - .07, -D, -.1, 1.7, 'zinc', .004)


# ---------------------------------------------------------------- опори
def section(a, b, c=.02): return [(-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c)]


def post(m, H, a0, b0, a1, b1, P0=(0, 0, 0), P1=None):
    """залізобетонна стійка: зрізаний брус зі скошеними ребрами від P0 до P1"""
    P0 = np.array(P0, float); P1 = np.array((0, 0, H) if P1 is None else P1, float); d = P1 - P0; L = np.linalg.norm(d); t = d / L; ey = np.cross(t, (1., 0, 0)); ey /= np.linalg.norm(ey); ex = np.cross(ey, t); n = 1 if Z.LOW else 4; V = min(1, L / 7.6); ring = lambda f: [P0 + t * L * f + ex * x + ey * y for x, y in section(a0 + (a1 - a0) * f, b0 + (b1 - b0) * f)]
    for k in range(n):
        A, B = ring(k / n), ring((k + 1) / n)
        for j in range(8):
            q = (j + 1) % 8; nn = np.cross(A[q] - A[j], B[j] - A[j]); nn /= np.linalg.norm(nn); ctr = P0 + t * L * (k + .5) / n; nn = nn if np.dot(nn, (A[j] + A[q]) / 2 - ctr) > 0 else -nn; w = [0, 1, 1.1, 2.1, 2.2, 3.2, 3.3, 4.3, 4.4]; u = lambda i: (w[i] % 1.1) / 1.1
            face(m, [A[j], A[q], B[q], B[j]], nn, [Z.uv('pole', a, v) for a, v in ((w[j] / 4.4, V * k / n), (w[j + 1] / 4.4, V * k / n), (w[j + 1] / 4.4, V * (k + 1) / n), (w[j] / 4.4, V * (k + 1) / n))])
    face(m, ring(1.0), t, [Z.uv('conc', .1 + .01 * i, .1 + .02 * (i % 3)) for i in range(8)])


def arm(m, z, w, xs, b, kind):
    """траверса з кутника на хомуті; ізолятори на штирях xs"""
    y = -b - .035; box(m, -w, w, y - .03, y + .03, z - .035, z + .035, 'steel', .005)
    if not Z.LOW: box(m, -.14, .14, b, b + .02, z - .04, z + .04, 'steel', .004); [pipe(m, [(x, y, z), (x, b + .05, z)], .009, 'steel', 6) for x in (-.125, .125)]; [pipe(m, [(s * w * .72, y, z - .03), (s * .05, -b - .006, z - w * .38)], .012, 'steel', 6) for s in ((-1, 1) if w > .7 else ())]
    for x in xs: pipe(m, [(x, y, z), (x, y, z + .11)], .010, 'steel', 6); insulator(m, (x, y, z + .09), .12 if kind == 'lv' else .20, .042 if kind == 'lv' else .078, reg='insw' if kind == 'lv' else 'ins', skirts=2 if kind == 'lv' else 3)


LV = dict(H=7.6, a=(.085, .120, .075, .082), arms=((7.30, .72, (-.62, -.24, .24, .62)),), kind='lv'); HV = dict(H=8.9, a=(.095, .140, .08, .09), arms=((8.12, .98, (-.90, .90)),), kind='hv')


def tops(C): y = -C['a'][3] - .035; h = .17 if C['kind'] == 'lv' else .25; P = [(x, y, z + h) for z, w, xs in C['arms'] for x in xs]; return P + ([(0, y, C['H'] + .37)] if C['kind'] == 'hv' else [])


def pole(m, C, strut=0, wires=0, sag=.9, lamp=False):
    H = C['H']; post(m, H, *C['a'], (0, 0, -.5)); b = C['a'][3]
    for z, w, xs in C['arms']: arm(m, z, w, xs, b, C['kind'])
    if C['kind'] == 'hv': y = -b - .035; box(m, -.03, .03, y - .02, y + .02, H - .45, H + .12, 'steel', .004); pipe(m, [(0, y, H + .1), (0, y, H + .22)], .011, 'steel', 6); insulator(m, (0, y, H + .19), .20, .078)
    if strut: zt = H - (.75 if C['kind'] == 'lv' else 1.25); post(m, 0, .075, .10, .07, .08, (0, strut, -.35), (0, b + .07, zt)); box(m, -.13, .13, -b - .02, b + .16, zt - .14, zt - .07, 'steel', .005); box(m, -.13, .13, -b - .02, b + .20, zt - .40, zt - .33, 'steel', .005)
    if not Z.LOW: g = lambda z: C['a'][0] + (C['a'][2] - C['a'][0]) * (z + .5) / (H + .5); pipe(m, [(g(-.1) + .003, 0, -.1), (g(H - .5) + .003, 0, H - .5)], .005, 'steel', 5, caps=False); [box(m, g(z) - .004, g(z) + .012, -.014, .014, z, z + .02, 'steel', .002) for z in (.6, 2.0, 3.6, 5.2)]; P = C['a'][1]; face(m, [(-.06, -P * .93, 2.2), (.06, -P * .93, 2.2), (.06, -P * .93, 2.36), (-.06, -P * .93, 2.36)], (0, -1, 0), [Z.uv('tag', *u) for u in ((.1, .1), (.9, .1), (.9, .9), (.1, .9))]); bolt(m, 0, -P * .93 - .004, 2.225, .10)
    if lamp:
        pipe(m, [(.06, 0, 6.2), (.5, 0, 6.75), (1.35, 0, 6.95)], .024, 'zinc', 10, bend=.5); box(m, -.11, .11, -.12, .12, 6.1, 6.16, 'steel', .004)
        Q = [(0, 0), (.075, .02), (.11, .10), (.11, .36), (.07, .52), (0, .55)]; g = made(turn, Q, 'insw', axis=(1, 0, 0), n=18, hard=50); m.tris += moved(g, 1.25, 0, 6.97, 0, -.12).tris; g = made(turn, [(0, 0), (.07, .03), (.08, .14), (.06, .25), (0, .28)], 'lamp', axis=(1, 0, 0), n=14, hard=60); m.tris += moved(g, 1.42, 0, 6.91, 0, -.12).tris
    if wires:
        n = 4 if Z.LOW else 12; r = .010 if Z.LOW else .0075
        for x, y, z in tops(C): pipe(m, [(x, y + wires * t, z - sag * 4 * t * (1 - t)) for t in np.linspace(0, 1, n + 1)], r, 'black', 4, bend=.01, caps=False)


# ---------------------------------------------------------------- дизельна
def diesel(m):
    X, Y, H = 2.7, 2.1, 3.0; T = (4.0, 4.0); gw, gh = 1.9, 2.25; gx = -.95; dx, dw, dh = 1.65, .86, 2.05; t = .12
    wall(m, (-X, -Y, -.5), (1, 0, 0), 2 * X, .75, 'conc', (2.4, 2.4), holes=[(X + gx - gw / 2, X + gx + gw / 2, .5, .75), (X + dx - dw / 2, X + dx + dw / 2, .5, .75)])
    wall(m, (-X, -Y, .25), (1, 0, 0), 2 * X, H - .25, 'brick', T, holes=[(X + gx - gw / 2, X + gx + gw / 2, 0, gh - .25), (X + dx - dw / 2, X + dx + dw / 2, 0, dh - .25)])
    for x, w, h, reg, two in ((gx, gw, gh, 'gate', 1), (dx, dw, dh, 'gate', 0)):
        for s in (-1, 1): wall(m, (x + s * w / 2, -Y, 0), (0, 1, 0), t, h, 'brick', T, n=(-s, 0, 0))
        wall(m, (x - w / 2, -Y, h), (1, 0, 0), w, t, 'conc', (2.4, 2.4), dv=(0, 1, 0), n=(0, 0, -1)); L = [(x - w / 2 + .03, x - .004, -1), (x + .004, x + w / 2 - .03, 1)] if two else [(x - w / 2 + .03, x + w / 2 - .03, 1)]
        for a, b, hg in L: leaf(m, a, b, .04, h - .03, -Y + t, reg, 'green', hg)
        solid(m, x - w / 2 - .2, x + w / 2 + .2, -Y - .02, -Y + .05, h, h + .20, 'conc', (2.4, 2.4), faces='nsewt')
        handle(m, x + .10 if two else x - w / 2 + .12, -Y + t - .034, 1.1); bolt(m, x + (.45 if two else 0), -Y + t - .034, 1.55, .18)
    if not Z.LOW: [louvre(m, gx + s * .48 - .25, gx + s * .48 + .25, .30, .62, -Y + t - .028, 'green', 6) for s in (-1, 1)]
    for o, d, L in (((X, -Y), (0, 1, 0), 2 * Y), ((X, Y), (-1, 0, 0), 2 * X), ((-X, Y), (0, -1, 0), 2 * Y)): wall(m, (*o, -.5), d, L, .75, 'conc', (2.4, 2.4)); wall(m, (*o, .25), d, L, H - .25, 'brick', T)
    solid(m, -X - .22, X + .22, -Y - .22, Y + .22, H, H + .16, 'conc', (2.4, 2.4), faces='nsewb'); wall(m, (-X - .22, -Y - .22, H + .16), (1, 0, 0), 2 * X + .44, 2 * Y + .44, 'roof', (3, 3), dv=(0, 1, 0)); [box(m, *b, H + .14, H + .19, 'zinc', .006) for b in ((-X - .25, X + .25, -Y - .25, -Y - .21), (-X - .25, X + .25, Y + .21, Y + .25), (-X - .25, -X - .21, -Y - .21, Y + .21), (X + .21, X + .25, -Y - .21, Y + .21))]
    wall(m, (gx - 1.4, -Y - 1.6, .04), (1, 0, 0), 2.8, 1.6, 'slab', (3, 3), dv=(0, 1, 0)); wall(m, (gx - 1.4, -Y - 1.6, -.3), (1, 0, 0), 2.8, .34, 'conc', (2.4, 2.4)); [wall(m, (gx + s * 1.4, -Y - 1.6, -.3), (0, 1, 0), 1.6, .34, 'conc', (2.4, 2.4), n=(s, 0, 0)) for s in (-1, 1)]
    for x in (gx - .55, gx + .55):                                                           # вихлопи з глушниками над дахом
        pipe(m, [(x, Y - .02, 2.35), (x, Y + .42, 2.35), (x, Y + .42, 2.75)], .05, 'soot', 14, bend=.12); turn(m, [(.05, 0), (.13, .05), (.13, .85), (.05, .92)], 'soot', (x, Y + .42, 2.70), n=22, rep=1); pipe(m, [(x, Y + .42, 3.6), (x, Y + .42, 4.35), (x, Y + .60, 4.50)], .045, 'soot', 14, bend=.10)
        box(m, x - .12, x + .12, Y, Y + .025, 2.23, 2.47, 'steel', .004); box(m, x - .03, x + .03, Y + .1, Y + .44, 3.00, 3.04, 'steel', .004)
    louv = made(lambda g: (louvre(g, -.55, .55, 1.15, 2.15, -X, 'green', 12), louvre(g, 1.0, 1.6, 1.15, 1.75, -X, 'green', 8))); m.tris += moved(louv, 0, 0, 0, math.pi / 2).tris        # решітка радіатора на сході
    tx, tz, r = -X - .75, 1.25, .42                                                          # бак пального на підставці біля західної стіни
    turn(m, [(0, -.86), (.18, -.85), (.32, -.80), (r - .02, -.70), (r, -.62), (r, .62), (r - .02, .70), (.32, .80), (.18, .85), (0, .86)], 'kiosk', (tx, .5, tz), (0, 1, 0), 30, 50)
    for y in (0, 1.0):
        for s in (-1, 1): box(m, tx + s * .34 - .03, tx + s * .34 + .03, y - .03, y + .03, -.02, tz - .22, 'steel', .004)
        box(m, tx - .40, tx + .40, y - .035, y + .035, tz - .46, tz - .38, 'steel', .004)
        if not Z.LOW: turn(m, [(r + .004, -.025), (r + .008, -.02), (r + .008, .02), (r + .004, .025)], 'steel', (tx, y, tz), (0, 1, 0), 28)
    solid(m, tx - .55, tx + .55, -.45, 1.45, -.3, .05, 'slab', (3, 3))
    if not Z.LOW:
        pipe(m, [(tx, -.1, tz + r - .02), (tx, -.1, tz + r + .12)], .06, 'steel', 14); turn(m, [(.08, 0), (.08, .03), (0, .03)], 'steel', (tx, -.1, tz + r + .12), n=16); pipe(m, [(tx, .9, tz + r - .02), (tx, .9, tz + r + .45), (tx + .12, .9, tz + r + .45), (tx + .12, .9, tz + r + .36)], .014, 'zinc', 8, bend=.04)
        pipe(m, [(tx, .5, tz - r + .02), (tx, .5, .62), (-X + .02, .5, .62)], .016, 'steel', 8, bend=.05); turn(m, [(.03, -.03), (.03, .03)], 'steel', (tx + .3, .5, .62), (1, 0, 0), 12); pipe(m, [(tx + .3, .5, .62), (tx + .3, .5, .72)], .006, 'steel', 6); turn(m, [(.045, 0), (.045, .012), (0, .012)], 'steel', (tx + .3, .5, .72), n=12)
        pipe(m, [(.30, -Y - .02, 2.62), (.30, -Y - .20, 2.68), (.30, -Y - .30, 2.62)], .014, 'zinc', 8, bend=.05); turn(m, [(0, -.16), (.06, -.15), (.075, -.08), (.06, -.02)], 'lamp', (.30, -Y - .30, 2.62), n=14); turn(m, [(.05, -.04), (.17, -.08), (.16, -.06), (.05, .02), (0, .025)], 'green', (.30, -Y - .30, 2.62), n=18, hard=50)
        pipe(m, [(X + .03, -1.75, -.2), (X + .03, -1.75, 2.7)], .030, 'zinc', 10); [box(m, X, X + .07, -1.80, -1.70, z, z + .03, 'steel', .003) for z in (.6, 1.5, 2.4)]
        pipe(m, [(-X + .25, Y + .05, -.1), (-X + .25, Y + .05, H - .02)], .045, 'zinc', 12)


# ---------------------------------------------------------------- кабельна мережа
def pit(m):
    """кабельний колодязь: бетонна горловина з чавунною кришкою"""
    turn(m, [(.50, -.3), (.50, .12), (.46, .16), (.36, .16)], 'conc', n=30, rep=2); turn(m, [(.36, .16), (.36, .185), (.335, .185), (.335, .17)], 'steel', n=30); n = 10 if Z.LOW else 30
    Z.cap(m, [np.array([.335 * math.cos(q), .335 * math.sin(q), .172]) for q in np.linspace(0, 2 * math.pi, n, endpoint=False)], (0, 0, 1), lambda p, n, c: Z.uv('iron', .5 + p[0] / .72, .5 + p[1] / .72))
    if not Z.LOW: [pipe(m, [(s * .2, -.05, .172), (s * .2, -.05, .186), (s * .2, .05, .186), (s * .2, .05, .172)], .008, 'steel', 6, bend=.012) for s in (-1, 1)]


def pit_double(m):
    """камера з двостулковим сталевим люком на бетонній плиті"""
    solid(m, -.95, .95, -.70, .70, -.3, .20, 'slab', (3, 3))
    for s in (-1, 1):
        a, b = sorted((s * .012, s * .62)); face(m, [(a, -.45, .235), (b, -.45, .235), (b, .45, .235), (a, .45, .235)], (0, 0, 1), [Z.uv('iron', u, v) for u, v in ((0, 0), (.68, 0), (.68, 1), (0, 1))]); [box(m, *q, .20, .242, 'steel', .003) for q in ((a, b, -.47, -.45), (a, b, .45, .47), (b if s > 0 else a - .02, b + .02 if s > 0 else a, -.47, .47), (a, a + .02, -.45, .45))]
        if not Z.LOW: [pipe(m, [(s * .64, y - .06, .235), (s * .64, y + .06, .235)], .014, 'steel', 8) for y in (-.28, .28)]; pipe(m, [(s * .16, -.07, .235), (s * .16, -.07, .28), (s * .16, .07, .28), (s * .16, .07, .235)], .008, 'steel', 6, bend=.02)


def marker(m):
    """пікет кабельної траси: бетонний стовпчик із жовтою табличкою"""
    post(m, .95, .075, .075, .06, .06, (0, 0, -.2), (0, 0, .95)); box(m, -.085, .085, -.078, -.066, .66, .84, 'steel', .002); face(m, [(-.082, -.0795, .663), (.082, -.0795, .663), (.082, -.0795, .837), (-.082, -.0795, .837)], (0, -1, 0), [Z.uv('tag', *u) for u in ((.1, .1), (.9, .1), (.9, .9), (.1, .9))]); bolt(m, 0, -.081, .675, .14)


def trench(m):
    """кабельний лоток 6 м: бортики і ряд кришок, одна трохи зсунута"""
    r = np.random.default_rng(4)
    for s in (-1, 1): solid(m, *sorted((s * .34, s * .44)), -3, 3, -.2, .07, 'conc', (2.4, 2.4))
    for k in range(12): d = r.normal(0, .006); w = .003 * r.integers(0, 5); y = -3 + k * .5; put(m, solid, -.37, .37, .006, .494, 0, .06, 'slab', (3, 3), off=(k * .73 % 2, k * .41 % 1), at=(d, y, .072 + w), yaw=.10 if k == 8 else r.normal(0, .006), roll=0)


def light(path, p, d=(0, -1, 0), c='1.0\t0.88\t0.66', s=22):
    """нічне світло ліхтаря: промінь униз"""
    f = object_path(path + '.obj'); t = open(f).read().split('\n')
    i = [k for k, q in enumerate(t) if q.startswith('ATTR_LOD')]; a = ['LIGHT_SPILL_CUSTOM\t%g\t%g\t%g\t%s\t1.0\t%g\t%g\t%g\t%g\t0.35' % (*p, c, s, *d)]
    for k in reversed(i): t[k + 1:k + 1] = a
    open(f, 'w').write('\n'.join(t))


if __name__ == '__main__':
    textures(); H = ('GLOBAL_no_blend\t0.5',); N, F = (False, 0, 180), 2500; big = (N, (True, 180, F)); small = ((False, 0, 80), (True, 80, 600)); P = 'power/'
    K.export(P + 'transformer_kiosk', kiosk, big, H); K.export(P + 'switch_cabinet', cabinet, small, H); K.export(P + 'diesel_house', diesel, big, H)
    for n, C, L, st in (('lv', LV, 40, 2.6), ('10kv', HV, 60, 3.1)):
        sag = .75 if n == 'lv' else 1.1; K.export(P + 'pole_%s' % n, pole, big, H, C=C); K.export(P + 'pole_%s_strut' % n, pole, big, H, C=C, strut=st); K.export(P + 'pole_%s_wires_%dm' % (n, L), pole, big, H, C=C, wires=L, sag=sag); K.export(P + 'pole_%s_strut_wires_%dm' % (n, L), pole, big, H, C=C, strut=st, wires=L, sag=sag)
    K.export(P + 'pole_lv_lamp', pole, big, H, C=LV, lamp=True); K.export(P + 'pole_lv_lamp_wires_40m', pole, big, H, C=LV, lamp=True, wires=40, sag=.75)
    for q in ('pole_lv_lamp', 'pole_lv_lamp_wires_40m'): light(P + q, (1.56, 6.80, 0))
    light(P + 'diesel_house', (.30, 2.42, 2.40), s=12)
    K.export(P + 'cable_pit_round', pit, small, H); K.export(P + 'cable_pit_double', pit_double, small, H); K.export(P + 'cable_marker', marker, small, H); K.export(P + 'cable_trench_6m', trench, small, H)
