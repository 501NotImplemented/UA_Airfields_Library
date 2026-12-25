"""Пускова установка 5П73 комплексу С-125 (vehicles/s125_launcher_*) і земляний вал позиції (earthworks/sam_revetment_*).

Форма - за фото Wikimedia Commons: Rear / Forward view of S-125 launcher 5P73 in Perm, ZRK S-125M1 2005/2007/2008 G1, Polish S-125 Neva-Pechora SAM
system, Newa NTW 9 93. Ракета 5В27: довжина 6,09 м, діаметр 0,375 м, прискорювач 0,55 м - armyrecognition.com та en.missilery.info.
Припущення: розмірів самої пускової в джерелах нема, їх знято з фото за ракетою (похибка до 10 %). Вал узагальнений, без прив'язки до
чинних позицій. Написів, номерів і емблем немає.
Осі: x праворуч, y вперед (куди дивляться ракети), z вгору. Запуск: python make_s125.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
from airframe import Skin, soft
from asset_kit import Kit, Mesh, face, moved, sheet, turn, wall
from make_ordnance import fin
from make_stand_equipment import box, pipe

REG = {'cabL': (0, 0, 1024, 256), 'cabR': (1024, 0, 1024, 256), 'cabE': (0, 256, 400, 256), 'roof': (400, 256, 624, 256), 'arm': (1024, 256, 1024, 110), 'plate': (1024, 370, 512, 142), 'disc': (1540, 370, 508, 142),
       'missile': (0, 512, 2048, 256), 'fin': (0, 768, 512, 180), 'cream': (516, 768, 256, 64), 'steel': (776, 768, 512, 40), 'dark': (776, 812, 64, 64), 'black': (0, 952, 2048, 30), 'camo': (0, 984, 2048, 40), 'lred': (844, 812, 64, 64)}
K = Kit('s125', REG, 2048, 1024, ('camo', 'black'), 125)
OLIVE = (78, 84, 50); ML = 6.09
X4 = (-2.25, -.95, .95, 2.25); PY, PZ = 1.0, 2.0                                               # вісь хитання напрямних


def textures():
    import make_p37 as P
    P.K, P.REG = K, REG                                                                       # борти шаф малює той самий маляр, що й кабіну П-37
    P.side('cabL', 2.9, .78, OLIVE, [], [(.12, .62, .10, .66), (.72, 1.20, .30, .62), (1.28, 1.74, .10, .66), (1.84, 2.32, .10, .66)], [], [(2.46, 2.80, .22, .56)], (.67, 1.24, 1.79, 2.38))
    P.side('cabR', 2.9, .78, OLIVE, [], [(.40, .95, .10, .66), (1.05, 1.60, .10, .66), (1.72, 2.20, .25, .60), (2.30, 2.80, .10, .66)], [], [(.08, .32, .22, .56)], (.36, 1.0, 1.66, 2.25))
    P.side('cabE', 1.1, .78, OLIVE, [], [(.10, .50, .10, .66)], [], [(.60, 1.0, .20, .60)], (.55,)); P.side('roof', 2.9, 1.1, OLIVE, [], [(.3, 1.2, .2, .9), (1.6, 2.6, .2, .9)], [], [], (1.4,))
    P.side('arm', 3.9, .34, OLIVE, [], [], [], [], (.9, 1.9, 2.9)); S = Skin(K, 'arm'); w, h = REG['arm'][2:]; u, v = np.meshgrid((np.arange(w) + .5) / w * 3.9, .34 - (np.arange(h) + .5) / h * .34)
    for c in np.arange(1.75, 3.75, .24):                                                      # вікна полегшення
        d = np.hypot(np.maximum(np.abs(u - c) - .035, 0), v - .17) - .052; S.area(soft(-d, .006), (20, 21, 17), 12); S.line(d - .012, .006, .25, -1.4)
    K.paint('plate', np.array(OLIVE) * .9, 2.0, .14, 60, 0, .1); K.paint('disc', np.array(OLIVE) * .95, 2.1, .16, 60, 0, .1); K.lines('disc', (), (.18, .62), 2, .7, 1.5, 12)
    K.paint('camo', OLIVE, 2.2, .07, 75, 0, .2); K.paint('black', (42, 42, 38), 2.4, .06, 50); K.paint('steel', (132, 132, 128), 2, .05, 130, 130); K.fill('dark', (15, 15, 14), 8); K.fill('lred', (160, 30, 24), 120)
    K.paint('fin', (110, 116, 118), 2.9, .02, 110, 20); K.lines('fin', (.06, .94), (.08, .92), 2, .75, 1.2, 14); K.paint('cream', (206, 203, 186), 2.9, .03, 110)
    K.fill('missile', (96, 102, 105), 115, 10, .012, .025); S = Skin(K, 'missile'); w, h = REG['missile'][2:]; s, t = np.meshgrid((np.arange(w) + .5) / w * ML, (np.arange(h) + .5) / h * 1.18)
    S.area(((s > .46) & (s < 1.60)).astype(float), (207, 204, 188), 110, 0); S.area(((s > 1.86) & (s < 2.92)).astype(float), (203, 202, 190), 110, 0); S.area((s > 5.72).astype(float), (112, 112, 106), 90)
    for q in (.46, .78, 1.18, 1.60, 1.74, 1.86, 2.20, 2.92, 3.35, 3.82, 4.12, 4.66, 5.20, 5.72): S.line(s - q, .004, .5, 2); S.rivets(s - q - .016, t, .05, .004, .25)
    for q in (.0, .295, .59, .885):                                                           # лючки й чорні риски стиковки, без тексту
        for a, b in ((.90, 1.08), (2.40, 2.62), (3.46, 3.66), (4.20, 4.40)): d = np.maximum(np.abs(s - (a + b) / 2) - (b - a) / 2, np.abs((t - q + .59 - .15) % 1.18 - .59) - .05); S.line(d, .004, .5, 1.6)
        for a in (.62, 1.40, 2.05, 2.80): S.area(soft(.004 - np.abs((t - q + .59 - .15) % 1.18 - .59), .003) * (np.abs(s - a) < .06), (30, 30, 30))
    S.dirt(np.clip(K.n('missile', 40, 8) * .06 + .02, 0, .2), (110, 104, 90)); S.area(soft(.06 - s, .08) * .5, (60, 56, 50)); K.save()


# ---------------------------------------------------------------- ракета: вісь уздовж y, зріз сопла в нулі
def missile(m):
    lo = Z.LOW; n = 40
    ring = [(.275, 0), (.275, 1.58), (.262, 1.60), (.205, 1.74), (.1875, 1.76), (.1875, 4.12)]; nose = [(.1875 * (1 - ((s - 4.12) / 1.97) ** 1.75) + .004, s) for s in np.linspace(4.12, ML, 4 if lo else 12)[1:]]
    P = ring + nose; tot = 0; L = [0]
    for a, b in zip(P, P[1:]): tot += math.hypot(b[0] - a[0], b[1] - a[1]); L.append(tot)
    k0 = len(m.tris); turn(m, P, 'missile', (0, 0, 0), (0, 1, 0), n, 20)
    x, y, w, h = REG['missile']; f = lambda c: Z.uv('missile', min(max(c[0][1] / ML, 0), 1), 0)[0]                                 # текстура за довжиною ракети, а не за твірною
    for i in range(k0, len(m.tris)): m.tris[i] = tuple((p, nn, (f((p,)), uu[1])) for p, nn, uu in m.tris[i])
    turn(m, [(0, .26), (.10, .24), (.235, .02), (.25, 0), (.275, 0)][::-1] if False else [(.10, .30), (.25, .0)], 'dark', (0, 0, 0), (0, 1, 0), n)
    q = 10 if lo else n                                                                       # сопло зсередини
    for i in range(q):
        a, b = 2 * math.pi * i / q, 2 * math.pi * (i + 1) / q; D = lambda t, r, yy: np.array([r * math.cos(t), yy, r * math.sin(t)])
        Z.add_tri(m, [D(a, .25, 0), D(b, .25, 0), D(b, .09, .34)], [(-math.cos(a), -.5, -math.sin(a)), (-math.cos(b), -.5, -math.sin(b)), (-math.cos(b), -.5, -math.sin(b))], [Z.uv('steel', .5, .5)] * 3); Z.add_tri(m, [D(a, .25, 0), D(b, .09, .34), D(a, .09, .34)], [(-math.cos(a), -.5, -math.sin(a)), (-math.cos(b), -.5, -math.sin(b)), (-math.cos(a), -.5, -math.sin(a))], [Z.uv('steel', .5, .5)] * 3)
        face(m, [D(a, .25, 0), D(b, .25, 0), D(b, .275, 0), D(a, .275, 0)], (0, -1, 0), [Z.uv('black', .5, .5)] * 4)
    face(m, [(.10 * math.cos(2 * math.pi * i / q), .32, .10 * math.sin(2 * math.pi * i / q)) for i in range(q)], (0, -1, 0), [Z.uv('dark', .5, .5)] * q)
    for j in range(4):
        t = math.pi / 4 + j * math.pi / 2
        fin(m, [(.272, .46), (.272, 1.20), (.90, 1.20), (.90, .46)], t, .030, 'fin', .012)     # стабілізатори прискорювача
        fin(m, [(.185, 1.95), (.185, 3.02), (.60, 2.34), (.60, 1.98)], t, .022, 'fin', .012)   # крила
        fin(m, [(.185, 1.66), (.185, 1.90), (.37, 1.80), (.37, 1.66)], t, .016, 'fin', .006)   # елерони
        fin(m, [(.150, 4.36), (.135, 4.72), (.42, 4.50), (.42, 4.38)], t, .014, 'fin', .006)   # рулі
        if not lo:
            c, s = math.cos(t + math.pi / 4), math.sin(t + math.pi / 4); pipe(m, [(.193 * c, 2.05, .193 * s), (.196 * c, 4.05, .196 * s)], .020, 'cream', 8)          # кабельні гаргроти
            c, s = math.cos(t), math.sin(t); pipe(m, [(.285 * c, .40, .285 * s), (.285 * c, .48, .285 * s)], .022, 'steel', 8); pipe(m, [(.285 * c, 1.18, .285 * s), (.285 * c, 1.25, .285 * s)], .022, 'steel', 8)
    turn(m, [(.012, ML - .02), (.010, ML + .12), (0, ML + .16)], 'steel', (0, 0, 0), (0, 1, 0), 10)


# ---------------------------------------------------------------- пускова
def arm(m):
    """напрямна в осях: y уздовж, z від ракети вниз/вгору, вісь хитання в нулі"""
    lo = Z.LOW; W = .13; A, B = -1.50, 2.40; pts = [(A, -.10), (A + .25, -.17), (.95, -.17), (B, -.05), (B, .13), (A, .13)]
    for s in (-1, 1): face(m, [(s * W, y, z) for y, z in pts], (s, 0, 0), [Z.uv('arm', (y - A) / (B - A), (z + .17) / .30) for y, z in pts])
    for (ya, za), (yb, zb) in zip(pts, pts[1:] + pts[:1]): n = np.array([0, zb - za, -(yb - ya)]); n = n / np.linalg.norm(n); n = n if n @ (0, (ya + yb) / 2 - .4, (za + zb) / 2) > 0 else -n; face(m, [(-W, ya, za), (W, ya, za), (W, yb, zb), (-W, yb, zb)], n, [Z.uv('plate', *q) for q in ((0, 0), (.3, 0), (.3, 1), (0, 1))])
    for s in (-1, 1):
        box(m, s * .085 - .022, s * .085 + .022, -1.1, B + .05, .13, .185, 'camo', .006)        # рейки
        box(m, s * (W + .012) - .012, s * (W + .012) + .012, A + .05, B - .05, .095, .13, 'camo', .004); box(m, s * (W + .012) - .012, s * (W + .012) + .012, A + .25, .95, -.17, -.14, 'camo', .004)
    for s in (-1, 1): pipe(m, [(s * .08, B - .05, .0), (s * .15, B + .32, .03), (s * .15, B + .40, .25)], .042, 'camo', 8, bend=.05)                        # вилка попереду
    pipe(m, [(-.15, B + .36, .14), (.15, B + .36, .14)], .030, 'camo', 8)
    turn(m, [(0, -.20), (.10, -.20), (.12, -.17), (.12, .17), (.10, .20), (0, .20)], 'camo', (0, 0, -.02), (1, 0, 0), 20, 40)
    for y, h in ((-1.05, .13), (-.15, .14), (.62, .24), (1.95, .25)): box(m, -.05, .05, y - .06, y + .06, .17, .17 + h, 'black', .01)                        # бугелі під ракетою
    if lo: return
    for y in (-.6, .35, 1.3): box(m, W, W + .07, y - .13, y + .13, -.09, .06, 'camo', .012)
    pipe(m, [(-W - .03, A + .2, -.05), (-W - .03, 1.6, -.03)], .014, 'black', 6); pipe(m, [(-W - .03, A + .2, .0), (-W - .03, 1.2, .0)], .011, 'black', 6)


def base(m):
    lo = Z.LOW; n = 14; a = [2 * math.pi * (i + .5) / n for i in range(n)]; prof = [(1.95, 0), (1.95, .07), (1.62, .20), (.78, .47), (.55, .50), (0, .50)]
    for (ra, za), (rb, zb) in zip(prof, prof[1:]):
        for p, q in zip(a, a[1:] + [a[0] + 2 * math.pi]):
            c = (p + q) / 2; N = np.array([math.cos(c) * (zb - za), math.sin(c) * (zb - za), ra - rb]); N /= np.linalg.norm(N); P = [(ra * math.cos(p), ra * math.sin(p), za), (ra * math.cos(q), ra * math.sin(q), za), (rb * math.cos(q), rb * math.sin(q), zb), (rb * math.cos(p), rb * math.sin(p), zb)]
            face(m, P if rb else P[:3], N, [Z.uv('disc', *e) for e in (((0, 0), (.5, 0), (.42, 1), (.08, 1)) if rb else ((0, 0), (.5, 0), (.25, .8)))])
    if not lo:
        for i, p in enumerate(a):
            c, s = math.cos(p), math.sin(p); pipe(m, [(1.93 * c, 1.93 * s, .09), (1.62 * c, 1.62 * s, .215), (.80 * c, .80 * s, .48)], .016, 'camo', 6, bend=.02)      # петлі стулок
            for k in (1, 2, 3):                                                               # замки по краю
                t = p + 2 * math.pi / n * k / 4; ra = 1.95 * math.cos(math.pi / n) / math.cos((k / 4 - .5) * 2 * math.pi / n); b = Mesh(); box(b, ra - .16, ra + .035, -.03, .03, .03, .12, 'camo', .01); box(b, ra - .30, ra - .16, -.02, .02, .10, .17, 'black', .006); m.tris += moved(b, yaw=t).tris
            t = p + math.pi / n; b = Mesh(); pipe(b, [(1.30, -.10, .29), (1.30, -.10, .36), (1.30, .10, .36), (1.30, .10, .29)], .012, 'camo', 6, bend=.03); m.tris += moved(b, yaw=t).tris
    for t in (math.pi / 2, -math.pi / 2):                                                     # клинові коробки з отворами
        b = Mesh(); box(b, 1.02, 1.80, -.42, .42, .13, .40, 'camo', .02)
        if not lo: [turn(b, [(.055, 0), (.055, .006), (0, .0061)], 'dark', (1.80, y, .28), (1, 0, 0), 14) for y in (-.27, -.09, .09, .27)]
        m.tris += moved(b, yaw=t).tris
    turn(m, [(.48, .50), (.48, .58), (.34, .62), (.34, .84), (.52, .88), (.56, .92), (.56, 1.0)], 'plate', n=36)
    for t in (math.pi / 4, 3 * math.pi / 4, 5 * math.pi / 4, 7 * math.pi / 4): c, s = .78 * math.cos(t), .78 * math.sin(t); turn(m, [(.17, .44), (.17, .50), (.10, .52), (.10, .78), (.065, .80), (.065, .98)], 'camo', (c, s, 0), n=18); box(m, c - .12, c + .12, s - .12, s + .12, .97, 1.02, 'camo', .01)


def frame(m, e):
    """поворотна частина: платформа, ферма з осями, шафи апаратури, торсійна труба"""
    lo = Z.LOW; box(m, -.62, .62, -2.35, 1.05, .98, 1.10, 'camo', .02)
    for s in (-1, 1): box(m, s * .55 - .05, s * .55 + .05, -2.6, 1.1, .92, 1.12, 'camo', .015)
    yb, yf = PY - .14, PY + .14; zt, zl = PZ - .25, PZ - .62
    for y in (yb, yf):                                                                        # верхній пояс: ґратчаста балка між напрямними
        box(m, -2.55, 2.55, y - .035, y + .035, zt - .06, zt + .04, 'camo', .012); box(m, -2.55, 2.55, y - .035, y + .035, zl - .05, zl + .05, 'camo', .012); xs = np.linspace(-2.5, 2.5, 9 if lo else 21)
        for i, (a, b) in enumerate(zip(xs, xs[1:])): pipe(m, [(a, y, (zt, zl)[i % 2]), (b, y, (zl, zt)[i % 2])], .032, 'camo', 8)
        for s in (-1, 1):
            pipe(m, [(s * 2.35, y, zl), (s * .55, y - .0, 1.05)], .045, 'camo', 12); pipe(m, [(s * 1.35, y, zl), (s * .55, y, 1.05)], .035, 'camo', 10); pipe(m, [(s * .25, y, zl), (s * .58, y, 1.05)], .035, 'camo', 10)
    for s in (-1, 1): pipe(m, [(s * 2.3, yb, zl), (s * .58, -.25, 1.10)], .035, 'camo', 10); pipe(m, [(s * 1.2, yb, zt), (s * .52, -.35, 1.72)], .030, 'camo', 10)
    if not lo:
        for x in xs[::2]: box(m, x - .03, x + .03, yb, yf, zt - .03, zt + .02, 'camo', .006); box(m, x - .03, x + .03, yb, yf, zl - .02, zl + .03, 'camo', .006)
    for x in X4:                                                                              # щоки осей хитання
        for s in (-1, 1):
            u = x + s * .20; P = [(yb - .05, zl - .02), (yf + .05, zl - .02), (yf + .05, zt), (PY + .12, PZ + .10), (PY - .12, PZ + .10), (yb - .05, zt)]
            for g in (-1, 1): face(m, [(u + g * .018, y, z) for y, z in P], (g, 0, 0), [Z.uv('plate', .1 + (y - yb), (z - zl) / .8) for y, z in P])
            for (ya, za), (yc, zc) in zip(P, P[1:] + P[:1]): n = np.array([0, zc - za, -(yc - ya)]); n = n / np.linalg.norm(n); n = n if n @ (0, (ya + yc) / 2 - PY, (za + zc) / 2 - PZ + .2) > 0 else -n; face(m, [(u - .018, ya, za), (u + .018, ya, za), (u + .018, yc, zc), (u - .018, yc, zc)], n, [Z.uv('camo', .1, .5)] * 4)
            turn(m, [(.085, 0), (.085, .03), (.05, .045), (0, .045)], 'steel', (u + s * .015, PY, PZ), (s, 0, 0), 18)
    turn(m, [(.075, -2.2), (.075, 2.2)], 'camo', (0, PY, PZ), (1, 0, 0), 18)                  # спільний вал
    L, W, H, z0, y1 = 2.9, 1.1, .78, 1.12, -.12; y0 = y1 - L; x = W / 2                        # шафи
    wall(m, (-x, y1, z0), (0, -1, 0), L, H, 'cabL', (L, H)); wall(m, (x, y0, z0), (0, 1, 0), L, H, 'cabR', (L, H)); wall(m, (-x, y0, z0), (1, 0, 0), W, H, 'cabE', (W, H)); wall(m, (x, y1, z0), (-1, 0, 0), W, H, 'cabE', (W, H)); wall(m, (x, y0, z0 + H), (0, 1, 0), L, W, 'roof', (L, W), dv=(-1, 0, 0), n=(0, 0, 1)); wall(m, (-x, y0, z0), (0, 1, 0), L, W, 'plate', (L, W), dv=(1, 0, 0), n=(0, 0, -1))
    for s in (-1, 1):
        for z in (z0, z0 + H): pipe(m, [(s * x, y0, z), (s * x, y1, z)], .022, 'camo', 8)
        for y in (y0, y1): pipe(m, [(s * x, y, z0), (s * x, y, z0 + H)], .022, 'camo', 8)
        b = s * .27; box(m, b - .23, b + .23, y0 - .34, y0, z0 + .14, z0 + H - .06, 'camo', .03)                         # задні блоки з жалюзі
        if not lo:
            for k in range(8): box(m, b - .16, b + .16, y0 - .352, y0 - .338, z0 + .24 + k * .05, z0 + .265 + k * .05, 'black', .003)
            for y in (y0 + .2, y0 + 1.5, y1 - .3): turn(m, [(.07, 0), (.07, .04), (.04, .05), (.04, .09), (0, .09)], 'camo', (s * x, y, z0 + .02), (s, 0, 0), 14)
    for y in (y0, y1): pipe(m, [(-x, y, z0 + H), (x, y, z0 + H)], .022, 'camo', 8); pipe(m, [(-x, y, z0), (x, y, z0)], .022, 'camo', 8)
    zz = z0 + H + .20; turn(m, [(.07, .25), (.10, .22), (.10, -2.1), (.15, -2.12), (.15, -2.7), (.19, -2.72), (.19, -3.15), (.12, -3.2), (0, -3.2)][::-1], 'camo', (0, 0, zz), (0, 1, 0), 24, 30)        # зрівноважувач
    for y in (-.30, -1.5, -2.55): box(m, -.16, .16, y - .06, y + .06, z0 + H, zz, 'camo', .01)
    pipe(m, [(0, .22, zz), (0, PY - .05, PZ + .17)], .035, 'steel', 10); box(m, -.05, .05, PY - .07, PY + .07, PZ, PZ + .22, 'camo', .01)
    if not lo:
        for s in (-1, 1): pipe(m, [(s * .13, -.1, zz), (s * .13, -2.1, zz)], .018, 'camo', 8)
        for i in range(5): pipe(m, [(-.3 + i * .15, y1, z0 + .3), (-.3 + i * .15, y1 + .25, z0 + .18), (-.45 + i * .22, PY - .16, zl + .05)], .014, 'black', 6, bend=.12)


def launcher(m, e=28, load=True):
    e = math.radians(e); base(m); frame(m, e); A = Mesh(); arm(A)
    if load: q = Mesh(); missile(q); A.tris += moved(q, y=-1.62, z=.185 + .12 + .275).tris
    for x in X4: m.tris += moved(A, x, PY, PZ, pitch=e).tris


def main():
    textures(); K.bind(); L = ((False, 0, 350), (True, 350, 4000))
    K.export('vehicles/s125_launcher_loaded', launcher, L); K.export('vehicles/s125_launcher_empty', launcher, L, e=6, load=False)
    import make_earthworks as W
    horse = lambda r, gap: [(r * math.sin(t), r * math.cos(t)) for t in np.linspace(-math.pi + gap, math.pi - gap, 8)]      # в'їзд з півдня
    W.save('earthworks/sam_revetment_ring', lambda near: W.bank(horse(12.5, math.radians(24)), 2.2, 1.0, 7.0, False, near), 800, 5000)


if __name__ == '__main__':
    main()
