"""Радар П-37 (vehicles/p37_*, p37_rot_* обертається) і радіосистема ближньої навігації РСБН-4Н (navaids/rsbn4n_*, rsbn_monitor_mast_*).

П-37: дзеркала 9,7 x 3 м з фокусною відстанню 2,5 м - за навчальником «Подвижная радиолокационная станция П-37»; кабіна, причіп, опромінювачі й
розкоси - за фото Wikimedia Commons (P-37 in the Technical museum Togliatti, Radar truck MW 1-4, P-35M radar in Latvia, Radar station P-35).
РСБН-4Н: RSBN-4N radar in Riga, Latvia та Soviet-built radar in Russia; масштаб знято за висотою фургона 3,1 м.
Припущення: креслень немає, розміри кабін, причепа й щогл мають похибку до 10 %; борти, яких не видно на фото, узагальнено. Написів і номерів немає.
Осі: x праворуч, y вперед (куди дивиться антена), z вгору. Запуск: python make_p37.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
from airframe import Skin, sdf, soft
from asset_kit import Kit, Mesh, face, moved, poly, sheet, turn, wall
from library_paths import object_path
from make_field_camp import tyre
from make_stand_equipment import box, pipe
from xpobj import write_obj8

REG = {'cabL': (0, 0, 1024, 448), 'cabR': (1024, 0, 1024, 448), 'cabE': (0, 448, 560, 448), 'cabF': (560, 448, 560, 448), 'roof': (1120, 448, 928, 448), 'vanL': (0, 896, 1024, 512), 'vanR': (1024, 896, 1024, 512), 'vanE': (0, 1408, 560, 512), 'radome': (560, 1408, 900, 360),
       'net': (1472, 1408, 256, 256), 'rubber': (1740, 1408, 64, 64), 'glass': (1812, 1408, 64, 64), 'dark': (1884, 1408, 64, 64), 'lred': (1956, 1408, 64, 64), 'tube': (560, 1780, 900, 60), 'steel': (1472, 1672, 576, 40), 'camo': (0, 1924, 2048, 60), 'black': (0, 1988, 2048, 56), 'white': (560, 1844, 900, 60)}
K = Kit('radar', REG, 2048, 2048, ('camo', 'black'), 37)
PAL = {'khaki': ((104, 103, 66), (112, 108, 84)), 'green': ((66, 84, 60), (58, 76, 56))}
CL, CW, CH, CZ = 4.4, 2.3, 1.95, 1.40                                                         # кабіна П-37: довжина, ширина, висота, низ
VL, VW, VH, VZ, VS = 4.2, 2.35, 2.05, 1.24, .27                                                        # фургон РСБН
F, RX, RZ = 2.5, 4.85, 1.5
SPIN = ['ANIM_begin', 'ANIM_rotate_begin\t0\t1\t0\tsim/time/total_running_time_sec', 'ANIM_rotate_key\t0\t0', 'ANIM_rotate_key\t10\t-360', 'ANIM_keyframe_loop\t10', 'ANIM_rotate_end']


def rect(a, b, c, d, u, v, r=.04): return sdf([(a, c), (b, c), (b, d), (a, d)], u, v, r)


def side(k, L, H, c, doors=(), panels=(), windows=(), louvres=(), seams=()):
    """борт кабіни: двері, люки, вікна, жалюзі (метри від лівого нижнього кута), шви з заклепками, патьоки"""
    K.paint(k, c, 2.3, .07, 70, 0, .22); S = Skin(K, k); w, h = REG[k][2:]; u, v = np.meshgrid((np.arange(w) + .5) / w * L, H - (np.arange(h) + .5) / h * H)
    for q in seams: S.line(u - q, .006, .35, 1.6); S.rivets(u - q - .03, v, .09, .008, .2); S.rivets(u - q + .03, v, .09, .008, .2)
    for q in (.03, H - .03): S.rivets(v - q, u, .09, .008, .2)
    for q in (.03, L - .03): S.rivets(u - q, v, .09, .008, .2)
    for a, b, e, d in (*doors, *panels): q = rect(a, b, e, d, u, v); S.line(q, .009, .65, 2.6); S.rivets(q + .05, u + v, .12, .008, .16); S.rel[:] += soft(-q - .015, .01) * 1.2
    for a, b, e, d in doors:
        for z in (.25, (d - e) * .5, d - e - .25): S.area(soft(-rect(a - .05, a + .04, e + z - .05, e + z + .05, u, v, .01), .006) * .9, np.array(c) * .62)           # завіси
        S.area(soft(-rect(b - .16, b - .06, e + (d - e) * .47, e + (d - e) * .47 + .035, u, v, .01), .005), (70, 70, 66))
        S.area(np.clip(soft(.02 - np.abs(u - (a + b) / 2) + (b - a) / 2 - .02, .03) * np.clip((e + .5 - v) * .8, 0, .3), 0, .3) * (v > e), (120, 112, 92))
    for a, b, e, d in windows: q = rect(a, b, e, d, u, v, .05); S.area(soft(.045 - q, .006), np.array(c) * .80); S.line(q - .045, .006, .5, 1.5); S.area(soft(.012 - q, .006), (24, 24, 23), 40); S.area(soft(-q, .006), (36, 44, 50), 235); S.area(soft(-q, .006) * np.clip((v - e) / (d - e), 0, 1) * .5, (120, 138, 148)); S.rel[:] -= soft(-q, .01) * 2
    for a, b, e, d in louvres:
        q = rect(a, b, e, d, u, v, .02); S.line(q - .03, .008, .5, 1.5); t = ((v - e) / .055) % 1; S.area(soft(-q, .006) * np.clip(.75 - t, 0, 1), (22, 22, 20), 25); S.rel[:] += soft(-q, .006) * (t - .5) * 3.5
    S.dirt(np.clip((.35 - v) * .7 + K.n(k, 30, 12) * .05, 0, .34), (122, 112, 92))


def textures(v):
    c, rd = PAL[v]; K.name, K.nml = 'radar_' + v, 'radar'; K.alpha[:] = 255; K.rel[:] = 0
    side('cabL', CL, CH, c, [(.55, 1.30, .06, 1.86)], [(2.75, 4.2, .12, .95), (3.1, 4.2, 1.1, 1.8)], [(.74, 1.10, 1.22, 1.60)], [(1.92, 2.5, .34, 1.16)], (1.36, 2.6))
    side('cabR', CL, CH, c, [], [(.3, 1.35, .15, 1.0), (1.65, 2.7, .15, 1.75), (3.0, 4.1, .15, .9)], [(3.35, 3.72, 1.2, 1.58)], [(.45, 1.2, 1.18, 1.68)], (1.5, 2.85))
    for k in ('cabE', 'cabF'): side(k, CW, CH, c, [], [(.35, 1.95, .30, 1.35)] if k == 'cabE' else [(.7, 1.6, .9, 1.6)], [], [(.9, 1.4, 1.5, 1.8)] if k == 'cabE' else [], (.2, 2.1))
    side('roof', CL, CW, c, [], [(.5, 1.6, .6, 1.7), (2.9, 3.9, .6, 1.7)], [], [], (1.1, 2.2, 3.3)); K.blend('roof', np.clip(K.n('roof', 14) * .10 + .12, 0, .35), (126, 116, 96))
    side('vanL', VL, VH, c, [(.55, 1.30, .07, 1.70)], [(3.05, 3.65, .12, .60)], [], [], (2.3,))
    side('vanR', VL, VH, c, [], [(.3, 1.1, .12, .7), (2.3, 3.5, .12, .95)], [], [(.35, 1.05, 1.05, 1.5)], (1.3, 2.1))
    side('vanE', VW, VH, c, [(.80, 1.55, .05, 1.78)], [(.15, .65, .4, 1.2)], [(1.0, 1.35, 1.2, 1.58)], [(1.7, 2.15, .9, 1.4)], (.7, 1.65))
    K.paint('radome', rd, 2.9, .06, 110, 0, .12); S = Skin(K, 'radome'); w, h = REG['radome'][2:]; a, b = np.meshgrid(np.arange(w) / w, np.arange(h) / h)
    for q in np.arange(1, 12) / 12: S.line((b - q) * 7.5, .010, .22, 1.2)                                        # меридіанні шви полотна
    S.line((a - .5) * 4.4, .020, .4, 2); S.rivets((a - .5) * 4.4 - .05, b * 7.5, .10, .010, .25); S.rivets((a - .5) * 4.4 + .05, b * 7.5, .10, .010, .25); S.dirt(np.clip(K.n('radome', 20, 40) * .07, 0, .2))
    K.paint('tube', (np.array(c) + (108, 92, 64)) / 2, 2.8, .05, 90); K.paint('white', (196, 194, 184), 2.2, .1, 90); K.paint('camo', c, 2.2, .08, 75, 0, .2); K.paint('black', (40, 40, 38), 2.4, .06, 55); K.paint('steel', (128, 128, 124), 2, .06, 110, 110)
    for k, q, g in (('rubber', (32, 32, 30), 25), ('glass', (36, 44, 50), 235), ('dark', (16, 16, 15), 10), ('lred', (160, 26, 20), 200)): K.fill(k, q, g)
    K.fill('net', np.array(c) * .86, 45, 0, .02, .02); p = np.arange(256) % 16; g = (p < 4).astype(float); K.cut(K.alpha, 'net')[:] = 66 + 120 * np.maximum(g[None], g[:, None]); K.save(alpha=True)


# ---------------------------------------------------------------- причіп
def chassis(m, a, L, jack=1.55):
    """двовісний причіп: рама, балки мостів, ресори, поворотна передня вісь з дишлом, чотири гвинтові опори; a - півбаза, L - півдовжина рами"""
    lo = Z.LOW
    for s in (-1, 1):
        box(m, s * .46 - .05, s * .46 + .05, -L, L, .74, .94, 'camo', .012)
        for y in (-a, a):
            tyre(m, s * 1.02, y, .525, .525, .29, 'camo')
            if not lo:
                for k in range(5): pipe(m, [(s * .60, y - .52 + k * .08, .78 - .012 * k), (s * .60, y, .64 - .016 * k), (s * .60, y + .52 - k * .08, .78 - .012 * k)], .012, 'black', 6, bend=.3)
                sheet(m, [(s * .86, y - .55, 1.085), (s * 1.20, y - .55, 1.085), (s * 1.20, y + .55, 1.085), (s * .86, y + .55, 1.085)], (0, 0, 1), 'camo', .012, ((0, 0), (.27, 0), (.27, 1), (0, 1))); [pipe(m, [(s * .46, y + q, .90), (s * .95, y + q, 1.08)], .018, 'camo', 8) for q in (-.35, .35)]
        for y in (-L + .22, L - .22):
            x = s * jack; box(m, min(s * .46, x), max(s * .46, x), y - .05, y + .05, .78, .88, 'camo', .01); turn(m, [(.055, .45), (.055, 1.05), (.03, 1.07), (.03, 1.16)], 'camo', (x, y, 0), n=16); turn(m, [(.032, .05), (.032, .46)], 'steel', (x, y, 0), n=12)
            if not lo: turn(m, [(.17, 0), (.17, .025), (.06, .06), (.045, .10), (0, .10)], 'camo', (x, y, 0), n=20); pipe(m, [(x - .14, y, 1.15), (x + .14, y, 1.15)], .012, 'steel', 8); pipe(m, [(s * .50, y, .76), (x - s * .06, y, .55)], .022, 'camo', 8)
    for y in (-a, a): pipe(m, [(-.95, y, .525), (.95, y, .525)], .062, 'camo', 14); turn(m, [(.13, -.09), (.16, 0), (.13, .09)], 'camo', (0, y, .525), (1, 0, 0), 18, 60)
    for y in (-L + .05, -a * .45, 0, a * .45, L - .05): box(m, -.46, .46, y - .05, y + .05, .77, .92, 'camo', .01)
    turn(m, [(.36, .60), (.36, .74)], 'black', (0, -a, 0), n=28)                              # передня вісь позаду антени: дишло до буксира
    e = -a - 1.95
    for s in (-1, 1): pipe(m, [(s * .42, -a + .05, .60), (s * .40, -a - .55, .56), (s * .06, e + .14, .50)], .035, 'camo', 12, bend=.05)
    if not lo:
        pipe(m, [(.07 * math.cos(t), e + .04 + .07 * math.sin(t), .50) for t in np.linspace(0, 2 * math.pi, 19)], .018, 'steel', 8, bend=0); pipe(m, [(0, e + .12, .50), (0, e + .40, .52)], .03, 'steel', 10); pipe(m, [(0, -a - .9, .54), (0, -a - .9, .03)], .022, 'steel', 10)
        for s in (-1, 1): box(m, s * .95 - .07, s * .95 + .07, L - .01, L + .03, .80, .88, 'lred', .006)
        pipe(m, [(-.38, -a, .82), (-.34, 0, .70), (-.30, a, .82)], .012, 'black', 8, bend=.2); box(m, -.42, -.12, -.35, .25, .58, .78, 'camo', .02); turn(m, [(0, -.36), (.10, -.34), (.12, -.30), (.12, .30), (.10, .34), (0, .36)], 'camo', (.24, .05, .66), (0, 1, 0), 20, 50)


def shell(m, kL, kR, kB, kF, L, W, H, z, y0, roof, rise=.05):
    """кузов: борти, торці, дах з бортиком, кутники"""
    x, a, b = W / 2, y0 - L / 2, y0 + L / 2
    wall(m, (-x, b, z), (0, -1, 0), L, H, kL, (L, H)); wall(m, (x, a, z), (0, 1, 0), L, H, kR, (L, H)); wall(m, (-x, a, z), (1, 0, 0), W, H, kB, (W, H)); wall(m, (x, b, z), (-1, 0, 0), W, H, kF, (W, H))
    t = z + H + rise; wall(m, (x + .03, a - .03, t), (0, 1, 0), L + .06, W + .06, roof, (L + .06, W + .06), dv=(-1, 0, 0), n=(0, 0, 1))
    for s in (-1, 1):
        box(m, s * x - .03, s * x + .03, a - .03, b + .03, z + H - .05, t, 'camo', .012); box(m, s * x - .025, s * x + .025, a - .025, b + .025, z - .05, z + .03, 'camo', .01)
        for y in (a, b): box(m, s * x - .028, s * x + .028, y - .028, y + .028, z, z + H - .04, 'camo', .012)
    for y in (a, b): box(m, -x, x, y - .03, y + .03, z + H - .05, t, 'camo', .012); box(m, -x, x, y - .025, y + .025, z - .05, z + .03, 'camo', .01)


def van(m, y0):
    """фургон зі скошеними боками даху, ліхтарями на скосах і заокругленими кутами"""
    x, a, b, h = VW / 2, y0 - VL / 2, y0 + VL / 2, VH - VS; z1, z2, xi = VZ + h, VZ + VH, x - .30; R = .10
    for s, k, o, d in ((-1, 'vanL', b, -1), (1, 'vanR', a, 1)):
        poly(m, [(s * x, o + d * R, VZ), (s * x, o + d * (VL - R), VZ), (s * x, o + d * (VL - R), z1), (s * x, o + d * R, z1)], (s, 0, 0), k, (VL, VH), (0, d, 0), (0, 0, 1), (s * x, o, VZ))
        P = [(s * x, o + d * R, z1), (s * x, o + d * (VL - R), z1), (s * xi, o + d * (VL - R), z2), (s * xi, o + d * R, z2)]; n = np.array([s * VS, 0, .30]) / math.hypot(VS, .30); face(m, P, n, [Z.uv('roof', *u) for u in ((0, 0), (.95, 0), (.95, .16), (0, .16))])
        pipe(m, [(s * (x + .004), a + R, z1), (s * (x + .004), b - R, z1)], .012, 'camo', 8)
        for y in (y0 + .95, y0 - .15):                                                        # овальні ліхтарі
            c = np.array([s * (x - .15), y, z1 + VS / 2]); e1, e2 = np.array([0, 1., 0]), np.array([-s * .30, 0, VS]) / math.hypot(VS, .30); q = [2 * math.pi * i / (10 if Z.LOW else 28) for i in range(10 if Z.LOW else 28)]; f = lambda g, u, v: [c + n * g + e1 * math.copysign(abs(math.cos(t)) ** .6, math.cos(t)) * u + e2 * math.copysign(abs(math.sin(t)) ** .6, math.sin(t)) * v for t in q][::s]
            face(m, f(.022, .30, .105), n, [Z.uv('glass', .5 + .4 * math.cos(t), .5 + .4 * math.sin(t)) for t in q]); o_ = [tuple(p) for p in f(.012, .31, .115)]; pipe(m, o_ + o_[:1], .016, 'camo', 6, bend=0)
    tr = z2 + .05; xs = np.linspace(-xi, xi, 3 if Z.LOW else 9); zf = lambda q: z2 + .05 * (1 - (q / xi) ** 2)
    for p, q in zip(xs, xs[1:]): face(m, [(p, a + R, zf(p)), (q, a + R, zf(q)), (q, b - R, zf(q)), (p, b - R, zf(p))], (0, 0, 1), [Z.uv('roof', v, .18 + .80 * (w + xi) / (2 * xi)) for w, v in ((p, .02), (q, .02), (q, .97), (p, .97))])
    ring = lambda i: [(-x + i, VZ), (x - i, VZ), (x - i, z1 - i * .4), (xi - i * .4, z2 - i), (0, tr - i), (-xi + i * .4, z2 - i), (-x + i, z1 - i * .4)]
    for s, y in ((-1, a), (1, b)):
        I, O = ring(R), ring(0); poly(m, [(p, y, q) for p, q in I][::-s], (0, s, 0), 'vanE', (VW, VH + .06), (-s, 0, 0), (0, 0, 1), (s * x, y, VZ))
        for (p, q), (u, v), (g, h_), (k_, l) in zip(I, I[1:] + I[:1], O, O[1:] + O[:1]):      # округлий кут: два пояси
            c_ = np.array([0, y, VZ + VH / 2])
            for j in range(1 if Z.LOW else 4):
                J = 1 if Z.LOW else 4; t0, t1 = j / J * math.pi / 2, (j + 1) / J * math.pi / 2; A = lambda t, e, w: np.array([e[0] + (w[0] - e[0]) * math.sin(t), y - s * R * (1 - math.cos(t)), e[1] + (w[1] - e[1]) * math.sin(t)]); Q = [A(t0, (p, q), (g, h_)), A(t0, (u, v), (k_, l)), A(t1, (u, v), (k_, l)), A(t1, (p, q), (g, h_))]
                w = np.array([g - p + k_ - u, 0, h_ - q + l - v]); L_ = np.linalg.norm(w); w = w / L_ if L_ > 1e-6 else w; N = lambda t: w * math.sin(t) + np.array([0, s * math.cos(t), 0]); U = [Z.uv('camo', *e) for e in ((0, j / J), (.3, j / J), (.3, (j + 1) / J), (0, (j + 1) / J))]; G = np.cross(Q[1] - Q[0], Q[2] - Q[0])
                if np.linalg.norm(G) < 1e-9: continue
                o_ = [0, 1, 2, 3] if G @ (w * .5 + np.array([0, s, 0])) > 0 else [3, 2, 1, 0]; nn = [N(t0), N(t0), N(t1), N(t1)]
                for tri in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [Q[o_[e]] for e in tri], [nn[o_[e]] for e in tri], [U[o_[e]] for e in tri])
    for s in (-1, 1): box(m, s * x - .03, s * x + .015, a, b, VZ - .05, VZ + .02, 'camo', .008); box(m, -x, x, (a if s < 0 else b) - .03, (a if s < 0 else b) + .03, VZ - .05, VZ + .02, 'camo', .008)


def steps(m, x, y, z0, z1, half=.20, n=(1, 0)):
    """драбинка на борті; n - куди від борта"""
    d = np.array([*n, 0.]); t = np.array([-n[1], n[0], 0.]); o = np.array([x, y, 0.])
    for s in (-1, 1): q = o + t * s * half; pipe(m, [tuple(q + (0, 0, z0)), tuple(q + d * .12 + (0, 0, z0)), tuple(q + d * .12 + (0, 0, z1)), tuple(q + (0, 0, z1))], .014, 'camo', 8, bend=.04)
    if not Z.LOW:
        for z in np.arange(z0 + .12, z1 - .05, .29): pipe(m, [tuple(o + d * .12 - t * half + (0, 0, z)), tuple(o + d * .12 + t * half + (0, 0, z))], .011, 'camo', 8)


# ---------------------------------------------------------------- П-37
def zmax(x): return RZ if abs(x) <= 3.75 else RZ - (abs(x) - 3.75) / (RX - 3.75) * .80


class Dish:
    def __init__(self, y, z, tilt): self.o = np.array([0, y, z]); self.c, self.s = math.cos(tilt), math.sin(tilt)

    def rot(self, v): x, y, z = v; return np.array([x, y * self.c - z * self.s, y * self.s + z * self.c])

    def P(self, x, z, back=0.): return self.o + self.rot((x, (x * x + z * z) / (4 * F) - back, z))

    def N(self, x, z): n = np.array([-x / (2 * F), 1, -z / (2 * F)]); return self.rot(n / np.linalg.norm(n))

    def frame(self, m):
        lo = Z.LOW; X = np.linspace(-RX, RX, 8 if lo else 15); nz = 3 if lo else 9
        for i, x in enumerate(X):                                                             # вертикальні ребра-шпангоути
            zz = np.linspace(-zmax(x), zmax(x), nz); dp = .10 if abs(x) < RX - .01 else .05
            for a, b in zip(zz, zz[1:]): sheet(m, [self.P(x, a, dp), self.P(x, a), self.P(x, b), self.P(x, b, dp)], (1, 0, 0), 'camo', .012, ((0, 0), (0, 1), (.1, 1), (.1, 0)))
            if not lo and abs(x) < RX - .01:                                                  # тавр: полиця шириною 8 см
                for a, b in zip(zz, zz[1:]): sheet(m, [self.P(x - .04, a, -.004), self.P(x + .04, a, -.004), self.P(x + .04, b, -.004), self.P(x - .04, b, -.004)][::-1], self.N(x, (a + b) / 2), 'camo', .008, ((0, 0), (0, 1), (.1, 1), (.1, 0)))
        for s in (-1, 1):                                                                     # торцеві пластини, найширші біля головної балки
            zz = np.array([-.70, -.30, -.12, .12, .30, .70]); dp = np.interp(zz, [-.7, -.2, .2, .7], [.10, .42, .42, .10]); e = self.rot((s * .012, 0, 0))
            for a, b, c, d in zip(zz, zz[1:], dp, dp[1:]): sheet(m, [self.P(s * RX, a, c) + e, self.P(s * RX, a, -.05) + e, self.P(s * RX, b, -.05) + e, self.P(s * RX, b, d) + e], (1, 0, 0), 'camo', .024, ((0, 0), (0, 1), (.15, 1), (.15, 0)))
        rim = [(x, zmax(x)) for x in np.linspace(-RX, RX, 11 if lo else 25)] + [(x, -zmax(x)) for x in np.linspace(RX, -RX, 11 if lo else 25)]; pipe(m, [tuple(self.P(*q)) for q in rim + rim[:1]], .022, 'camo', 8, bend=0)
        for z in (() if lo else np.linspace(-RZ, RZ, 10)[1:-1]):                              # поздовжні прутки
            xm = RX if abs(z) <= RZ - .80 else 3.75 + (RZ - abs(z)) / .80 * (RX - 3.75); pipe(m, [tuple(self.P(x, z, .012)) for x in np.linspace(-xm, xm, 21)], .010, 'camo', 5, bend=0, caps=False)
        xs = np.linspace(-RX + .1, RX - .1, 9 if lo else 23); f = lambda x: 1 - .68 * abs(x) / RX; rows = [[self.P(x, 0, .09) + self.rot((0, 0, -.17 * f(x))), self.P(x, 0, .09) + self.rot((0, 0, .17 * f(x))), self.P(x, 0, .09 + .46 * f(x)) + self.rot((0, 0, .10 * f(x))), self.P(x, 0, .09 + .46 * f(x)) - self.rot((0, 0, .10 * f(x)))] for x in xs]
        for a, b, xa, xb in zip(rows, rows[1:], xs, xs[1:]):                                  # головна балка змінного перерізу
            for j in range(4):
                k = (j + 1) % 4; n = np.cross(b[j] - a[j], a[k] - a[j]); n /= np.linalg.norm(n); c = (a[j] + a[k] + b[j] + b[k]) / 4 - sum(a) / 8 - sum(b) / 8; n = n if n @ c > 0 else -n; face(m, [a[j], b[j], b[k], a[k]], n, [Z.uv('camo', q / 10 + .5, t) for q, t in ((xa, 0), (xb, 0), (xb, 1), (xa, 1))])
        if not lo:
            for s in (-1, 1):
                for x in (RX * 2 / 7, RX * 4 / 7, RX * 6 / 7): pipe(m, [tuple(self.P(s * x, 0, .09 + .42 * f(x))), tuple(self.P(s * x, 1.05, .08))], .018, 'camo', 8); pipe(m, [tuple(self.P(s * x, 0, .09 + .42 * f(x))), tuple(self.P(s * x, -1.05, .08))], .018, 'camo', 8)

    def net(self, g):
        X = np.linspace(-RX, RX, 9 if Z.LOW else 29); T = np.linspace(-1, 1, 3 if Z.LOW else 9)
        for a, b in zip(X, X[1:]):
            for c, d in zip(T, T[1:]):
                q = [(a, c * zmax(a)), (b, c * zmax(b)), (b, d * zmax(b)), (a, d * zmax(a))]; P = [self.P(*e) for e in q]; n = [self.N(*e) for e in q]; U = [Z.uv('net', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]
                for i in ((0, 1, 2), (0, 2, 3)): Z.add_tri(g, [P[j] for j in i], [n[j] for j in i], [U[j] for j in i]); Z.add_tri(g, [P[j] for j in i[::-1]], [-n[j] for j in i[::-1]], [U[j] for j in i[::-1]])


UP, DN = Dish(-2.72, 5.12, math.radians(-4)), Dish(2.72, 2.42, math.radians(-2))


def horns(m, y, z, n, step):
    """стовпчик рупорних опромінювачів, розкривом до дзеркала (назад)"""
    for k in range(n):
        c = z + (k - (n - 1) / 2) * step; w = .17 if k % 2 else .21; h = step * .40; box(m, -w, w, y, y + .24, c - h, c + h, 'camo', .02)
        if Z.LOW: continue
        a, b = [(-w * .6, y, c - h * .6), (w * .6, y, c - h * .6), (w * .6, y, c + h * .6), (-w * .6, y, c + h * .6)], [(-w, y - .16, c - h * .95), (w, y - .16, c - h * .95), (w, y - .16, c + h * .95), (-w, y - .16, c + h * .95)]
        for j in range(4): e = (j + 1) % 4; o = np.array(((0, 0, -1), (1, 0, 0), (0, 0, 1), (-1, 0, 0))[j], float); sheet(m, [a[j], a[e], b[e], b[j]], o, 'camo', .01, ((0, 0), (.08, 0), (.08, 1), (0, 1)))
        face(m, [(p[0] * .98, y - .02, p[2]) for p in a][::-1], (0, -1, 0), [Z.uv('dark', .5, .5)] * 4); pipe(m, [(w * .4, y + .24, c), (w * .4, y + .36, c), (.10 * (-1) ** k, y + .36, z - n * step / 2 - .1)], .022, 'camo', 8, bend=.05)


def cabin(m):
    """поворотна кабіна з двома дзеркалами"""
    lo = Z.LOW; t, x, y = CZ + CH, CW / 2, CL / 2; shell(m, 'cabL', 'cabR', 'cabE', 'cabF', CL, CW, CH, CZ, 0, 'roof')
    a, b = [(-x, -y), (x, -y), (x, y), (-x, y)], [(-.62, -1.15), (.62, -1.15), (.62, 1.15), (-.62, 1.15)]
    for j in range(4):                                                                        # скошений низ кабіни
        k = (j + 1) % 4; P = [np.array((*b[j], 1.08)), np.array((*b[k], 1.08)), np.array((*a[k], CZ)), np.array((*a[j], CZ))]; n = np.cross(P[1] - P[0], P[2] - P[0]); face(m, P, n / np.linalg.norm(n), [Z.uv('camo', *u) for u in ((0, 0), (.4, 0), (.7, 1), (0, 1))])
    turn(m, [(.60, .96), (.66, .99), (.66, 1.06), (.60, 1.09)], 'black', n=40); DN.frame(m); UP.frame(m)
    for s in (-1, 1):
        for p, q, r in (((s * .95, -y, t - .05), UP.P(s * 1.5, -.95, .09), .038), ((s * .95, -y, t - .05), UP.P(s * .9, 0, .45), .042), ((s * .95, -y, CZ + .35), UP.P(s * .9, 0, .45), .046), ((s * .95, -y, CZ + .35), UP.P(s * 2.5, 0, .36), .034), ((s * .95, -y, t - .05), UP.P(s * 2.5, 0, .36), .030), ((s * 1.0, y - .1, t), UP.P(s * 2.6, -.9, .0), .022),
                        ((s * 1.0, y, t - .1), DN.P(s * 1.0, .9, .09), .038), ((s * 1.0, y, CZ + .95), DN.P(s * 1.1, 0, .40), .046), ((s * 1.0, y, CZ + .1), DN.P(s * 1.0, -.75, .09), .038), ((s * 1.0, y, t - .3), DN.P(s * 2.3, 0, .36), .030), ((s * 1.0, y, CZ + .1), DN.P(s * 2.3, 0, .36), .030)): pipe(m, [p, tuple(q)], r, 'camo', 10)
    fu, fd = UP.P(0, 0, -F), DN.P(0, 0, -F)                                                   # фокуси
    box(m, -.06, .06, fu[1] + .25, fu[1] + .37, t + .04, fu[2] + 1.02, 'camo', .012); horns(m, fu[1], fu[2] + .14, 4, .42); box(m, -.06, .06, fd[1] + .25, fd[1] + .37, fd[2] - .98, fd[2] + 1.0, 'camo', .012); horns(m, fd[1], fd[2] + .14, 4, .42)
    for s in (-1, 1):
        for p, q, r in (((s * .9, fu[1] + 1.2, t + .03), (0, fu[1] + .31, fu[2] - .5), .026), ((s * .9, fu[1] - .9, t + .03), (0, fu[1] + .31, fu[2] - .5), .026), (tuple(UP.P(s * 1.7, -1.45)), (0, fu[1] + .31, fu[2] - .95), .024), (tuple(UP.P(s * 1.7, 1.45)), (0, fu[1] + .31, fu[2] + .98), .018),
                        (tuple(DN.P(s * 1.7, -1.45)), (0, fd[1] + .31, fd[2] - .95), .034), (tuple(DN.P(s * 2.8, 0)), (0, fd[1] + .31, fd[2] - .2), .026), (tuple(DN.P(s * 1.7, 1.45)), (0, fd[1] + .31, fd[2] + .98), .020)): pipe(m, [p, q], r, 'camo', 10)
    q = UP.P(RX, 0); q = q + (.16, .30, 0); box(m, q[0] - .06, q[0] + .06, q[1] - .05, q[1] + .05, q[2] - 1.40, q[2] + 1.40, 'white', .01); pipe(m, [tuple(UP.P(RX, 0, .05)), tuple(q)], .035, 'camo', 10); pipe(m, [tuple(UP.P(RX, .6)), tuple(q + (0, 0, .5))], .016, 'camo', 8); pipe(m, [tuple(UP.P(RX, -.6)), tuple(q - (0, 0, .5))], .016, 'camo', 8)      # лінійка запитувача збоку
    if not lo: [box(m, q[0] - .045, q[0] + .045, q[1] - .085, q[1] - .05, z - .07, z + .07, 'black', .006) for z in q[2] + np.linspace(-1.25, 1.25, 10)]
    pipe(m, [(0, y, CZ + .4), (.16, y + .3, CZ - .25), tuple(DN.P(.16, -1.45, -.05)), (.08, fd[1] + .36, fd[2] - 1.0)], .030, 'camo', 10, bend=.2)                          # хвилевід
    steps(m, -x, y - 1.64, CZ + .08, t + .12, half=.17, n=(-1, 0))
    if lo: return
    turn(m, [(.16, 0), (.16, .07), (.24, .10), (.24, .16), (0, .20)], 'camo', (.55, -1.2, t + .05), n=22); turn(m, [(.16, 0), (.16, .07), (.24, .10), (.24, .16), (0, .20)], 'camo', (-.55, 1.2, t + .05), n=22)      # грибки вентиляції
    pipe(m, [(-x - .01, y - 1.18, CZ + .85), (-x - .07, y - 1.18, CZ + .85), (-x - .07, y - 1.18, CZ + 1.15), (-x - .01, y - 1.18, CZ + 1.15)], .009, 'steel', 8, bend=.02); sheet(m, [(-x - .02, y - .5, t - .02), (-x - .02, y - 1.35, t - .02), (-x - .16, y - 1.35, t - .06), (-x - .16, y - .5, t - .06)], (0, 0, 1), 'camo', .008, ((0, 0), (.2, 0), (.2, 1), (0, 1)))
    for s in (-1, 1): pipe(m, [(s * .75, y + .01, t + .02), (s * .75, y + .01, t + .16), (s * .40, y + .01, t + .16), (s * .40, y + .01, t + .02)], .012, 'camo', 8, bend=.04)


def p37(): m, g = Mesh(), Mesh(); cabin(m); UP.net(g); DN.net(g); b = Mesh(); chassis(b, 1.65, 2.25); turn(b, [(.50, .80), (.50, .97)], 'camo', n=32); return b, m, g


# ---------------------------------------------------------------- РСБН-4Н
def whip(m, x, y, z0, z1, ring=0, r=.085, flare=False):
    """антена у полотняному чохлі на фланці; ring - висота дротяної противаги, без неї - чотири розпірки з розтяжками"""
    prof = [(.045, z0 - .34), (.06, z0 - .30), (.15, z0 - .05), (.175, z0 - .04), (.175, z0 + .02), (.145, z0 + .03)] + ([(.145, z0 + .35), (.12, z0 + .65), (r, z0 + 1.0)] if flare else [(r, z0 + .06)]) + [(r * .96, z1 - .05), (r * .8, z1 - .01), (0, z1)]
    turn(m, prof, 'tube', (x, y, 0), n=20, hard=50)
    if Z.LOW: return
    if ring:
        n = 20
        for q, t in ((.60, .008), (.45, .005), (.30, .005), (.18, .010)): pipe(m, [(x + q * math.cos(a), y + q * math.sin(a), ring) for a in np.linspace(0, 2 * math.pi, n + 1)], t, 'steel', 5, bend=0)
        for a in np.linspace(0, 2 * math.pi, n + 1)[:-1]: pipe(m, [(x, y, ring), (x + .60 * math.cos(a), y + .60 * math.sin(a), ring)], .006, 'steel', 5)
        turn(m, [(r * 1.5, -.04), (r * 1.5, .04)], 'camo', (x, y, ring), n=20)
    else:
        for k in range(4): a = k * math.pi / 2 + .5; e = (x + .95 * math.cos(a), y + .95 * math.sin(a), z0 - .06); pipe(m, [(x, y, z0 - .06), e], .014, 'camo', 6); pipe(m, [e, (x + r * math.cos(a), y + r * math.sin(a), z1 - .08)], .004, 'steel', 4, caps=False); pipe(m, [e, (x, y, z0 - 1.9)], .004, 'steel', 4, caps=False)


def stake(m, p):
    if not Z.LOW: pipe(m, [(p[0], p[1], -.05), (p[0] * 1.02, p[1] * 1.02, .28)], .016, 'steel', 8)


def rsbn(m):
    lo = Z.LOW; chassis(m, 1.95, 3.1); y0 = -.98; t = VZ + VH; van(m, y0)
    box(m, -1.12, 1.12, -3.12, 3.12, 1.10, 1.20, 'camo', .012); [box(m, s * .46 - .05, s * .46 + .05, -3.05, 3.05, .93, 1.11, 'camo', .01) for s in (-1, 1)]                                 # платформа
    py = 2.06; zc = 4.12; turn(m, [(.62, 1.20), (.62, 1.34), (.46, 1.38), (.46, 1.95), (.34, 2.10), (.22, 2.45), (.22, 3.00), (.50, 3.12), (.55, 3.36)], 'radome', (0, py, 0), n=32); [box(m, s * .75 - .20, s * .75 + .20, py - .55, py + .55, 1.20, 1.62, 'camo', .02) for s in (-1, 1)]
    n = 16 if lo else 48; k = 6 if lo else 20; A = np.linspace(-math.pi / 2, math.pi / 2, k + 1); B = np.linspace(0, 2 * math.pi, n + 1); e = np.array([2.05, 1.02, .88])     # обтічник: витягнутий еліпсоїд, вісь x
    def pt(a, b): s = math.copysign(abs(math.sin(a)) ** .92, math.sin(a)); d = np.array([s, math.cos(a) ** .92 * math.cos(b), math.cos(a) ** .92 * math.sin(b)]); nn = d / e; return d * e + (0, py, zc), nn / np.linalg.norm(nn), Z.uv('radome', (a / math.pi + .5), b / (2 * math.pi))
    for a, c in zip(A, A[1:]):
        for b, d in zip(B, B[1:]):
            q = [pt(a, b), pt(c, b), pt(c, d), pt(a, d)]
            for i in ((0, 2, 1), (0, 3, 2)): Z.add_tri(m, *zip(*[q[j] for j in i]))
    xa, ya, xb, yb = .98, 1.00, -.98, .98                                                     # дві щогли по кутах фургона
    pipe(m, [(xa, ya + .20, 1.20), (xa, ya + .20, 6.15)], .042, 'camo', 12); whip(m, xa, ya + .20, 6.45, 8.75); pipe(m, [(xb, yb + .20, 1.20), (xb, yb + .20, 4.60)], .045, 'camo', 12); whip(m, xb, yb + .20, 4.90, 7.60, 6.30, .095, True)
    for x, y, h, g in ((xa, ya + .2, 4.9, .038), (xb, yb + .2, 4.2, .034)): s = 1 if x > 0 else -1; pipe(m, [(s * .85, y0 - .4, t - .02), (x, y, h)], g * .7, 'camo', 8); pipe(m, [(-s * .75, .85, t + .02), (x, y, h)], g * .7, 'camo', 8); box(m, x - .07, x + .07, y - .14, y + .07, 2.2, 2.3, 'camo', .01); box(m, x - .07, x + .07, y - .14, y + .07, 3.0, 3.1, 'camo', .01)
    for p in ((4.6, 4.2, 0), (4.4, -3.6, 0), (-3.4, 4.8, 0)): pipe(m, [(xa, ya + .2, 6.0), p], .005, 'steel', 4, caps=False); stake(m, p)
    steps(m, VW / 2, y0 + .35, VZ + .05, VZ + VH - VS, n=(1, 0))
    if lo: return
    y1 = y0 + VL / 2 - .92
    for s, w in ((-1, .36),): pipe(m, [(s * 1.30, y1 - w, .30), (s * 1.18, y1 - w, 1.06)], .018, 'camo', 8); pipe(m, [(s * 1.30, y1 + w, .30), (s * 1.18, y1 + w, 1.06)], .018, 'camo', 8); [box(m, s * (1.34 - .12 * k / 3) - .11, s * (1.34 - .12 * k / 3) + .11, y1 - w, y1 + w, .32 + k * .25, .35 + k * .25, 'camo', .006) for k in range(3)]
    for y in (y0 - 1.3, y0 + .3): turn(m, [(.16, 0), (.16, .07), (.24, .10), (.24, .16), (0, .20)], 'camo', (0, y, t + .045), n=22)
    turn(m, [(.07, 0), (.07, .04), (.055, .06), (.055, .15), (0, .19)], 'lred', (0, py, zc + .87), n=14)
    for s in (-1, 1): pipe(m, [(s * 1.08, 1.42, 1.20), (s * 1.08, 1.42, 2.05), (s * 1.08, 3.05, 2.05), (s * 1.08, 3.05, 1.20)], .018, 'camo', 10, bend=.06); pipe(m, [(s * 1.08, 1.42, 1.64), (s * 1.08, 3.05, 1.64)], .014, 'camo', 8)
    pipe(m, [(.3, 2.95, 1.1), (.5, 3.3, .6), (.7, 3.9, .03), (1.6, 5.2, .025)], .022, 'black', 8, bend=.3)


def monitor(m):
    pipe(m, [(0, 0, -.1), (0, 0, 3.75)], .035, 'camo', 12); whip(m, 0, 0, 4.05, 5.90, 4.95, .08); turn(m, [(.20, 0), (.20, .03), (.05, .08)], 'camo', n=20); box(m, -.16, .16, .04, .20, .95, 1.40, 'camo', .015); pipe(m, [(0, .12, .95), (0, .16, .3), (.3, .6, .02), (1.3, 1.2, .02)], .012, 'black', 6, bend=.2)
    for k in range(3): a = k * 2 * math.pi / 3 + .4; p = (2.6 * math.cos(a), 2.6 * math.sin(a), 0); pipe(m, [(0, 0, 3.6), p], .005, 'steel', 4, caps=False); stake(m, p)


def main():
    for v in PAL: K.bind(); textures(v)
    L = {}
    for low in (False, True): Z.LOW = low; K.bind(); L[low] = p37()
    Z.LOW = False; pin = Mesh(); face(pin, [(-.02, 0, .9), (.02, 0, .9), (0, .02, .9)], (0, 0, -1), [Z.uv('dark', .5, .5)] * 3)
    for v in PAL:
        tex = ['../../textures/radar_%s.png' % v, '../../textures/radar_NML.png']
        for name, spin in (('p37', False), ('p37_rot', True)):
            lods = []
            for low, a, b in ((False, 0, 250), (True, 250, 4000)):
                base, rot, net = L[low]
                if not spin: rot, net = moved(rot, yaw=math.radians(-28)), moved(net, yaw=math.radians(-28))
                lods.append((a, b, [(base, ['ATTR_no_blend\t0.5']), (rot, SPIN if spin else []), (net, ['ATTR_blend'])] + ([(pin, ['ANIM_end', 'ATTR_no_blend\t0.5'])] if spin else [])))
            write_obj8(object_path('vehicles/%s_%s.obj' % (name, v)), lods, *tex); print(name, v, [sum(len(p[0].tris) for p in q[2]) for q in lods])
        K.name, K.nml = 'radar_' + v, 'radar'; K.export('navaids/rsbn4n_' + v, rsbn, ((False, 0, 250), (True, 250, 4000))); K.export('navaids/rsbn_monitor_mast_' + v, monitor, ((False, 0, 150), (True, 150, 2000)))


if __name__ == '__main__': main()
