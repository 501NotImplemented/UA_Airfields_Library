"""Надземна теплотраса: power/heat_pipe_{6m, corner, gate, valve, end}, дві труби в кожусі з оцинкованого листа.

За фото з Commons, категорії District heating pipelines in Ukraine / Estonia / Russia: Очаків (перехід над гаражами), Калинівка (перехід на рудих стовпах), кожухи зі швами через метр.
Модульність: осі труб x = +-0,28 м, z = 0,75 м; зовнішній діаметр 0,36 м; торці збігаються, тож модулі стають впритул. Розміри типові, зняті з пропорцій на фото.
  6m - пряма (y -3..3); corner - з півдня на схід (y -3 і x +3); gate - П-подібний перехід (y -6..6, просвіт 4,6 м, проїзд 6 м); valve - дві засувки (y -1,5..1,5); end - спуск у бетонну камеру (y -3..0,6).
Осі: x праворуч, y вперед, z вгору. Запуск: python make_heat_pipes.py [тека виводу]"""
import math

import numpy as np
from PIL import ImageDraw

import make_skp11 as Z
from asset_kit import Kit, RUST, face, solid, turn
from make_stand_equipment import box, pipe

R, OFF, H, TOP = .18, .28, .75, 5.0                                                          # радіус кожуха, відступ осі, висоти осей
K = Kit('heat_pipes', {'sheet': (0, 0, 2048, 512), 'conc': (0, 512, 512, 512), 'cap': (512, 512, 256, 256), 'dark': (512, 768, 64, 64), 'wheel': (576, 768, 64, 64), 'cast': (768, 512, 256, 256),
                       'rust': (1024, 512, 1024, 96), 'grey': (1024, 608, 1024, 96), 'band': (1024, 704, 1024, 32)}, 2048, 1024, ('rust', 'grey', 'band'), 33)


def textures():
    K.paint('sheet', (150, 154, 155), 2.9, .05, 120, 150, .12); s = K.cut(K.rgb, 'sheet'); r = K.cut(K.rel, 'sheet'); g = K.cut(K.gloss, 'sheet'); h, w = s.shape[:2]
    bl = np.clip(K.n('sheet', 34, 34) * .5 + K.n('sheet', 9, 9) * .35, -1, 1); s *= (1 + .07 * bl)[..., None]; r += K.n('sheet', 40, 30) * 1.1; g += bl * 22             # цинк плямами, лист ледь м'ятий
    for k in range(4):                                                                       # чотири різні листи по метру
        x0 = k * 512; s[:, x0:x0 + 512] *= (1.04, .93, 1.0, .88)[k]
        for a, d in ((x0, 1), (x0 + 511, -1)):
            for j, c in enumerate((.50, .58, .72, .86, .95)): s[:, a + d * j] *= c
            for j in range(9, 14): r[:, a + d * j] += 1.1
        y = 300 + (0, 26, -18, 9)[k]; s[y:y + 3, x0:x0 + 512] *= .55; s[y + 3:y + 12, x0:x0 + 512] *= 1.07; r[y + 3:y + 12, x0:x0 + 512] += 1.6     # повздовжній шов із саморізами
        for x in range(x0 + 40, x0 + 500, 72): s[y + 6:y + 10, x:x + 4] *= .45
    y, x = np.mgrid[0:h, 0:w]; d = np.hypot((x - 1290) / 60, (y - 210) / 34) + K.n('sheet', 7, 7) * .22; m = np.clip((1 - d) * 5, 0, 1); K.blend('sheet', m, (116, 92, 52)); K.blend('sheet', np.clip(1 - np.abs(d - 1.06) * 9, 0, 1) * .7, (58, 56, 52)); r -= m * 3; g[m > .3] = 12; K.cut(K.metal, 'sheet')[m > .3] = 0      # прорив: видно утеплювач
    K.concrete('conc', (150, 147, 138), .5); K.paint('cast', (74, 78, 76), 1.5, .12, 60, 40, .2); K.fill('dark', (26, 26, 25), 15); K.paint('wheel', (150, 40, 30), 1.9, .08, 90)
    K.paint('rust', (98, 88, 78), .35, .16, 40, 20, .6); K.blend('rust', np.clip(K.n('rust', 5, 22) * .5 - .1, 0, .55), (62, 44, 36)); K.paint('grey', (128, 132, 130), 1.5, .12, 70, 40, .35); K.paint('band', (92, 94, 92), 1.6, .1, 90, 110, .2); K.fill('cap', (112, 92, 58), 12, 0, .16, .20); K.blend('cap', np.clip(K.n('cap', 12) * .5, 0, .6), (66, 56, 44)); K.cut(K.rel, 'cap')[:] += K.n('cap', 5) * 2
    def ring(d, w, h): d.ellipse([72, 72, 184, 184], fill=(84, 56, 40)); d.ellipse([84, 84, 172, 172], fill=(22, 21, 20)); d.ellipse([1, 1, 254, 254], outline=(150, 154, 155), width=5)
    K.draw('cap', ring); K.save()


# ---------------------------------------------------------------- труба
def ring(p, t, nb, e1, e2, n, r):
    """обвід труби на площині через p з нормаллю nb (скіс коліна)"""
    out = []
    for j in range(n + 1):
        a = 2 * math.pi * j / n; c = e1 * math.cos(a) + e2 * math.sin(a); q = p + c * r; out.append((q - t * (np.dot(q - p, nb) / np.dot(t, nb)), c))
    return out


def tube(m, pts, seed=0, torn=None):
    """кожух уздовж точок pts: кожна ланка - окремий лист, на скосах колін хомут; torn - номер ланки з прорваним листом"""
    P = [np.asarray(p, float) for p in pts]; T = [(b - a) / np.linalg.norm(b - a) for a, b in zip(P, P[1:])]; n = 8 if Z.LOW else 24; e1 = np.cross(T[0], (0, 0, 1.)); e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > .1 else np.array([1., 0, 0])
    if Z.LOW: keep = [0] + [i for i in range(1, len(P) - 1) if np.dot(T[i - 1], T[i]) < .9999] + [len(P) - 1]; P = [P[i] for i in keep]; T = [(b - a) / np.linalg.norm(b - a) for a, b in zip(P, P[1:])]
    for i, t in enumerate(T):
        e1 = e1 - t * np.dot(e1, t); e1 /= np.linalg.norm(e1); e2 = np.cross(t, e1); na = t if i == 0 else t + T[i - 1]; nb = t if i == len(T) - 1 else t + T[i + 1]; L = np.linalg.norm(P[i + 1] - P[i])
        A, B = ring(P[i], t, na / np.linalg.norm(na), e1, e2, n, R), ring(P[i + 1], t, nb / np.linalg.norm(nb), e1, e2, n, R); k = (i * 7 + seed * 3 + int(i / 4)) % 4; k = 2 if i == torn else (0, 1, 3, 3)[k]; f = min(L, 1.) * .996
        for j in range(n):
            U = [Z.uv('sheet', (k + .002 + a) / 4, v / n) for a, v in ((0, j), (f, j), (f, j + 1), (0, j + 1))]; a, b, c, d = A[j], B[j], B[j + 1], A[j + 1]
            Z.add_tri(m, (a[0], b[0], c[0]), (a[1], b[1], c[1]), U[:3]); Z.add_tri(m, (a[0], c[0], d[0]), (a[1], c[1], d[1]), (U[0], U[2], U[3]))
        if not Z.LOW and i: band(m, P[i], na / np.linalg.norm(na), .012, 'band', .007)
    for p, t in ((P[0], -T[0]), (P[-1], T[-1])):
        e = np.cross(t, (0, 0, 1.)); e = e / np.linalg.norm(e) if np.linalg.norm(e) > .1 else np.array([1., 0, 0]); q = np.cross(t, e); C = [(math.cos(2 * math.pi * j / n), math.sin(2 * math.pi * j / n)) for j in range(n)]
        face(m, [p + (e * a + q * b) * R for a, b in C], t, [Z.uv('cap', .5 + a * .495, .5 + b * .495) for a, b in C])


def band(m, p, t, w, reg, d=.01): turn(m, [(R, -w), (R + d, -w), (R + d, w), (R, w)], reg, p, t, n=24, hard=30)


def run(a, b, step=1.):
    a, b = np.asarray(a, float), np.asarray(b, float); n = max(1, round(np.linalg.norm(b - a) / step)); return [a + (b - a) * k / n for k in range(n)]


def line(*C, r=.42, g=5):
    """ламана C з колінами радіуса r із g секторів; прямі ділянки поділено на листи"""
    C = [np.asarray(c, float) for c in C]; out = []; a = C[0]
    for p, c, q in zip(C, C[1:], C[2:]):
        u, v = (c - p) / np.linalg.norm(c - p), (q - c) / np.linalg.norm(q - c); s = c - u * r; o = s + v * r; out += run(a, s)
        for k in range(g): w = math.pi / 2 * k / g; out.append(o - v * r * math.cos(w) + u * r * math.sin(w))
        a = c + v * r
    return out + run(a, C[-1]) + [C[-1]]


# ---------------------------------------------------------------- опори
def saddle(m, x, y, z):
    """ковзна опора під трубою: підошва, ребра й хомут"""
    box(m, x - .09, x + .09, y - .10, y + .10, z - R - .075, z - R - .060, 'band', .002)
    for s in (-1, 1): box(m, x + s * .05 - .006, x + s * .05 + .006, y - .085, y + .085, z - R - .062, z - R + .02, 'band', .002)
    if not Z.LOW: band(m, np.array([x, y, z]), np.array([0, 1., 0]), .03, 'band', .008)


def low(m, y, x0=0., along='y'):
    """низька опора: бетонна подушка, дві стійки, швелер"""
    solid(m, x0 - .62, x0 + .62, y - .22, y + .22, -.10, .20, 'conc', (1.4, 1.4))
    for s in (-1, 1): box(m, x0 + s * .38 - .04, x0 + s * .38 + .04, y - .04, y + .04, .18, .40, 'rust', .006)
    box(m, x0 - .58, x0 + .58, y - .05, y + .05, .395, H - R - .075, 'rust', .008)
    for s in (-1, 1): saddle(m, x0 + s * OFF, y, H)


def east(m, x):
    """та сама опора під трубами, що йдуть на схід"""
    from asset_kit import put
    put(m, low, 0., at=(x, 0, 0), yaw=-math.pi / 2)


def straight(m):
    for i, s in enumerate((-1, 1)): tube(m, line((s * OFF, -3, H), (s * OFF, 3, H)), i)
    for y in (-1.5, 1.5): low(m, y)


def corner(m):
    for i, s in enumerate((-1, 1)): tube(m, line((s * OFF, -3, H), (s * OFF, -s * OFF, H), (3, -s * OFF, H)), i, 9 if s > 0 else None)
    low(m, -1.8); east(m, 1.8)


def gate(m):
    for i, s in enumerate((-1, 1)): x = s * OFF; tube(m, line((x, -6, H), (x, -4.2, H), (x, -4.2, TOP), (x, 4.2, TOP), (x, 4.2, H), (x, 6, H)), i + 2, 17 if s < 0 else None)
    for s in (-1, 1):
        low(m, s * 5.2); y = s * 3.35; solid(m, -.80, .80, y - .30, y + .30, -.10, .16, 'conc', (1.7, 1.7)); zt = TOP - R - .075
        for q in (-1, 1): x = q * .52; pipe(m, [(x, y, .14), (x, y, zt - .12)], .07, 'rust', 16); box(m, x - .12, x + .12, y - .12, y + .12, .155, .175, 'rust', .003)
        box(m, -.72, .72, y - .06, y + .06, zt - .13, zt, 'rust', .008)
        for a, b in ((1.1, 2.6), (2.6, 1.1)): pipe(m, [(-.52, y, a), (.52, y, b)], .02, 'rust', 8)
        for z in (1.1, 2.6): pipe(m, [(-.52, y, z), (.52, y, z)], .02, 'rust', 8)
        for q in (-1, 1):
            saddle(m, q * OFF, y, TOP)
            pipe(m, [(q * .52, y, zt - .75), (q * .52, y - s * .70, zt - .06)], .025, 'rust', 8)      # підкіс до прогону
    for q in (-1, 1): box(m, q * .52 - .04, q * .52 + .04, -3.35, 3.35, TOP - R - .20, TOP - R - .10, 'rust', .006)
    if not Z.LOW:
        for y in np.linspace(-2.4, 2.4, 5): box(m, -.50, .50, y - .025, y + .025, TOP - R - .18, TOP - R - .12, 'rust', .004)


def valve(m):
    for i, s in enumerate((-1, 1)):
        x, y = s * OFF, s * .42; tube(m, line((x, -1.5, H), (x, y - .30, H)), i); tube(m, line((x, y + .30, H), (x, 1.5, H)), i + 1); A = (0, 1, 0)
        for q in (-1, 1): turn(m, [(.10, 0), (.10, .15)], 'cast', (x, y + (.15 if q > 0 else -.30), H), A, 20); turn(m, [(0, -.018), (.165, -.018), (.165, .018), (0, .018)], 'cast', (x, y + q * .155, H), A, 24)
        turn(m, [(.10, -.14), (.125, -.08), (.135, 0), (.125, .08), (.10, .14)], 'cast', (x, y, H), A, 24, 50); turn(m, [(.10, 0), (.10, .20), (.15, .20), (.15, .25), (.07, .27), (.045, .36), (.045, .44), (0, .44)], 'cast', (x, y, H), n=20)
        c = (x, y, H + .50); turn(m, [(.016, -.08), (.016, .16), (0, .16)], 'grey', c, n=10); turn(m, [(.030, -.02), (.034, .02), (0, .03)], 'wheel', c, n=14); a = [2 * math.pi * k / 18 for k in range(19)]
        n = 6 if Z.LOW else 10; pipe(m, [(x + .155 * math.cos(q), y + .155 * math.sin(q), c[2]) for q in a], .012, 'wheel', n, bend=.005, caps=False)
        for k in range(4): q = math.pi / 2 * k + .4; pipe(m, [(x, y, c[2]), (x + .155 * math.cos(q), y + .155 * math.sin(q), c[2])], .009, 'wheel', 8)
        if not Z.LOW:
            for q in (-1, 1):                                                                # болти фланців
                for k in range(8): w = math.pi / 4 * (k + .5); turn(m, [(0, -.032), (.013, -.032), (.013, .032), (0, .032)], 'band', (x + .145 * math.cos(w), y + q * .155, H + .145 * math.sin(w)), A, 6)
            pipe(m, [(x, y - s * .62, H - R + .02), (x, y - s * .62, .10), (x + s * .20, y - s * .62, .03)], .022, 'rust', 10)      # спускник
    for y in (-1.05, 1.05): low(m, y)


def end(m):
    for i, s in enumerate((-1, 1)): tube(m, line((s * OFF, -3, H), (s * OFF, -.25, H), (s * OFF, -.25, .12), r=.40), i)
    low(m, -1.8); solid(m, -.85, .85, -.95, .60, -.15, .30, 'conc', (1.8, 1.8)); solid(m, -.93, .93, -1.02, .67, .30, .38, 'conc', (2.0, 2.0), faces='nsewtb')
    for s in (-1, 1): turn(m, [(R + .045, .37), (R + .045, .42), (R, .425)], 'band', (s * OFF, -.25, 0), n=24)
    box(m, .05, .55, .18, .58, .38, .395, 'grey', .004); pipe(m, [(.20, .38, .39), (.20, .38, .43), (.40, .38, .43), (.40, .38, .39)], .008, 'band', 8, bend=.02)      # люк з ручкою


if __name__ == '__main__':
    textures()
    for k, f in (('6m', straight), ('corner', corner), ('gate', gate), ('valve', valve), ('end', end)): K.export('power/heat_pipe_' + k, f, ((False, 0, 130), (True, 130, 1500)))
