"""Ан-2 на стоянці без реєстрації, написів і емблем: aircraft/an2_parked (кремовий фюзеляж із синьою смугою, сіре полотно крил).

Власна модель: обводи, крила, оперення, двигун і шасі - з make_an2_wreck.py (джерела обмірів там), тут цілий літак:
засклення кабіни, гвинт АВ-2 (чотири лопаті, діаметр 3,35 м), стійки бікрила, вогні на кінцях крил, доглянута фарба.
До грудня 2026 під цим шляхом була модель невідомої ліцензії; центр (вісь основних коліс), курс і розмах ті самі, тож розстановка не змінюється.
Ліхтар, вихлоп, I-стійки, верх кіля, двері й вікна звірено з фото UR-40374, UR-YAKI, UR-81629 (spotters.net.ua, лише перегляд).
Припущення: точні розміри рам ліхтаря, форма лопатей, лінія смуги.
Осі: x праворуч, y ніс, z вгору. Запуск: python make_an2.py [тека виводу]"""
import math

import numpy as np

import make_an2_wreck as A
import make_skp11 as Z
from airframe import Skin, Wing
from asset_kit import Mesh, face, moved, turn
from make_il62 import aa
from make_stand_equipment import box, pipe

K, Y, P = A.K, A.Y, A.P
CREAM, BLUE = (208, 200, 168), (38, 58, 104)
A.PAL.update(c=CREAM, wing=(166, 172, 174), stripe=CREAM)
# верх кіля ширший, ніж у кресленні покинутого борту: за фото UR-40374
FL = lambda z: float(np.interp(z, [3.0, 3.25, 3.4, 3.8, 4.2, 4.6, 4.9, 5.2, 5.38, 5.47], [5.6, 6.1, 6.35, 6.6, 6.82, 7.0, 7.14, 7.32, 7.55, 7.85]))
FT = lambda z: float(np.interp(z, [3.0, 3.2, 3.8, 4.6, 5.0, 5.3, 5.42, 5.47], [9.45, 9.45, 9.40, 9.18, 8.98, 8.72, 8.52, 8.32]))
A.FIN = Wing([(z - 3.0, (0, Y(FL(z)), z), FT(z) - FL(z), .085, 0) for z in A.ZS], 'fin', 'fin', (1, 0, 0), 0, 0)
PANE, DOOR = (0, 0, .48, 1), (.5, 0, 1, 1)                                   # частини ділянки tarp: шибка в рамі, вантажні двері


def base(S, k, c, seed):
    S.rgb[:] = np.array(c, float); S.me[:] = 0; S.gl[:] = 95
    S.rgb[:] *= (1 + np.clip(K.n(k, 40, 40) * .015 + K.n(k, 6, 6) * .025, -.06, .05))[..., None]


def peel(S, k, amt=.18, seed=1):
    """поодинокі сколи"""
    e = K.n(k, 11, 7) * .45 + K.n(k, 37, 23) * .25 + K.n(k, 3, 5) * .2 - 1.75; S.area(aa(e, .02), A.PAL['alu'], 60, 60)


def wear(S, k, g=1.):
    S.dirt(np.clip((K.n(k, 4, 30) * .03 + K.n(k, 7, 5) * .035 - .03) * g, 0, .16), (96, 88, 70))


class Clean(Skin):
    """доглянутий літак: бруд і потьоки слабші, ніж у покинутого"""
    def dirt(self, a, *q): super().dirt(np.asarray(a) * .3, *q)

    def window(self, d, w, c, *q): super().window(d, w, (150, 146, 126), *q)


A.base, A.peel, A.wear, A.Skin = base, peel, wear, Clean


def paint_canopy():
    """шибка: світліша вгорі, світла рама; двері: стулки, завіси, ручка"""
    S = Clean(K, 'tarp'); _, _, w, h = K.reg['tarp']; base(S, 'tarp', CREAM, 5); u, v = np.meshgrid((np.arange(w) + .5) / w, 1 - (np.arange(h) + .5) / h)
    p = u < .48; e = np.minimum(np.minimum(u, .48 - u) / .48, np.minimum(v, 1 - v)); g = np.array((44, 54, 62)) + v[..., None] * (62, 70, 74); S.rgb[p] = g[p]; S.gl[p] = 235
    f = p & (e < .045); S.rgb[f] = (168, 168, 156); S.gl[f] = 90; S.rel[f] += 1
    q = (u - .5) / .5 * 1.5; z = v * 1.56; d = np.minimum(np.minimum(q, 1.5 - q), np.minimum(z, 1.56 - z)); S.line(np.where(u > .5, d - .02, 1), .010, .8, 2.4); S.line(np.where(u > .5, q - .75, 1), .006, .6, 1.8); S.rivets(np.where(u > .5, d - .06, 1), q + z, .05, .004, .2)
    for a, b in ((.02, .3), (.02, 1.2), (1.48, .3), (1.48, 1.2)): S.area(((np.abs(q - a) < .05) & (np.abs(z - b) < .03) & (u > .5)) * 1., (120, 120, 112))
    S.area(((np.abs(q - .82) < .05) & (np.abs(z - .75) < .012) & (u > .5)) * 1., (50, 50, 48))


def tex():
    K.name = K.nml = 'an2_parked'; K.rng = np.random.default_rng(7); K.alpha[:] = 255; K.rel[:] = 0; A.common(K); h = K.reg['glass'][3]
    K.cut(K.rgb, 'glass')[:] = np.linspace((66, 76, 84), (34, 42, 48), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 255; K.cut(K.gloss, 'glass')[:] = 235
    K.fill('cyl', (74, 74, 72), 60, 80, .05, .08); K.fill('case', (92, 98, 100), 80, 60, .04, .06); K.fill('dark', (18, 18, 16), 8); K.fill('hub', (96, 112, 92), 60, 0, .04, .06); K.fill('yel', (214, 172, 40), 80)
    K.fill('sred', (170, 26, 22), 200); K.fill('sgrn', (24, 130, 60), 200)
    for k, c, r, q in (('steel', (150, 152, 150), 2.0, 110), ('black', (30, 31, 32), 2.4, 0), ('main', A.PAL['c'], 2.0, 0), ('leg', (128, 134, 134), 2.0, 0), ('rail', (120, 122, 118), 2.0, 40), ('chrome', (180, 182, 178), 2.0, 170), ('white', A.PAL['wing'], 2.0, 0)): K.paint(k, c, r, .05, 100, q)
    A.paint_fus('parked'); S = Skin(K, 'fus'); Y_, T, Q, L = A.FUS.grid(K); xd, z = -Y_, Q[..., 2]
    zs = np.interp(xd, [-2.3, 8.6], [2.52, 2.74]); w = np.interp(xd, [-2.3, 1., 8.6], [.075, .075, .05]); S.area(aa(w - np.abs(z - zs), .008), BLUE)           # смуга від капота до хвоста
    S.area(aa(z - 2.66, .01) * (xd < -1.17), (36, 37, 38), 30, 0)                                                                      # чорний верх капота проти відблисків
    paint_canopy(); A.paint_wings('parked')
    for W, ks in ((A.UW, ('uwtR', 'uwbR', 'uwtL', 'uwbL')), (A.LW, ('lwtR', 'lwbR', 'lwtL', 'lwbL'))):                                   # червоні законцівки
        for k in ks: S = Clean(K, k); w = W[1 if k[-1] == 'R' else -1]; s, c, y = w.grid(K, k); S.area(aa(s - w.L + .10, .01), (168, 44, 32))
    K.save()


def prop(m):
    """гвинт АВ-2: чотири лопаті хрестом, жовті кінці, втулка"""
    c = P(-2.27, 0, 2.05) + (0, .30, 0); R = 1.675; st = [(.14, .13, 62, .10), (.32, .17, 52, .055), (.65, .235, 38, .034), (1.0, .245, 29, .025), (1.32, .215, 24, .018), (1.50, .18, 22, .013), (1.50, .18, 22, .013), (R - .05, .165, 21, .011), (R - .012, .125, 20, .008), (R, .07, 20, .006)]
    if Z.LOW: st = [st[i] for i in (0, 2, 5, 6, 9)]
    prof = [(-.5, 0), (-.22, .5), (.2, .42), (.5, 0), (.2, -.42), (-.22, -.5)]
    for b in range(4):
        a = math.radians(45 + 90 * b); u = np.array((math.cos(a), 0, math.sin(a))); t = np.array((-math.sin(a), 0, math.cos(a))); f = np.array((0, 1., 0)); rings = []
        for r, ch, pit, th in st: q = math.radians(pit); e = t * math.cos(q) + f * math.sin(q); n = -t * math.sin(q) + f * math.cos(q); rings.append((r, [c + u * r + e * (p * ch) + n * (h * th) for p, h in prof]))
        for (r0, A0), (r1, B0) in zip(rings, rings[1:]):
            if r1 - r0 < 1e-6: continue
            k = 'yel' if r0 >= 1.5 else 'black'; mid = np.mean(A0 + B0, 0)
            for i in range(6):
                j = (i + 1) % 6; q = [A0[i], A0[j], B0[j], B0[i]]; nn = np.cross(q[1] - q[0], q[3] - q[0]); nn /= np.linalg.norm(nn) + 1e-12
                if nn @ (np.mean(q, 0) - mid) < 0: nn = -nn
                face(m, q, nn, [Z.uv(k, r0 / 2, .2 + .1 * i), Z.uv(k, r0 / 2, .3 + .1 * i), Z.uv(k, r1 / 2, .3 + .1 * i), Z.uv(k, r1 / 2, .2 + .1 * i)])
    n = 12 if Z.LOW else 24; turn(m, [(0, -.16), (.10, -.15), (.15, -.10), (.15, .08), (.10, .13), (.085, .24), (.05, .27), (0, .275)], 'steel', c, (0, 1, 0), n, 40)


def quad(m, q, out, uv):
    """чотирикутник назовні від точки out; uv - ключ суцільної фарби або частина ділянки tarp"""
    q = [np.array(p, float) for p in q]; n = np.cross(q[2] - q[0], q[3] - q[1]); n /= np.linalg.norm(n) + 1e-12
    if n @ (np.mean(q, 0) - np.array(out, float)) < 0: n = -n
    if isinstance(uv, str): U = [Z.uv(uv, *w) for w in ((.1, .1), (.3, .1), (.3, .9), (.1, .9))]
    else: x0, y0, x1, y1 = uv; U = [Z.uv('tarp', *w) for w in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    face(m, q, n, U)


def canopy(m):
    """гранований ліхтар: три лобові шибки навскіс, вузький нижній і високий верхній ряд бічних, плаский дах; борти ширші за фюзеляж"""
    c = (0, Y(-.2), 2.6); top = [(-.62, .72, 3.30), (-.28, .82, 3.32), (.10, .82, 3.32), (.48, .82, 3.32)]; mid = [(-.862, .78, 2.98), (-.28, .925, 2.93), (.10, .925, 2.93), (.48, .925, 2.93)]; low = [(-1.02, .82, 2.77), (-.28, .955, 2.74), (.10, .955, 2.74), (.48, .955, 2.74)]
    F0, F1 = (-1.22, .38, 2.82), (-.70, .34, 3.33); pt = lambda q, s: (s * q[1], Y(q[0]), q[2])
    quad(m, [pt(F0, -1), pt(F0, 1), pt(F1, 1), pt(F1, -1)], c, PANE)
    for s in (-1, 1):
        L = lambda *q: [pt(w, s) for w in q]; quad(m, L(F0, low[0], top[0], F1), c, PANE)
        for a, b in ((0, 1), (1, 2), (2, 3)):
            quad(m, L(low[a], low[b], mid[b], mid[a]), c, PANE); quad(m, L(mid[a], mid[b], top[b], top[a]), c, PANE)
            quad(m, L((low[a][0], .91 if a else .76, 2.67), (low[b][0], .91, 2.67), low[b], low[a]), c, 'main')
        quad(m, L((-1.28, .36, 2.70), (-1.10, .66, 2.66), low[0], F0), c, 'main'); quad(m, L((-1.10, .66, 2.66), (low[0][0], .76, 2.67), low[0], low[0]), c, 'main')
        E = (.66, .70, 3.20); quad(m, L(low[3], (.70, .88, 2.67), (.70, .80, 2.96), mid[3]), c, 'main'); quad(m, L(mid[3], (.70, .80, 2.96), E, top[3]), c, 'main')
    quad(m, [pt((-1.28, .36, 2.70), -1), pt((-1.28, .36, 2.70), 1), pt(F0, 1), pt(F0, -1)], c, 'main'); quad(m, [pt(top[3], -1), pt(top[3], 1), pt((.66, .70, 3.20), 1), pt((.66, .70, 3.20), -1)], c, 'main'); R = [F1] + top
    for a, b in zip(R, R[1:]): quad(m, [pt(a, -1), pt(a, 1), pt(b, 1), pt(b, -1)], c, 'main')


def strut(m, A0, B0):
    """I-стійка з вилками вгорі й унизу"""
    A0, B0 = np.array(A0, float), np.array(B0, float); s = np.sign(A0[0]); st = ((0, .50), (.05, .46), (.13, .26), (.28, .20), (.68, .20), (.83, .30), (.92, .66), (1, .84)); st = st[::2] + st[-1:] if Z.LOW else st; R = []
    for t, w in st: c = A0 + (B0 - A0) * t; h = .034 if .1 < t < .9 else .022; R.append([c + (x * h, y * w / 2, 0) for x, y in ((0, 1), (1, .45), (1, -.45), (0, -1), (-1, -.45), (-1, .45))])
    for P0, P1 in zip(R, R[1:]):
        o = np.mean(P0 + P1, 0)
        for i in range(6): j = (i + 1) % 6; quad(m, [P0[i], P0[j], P1[j], P1[i]], o, 'white')


def struts(m):
    """стійки бікрила, розчалки, підкоси стабілізатора"""
    for s in (-1, 1):
        l, u = A.station(A.LW[s], 5.25)[0][2], A.station(A.UW[s], 5.45)[0][2]; strut(m, (s * 5.25, Y(1.25), l + .04), (s * 5.45, Y(1.35), u - .06))
        pipe(m, [(s * .45, Y(7.95), 2.62), (s * 1.45, Y(7.6), 3.52)], .035, 'white', 8 if not Z.LOW else 4)
        if Z.LOW: continue
        for xd in (.75, 1.35): pipe(m, [(s * .9, Y(xd), 3.56), (s * 5.25, Y(xd + .2), l + .1)], .007, 'steel', 4, caps=False); pipe(m, [(s * .9, Y(xd + .1), 1.3), (s * 5.45, Y(xd - .1), u - .1)], .007, 'steel', 4, caps=False)
        for W, sp in ((A.UW, 8.98), (A.LW, 7.02)): p = A.station(W[s], W[s].st[-1][0])[0]; turn(m, [(.045, -.05), (.04, .04), (.02, .08), (0, .09)], 'sred' if s < 0 else 'sgrn', (s * sp, p[1] - .55, p[2] + .02), (s, 0, 0), 10)


def engine(m):
    """двигун і капот з make_an2_wreck, але вихлоп соплом назад праворуч і круглий маслорадіатор знизу"""
    P0, B0 = A.pipe, A.box
    try: A.pipe = lambda m_, q, r, k, *a, **b: None if k == 'burn' else P0(m_, q, r, k, *a, **b); A.box = lambda *a: None; A.engine(m)
    finally: A.pipe, A.box = P0, B0
    n = 12 if Z.LOW else 24; c = P(-1.02, .97, 1.84); d = np.array((.10, -1, .02)); d /= np.linalg.norm(d)
    turn(m, [(0, -.76), (.05, -.74), (.12, -.66), (.145, -.45), (.145, -.02), (.135, 0), (.118, -.01), (.112, -.22), (0, -.23)], 'main', tuple(c), tuple(d), n, 50); turn(m, [(.113, -.20), (.1175, -.02)], 'burn', tuple(c), tuple(d), n, 50); turn(m, [(.112, -.21), (0, -.21)], 'dark', tuple(c), tuple(d), n, 50)
    c = P(-2.12, 0, 1.17); turn(m, [(0, -.66), (.12, -.62), (.18, -.45), (.19, -.03), (.18, 0), (.165, -.01), (.16, -.08)], 'main', tuple(c), (0, 1, 0), n, 50); turn(m, [(.165, -.07), (0, -.07)], 'dark', tuple(c), (0, 1, 0), n, 50)


def sides(m):
    """ілюмінатори накладками на обшивку, малий кормовий праворуч, вантажні двері з вікном ліворуч"""
    k = 13 if Z.LOW else 21
    def disc(s, wx, z, r, o):
        q = [(math.cos(a) * r, math.sin(a) * r) for a in np.linspace(0, 2 * math.pi, k)]; pt = lambda a, b: (s * (A.FUS_half(Y(wx), z + b) + o), Y(wx) + a, z + b); c = pt(0, 0)
        for (a, b), (e, f) in zip(q, q[1:]): Z.add_tri(m, [c, pt(a, b), pt(e, f)], [(s, 0, 0)] * 3, [Z.uv('glass', .5, .5 + v / r * .4) for v in (0, b, f)])
    for s in (-1, 1): [disc(s, wx, 2.35, .145, .008) for wx in (1., 1.5, 2., 2.5)]
    disc(1, 4.8, 2.50, .105, .008); zs = np.linspace(1.42, 2.98, 5 if Z.LOW else 11); xs = np.linspace(2.72, 4.22, 4); pt = lambda xd, z: (-(A.FUS_half(Y(xd), z) + .010), Y(xd), z); x0, _, x1, _ = DOOR
    for i in range(3):
        for z0, z1 in zip(zs, zs[1:]):
            U = lambda j, z: Z.uv('tarp', x0 + (x1 - x0) * j / 3, (z - 1.42) / 1.56); q = [pt(xs[i], z0), pt(xs[i + 1], z0), pt(xs[i + 1], z1), pt(xs[i], z1)]; v = np.array(q); n = np.cross(v[2] - v[0], v[3] - v[1]); n /= np.linalg.norm(n); face(m, q, n if n[0] < 0 else -n, [U(i, z0), U(i + 1, z0), U(i + 1, z1), U(i, z1)])
    disc(-1, 3.45, 2.55, .11, .018)


def build():
    lo = Z.LOW; m, g = Mesh(), Mesh(); F = A.FUS; S = sorted(F.S[:, 0]); ys = S if lo else sorted({*S, *[Y(q) for q in (-2.2, -1.9, -1.45, 0., 1., 2., 3., 3.5, 4.5, 5.5, 6.5, 7.5, 8.3)]} | set(np.linspace(Y(.4), Y(-1.5), 26)))   # густо біля кабіни: інакше смуга на текстурі йде хвилею
    ts = np.linspace(0, 1, 13) if lo else np.concatenate([np.linspace(0, .5, 17), np.linspace(.5, .95, 25)[1:], [1.]])
    F.mesh(m, [float(y) for y in ys], ts); F.cut(m, F.y0, -1, 'fus', 8, lambda p: Z.uv('fus', .99, .5))
    canopy(m); engine(m); A.gear(m, 'parked'); prop(m); sides(m)
    for s in (-1, 1): A.UW[s].mesh(m, 8 if lo else 16, sides=(s,)); A.LW[s].mesh(m, 8 if lo else 14, sides=(s,))
    box(m, -.32, .32, Y(1.9), Y(.15), 3.26, 3.57, 'main', .05); A.STAB.mesh(m, 10); A.FIN.mesh(m, 12, sides=(1,)); A.RUD.mesh(m, 8, sides=(1,)); struts(m)
    if not lo: pipe(m, [(0, Y(1.2), 3.6), (0, Y(1.3), 4.25)], .012, 'black', 6); pipe(m, [(0, Y(1.3), 4.24), (0, Y(7.9), 5.42)], .004, 'black', 4, caps=False)
    return moved(m, z=A.MR, pitch=A.TILT)


if __name__ == '__main__': tex(); K.export('aircraft/an2_parked', lambda m: m.tris.extend(build().tris), A.LODS)
