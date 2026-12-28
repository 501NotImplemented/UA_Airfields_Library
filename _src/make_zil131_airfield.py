"""Аеродромні машини на ЗІЛ-131: гідроагрегат УПГ-300, киснева станція АКЗС-75М-131-П, повітрозаправник ВЗ-20-350.

Креслень кузовів у відкритому доступі не знайдено, тому розміри зняті з фото (база 3350 + 1250 мм):
АКЗС - майже ортогональне фото збоку (коробка Armory M72305b, номер 25/1072, аеродром ВПС України), 120.6 px/м;
ВЗ-20-350 - фото ззаду праворуч (коробка Armory M72304b), перераховано через перспективу коліс, точність близько 5 см;
УПГ-300 - габарити 7447 x 2500 x 2480 мм (aviaros.narod.ru/upg-300.htm), фото kolesa.ru (2015) і tehclub.com.
Припущення: задня стінка УПГ і ВЗ, лівий борт ВЗ, правий борт УПГ (дзеркально лівому), ящик АКБ на ВЗ.
Написи українські: «МЕДИЧНИЙ КИСЕНЬ», «СТИСНЕНЕ ПОВІТРЯ», «УПГ-300»; знаки ADR 2.2, 5.1 і 25/1072. Без номерів і емблем.
Осі: x праворуч, y уперед, z вгору (див. make_ac40, звідки кабіна, передок і рама).
Запуск: python make_zil131_airfield.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import make_ac40 as C
from library_paths import object_path
from xpobj import Mesh, write_obj8

A, Z = C.A, C.Z
uv, grid, cap, rext, revolve, tube, boxr, flat, rounded, offset, sweep, obox, cable = (
    Z.uv, Z.grid, Z.cap, Z.rext, Z.revolve, Z.tube, Z.boxr, Z.flat, Z.rounded, Z.offset, Z.sweep, A.obox, A.cable)
AXM, AXR = A.AXM, A.AXR
FONT = 'C:/Windows/Fonts/arialbd.ttf'


# ---------------------------------------------------------------- спільні деталі
def make_uv(yr, zr):
    def f(p, n, c):
        a = np.abs(n); u = (p[1] - yr[0]) / (yr[1] - yr[0]); v = (p[2] - zr[0]) / (zr[1] - zr[0])
        if a[2] > max(a[0], a[1]): return uv('bodytop', (p[0] + 1.25) / 2.5, u) if n[2] > 0 else uv('chassis', .5, .5)
        if a[1] > a[0]: return uv('crear', (p[0] + 1.25) / 2.5, v) if n[1] < 0 else uv('bodyend', (1.25 - p[0]) / 2.5, v)
        return uv('body', u if n[0] > 0 else 1 - u, v)                                       # напис читається з обох бортів
    return f


def loft(m, prof, ys, r, nr, uvf):
    """кузов: опуклий переріз prof(y) -> [(x, z)] уздовж станцій ys (подвоєна станція = злам), торці заокруглені радіусом r"""
    e0, e1 = ys[0], ys[-1]; ph = [math.pi / 2 * (1 - k / nr) for k in range(nr + 1)]; lst = [(r - r * math.sin(a), r - r * math.cos(a)) for a in ph]
    rows = [(e0 + a, d) for a, d in lst] + [(y, 0) for y in ys[1:-1]] + [(e1 - a, d) for a, d in reversed(lst)]
    G = [[np.array([x, y, z]) for x, z in (offset(prof(y), d) if d > 1e-6 else prof(y))] for y, d in rows]
    def out(p, n):
        q = np.asarray(prof(p[1])); c = np.array([0, min(max(p[1], e0 + .5), e1 - .5), (q[:, 1].min() + q[:, 1].max()) / 2]); return n if np.dot(n, p - c) >= 0 else -n
    grid(m, G, uvf, close_j=True, nfix=out); cap(m, G[0], (0, -1, 0), uvf); cap(m, G[-1], (0, 1, 0), uvf)


def band(m, prof, y0, y1, d, uvf):
    """накладна смуга навколо кузова (стик листів)"""
    G = [[np.array([x, y, z]) for x, z in offset(prof(y), -k)] for y, k in ((y0, -.001), (y0 + .004, d), (y1 - .004, d), (y1, -.001))]
    def out(p, n): q = np.asarray(prof(p[1])); return n if np.dot(n, p - np.array([0, p[1], (q[:, 1].min() + q[:, 1].max()) / 2])) >= 0 else -n
    grid(m, G, uvf, close_j=True, nfix=out)


def door(m, s, poly, W, uvf, hi, r=.03, t=.012):
    """стулка борту x = s * W: темний контур щілини й плита"""
    P = rounded(poly, r, 3 if hi else 1)
    if hi: rext(m, offset(P, -.008), *sorted((s * (W - .01), s * (W + .003))), 0, flat('dark'), 'x', 0)
    rext(m, P, *sorted((s * (W - .01), s * (W + t))), .005 if hi else 0, uvf, 'x', 1 if hi else 0)


def rdoor(m, x0, x1, z0, z1, y, uvf, hi, r=.03):
    """стулка задньої стінки"""
    P = rounded([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], r, 3 if hi else 1)
    if hi: rext(m, offset(P, -.008), y - .003, y + .01, 0, flat('dark'), 'y', 0)
    rext(m, P, y - .012, y + .01, .005 if hi else 0, uvf, 'y', 1 if hi else 0)


def latch(m, s, y, z, x, hi, rear=False):
    """утоплена ручка-засувка; rear - на задній стінці (y, x міняються ролями)"""
    if not hi: return
    if rear: boxr(m, y - .022, y + .022, x - .016, x, z - .055, z + .055, 'dark', .006); boxr(m, y - .011, y + .011, x - .028, x - .010, z - .045, z + .045, 'steel', .004); return
    boxr(m, s * x, s * (x + .004), y - .030, y + .030, z - .065, z + .065, 'dark', .001); boxr(m, s * x, s * (x + .022), y - .012, y + .012, z - .050, z + .050, 'steel', .005)


def lever(m, s, y, z, x, hi, d=1):
    """горизонтальна поворотна ручка УПГ у заглибині"""
    if not hi: return
    boxr(m, s * x, s * (x + .003), y - .05, y + .05, z - .035, z + .035, 'dark', .001)
    tube(m, (s * x, y, z), (s * (x + .03), y, z), .018, 'chrome', 10); boxr(m, s * (x + .016), s * (x + .032), y - .015, y + d * .12, z - .011, z + .011, 'chrome', .005)


def louvres(m, O, eu, ev, en, w, h, n, hi, col=None):
    """жалюзі w x h з центром O: темна ніша й похилі пластини; eu - уздовж пластин, ev - угору, en - назовні"""
    O, eu, ev, en = (np.asarray(v, float) for v in (O, eu, ev, en))
    obox(m, O, eu * w / 2, ev * h / 2, en * .004, 'dark')
    for k in range(n if hi else 0): obox(m, O + ev * ((k + .5) / n - .5) * h + en * .012, eu * w / 2, ev * h / n * .34 - en * .010, np.cross(eu, ev * .9 - en * .4) * .003, col or PAINT)


PAINT = 'dark'


def spare(m, x, y, z, seg):
    """запасне колесо поперек рами за кабіною, з кронштейном"""
    t = Mesh(); A.wheel(t, 0, 0, 0, 1, 32 if seg > 12 else seg); R_ = np.array([[0, -1., 0], [1, 0, 0], [0, 0, 1]]); c = np.array([x, y, z])
    m.tris += [tuple((R_ @ p + c, R_ @ n, u) for p, n, u in q) for q in t.tris]
    for s in (-1, 1): tube(m, (x + s * .30, y - .155, 1.0), (x + s * .10, y - .155, z + .05), .022, 'chassis', 10 if seg > 12 else 4)
    boxr(m, x - .40, x + .40, y - .17, y + .17, 1.0, 1.045, 'chassis', .01); tube(m, (x, y - .17, z), (x, y + .12, z), .03, 'chassis', 10 if seg > 12 else 4)


def battery(m, seg, uvn):
    """ребристий ящик акумуляторів ліворуч за кабіною"""
    hi = seg > 12; x0, x1, y0, y1, z0, z1 = -1.10, -.58, 3.84, 4.22, 1.08, 1.76
    rext(m, rounded([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], .03, 3 if hi else 1), y0, y1, .015, flat(uvn), 'y', 2 if hi else 1)
    if hi:
        for k in range(5): y = y0 + .05 + k * .07; boxr(m, x0 - .012, x0 + .01, y - .012, y + .012, z0 + .05, z1 - .08, uvn, .005)
        boxr(m, x0 - .012, x1 + .012, y0 - .012, y1 + .012, z1 - .04, z1 + .012, uvn, .008)
        for y in (y0 + .08, y1 - .08): boxr(m, x0 - .025, x0 - .005, y - .012, y + .012, z1 - .09, z1 - .02, 'steel', .004)
    for y in (y0 + .06, y1 - .06): boxr(m, x0 + .02, -.40, y - .02, y + .02, .98, 1.08, 'chassis', .006)


def rear_gear(m, seg, yb, z, flaps=True):
    """ліхтарі, буфери, бризковики; yb - площина задньої стінки"""
    hi = seg > 12; sg = 16 if hi else 5
    for s in (-1, 1):
        boxr(m, s * .80, s * 1.10, yb, yb + .05, z - .065, z + .065, 'chassis', .012)
        for x, nm in ((1.03, 'amber'), (.90, 'red')):
            revolve(m, [(.054, -.004), (.054, .020), (.048, .022)], (s * x, yb, z), (0, -1, 0), flat('black'), sg, caps=False)
            revolve(m, [(.048, .018), (.034, .032), (.0, .038)], (s * x, yb, z), (0, -1, 0), flat(nm), sg, caps=False)
        if flaps: boxr(m, s * .72, s * 1.09, .60, .615, .36, 1.12, 'black', .003)


def extinguisher(m, x, y, z, seg):
    revolve(m, [(.0, .0), (.055, .0), (.06, .01), (.06, .30), (.04, .34), (.018, .35), (.018, .38), (.0, .38)], (x, y, z), (0, 0, 1), flat('red'), 16 if seg > 12 else 6, caps=False, face='out')
    if seg > 12: boxr(m, x - .015, x + .015, y - .05, y + .03, z + .38, z + .41, 'black', .005); [revolve(m, [(.062, k), (.062, k + .02)], (x, y, z), (0, 0, 1), flat('steel'), 16, caps=False) for k in (.06, .24)]


# ---------------------------------------------------------------- АКЗС-75М-131-П
AK_W = 1.21
def ak_prof(y):
    zt = float(np.interp(y, [0, 1.21], [2.19, 2.30])); zb = float(np.interp(y, [.79, 1.12], [1.10, 1.28])); W = AK_W
    return rounded([(-W, zb), (W, zb), (W, zt), (0, zt + .05), (-W, zt)], .09, 3 if not Z.LOW else 1)


def akzs(m, seg, f):
    hi = seg > 12
    loft(m, ak_prof, [.0, .40, .79, .79, 1.12, 1.12, 1.21, 2.0, 2.9, 3.80], .06, 3 if hi else 1, f)
    for y in (.44, .81, 1.48, 2.58, 3.53) if hi else (): band(m, ak_prof, y - .028, y + .028, .005, f)
    for s in (-1, 1):
        for y0, y1 in ((1.53, 2.54), (2.63, 3.49), (.86, 1.44)):
            door(m, s, [(y0, 1.34), (y1, 1.34), (y1, 2.08), (y0, 2.08)], AK_W, f, hi)
            for y in ((y0 + y1) / 2,) if y1 - y0 < .7 else (y0 + .16, y1 - .16): latch(m, s, y, 1.40, AK_W + .010, hi)
            for y in (y0 + .12, y1 - .12) if hi else (): tube(m, (s * (AK_W + .012), y - .05, 2.085), (s * (AK_W + .012), y + .05, 2.085), .011, PAINT, 8)
        if hi: boxr(m, s * (AK_W - .01), s * (AK_W + .030), .10, 3.70, 2.112, 2.124, PAINT, .003)            # водостік над стулками
        for y in (1.75, 2.45, 3.3): boxr(m, s * .42, s * 1.05, y - .035, y + .035, 1.16, 1.285, 'chassis', .006)   # поперечки підрамника
        boxr(m, s * .42 - .05, s * .42 + .05, .20, 3.80, 1.02, 1.17, 'chassis', .01)
    for x0, x1 in ((-1.12, -.015), (.015, 1.12)): rdoor(m, x0, x1, 1.20, 2.02, 0, f, hi)
    if hi:
        boxr(m, -1.15, 1.15, -.030, .01, 2.055, 2.067, PAINT, .003); boxr(m, -.02, .02, -.020, .0, 1.22, 2.0, PAINT, .004)
        for z in (1.35, 1.85): latch(m, 1, .07, z, -.010, hi, rear=True)
        for x in (-1.13, 1.13):
            for z in (1.32, 1.61, 1.90): tube(m, (x, -.012, z - .04), (x, -.012, z + .04), .011, 'chassis', 8)
    rear_gear(m, seg, .02, 1.00); boxr(m, -1.10, 1.10, .05, .12, .93, 1.07, 'chassis', .01)
    for s in (-1, 1): boxr(m, s * .42 - .04, s * .42 + .04, .08, .40, .80, 1.04, 'chassis', .008)
    for x, y in ((-.75, 3.35), (.55, 2.1)): revolve(m, [(.07, -.02), (.07, .05), (.11, .055), (.11, .08), (.0, .10)], (x, y, 2.33), (0, 0, 1), flat(PAINT), 14 if hi else 5, caps=False, face='out')   # дефлектори
    # прожектор на задньому краї даху
    boxr(m, .78, .94, .10, .22, 2.18, 2.25, 'chassis', .01); revolve(m, [(.0, .10), (.05, .09), (.085, .04), (.09, -.03), (.085, -.035)], (.86, .15, 2.33), (0, 1, 0), flat(PAINT), 18 if hi else 6, caps=False)
    revolve(m, [(.0, .0), (.085, .0)], (.86, .118, 2.33), (0, -1, 0), C.lamp_uv('lamp', .86, 2.33, .17), 18 if hi else 6, caps=False, face=1)
    # маячок на кабіні, вогнегасник, ящик, запаска
    revolve(m, [(.085, .0), (.085, .025), (.07, .03)], (-.10, 4.85, 2.505), (0, 0, 1), flat('black'), 18 if hi else 6, caps=False); revolve(m, [(.068, .025), (.066, .10), (.05, .135), (.0, .145)], (-.10, 4.85, 2.505), (0, 0, 1), flat('amber'), 18 if hi else 6, caps=False, face='out')
    extinguisher(m, -.82, 4.20, 1.86, seg); boxr(m, -.90, -.74, 4.12, 4.265, 1.84, 1.86, 'chassis', .003)
    battery(m, seg, 'black'); spare(m, .35, 3.99, 1.63, seg)


# ---------------------------------------------------------------- ВЗ-20-350
VZ_W, VZ0, VZ1 = 1.10, .36, 3.68
def vz_prof(y): W = VZ_W; return rounded([(-W, 1.40), (W, 1.40), (W, 2.31), (0, 2.345), (-W, 2.31)], .13, 4 if not Z.LOW else 1)


def vz20(m, seg, f):
    hi = seg > 12
    loft(m, vz_prof, [VZ0, 1.2, 2.0, 2.9, VZ1], .10, 4 if hi else 1, f)
    for s in (-1, 1):
        dd = [(.50, 1.30), (1.36, 2.36), (2.43, 3.55)] if s > 0 else [(.49, 1.61), (1.68, 2.68), (2.74, 3.54)]   # лівий борт припущено дзеркальним: напис на обох лягає однаково
        for y0, y1 in dd:
            door(m, s, [(y0, 1.50), (y1, 1.50), (y1, 2.13), (y0, 2.13)], VZ_W, f, hi, .05)
            for y in ((y0 + y1) / 2,) if y1 - y0 < .9 else (y0 + .22, y1 - .22): latch(m, s, y, 1.60, VZ_W + .010, hi)
        for y0, y1 in dd if hi else ():
            for y in (y0 + .14, y1 - .14): tube(m, (s * (VZ_W + .008), y - .05, 2.14), (s * (VZ_W + .008), y + .05, 2.14), .011, PAINT, 8)
    rdoor(m, -.92, .92, 1.50, 2.13, VZ0, f, hi, .05)
    for x in (-.60, .60): latch(m, 1, x, 1.60, VZ0 - .010, hi, rear=True)
    # платформа: настил, обв'язка, поперечки, відкоси
    rext(m, rounded([(-1.20, 1.335), (1.20, 1.335), (1.20, 1.40), (-1.20, 1.40)], .012, 1), .0, 3.80, .01, flat(PAINT), 'y', 1)
    for s in (-1, 1):
        boxr(m, s * 1.16, s * 1.21, .02, 3.78, 1.27, 1.345, PAINT, .006); boxr(m, s * .42 - .05, s * .42 + .05, .10, 3.80, 1.02, 1.20, 'chassis', .01)
        for y in (.28, .90, 2.0, 3.20, 3.65):
            boxr(m, s * .0, s * 1.16, y - .035, y + .035, 1.19, 1.336, 'chassis', .006)
        for y in (.28, 2.0, 3.20): tube(m, (s * .46, y, 1.04), (s * 1.05, y, 1.21), .020, 'chassis', 8 if hi else 4)
        for y in (.75, 1.9, 3.0) if hi else (): tube(m, (s * 1.135, y, 1.40), (s * 1.135, y, 1.425), .010, 'steel', 6); tube(m, (s * 1.135, y - .06, 1.425), (s * 1.135, y + .06, 1.425), .009, 'steel', 6)   # скоби для троса
        boxr(m, s * 1.05, s * 1.12, .02, .06, 1.05, 1.27, 'chassis', .005)
    boxr(m, -1.18, 1.18, .0, .05, 1.26, 1.345, PAINT, .006)
    rear_gear(m, seg, .02, 1.06); boxr(m, -1.12, 1.12, .05, .12, .99, 1.12, 'chassis', .01)
    # рим-болти й поворотний прожектор
    for x, y in ((-.95, .75), (.95, .75), (-.95, 3.25), (.95, 3.25)) if hi else (): revolve(m, [(.026, -.009), (.036, .0), (.026, .009), (.018, .0)], (x, y, 2.328), (1, 0, 0), flat('steel'), 12, caps=False)
    tube(m, (.85, .58, 2.28), (.85, .58, 2.38), .02, 'chassis', 8); revolve(m, [(.0, .09), (.05, .08), (.08, .03), (.085, -.03), (.08, -.035)], (.85, .58, 2.45), (0, 1, 0), flat(PAINT), 18 if hi else 6, caps=False)
    revolve(m, [(.0, .0), (.08, .0)], (.85, .548, 2.45), (0, -1, 0), C.lamp_uv('lamp', .85, 2.45, .16), 18 if hi else 6, caps=False, face=1)
    extinguisher(m, -.82, 4.20, 1.86, seg); boxr(m, -.90, -.74, 4.12, 4.265, 1.84, 1.86, 'chassis', .003)
    battery(m, seg, PAINT); spare(m, .45, 4.01, 1.63, seg)


# ---------------------------------------------------------------- УПГ-300
UP_W, UP0, UP1 = 1.24, -.40, 3.50
def up_prof(y): W = UP_W; return rounded([(-W, 1.20), (W, 1.20), (W, 2.17), (-W, 2.17)], .035, 3 if not Z.LOW else 1)
def hood_zt(y): return float(np.interp(y, [UP0, UP1], [2.38, 2.48]))
def up_hood(y): zt = hood_zt(y); return rounded([(-.98, 2.14), (.98, 2.14), (.82, zt), (-.82, zt)], .06, 3 if not Z.LOW else 1)


def hood_uv(p, n, c):                                                                       # білий кожух бере середину bodytop; борти розгорнуті вбік
    x = min(max(p[0], -.82), .82) + math.copysign((2.48 - p[2]) * .45, p[0]) * (abs(p[0]) > .80); return uv('bodytop', (x + 1.25) / 2.5, (p[1] - UP0) / (UP1 - UP0))


def upg(m, seg, f):
    hi = seg > 12; W = UP_W
    loft(m, up_prof, [UP0, .5, 1.5, 2.5, UP1], .035, 3 if hi else 1, f)
    rext(m, rounded([(UP0 + .01, .86), (.52, .86), (.76, 1.10), (.76, 1.20), (UP0 + .01, 1.20)], .012, 2), -W, W, .012, f, 'x', 1)   # низ кузова за візком
    for s in (-1, 1):
        rext(m, rounded([(.78, 1.10), (UP1 - .02, 1.10), (UP1 - .02, 1.22), (.78, 1.22)], .012, 2), *sorted((s * (W - .05), s * W)), .010, f, 'x', 1)   # спідниця над колесами
        door(m, s, [(1.17, 1.46), (3.40, 1.46), (3.40, 2.10), (1.17, 2.10)], W, f, hi, .05)
        door(m, s, [(-.28, 1.24), (.50, 1.24), (1.08, 1.55), (1.08, 2.10), (-.28, 2.10)], W, f, hi, .05)
        if hi:
            boxr(m, s * (W - .01), s * (W + .035), 1.50, 3.05, 1.415, 1.432, PAINT, .004); boxr(m, s * (W - .01), s * (W + .028), UP0 + .04, UP1 - .04, 2.135, 2.150, PAINT, .004)
        door(m, s, [(2.90, 1.15), (3.40, 1.15), (3.40, 1.38), (2.90, 1.38)], W, f, hi, .03); door(m, s, [(1.78, 1.15), (2.02, 1.15), (2.22, 1.37), (1.58, 1.37)], W, f, hi, .04)
        for y, z, d in ((3.30, 1.55, -1), (1.30, 1.55, 1), (.98, 1.66, -1), (-.16, 1.40, 1)): lever(m, s, y, z, W + .010, hi, d)
        for y, z in ((3.15, 1.19), (1.90, 1.19)): latch(m, s, y, z, W + .010, hi)
        yc, zc, hw, hh = 2.28, 1.80, .44, .124; xp = s * (W + .0145)                             # табличка посередині великої стулки
        boxr(m, s * (W + .008), s * (W + .0135), yc - hw - .004, yc + hw + .004, zc - hh - .004, zc + hh + .004, 'dark', .001)
        cap(m, [np.array([xp, yc + a * hw, zc + b * hh]) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], (s, 0, 0), lambda p, n, c, s=s: uv('sign', .5 + s * (p[1] - yc) / (2 * hw), .5 + (p[2] - zc) / (2 * hh)))
        # леєр уздовж борту й накладки кожуха
        z = 2.30; x = s * (W - .05); sg = 10 if hi else 4
        pts = [(x, UP0 + .06, 2.16), (x, UP0 + .06, z - .04), (x, UP0 + .10, z), (x, 3.34, z), (x, 3.38, z - .04), (x, 3.38, 2.16)]
        for a, b in zip(pts, pts[1:]): tube(m, a, b, .013, PAINT, sg)
        for y in (.3, .95, 1.6, 2.2, 2.8): tube(m, (x, y, 2.16), (x, y, z), .010, PAINT, 8 if hi else 4, caps=False)
        for y0, y1, kind in ((2.98, 3.38, 'l'), (2.0, 2.86, 'p'), (1.02, 1.88, 'p'), (.55, .92, 'l'), (-.28, .45, 'p')):
            yc = (y0 + y1) / 2; zt = hood_zt(yc); e = np.array([s * -.16, 0, zt - 2.14]); L = np.linalg.norm(e); ev = e / L; en = np.array([s * ev[2], 0, -s * ev[0]]); O = np.array([s * .98, yc, 2.14]) + e * .54
            if kind == 'l': louvres(m, O + en * .002, (0, 1, 0), ev, en, y1 - y0, L * .50, 4, hi, 'HOODC')
            elif hi:                                                                        # видавка: овальна плита зі скосом
                Q = rounded([(y0, -L * .20), (y1, -L * .20), (y1, L * .20), (y0, L * .20)], L * .19, 4); T = lambda q, h: O + np.array([0, q[0] - yc, 0]) + ev * q[1] + en * h
                top = offset(Q, .018); wh = lambda p, n, c: uv('bodytop', .5, (p[1] - UP0) / (UP1 - UP0))
                grid(m, [[T(q, -.004) for q in Q], [T(q, .010) for q in top]], wh, close_j=True, nfix=lambda p, n: n if np.dot(n, en) >= 0 else -n); cap(m, [T(q, .010) for q in top], en, wh)
    loft(m, up_hood, [UP0 + .10, 1.0, 2.2, UP1 - .02], .07, 3 if hi else 1, hood_uv)
    for y0, y1 in ((.1, 1.0), (1.2, 2.1), (2.3, 3.2)) if hi else ():                         # кришки на кожусі
        z = hood_zt((y0 + y1) / 2); b = (hood_zt(y1) - hood_zt(y0)) / 2
        obox(m, (0, (y0 + y1) / 2, z + .004), (.62, 0, 0), (0, (y1 - y0) / 2, b), (0, 0, .010), 'HOODC'); boxr(m, -.10, .10, y1 - .10, y1 - .07, z + b + .010, z + b + .035, 'steel', .004)
    louvres(m, (0, UP1 + .002, 1.74), (1, 0, 0), (0, 0, 1), (0, 1, 0), 2.0, .66, 12, hi)     # жалюзі радіаторів за кабіною
    rdoor(m, -1.10, 1.10, 1.42, 2.08, UP0, f, hi, .05)
    for x in (-.75, .75): latch(m, 1, x, 1.52, UP0 - .010, hi, rear=True)
    if hi: boxr(m, -1.14, 1.14, UP0 - .030, UP0 + .01, 2.112, 2.124, PAINT, .003)
    for x in (-.35, .35): revolve(m, [(.085, -.012), (.085, .010), (.066, .012), (.060, .003), (.0, .003)], (x, UP0 + .01, 1.02), (0, -1, 0), flat('dark'), 18 if hi else 6, caps=False)   # патрубки
    rear_gear(m, seg, UP0 - .01, 1.02, flaps=False)
    for s in (-1, 1):
        boxr(m, s * .42 - .05, s * .42 + .05, UP0 + .10, 3.60, 1.02, 1.20, 'chassis', .01); boxr(m, s * .42 - .04, s * .42 + .04, -.36, .32, .78, 1.02, 'chassis', .008)
        boxr(m, s * .72, s * 1.09, .56, .575, .36, .90, 'black', .003)
    boxr(m, -.95, .95, UP0 - .02, UP0 + .08, .72, .85, 'chassis', .012); tube(m, (0, UP0 - .02, .78), (0, UP0 - .10, .78), .035, 'chassis', 10 if hi else 4)
    if hi: revolve(m, [(.05, -.02), (.07, 0), (.05, .02), (.03, 0)], (0, UP0 - .14, .78), (0, 0, 1), flat('chassis'), 14, caps=False)
    tube(m, (-.35, 3.48, 1.15), (-.35, 3.68, 1.15), .05, 'steel', 12 if hi else 4); tube(m, (-.35, 3.68, 1.12), (-.35, 3.68, 2.42), .045, 'chassis', 14 if hi else 5); tube(m, (-.35, 3.68, 2.42), (-.35, 3.60, 2.52), .045, 'chassis', 14 if hi else 5)   # вихлоп агрегату
    battery(m, seg, PAINT); spare(m, .45, 4.01, 1.60, seg)


def tanks(m, seg):
    """два паливні баки по 170 л"""
    hi = seg > 12
    for s in (-1, 1):
        rext(m, rounded([(s * .50, .62), (s * 1.02, .62), (s * 1.02, 1.00), (s * .50, 1.00)], .09, 4 if hi else 1), 3.26, 4.24, .03, flat('tank'), 'y', 3 if hi else 1)
        for y in (3.50, 4.00):
            if hi: rext(m, rounded([(s * .494, .614), (s * 1.026, .614), (s * 1.026, 1.006), (s * .494, 1.006)], .094, 4), y - .02, y + .02, .002, flat('chassis'), 'y', 1)
            boxr(m, s * .40, s * .56, y - .03, y + .03, .70, .96, 'chassis', .006)
        revolve(m, [(.045, -.02), (.045, .03), (.055, .032), (.055, .055), (.0, .06)], (s * .90, 3.75, 1.0), (0, 0, 1), flat('steel'), 14 if hi else 5, caps=False, face='out')


# ---------------------------------------------------------------- написи й знаки
class Marks:
    """малювання на ділянці в метрах машини: u - уздовж тексту зліва направо, z - угору"""
    def __init__(self, d, yr, zr): self.d, self.im, self.yr, self.zr = d, d._image, yr, zr
    def panel(self, name, u0, z0, w, h, paint, span=None):
        x, y, W, H = A.REG[name]; L = span or self.yr[1] - self.yr[0]; zl, zh = self.zr
        t = Image.new('RGBA', (int(w * 500), int(h * 500)), (0, 0, 0, 0)); paint(ImageDraw.Draw(t), *t.size)
        b = [round(x + u0 / L * W), round(y + H - (z0 + h - zl) / (zh - zl) * H), round(x + (u0 + w) / L * W), round(y + H - (z0 - zl) / (zh - zl) * H)]
        t = t.resize((b[2] - b[0], b[3] - b[1]), Image.LANCZOS); self.im.paste(t.convert('RGB'), b[:2], t.getchannel('A'))
    def seam(self, name, rel, ys):
        """ряди заклепок обабіч стиків"""
        x, y, W, H = A.REG[name]
        for ym in ys:
            for cx in {int(x + (ym - self.yr[0]) / (self.yr[1] - self.yr[0]) * W), int(x + (self.yr[1] - ym) / (self.yr[1] - self.yr[0]) * W)} if name == 'body' else {0}:
                for ry in range(y + 5, y + H - 5, 9): rel[ry - 1:ry + 2, cx - 1:cx + 2] += 1.0


def fill_rect(d, name, col): x, y, w, h = A.REG[name]; d.rectangle([x, y, x + w - 1, y + h - 1], fill=col)


# трафаретні літери, як на фото: вузькі, ламані, з перемичками; сітка 4 x 7, y вниз: (лінії, перемички (x, y))
_O = [(0, 1), (1, 0), (3, 0), (4, 1), (4, 6), (3, 7), (1, 7), (0, 6), (0, 1)]
GLYPH = {
    'С': ([[(4, 1.9), (4, 1), (3, 0), (1, 0), (0, 1), (0, 6), (1, 7), (3, 7), (4, 6), (4, 5.1)]], [(2, 0), (2, 7)]), 'О': ([_O], [(2, 0), (2, 7)]), '0': ([_O], [(2, 0), (2, 7)]),
    'Т': ([[(0, 0), (4, 0)], [(2, 1.1), (2, 7)]], []), 'И': ([[(0, 0), (0, 7)], [(4, 0), (4, 7)], [(.9, 5.1), (3.1, 1.9)]], []),
    'Й': ([[(0, 0), (0, 7)], [(4, 0), (4, 7)], [(.9, 5.1), (3.1, 1.9)], [(1.1, -1.5), (2.9, -1.5)]], []), 'Н': ([[(0, 0), (0, 7)], [(4, 0), (4, 7)], [(1.05, 3.5), (4, 3.5)]], []),
    'Е': ([[(4, 0), (0, 0), (0, 7), (4, 7)], [(1.05, 3.5), (3.4, 3.5)]], []), 'П': ([[(0, 7), (0, 0), (4, 0), (4, 7)]], [(1.3, 0)]), 'І': ([[(0, 0), (0, 7)]], []),
    'В': ([[(0, 0), (0, 7)], [(0, 0), (3, 0), (4, 1), (4, 2.5), (3.2, 3.5), (4, 4.5), (4, 6), (3, 7), (0, 7)], [(0, 3.5), (3.2, 3.5)]], [(1.2, 0), (1.2, 3.5), (1.2, 7)]),
    'Р': ([[(0, 7), (0, 0), (3, 0), (4, 1), (4, 3), (3, 4), (0, 4)]], [(1.2, 0), (1.2, 4)]), 'Я': ([[(4, 7), (4, 0), (1, 0), (0, 1), (0, 3), (1, 4), (4, 4)], [(2.1, 4), (.2, 7)]], [(2.9, 0), (2.9, 4)]),
    'М': ([[(0, 7), (0, 0), (2.3, 3.6), (4.6, 0), (4.6, 7)]], []), 'Д': ([[(0, 7.9), (0, 6.3), (4.4, 6.3), (4.4, 7.9)], [(.8, 5.2), (1.5, 0), (3.6, 0), (3.6, 6.3)]], [(2.5, 0)]),
    'Ч': ([[(0, 0), (0, 3), (1, 4), (3, 4)], [(4, 0), (4, 7)]], []), 'К': ([[(0, 0), (0, 7)], [(4, 0), (1.2, 3.5), (4, 7)]], []),
    'Ь': ([[(0, 0), (0, 7), (3, 7), (4, 6), (4, 4.5), (3, 3.5), (0, 3.5)]], [(1.2, 3.5), (1.2, 7)]), 'У': ([[(0, 0), (0, 2.6), (1, 3.7), (3, 3.7)], [(4, 0), (4, 6), (3, 7), (.6, 7)]], []),
    'Г': ([[(0, 7), (0, 0), (4, 0)]], []), '-': ([[(.5, 3.5), (3.5, 3.5)]], []), '3': ([[(0, 1.4), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2.5), (3.2, 3.5), (4, 4.5), (4, 6), (3, 7), (1, 7), (0, 6), (0, 5.6)], [(1.5, 3.5), (3.2, 3.5)]], [(2, 0), (2, 7)])}


def text(s, col, xs=.82):
    """напис трафаретом без розтягування: висота літери - 7/10.4 висоти панелі, рядок посередині; xs - звуження"""
    def p(t, w, h):
        k = 3; u = h * k / 10.4; th = 1.3 * u; big = Image.new('L', (w * k, h * k), 0); D = ImageDraw.Draw(big)
        adv = [3.2 if c == ' ' else max(x for L in GLYPH[c][0] for x, _ in L) + 2.5 for c in s]; x0 = (w * k - (sum(adv) - 2.5) * u * xs) / 2
        assert x0 >= 0, 'напис ширший за панель: ' + s
        for c, a in zip(s, adv):
            if c != ' ':
                P = lambda q: (x0 + q[0] * u * xs, (q[1] + 2.2) * u)
                for L in GLYPH[c][0]:
                    q = [P(v) for v in L]; D.line(q, fill=255, width=int(th * .9), joint='curve')
                    for e, b in ((q[0], q[1]), (q[-1], q[-2])):                              # прямі торці на пів товщини далі
                        g = math.hypot(e[0] - b[0], e[1] - b[1]); d_ = ((e[0] - b[0]) / g * th * .45, (e[1] - b[1]) / g * th * .45); D.line([e, (e[0] + d_[0], e[1] + d_[1])], fill=255, width=int(th * .9))
                for v in GLYPH[c][1]: gx, gy = P(v); D.rectangle([gx - .22 * u, gy - .8 * u, gx + .22 * u, gy + .8 * u], fill=0)
            x0 += a * u * xs
        m_ = big.resize((w, h), Image.LANCZOS).point(lambda v: int(v * .93)); t._image.paste(Image.new('RGBA', (w, h), col + (255,)), (0, 0), m_)
    return p


def solid(col): return lambda t, w, h: t.rectangle([0, 0, w, h], fill=col + (255,))


def diamond(bg, ink, num, kind):
    def p(t, w, h):
        c = w / 2; ring = ink + (255,); t.polygon([(c, 0), (w, c), (c, w), (0, c)], fill=ring); q = w * .025; t.polygon([(c, q), (w - q, c), (c, w - q), (q, c)], fill=bg + (255,))
        q = w * .07; t.line([(c, q), (w - q, c), (c, w - q), (q, c), (c, q)], fill=ring, width=max(2, int(w * .012)))
        if kind == 'bottle': t.rounded_rectangle([w * .30, w * .36, w * .62, w * .46], w * .04, fill=ring); t.rectangle([w * .62, w * .39, w * .69, w * .43], fill=ring)
        else:
            t.ellipse([w * .38, w * .36, w * .62, w * .60], outline=ring, width=int(w * .03)); t.rectangle([w * .34, w * .61, w * .66, w * .64], fill=ring)
            t.polygon([(a * w, b * w) for a, b in ((.50, .17), (.56, .27), (.59, .23), (.63, .33), (.58, .40), (.42, .40), (.37, .32), (.42, .27), (.45, .31))], fill=ring)
        t.text((c, .78 * w), num, font=ImageFont.truetype(FONT, int(w * .15)), fill=ring, anchor='mm')
    return p


def adr(a, b):
    def p(t, w, h):
        k = (16, 16, 16, 255); t.rectangle([0, 0, w - 1, h - 1], fill=(232, 96, 24, 255), outline=k, width=9); t.line([(0, h / 2), (w, h / 2)], fill=k, width=9); f = ImageFont.truetype(FONT, int(h * .42))
        for s, v in ((a, .27), (b, .74)): t.text((w / 2, h * v), s, font=f, fill=k, anchor='mm')
    return p


def mk(yr, zr, fn):
    def marks(d, rel, P):
        for n, col in (('bumper', P['bumper']), ('blue', (24, 60, 190)), ('plate', (140, 142, 140)), ('BODYC', P['body']), ('HOODC', P.get('hood', P['body']))): fill_rect(d, n, col)
        fn(Marks(d, yr, zr), d, rel, P)
    return marks


def ak_marks(M, d, rel, P):
    blue, ink = (116, 160, 186), (30, 40, 52); L = M.yr[1] - M.yr[0]; o = M.yr[1]               # u від переднього краю лівого борту
    M.panel('body', o - 3.64, 1.59, 2.12, .20, solid(blue)); M.panel('body', o - 3.54, 1.597, 1.92, .182, text('МЕДИЧНИЙ  КИСЕНЬ', ink))
    M.panel('body', o - 3.36, 1.81, .25, .25, diamond((0, 112, 84), (12, 40, 34), '2', 'bottle')); M.panel('body', o - 2.46, 1.81, .25, .25, diamond((246, 212, 20), (20, 20, 20), '5.1', 'flame')); M.panel('body', o - 2.10, 1.82, .34, .23, adr('25', '1072'))
    M.panel('crear', 1.25 - .86, 1.55, .25, .25, diamond((0, 112, 84), (12, 40, 34), '2', 'bottle'), 2.5); M.panel('crear', 1.25 + .28, 1.57, .34, .23, adr('25', '1072'), 2.5)
    M.seam('body', rel, [y + s * .022 for y in (.44, .81, 1.48, 2.58, 3.53) for s in (-1, 1)])


def vz_marks(M, d, rel, P):
    L = M.yr[1] - M.yr[0]; blk, wh = (34, 36, 34), (232, 232, 226); M.panel('body', 0, 1.70, L, .24, solid(blk))
    M.panel('body', .62 - M.yr[0], 1.708, 1.40, .236, text('СТИСНЕНЕ', wh, .98)); M.panel('body', 2.44 - M.yr[0], 1.708, 1.10, .236, text('ПОВІТРЯ', wh, .98))


def up_marks(M, d, rel, P):
    if 'hood' in P:
        x, y, w, h = A.REG['bodytop']; d.rectangle([x + .25 / 2.5 * w, y, x + 2.25 / 2.5 * w, y + h - 1], fill=P['hood'])
        x, y, w, h = A.REG['cabtop']; V = lambda y_: y + h - (y_ - C.CAB0) / 3.6 * h; d.rectangle([x, V(5.45), x + w - 1, V(4.15)], fill=P['hood'])   # лише дах кабіни, не капот
        for n in ('cab', 'cabfront'): x, y, w, h = A.REG[n]; d.rectangle([x, y, x + w - 1, y + h - 2.43 / 2.9 * h], fill=P['hood'])
        x, y, w, h = A.REG['bumper']
        for k in range(-h, w, 64): d.polygon([(x + max(k, 0), y + h - 1), (x + min(max(k + 32, 0), w - 1), y + h - 1), (x + min(k + 32 + h, w - 1), y), (x + min(max(k + h, 0), w - 1), y)], fill=(196, 34, 30))
    x, y, w, h = A.REG['sign']; civ = 'hood' in P; bg, ink = ((232, 232, 226), (24, 32, 52)) if civ else (P['body'], (206, 206, 192))
    g = Image.new('RGBA', (w, h), bg + (255,)); g2 = Image.new('RGBA', (int(w * .96), int(h * .96)), (0, 0, 0, 0)); text('УПГ-300', ink, .78)(ImageDraw.Draw(g2), *g2.size)
    g.paste(g2, (int(w * .02), int(h * .02)), g2); M.im.paste(g.convert('RGB'), (x, y))


for i_, n_ in enumerate(('BODYC', 'HOODC')): A.REG[n_] = (1408 + (6 + i_) * 64, 320 + 2 * 64, 64, 64)
# борт цих машин удвічі детальніший, ніж у make_apa5d: решту ділянок пересунуто на вільне місце атласу
A.REG.update(body=(0, 512, 1024, 512), cabtop=(640, 0, 384, 384), bodyend=(1408, 512, 640, 256), crear=(1408, 768, 640, 256), sign=(1024, 768, 384, 108))
assert A.REG['bodytop'] == (1024, 384, 384, 384)
PAINT = 'BODYC'                                                                             # однотонна фарба кузова для дрібних деталей
KHAKI = {'cab': (86, 94, 62), 'body': (86, 94, 62), 'rim': (64, 70, 52), 'bumper': (44, 46, 40)}
CARS = {'akzs75': (akzs, (.0, 3.80), (1.08, 2.36), ak_marks, {'khaki': {'cab': (74, 98, 78), 'body': (70, 94, 74), 'rim': (34, 36, 34), 'bumper': (44, 48, 44), 'wear': .6},
                                                            'blue': {'cab': (34, 66, 122), 'body': (34, 66, 122), 'rim': (34, 36, 38), 'bumper': (44, 46, 48), 'wear': .7}}),
        'vz20': (vz20, (VZ0, VZ1), (1.38, 2.36), vz_marks, {'khaki': KHAKI}),
        'upg300': (upg, (UP0, UP1), (.84, 2.20), up_marks, {'khaki': KHAKI, 'yellow': {'cab': (222, 168, 20), 'body': (222, 168, 20), 'rim': (206, 206, 200), 'bumper': (226, 226, 220), 'hood': (226, 226, 218), 'wear': .55}})}


def build(body, yr, zr, seg):
    Z.LOW = seg <= 6; m = Mesh(); m.glass = Mesh()
    for y in (A.AXF, A.AXM, A.AXR):
        for s in (-1, 1): A.wheel(m, s * A.TR, y, A.R, s, 32 if seg > 12 else seg)
    C.chassis(m, seg, tank=False); tanks(m, seg); C.front(m, seg); C.cab(m, seg, crew=False); body(m, seg, make_uv(yr, zr))
    g = m.glass; del m.glass; Z.LOW = False; return m, g


def main():
    for name, (body, yr, zr, marks, pal) in CARS.items():
        for v in pal: A.textures(v, name, pal, mk(yr, zr, marks), yr, zr, C.CAB0)
        near, far = build(body, yr, zr, 24), build(body, yr, zr, 6)
        for v in pal:
            lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 300, near), (300, 4000, far))]
            write_obj8(object_path('vehicles/%s_%s.obj' % (name, v)), lods, '../../textures/%s_%s.png' % (name, v), '../../textures/%s_NML.png' % name)
            print('%s_%s' % (name, v), sum(len(q.tris) for q in near), sum(len(q.tris) for q in far))


if __name__ == '__main__':
    main()
