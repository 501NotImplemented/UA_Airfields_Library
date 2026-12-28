"""Аеродромний паливозаправник ТЗ-5-375 на шасі Урал: цистерна 5 м³ із насосною шафою ззаду (vehicles/tz5_*).

Вигляд - за фото машини збоку, ззаду (шафа зачинена й відчинена) і масштабної моделі згори й збоку (uncle-vova.com; лише перегляд), розміри зняті з бічного фото
за базою шасі (похибка до 7 %). Шасі, передок і кабіна - make_apa5d (креслення Урал-4320; у 375-го вони майже такі самі).
Припущення: вміст шафи не показано, низ і обв'язка узагальнені. Написи українські, без номерів і емблем. tz5_khaki - військовий, tz5_yellow - цивільний.
Осі: x праворуч, y вперед, z вгору; задня стінка на y = 0,08. Запуск: python make_tz5.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import make_apa5d as A
import make_ural_fire as F
from asset_kit import moved
from library_paths import object_path
from xpobj import Mesh, write_obj8

A.NOSE = '375'                                                                              # передок Урала-375

Z = A.Z; uv, grid, cap, rext, revolve, tube, boxr, flat, rounded, sweep = Z.uv, Z.grid, Z.cap, Z.rext, Z.revolve, Z.tube, Z.boxr, Z.flat, Z.rounded, Z.sweep
V, PT = np.array, 'cabpaint'
Z.REG, Z.W, Z.H = A.REG, A.W, A.H                                                          # asset_kit підміняє спільний атлас своїм
YB, YS, YT = .08, 1.06, 3.76                                                                # задня стінка, стик шафи з цистерною, переднє днище
HX, ZC, HZ, EX = 1.11, 2.0, .535, 2.3                                                       # цистерна: півширина, центр, піввисота, показник
W, ZS, ZE, EC = 1.18, 1.92, .645, 2.2                                                       # шафа: півширина, верх прямого борту, висота дуги, показник
YR, ZR = (.08, 4.46), (.66, 2.62)                                                           # межі проєкції борту (напис посередині)
RA = .755                                                                                   # арка колеса


def body_uv(p, n, c):
    if c[2] > 2.40 and abs(n[2]) > .6: return uv('bodytop', (p[0] + 1.25) / 2.5, (p[1] - YR[0]) / (YR[1] - YR[0]))
    u = (p[1] - YR[0]) / (YR[1] - YR[0]); return uv('body', u if c[0] > 0 else 1 - u, (p[2] - ZR[0]) / (ZR[1] - ZR[0]))
def end_uv(p, n, c): return uv('bodyend', (p[0] + 1.25) / 2.5, (p[2] - ZR[0]) / (ZR[1] - ZR[0]))
def rear_uv(p, n, c): return uv('crear', (p[0] + 1.25) / 2.5, (p[2] - ZR[0]) / (ZR[1] - ZR[0]))
def oval(t, d=0.): c, s = math.cos(t), math.sin(t); return (HX + d) * math.copysign(abs(c) ** (2 / EX), c), ZC + (HZ + d) * math.copysign(abs(s) ** (2 / EX), s)
def z_top(x): return ZC + HZ * max(1 - (abs(x) / HX) ** EX, 0) ** (1 / EX)
def x_side(z): return HX * max(1 - (abs(z - ZC) / HZ) ** EX, 0) ** (1 / EX)
def rim(f): return W * max(math.cos(f), 0) ** (2 / EC), ZS + ZE * max(math.sin(f), 0) ** (2 / EC)
def zlow(y): q = RA ** 2 - (y - A.AXR) ** 2; return .72 if y < .40 else max(.72, A.R + math.sqrt(max(q, 0)))


def tank(m, seg):
    hi = seg > 12; n = 56 if hi else 18; an = [2 * math.pi * k / n for k in range(n)]; o = lambda p, q: q if np.dot(q, (p[0], 0, p[2] - ZC)) >= 0 else -q
    grid(m, [[V([oval(a)[0], y, oval(a)[1]]) for a in an] for y in ((YS - .03, 1.6, 2.3, 3.0, YT) if hi else (YS - .03, YT))], body_uv, close_j=True, nfix=o)
    K = ((1, 0), (.99, .025), (.965, .045), (.90, .068), (.7, .10), (.4, .125), (0, .135)) if hi else ((1, 0), (.9, .07), (0, .13))
    grid(m, [[V([oval(a)[0] * k, YT + d, ZC + (oval(a)[1] - ZC) * k]) for a in an] for k, d in K], end_uv, close_j=True, nfix=lambda p, q: q if np.dot(q, (p[0] * .3, 1, (p[2] - ZC) * .3)) >= 0 else -q)
    for y in (1.22, 3.62) if hi else (): grid(m, [[V([oval(a, d)[0], y + e, oval(a, d)[1]]) for a in an] for e, d in ((-.032, -.002), (-.026, .009), (.026, .009), (.032, -.002))], body_uv, close_j=True, nfix=o)
    # люк на рифленому майданчику з огорожею, клапани
    sg = 28 if hi else 8; zt = ZC + HZ; yh = 2.62
    boxr(m, -.46, .46, 2.02, 3.22, zt + .008, zt + .028, 'plate', .004); F.tread(m, -.45, .45, 2.03, 3.21, zt + .0295)
    for x in (-.46, .46): boxr(m, x - .012, x + .012, 2.02, 3.22, z_top(.46) - .02, zt + .05, PT, .004)
    revolve(m, [(.27, -.02), (.27, .06), (.245, .07), (.24, .13), (.27, .135), (.27, .16), (.19, .19), (0, .20)], (0, yh, zt), (0, 0, 1), flat(PT), sg, caps=False, face='out')
    for k in range(6) if hi else (): a = math.pi / 3 * k; tube(m, (.255 * math.cos(a), yh + .255 * math.sin(a), zt + .10), (.255 * math.cos(a), yh + .255 * math.sin(a), zt + .18), .013, 'steel', 8)
    if hi:
        for a, b in (((-.10, yh, zt + .185), (-.10, yh, zt + .225)), ((-.10, yh, zt + .225), (.10, yh, zt + .225)), ((.10, yh, zt + .225), (.10, yh, zt + .185))): tube(m, a, b, .009, 'steel', 8)
    for y in (2.16, 3.08): revolve(m, [(.04, -.02), (.04, .09), (.065, .095), (.065, .13), (.03, .15), (0, .152)], (.22, y, zt), (0, 0, 1), flat('steel'), 14 if hi else 5, caps=False, face='out')
    for s in (-1, 1):                                                                        # поручні майданчика
        x = s * .46; P = [(x, 2.04, zt - .02), (x, 2.04, zt + .20), (x, 2.10, zt + .25), (x, 3.14, zt + .25), (x, 3.20, zt + .20), (x, 3.20, zt - .02)]
        for a, b in zip(P, P[1:]): tube(m, a, b, .014, PT, 8 if hi else 4)
        tube(m, (x, yh, zt), (x, yh, zt + .25), .012, PT, 8 if hi else 4, caps=False)
        # драбина за формою борту біля переднього днища
        d = .07; Q = [(W - .01, 1.02), (W - .01, 1.50), (HX + d, ZC)] + [oval(a, d) for a in np.linspace(.18, 1.15, 9 if hi else 4)] + [(.47, zt + .06)]
        for y in (3.30, 3.64):
            q = [(s * a, y, z) for a, z in Q]
            for a, b in zip(q, q[1:]): tube(m, a, b, .015, PT, 8 if hi else 4)
        for z in (1.10, 1.36, 1.62, 1.88, 2.14, 2.36): x1 = float(np.interp(z, [b for _, b in Q], [a for a, _ in Q])); tube(m, (s * x1, 3.30, z), (s * x1, 3.64, z), .013, PT, 8 if hi else 4, caps=False)
        for z in (1.72, 2.24): x1 = x_side(z); [tube(m, (s * (x1 - .02), y, z), (s * (x1 + d + .03), y, z), .011, PT, 6, caps=False) for y in (3.30, 3.64)]


def cabinet(m, seg):
    """насосна шафа: борт з аркою заднього колеса, дах дугою, задні дверцята"""
    hi = seg > 12; nf = 14 if hi else 5; ys = [YB, .25, .3999, .4001] + [A.AXR - RA * math.cos(a) for a in np.linspace(.46, math.pi / 2 - .06, 9 if hi else 3)] + [YS]; ys = sorted(y for y in ys if y <= YS)
    for s in (-1, 1):
        G = [[V([s * W, y, zlow(y) + (ZS - zlow(y)) * t]) for t in (0, .5, 1)] + [V([s * rim(math.pi / 2 * k / nf)[0], y, rim(math.pi / 2 * k / nf)[1]]) for k in range(1, nf + 1)] for y in ys]
        grid(m, G, body_uv, nfix=lambda p, n, s=s: V([s * (abs(p[0]) / W) ** (EC - 1) / W, 0, (max(p[2] - ZS, 0) / ZE) ** (EC - 1) / ZE]))
        grid(m, [[V([s * x, y, zlow(y)]) for x in (W - .42, W)] for y in ys], flat('chassis'), nfix=lambda p, n: n if n[2] < 0 or abs(n[2]) < .02 and n[1] > 0 else -n)
        for a, b in zip(ys, ys[1:]): tube(m, (s * (W - .006), a, zlow(a)), (s * (W - .006), b, zlow(b)), .013, PT, 8 if hi else 4)
        z1 = 1.86; rext(m, rounded([(.18, 1.48), (.94, 1.48), (.94, z1), (.18, z1)], .03, 3 if hi else 1), *sorted((s * (W - .01), s * (W + .012))), .005, body_uv, 'x', 1)     # бічна кришка
        for y in (.32, .80) if hi else (): boxr(m, *sorted((s * (W + .008), s * (W + .026))), y - .03, y + .03, z1 - .03, z1 + .02, PT, .005)
        if hi: boxr(m, *sorted((s * (W + .010), s * (W + .028))), .52, .60, 1.53, 1.56, 'chrome', .006)
    o = [(W, .72), (W, ZS)] + [rim(math.pi / 2 * k / nf) for k in range(1, nf + 1)]; o += [(-x, z) for x, z in reversed(o[:-1])]
    cap(m, [V([x, YB, z]) for x, z in o], (0, -1, 0), rear_uv); cap(m, [V([x, YS, z]) for x, z in [(W, zlow(YS))] + o[1:-1] + [(-W, zlow(YS))]], (0, 1, 0), flat(PT))
    for y in (YB, YS):
        P = o[1:-1] if y == YS else o
        for a, b in zip(P, P[1:]): tube(m, (a[0] * .997, y, a[1]), (b[0] * .997, y, b[1]), .014, PT, 8 if hi else 4)
    # дверцята: рама, ребра, ручка, петлі вгорі
    y = YB; rext(m, rounded([(-.86, 1.20), (.86, 1.20), (.86, 2.10), (-.86, 2.10)], .03, 3 if hi else 1), y - .020, y + .01, .006, rear_uv, 'y', 1)
    for k in range(6) if hi else (): z = 1.30 + k * .14; boxr(m, -.82, .82, y - .034, y - .012, z - .014, z + .014, PT, .008)
    for x in (-.62, 0, .62) if hi else (): tube(m, (x - .07, y - .018, 2.115), (x + .07, y - .018, 2.115), .014, 'chassis', 8)
    if hi: tube(m, (-.10, y - .05, 1.235), (.10, y - .05, 1.235), .010, 'chrome', 8); [tube(m, (x, y - .05, 1.235), (x, y - .01, 1.235), .010, 'chrome', 6) for x in (-.10, .10)]
    sg = 18 if hi else 6
    for s in (-1, 1):
        for z, c in ((1.06, 'amber'), (.90, 'red')): revolve(m, [(.055, -.004), (.055, .022), (.048, .025)], (s * 1.04, y, z), (0, -1, 0), flat('black'), sg, caps=False); revolve(m, [(.048, .02), (.03, .034), (0, .04)], (s * 1.04, y, z), (0, -1, 0), flat(c), sg, caps=False)
        revolve(m, [(.07, 0), (.07, .012), (.055, .016), (0, .016)], (s * .50, y, 1.00), (0, -1, 0), flat(PT), sg, caps=False)
        boxr(m, s * .80, s * 1.17, .36, .375, .34, .86, 'black', .003)                        # бризковики
        rext(m, rounded([(s * .30, .74), (s * .42, .74), (s * .42, .90), (s * .30, .90)], .02, 2), y - .06, y + .30, .006, flat('chassis'), 'y', 1)
        sweep(m, [(s * .36, y - .05, .80), (s * .36, y - .12, .80), (s * .36, y - .15, .84), (s * .36, y - .13, .89), (s * .36, y - .09, .90)], [(-.016, -.013), (.016, -.013), (.016, .013), (-.016, .013)], flat('chassis'), closed=True, caps=True)
    boxr(m, -.28, .28, y - .05, y + .30, .72, .94, 'chassis', .01); revolve(m, [(.05, 0), (.05, .05), (.03, .06), (.03, .10)], (0, y - .05, .83), (0, -1, 0), flat('chassis'), sg, caps=False)
    if hi: revolve(m, [(.045, -.016), (.061, 0), (.045, .016), (.029, 0)], (0, y - .19, .83), (1, 0, 0), flat('chassis'), 18, caps=False)
    if hi: A.cable(m, [(.62, y + .06, .74), (.625, y + .02, .50), (.63, y - .01, .20), (.64, y - .03, .05), (.65, y - .10, .012), (.655, y - .17, .009)], .008, 6)   # ланцюг заземлення


def under(m, seg):
    hi = seg > 12; sg = 14 if hi else 5
    for s in (-1, 1):
        boxr(m, s * .42, s * .52, .40, 4.05, 1.12, 1.30, 'chassis', .01)
        # крило над візком: дуга перед середнім колесом, полиця, закраїна
        r = .80; P = [(A.AXM + r * math.cos(a), A.R + r * math.sin(a)) for a in np.linspace(.12, math.pi / 2, 12 if hi else 5)] + [(1.6, A.R + r), (YS, A.R + r)]; xc = s * .99
        sweep(m, [(xc, y, z) for y, z in P], [(-.20, -.008), (.20, -.008), (.20, .008), (-.20, .008)], flat(PT), closed=True)
        for a, b in zip(P, P[1:]): tube(m, (xc + s * .20, *a), (xc + s * .20, *b), .014, PT, 8 if hi else 4)
        for y in (2.5, 1.5): boxr(m, s * .50, s * .84, y - .025, y + .025, 1.32, 1.405, 'chassis', .006)
        # рукав у пеналі й труба вздовж цистерни над крилом
        for x, z, rr, c, y1 in ((1.10, 1.53, .060, PT, 3.18), (.95, 1.50, .038, 'black', 2.9)):
            tube(m, (s * x, 1.10, z), (s * x, y1, z), rr, c, 16 if hi else 5)
            if c == PT: [revolve(m, [(rr * 1.12, -.02), (rr * 1.12, .02)], (s * x, q, z), (0, 1, 0), flat('steel'), sg, caps=True) for q in (1.45, 2.3, y1 - .03)]
        for y in (1.5, 2.6): boxr(m, s * .88, s * 1.13, y - .02, y + .02, 1.425, 1.48, 'chassis', .004)
        # ящик і щабель між колесами
        boxr(m, *sorted((s * .62, s * 1.12)), 3.42, 4.02, .92, 1.30, PT, .02)
        if hi: boxr(m, *sorted((s * 1.115, s * 1.130)), 3.47, 3.97, .96, 1.26, PT, .006); boxr(m, *sorted((s * 1.128, s * 1.142)), 3.69, 3.75, 1.18, 1.21, 'chrome', .004)
    for y in (1.30, 2.35, 3.45):                                                            # ложементи
        N = 10 if hi else 4; xs = np.linspace(-.84, .84, N + 1); zb = lambda x: 2 * ZC - z_top(x)
        for a, b in zip(xs, xs[1:]):
            for q in (-1, 1): cap(m, [V([x, y + q * .035, z]) for x, z in ((a, 1.27), (b, 1.27), (b, zb(b) + .015), (a, zb(a) + .015))], (0, q, 0), flat('chassis'))
            cap(m, [V(p) for p in ((a, y - .035, 1.27), (b, y - .035, 1.27), (b, y + .035, 1.27), (a, y + .035, 1.27))], (0, 0, -1), flat('chassis'))
        for x, q in ((-.84, -1), (.84, 1)): cap(m, [V(p) for p in ((x, y - .035, 1.27), (x, y + .035, 1.27), (x, y + .035, zb(.84) + .015), (x, y - .035, zb(.84) + .015))], (q, 0, 0), flat('chassis'))
    # запасне колесо за кабіною, вогнегасники
    t = Mesh(); A.wheel(t, 0, 0, 0, 1, 28 if hi else 8, hi); m.tris += moved(t, -.10, 4.12, 1.86, yaw=-math.pi / 2, s=.97).tris
    boxr(m, -.42, .22, 3.94, 4.30, 1.12, 1.26, 'chassis', .01); tube(m, (-.10, 3.86, 1.20), (-.10, 3.86, 1.90), .03, 'chassis', sg); boxr(m, -.20, .0, 3.86, 3.92, 1.80, 1.92, 'chassis', .01)
    revolve(m, [(0, 0), (.060, 0), (.068, .012), (.068, .34), (.045, .39), (.02, .40), (.02, .43), (0, .43)], (.86, 4.10, 1.34), (0, 0, 1), flat('red'), 20 if hi else 6, caps=False, face='out'); boxr(m, .78, .94, 4.02, 4.18, 1.30, 1.335, 'chassis', .004)
    tube(m, (0, 3.2, 1.47), (0, 3.2, 1.34), .05, 'steel', sg); tube(m, (0, 3.2, 1.36), (0, 1.0, 1.36), .05, 'steel', sg)


def build(seg):
    Z.LOW = seg <= 6; m = Mesh(); m.glass = Mesh()
    for y in (A.AXF, A.AXM, A.AXR):
        for s in (-1, 1): A.wheel(m, s * A.TR, y, A.R, s, 28 if seg > 12 else seg)
    k = len(m.tris); A.chassis(m, seg); F.tidy(m, k); A.front(m, seg); A.cab(m, seg); tank(m, seg); cabinet(m, seg); under(m, seg); Z.tidy(m); g = m.glass; del m.glass; Z.tidy(g); Z.LOW = False; return m, g


PAL = {'khaki': {'cab': (86, 94, 62), 'body': (86, 94, 62), 'rim': (64, 70, 52), 'bumper': (44, 46, 40), 'ink': (222, 222, 212)},
       'yellow': {'cab': (222, 160, 32), 'body': (224, 166, 38), 'rim': (60, 60, 56), 'bumper': (44, 46, 40), 'ink': (150, 26, 22), 'wear': .7}}


def word(ink, curve=False):
    """напис; curve - літери вздовж дуги задньої стінки"""
    f = ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf', 120); f.set_variation_by_axes([600, 78]); s = 'ВОГНЕНЕБЕЗПЕЧНО'; H = 88
    if not curve:
        b = f.getbbox(s); g = Image.new('RGBA', (b[2] + 14 * 14, b[3] - b[1]), ink + (0,)); d = ImageDraw.Draw(g); x = 0
        for c in s: e = f.getbbox(c); d.text((x - e[0], -b[1]), c, font=f, fill=ink + (255,)); x += e[2] - e[0] + 14
        return g.crop((0, 0, x - 14, g.height))
    k = 800; g = Image.new('RGBA', (int(2.5 * k), int((ZR[1] - ZR[0]) * k)), ink + (0,))     # k пікселів на метр стінки
    for i, c in enumerate(s):
        x = -.70 + i * .10; h = lambda x: ZS + ZE * (1 - (abs(x) / W) ** EC) ** (1 / EC); z = h(x) - .165; a = math.degrees(math.atan2(h(x + .02) - h(x - .02), .04)); t = Image.new('RGBA', (160, 160), ink + (0,)); ImageDraw.Draw(t).text((80, 80), c, font=f, fill=ink + (255,), anchor='mm')
        t = t.rotate(a, Image.BICUBIC).resize((136, 136), Image.LANCZOS); g.alpha_composite(t, (int((x + 1.25) * k - 68), int((ZR[1] - z) * k - 68)))
    return g


def marks(d, rel, P):
    im = d._image
    def rect(name, col): x, y, w, h = A.REG[name]; d.rectangle([x, y, x + w - 1, y + h - 1], fill=col)
    for n, col in (('bumper', P['bumper']), ('blue', (24, 60, 190)), ('plate', (140, 142, 140))): rect(n, col)
    def put(name, t, u0, u1, v0, v1): x, y, w, h = A.REG[name]; b = [round(x + u0 * w), round(y + h - v1 * h), round(x + u1 * w), round(y + h - v0 * h)]; t = t.resize((b[2] - b[0], b[3] - b[1]), Image.LANCZOS); im.paste(t.convert('RGB'), b[:2], t.getchannel('A'))
    vz = lambda z: (z - ZR[0]) / (ZR[1] - ZR[0]); L = YR[1] - YR[0]; put('body', word(P['ink']), .5 - .80 / L, .5 + .80 / L, vz(2.02), vz(2.19)); put('crear', word(P['ink'], True), 0, 1, 0, 1)
    x, y, w, h = A.REG['plate']
    for i in range(0, w, 8):
        for j in range(0, h, 8): q = 2 if (i + j) // 8 % 2 else -2; d.line([(x + i + 2, y + j + 4 - q), (x + i + 6, y + j + 4 + q)], fill=(176, 178, 176), width=1)


def main():
    for v in PAL: A.textures(v, 'tz5', PAL, marks, YR, ZR)
    near, far = build(24), build(6); Q = V([p[0] for t in near[0].tris for p in t]); print([sum(len(q.tris) for q in x) for x in (near, far)], Q.min(0).round(2), Q.max(0).round(2))
    for v in PAL: write_obj8(object_path('vehicles/tz5_%s.obj' % v), [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 400, near), (400, 4000, far))], '../../textures/tz5_%s.png' % v, '../../textures/tz5_NML.png')


if __name__ == '__main__': main()
