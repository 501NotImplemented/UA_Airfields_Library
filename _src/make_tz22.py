"""Великий аеродромний паливозаправник ТЗ-22: тягач КрАЗ-258 з напівпричепом-цистерною на 22 000 л.

Джерела: креслення КрАЗ-258 (the-blueprints.com/blueprints/trucks/kraz/86589: вид збоку, спереду, ззаду, згори й знизу; масштаб від
бази 4080 + 1400 мм, 7.93 мм на піксель); габарити автопоїзда 15160 x 2840 x 3350 мм і будова цистерни (aviaros.narod.ru/tz-22.htm);
форма напівпричепа за фото: оголошення з напівпричепом ТЗ-22 (перед, борт, задок), масштабна модель збоку й ззаду, Wikimedia Commons:
Tu-134_-_KrAZ-258_+_TZ-22.jpg і KrAZ-258_airport_tank_truck_in_Kyrgyzstan.JPEG (жовтий).
Припущення: низ напівпричепа й опори узагальнені, вміст насосного відсіку не показано, драбина лише праворуч, другий борт такий самий.
Написи українські: «ВОГНЕНЕБЕЗПЕЧНО» на бортах, трикутник з полум'ям. Без номерів і емблем.
tz22_khaki - військовий, tz22_yellow - жовтий цивільний.
Осі: x праворуч, y уперед, z вгору; y = 0 на задній стінці, передній бампер на y = 15.16.
Запуск: python make_tz22.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import kraz_cab as C
import make_apa5d as A
from library_paths import object_path, texture_path
from xpobj import Mesh, write_obj8

Z = A.Z
uv, grid, cap, rext, revolve, tube, flat, rounded, offset, sweep, side_grid, flipped, obox = (
    Z.uv, Z.grid, Z.cap, Z.rext, Z.revolve, Z.tube, Z.flat, Z.rounded, Z.offset, Z.sweep, Z.side_grid, Z.flipped, A.obox)
A.W = A.H = Z.W = Z.H = 2048
A.REG.update({'bodytop': (0, 512, 640, 512), 'bodyend': (640, 384, 512, 448), 'crear': (1408, 512, 640, 512), 'plate': (1160, 384, 128, 128),
              'body': (0, 1024, 2048, 512), 'bodyL': (0, 1536, 2048, 512)})
R, HW, RI = .545, .145, .27                                                                 # шина 320-508
AXF, AXM, AXR, T1, T2 = 14.19, 10.11, 8.71, 4.50, 3.12                                      # осі тягача й візка напівпричепа
DX = (.755, 1.095)                                                                          # здвоєні шини
CAB0 = 11.6                                                                                 # початок проєкції кабіни вздовж машини
LT, YR, ZR = 10.44, (0, 10.5), (.6, 3.1)                                                    # довжина напівпричепа й межі проєкції борту
CW = .97
Z.cab_w = lambda z: CW
Z.ZBR = ()
PT = 'bodytop'


def boxr(m, x0, x1, y0, y1, z0, z1, uvn, r=.01):
    """фаска лише там, де її видно (від 7 мм); тонкі планки й рама - прості бруски"""
    if r > .0065 and uvn != 'chassis' and not Z.LOW: return Z.boxr(m, x0, x1, y0, y1, z0, z1, uvn, r)
    obox(m, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (abs(x1 - x0) / 2, 0, 0), (0, abs(y1 - y0) / 2, 0), (0, 0, abs(z1 - z0) / 2), uvn)


def soft(y, w, P):
    """ламана [(y, v)] з кресленика, згладжена ковзним середнім завширшки w"""
    return float(np.mean(np.interp(y + np.linspace(-w / 2, w / 2, 11), [q[0] for q in P], [q[1] for q in P])))


# ---------------------------------------------------------------- проєкції UV
def cab_uv(p, n, c):
    a = np.abs(n)
    if a[2] > max(a[0], a[1]) and n[2] > 0: return uv('cabtop', (p[0] + 1.25) / 2.5, (p[1] - CAB0) / 3.6)
    if a[0] >= a[1]: return uv('cab', (p[1] - CAB0) / 3.6, p[2] / 2.9)
    return uv('cabfront', (p[0] + 1.25) / 2.5, p[2] / 2.9)


def tank_uv(p, n, c):
    u = (p[1] - YR[0]) / (YR[1] - YR[0]); v = (p[2] - ZR[0]) / (ZR[1] - ZR[0])
    if c[2] > arc(math.pi / 2 * (2 / 5 if Z.LOW else 7 / 16))[1]: return uv('bodytop', u, (p[0] + 1.45) / 2.9)
    return uv('body', u, v) if n[0] > 0 else uv('bodyL', 1 - u, v)


def rear_uv(p, n, c): return uv('crear', (p[0] + 1.45) / 2.9, (p[2] - ZR[0]) / (ZR[1] - ZR[0]))
def front_uv(p, n, c): return uv('bodyend', (1.45 - p[0]) / 2.9, (p[2] - 1.4) / 1.75)
def trim_uv(p, n, c): return uv(PT, p[1] / 10.5, .5)


# ---------------------------------------------------------------- колеса
def tyre(m, x, y, zc, seg, lugs, ax='x'):
    """шина 320-508; ax='y' - запаска, вісь уздовж машини"""
    b = Mesh(); rt = R - .012
    if Z.LOW: prof = [(RI, -HW * .8), (R - .08, -HW), (R, -HW * .7), (R, HW * .7), (R - .08, HW), (RI, HW * .8)]
    else: prof = [(RI, -HW * .78), (RI + .06, -HW * .97), (R - .11, -HW), (R - .045, -HW * .93), (rt - .006, -HW * .76), (rt, -HW * .4), (rt, HW * .4), (rt - .006, HW * .76), (R - .045, HW * .93), (R - .11, HW), (RI + .06, HW * .97), (RI, HW * .78)]
    def tuv(p, n, c):
        ang = (math.atan2(p[2], p[1]) / (2 * math.pi)) % 1; ac = (math.atan2(c[2], c[1]) / (2 * math.pi)) % 1 * 4; ap = ang * 4
        ap += round((ac - ap) / 4) * 4 if abs(ac - ap) > 2 else 0; u = ap - math.floor(ac); rr = math.hypot(p[1], p[2])
        return uv('tread', u, (p[0] + HW) / (2 * HW)) if rr > rt - .02 else uv('tside', u, (rr - RI) / (R - RI))
    revolve(b, prof, (0, 0, 0), (1, 0, 0), tuv, seg, caps=False)
    revolve(b, [(RI + .003, -HW * .82), (RI + .003, HW * .82)], (0, 0, 0), (1, 0, 0), flat('rim'), seg, caps=False, face='in')
    if lugs and seg > 12:                                                                   # зачепи протектора у два ряди
        for sd in (-1, 1):
            for k in range(22):
                th = 2 * math.pi * (k + (.5 if sd > 0 else 0)) / 22; rad = np.array([0, math.cos(th), math.sin(th)]); tan = np.array([0, -math.sin(th), math.cos(th)])
                a_ = np.array([math.cos(.45), 0, 0]) + tan * math.sin(.45) * sd; t_ = np.cross(rad, a_)
                obox(b, rad * (rt + .004) + np.array([sd * .066, 0, 0]), a_ * .056, t_ * .041, rad * .009, lambda p, n, c: uv('tread', .5, .5), bottom=False)
    M = (lambda v: np.array(v)) if ax == 'x' else (lambda v: np.array([-v[1], v[0], v[2]]))
    for t in b.tris: m.tris.append(tuple((M(p) + (x, y, zc), M(n), u) for p, n, u in t))


def disc(m, x, y, zc, s, seg, dish, ax='x'): C.disc(m, x, y, zc, s, seg, dish, ax)


def duals(m, y, seg):
    for s in (-1, 1):
        if not Z.LOW: tyre(m, s * DX[0], y, R, seg * 2 // 3, False)
        tyre(m, s * DX[1], y, R, seg, True); disc(m, s * DX[1], y, R, s, seg, -.075)
        revolve(m, [(0, 0), (RI, 0)], (s * (DX[0] - .10), y, R), (1, 0, 0), flat('rim'), 12 if seg > 12 else 6, caps=False, face=-s)


# ---------------------------------------------------------------- передок і кабіна: kraz_cab
def front(m, seg): C.front(m, seg, AXF, cab_uv)
def cab(m, seg): C.cab(m, seg, AXF, cab_uv)


# ---------------------------------------------------------------- рама тягача, сідло, запаски
def axle(m, y, hi):
    tube(m, (-.62, y, R), (.62, y, R), .075, 'chassis', 12 if hi else 4)
    revolve(m, [(0, -.22), (.12, -.21), (.20, -.12), (.22, 0), (.20, .12), (.12, .20), (0, .22)], (0, y, R), (0, 1, 0), flat('chassis'), 16 if hi else 5, caps=False)


def bogie(m, y0, y1, zt, hi):
    """балансирний візок: ресори, вісь, реактивні штанги"""
    yc = (y0 + y1) / 2
    for s in (-1, 1):
        for k in range(5 if hi else 2):
            L = (y1 - y0) / 2 + .02 - k * .11; boxr(m, s * .52 - .05, s * .52 + .05, yc - L, yc + L, R + .10 + k * .022, R + .12 + k * .022, 'chassis', .004)
        boxr(m, s * .46, s * .58, yc - .14, yc + .14, R - .02, zt, 'chassis', .012)
        for y in (y0, y1): tube(m, (s * .30, y, R + .20), (s * .34, yc + (y - yc) * .15, zt - .06), .028, 'chassis', 8 if hi else 4)
    tube(m, (-.62, yc, R + .04), (.62, yc, R + .04), .06, 'chassis', 12 if hi else 4)
    for y in (y0, y1): axle(m, y, hi)


def chassis(m, seg):
    hi = seg > 12
    for s in (-1, 1): rext(m, rounded([(7.96, .88), (14.95, .88), (14.95, 1.08), (7.96, 1.08)], .01, 1), *sorted((s * .34, s * .42)), .008, flat('chassis'), 'x', 1)
    for y in (8.05, 9.4, 10.8, 12.0, 13.2, 14.6): boxr(m, -.36, .36, y - .05, y + .05, .90, 1.06, 'chassis', .008)
    bogie(m, AXR, AXM, .90, hi); tube(m, (-.80, AXF, R), (.80, AXF, R), .05, 'chassis', 8 if hi else 4)
    for s in (-1, 1):
        for k in range(5 if hi else 2): boxr(m, s * .42 - .045, s * .42 + .045, AXF - .70 + k * .12, AXF + .70 - k * .12, R + .13 + k * .022, R + .15 + k * .022, 'chassis', .004)
        boxr(m, s * .42 - .06, s * .42 + .06, AXF - .10, AXF + .10, R - .05, R + .30, 'chassis', .012)
        tyre(m, s * .975, AXF, R, seg, True); disc(m, s * .975, AXF, R, s, seg, .085)
        revolve(m, [(0, 0), (RI, 0)], (s * .90, AXF, R), (1, 0, 0), flat('rim'), 12 if hi else 6, caps=False, face=-s)
        # підніжка з ящиком, паливний бак на стяжках
        boxr(m, s * .78, s * 1.17, 12.14, 13.20, 1.00, 1.03, 'plate', .006); boxr(m, s * .80, s * 1.13, 12.20, 13.12, .62, 1.005, 'chassis', .025)
        boxr(m, s * 1.02, s * 1.18, 12.25, 13.05, .53, .56, 'chassis', .006)
        for y in (12.30, 13.0): boxr(m, s * 1.10, s * 1.15, y - .02, y + .02, .54, .70, 'chassis', .004)
        rext(m, rounded([(11.08, .52), (11.97, .52), (11.97, 1.04), (11.08, 1.04)], .07, 4 if hi else 1), *sorted((s * .50, s * 1.03)), .03, flat('tank'), 'x', 3 if hi else 1)
        for y in (11.27, 11.78): rext(m, rounded([(y - .025, .508), (y + .025, .508), (y + .025, 1.052), (y - .025, 1.052)], .004, 1), *sorted((s * .48, s * 1.042)), .012, flat('steel'), 'x', 1)
        revolve(m, [(.055, -.01), (.055, .03), (.062, .032), (.062, .055), (0, .06)], (s * .86, 11.52, 1.04), (0, 0, 1), flat('chassis'), 16 if hi else 6, caps=False)
        boxr(m, s * .40, s * .52, 11.2, 11.85, .62, .90, 'chassis', .02)
        # бризковики й ліхтарі тягача
        boxr(m, s * .62, s * 1.22, 8.02, 8.04, .42, 1.06, 'rubber', .004); boxr(m, s * .60, s * .74, 7.93, 8.05, .92, 1.04, 'black', .01); boxr(m, s * .61, s * .665, 7.922, 7.932, .94, 1.02, 'red', .003); boxr(m, s * .675, s * .73, 7.922, 7.932, .94, 1.02, 'amber', .003)
    boxr(m, -1.22, 1.22, 8.04, 8.10, .96, 1.04, 'chassis', .008)
    tube(m, (-.10, 14.0, .70), (-.10, 10.4, .62), .045, 'chassis', 10 if hi else 4); boxr(m, -.26, .26, 12.0, 14.6, .62, 1.0, 'chassis', .04); boxr(m, -.25, .25, 10.95, 11.45, .60, .92, 'chassis', .04)   # вал, двигун з коробкою, роздавальна
    tube(m, (.62, 12.7, .50), (.62, 11.9, .50), .085, 'black', 16 if hi else 4); tube(m, (.62, 11.9, .50), (.44, 10.95, .56), .035, 'black', 10 if hi else 4)
    # сідло: плита на кронштейнах, проміжні настили
    poly = rounded([(-.45, 9.05), (-.20, 8.78), (.20, 8.78), (.45, 9.05), (.45, 9.62), (.28, 9.84), (-.28, 9.84), (-.45, 9.62)], .06, 2 if hi else 1)
    grid(m, [[np.array([x, y, z]) for x, y in poly] for z in (1.29, 1.345)], flat('chassis'), close_j=True, nfix=lambda p, n: n if np.dot(n, (p[0], p[1] - 9.3, 0)) >= 0 else -n)
    cap(m, [np.array([x, y, 1.345]) for x, y in poly], (0, 0, 1), flat('steel')); cap(m, [np.array([x, y, 1.29]) for x, y in poly], (0, 0, -1), flat('chassis'))
    for s in (-1, 1): boxr(m, s * .26, s * .38, 9.24, 9.52, 1.08, 1.30, 'chassis', .02); boxr(m, s * .30, s * .50, 9.0, 9.76, 1.07, 1.11, 'chassis', .008)
    boxr(m, -.40, .40, 10.0, 11.0, 1.07, 1.10, 'plate', .004); boxr(m, -.38, .38, 8.10, 8.65, 1.07, 1.095, 'plate', .004)
    # дві запаски впоперек за кабіною на рамі
    for s in (-1, 1):
        tyre(m, s * .555, 11.80, 1.63, seg, True, 'y'); disc(m, s * .555, 11.80, 1.63, -1, seg, .07, 'y'); revolve(m, [(0, 0), (RI, 0)], (s * .555, 11.86, 1.63), (0, 1, 0), flat('rim'), 12 if hi else 6, caps=False, face=1)
        for y in (11.62, 11.985):
            for x in (.40, 1.06): boxr(m, s * x - .020, s * x + .020, y - .018, y + .018, 1.05, 1.64, 'chassis', .005)
            boxr(m, s * .02, s * 1.10, y - .016, y + .016, 1.045, 1.085, 'chassis', .005)
    boxr(m, -1.10, 1.10, 11.60, 11.632, 1.60, 1.64, 'chassis', .005)
    if hi: boxr(m, -.24, .24, 11.585, 11.602, 1.565, 1.675, 'chassis', .005)                 # гальмові шланги до напівпричепа: колодка на поперечині, муфти
    for k, n_ in enumerate(('red', 'black', 'steel')) if hi else ():
        x = -.14 + k * .14; revolve(m, [(0, 0), (.026, 0), (.026, .030), (.034, .032), (.034, .052), (.018, .056), (0, .056)], (x, 11.59, 1.62), (0, -1, 0), flat(n_), 12, caps=False, face='out')
        revolve(m, [(0, 0), (.026, 0), (.026, .05), (0, .05)], (x * .9, 10.50, 1.60), (0, 1, 0), flat(n_), 12, caps=False, face='out')
        A.cable(m, [(x, 11.56, 1.62), (x, 11.42, 1.52), (x, 11.15, 1.18), (x, 10.85, 1.22), (x * .9, 10.62, 1.50), (x * .9, 10.50, 1.60)], .013, 6)


# ---------------------------------------------------------------- напівпричіп
WB, ZS, ZE, EXP = 1.42, 2.12, .90, 2.25                                                     # півширина, верх прямого борту, висота дуги, показник
REAR = .78                                                                                  # довжина задньої дуги даху
ZB = [(0, .70), (2.02, .70), (2.10, .78), (2.20, .98), (2.32, 1.17), (2.46, 1.31), (2.62, 1.385), (2.80, 1.41), (4.85, 1.41), (5.05, 1.38), (5.22, 1.29), (5.34, 1.16), (6.70, 1.16), (6.80, 1.22), (6.86, 1.36), (6.94, 1.46), (7.04, 1.48), (LT, 1.48)]


def zbot(y): return float(np.interp(y, [q[0] for q in ZB], [q[1] for q in ZB]))
def arc(f): c, s = math.cos(f), math.sin(f); return WB * max(c, 0) ** (2 / EXP), ZS + ZE * max(s, 0) ** (2 / EXP)
def x_at(z): return WB if z <= ZS else WB * max(1 - ((z - ZS) / ZE) ** EXP, 0) ** (1 / EXP)
def roof_n(s): return lambda p, n: np.array([s * (abs(p[0]) / WB) ** (EXP - 1) / WB, 0, (max(p[2] - ZS, 0) / ZE) ** (EXP - 1) / ZE])   # нормаль перерізу, без похибок косої сітки
def z_rear(y): return ZS + ZE * max(1 - (1 - min(y / REAR, 1)) ** 2, 0) ** .5                # задня дуга даху збоку


def side(m, seg):
    hi = seg > 12; nf = 16 if hi else 5
    arc_y = [round(REAR * (1 - math.cos(a)), 4) for a in np.linspace(0, math.pi / 2, 12 if hi else 5)]
    ys = sorted(set([q[0] for q in ZB] + arc_y + [round(y, 3) for y in np.linspace(.9, LT, 14)])) if hi else sorted(set(arc_y + [2.02, 2.32, 2.80, 4.85, 5.34, 6.70, 7.04, LT]))
    for s in (-1, 1):
        G = []
        for y in ys:
            fm = math.asin(min((z_rear(y) - ZS) / ZE, 1) ** (EXP / 2)); zb = zbot(y)
            G.append([np.array([s * WB, y, zb + (ZS - zb) * t]) for t in (0, .5, 1)] + [np.array([s * x, y, z]) for x, z in (arc(min(fm, math.pi / 2 * k / nf)) for k in range(1, nf + 1))])
        grid(m, G, tank_uv, nfix=roof_n(s))
        # закраїни: задній кут і злам дуги, низ борту
        e = [(s * WB, 0, z) for z in (.70, 1.4, ZS)] + [(s * x_at(ZS + ZE * math.sin(a)), REAR * (1 - math.cos(a)), ZS + ZE * math.sin(a)) for a in np.linspace(.06, math.pi / 2 - .002, 20 if hi else 5)]
        sweep(m, e, [(.018 * math.cos(a), .018 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8 if hi else 4, endpoint=False)], trim_uv, closed=True, up=(1, 0, .02))
        sweep(m, [(s * (WB - .006), y, z) for y, z in ZB], [(-.014, -.010), (.014, -.010), (.014, .014), (-.014, .014)], trim_uv, closed=True)
    # задня стінка з дугою
    rows = [(0, z) for z in ((.70, 1.1, 1.6, ZS) if hi else (.70, ZS))] + [(REAR * (1 - math.cos(a)), ZS + ZE * math.sin(a)) for a in np.linspace(0, math.pi / 2, 14 if hi else 5)[1:]]
    grid(m, [[np.array([x_at(z) * t, y, z]) for t in np.linspace(-1, 1, 15 if hi else 5)] for y, z in rows], rear_uv, nfix=lambda p, n: n if np.dot(n, (0, -1, .6)) >= 0 else -n)
    # передня стінка: заокруглений край і пологе днище
    ol = [(WB, 1.48), (WB, 1.80)] + [arc(a) for a in np.linspace(0, math.pi / 2, 14 if hi else 5)]; ol = ol + [(-x, z) for x, z in reversed(ol[:-1])]
    K = ((1, 0), (.992, .025), (.975, .042), (.94, .055), (.80, .075), (.55, .098), (.28, .110), (.0, .114)) if hi else ((1, 0), (.95, .05), (.0, .11))
    grid(m, [[np.array([x * k, LT + dy, 2.16 + (z - 2.16) * k]) for x, z in ol] for k, dy in K], front_uv, close_j=True, nfix=lambda p, n: n if np.dot(n, (p[0] * .3, 1, (p[2] - 2.1) * .3)) >= 0 else -n)
    # днище й надколісні ніші темним листом по всій ширині
    grid(m, [[np.array([x, y, z + .012]) for x in (-WB + .01, WB - .01)] for y, z in ZB], flat('chassis'), nfix=lambda p, n: n if n[2] < 0 or (abs(n[2]) < .3 and n[1] * (1 if p[1] < 3.8 else -1) > 0) else -n)


def handle(m, s, y, z, d=0):
    """утоплена ручка: темний овал і скоба; d - виступ кришки"""
    x = s * (WB + d); rext(m, rounded([(y - .045, z - .07), (y + .045, z - .07), (y + .045, z + .07), (y - .045, z + .07)], .04, 3), *sorted((x - .004, x + .005)), .002, flat('dark'), 'x', 1)
    tube(m, (x + s * .010, y, z - .055), (x + s * .010, y, z + .03), .008, 'steel', 6)


def fittings(m, seg):
    hi = seg > 12
    for s in (-1, 1):
        # дверцята насосного відсіку: накладна плита з чотирма ребрами
        x = s * WB; rext(m, rounded([(.36, 1.14), (2.0, 1.14), (2.0, 2.06), (.36, 2.06)], .03, 3 if hi else 1), *sorted((x - s * .01, x + s * .012)), .005, tank_uv, 'x', 1)
        for y0, y1, z in ((.46, .98, 1.28), (1.28, 1.90, 1.28), (.46, 1.90, 1.48), (.46, 1.90, 1.68), (.46, 1.90, 1.88)) if hi else (): boxr(m, x + s * .008, x + s * .026, y0, y1, z - .012, z + .012, PT, .007)
        if hi: handle(m, s, 1.13, 1.30, .012)
        for y in (2.62, 2.80):                                                              # ліхтарі сигналів
            revolve(m, [(.062, 0), (.060, .012), (.052, .014)], (x, y, 1.62), (s, 0, 0), flat('chassis'), 18 if hi else 6, caps=False); revolve(m, [(.052, .010), (.03, .022), (0, .025)], (x, y, 1.62), (s, 0, 0), flat('red'), 18 if hi else 6, caps=False, face=1)
        if hi:
            for z in (1.62, 1.90): boxr(m, x - .004, x + .004 + s * .010, 3.14, 5.0, z - .012, z + .012, PT, .004)   # ребра панелі над візком
            for y0, y1 in ((5.45, 6.95), (7.10, 8.50), (8.65, 10.05)):                         # ящики рукавів: контур кришки, ручки, петлі
                z0, z1 = 1.22 if y0 < 6 else 1.53, 1.76; zl = 1.53 if y1 > 6.8 else z0
                for a, b, c, e in ((y0, y1, z1 - .010, z1 + .010), (y0, min(y1, 6.66) if y0 < 6 else y1, z0 - .008, z0 + .008), (y0 - .008, y0 + .008, z0, z1), (y1 - .008, y1 + .008, zl, z1)): boxr(m, x - .006, x + .006 + s * .004, a, b, c, e, PT, .003)
                for y in (y0 + .25, y1 - .25): handle(m, s, y, 1.64)
                for k in range(4): y = y0 + .15 + k * (y1 - y0 - .3) / 3; tube(m, (x + s * .010, y - .035, z1 + .012), (x + s * .010, y + .035, z1 + .012), .010, 'chassis', 6)
            for k in range(29): y = .06 + k * .068; tube(m, (x, y, 1.02), (x + s * .006, y, 1.02), .006, PT, 5)   # заклепки пояса
        tube(m, (x, .12, .90), (x + s * .012, .12, .90), .03, 'red', 10 if hi else 5)
    # бандажі цистерни
    half = [(WB, 1.80), (WB, ZS)] + [arc(a) for a in np.linspace(0, math.pi / 2, 14)[1:]]; ol = half + [(-a, b) for a, b in reversed(half[:-1])]
    for y in (2.98, 4.25, 5.55, 6.95, 8.30, 9.60) if hi else ():
        grid(m, [[np.array([a * f, y + d, ZS + (b - ZS) * f if b > ZS else b]) for a, b in ol] for d, f in ((-.030, .999), (-.024, 1.0055), (.024, 1.0055), (.030, .999))], tank_uv, nfix=lambda p, n: n if np.dot(n, (p[0], 0, max(p[2] - 1.9, .01))) >= 0 else -n)
    # задні дверцята, ліхтарі, вогнегасники, гаки
    rext(m, rounded([(-1.10, 1.02), (1.10, 1.02), (1.10, 2.16), (-1.10, 2.16)], .03, 3 if hi else 1), -.014, .01, .005, rear_uv, 'y', 1)
    for z in (1.22, 1.43, 1.64, 1.85, 2.02) if hi else (): boxr(m, -1.0, 1.0, -.030, -.010, z - .012, z + .012, PT, .007)
    if hi: tube(m, (0, -.03, 1.06), (0, -.03, 1.17), .012, 'steel', 8); boxr(m, -.03, .03, -.028, -.012, 1.07, 1.10, 'steel', .005)
    for a in (-.80, .80) if hi else (): tube(m, (a - .07, -.016, 2.165), (a + .07, -.016, 2.165), .014, 'chassis', 8)
    boxr(m, -.56, .56, -.016, .004, .75, .97, 'chassis', .010)                                # ніша таблички, без номера
    boxr(m, -1.40, 1.40, -.008, .02, .985, 1.0, PT, .004)
    for s in (-1, 1):
        a = s * 1.26
        for z, c in ((1.30, 'amber'), (1.12, 'red')): revolve(m, [(.055, 0), (.055, .022), (.047, .025)], (a, 0, z), (0, -1, 0), flat('black'), 18 if hi else 6, caps=False); revolve(m, [(.047, .020), (.03, .036), (0, .042)], (a, 0, z), (0, -1, 0), flat(c), 18 if hi else 6, caps=False)
        revolve(m, [(0, 0), (.060, 0), (.066, .012), (.066, .30), (.045, .345), (.020, .355), (.020, .385), (0, .385)], (a, -.085, 1.46), (0, 0, 1), flat('red'), 20 if hi else 6, caps=False, face='out')
        boxr(m, a - .028, a + .028, -.12, -.05, 1.845, 1.865, 'black', .006); tube(m, (a + .05, -.09, 1.83), (a + .078, -.09, 1.62), .009, 'black', 6)
        for z in (1.52, 1.72): boxr(m, a - .072, a + .072, -.155, .002, z - .010, z + .010, 'chassis', .004)
        sweep(m, [(s * .34, .10, .73), (s * .34, -.02, .725), (s * .34, -.085, .70), (s * .34, -.115, .645), (s * .34, -.10, .585), (s * .34, -.045, .56), (s * .34, .0, .585)], [(-.026, -.022), (.026, -.022), (.026, .022), (-.026, .022)], flat('chassis'), closed=True, caps=True)
    # дах: люк із маховичком, дихальні клапани, два настили
    zt = ZS + ZE; yh = 6.02; sg = 28 if hi else 8
    revolve(m, [(.34, -.06), (.34, .05), (.31, .06), (.30, .12), (.32, .125), (.32, .155), (.24, .185), (0, .195)], (0, yh, zt), (0, 0, 1), flat(PT), sg, caps=False, face='out')
    if hi:
        for k in range(8): a = math.pi / 4 * k; q = (.315 * math.cos(a), yh + .315 * math.sin(a)); tube(m, (*q, zt + .10), (*q, zt + .172), .013, 'steel', 8)
        hw = np.array([0, yh, zt + .305]); tube(m, (0, yh, zt + .18), hw, .016, 'steel', 8); revolve(m, [(.095, -.010), (.107, 0), (.095, .010), (.083, 0)], hw, (0, 0, 1), flat('chassis'), 20, caps=False)
        for a in (0, math.pi / 2): d = np.array([math.cos(a), math.sin(a), 0]) * .09; tube(m, hw - d, hw + d, .008, 'chassis', 6)
    for y in (5.30, 6.75): revolve(m, [(.05, -.04), (.05, .09), (.085, .095), (.085, .13), (.04, .16), (0, .163)], (.0, y, zt), (0, 0, 1), flat('steel'), 16 if hi else 6, caps=False, face='out')
    for y0, y1 in ((4.75, 5.62), (6.42, 7.50)):
        for s in (-1, 1):
            xa, xb = sorted((s * .12, s * .46)); boxr(m, xa, xb, y0, y1, zt + .030, zt + .045, 'plate', .004)
            for a in (xa, xb): boxr(m, a - .010, a + .010, y0, y1, zt + .012 if abs(a) < .3 else zt - .06, zt + .060, PT, .004)
            for y in (y0 + .12, y1 - .12): boxr(m, xa, xb, y - .015, y + .015, zt - .05, zt + .032, 'chassis', .004)
    # драбинка праворуч: два поручні за формою борту й відкидна сходинка під бортом
    off = .065; P = [(WB + off, 1.62), (WB + off, 1.85), (WB + off, ZS)]
    for f in np.linspace(.15, 1.30, 12 if hi else 5): x, z = arc(f); P.append((x + off * math.cos(f), z + off * math.sin(f)))
    P.append((.50, zt + off * 1.1))
    for y in (6.18, 6.56):
        pts = [np.array(q) for q in [(WB, y, 1.60)] + [(x, y, z) for x, z in P] + [(.46, y, zt + .02)]]
        for a, b in zip(pts, pts[1:]): tube(m, a, b, .016, PT, 8 if hi else 4)
        for q in pts[1:-1] if hi else (): revolve(m, [(0, -.0158), (.0155, -.005), (.0155, .005), (0, .0158)], q, (0, 1, 0), flat(PT), 8, caps=False)   # стики без щілин
        tube(m, (WB - .02, y + .02, 1.22), (WB + .035, y + .02, 1.12), .014, 'steel', 8 if hi else 4); tube(m, (WB + .035, y + .02, 1.13), (WB + .035, y + .02, .50), .014, 'steel', 8 if hi else 4)
    for z in (1.70, 1.97, 2.24, 2.48, 2.70): x = float(np.interp(z, [q[1] for q in P[:-1]], [q[0] for q in P[:-1]])); tube(m, (x, 6.18, z), (x, 6.56, z), .013, PT, 8 if hi else 4, caps=False)
    for z in (.51, .74, .98): tube(m, (WB + .035, 6.20, z), (WB + .035, 6.58, z), .013, 'steel', 8 if hi else 4)
    # рама, візок, опори, ящик
    for s in (-1, 1):
        boxr(m, s * .42, s * .54, .50, 7.30, 1.02, 1.42, 'chassis', .01); boxr(m, s * .42, s * .54, 7.20, 10.20, 1.36, 1.50, 'chassis', .01)
        boxr(m, s * .72, s * .84, 7.42, 7.54, .42, 1.49, 'chassis', .012); boxr(m, s * .745, s * .815, 7.445, 7.515, .33, .50, 'steel', .006); boxr(m, s * .63, s * .93, 7.34, 7.62, .31, .34, 'chassis', .008)   # опора з лапою
        tube(m, (s * .78, 7.42, .62), (s * .50, 6.85, 1.16), .026, 'chassis', 8 if hi else 4)
        boxr(m, s * .62, s * 1.24, 2.24, 2.26, .34, 1.08, 'rubber', .004)
    boxr(m, -.80, .80, 7.44, 7.52, 1.20, 1.28, 'chassis', .008); boxr(m, -.48, .48, 8.75, 9.85, 1.345, 1.385, 'steel', .006); boxr(m, -.46, .46, 8.9, 9.7, 1.38, 1.49, 'chassis', .006)
    boxr(m, -1.10, -.50, 5.60, 6.60, .72, 1.18, 'chassis', .03); bogie(m, T2, T1, 1.05, hi)
    tube(m, (.68, 5.55, 1.04), (.68, 6.05, 1.04), .14, 'chassis', 18 if hi else 6)               # ресивер
    if hi: boxr(m, .86, .94, .06, .14, .64, .72, 'chassis', .006); sweep(m, [(.90, .10, .68), (.90, .09, .45), (.90, .07, .20), (.90, .03, .06), (.90, -.06, .012), (.90, -.16, .009)], [(-.022, -.004), (.022, -.004), (.022, .004), (-.022, .004)], flat('rubber'), closed=True, caps=True)   # стрічка заземлення


def build(seg):
    Z.LOW = seg <= 8
    m = Mesh(); m.glass = Mesh()
    for y in (AXM, AXR, T1, T2): duals(m, y, seg)
    front(m, seg); cab(m, seg); chassis(m, seg); side(m, seg); fittings(m, seg)
    g = m.glass; del m.glass; Z.LOW = False; return m, g


# ---------------------------------------------------------------- розмальовки
PAL = {'khaki': {'cab': (86, 94, 62), 'body': (86, 94, 62), 'rim': (58, 62, 48), 'ink': (222, 222, 212)},
       'yellow': {'cab': (222, 160, 32), 'body': (224, 166, 38), 'rim': (52, 54, 52), 'ink': (170, 30, 26), 'wear': .7}}
FONT = 'C:/Windows/Fonts/bahnschrift.ttf'


def marks(d, rel, P):
    dk = tuple(int(c * .72) for c in P['body']); X0, Y0, w, h = A.REG['body']; X = lambda y: X0 + y / 10.5 * w; V = lambda z: Y0 + h - (z - ZR[0]) / 2.5 * h
    def line(a, b, k=2):
        d.line([a, b], fill=dk, width=k); x0, x1 = sorted((int(a[0]), int(b[0]))); y0, y1 = sorted((int(a[1]), int(b[1]))); rel[y0:y1 + k, x0:x1 + k] -= 1.2
    for y in (.28, 2.98, 5.22, 7.02, 8.58, 10.2): line((X(y), V(1.2 if y < 3 else 1.5)), (X(y), V(2.9)))
    line((X(0), V(1.0)), (X(2.1), V(1.0))); line((X(2.98), V(2.10)), (X(10.4), V(2.10)))
    d.rectangle([X(.36) - 2, V(2.06) - 2, X(2.0) + 2, V(1.14) + 2], outline=dk, width=2)
    for y in np.arange(.06, 10.3, .11):                                                     # заклепки вздовж пояса
        x = int(X(y)); yy = int(V(2.10)); rel[yy - 4:yy - 2, x:x + 2] += 1
    X0, Y0, w, h = A.REG['crear']; line((X0, Y0 + h - (2.14 - .6) / 2.5 * h), (X0 + w - 4, Y0 + h - (2.14 - .6) / 2.5 * h))
    X0, Y0, w, h = A.REG['bodyend']; zf = lambda z: Y0 + h - (z - 1.4) / 1.75 * h              # крива шва днища й болти
    Q = [(X0 + (x + 1.45) / 2.9 * w, zf(1.58 + .42 * abs(x / 1.4) ** 2.4)) for x in np.linspace(-1.4, 1.4, 41)]; d.line(Q, fill=dk, width=3)
    for a, b in Q[2:-2:3]: d.ellipse([a - 2, b + 10, a + 2, b + 14], fill=dk)
    x, y, w, h = A.REG['bumper']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=(26, 26, 25)); n = 27
    for k in range(0, n, 2): d.rectangle([x + k * w / n, y, x + (k + 1) * w / n, y + h - 1], fill=(228, 182, 36))
    x, y, w, h = A.REG['plate']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=(112, 114, 110))
    for i in range(0, w, 8):
        for j in range(0, h, 8): q = 2 if (i + j) // 8 % 2 else -2; d.line([(x + i + 2, y + j + 4 - q), (x + i + 6, y + j + 4 + q)], fill=(150, 152, 148), width=1)


def letters(v, P):
    """лівий борт - дзеркало правого, потім на обох бортах напис і знак"""
    f = texture_path('tz22_%s.png' % v); im = Image.open(f); bx = A.REG['body']; lx = A.REG['bodyL']; KY, KZ = 2048 / 10.5, 512 / 2.5; rng = np.random.default_rng(22)
    im.paste(im.crop((bx[0], bx[1], bx[0] + bx[2], bx[1] + bx[3])).transpose(Image.FLIP_LEFT_RIGHT), lx[:2])
    def stick(r, t, y, z, alpha=.92):
        """t - малюнок, y - відступ у метрах від лівого краю ділянки, z - верх; фарба місцями протерта"""
        a = np.asarray(t.getchannel('A')).astype(float) * alpha * np.clip(1.15 - np.abs(rng.normal(0, .14, (t.height, t.width))), 0, 1); t = t.copy(); t.putalpha(Image.fromarray(a.astype(np.uint8)))
        x0, y0 = int(r[0] + y * KY), int(r[1] + r[3] - (z - ZR[0]) * KZ); bg = im.crop((x0, y0, x0 + t.width, y0 + t.height)).convert('RGBA'); bg.alpha_composite(t); im.paste(bg, (x0, y0))
    fo = ImageFont.truetype(FONT, 200); fo.set_variation_by_axes([600, 78])
    s = 'ВОГНЕНЕБЕЗПЕЧНО'; b = fo.getbbox(s); g = Image.new('RGBA', (b[2] + 24 * 20, b[3] - b[1]), P['ink'] + (0,)); q = ImageDraw.Draw(g); x = 0
    for c in s: e = fo.getbbox(c); q.text((x - e[0], -b[1]), c, font=fo, fill=P['ink'] + (255,)); x += e[2] - e[0] + 24
    g = g.crop((0, 0, x - 24, g.height)).resize((int(2.75 * KY), int(.23 * KZ)), Image.LANCZOS)
    n = 4; w, h = int(.56 * KY), int(.52 * KZ); t = Image.new('RGBA', (w * n, h * n), (0, 0, 0, 0)); q = ImageDraw.Draw(t); L = lambda pts: [(a * w * n, c * h * n) for a, c in pts]
    q.polygon(L([(.5, 0), (1, 1), (0, 1)]), fill=(24, 24, 22, 255)); q.polygon(L([(.5, .10), (.925, .955), (.075, .955)]), fill=(236, 196, 38, 255))
    q.polygon(L([(.50, .34), (.545, .46), (.58, .42), (.64, .58), (.655, .72), (.60, .83), (.53, .87), (.555, .76), (.50, .62), (.45, .76), (.47, .87), (.40, .83), (.345, .72), (.36, .58), (.43, .45)]), fill=(24, 24, 22, 255))
    t = t.resize((w, h), Image.LANCZOS)
    for r, back in ((bx, False), (lx, True)):
        for pic, y0, L_, z, al in ((g, 7.20, 2.75, 2.47, .92), (t, 2.10, .56, 2.16, .97)): stick(r, pic, 10.5 - y0 - L_ if back else y0, z, al)
    im.save(f, optimize=True)


def main():
    A.R, A.AXF, A.AXM, A.AXR = R, AXF, T1, T2                                               # межі бризок бруду в make_apa5d
    for v in PAL: A.textures(v, 'tz22', PAL, marks, YR, ZR, CAB0); letters(v, PAL[v])
    f = texture_path('tz22_NML.png'); nm = np.asarray(Image.open(f)).copy(); x, y, w, h = A.REG['body']; s = nm[y:y + h, x:x + w][:, ::-1].copy(); s[..., 0] = 255 - s[..., 0]; nm[1536:1536 + h, x:x + w] = s; Image.fromarray(nm, 'RGBA').save(f, optimize=True)
    near, far = build(26), build(8)
    for v in PAL:
        lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 600, near), (600, 4000, far))]
        write_obj8(object_path('vehicles/tz22_%s.obj' % v), lods, '../../textures/tz22_%s.png' % v, '../../textures/tz22_NML.png')
        q = np.array([p[0] for t in near[0].tris for p in t]); print('tz22_%s' % v, sum(len(q.tris) for q in near), sum(len(q.tris) for q in far), q.min(0).round(2), q.max(0).round(2))


if __name__ == '__main__':
    main()
