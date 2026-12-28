"""Радіолокаційна станція П-18: антенна машина і апаратна машина на шасі Урал-4320 (шасі, кабіна й колеса з make_apa5d).

Джерела: фото Wikimedia Commons P-18_air_defense_radar_system-1.JPG (антенна машина збоку й антена знизу), P-18-radar-main-antenna.jpg
(обидві машини ззаду), P-18_radar_on_Ural-4320_&_Ural-375D_trucks.jpg, Malakhit_radar_1.jpg (виносні опори).
Масштаб знято з боковини Урала за базою 3.525 м: кузов антенної машини 3.7 м завдовжки, дах 3.15 м, вісь антени близько 6.35 м,
антена 2 поверхи по 8 директорних антен з кроком 1.75 м (полотно близько 12.3 м) і 2.1 м між поверхами.
Припущення: креслень немає, тож розміри з фото мають похибку до 10 %; вікна на лівому борті апаратної і ФВУ узагальнені.
Без номерних знаків, емблем і написів. p18_antenna_* - антена стоїть під кутом 35 градусів, p18_antenna_rot_* - обертається (4 об/хв).
Осі: x праворуч, y уперед, z вгору; y = 0 на задньому краї кузова.
Запуск: python make_p18.py [тека виводу]"""
import math

import numpy as np

import make_apa5d as A
from library_paths import object_path
from xpobj import Mesh, write_obj8

Z = A.Z
uv, rext, revolve, tube, boxr, flat, rounded, cap = A.uv, A.rext, A.revolve, A.tube, A.boxr, A.flat, A.rounded, A.cap
for i_, n_ in enumerate(('kframe', 'curtain')): A.REG[n_] = (1408 + (5 + i_) * 64, 320 + 2 * 64, 64, 64)   # вільні клітинки атласу
YR, ZR = (-.3, 4.5), (.9, 3.3)                                                              # межі проєкції борту
MY = 2.0                                                                                    # вісь щогли
ZB = 6.35                                                                                   # вісь антенної труби
DX, NX, ROW = 1.75, 8, 1.05                                                                 # крок, кількість і півповерх антен


def body_uv(p, n, c):
    a = np.abs(n); u = (p[1] - YR[0]) / (YR[1] - YR[0]); v = (p[2] - ZR[0]) / (ZR[1] - ZR[0])
    if a[2] > max(a[0], a[1]): return uv('bodytop', (p[0] + 1.25) / 2.5, u) if n[2] > 0 else uv('chassis', .5, .5)
    if a[1] > a[0]: return uv('bodyend', (p[0] + 1.25) / 2.5 if n[1] < 0 else (1.25 - p[0]) / 2.5, v)
    return uv('body', u if n[0] < 0 else 1 - u, v)


def spare(m, seg, c):
    """запасне колесо віссю вздовж машини, лицем назад"""
    sp = Mesh(); A.wheel(sp, 0, 0, 0, -1, max(seg - 4, 6), lugs=False)
    rot = lambda v: np.array([-v[1], v[0], v[2]])
    for t in sp.tris: m.tris.append(tuple((rot(p) + np.array(c), rot(nn), u) for p, nn, u in t))


def frame_rect(m, P, r, uvn='body', seg=6):
    for k in range(len(P)): tube(m, P[k], P[(k + 1) % len(P)], r, uvn, seg, caps=False)


def jacks(m, seg):
    """чотири виносні гвинтові опори"""
    for s in (-1, 1):
        for y in (.10, 3.35):
            boxr(m, s * .70, s * 1.30, y - .06, y + .06, 1.15, 1.27, 'chassis', .01)
            A.obox(m, (s * 1.0, y + .06, 1.02), (s * .24, -.08, .12), (0, .025, 0), (-.02 * s, 0, .04), 'chassis') if y < 1 else None   # підкіс
            tube(m, (s * 1.30, y, .30), (s * 1.30, y, 1.36), .045, 'chassis', 10)
            tube(m, (s * 1.30, y, .04), (s * 1.30, y, .34), .025, 'steel', 8)
            revolve(m, [(.0, .07), (.05, .06), (.17, .03), (.17, .0)], (s * 1.30, y, 0), (0, 0, 1), flat('chassis'), 14 if seg > 12 else 6, caps=False)
            if seg > 12: tube(m, (s * 1.30, y - .10, 1.31), (s * 1.30, y + .10, 1.31), .010, 'steel', 5)   # ручка гвинта


def shelter(m, seg):
    """кузов антенної машини: гранований кожух, нижні борти з ребрами, задні двері, поручні на даху, місце щогли"""
    hi = seg > 12; nr = 2 if hi else 1
    boxr(m, -.78, .78, .12, 4.05, 1.13, 1.37, 'chassis', .01)
    prof = rounded([(-1.15, 1.36), (1.15, 1.36), (1.22, 2.30), (.72, 3.15), (-.72, 3.15), (-1.22, 2.30)], .05, 3 if hi else 1)
    rext(m, prof, .05, 3.78, .03, body_uv, 'y', nr)
    sx = lambda z: float(np.interp(z, [1.36, 2.30], [1.15, 1.22]))
    for s in (-1, 1):
        for z_ in (1.40, 1.80): boxr(m, s * (sx(z_) - .02), s * (sx(z_) + .035), .07, 3.76, z_ - .025, z_ + .025, 'body', .008)   # обв'язка нижнього борту
        for k in range(8 if hi else 0):
            y = .10 + k * (3.63 / 7); boxr(m, s * (sx(1.5) - .02), s * (sx(1.7) + .022), y - .025, y + .025, 1.40, 1.80, 'body', .006)
        for k in range(4 if hi else 0):                                                     # засуви кожуха
            y = .55 + k * .88; boxr(m, s * sx(1.9), s * (sx(1.9) + .03), y - .03, y + .03, 1.83, 1.95, 'chassis', .005)
        pts = [(s * .86, y, 2.91) for y in (.30, 1.05, 2.95, 3.60)]                          # поручні вздовж даху на стійках
        for p in pts: tube(m, p, (p[0], p[1], 3.42), .014, 'body', 6)
        tube(m, (s * .86, .20, 3.42), (s * .86, 3.70, 3.42), .016, 'body', 6)
        if hi: boxr(m, s * .70, s * 1.00, 3.77, 3.80, 1.55, 2.10, 'dark', .004)            # ґрати охолодження на передній стінці
    # задні двері: стик, петлі, ручка, рамка
    boxr(m, -.006, .006, .040, .052, 1.42, 3.10, 'dark', .002)
    if hi:
        for s in (-1, 1):
            for z_ in (1.65, 2.25): boxr(m, s * 1.02, s * 1.12, .030, .052, z_ - .03, z_ + .03, 'chassis', .005)
            boxr(m, s * .10, s * .30, .020, .035, 1.50, 1.52, 'steel', .004)
            for x_ in (.10, .30): boxr(m, s * x_ - .008, s * x_ + .008, .020, .052, 1.50, 1.60, 'steel', .003)
        boxr(m, .03, .07, .015, .052, 2.00, 2.18, 'chrome', .006)
    # ущільнення щогли на даху
    boxr(m, -.46, .46, MY - .46, MY + .46, 3.13, 3.20, 'body', .02)
    revolve(m, [(.42, 0), (.40, .05), (.33, .10), (.29, .11)], (0, MY, 3.195), (0, 0, 1), flat('chassis'), 20 if hi else 6, caps=False)
    # простір за кабіною: запасне колесо, драбина на дах, рама для укладання антен
    spare(m, seg, (.42, 4.10, 2.01)); boxr(m, .34, .50, 4.29, 4.385, 1.30, 2.50, 'chassis', .01); boxr(m, .34, .50, 3.95, 4.32, 1.30, 1.395, 'chassis', .01)
    for y in (3.86, 4.24): tube(m, (-1.08, y, 1.12), (-1.08, y, 3.06), .018, 'body', 6)
    for k in range(7 if hi else 3): z_ = 1.35 + k * (.26 if hi else .6); tube(m, (-1.08, 3.86, z_), (-1.08, 4.24, z_), .012, 'body', 5, caps=False)
    for y in (3.86, 4.24):
        tube(m, (-1.08, y, 3.06), (1.08, y, 3.06), .020, 'body', 6)
        tube(m, (1.08, y, 1.12), (1.08, y, 3.06), .018, 'body', 6)
        for x_ in (-.60, 0, .60): tube(m, (x_, y, 3.06), (x_, y, 3.26), .016, 'body', 6)
        tube(m, (-.62, y, 3.26), (.62, y, 3.26), .018, 'body', 6)
    for x_ in (-1.08, -.36, .36, 1.08): tube(m, (x_, 3.86, 3.06), (x_, 4.24, 3.06), .014, 'body', 5, caps=False)
    for s in (-1, 1): boxr(m, s * .70, s * 1.10, 3.84, 4.26, 1.10, 1.14, 'chassis', .006)      # опора стійок


def mast(m, seg):
    """нерухома ґратчаста щогла й редуктор обертання"""
    hi = seg > 12; a = .20; z0, z1 = 3.15, 5.42; n = 6
    for sx in (-1, 1):
        for sy in (-1, 1): boxr(m, sx * a - .025, sx * a + .025, MY + sy * a - .025, MY + sy * a + .025, z0, z1, 'body', .006)
    L = [z0 + .08 + (z1 - z0 - .10) * k / n for k in range(n + 1)]
    for k, z_ in enumerate(L):
        for s in (-1, 1):
            boxr(m, -a, a, MY + s * a - .014, MY + s * a + .014, z_ - .018, z_ + .018, 'body', .004)
            boxr(m, s * a - .014, s * a + .014, MY - a, MY + a, z_ - .018, z_ + .018, 'body', .004)
        if k < n:
            for s in (-1, 1):
                q = s if k % 2 else -s
                tube(m, (-a * q, MY + s * a, z_), (a * q, MY + s * a, L[k + 1]), .013, 'body', 6, caps=False)
                tube(m, (s * a, MY + a * q, z_), (s * a, MY - a * q, L[k + 1]), .013, 'body', 6, caps=False)
    boxr(m, -.27, .27, MY - .27, MY + .27, z1 - .02, z1 + .04, 'body', .01)                    # фланець
    revolve(m, [(.17, 0), (.24, .03), (.25, .30), (.21, .36), (.21, .44)], (0, MY, z1 + .03), (0, 0, 1), flat('body'), 22 if hi else 8, caps=False)   # редуктор
    boxr(m, .18, .44, MY - .15, MY + .15, z1 + .06, z1 + .32, 'body', .03); tube(m, (.31, MY, z1 - .22), (.31, MY, z1 + .08), .085, 'body', 14)   # двигун
    boxr(m, -.36, -.20, MY - .13, MY + .13, z1 + .02, z1 + .30, 'body', .02); boxr(m, -.14, .14, MY - .36, MY - .20, z1 + .05, z1 + .28, 'body', .02)
    for k in range(8 if hi else 0):
        t = 2 * math.pi * k / 8; boxr(m, .225 * math.cos(t) - .012, .225 * math.cos(t) + .012, MY + .225 * math.sin(t) - .012, MY + .225 * math.sin(t) + .012, z1 + .385, z1 + .41, 'steel', .003)
    for j in range(3 if hi else 1):                                                         # кабелі вздовж щогли
        x_ = .24 + j * .035; A.cable(m, [(x_, MY - .18, z1 + .04), (x_ + .02, MY - .24, 4.9), (x_, MY - .25, 4.0), (x_ - .02, MY - .22, 3.20)], .014)


def yagi(m, x, z, s, seg):
    """директорна антена: вертикальна рамка рефлектора, часті пруті біля неї, рідкі директори спереду"""
    hi = seg > 12
    tube(m, (x, -.64, z), (x, 1.28, z), .017, 'body', 6 if hi else 4)
    fr = rounded([(-.56, -.20), (.56, -.20), (.56, .20), (-.56, .20)], .07, 3 if hi else 1)
    frame_rect(m, [(x + a, -.64, z + b) for a, b in fr], .008, 'body', 4)
    tube(m, (x - .56, -.64, z), (x + .56, -.64, z), .008, 'body', 4, caps=False); tube(m, (x, -.64, z - .20), (x, -.64, z + .20), .008, 'body', 4, caps=False)   # перехрестя тримає рамку на балці
    rod = lambda y, h: tube(m, (x - h, y, z + .017), (x + h, y, z + .017), .007 if hi else .009, 'body', 4, caps=False)
    for k in range(8 if hi else 4): rod(-.57 + k * (.07 if hi else .16), .47)
    for k in range(4): rod(.24 + k * .33, .42 - k * .015)
    if hi:
        boxr(m, x - .04, x + .04, -.07, .07, z - .035, z + .035, 'body', .008)                  # хомут на стояку
        A.cable(m, [(x, -.04, z - s * .03), (x + .10, -.10, z - s * .35), (x + .03, -.06, z - s * .75), (x, -.03, z - s * (ROW - .05))], .009, 4)   # фідер


def antenna(m, seg):
    """обертова частина навколо осі x = y = 0; антени дивляться вздовж +y"""
    hi = seg > 12; X = (NX - 1) / 2 * DX
    z0 = 5.89
    revolve(m, [(.0, .0), (.23, .0), (.25, .03), (.25, .12), (.18, .16), (.16, .34), (.0, .34)], (0, 0, z0), (0, 0, 1), flat('body'), 22 if hi else 8, caps=False)   # поворотний стіл
    boxr(m, -.30, .30, -.17, .17, ZB - .13, ZB + .13, 'body', .03)                           # центральний вузол труби
    for s in (-1, 1):                                                                       # труба з трьох колін на фланцях
        tube(m, (s * .28, 0, ZB), (s * 3.45, 0, ZB), .062, 'body', 14)
        tube(m, (s * 3.45, 0, ZB), (s * (X + .10), 0, ZB), .050, 'body', 12)
        for x_ in (.36, 1.75, 3.45, 5.10): tube(m, (s * (x_ - .03), 0, ZB), (s * (x_ + .03), 0, ZB), .092, 'body', 12)
    A.obox(m, (0, -.36, ZB + .24), (.10, 0, 0), (0, .46, -.14), (0, .025, .085), 'body')         # похила балка з механізмом нахилу
    boxr(m, -.14, .14, -.92, -.70, ZB + .24, ZB + .48, 'body', .02)
    tube(m, (0, 0, ZB + .10), (0, 0, ZB + .78), .032, 'body', 10)                              # стояк для відтяжок
    revolve(m, [(.0, .08), (.05, .06), (.05, .0), (.0, -.02)], (0, 0, ZB + .78), (0, 0, 1), flat('body'), 10 if hi else 4, caps=False)
    for s in (-1, 1):
        for x_ in (2.6, 4.4, 5.9): tube(m, (0, 0, ZB + .76), (s * x_, 0, ZB + .055), .007 if hi else .009, 'cable', 4, caps=False)
        for x_ in (2.6, 4.4) if hi else (): tube(m, (0, -.80, ZB + .36), (s * x_, 0, ZB + .03), .007, 'cable', 4, caps=False)   # відтяжки в площині обертання
        for j in range(2 if hi else 0):                                                     # фідери вздовж труби
            A.cable(m, [(s * .25, -.10 - j * .05, ZB + .02), (s * .95, -.07, ZB - .08 - j * .03), (s * 1.75, -.06, ZB - .05), (s * 2.65, -.06, ZB - .10 - j * .03),
                        (s * 3.5, -.06, ZB - .05), (s * 4.4, -.05, ZB - .09), (s * 5.2, -.05, ZB - .05)], .013, 4)
    for k in range(NX):
        x = (k - (NX - 1) / 2) * DX
        tube(m, (x, 0, ZB - ROW - .05), (x, 0, ZB + ROW + .05), .026, 'body', 8)
        boxr(m, x - .05, x + .05, -.085, .085, ZB - .085, ZB + .085, 'body', .015)
        for s in (-1, 1): yagi(m, x, ZB + s * ROW, s, seg)


def van(m, seg):
    """апаратна машина: кунг зі скошеними краями даху, двері праворуч спереду, вікна ліворуч, кондиціонер і запасне колесо ззаду"""
    hi = seg > 12; nr = 2 if hi else 1; Y0, Y1, W_ = .03, 4.26, 1.20
    boxr(m, -.78, .78, .15, 4.20, 1.13, 1.37, 'chassis', .01)
    pr = rounded([(-W_, 1.36), (W_, 1.36), (W_, 2.72), (.85, 3.18), (-.85, 3.18), (-W_, 2.72)], .06, 3 if hi else 1); rext(m, pr, Y0, Y1, .04, body_uv, 'y', nr)
    if hi: Z.kung_lining(m, pr, Y0, Y1)
    for s in (-1, 1):
        for z_ in (1.43, 2.70): boxr(m, s * (W_ - .02), s * (W_ + .018), Y0 + .05, Y1 - .05, z_ - .02, z_ + .02, 'body', .006)
        for y in (1.45, 2.90) if hi else (): boxr(m, s * (W_ - .02), s * (W_ + .015), y - .03, y + .03, 1.45, 2.68, 'body', .005)
    Z.KW = W_
    for yc in (.95, 3.50): Z.kung_window(m, -1, yc - .30, yc + .30, 2.05, 2.52)
    boxr(m, -W_ - .10, -W_ + .02, 1.80, 2.50, 2.15, 2.60, 'body', .02)                          # кожух вентиляції на лівому борті
    for k in range(6 if hi else 0): boxr(m, -W_ - .112, -W_ - .095, 1.86, 2.44, 2.20 + k * .062, 2.225 + k * .062, 'dark', .004)
    # двері праворуч спереду й підніжка
    for a0, a1, b0, b1 in ((3.18, 3.20, 1.50, 2.62), (3.90, 3.92, 1.50, 2.62), (3.18, 3.92, 1.48, 1.50), (3.18, 3.92, 2.62, 2.64)):
        boxr(m, W_ - .01, W_ + .006, a0, a1, b0, b1, 'dark', .002)
    if hi:
        boxr(m, W_, W_ + .04, 3.26, 3.36, 2.02, 2.06, 'chrome', .006)
        for z_ in (1.70, 2.45): boxr(m, W_, W_ + .025, 3.88, 3.97, z_ - .04, z_ + .04, 'chassis', .005)
    for y in (3.28, 3.80): tube(m, (W_ - .03, y, 1.40), (W_ + .10, y, .52), .014, 'steel', 6)
    for k in range(3): z_ = .55 + k * .28; x_ = W_ + .10 - k * .04; boxr(m, x_ - .09, x_ + .05, 3.27, 3.81, z_ - .012, z_ + .012, 'steel', .004)
    boxr(m, W_ - .02, W_ + .05, 1.80, 2.40, 1.62, 2.02, 'body', .015)                           # лючок вводу кабелів
    for k in range(4 if hi else 0): revolve(m, [(.045, 0), (.045, .03), (.03, .045), (0, .045)], (W_ + .05, 1.89 + k * .14, 1.74), (1, 0, 0), flat('black'), 10, caps=False)
    # задня стінка: кондиціонер праворуч угорі, щиток, запасне колесо ліворуч на кронштейні
    boxr(m, .58, 1.08, -.22, Y0 + .02, 2.10, 2.78, 'body', .025)
    for k in range(7 if hi else 0): boxr(m, .64, 1.02, -.232, -.215, 2.20 + k * .072, 2.225 + k * .072, 'dark', .004)
    boxr(m, .62, 1.02, -.06, Y0 + .02, 1.55, 1.95, 'body', .015); boxr(m, .70, .94, -.066, -.055, 1.62, 1.88, 'dark', .003)
    spare(m, seg, (-.55, -.30, 1.92)); boxr(m, -.63, -.47, -.12, Y0 + .02, 1.50, 2.34, 'chassis', .01)
    for s in (-1, 1): tube(m, (-.55 + s * .36, .25, 1.18), (-.55 + s * .36, -.52, 1.22), .022, 'chassis', 8); tube(m, (-.55 + s * .36, -.52, 1.21), (-.55 + s * .10, -.53, 1.92), .020, 'chassis', 8)
    tube(m, (-.93, .25, 1.18), (-.70, .25, 1.18), .022, 'chassis', 8)                          # поперечка кронштейна до підрамника
    tube(m, (-.67, -.53, 1.92), (-.43, -.53, 1.92), .020, 'chassis', 8)
    # дах: люк, два грибки, стакан антени і штир
    boxr(m, -.40, .30, 2.55, 3.25, 3.16, 3.24, 'body', .02)
    for x_, y in ((.50, 1.0), (-.50, 1.9)): revolve(m, [(.07, 0), (.07, .13), (.17, .13), (.17, .18), (.10, .22), (0, .23)], (x_, y, 3.17), (0, 0, 1), flat('body'), 14 if hi else 6, caps=False)
    tube(m, (-.70, 3.95, 3.10), (-.70, 3.95, 3.36), .035, 'black', 10); tube(m, (-.70, 3.95, 3.36), (-.70, 3.95, 5.60), .008, 'black', 5)


def base(m, seg):
    for y in (A.AXF, A.AXM, A.AXR):
        for s in (-1, 1): A.wheel(m, s * A.TR, y, A.R, s, seg)
    A.chassis(m, seg); A.front(m, seg); A.cab(m, seg)


def build(seg, kind):
    """повертає (кузов, скло, обертова частина навколо осі щогли)"""
    Z.LOW = seg <= 6
    m = Mesh(); m.glass = Mesh(); r = Mesh(); base(m, seg)
    if kind == 'van': van(m, seg)
    else: shelter(m, seg); jacks(m, seg); mast(m, seg); antenna(r, seg)
    g = m.glass; del m.glass; Z.LOW = False; return m, g, r


def turned(src, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); out = Mesh()
    q = lambda v: np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]])
    for t in src.tris: out.tris.append(tuple((q(p) + np.array([0, MY, 0]), q(n), u) for p, n, u in t))
    return out


PAL = {'khaki': {'cab': (86, 94, 62), 'body': (86, 94, 62), 'rim': (64, 70, 52)},
       'green': {'cab': (58, 78, 52), 'body': (58, 78, 52), 'rim': (48, 60, 44)}}


def marks(d, rel, P):
    """шви листів із заклепками на кузові, темний бампер, кольори рам і фіранок"""
    dark = tuple(int(c * .82) for c in P['body'])
    x, y, w, h = A.REG['body']
    for ym in (.72, 1.45, 2.18, 2.90, 3.60):
        for uu in ((ym - YR[0]) / (YR[1] - YR[0]), 1 - (ym - YR[0]) / (YR[1] - YR[0])):
            cx = int(x + uu * w); d.line([(cx, y), (cx, y + h)], fill=dark, width=1); rel[y:y + h, cx - 1:cx + 1] -= .5
            for ry in range(y + 6, y + h, 12): rel[ry - 1:ry + 2, cx - 4:cx - 1] += .7
    x, y, w, h = A.REG['bodytop']
    for ym in (.72, 1.45, 2.18, 2.90, 3.60): ry = int(y + h - (ym - YR[0]) / (YR[1] - YR[0]) * h); d.line([(x, ry), (x + w, ry)], fill=dark, width=1); rel[ry - 1:ry + 1, x:x + w] -= .5
    for name, col in (('bumper', P['cab']), ('kframe', P['body']), ('curtain', (150, 146, 128))):
        x, y, w, h = A.REG[name]; d.rectangle([x, y, x + w - 1, y + h - 1], fill=col)


SPIN = ['ANIM_begin', 'ANIM_trans\t0\t0\t%g\t0\t0\t%g\t0\t0\tnone' % (-MY, -MY), 'ANIM_rotate_begin\t0\t1\t0\tsim/time/total_running_time_sec',
        'ANIM_rotate_key\t0\t0', 'ANIM_rotate_key\t15\t-360', 'ANIM_keyframe_loop\t15', 'ANIM_rotate_end']


def main():
    for v in PAL: A.textures(v, 'p18', PAL, marks, YR, ZR)
    for kind, names in (('antenna', ('p18_antenna', 'p18_antenna_rot')), ('van', ('p18_van',))):
        near, far = build(24, kind), build(6, kind)
        for name in names:
            def parts(b):
                m, g, r = b
                if name.endswith('rot'): return [(m, ['ATTR_no_blend\t0.5']), (r, SPIN), (g, ['ANIM_end', 'ATTR_blend'])]
                return [(m, ['ATTR_no_blend\t0.5']), (turned(r, 35), []), (g, ['ATTR_blend'])]
            for v in PAL:
                write_obj8(object_path('vehicles/%s_%s.obj' % (name, v)), [(0, 300, parts(near)), (300, 4000, parts(far))], '../../textures/p18_%s.png' % v, '../../textures/p18_NML.png')
            print(name, sum(len(q.tris) for q in near), sum(len(q.tris) for q in far))


if __name__ == '__main__':
    main()
