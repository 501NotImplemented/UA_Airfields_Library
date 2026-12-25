"""Малий паливозаправник АТЗ-4-131 на шасі ЗІЛ-131.

Джерела: креслення 1966 ZIL 131 ATZ-4 (getoutlines.com/blueprints/14643: збоку, спереду, ззаду; масштаб від бази 3350 + 1250 мм),
габарити 6850 x 2470 x 2610 мм (media.belgim.by/sssr/07549-80.pdf); фото Wikimedia Commons: ZIL-131_fuel_truck.JPEG,
ZiL-131_cysterna.JPG; кольори цивільного варіанта за фото цистерни ЗІЛ-130. Кабіна, передок і рама спільні з make_ac40.
Припущення: вміст насосної шафи не показано, обв'язка під цистерною, крила візка й рукави узагальнені.
Написи українські: «ВОГНЕНЕБЕЗПЕЧНО» на бортах, ззаду знак класу 3 і табличка 33/1203 (бензин). Без номерів і емблем.
atz_khaki - військовий, atz_civil - синя кабіна й помаранчева цистерна.
Осі: x праворуч, y уперед, z вгору; y = 0 умовний нуль рами, задній край машини y = 0.02.
Запуск: python make_atz.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import make_ac40 as C
from library_paths import object_path
from xpobj import Mesh, write_obj8

A, Z = C.A, C.Z
uv, grid, cap, rext, revolve, tube, boxr, flat, rounded, sweep, obox, cable = (
    Z.uv, Z.grid, Z.cap, Z.rext, Z.revolve, Z.tube, Z.boxr, Z.flat, Z.rounded, Z.sweep, A.obox, A.cable)
PT = 'bodytop'                                                                              # фарба цистерни для дрібних деталей
YR, ZR = (.30, 3.32), (1.20, 2.30)                                                          # межі проєкції борту цистерни
ZC, TA, TB, EX = 1.75, 1.035, .52, 2.35                                                     # центр, півосі й показник суперовалу перерізу


# ---------------------------------------------------------------- цистерна
def oval(k, n):
    """n точок суперовалу через рівну довжину дуги, зменшеного в k разів"""
    th = np.linspace(0, 2 * math.pi, 2001); c, s = np.cos(th), np.sin(th)
    x, z = TA * np.sign(c) * abs(c) ** (2 / EX), TB * np.sign(s) * abs(s) ** (2 / EX)
    L = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(z)))]; q = np.linspace(0, L[-1], n, endpoint=False)
    return [(k * a, ZC + k * b) for a, b in zip(np.interp(q, L, x), np.interp(q, L, z))]


def z_at(x, top=True): return ZC + (1 if top else -1) * TB * (1 - min(abs(x) / TA, 1) ** EX) ** (1 / EX)
def x_at(z): return TA * (1 - min(abs(z - ZC) / TB, 1) ** EX) ** (1 / EX)


def tank_uv(p, n, c):
    a = np.abs(n); u = (p[1] - YR[0]) / (YR[1] - YR[0]); v = (p[2] - ZR[0]) / (ZR[1] - ZR[0])
    if a[1] > max(a[0], a[2]): return uv('crear', (p[0] + 1.25) / 2.5, v) if n[1] < 0 else uv(PT, (p[0] + 1.25) / 2.5, .5 * v)
    if a[2] > a[0] * 1.6: return uv(PT, (p[0] + 1.25) / 2.5, u)
    return uv('body', u if n[0] > 0 else 1 - u, v)                                           # напис читається з обох бортів


def box_uv(p, n, c):
    a = np.abs(n); v = (p[2] - 1.2) / 1.2
    if a[2] > max(a[0], a[1]): return uv(PT, (p[0] + 1.25) / 2.5, (p[1] - 3.3) / 3)
    return uv('bodyend', (p[1] - 3.3) / .85 if a[0] >= a[1] else (p[0] + 1.25) / 2.5, v)


def out(p, n): return n if np.dot(n, p - np.array([0, min(max(p[1], .6), 3.0), ZC])) >= 0 else -n


def tank(m, seg):
    hi = seg > 12; n = 64 if hi else 20
    end = [(.15 * (1 - math.cos(a)), math.sin(a)) for a in np.radians([0, 15, 27, 38, 48, 57, 66, 74, 82, 90] if hi else [0, 45, 90])]   # еліптичне днище
    rows = [(.33 + d, k) for d, k in end] + [(y, 1.0) for y in np.linspace(.9, 2.8, 5 if hi else 1)] + [(3.32 - d, k) for d, k in reversed(end)]
    grid(m, [[np.array([x, y, z]) for x, z in oval(k, n)] for y, k in rows], tank_uv, close_j=True, nfix=out)
    for y, w in ((.50, .035), (.82, .022), (2.73, .022), (3.15, .035)) if hi else ():        # бандажі, обабіч напису
        grid(m, [[np.array([x, y + d, z]) for x, z in oval(k, n)] for d, k in ((-w, .999), (-w * .6, 1.011), (w * .6, 1.011), (w, .999))], lambda p, n, c: tank_uv(p, n * np.array([1, 0, 1]), c), close_j=True, nfix=out)
    # горловина з відкидною кришкою, дихальні клапани
    sg = 28 if hi else 8; yn, zt = 2.20, ZC + TB
    revolve(m, [(.30, -.04), (.30, .02), (.275, .03), (.27, .18), (.30, .185), (.30, .215), (.22, .25), (.0, .262)], (0, yn, zt), (0, 0, 1), flat(PT), sg, caps=False, face='out')
    if hi:
        for k in range(6):
            a = math.pi / 6 + k * math.pi / 3; x, y = .30 * math.cos(a), yn + .30 * math.sin(a); tube(m, (x, y, zt + .13), (x, y, zt + .24), .014, 'steel', 8)
        boxr(m, -.05, .05, yn - .37, yn - .27, zt + .14, zt + .22, 'chassis', .008); tube(m, (-.10, yn, zt + .27), (.10, yn, zt + .27), .010, 'steel', 6)
        for s in (-1, 1): tube(m, (s * .10, yn, zt + .24), (s * .10, yn, zt + .27), .010, 'steel', 6)
    for y, h in ((1.62, .12), (2.78, .10)): revolve(m, [(.045, -.03), (.045, h), (.07, h + .005), (.07, h + .035), (.03, h + .06), (.0, h + .06)], (.22, y, zt), (0, 0, 1), flat('steel'), 14 if hi else 5, caps=False, face='out')
    # трап на даху й драбинка на лівому борті
    for s in (-1, 1):
        xw = s * .52; zw = z_at(.52) + .05
        boxr(m, xw - .13, xw + .13, 1.10, 3.14, zw - .010, zw + .010, 'plate', .004)
        for x in (xw - .13, xw + .13): boxr(m, x - .006, x + .006, 1.10, 3.14, zw - .010, zw + .032, 'steel', .003)   # бортики
        for y in (1.2, 2.05, 2.9): boxr(m, xw - .12, xw + .12, y - .015, y + .015, z_at(.64) - .02, zw - .008, 'chassis', .004)
    P = [(-(x_at(z) + .05), z) for z in (1.42, 1.60, 1.80, 1.98, 2.10, 2.18)] + [(-.70, 2.262), (-.62, z_at(.52) + .075)]
    for y in (2.76, 3.10):
        pts = [(-1.10, y, 1.22)] + [(x, y, z) for x, z in P]
        for a, b in zip(pts, pts[1:]): tube(m, a, b, .016, PT, 8 if hi else 4)
        for z in (1.50, 2.02): tube(m, (-(x_at(z) - .02), y, z), (-(x_at(z) + .05), y, z), .012, PT, 6, caps=False)
    for z in (1.42, 1.66, 1.90, 2.12): x = -float(np.interp(z, [q[1] for q in P], [-q[0] for q in P])); tube(m, (x, 2.76, z), (x, 3.10, z), .014, PT, 8 if hi else 4, caps=False)


# ---------------------------------------------------------------- насосна шафа за кабіною
def cabinet(m, seg):
    hi = seg > 12; nr = 3 if hi else 1; W = 1.02
    rext(m, rounded([(-W, 1.25), (W, 1.25), (W, 1.98), (W - .10, 2.27), (-W + .10, 2.27), (-W, 1.98)], .05, 3 if hi else 1), 3.37, 4.08, .025, box_uv, 'y', nr)
    for s in (-1, 1):
        for y0, y1 in ((3.41, 3.715), (3.735, 4.04)):                                       # дві стулки: плита, ручка, петлі
            rext(m, rounded([(y0, 1.30), (y1, 1.30), (y1, 1.93), (y0, 1.93)], .02, 2 if hi else 1), *sorted((s * (W - .01), s * (W + .012))), .005, box_uv, 'x', 1)
            for z in (1.42, 1.80) if hi else (): yy = y0 + .004 if y0 < 3.6 else y1 - .004; tube(m, (s * (W + .012), yy, z - .04), (s * (W + .012), yy, z + .04), .012, 'chassis', 8)
            for k in range(5 if hi else 0): z = 1.72 + k * .035; obox(m, (s * (W + .014), (y0 + y1) / 2, z), (s * .010, 0, -.006), (0, .10, 0), (s * .002, 0, .010), 'dark')   # жалюзі
        for y in (3.68, 3.77): boxr(m, s * (W + .010), s * (W + .032), y - .012, y + .012, 1.52, 1.62, 'chrome', .006)
        rext(m, rounded([(3.37, 2.0), (4.08, 2.0), (4.08, 2.02), (3.37, 2.02)], .004, 1), *sorted((s * (W - .04), s * (W + .025))), .003, flat(PT), 'x', 1)   # водостік
        boxr(m, s * .46, s * .94, 3.40, 4.06, .90, 1.25, 'chassis', .02)                     # ящики під шафою
        for y in (3.50, 3.95): boxr(m, s * .935, s * .955, y - .02, y + .02, 1.00, 1.10, 'steel', .005)
        revolve(m, [(.0, .0), (.055, .0), (.06, .01), (.06, .25), (.04, .29), (.018, .30), (.018, .33), (.0, .33)], (s * 1.02, 3.73, .90), (0, 0, 1), flat('red'), 16 if hi else 6, caps=False, face='out')   # вогнегасник
        boxr(m, s * 1.005, s * 1.035, 3.70, 3.76, 1.22, 1.25, 'black', .005)
        for z in (.98, 1.12): boxr(m, s * .93, s * 1.085, 3.665, 3.795, z - .01, z + .01, 'chassis', .003)
    boxr(m, -.46, .46, 3.40, 4.06, 1.02, 1.25, 'chassis', .01)
    tube(m, (.62, 3.72, 2.23), (.62, 3.72, 2.38), .035, 'chassis', 12 if hi else 4); tube(m, (.62, 3.72, 2.38), (.62, 3.62, 2.40), .035, 'chassis', 12 if hi else 4)   # витяжка


# ---------------------------------------------------------------- підрамник, крила візка, рукави, задок
def underframe(m, seg):
    hi = seg > 12; sg = 16 if hi else 5
    for s in (-1, 1): boxr(m, s * .42 - .045, s * .42 + .045, .40, 3.42, 1.00, 1.16, 'chassis', .01)
    for y in (.62, 1.36, 2.26, 3.12):                                                       # ложементи за формою днища
        N = 10 if hi else 4; xs = np.linspace(-.80, .80, N + 1); zb = lambda x: 1.08 + .30 * max(abs(x) - .46, 0)
        for a, b in zip(xs, xs[1:]): 
            for sy in (-1, 1): cap(m, [np.array([x, y + sy * .03, z]) for x, z in ((a, zb(a)), (b, zb(b)), (b, z_at(b, False) + .015), (a, z_at(a, False) + .015))], (0, sy, 0), flat('chassis'))
            cap(m, [np.array(p) for p in ((a, y - .03, zb(a)), (b, y - .03, zb(b)), (b, y + .03, zb(b)), (a, y + .03, zb(a)))], (0, 0, -1), flat('chassis'))
    for s in (-1, 1):
        xc = s * .905; path = [(xc, y, z) for y, z in ((3.46, .86), (3.36, 1.10), (3.28, 1.19), (3.18, 1.225), (2.0, 1.225), (.78, 1.225), (.68, 1.19), (.62, 1.12))]
        sweep(m, path, [(-.20, -.008), (.20, -.008), (.20, .008), (-.20, .008)], flat(PT), closed=True)   # плаский щиток над візком
        for a, b in zip(path, path[1:]): tube(m, (a[0] + s * .20, a[1], a[2]), (b[0] + s * .20, b[1], b[2]), .014, PT, 8 if hi else 4)
        for y in (.95, 2.0, 3.05): boxr(m, s * .46, s * .80, y - .025, y + .025, 1.13, 1.22, 'chassis', .006)
        # всмоктувальний і роздавальний рукави в кронштейнах над щитком
        for x, r, uvn in ((1.02, .042, 'black'), (.90, .034, 'black')):
            tube(m, (s * x, .74, 1.30), (s * x, 2.50 if s < 0 else 3.16, 1.30), r, uvn, 14 if hi else 4)
            for y in (.74, 2.50 if s < 0 else 3.16): tube(m, (s * x, y - .035, 1.30), (s * x, y + .035, 1.30), r + .012, 'steel', 14 if hi else 4)
        for k in range(18 if hi else 0): y = .86 + k * (1.56 if s < 0 else 2.20) / 17; tube(m, (s * 1.02, y - .008, 1.30), (s * 1.02, y + .008, 1.30), .047, 'black', 12, caps=False)   # ребра рукава
        for y in (1.0, 1.75, 2.35): boxr(m, s * .85, s * 1.08, y - .02, y + .02, 1.228, 1.275, PT, .005); boxr(m, s * 1.07, s * 1.085, y - .02, y + .02, 1.23, 1.35, PT, .004)
        # задні кутові ящики з ліхтарями
        rext(m, rounded([(s * .66, .82), (s * 1.12, .82), (s * 1.12, 1.30), (s * .66, 1.30)], .03, 3 if hi else 1), .34, .62, .012, flat(PT), 'y', 2 if hi else 1)
        for x, nm in ((1.03, 'amber'), (.91, 'red')):
            revolve(m, [(.056, -.004), (.056, .02), (.050, .022)], (s * x, .34, 1.17), (0, -1, 0), flat('black'), sg, caps=False)
            revolve(m, [(.050, .018), (.036, .034), (.0, .040)], (s * x, .34, 1.17), (0, -1, 0), flat(nm), sg, caps=False)
        boxr(m, s * .72, s * .80, .325, .345, 1.00, 1.05, 'chrome', .006)
        boxr(m, s * .70, s * 1.10, .60, .62, .40, .84, 'black', .003)                          # бризковик
        tube(m, (s * .42, .26, .84), (s * .42, .10, .84), .05, 'chassis', sg); revolve(m, [(.0, .0), (.085, .0), (.085, .03), (.0, .04)], (s * .42, .10, .84), (0, -1, 0), flat('black'), sg, caps=False)   # буфери
    # зливна обв'язка: труба з днища, засувка з маховичком, патрубок із кришкою
    tube(m, (0, .70, 1.30), (0, .70, 1.12), .06, 'steel', sg); tube(m, (0, .74, 1.12), (0, .30, 1.12), .05, 'steel', sg)
    for y in (.56, .44): tube(m, (0, y - .012, 1.12), (0, y + .012, 1.12), .085, 'steel', sg)
    revolve(m, [(.062, .0), (.062, .05), (.074, .055), (.074, .08), (.0, .09)], (0, .31, 1.12), (0, -1, 0), flat('chrome'), sg, caps=False)
    tube(m, (0, .50, 1.14), (0, .50, 1.235), .014, 'steel', 8)
    if hi: revolve(m, [(.07, -.008), (.08, .0), (.07, .008), (.06, .0)], (0, .50, 1.235), (0, 0, 1), flat('red'), 18, caps=False); tube(m, (-.07, .50, 1.235), (.07, .50, 1.235), .007, 'red', 6); tube(m, (0, .43, 1.235), (0, .57, 1.235), .007, 'red', 6)
    if hi: cable(m, [(.24, .30, .70), (.245, .255, .60), (.25, .235, .40), (.255, .225, .20), (.262, .20, .06), (.275, .14, .012), (.29, .06, .010)], .008, 6); boxr(m, .215, .265, .225, .245, .66, .72, 'steel', .005)   # ланцюг заземлення


def build(seg):
    Z.LOW = seg <= 6
    m = Mesh(); m.glass = Mesh()
    for y in (A.AXF, A.AXM, A.AXR):
        for s in (-1, 1): A.wheel(m, s * A.TR, y, A.R, s, 32 if seg > 12 else seg)
    C.chassis(m, seg); C.front(m, seg); C.cab(m, seg, crew=False); underframe(m, seg); cabinet(m, seg); tank(m, seg)
    g = m.glass; del m.glass; Z.LOW = False; return m, g


# ---------------------------------------------------------------- розмальовки
PAL = {'khaki': {'cab': (86, 94, 62), 'body': (86, 94, 62), 'rim': (64, 70, 52), 'bumper': (44, 46, 40), 'ink': (222, 222, 212)},
       'civil': {'cab': (58, 112, 158), 'body': (214, 112, 34), 'rim': (40, 42, 44), 'bumper': (210, 210, 204), 'ink': (238, 238, 232), 'wear': .6}}
FONT = 'C:/Windows/Fonts/arialbd.ttf'


def marks(d, rel, P):
    im = d._image
    def panel(name, u0, v0, u1, v1, size_m, paint):
        """малюнок у рівному масштабі 400 px/м, вписаний у прямокутник ділянки (u, v знизу вгору)"""
        x, y, w, h = A.REG[name]; t = Image.new('RGBA', (int(size_m[0] * 400), int(size_m[1] * 400)), (0, 0, 0, 0)); paint(ImageDraw.Draw(t), *t.size)
        box = [round(x + u0 * w), round(y + h - v1 * h), round(x + u1 * w), round(y + h - v0 * h)]
        t = t.resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS); im.paste(t.convert('RGB'), box[:2], t.getchannel('A'))
    def rect(name, col): x, y, w, h = A.REG[name]; d.rectangle([x, y, x + w - 1, y + h - 1], fill=col)
    for n, col in (('bumper', P['bumper']), ('blue', (24, 60, 190)), ('plate', (140, 142, 140))): rect(n, col)
    def word(t, w, h):
        f = ImageFont.truetype(FONT, int(h * 1.30)); s = 'ВОГНЕНЕБЕЗПЕЧНО'; b = t.textbbox((0, 0), s, font=f)
        g = Image.new('RGBA', (b[2] - b[0], b[3] - b[1]), (0, 0, 0, 0)); ImageDraw.Draw(g).text((-b[0], -b[1]), s, font=f, fill=P['ink'] + (255,))
        t._image.paste(g.resize((w, h), Image.LANCZOS), (0, 0))
    L, H = YR[1] - YR[0], ZR[1] - ZR[0]; lw, lh, zc = 1.76, .19, 1.78
    panel('body', .5 - lw / 2 / L, (zc - lh / 2 - ZR[0]) / H, .5 + lw / 2 / L, (zc + lh / 2 - ZR[0]) / H, (lw, lh), word)
    def diamond(t, w, h):                                                                   # знак небезпеки класу 3: полум'я на червоному ромбі
        c = w / 2; t.polygon([(c, 0), (w, c), (c, w), (0, c)], fill=(250, 250, 250, 255)); q = w * .04; t.polygon([(c, q), (w - q, c), (c, w - q), (q, c)], fill=(196, 30, 28, 255))
        fl = [(.50, .18), (.57, .30), (.60, .25), (.655, .38), (.63, .49), (.56, .55), (.44, .55), (.37, .49), (.345, .39), (.41, .32), (.44, .37)]
        t.polygon([(a * w, b * w) for a, b in fl], fill=(250, 250, 250, 255)); t.rectangle([.36 * w, .58 * w, .64 * w, .61 * w], fill=(250, 250, 250, 255))
        f = ImageFont.truetype(FONT, int(w * .20)); t.text((c, .75 * w), '3', font=f, fill=(250, 250, 250, 255), anchor='mm')
    def adr(t, w, h):
        t.rectangle([0, 0, w - 1, h - 1], fill=(240, 240, 236, 255)); t.rectangle([9, 9, w - 10, h - 10], fill=(232, 118, 24, 255), outline=(16, 16, 16, 255), width=5); t.line([(9, h / 2), (w - 10, h / 2)], fill=(16, 16, 16, 255), width=5)
        f = ImageFont.truetype(FONT, int(h * .38))
        for s, v in (('33', .28), ('1203', .73)): t.text((w / 2, h * v), s, font=f, fill=(16, 16, 16, 255), anchor='mm')
    U = lambda x: (x + 1.25) / 2.5; V = lambda z: (z - ZR[0]) / H
    panel('crear', U(-.46), V(1.60), U(-.12), V(1.94), (.34, .34), diamond); panel('crear', U(.08), V(1.62), U(.50), V(1.92), (.42, .30), adr)
    x, y, w, h = A.REG['plate']                                                             # рифлення «квінтет»
    for i in range(0, w, 8):
        for j in range(0, h, 8): q = 2 if (i + j) // 8 % 2 else -2; d.line([(x + i + 2, y + j + 4 - q), (x + i + 6, y + j + 4 + q)], fill=(176, 178, 176), width=1)


def main():
    for v in PAL: A.textures(v, 'atz', PAL, marks, YR, ZR, C.CAB0)
    near, far = build(24), build(6)
    for v in PAL:
        lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 600, near), (600, 4000, far))]
        write_obj8(object_path('vehicles/atz_%s.obj' % v), lods, '../../textures/atz_%s.png' % v, '../../textures/atz_NML.png')
        print('atz_%s' % v, sum(len(q.tris) for q in near), sum(len(q.tris) for q in far))


if __name__ == '__main__':
    main()
