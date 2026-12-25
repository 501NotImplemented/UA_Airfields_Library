"""Старі спрощені предмети, зроблені наново під тими самими назвами: візок із балонами, рама для балонів, лежача бочка,
сходинка, шафа, домкрати, парашутні тренажери (підвісна система, сходи, стійка з ранцями), дров'яник і будка з сайдингу.

Розміри, розташування частин і нуль узято зі старих моделей (Цунів, Ягеллон, Луквиця), деталі типові, без окремих фото.
Осі: x праворуч, y вперед (північ), z вгору. Запуск: python make_workshop_gear.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
from asset_kit import Kit, RUST, face, made, moved, put, sheet, solid, turn, wall
from make_site_details import cylinder, drum
from make_stand_equipment import bolt, box, pipe, wheel

A = lambda *v: np.array(v, float)
PI = math.pi
LONG = ('red', 'yellow', 'grey', 'blue', 'pale', 'dark', 'timber', 'steel', 'strap')
REG = {'red': (0, 0, 2048, 96), 'yellow': (0, 96, 2048, 96), 'grey': (0, 192, 2048, 96), 'blue': (0, 288, 2048, 96), 'pale': (0, 384, 2048, 96), 'dark': (0, 480, 2048, 64), 'strap': (0, 544, 2048, 32),
       'timber': (0, 576, 2048, 96), 'steel': (0, 672, 2048, 64), 'boards': (0, 736, 2048, 512), 'siding': (0, 1248, 1024, 512), 'roof': (1024, 1248, 512, 512), 'slate': (1536, 1248, 512, 512),
       'cylb': (0, 1760, 256, 256), 'drum': (256, 1760, 384, 256), 'drumt': (640, 1760, 128, 128), 'rubber': (640, 1888, 128, 128), 'cab': (768, 1760, 256, 288), 'white': (1024, 1760, 128, 128),
       'canvask': (1024, 1888, 160, 160), 'canvasd': (1184, 1888, 160, 160), 'gauge': (1152, 1760, 96, 96), 'black': (1248, 1760, 64, 64), 'rust': (1312, 1760, 64, 64), 'bark': (1344, 1888, 160, 160),
       'logs': (1376, 1760, 128, 128), 'door': (1504, 1760, 160, 288), 'window': (1664, 1760, 224, 224), 'conc': (1888, 1760, 160, 160), 'trim': (1888, 1920, 160, 64), 'panel': (1888, 1984, 160, 64)}
K = Kit('workshop_gear', REG, 2048, 2048, LONG, 815)


def textures():
    for k, c, r in (('red', (158, 40, 34), 1.75), ('yellow', (196, 154, 34), 1.7), ('grey', (150, 154, 155), 1.65), ('blue', (50, 112, 172), 1.6), ('pale', (146, 163, 176), 1.6)): K.paint(k, c, r, .13, 70, 0, .18)
    K.fill('dark', (44, 44, 43), 35, 0, .05, .06); K.paint('steel', (132, 134, 133), 1.6, .12, 95, 150, .15)
    K.fill('strap', (98, 96, 70), 14, 0, .06, .05); x, y, w, h = REG['strap']; K.rgb[y:y + h, x:x + w] *= (1 + .07 * np.sin(np.arange(w) * 1.5))[None, :, None]; K.rgb[y:y + h, x:x + w] *= (1 - .16 * (np.abs(np.arange(h) - h / 2) > h * .36))[:, None, None]
    K.wood('timber', (156, 138, 110), 1)
    # дошки дров'яника: різні, колись пофарбовані, фарба злазить; смуга 2048 пікселів = 4 м, дошки вертикальні
    K.wood('boards', (138, 126, 108), 34, 'y'); _, _, w, h = REG['boards']; tone = [(126, 146, 124), (150, 112, 112), (138, 130, 116), (148, 144, 134), (120, 128, 136), (134, 118, 92)]; st = w / 34; rgb = K.cut(K.rgb, 'boards'); q = (np.arange(w) / st).astype(int)
    pick = K.rng.integers(0, len(tone), 35); on = K.rng.uniform(.15, .75, 35) * (K.rng.uniform(size=35) < .65); peel = np.clip(.75 + K.n('boards', 30, 3) * .35 + K.n('boards', 5, 2) * .25, 0, 1)
    al = (on[q][None] * peel)[..., None]; rgb[:] = rgb * (1 - al) + np.array(tone, float)[pick][q][None] * (rgb.mean(2, keepdims=True) / 126) * al
    low = np.clip((np.arange(h)[:, None] / h - .80) / .20, 0, 1) + K.n('boards', 25, 10) * .12; K.blend('boards', np.clip(low, 0, 1) * .42, (76, 72, 60))
    for v in (.17, .83):
        for i in range(34):
            for e in (-.2, .2): K.dot(int((i + .5 + e) * st), REG['boards'][1] + int(h * v))
    # сайдинг: панелі 0,2 м, ділянка 4,2 x 2,8 м; пил і патьоки внизу
    K.fill('siding', (206, 207, 203), 85, 0, .012, .02); _, _, w, h = REG['siding']; st = h / 14; y = np.arange(h); p = (y % st) / st; s = K.cut(K.rgb, 'siding'); e = np.clip(1 - np.minimum(y % st, st - y % st) / 1.6, 0, 1)
    s[:] *= (1.02 - .07 * p)[:, None, None]; K.blend('siding', e[:, None] * np.ones((1, w)) * .55, (92, 93, 92)); K.cut(K.rel, 'siding')[:] += ((p - .5) * 2.2)[:, None] - e[:, None] * 1.5
    K.blend('siding', np.clip(K.n('siding', 60, 3) * .4 + K.n('siding', 20, 14) * .3 - .35, 0, 1) * .30, (128, 124, 112)); K.blend('siding', np.clip((y[:, None] / h - .86) / .14 + K.n('siding', 12) * .12, 0, 1) * .40, (122, 110, 90))
    K.blend('siding', np.clip(K.n('siding', 40) * .5 + (y[:, None] / h - .95), 0, 1) * .35, (104, 116, 82))
    # дах: металочерепиця кроком 0,35 м, ділянка 2,4 x 2,4 м; азбестовий шифер
    K.paint('roof', (124, 38, 34), 2.6, .10, 95, 0, .1); _, _, w, h = REG['roof']; x = np.arange(w); y = np.arange(h); wv = np.sin(x / w * 13 * 2 * PI)[None] * np.ones((h, 1)); st = h / 7; sp = np.clip(1 - (y % st) / 5, 0, 1)[:, None] * np.ones((1, w))
    K.cut(K.rgb, 'roof')[:] *= (1 + .11 * wv - .30 * sp)[..., None]; K.cut(K.rel, 'roof')[:] += wv * 2.6 + ((y % st) / st)[:, None] * 3
    K.corrugated('slate', (146, 145, 138), 18, 9, 12, 0, 'x', 3.4); K.blend('slate', np.clip(K.n('slate', 18) * .5 + K.n('slate', 5) * .4 - .35, 0, 1) * .55, (104, 108, 84)); K.blend('slate', np.clip(K.n('slate', 40, 6) * .5, 0, 1) * .30, (84, 80, 74))
    # метал, тканина, дрібне
    K.paint('cylb', (152, 42, 36), 2.0, .12, 75, 0, .2); K.paint('drum', (150, 40, 34), 1.45, .16, 60, 0, .35); K.paint('drumt', (142, 40, 34), 1.25, .18, 50); K.fill('rubber', (48, 47, 45), 22, 0, .05, .09); K.paint('rust', (112, 80, 60), 1.2, .1, 40)
    K.paint('cab', (154, 44, 38), 1.95, .13, 70, 0, .3); K.lines('cab', (.5,), (), 2, .5, 2); K.lines('cab', (.04, .96), (.04, .96), 1, .7, 1.2)
    def slots(d, w, h):
        for q in (.15, .60):
            for i in range(5): d.line([(w * q, h * .12 + i * 7), (w * (q + .25), h * .12 + i * 7)], fill=(62, 24, 22), width=2)
            for i in range(4): d.line([(w * q, h * .84 + i * 7), (w * (q + .25), h * .84 + i * 7)], fill=(62, 24, 22), width=2)
    K.draw('cab', slots); K.paint('white', (196, 196, 188), 1.9, .14, 70, 0, .2)
    for k, c in (('canvask', (112, 106, 74)), ('canvasd', (66, 62, 54))):
        K.fill(k, c, 12, 0, .05, .08); _, _, w, h = REG[k]; y, x = np.mgrid[0:h, 0:w]; K.cut(K.rgb, k)[:] *= (1 + .035 * ((x // 2 + y // 2) % 2) + .03 * K.n(k, 8))[..., None]; K.cut(K.rel, k)[:] += K.n(k, 10) * .9; K.lines(k, (.10, .90), (.12, .62, .88), 2, .72, 1.4)
    K.fill('gauge', (222, 221, 212), 180)
    def dial(d, w, h):
        d.ellipse((1, 1, w - 2, h - 2), outline=(40, 40, 40), width=7)
        for i in range(11): t = math.radians(225 - 27 * i); d.line([(w / 2 + w * .30 * math.cos(t), h / 2 - h * .30 * math.sin(t)), (w / 2 + w * .39 * math.cos(t), h / 2 - h * .39 * math.sin(t))], fill=(30, 30, 30), width=3)
        d.line([(w / 2, h / 2), (w * .28, h * .66)], fill=(160, 30, 26), width=4); d.ellipse((w * .44, h * .44, w * .56, h * .56), fill=(40, 40, 40))
    K.draw('gauge', dial); K.fill('black', (24, 24, 23), 30)
    K.fill('bark', (104, 88, 68), 10, 0, .08, .08); g = K.n('bark', .9, 12); K.cut(K.rgb, 'bark')[:] *= (1 + .17 * g)[..., None]; K.cut(K.rel, 'bark')[:] += g * 1.6
    K.fill('logs', (178, 150, 108), 14, 0, .04, .05); _, _, w, h = REG['logs']; y, x = np.mgrid[0:h, 0:w]; r = np.hypot(x - w / 2, y - h / 2) / (w / 2); t = np.arctan2(y - h / 2, x - w / 2); ringz = np.sin((r + .02 * K.n('logs', 12)) * 46)
    K.cut(K.rgb, 'logs')[:] *= (1 + .07 * ringz - .10 * r)[..., None]; crack = np.clip(1 - np.abs(((t * 3 / (2 * PI) + .04 * K.n('logs', 9)) % 1) - .5) * 60 * (r + .05), 0, 1) * (r > .12) * (r < .85); K.blend('logs', crack * .7, (74, 56, 38)); K.blend('logs', np.clip((r - .90) * 14, 0, 1), (84, 68, 50))
    K.paint('door', (200, 201, 197), 2.6, .08, 85, 0, .1); K.lines('door', (.12, .88), (.10, .46, .54, .92), 2, .72, 1.8); K.fill('window', (58, 70, 78), 230, 0, .01, .12)
    K.draw('window', lambda d, w, h: [d.line([(0, h * (.55 + .2 * i)), (w * .7, -h * .2 + h * .2 * i)], fill=(82, 96, 104), width=10) for i in range(2)])
    K.concrete('conc', (146, 143, 134), .4); K.paint('trim', (128, 40, 36), 2.5, .10, 85, 0, .1); K.fill('panel', (96, 92, 84), 20, 0, .05, .08); K.save()


# ---------------------------------------------------------------- вузли
def ring(m, R, r, reg, at=(0, 0, 0), axis=(0, 0, 1), n=32, k=10): k = 5 if Z.LOW else k; turn(m, [(R + r * math.cos(t), r * math.sin(t)) for t in np.linspace(-PI, PI, k + 1)], reg, at, axis, n, hard=75)


def pillow(m, at, a, b, h, reg, e=.42, tilt=0.):
    """м'який ранець: згладжена подушка 2a x 2b x 2h; тканина лягає за найближчою площиною"""
    nu, nv = (12, 7) if Z.LOW else (32, 17); f = lambda t, p: math.copysign(abs(t) ** p, t); P = []; N = []
    for i in range(nv):
        v = -PI / 2 + PI * i / (nv - 1); rp, rn = [], []
        for j in range(nu + 1):
            u = 2 * PI * j / nu; c, s = math.cos(v), math.sin(v); cu, su = math.cos(u), math.sin(u)
            rp.append(A(a * f(c, e) * f(cu, e), b * f(c, e) * f(su, e), h * f(s, e))); q = A(f(c, 2 - e) * f(cu, 2 - e) / a, f(c, 2 - e) * f(su, 2 - e) / b, f(s, 2 - e) / h); rn.append(q / (np.linalg.norm(q) + 1e-12))
        P.append(rp); N.append(rn)
    g = made(lambda mm: [Z.add_tri(mm, [P[i + x][j + y] for x, y in t], [N[i + x][j + y] for x, y in t], puv([P[i + x][j + y] for x, y in t], a, b, h, reg)) for i in range(nv - 1) for j in range(nu) for t in (((0, 0), (0, 1), (1, 1)), ((0, 0), (1, 1), (1, 0)))])
    m.tris += moved(g, *at, pitch=tilt).tris


def puv(T, a, b, h, reg):
    n = np.abs(np.cross(T[1] - T[0], T[2] - T[0])); n = n / (n.max() + 1e-12)
    if n[1] >= .72: return [Z.uv(reg, .5 + p[0] / a / 2, .5 + p[2] / h / 2) for p in T]
    if n[0] >= n[2]: return [Z.uv(reg, .5 + p[1] / b * .25, .5 + p[2] / h / 2) for p in T]
    return [Z.uv(reg, .5 + p[0] / a / 2, .5 + p[1] / b * .10) for p in T]


def gauge(m, p, d, r=.04):
    """манометр лицем у бік d"""
    p, d = A(*p), A(*d); turn(m, [(.3 * r, -.03), (r, -.022), (r * 1.06, .004), (r * 1.06, .016), (r * .94, .018)], 'black', p, d, 22, 30)
    e = np.cross(d, (0, 0, 1)); n = 10 if Z.LOW else 22; face(m, [p + d * .012 + (e * -math.cos(t) + A(0, 0, 1) * math.sin(t)) * r * .97 for t in np.linspace(0, 2 * PI, n, endpoint=False)], d, [Z.uv('gauge', .5 - .49 * -math.cos(t) * -1, .5 + .49 * math.sin(t)) for t in np.linspace(0, 2 * PI, n, endpoint=False)])


def foot(m, x, y, s, reg, t=.008): box(m, x - s, x + s, y - s, y + s, 0, t, reg, .002)


# ---------------------------------------------------------------- обладнання
def cart(m):
    """візок зарядки стиснутим газом: два балони, шафка з манометрами, бухта шланга, ручка на захід"""
    for y in (-.28, .28): pipe(m, [(-.40, y, .15), (.40, y, .15), (.40, y, .90), (-.40, y, .90), (-.40, y, .15)], .017, 'red', 10, .07)
    for x in (-.40, .40):
        for z in (.15, .90): pipe(m, [(x, -.28, z), (x, .28, z)], .017, 'red', 10)
    box(m, -.38, -.02, -.27, .27, .155, .168, 'steel', .002); pipe(m, [(0, -.28, .15), (0, .28, .15)], .015, 'red', 8)
    for y in (-.14, .14):
        put(m, cylinder, 'cylb', None, False, at=(-.15, y, .168), s=.66 / .80 * .90)
        for z in (.36, .74): turn(m, [(.083, z - .018), (.088, z - .016), (.088, z + .016), (.083, z + .018)], 'steel', (-.15, y, 0), n=28)
    for z in (.36, .74): box(m, -.244, -.236, -.28, .28, z - .016, z + .016, 'steel', .002); pipe(m, [(-.24, -.28, z), (-.40, -.28, z)], .010, 'steel', 8); pipe(m, [(-.24, .28, z), (-.40, .28, z)], .010, 'steel', 8)
    # колектор із фільтром-осушувачем і манометром
    pipe(m, [(-.15, -.135, 1.215), (-.15, -.06, 1.26), (-.15, .06, 1.26), (-.15, .135, 1.215)], .008, 'dark', 8, .03); turn(m, [(0, 1.245), (.030, 1.25), (.046, 1.27), (.046, 1.40), (.030, 1.42), (.014, 1.425), (.014, 1.45), (0, 1.452)], 'white', (-.15, 0, 0), n=22)
    pipe(m, [(-.15, 0, 1.36), (-.085, 0, 1.36)], .007, 'steel', 8); gauge(m, (-.06, 0, 1.36), (1, 0, 0), .034); pipe(m, [(-.15, 0, 1.26), (-.06, .05, 1.16), (.02, .07, .95), (.06, .08, .80)], .009, 'dark', 8, .06)
    # шафка редукторів
    solid(m, .04, .36, -.23, .23, .34, .76, 'cab', (.46, .42), top='drumt'); box(m, .02, .38, -.25, .25, .76, .785, 'red', .006); box(m, .02, .38, -.25, .25, .325, .342, 'red', .004)
    for x in (.06, .34): pipe(m, [(x, -.28, .15), (x, -.28, .34), (x, -.22, .34)], .010, 'red', 8, .03); pipe(m, [(x, .28, .15), (x, .28, .34), (x, .22, .34)], .010, 'red', 8, .03)
    for y in (-.12, .12): gauge(m, (.39, y, .665), (1, 0, 0), .042)
    for y in (-.04, .04): turn(m, [(.018, 0), (.020, .012), (.010, .020), (0, .021)], 'black', (.36, y, .675), (1, 0, 0), 12)
    if not Z.LOW:                                                                            # бухта шланга на двох гаках
        for i, (R, o) in enumerate(((.125, .012), (.118, .030), (.128, .047), (.120, .064))): ring(m, R, .0095, 'dark', (.365 + o, .004 * (-1) ** i, .475 + .004 * i), (1, 0, 0), 36, 8)
        for y in (-.05, .05): pipe(m, [(.355, y, .585), (.445, y, .585), (.455, y, .62)], .006, 'steel', 6, .01)
        pipe(m, [(.43, .118, .47), (.43, .15, .36), (.41, .17, .30), (.39, .16, .27)], .0095, 'dark', 8, .04); turn(m, [(.013, 0), (.016, .01), (.016, .05), (.008, .055), (.008, .075), (0, .076)], 'steel', (.39, .16, .275), (0, 0, -1), 10)
    else: ring(m, .122, .03, 'dark', (.39, 0, .475), (1, 0, 0), 24)
    for s in (-1, 1): put(m, wheel, 0, 0, 0, .15, .06, at=(.15, s * .345, .15), yaw=PI / 2)
    pipe(m, [(.15, -.385, .15), (.15, .385, .15)], .012, 'steel', 8)
    for y in (-.13, .13): pipe(m, [(-.35, y, .15), (-.35, y, .012)], .014, 'red', 8); box(m, -.375, -.325, y - .025, y + .025, 0, .012, 'steel', .002)
    pipe(m, [(-.40, -.12, .86), (-.41, -.12, .96), (-.50, -.12, 1.74), (-.50, .12, 1.74), (-.41, .12, .96), (-.40, .12, .86)], .016, 'red', 10, .05)
    for y in (-.06, .06): pipe(m, [(-.50, y - .05, 1.74), (-.50, y + .05, 1.74)], .021, 'rubber', 10)


def cradle(m):
    """рама-ложемент для балонів: нижчий торець на захід, дві похилі напрямні, ребра й п'ятки"""
    for x, h in ((-.45, .29), (.45, .48)):
        pipe(m, [(x, -.22, .01), (x, -.22, h), (x, .22, h), (x, .22, .01)], .014, 'yellow', 10, .04)
        for y in (-.22, .22): box(m, x - .035, x + .035, y - .035, y + .035, 0, .008, 'yellow', .002)
        for y in (-.09, .09): pipe(m, [(x, y, .05), (x, y, h)], .010, 'yellow', 8)
        pipe(m, [(x, -.22, .05), (x, .22, .05)], .012, 'yellow', 8)
    for y in (-.22, .22):
        pipe(m, [(-.45, y, .05), (.45, y, .05)], .014, 'yellow', 10); pipe(m, [(-.45, y, .27), (.45, y, .46)], .014, 'yellow', 10); pipe(m, [(0, y, .05), (0, y, .365)], .010, 'yellow', 8)
    for x, z in ((-.22, .318), (.22, .411)):                                                  # ложементи: поперечка, дві вигнуті смуги з гумою
        pipe(m, [(x, -.22, z), (x, .22, z)], .012, 'yellow', 10)
        for c in (-.11, .11):
            w = np.linspace(PI * 1.10, PI * 1.90, 5 if Z.LOW else 15); r = .094; h = z + .011 + r
            for lo, hi, reg in ((r - .006, r, 'yellow'), (r - .014, r - .006, 'rubber')):      # сталь знизу, гума зверху, суцільні
                for a, b in zip(w, w[1:]):
                    p = lambda q, t, e: A(x + e, c + q * math.cos(t), h + q * math.sin(t)); n = lambda t, s: A(0, s * math.cos(t), s * math.sin(t))
                    for q, s in ((lo, -1), (hi, 1)):
                        P = [p(q, a, -.022), p(q, a, .022), p(q, b, .022), p(q, b, -.022)]; N = [n(a, s), n(a, s), n(b, s), n(b, s)]; U = [Z.uv(reg, *u) for u in ((0, 0), (.04, 0), (.04, .5), (0, .5))]
                        for k in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [P[l] for l in k], [N[l] for l in k], [U[l] for l in k])
                    for e in (-.022, .022): face(m, [p(lo, a, e), p(hi, a, e), p(hi, b, e), p(lo, b, e)], (e, 0, 0), [Z.uv(reg, *u) for u in ((0, 0), (.02, 0), (.02, .2), (0, .2))])
                for a, s in ((w[0], -1), (w[-1], 1)): face(m, [p(lo, a, -.022), p(lo, a, .022), p(hi, a, .022), p(hi, a, -.022)], (0, -s * math.sin(a), s * math.cos(a)), [Z.uv(reg, *u) for u in ((0, 0), (.04, 0), (.04, .1), (0, .1))])


def drum_lying(m):
    put(m, drum, 3.2, True, at=(-.43, 0, .291), roll=PI / 2, yaw=0)
    for x in (-.25, .25):
        for s in (-1, 1): g = made(lambda mm: solid(mm, -.05, .05, -.05, .05, 0, .07, 'timber', (4, .4))); g.tris = [tuple((A(p[0], p[1] * (1 - .75 * (p[2] / .07)) - (.0 if p[1] * s > 0 else .02 * s), p[2]), n, u) for p, n, u in t) for t in g.tris]; m.tris += moved(g, x, s * .165, 0).tris


def step(m):
    """сходинка 0,76 x 0,45 x 0,15 м зі сталевого листа: прорізи-ручки, рифлені гумові смуги"""
    X, Y, H = .38, .225, .15; box(m, -X, X, -Y, Y, H - .012, H, 'yellow', .004)
    for s in (-1, 1):
        wall(m, (-X if s < 0 else X, s * (Y - .002), 0), (-s, 0, 0) if s > 0 else (1, 0, 0), 2 * X, H - .01, 'yellow', (4, .19), [(X - .06, X + .06, .075, .105)], (0, s, 0)); wall(m, (-X if s < 0 else X, s * (Y - .008), 0), (-s, 0, 0) if s > 0 else (1, 0, 0), 2 * X, H - .01, 'yellow', (4, .19), [(X - .06, X + .06, .075, .105)], (0, -s, 0))
        wall(m, (s * (X - .002), -s * Y, 0), (0, s, 0), 2 * Y, H - .01, 'yellow', (4, .19), (), (s, 0, 0)); wall(m, (s * (X - .008), -s * Y, 0), (0, s, 0), 2 * Y, H - .01, 'yellow', (4, .19), (), (-s, 0, 0))
        ring_ = [(.06, .075), (.06, .105), (-.06, .105), (-.06, .075)]
        for (a, b), (c, d) in zip(ring_, ring_[1:] + ring_[:1]): pipe(m, [(a, s * (Y - .005), b), (c, s * (Y - .005), d)], .004, 'yellow', 6)
        box(m, -X, X, s * (Y - .012), s * (Y + .0), 0, .012, 'yellow', .002); box(m, s * (X - .012), s * X, -Y, Y, 0, .012, 'yellow', .002)
    for k in range(5): y = -.16 + .08 * k; box(m, -X + .04, X - .04, y - .022, y + .022, H, H + .004, 'rubber', .001)
    for x in (-X + .05, X - .05):
        for y in (-Y + .05, Y - .05): turn(m, [(.018, -.004), (.018, .020), (0, .021)], 'rubber', (x * 1.0, y, 0), n=10)


def cabinet(m):
    """інструментальна шафа з двома дверцятами, зверху фарбований ящик із защіпками; лице на південь"""
    X, Y = .42, .285; solid(m, -X + .03, X - .03, -Y + .04, Y - .03, 0, .06, 'dark', (4, .4)); solid(m, -X, X, -Y, Y, .06, .835, 'red', (4, .80), top='cab', faces='new'); wall(m, (-X, -Y, .06), (1, 0, 0), 2 * X, .775, 'cab', (2 * X, .775))
    box(m, -.43, .43, -.30, .30, .835, .860, 'red', .006); face(m, [(-X, -Y, .06), (X, -Y, .06), (X, Y, .06), (-X, Y, .06)], (0, 0, -1), [Z.uv('black', .5, .5)] * 4)
    for s in (-1, 1): box(m, *sorted((s * .012, s * (X - .012))), -Y - .014, -Y, .075, .822, 'red', .004)
    for s in (-1, 1):                                                                         # лице дверцят із жалюзі, петлі, ручка
        x0, x1 = (.018, X - .018) if s > 0 else (-X + .018, -.018); face(m, [(x0, -Y - .0150, .082), (x1, -Y - .0150, .082), (x1, -Y - .0150, .815), (x0, -Y - .0150, .815)], (0, -1, 0), [Z.uv('cab', *u) for u in (((.53, .03), (.97, .03), (.97, .97), (.53, .97)) if s > 0 else ((.03, .03), (.47, .03), (.47, .97), (.03, .97)))])
        for z in (.19, .70): pipe(m, [(s * (X - .004), -Y - .014, z - .035), (s * (X - .004), -Y - .014, z + .035)], .008, 'steel', 8)
    pipe(m, [(.045, -Y - .014, .42), (.045, -Y - .045, .43), (.045, -Y - .045, .53), (.045, -Y - .014, .54)], .006, 'steel', 8, .012); box(m, .032, .058, -Y - .019, -Y - .014, .36, .40, 'steel', .002)
    solid(m, -.28, .28, -.19, .19, .860, 1.03, 'white', (.56, .24)); box(m, -.288, .288, -.198, .198, 1.028, 1.092, 'white', .010)
    for x in (-.17, .17): box(m, x - .018, x + .018, -.206, -.190, .99, 1.065, 'steel', .003)
    pipe(m, [(-.07, 0, 1.090), (-.07, 0, 1.118), (.07, 0, 1.118), (.07, 0, 1.090)], .007, 'steel', 8, .015)


def tail_jack(m):
    """гвинтова підставка під хвіст: тринога, гайка-маховик, гумова п'ята"""
    F = [(0, .315), (-.275, -.155), (.275, -.155)]
    for x, y in F: d = A(x, y) / math.hypot(x, y); pipe(m, [(x, y, .02), (d[0] * .035, d[1] * .035, .56)], .015, 'yellow', 10); put(m, foot, 0, 0, .036, 'yellow', at=(x, y, 0), yaw=math.atan2(y, x)); turn(m, [(.020, .006), (.020, .03), (.016, .036)], 'yellow', (x, y, 0), n=12)
    at = lambda q, z: A(*q, 0) * (1 - (z - .02) / .60) + A(0, 0, z)
    for a, b in zip(F, F[1:] + F[:1]): pipe(m, [at(a, .17), at(b, .17)], .010, 'yellow', 8)
    turn(m, [(.026, .46), (.044, .47), (.050, .50), (.050, .62), (.040, .635), (.024, .636)], 'yellow', n=28); turn(m, [(0, .24), (.018, .245), (.018, .70)], 'steel', n=18)
    if not Z.LOW:
        for z in np.arange(.26, .455, .008): turn(m, [(.018, z), (.0205, z + .003), (.018, z + .006)], 'steel', n=14)
    turn(m, [(.020, .640), (.036, .642), (.036, .688), (.020, .690)], 'red', n=20); ring(m, .176, .0125, 'red', (0, 0, .665), n=44)
    for k in range(3): t = 2 * PI * k / 3 + .4; pipe(m, [(.03 * math.cos(t), .03 * math.sin(t), .665), (.172 * math.cos(t), .172 * math.sin(t), .665)], .009, 'red', 8)
    turn(m, [(.018, .695), (.045, .705), (.050, .715), (.050, .735), (.046, .738)], 'steel', n=24); turn(m, [(.046, .733), (.046, .752), (.034, .760), (0, .760)], 'rubber', n=24)


def wing_jack(m):
    """гідравлічний домкрат під крило: тринога, шток із запобіжною гайкою, насос"""
    F = [(.45, 0), (-.225, .39), (-.225, -.39)]; top = lambda q: A(q[0], q[1], 0) / math.hypot(*q) * .045 + A(0, 0, .93); at = lambda q, z: A(q[0], q[1], .02) + (top(q) - A(q[0], q[1], .02)) * (z - .02) / .91
    for q in F:
        pipe(m, [A(*q, .02), top(q)], .019, 'red', 12); put(m, foot, 0, 0, .045, 'red', at=(*q, 0), yaw=math.atan2(q[1], q[0])); turn(m, [(.026, .007), (.026, .035), (.020, .042)], 'red', (*q, 0), n=14); d = A(q[0], q[1], 0) / math.hypot(*q); pipe(m, [at(q, .34), d * .035 + A(0, 0, .52)], .012, 'red', 8)
    for a, b in zip(F, F[1:] + F[:1]): pipe(m, [at(a, .34), at(b, .34)], .011, 'red', 8)
    turn(m, [(0, .43), (.050, .435), (.054, .45), (.054, .49), (.045, .50), (.045, 1.15), (.053, 1.155), (.053, 1.19), (.030, 1.20)], 'cylb', n=32); turn(m, [(.054, .90), (.066, .905), (.066, .955), (.054, .96)], 'cylb', n=32)
    turn(m, [(.023, 1.19), (.023, 1.455)], 'steel', n=20); turn(m, [(.024, 1.225), (.044, 1.228), (.044, 1.255), (.024, 1.258)], 'steel', n=6)
    turn(m, [(.023, 1.44), (.060, 1.455), (.062, 1.485), (.050, 1.49), (.030, 1.472), (0, 1.468)], 'dark', n=28)
    turn(m, [(0, .40), (.032, .405), (.032, .62), (.018, .63), (.012, .63), (.012, .70), (0, .70)], 'white', (-.12, 0, 0), n=18); box(m, -.13, -.04, -.02, .02, .45, .48, 'red', .003); pipe(m, [(-.12, 0, .41), (-.10, 0, .38), (-.02, 0, .40), (0, 0, .44)], .006, 'dark', 8, .03)
    pipe(m, [(-.12, 0, .70), (-.17, 0, .72), (-.36, 0, .93)], .010, 'steel', 8, .03); pipe(m, [(-.31, 0, .875), (-.37, 0, .941)], .014, 'rubber', 10)


# ---------------------------------------------------------------- парашутне містечко
def harness(m, seat=True):
    """підвісна система: вершина стропів у нулі, висить униз на 2,3 м"""
    S = lambda pts, w=.022, t=.003, b=.04: pipe(m, pts, 0, 'strap', bend=b, flat_=(w, t)); ring(m, .032, .006, 'steel', (0, 0, -.04), (0, 1, 0), 20, 8); pipe(m, [(-.24, 0, -.44), (.24, 0, -.44)], .014, 'steel', 10)
    for s in (-1, 1):
        pipe(m, [(0, 0, -.07), (s * .23, 0, -.43)], .006, 'dark', 8); ring(m, .02, .005, 'steel', (s * .215, 0, -.47), (0, 1, 0), 14, 6); S([(s * .215, 0, -.49), (s * .205, .02, -1.16), (s * .19, .05, -1.46), (s * .17, .07, -2.02)]); box(m, s * .205 - .03, s * .205 + .03, .012, .030, -1.18, -1.13, 'steel', .003)
        S([(s * .19, .00, -1.36), (s * .18, -.10, -1.45), (s * .17, -.12, -2.0)]); pipe(m, [(s * .17, .07, -2.02), (s * .16, .10, -2.16), (s * .15, .03, -2.30), (s * .15, -.08, -2.22), (s * .16, -.12, -2.02)], .010, 'strap', 8, .07); box(m, s * .165 - .028, s * .165 + .028, .078, .094, -2.10, -2.06, 'steel', .003)
        box(m, *sorted((s * .03, s * .20)), .050, .056, -1.72, -1.678, 'strap', .002); box(m, *sorted((s * .03, s * .18)), .066, .072, -2.05, -1.99, 'strap', .002)
    box(m, -.04, .04, .046, .066, -1.73, -1.67, 'steel', .004); box(m, -.045, .045, .062, .082, -2.06, -1.985, 'steel', .004); box(m, -.17, .17, -.125, -.119, -2.05, -1.99, 'strap', .002); pillow(m, (0, -.20, -1.74), .21, .085, .29, 'canvask')


def trainer(m):
    """підвісний тренажер: дві А-подібні опори з квадратної труби, балка, рама по землі"""
    H, X, Y, t = 3.04, .80, .80, .04
    for x in (-X, X):
        for s in (-1, 1): pipe(m, [(x, s * Y, .02), (x, s * .045, H - .03)], 0, 'pale', flat_=(t, t)); box(m, x - .07, x + .07, s * Y - .07, s * Y + .07, 0, .010, 'pale', .002)
        box(m, x - t, x + t, -Y - .04, Y + .04, .012, .085, 'pale', .006); box(m, x - .03, x + .03, -.50, .50, 1.26, 1.32, 'pale', .006); g = .046
        for s in (-1, 1): face(m, [(x + s * g, -.14, H - .30), (x + s * g, .14, H - .30), (x + s * g, .08, H + .03), (x + s * g, -.08, H + .03)], (s, 0, 0), [Z.uv('white', .1, .1), Z.uv('white', .9, .1), Z.uv('white', .7, .9), Z.uv('white', .3, .9)])
        for y in (-.14, .14): [bolt(m, (x + s * g, y * .6, H - .22), (s, 0, 0), .011) for s in (-1, 1)]
    box(m, -X - .05, X + .05, -t, t, H - .04, H + .04, 'pale', .006)
    for s in (-1, 1): box(m, -X, X, s * Y - t, s * Y + t, .012, .085, 'pale', .006); box(m, s * X - .025, s * X + .025, -.17, .17, H - .49, H - .44, 'pale', .004); pipe(m, [(s * X, 0, H - .465), (s * (X - .42), 0, H - .03)], .020, 'pale', 10)
    turn(m, [(.05, -.052), (.05, -.040), (.02, -.039)], 'steel', (0, 0, H), n=18); ring(m, .035, .009, 'steel', (0, 0, H - .085), (1, 0, 0), 20, 8)
    for k in range(5 if not Z.LOW else 0): ring(m, .020, .005, 'steel', (0, 0, H - .135 - .032 * k), (1, 0, 0) if k % 2 else (0, 1, 0), 14, 6)
    put(m, harness, at=(0, 0, H - .255), s=.90)


def deck(m, x0, x1, h, W=.60):
    """настил із дощок на рамі з квадратної труби, чотири круглі стійки"""
    for y in (-W + .03, W - .03): box(m, x0, x1, y - .03, y + .03, h - .10, h - .035, 'blue', .005)
    for x in (x0 + .03, x1 - .03): box(m, x - .03, x + .03, -W + .06, W - .06, h - .10, h - .035, 'blue', .005)
    n = int(round((x1 - x0) / .15))
    for i in range(n): a = x0 + (x1 - x0) * i / n; box(m, a + .004, a + (x1 - x0) / n - .004, -W, W, h - .035, h, 'timber', .004); [turn(m, [(.006, 0), (.005, .002), (0, .0025)], 'steel', (a + .075 * (x1 - x0) / n / .15, y, h), n=6) for y in (-W + .03, W - .03) if not Z.LOW]


def post(m, x, y, h, reg='grey', r=.045): pipe(m, [(x, y, .0), (x, y, h)], r, reg, 18); box(m, x - .075, x + .075, y - .075, y + .075, 0, .010, reg, .002)


def steps(m):
    """сходи відпрацювання приземлення: драбина із заходу, настили 0,95 і 1,5 м, рами над верхнім настилом"""
    W = .60; X0, X1, X2 = -.55, .35, 1.25; deck(m, X0, X1, .95); deck(m, X1, X2, 1.5); e = .055
    for y in (-W + e, W - e):
        for x, h in ((X0 + e, .86), (X1 - e, .86), (X2 - e, 1.41)): post(m, x, y, h)
        post(m, X1 + e, y, 2.05); post(m, X2 + .55, y, 2.74); box(m, X1 + .06, X2 + .55, y - .03, y + .03, 2.0, 2.06, 'grey', .005); pipe(m, [(X0 + e, y, .30), (X1 - e, y, .30)], .020, 'grey', 10); pipe(m, [(X1 + e, y, .35), (X2 - e, y, 1.25)], .018, 'grey', 10); pipe(m, [(X2 - e, y, .30), (X2 + .55, y, .30)], .020, 'grey', 10)
    for x in (X0 + e, X2 - e, X2 + .55): pipe(m, [(x, -W + e, .30), (x, W - e, .30)], .020, 'grey', 10)
    box(m, X1 + e - .035, X1 + e + .035, -W, W, 2.0, 2.07, 'blue', .006); box(m, X2 + .515, X2 + .585, -W, W, 2.70, 2.77, 'grey', .006)
    for y in (-.40, .40): pipe(m, [(-1.70, y, .02), (X0 + .02, y, .90)], .032, 'blue', 12); box(m, -1.77, -1.62, y - .05, y + .05, 0, .010, 'blue', .002)
    for k in range(1, 5): q = k / 5; x, z = -1.70 + (X0 + 1.72) * q, .02 + .88 * q; box(m, x - .06, x + .06, -.40, .40, z - .010, z + .012, 'timber', .004); [pipe(m, [(x - .05, y, z - .014), (x + .05, y, z - .014)], .009, 'blue', 6) for y in (-.37, .37)]
    for k in range(3): y = -W - .30 - .105 * k; box(m, -1.75, -.65, y - .048, y + .048, .41, .45, 'timber', .006)
    for x in (-1.55, -.85): box(m, x - .02, x + .02, -W - .56, -W - .25, .375, .41, 'grey', .004); [pipe(m, [(x, y, 0), (x, y, .38)], .022, 'grey', 10) for y in (-W - .51, -W - .30)]


def rack(m):
    """стійка з шістьма ранцями, дерев'яний поміст і шина"""
    for x in (-1.45, 1.45): box(m, x - .03, x + .03, -.03, .03, .05, 2.72, 'blue', .006); box(m, x - .03, x + .03, -.40, .40, 0, .06, 'blue', .006); [pipe(m, [(x, s * .36, .05), (x, s * .02, .55)], .016, 'blue', 8) for s in (-1, 1)]
    box(m, -1.50, 1.50, -.03, .03, 2.72, 2.78, 'blue', .006); box(m, -1.45, 1.45, -.02, .02, 2.48, 2.52, 'blue', .005)
    for s in (-1, 1): pipe(m, [(s * 1.43, 0, 2.20), (s * 1.12, 0, 2.49)], .015, 'blue', 8)
    for k, x in enumerate(np.linspace(-1.10, 1.10, 6)):
        z = 1.725 if k % 2 == 0 else 1.575; reg = ('canvask', 'canvasd', 'canvask', 'canvask', 'canvasd', 'canvask')[k]; tilt = (.05, -.04, .03, -.06, .05, -.02)[k]; pillow(m, (x, 0, z), .145, .085, .235, reg, tilt=tilt); pillow(m, (x, -.085, z - .05), .10, .04, .12, reg)
        for s in (-1, 1):
            pipe(m, [(x + s * .085, 0, z + .20), (x + s * .05, 0, 2.44)], 0, 'strap', flat_=(.018, .003)); pipe(m, [(x + s * .05, 0, 2.43), (x + s * .05, -.028, 2.47), (x + s * .05, -.026, 2.528), (x + s * .05, .026, 2.528), (x + s * .05, .030, 2.50)], .004, 'steel', 6, .012)
            if not Z.LOW: pipe(m, [(x + s * .10, .07, z + .12), (x + s * .12, .115, z - .10), (x + s * .09, .12, z - .36), (x + s * .05, .09, z - .42), (x + s * .04, .06, z - .22)], .008, 'strap', 8, .06)
            box(m, x + s * .075 - .020, x + s * .075 + .020, -.004, .006, z + .30, z + .335, 'steel', .002)
    for y in (.16, .50, .84): box(m, -.58, .58, y - .03, y + .03, 0, .24, 'timber', .006)
    for i in range(8): a = -.60 + .15 * i; box(m, a + .004, a + .146, .10, .90, .24, .275, 'timber', .005)
    P = [(.165, .03), (.185, .0), (.265, .0), (.290, .025), (.300, .06), (.300, .20), (.290, .235), (.265, .26), (.185, .26), (.165, .23), (.185, .215), (.265, .20), (.270, .13), (.265, .06), (.185, .045), (.165, .03)]; turn(m, P, 'rubber', (.90, 1.40, 0), n=44, hard=40)
    for i in range(0 if Z.LOW else 36): t = 2 * PI * i / 36; c, s = math.cos(t), math.sin(t); put(m, lambda mm: box(mm, -.004, .006, -.013, .013, .05, .21, 'rubber', .002), at=(.90 + .300 * c, 1.40 + .300 * s, 0), yaw=t)


# ---------------------------------------------------------------- будівлі
def woodshed(m):
    """дров'яник 4 x 3,2 м: три глухі стіни, спереду (південь) низька, односхилий шиферний дах, поліниця вздовж задньої стіни"""
    X, Y = 2.0, 1.6; hz = lambda y: 1.95 + (y + 1.9) / 3.8 * .34
    for x in (-X, X):
        for y in (-Y, Y): box(m, x - .06, x + .06, y - .06, y + .06, 0, hz(y) - .10, 'timber', .006)
    for o, du, L, h in (((-X, -Y - .02, .03), (1, 0, 0), 2 * X, 1.0), ((X, Y + .02, .03), (-1, 0, 0), 2 * X, 1.87), ((X + .02, -Y, .03), (0, 1, 0), 2 * Y, 1.87), ((-X - .02, Y, .03), (0, -1, 0), 2 * Y, 1.87)):      # дошки з двох боків, торці
        o, du = A(*o), A(*du); n = np.cross(du, (0, 0, 1)); k = int(round(L / .1176)); w = L / k; rg = np.random.default_rng(int(abs(o[0] * 10 + h * 100)))
        for i in range(1 if Z.LOW else k):
            a, b = (0, L) if Z.LOW else (i * w + .003, (i + 1) * w - .003); top = h - (0 if Z.LOW else rg.uniform(0, .035)); d = 0 if Z.LOW else rg.uniform(-.004, .004); j = int(rg.integers(0, 33)); U = lambda q: (q / 4.0) if Z.LOW else (j + .06 + .88 * (q - a) / (b - a)) / 34
            for s in (1, -1): P = [o + du * q + n * (s * .011 + d) + A(0, 0, z) for q, z in ((a, 0), (b, 0), (b, top), (a, top))]; face(m, P, n * s, [Z.uv('boards', U(q), v) for q, v in ((a, 0), (b, 0), (b, top / 1.9), (a, top / 1.9))])
            P = [o + du * q + n * (e * .011 + d) + A(0, 0, top) for q, e in ((a, 1), (b, 1), (b, -1), (a, -1))]; face(m, P, (0, 0, 1), [Z.uv('timber', *u) for u in ((0, 0), (.03, 0), (.03, .2), (0, .2))])
            if not Z.LOW:
                for q, s in ((a, -1), (b, 1)): P = [o + du * q + n * (e * .011 + d) + A(0, 0, z) for e, z in ((-1, 0), (1, 0), (1, top), (-1, top))]; face(m, P, du * s, [Z.uv('panel', *u) for u in ((0, 0), (.1, 0), (.1, 1), (0, 1))])
        for z in (.22, h - .18): c = o + du * L / 2 - n * .035; e = np.abs(du) * L / 2 + np.abs(n) * .022; box(m, c[0] - e[0], c[0] + e[0], c[1] - e[1], c[1] + e[1], z - .04, z + .04, 'timber', .005)
    for y in (-Y, Y): box(m, -2.25, 2.25, y - .05, y + .05, hz(y) - .135, hz(y) - .035, 'timber', .006)        # прогони й крокви
    for x in np.linspace(-2.15, 2.15, 3 if Z.LOW else 6): g = made(lambda mm: box(mm, -.03, .03, -1.88, 1.88, -.04, .04, 'timber', .005)); m.tris += moved(g, x, 0, (hz(0) - .005) - .02, pitch=math.atan(.34 / 3.8)).tris
    n = 2 if Z.LOW else 180; xs = np.linspace(-2.3, 2.3, n); wv = lambda x: 0 if Z.LOW else .022 * math.sin((x + 2.3) / 4.6 * 36 * 2 * PI); sl = .34 / 3.8
    def N(x, s): k = 0 if Z.LOW else .022 * math.cos((x + 2.3) / 4.6 * 36 * 2 * PI) * 36 * 2 * PI / 4.6; q = A(-k, -sl, 1) * s; return q / np.linalg.norm(q)
    for y0, y1, dz in ((-1.9, .02, 0), (-.06, 1.9, .006)):                                    # два ряди листів, верхній на нижньому
        for a, b in zip(xs, xs[1:]):
            for s in (1, -1):
                P = [A(x, y, hz(y) + .055 + dz + wv(x) + s * .003) for x, y in ((a, y0), (b, y0), (b, y1), (a, y1))]; U = [Z.uv('slate', (x + 2.3) / 2.3 - math.floor((a + b + 4.6) / 4.6), .02 + .96 * (y - y0) / (y1 - y0)) for x, y in ((a, y0), (b, y0), (b, y1), (a, y1))]
                for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [P[i] for i in t], [N((a, b, b, a)[i], s) for i in t], [U[i] for i in t])
            if not Z.LOW: P = [A(x, y0, hz(y0) + .055 + dz + wv(x) + e) for x, e in ((a, -.003), (b, -.003), (b, .003), (a, .003))]; face(m, P, (0, -1, 0), [Z.uv('conc', .5, .5)] * 4)
    rg = np.random.default_rng(77); z = .07                                                    # поліниця: поліна торцями на південь
    for x in (-1.75, 0, 1.75): w = .15 if x else .9; box(m, x - w, x + w, 1.02, 1.08, 0, .06, 'timber', .005)
    if Z.LOW: solid(m, -1.8, 1.8, .95, 1.46, .05, 1.15, 'bark', (.5, .5)); return
    for r in range(9):
        x = -1.82 + .03 * (r % 2) + .10 * max(r - 5, 0)
        while x < 1.72 - .10 * max(r - 5, 0):
            q = rg.uniform(.052, .078); x += q; zz = .062 + .070 + .122 * r + rg.uniform(-.006, .006); y0 = .98 + rg.uniform(-.035, .035); t0 = rg.uniform(0, 6); c = [1 + .10 * math.sin(2 * t + t0) + .05 * math.sin(3 * t) for t in np.linspace(0, 2 * PI, 10, endpoint=False)]; c.append(c[0]); an = np.linspace(0, 2 * PI, 11)
            E = [A(x + q * k * math.cos(t), y0, zz + q * k * math.sin(t)) for k, t in zip(c, an)]; NN = [A(math.cos(t), 0, math.sin(t)) for t in an]; face(m, E[:-1], (0, -1, 0), [Z.uv('logs', .5 + .49 * math.cos(t + t0), .5 + .49 * math.sin(t + t0)) for t in an[:-1]])
            for i in range(10):
                P = [E[i], E[i + 1], E[i + 1] + A(0, .46, 0), E[i] + A(0, .46, 0)]; U = [Z.uv('bark', *u) for u in ((i / 10, 0), ((i + 1) / 10, 0), ((i + 1) / 10, 1), (i / 10, 1))]
                for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [P[j] for j in t], [NN[i + (j in (1, 2))] for j in t], [U[j] for j in t])
            x += q * 1.02


def cabin(m):
    """будка 3 x 4,2 м із сайдинга: двері на захід, вікно з ґратами на північ, двосхилий дах із металочерепиці"""
    X, Y, H, R = 1.5, 2.1, 2.80, 3.17; off = .10; solid(m, -X + .05, X - .05, -Y + .05, Y - .05, -.10, off, 'conc', (1.6, 1.6)); T = (4.2, 2.8); D = (1.55, 2.40, off, 2.12); W = (.95, 2.05, 1.05, 1.95)
    gable = lambda u: H + (R - H) * (1 - abs(u - X) / X)
    for o, du, L, holes, top in (((-X, Y, off), (0, -1, 0), 2 * Y, [(D[0], D[1], 0, D[3] - off)], None), ((X, -Y, off), (0, 1, 0), 2 * Y, (), None), ((-X, -Y, off), (1, 0, 0), 2 * X, (), 1), ((X, Y, off), (-1, 0, 0), 2 * X, [(W[0], W[1], W[2] - off, W[3] - off)], 1)): wall(m, o, du, L, H - off, 'siding', T, holes)
    for s in (-1, 1): face(m, [(-X * -s, s * Y, H), (X * -s, s * Y, H), (0, s * Y, R)], (0, s, 0), [Z.uv('siding', u, v) for u, v in ((0, .03), (.71, .03), (.357, .165))])
    for x in (-X, X):
        for y in (-Y, Y): sx, sy = np.sign(x), np.sign(y); box(m, x - sx * .07, x + sx * .012, y + sy * .002, y + sy * .012, off, H, 'trim', .002); box(m, x + sx * .002, x + sx * .012, y - sy * .07, y + sy * .012, off, H, 'trim', .002)
    for s in (-1, 1): box(m, -X - .01, X + .01, s * Y, s * (Y + .022), off - .03, off + .02, 'steel', .002); box(m, s * X, s * (X + .022), -Y - .01, Y + .01, off - .03, off + .02, 'steel', .002)
    # двері
    y1, y0 = Y - D[0], Y - D[1]; xd = -X + .06; face(m, [(xd, y1, off), (xd, y0, off), (xd, y0, D[3]), (xd, y1, D[3])], (-1, 0, 0), [Z.uv('door', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    for a, b, c, d in ((y0 - .06, y0 + .005, off, D[3] + .06), (y1 - .005, y1 + .06, off, D[3] + .06), (y0, y1, D[3] - .005, D[3] + .06)): box(m, -X - .016, -X + .07, a, b, c, d, 'trim', .003)
    pipe(m, [(xd, y0 + .08, 1.08), (xd - .05, y0 + .08, 1.08), (xd - .05, y0 + .19, 1.08)], .009, 'steel', 8, .015); box(m, xd - .008, xd, y0 + .055, y0 + .105, 1.0, 1.17, 'steel', .002); box(m, -X - .42, -X - .03, y0 - .08, y1 + .08, 0, off - .02, 'conc', .006)
    # вікно з ґратами
    x0, x1 = X - W[1], X - W[0]; yw = Y - .05; face(m, [(x1, yw, W[2]), (x0, yw, W[2]), (x0, yw, W[3]), (x1, yw, W[3])], (0, 1, 0), [Z.uv('window', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]); xm = (x0 + x1) / 2
    for a, b, c, d in ((x0 - .055, x0 + .03, W[2] - .055, W[3] + .055), (x1 - .03, x1 + .055, W[2] - .055, W[3] + .055), (x0, x1, W[2] - .055, W[2] + .03), (x0, x1, W[3] - .03, W[3] + .055), (xm - .025, xm + .025, W[2], W[3])): box(m, a, b, Y - .055, Y + .016, c, d, 'white', .003)
    box(m, x0 - .07, x1 + .07, Y, Y + .09, W[2] - .075, W[2] - .055, 'white', .003); yb = Y + .05
    if not Z.LOW:
        for x in np.linspace(x0 - .03, x1 + .03, 9): pipe(m, [(x, yb, W[2] - .03), (x, yb, W[3] + .03)], .006, 'trim', 6)
        for z in np.linspace(W[2] - .03, W[3] + .03, 5): pipe(m, [(x0 - .04, yb, z), (x1 + .04, yb, z)], .006, 'trim', 6)
        for x in (x0 - .03, x1 + .03):
            for z in (W[2] + .1, W[3] - .1): pipe(m, [(x, Y, z), (x, yb, z)], .007, 'trim', 6)
    # дах: хвиля металочерепиці, підшивка, вітрові планки, гребінь
    e, Yr = 1.65, 2.25; sl = (R - H) / X; z = lambda x: R + .045 - abs(x) * sl; n = 2 if Z.LOW else 13 * 10 * 2 + 1; ys = np.linspace(-Yr, Yr, n); P_ = lambda y: 0 if Z.LOW else .014 * math.sin((y + Yr) / 4.5 * 24 * 2 * PI); Q_ = lambda y: 0 if Z.LOW else .014 * 24 * 2 * PI / 4.5 * math.cos((y + Yr) / 4.5 * 24 * 2 * PI)
    sN = lambda s, y, o=1: A(s * sl, -Q_(y), 1) * o / np.linalg.norm((sl, Q_(y), 1)); rows = [0, e] if Z.LOW else [0, .34, .68, 1.02, 1.36, e]
    for s in (-1, 1):
        for i, (r0, r1) in enumerate(zip(rows, rows[1:])):
            for a, b in zip(ys, ys[1:]):
                k = math.floor((a + b + 2 * Yr) / 2 / 2.25); G = [(r0, a), (r0, b), (r1, b), (r1, a)]; PP = [A(s * r, y, z(r) + P_(y) + (.016 if r == r1 and not Z.LOW else 0)) for r, y in G]; UU = [Z.uv('roof', ((y + Yr) / 2.25 - k), 1 - r / 2.4) for r, y in G]
                for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [PP[j] for j in t], [sN(s, G[j][1]) for j in t], [UU[j] for j in t])
                if not Z.LOW: F = [A(s * r1, y, z(r1) + P_(y) + q) for y, q in ((a, 0), (b, 0), (b, .016), (a, .016))]; face(m, F, (s, 0, 0), [Z.uv('trim', .5, .3)] * 4)
        face(m, [(0, -Yr, z(0) - .035), (0, Yr, z(0) - .035), (s * e, Yr, z(e) - .035), (s * e, -Yr, z(e) - .035)], (-s * sl, 0, -1), [Z.uv('white', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
        for q in (-1, 1): g = made(lambda mm: box(mm, 0, math.hypot(e, sl * e) + .01, -.012, .012, -.07, .055, 'trim', .003)); g = moved(g, 0, q * Yr, 0, roll=math.atan(sl)); g.tris = [tuple((A(s * p[0], p[1], p[2] + z(0)), A(s * nn[0], nn[1], nn[2]), u) for p, nn, u in (t if s > 0 else t[::-1])) for t in g.tris]; m.tris += g.tris
        box(m, s * (e - .012), s * (e + .012), -Yr, Yr, z(e) - .07, z(e) + .004, 'trim', .003); gx = s * (e + .065)                           # лобова дошка й ринва
        ar = [(gx + .055 * math.cos(t), z(e) - .03 + .055 * math.sin(t)) for t in np.linspace(PI, 2 * PI, 4 if Z.LOW else 9)]
        for (a, b), (c, d) in zip(ar, ar[1:]): nn = A((a + c) / 2 - gx, 0, (b + d) / 2 - z(e) + .03); nn /= np.linalg.norm(nn); sheet(m, [A(a, -Yr, b), A(a, Yr, b), A(c, Yr, d), A(c, -Yr, d)], nn, 'trim', .003)
        pipe(m, [(gx, -Yr + .12, z(e) - .08), (gx, -Yr + .12, z(e) - .16), (s * (X + .05), -Y + .12, z(e) - .34), (s * (X + .05), -Y + .12, .25), (s * (X + .16), -Y + .12, .16)], .036, 'red', 12, .05)
        for zz in (.8, 1.9): turn(m, [(.037, zz - .012), (.042, zz - .010), (.042, zz + .010), (.037, zz + .012)], 'steel', (s * (X + .05), -Y + .12, 0), n=14)
    for s in (-1, 1): sheet(m, [A(0, -Yr - .01, z(0) + .050), A(s * .13, -Yr - .01, z(.13) + .026), A(s * .13, Yr + .01, z(.13) + .026), A(0, Yr + .01, z(0) + .050)], A(s * .35, 0, 1) / math.hypot(.35, 1), 'trim', .003)
    pipe(m, [(.75, -1.1, z(.75) - .05), (.75, -1.1, z(.75) + .42)], .055, 'steel', 14); turn(m, [(.055, 0), (.10, .02), (.02, .09), (0, .092)], 'steel', (.75, -1.1, z(.75) + .46), n=16); turn(m, [(.12, -.02), (.06, .05)], 'trim', (.75, -1.1, z(.75) + .03), n=16); [pipe(m, [(.75 + .050 * math.cos(t), -1.1 + .050 * math.sin(t), z(.75) + .36), (.75 + .050 * math.cos(t), -1.1 + .050 * math.sin(t), z(.75) + .48)], .005, 'steel', 6) for t in (.5, 2.6, 4.7)]


if __name__ == '__main__':
    textures(); L = lambda a, b: ((False, 0, a), (True, a, b))
    G = 'ground_equipment/'; P = 'parachute_training/'
    for path, fn, a, b in ((G + 'gas_charging_cart', cart, 90, 700), (G + 'gas_cylinder_cradle', cradle, 70, 500), (G + 'steel_drum_lying', drum_lying, 90, 700), (G + 'step_box_yellow', step, 70, 500), (G + 'storage_cabinet_red', cabinet, 100, 800), (G + 'tail_jack', tail_jack, 70, 500), (G + 'wing_jack', wing_jack, 80, 600),
                           (P + 'harness_trainer', trainer, 150, 1200), (P + 'landing_practice_steps', steps, 180, 1200), (P + 'harness_rack', rack, 130, 1000), ('buildings/woodshed_open', woodshed, 180, 1800), ('buildings/cabin_siding', cabin, 250, 2500)):
        K.export(path, fn, L(a, b))
