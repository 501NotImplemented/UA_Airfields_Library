"""Бортовий автопоїзд на ЗІЛ-130В1 (vehicles/zil130_semitrailer_blue) і знятий із шасі кунг зі скошеним дахом (vehicles/kung_box_khaki).

Форма й кольори - за кадрами відео з в'їзду на аеродром Цунів (2026-12-05_03-13-37, 03-16-45, 03-17-57): вицвілі блакитні борти,
двовісний візок напівпричепа, опора з щитком; у кунга вузьке віконце в торцевих дверях і по одному довгастому вікну у скосі даху.
Тягач - з make_appa4.py (кабіна за кресленням, база 3,3 м). Припущення: креслень напівпричепа й кунга немає, розміри зняті
з кадрів за висотою кабіни (похибка до 10 %); лівий борт, передній торець кунга й рама не видні. Написів і номерів немає:
табличка на дверях кабіни нечитабельна, тому порожня. Осі: x праворуч, y вперед, z вгору; двері кунга на південь (-y).
Запуск: python make_semitrailer.py [тека виводу]"""
import math
import os
import tempfile

import numpy as np
from PIL import Image

import make_appa4 as A
import make_skp11 as Z
from airframe import Skin, sdf, soft
from asset_kit import Kit, Mesh, face, moved, sheet, turn
from library_paths import SRC, texture_path
from make_stand_equipment import box, pipe

REG = {**A.KEEP, 'board': (0, 0, 2048, 210), 'boardin': (0, 214, 2048, 182), 'plate': (0, 404, 250, 300), 'deck': (1288, 660, 760, 360), 'gate': (0, 710, 250, 64), 'shield': (0, 780, 250, 240),
       'kside': (0, 1028, 1160, 500), 'kdoor': (1164, 1028, 640, 500), 'kfront': (1164, 1532, 640, 500), 'kroof': (0, 1532, 1160, 420), 'kslope': (0, 1956, 1160, 88),
       'blue': (1808, 1028, 236, 40), 'khaki': (1808, 1072, 236, 40), 'kglass': (1808, 1116, 236, 90)}
K = Kit('zil130_semitrailer', REG, 2048, 2048, ('blue', 'khaki'), 11)
BLUE, KHAKI, CAB = (146, 172, 182), (124, 121, 86), (112, 111, 80)
AXR = A.AXR
L, X, ZD, HB = 5.5, 1.2, 1.42, .62                                                            # платформа: довжина, півширина, настил, висота бортів
Y1 = AXR + 1.25; Y0 = Y1 - L; AX = (Y0 + .95, Y0 + 1.97); DY = -(Y0 + A.AXF + 1.07) / 2
KL, KX, KZ, KC, KH, KI = 4.1, 1.15, .10, 1.80, 2.05, .24                                      # кунг: довжина, півширина, низ, початок скосу, верх, ширина скосу


# ---------------------------------------------------------------- текстура
def panel(k, w_m, h_m, c, rust=1.9, z0=0., **kw):
    K.paint(k, c, rust, .06, 55, 0, kw.get('streak', .35)); S = Skin(K, k); w, h = REG[k][2:]
    return (S, *np.meshgrid((np.arange(w) + .5) / w * w_m, z0 + h_m - (np.arange(h) + .5) / h * h_m))


def skin_boards():
    for k, c in (('board', BLUE), ('boardin', (126, 146, 152))):
        S, u, v = panel(k, L, HB, c, 1.75); fade = np.clip(.5 + K.n(k, 60, 140) * .5, 0, 1); S.area(fade * .45, (196, 204, 202))                   # вицвіла фарба плямами
        for q in (HB / 3, 2 * HB / 3): S.line(v - q, .006, .4, 2)                             # три дошки
        for q in np.arange(1, 4) * L / 4: S.line(u - q, .008, .6, 2.5)
        S.rel[:] += K.n(k, 1., 40) * .25; S.dirt(np.clip((.16 - v) * 2.2 + K.n(k, 20, 8) * .06, 0, .4), (112, 104, 88))
    S, u, v = panel('gate', 2 * X, HB, BLUE, 1.75)
    for q in (HB / 3, 2 * HB / 3): S.line(v - q, .008, .4, 2)
    K.wood('deck', (120, 108, 88), 12, 'x'); K.blend('deck', np.clip(K.n('deck', 30) * .25 + .15, 0, .5), (92, 84, 70))
    S, u, v = panel('shield', .7, .95, (148, 156, 138), 1.8)
    for q in (.12, .83): S.line(v - q, .008, .4, 2)
    S.dirt(np.clip((.4 - v) * .8, 0, .4))


def skin_kung():
    h = KC - KZ
    for k, w in (('kside', KL), ('kdoor', 2 * KX), ('kfront', 2 * KX)):
        S, u, v = panel(k, w, h, KHAKI, 2.25, KZ, streak=.30)
        for q in (np.arange(1, 4) * KL / 4 if k == 'kside' else (.10, w - .10)): S.line(u - q, .005, .28, 1.4); S.rivets(u - q - .03, v, .10, .006, .2); S.rivets(u - q + .03, v, .10, .006, .2)
        for q in (KZ + .06, KC - .05): S.rivets(v - q, u, .10, .006, .2)
        if k == 'kside':                                                                      # технічні лючки й решітка внизу борту
            for a, b, c, d in ((.35, .85, .42, .72), (3.0, 3.35, .38, .60)): S.line(np.abs(sdf([(a, c), (b, c), (b, d), (a, d)], u, v, .02)), .006, .55, 2)
            for i in range(5): S.line(np.where((u > 3.03) & (u < 3.32), v - .42 - i * .035, 9), .006, .6, 2)
        if k == 'kdoor':
            q = sdf([(.50, KZ + .08), (1.62, KZ + .08), (1.62, KC - .04), (.50, KC - .04)], u, v, .05); S.line(q, .012, .75, 3); S.rel[:] += soft(-q, .02) * 1.2
            S.area(soft(.016 - np.abs(q - .02), .006), (52, 50, 42), 30)
        f = np.clip(.5 + K.n(k, 70, 90) * .5, 0, 1); S.area(f * .28, (164, 156, 112))          # вигоріле
        S.dirt(np.clip((KZ + .45 - v) * .9 + K.n(k, 40, 10) * .07, 0, .5), (104, 94, 72)); chip = np.clip((K.n(k, 3) * .6 + K.n(k, 14) * .6 - 2.15) * 3, 0, 1); S.area(chip, (74, 50, 34), 25); S.rel[:] -= chip * .8
    S, u, v = panel('kslope', KL, .35, KHAKI, 1.7); S.area(np.full(u.shape, .18), (166, 160, 122)); S.rivets(v - .03, u, .10, .006, .2); S.rivets(v - .32, u, .10, .006, .2)
    S, u, v = panel('kroof', KL, 2 * (KX - KI), (126, 123, 94), 1.35)
    for q in np.arange(1, 4) * KL / 4: S.line(u - q, .006, .3, 1.5)
    S.dirt(np.clip(K.n('kroof', 34) * .2 + .18, 0, .5), (92, 88, 64))
    K.fill('kglass', (112, 130, 142), 225); K.blend('kglass', np.clip(K.n('kglass', 14) * .3 + .2, 0, .5), (150, 148, 130))


def textures():
    Z.PAL['tmp'] = {k: CAB for k in ('cab', 'ends', 'roof', 'b')} | {'rim': (132, 130, 112)}; real, reg = Z.texture_path, (Z.REG, Z.W, Z.H); tmp = os.path.join(tempfile.gettempdir(), 'semitrailer_cab.png')
    Z.texture_path, (Z.REG, Z.W, Z.H) = (lambda n: tmp), A.BASE
    try: Z.textures('tmp')
    finally: Z.texture_path, (Z.REG, Z.W, Z.H) = real, reg
    src = np.asarray(Image.open(tmp).convert('RGBA')).astype(float); os.remove(tmp)
    for k in A.KEEP: x, y, w, h = REG[k]; K.cut(K.rgb, k)[:] = src[y:y + h, x:x + w, :3]; K.cut(K.alpha, k)[:] = src[y:y + h, x:x + w, 3]
    for k in ('cab', 'cabtop', 'cabfront'): K.blend(k, np.clip(.25 + K.n(k, 60) * .3, 0, .55), (158, 152, 112))                                     # капот і дах вигоріли
    for k in ('tread', 'tside'): K.blend(k, np.clip(.30 + K.n(k, 12) * .12, 0, .6), (104, 98, 86))                                                # пил на шинах
    skin_boards(); skin_kung(); K.paint('plate', (66, 68, 64), 1.6, .25, 50, 40)
    K.paint('blue', BLUE, 1.6, .12, 55, 0, .2); K.paint('khaki', (112, 110, 78), 1.5, .12, 50, 0, .3)
    K.save(1, alpha=True); p = texture_path('zil130_semitrailer_NML.png'); a = np.asarray(Image.open(p)).copy(); n = np.asarray(Image.open(os.path.join(SRC, '..', 'textures', 'skp11_NML.png')).convert('RGBA'))
    for k in A.KEEP: x, y, w, h = REG[k]; a[y:y + h, x:x + w] = n[y:y + h, x:x + w]             # рельєф кабіни й шин спільний зі СКП-11
    Image.fromarray(a, 'RGBA').resize((1024, 1024), Image.BOX).save(p, optimize=True)


# ---------------------------------------------------------------- напівпричіп
def quad(m, P, n, k, flip=False, r=(0, 0, 1, 1)):
    U = [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])]
    face(m, P, n, [Z.uv(k, 1 - u if flip else u, v) for u, v in U])


def trailer(m):
    lo = Z.LOW; z0, z1 = ZD, ZD + HB; t = .035
    quad(m, [(-X, Y1, z0), (-X, Y0, z0), (X, Y0, z0), (X, Y1, z0)], (0, 0, 1), 'deck'); quad(m, [(-X, Y1, z0 - .05), (-X, Y0, z0 - .05), (X, Y0, z0 - .05), (X, Y1, z0 - .05)], (0, 0, -1), 'deck')
    for s in (-1, 1):                                                                         # бічні борти: дошки, стояки, засуви
        quad(m, [(s * X, Y0, z0 - .06), (s * X, Y1, z0 - .06), (s * X, Y1, z1), (s * X, Y0, z1)], (s, 0, 0), 'board', s < 0); i = s * (X - t)
        quad(m, [(i, Y0, z0), (i, Y1, z0), (i, Y1, z1), (i, Y0, z1)], (-s, 0, 0), 'boardin', s > 0); box(m, i, s * X, Y0, Y1, z1 - .004, z1 + .012, 'blue', .004)
        box(m, s * X, s * (X + .022), Y0, Y1, z0 - .10, z0 - .05, 'chassis', .004)
        for j in range(5):
            y = Y0 + .03 + (L - .06) * j / 4; box(m, s * X, s * (X + .028), y - .03, y + .03, z0 - .10, z1 + .02, 'blue', .005)
            if lo or j == 4: continue
            for q in (.30, 1.07): box(m, s * X, s * (X + .016), y + q - .022, y + q + .022, z0 - .08, z1 - .06, 'blue', .003); pipe(m, [(s * (X + .022), y + q - .05, z0 - .05), (s * (X + .022), y + q + .05, z0 - .05)], .012, 'steel', 6)
            pipe(m, [(s * (X + .03), y + .06, z1 - .10), (s * (X + .045), y + .10, z1 - .12), (s * (X + .045), y + .10, z1 - .24)], .010, 'steel', 6)       # ручка засува
        box(m, s * .43 - .05, s * .43 + .05, Y0 + .1, Y1 - .15, z0 - .25, z0 - .05, 'chassis', .01)
    for y, e, k in ((Y0, -1, 'gate'), (Y1, 1, 'gate')):
        quad(m, [(-e * -X, y, z0 - .06), (e * -X, y, z0 - .06), (e * -X, y, z1), (-e * -X, y, z1)], (0, e, 0), k); yi = y - e * t; quad(m, [(e * -X, yi, z0), (e * X, yi, z0), (e * X, yi, z1), (e * -X, yi, z1)], (0, -e, 0), k); box(m, -X, X, min(y, yi), max(y, yi), z1 - .004, z1 + .012, 'blue', .004)
        for x in (-.75, 0, .75): box(m, x - .03, x + .03, *sorted((y, y + e * .022)), z0 - .10, z1 - .02, 'blue', .004)
    for y in np.linspace(Y0 + .15, Y1 - .1, 4 if lo else 11): box(m, -X + .02, X - .02, y - .03, y + .03, z0 - .13, z0 - .05, 'chassis', .005)                 # поперечки
    for y in AX:                                                                              # двовісний візок
        for s in (-1, 1): Z.wheel(m, s * .895, y, True, 6 if lo else 24)
        Z.tube(m, (-.85, y, Z.WR), (.85, y, Z.WR), .065, 'chassis', 10)
        for s in (-1, 1):
            for k in range(1 if lo else 4): Z.boxr(m, s * .43 - .04, s * .43 + .04, y - .50 + k * .08, y + .50 - k * .08, Z.WR + .30 - k * .03, Z.WR + .325 - k * .03, 'chassis', .004)
            box(m, s * .43 - .05, s * .43 + .05, y - .10, y + .10, Z.WR + .05, z0 - .22, 'chassis', .01)
    Z.tube(m, (0, AXR, 1.17), (0, AXR, z0 - .05), .20, 'chassis', 16); box(m, -.55, .55, AXR - .4, AXR + .4, z0 - .22, z0 - .12, 'chassis', .01)
    yl = AXR - 1.45                                                                           # опори й щиток між ними
    for s in (-1, 1):
        box(m, s * .88 - .05, s * .88 + .05, yl - .05, yl + .05, .30, z0 - .05, 'chassis', .008); box(m, s * .88 - .13, s * .88 + .13, yl - .13, yl + .13, .27, .30, 'chassis', .006); pipe(m, [(s * .88, yl + .04, .75), (s * .45, yl + .55, z0 - .15)], .022, 'chassis', 6)
        quad(m, [(s * 1.04, yl - .28, .38), (s * 1.04, yl + .42, .38), (s * 1.04, yl + .42, 1.33), (s * 1.04, yl - .28, 1.33)], (s, 0, 0), 'shield'); quad(m, [(s * 1.02, yl - .28, .38), (s * 1.02, yl + .42, .38), (s * 1.02, yl + .42, 1.33), (s * 1.02, yl - .28, 1.33)], (-s, 0, 0), 'plate')
        for y in (yl - .22, yl + .34): box(m, s * .98, s * 1.02, y - .02, y + .02, .60, z0 - .05, 'chassis', .004)
    spare = Mesh(); Z.wheel(spare, .0001, 0, False, 6 if lo else 24); m.tris += laid(spare, (.10, yl - 1.28, 1.02)).tris                  # запаска під рамою
    for y in (yl - 1.55, yl - 1.0): pipe(m, [(-.45, y, z0 - .2), (-.45, y, .86), (.62, y, .86), (.62, y, z0 - .2)], .016, 'chassis', 6, bend=.05)
    box(m, -1.1, 1.1, Y0 - .02, Y0 + .04, .78, .90, 'chassis', .01)
    for s in (-1, 1):
        box(m, s * .80 - .04, s * .80 + .04, Y0 - .01, Y0 + .04, .85, z0 - .05, 'chassis', .006); box(m, s * .92 - .12, s * .92 + .12, Y0 - .05, Y0 - .02, 1.02, 1.13, 'black', .008)
        for d, c in ((-.06, 'red'), (.06, 'amber')): turn(m, [(.045, 0), (.045, .01), (.03, .02), (0, .022)], c, (s * (.92 + d * 1), Y0 - .05, 1.075), (0, -1, 0), 14)
        box(m, s * .92 - .03, s * .92 + .03, Y0 - .03, Y0 + .02, 1.1, z0 - .05, 'chassis', .004)
        sheet(m, [(s * .895 + .27, Y0 + .33, .36), (s * .895 - .27, Y0 + .33, .36), (s * .895 - .27, Y0 + .30, z0 - .12), (s * .895 + .27, Y0 + .30, z0 - .12)], (0, -1, 0), 'rubber', .008)                         # бризковики
    if lo: return
    for i, c in enumerate(('black', 'red', 'steel')): pipe(m, [(-.25 + i * .25, 5.00, 1.38), (-.25 + i * .25, 4.72, 1.12), (-.25 + i * .25, Y1 - .05, 1.28)], .014, c, 8, bend=.10)                                     # шланги гальм


def laid(src, at):
    """колесо плазом: вісь x стає вертикаллю"""
    out = Mesh(); f = lambda p: np.array([-(p[2] - Z.WR), p[1], p[0]]); g = lambda n: np.array([-n[2], n[1], n[0]]); out.tris = [tuple((f(np.asarray(p)) + at, g(np.asarray(n)), u) for p, n, u in t) for t in src.tris]; return out


def truck(m, g):
    m.glass = Mesh(); A.tractor(m)
    m.tris = [t for t in m.tris if min(p[2] for p, _, _ in t) < 2.28 or max(math.hypot(p[0], p[1] - 5.35) for p, _, _ in t) > .12]          # без маячка АППА-4
    trailer(m); g.tris += m.glass.tris
    yd = A.AXF - 1.02; s = 1; box(m, 1.034, 1.044, yd - .23, yd + .23, 1.30, 1.46, 'white', .003)                                                  # біла табличка на правих дверях


# ---------------------------------------------------------------- кунг
def kung(m):
    lo = Z.LOW; y0, y1 = -KL / 2, KL / 2; xi, yi = KX - KI, KL / 2 - KI
    for s in (-1, 1): quad(m, [(s * KX, y0, KZ), (s * KX, y1, KZ), (s * KX, y1, KC), (s * KX, y0, KC)], (s, 0, 0), 'kside', s < 0)
    for e, k in ((-1, 'kdoor'), (1, 'kfront')): quad(m, [(e * KX, e * y1, KZ), (-e * KX, e * y1, KZ), (-e * KX, e * y1, KC), (e * KX, e * y1, KC)], (0, e, 0), k) if e > 0 else quad(m, [(-KX, y0, KZ), (KX, y0, KZ), (KX, y0, KC), (-KX, y0, KC)], (0, -1, 0), k)
    h = KH - .03 - KC; i = KI / KL
    for s in (-1, 1):                                                                         # скоси: борти й торці
        n = np.array([s * h, 0, KI]); face(m, [(s * KX, y0, KC), (s * KX, y1, KC), (s * xi, yi, KC + h), (s * xi, -yi, KC + h)], n / np.linalg.norm(n), [Z.uv('kslope', *q) for q in ((0, 0), (1, 0), (1 - i, 1), (i, 1))])
        n = np.array([0, s * h, KI]); w = 2 * KX / KL; face(m, [(-KX, s * y1, KC), (KX, s * y1, KC), (xi, s * yi, KC + h), (-xi, s * yi, KC + h)], n / np.linalg.norm(n), [Z.uv('kslope', *q) for q in ((0, 0), (w, 0), (w - i, 1), (i, 1))])
        n = np.array([s * .035, 0, 1]); face(m, [(s * xi, -yi, KC + h), (s * xi, yi, KC + h), (0, yi, KH), (0, -yi, KH)], n, [Z.uv('kroof', *q) for q in ((0, (1 + s) / 2), (1, (1 + s) / 2), (1, .5), (0, .5))])       # дах з легким гребенем
        face(m, [(xi, s * yi, KC + h), (-xi, s * yi, KC + h), (0, s * yi, KH)], (0, s, 0), [Z.uv('kslope', *q) for q in ((0, .9), (.5, .9), (.25, 1))])
    face(m, [(-KX, y0, KZ), (KX, y0, KZ), (KX, y1, KZ), (-KX, y1, KZ)], (0, 0, -1), [Z.uv('chassis', .5, .5)] * 4)
    for s in (-1, 1): box(m, s * .55 - .06, s * .55 + .06, y0 + .06, y1 - .06, 0, KZ, 'chassis', .01)                                                   # полози
    for y in (y0 + .12, -1.0, 0, 1.0, y1 - .12): box(m, -KX + .01, KX - .01, y - .04, y + .04, KZ - .06, KZ + .01, 'chassis', .006)
    for s in (-1, 1):                                                                         # кутники, нижній і верхній пояс, водостік
        for y in (y0, y1): box(m, s * KX - .022, s * KX + .010, *((y - .010, y + .022) if y < 0 else (y - .022, y + .010)), KZ, KC, 'khaki', .005)
        box(m, *sorted((s * (KX - .005), s * (KX + .016))), y0, y1, KZ, KZ + .05, 'khaki', .004); box(m, *sorted((s * (KX - .005), s * (KX + .024))), y0, y1, KC - .02, KC + .008, 'khaki', .004)
        box(m, -KX, KX, *sorted((s * (y1 - .005), s * (y1 + .016))), KZ, KZ + .05, 'khaki', .004); box(m, -KX, KX, *sorted((s * (y1 - .005), s * (y1 + .024))), KC - .02, KC + .008, 'khaki', .004)
        a, b = (.26, 1.28); c = np.array([s * KX, 0, KC]); d = np.array([-s * KI, 0, h]); n = np.array([s * h, 0, KI]); n /= np.linalg.norm(n)           # довгасте вікно у скосі
        ring = [(q, .5 + r) for q, r in ((a + .10, -.30), (b - .10, -.30), (b, -.12), (b, .12), (b - .10, .30), (a + .10, .30), (a, .12), (a, -.12))]; P = [c + d * v + (0, u, 0) for u, v in ring]
        face(m, [p + n * .006 for p in P], n, [Z.uv('kglass', (u - a) / (b - a), v) for u, v in ring]); pipe(m, [p + n * .008 for p in P + P[:1]], .016, 'khaki', 6, bend=.03)
    y = y0; D = -KX                                                                          # двері: рама, завіси, ручка, віконце, табличка, дужки, підніжка
    for a, b, c, d in ((.46, .50, KZ + .06, KC - .02), (1.62, 1.66, KZ + .06, KC - .02), (.46, 1.66, KC - .05, KC - .01)): box(m, D + a, D + b, y - .018, y + .002, c, d, 'khaki', .004)
    box(m, D + 1.17, D + 1.33, y - .016, y + .002, 1.10, 1.56, 'khaki', .006); quad(m, [(D + 1.19, y - .018, 1.12), (D + 1.31, y - .018, 1.12), (D + 1.31, y - .018, 1.54), (D + 1.19, y - .018, 1.54)], (0, -1, 0), 'kglass', r=(.1, .1, .5, .9))
    quad(m, [(D + .62, y - .006, 1.28), (D + .92, y - .006, 1.28), (D + .92, y - .006, 1.42), (D + .62, y - .006, 1.42)], (0, -1, 0), 'white')
    for z in (.45, .95, 1.50): Z.tube(m, (D + .48, y - .03, z - .07), (D + .48, y - .03, z + .07), .016, 'khaki', 8); box(m, D + .48, D + .66, y - .022, y + .002, z - .025, z + .025, 'khaki', .004)
    pipe(m, [(D + 1.50, y - .01, .86), (D + 1.50, y - .06, .88), (D + 1.50, y - .06, 1.04), (D + 1.50, y - .01, 1.06)], .012, 'steel', 8, bend=.02); box(m, D + 1.44, D + 1.56, y - .03, y + .002, .72, .78, 'steel', .005)
    pipe(m, [(D + 1.80, y, .95), (D + 1.80, y - .10, .95), (D + 1.80, y - .10, 1.50), (D + 1.80, y, 1.50)], .014, 'black', 8, bend=.04)                # поручень
    pipe(m, [(D + 1.88, y, 1.22), (D + 1.88, y - .16, 1.22), (D + 2.18, y - .16, 1.22), (D + 2.18, y, 1.22)], .016, 'black', 8, bend=.03); pipe(m, [(D + 2.03, y - .16, 1.22), (D + 2.03, y, 1.02)], .012, 'black', 6)  # кронштейн
    for a, b in ((.18, .86), (.30, .86)): turn(m, [(.05, 0), (.05, .035), (.04, .045), (0, .045)], 'black', (D + a, y, b), (0, -1, 0), 14)               # виводи кабелю
    box(m, D + .75, D + 1.38, y - .17, y, KZ + .02, KZ + .05, 'plate', .006)
    box(m, KX - .60, KX - .18, y1, y1 + .16, 1.10, 1.52, 'khaki', .02)                       # кожух вентиляції на передньому торці
    for s in (-1, 1):                                                                         # рим-болти й рейка на даху
        for yy in (-yi + .10, yi - .10): turn(m, [(.04, 0), (.04, .02), (.02, .02), (.02, .05), (0, .05)], 'khaki', (s * (xi - .06), yy, KC + h), n=10)
    pipe(m, [(.35, -yi + .35, KH - .02), (.35, -yi + .35, KH + .045), (.35, .55, KH + .045), (.35, .55, KH - .02)], .012, 'khaki', 6, bend=.02); box(m, -.45, .10, .75, 1.30, KH - .03, KH + .05, 'khaki', .02)             # рейка й люк


def centred(fn):
    def a(m, **k): g = Mesh(); fn(m, g, **k); m.tris = moved(m, y=DY).tris
    def b(g, **k): m = Mesh(); fn(m, g, **k); g.tris = moved(g, y=DY).tris
    return a, b


def main():
    body, glass = centred(truck); textures(); K.export('vehicles/zil130_semitrailer_blue', body, ((False, 0, 250), (True, 250, 2500)), glass=glass)
    K.export('vehicles/kung_box_khaki', kung, ((False, 0, 1500),))


if __name__ == '__main__':
    main()
