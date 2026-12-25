"""Кабіна Як-12А та Gawron: панель із приладами, штурвал, педалі, крісла, диван, стеля. Розкладка приладів - з фото кабіни справжнього Як-12А, цифровий дисплей замінено на авіагоризонт і гіронапівкомпас.

Координати панелі - пікселі того фото (0...1650 на 1,165 м завширшки, вниз); GAUGES спільні для текстури й об'ємних оправ."""
import math
import os

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon, box as sbox

import make_skp11 as Z
from asset_kit import Mesh, face, moved, sheet, turn
from hd_surface import dens, loft, patch, strip, uvv
from make_stand_equipment import box, pipe
from yak12_parts import G0, SC, V3, X0, Yk, Hk, rod, surf, sw

PW, PT, PB = 1650., 205., 850.                                                               # ділянка панелі у пікселях фото
GAUGES = [(487, 345, 68, 'speed'), (522, 487, 60, 'vario'), (668, 335, 78, 'horizon'), (838, 335, 74, 'gyro'), (655, 540, 62, 'turn'), (1038, 322, 70, 'three'), (1177, 333, 53, 'tacho'), (1030, 458, 50, 'cht'), (1148, 458, 50, 'carb'), (785, 478, 36, 'fuel'), (782, 612, 54, 'clock'), (912, 545, 68, 'alt'), (1040, 567, 48, 'va'), (1133, 562, 33, 'manif'), (1514, 788, 36, 'air')]
KNOBS = [(482, 795, 44, .030), (1245, 800, 28, .030), (1355, 800, 28, .030), (1447, 800, 27, .030), (1612, 800, 42, .034), (545, 262, 20, .012), (1140, 258, 20, .012), (1000, 655, 18, .012)]
pp = lambda x, y, d=0.: np.array([(x / PW - .5) * 1.165, Yk(193) - d , Hk(176.2) - (y - 210) * .000706])
P0 = lambda: Z.LOW


def panel_art(w, h):
    """панель: рендер об'ємних приладів (Cycles, скрипт panel_render.py серед інструментів бібліотеки), написи польські, як на справжніх машинах"""
    return np.asarray(Image.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'yak12_panel.png')).convert('RGB').resize((w, h), Image.LANCZOS)).astype(float)


def pillow(m, c, dim, key, pitch=0., yaw=0., e=.42, U=((0, 1), (0, 1)), n=(28, 18)):
    """подушка-суперквадрика: dim - півширина, півглибина, півтовщина; розгортка - вигляд згори на ділянку"""
    a, b = (max(8, n[0] // 3), max(6, n[1] // 3)) if Z.LOW else n; pw = lambda v, e: np.sign(v) * np.abs(v) ** e; A = np.linspace(0, 2 * math.pi, a, endpoint=False); B = np.linspace(-math.pi / 2, math.pi / 2, b); G = np.array([[(dim[0] * pw(math.cos(f), e * 1.2) * pw(math.cos(t), e), dim[1] * pw(math.cos(f), e * 1.2) * pw(math.sin(t), e), dim[2] * pw(math.sin(f), .8)) for t in A] for f in B]); q = Mesh(); uv = lambda i, j: tuple(uvv(key, U[0][0] + (U[0][1] - U[0][0]) * (.5 + G[i, np.asarray(j) % a, 0] / dim[0] / 2.1), U[1][0] + (U[1][1] - U[1][0]) * (.5 + G[i, np.asarray(j) % a, 1] / dim[1] / 2.1)).T); loft(q, G, uv, side=1); m.tris += moved(q, *c, yaw=yaw, pitch=pitch).tris


def interior(p, F, gaw):
    m, _ = p('cabin'); lo = Z.LOW; U4 = ((0, 0), (1, 0), (1, 1), (0, 1)); la = np.linspace(-1, 1, 12 if lo else 41); top = lambda x, l: F.top(np.full(len(l), float(x)), np.abs(l))
    # підлога, передня стінка, стеля
    face(m, [V3(405, 243, -52), V3(405, 243, 52), V3(300, 262, 58), V3(300, 262, -58)][::-1], (0, 0, 1), [Z.uv('carpet', *u) for u in U4]); [face(m, [V3(x0, 262, -w0), V3(x0, 262, w0), V3(x1, 262, w1), V3(x1, 262, -w1)], (0, 0, 1), [Z.uv('carpet', *u) for u in U4]) for x0, w0, x1, w1 in ((300, 57.6, 206, 57.3), (206, 57.3, 190, 56.7), (190, 56.7, 165, 54.7), (165, 54.7, 152, 52.4))]; face(m, [V3(152, 263, -50), V3(152, 263, 50), V3(152, 192, 49), V3(152, 192, -49)], (0, -1, 0), [Z.uv('dark', .5, .5)] * 4)
    # панель і нижня полиця
    b, _ = p('panel')
    l = la * 55.6; tp = top(193, l) + 1.3; A = np.array([V3(193, y, q) for q, y in zip(l, tp)]); B = np.array([V3(193, 209, q) for q in l]); f = lambda P: uvv('panel', .5 + P[:, 0] / 1.165, 1 - ((Hk(176.2) - P[:, 2]) / .000706 + 210 - PT) / (PB - PT)); strip(b, A, B, (0, -1, 0), None, f(A), f(B))
    q = V3(195.6, 209, 0)[1]; C = np.array([[a[0], V3(195.6, 0)[1], Hk(209.2)] for a in A]); D = C - (0, 0, .104); strip(b, C, D, (0, -1, 0), None, f(C), f(D)); strip(b, B, C, (0, 0, 1), sw('beige')); strip(b, D, D + (0, .10, 0), (0, 0, -1), sw('beige')); q0 = np.array([V3(190, y - 1.6, a) for a, y in zip(l, tp)]); q1 = np.array([V3(194.4, y + .1, a) for a, y in zip(l, tp)]); strip(b, q0, q1, (0, -.3, .95), sw('rubber')); strip(b, q1, q1 - (0, -.001, .014), (0, -1, 0), sw('rubber'))
    if not lo:
        fd = lambda x, y: pp(x, y) if y < 690 else np.array([pp(x, y)[0], V3(195.6, 0)[1], pp(x, y)[2]])
        for x, y, r, _k in GAUGES: r *= .000706; e = 1.20 if r > .032 else 1.17; turn(b, [(r * 1.0, .0008), (r * 1.005, .006), (r * 1.065, .0088), (r * e * .955, .0088), (r * e, .0062), (r * e, .0)], 'black', fd(x, y), (0, -1, 0), 48)
        for x, y, r, h in KNOBS: r *= .000706; turn(b, [(r * .35, 0), (r * .35, h * .45), (r * .92, h * .5), (r, h * .62), (r, h * .9), (r * .85, h), (0, h * 1.02)], 'black', fd(x, y), (0, -1, 0), 32)
        for i in range(11): pipe(b, [fd(656.5 + 35.4 * i, 795), fd(656.5 + 35.4 * i, 782) - (0, .016, 0)], .0024, 'steel', 6)
        for i in range(6): pipe(b, [pp(1330 + 40 * i, 432), pp(1332 + 40 * i, 444) - (0, .015, 0)], .0022, 'steel', 6)
        a = pp(80, 523); pipe(b, [a, a - (0, .02, 0)], .009, 'black', 10); pipe(b, [a - (.0, .018, 0), a + (-.028, -.022, -.018)], .004, 'steel', 6); a = pp(122, 432); box(b, a[0] - .024, a[0] + .024, a[1] - .022, a[1], a[2] - .014, a[2] + .016, 'red', .004)
        # компас над панеллю
        c = V3(196, 164, -6); pipe(m, [V3(191, 176.5, -6), c - (0, 0, .03)], .009, 'steel', 8); pillow(m, c + (0, .006, 0), (.050, .040, .054), 'black', e=.55, n=(40, 26)); turn(m, [(.034, .030), (.0345, .0415), (.0385, .0425), (.0415, .038), (.0425, .028)], 'black', c, (0, -1, 0), 40); turn(m, [(.0415, -.02), (.040, -.045), (.030, -.058), (.0, -.062)], 'black', c, (0, -1, 0), 32); disc_(m, c - (0, .0365, 0), .0345, (0, -1, 0), 'compass', 40); [turn(m, [(.0035, 0), (.0035, .002), (.0, .003)], 'steel', c + (a * .037, -.0315, b * .040), (0, -1, 0), 10) for a in (1, -1) for b in (1, -1)]; turn(m, [(.007, 0), (.007, .010), (.0, .011)], 'black', c + (0, -.024, -.050), (0, -1, 0), 14)
    # штурвал: труба з панелі й напівколо з ручками
    piv = V3(213, 203, -28); y, _ = p('yoke', piv, V3(213, 203, -28) - V3(193, 206, -28), move='yoke', rng=(-90, 90)); pipe(m, [V3(193, 206, -28), V3(196, 205.6, -28)], .030, 'black', 16); pipe(y, [V3(178, 208.3, -28), piv], .017, 'steel', 14); turn(y, [(.026, -.03), (.045, -.022), (.047, .0), (.040, .012), (.0, .016)], 'yoke', piv, (0, -1, 0), 24)
    for s in (1, -1):
        H = [piv + np.array([s * a, b, c]) for a, b, c in ((.03, -.004, -.004), (.085, -.006, -.035), (.150, -.008, -.030), (.178, -.008, .030), (.180, .000, .085))]; pipe(y, H, .0135, 'yoke_l', 12, bend=.04); pipe(y, [H[3] + (0, 0, -.012), H[4], piv + np.array([s * .166, .006, .135])], .0175, 'grip', 12, bend=.05)
    pipe(y, [piv + (.03, -.02, .02), piv + (.10, -.028, .012), piv + (.128, -.02, .05)], .005, 'beige_l' if 'beige_l' in Z.REG else 'steel', 6, bend=.02)
    # педалі
    for s, n in ((-1, 'l'), (1, 'r')):
        for x in ((-28,) if gaw else (-28, 28)):
            pv = V3(170, 262, x + 9.5 * s); q, _ = p('pedal_' + n, V3(170, 262, 0), (1, 0, 0), move='pedal', side=s, rng=(-15, 15)); pipe(q, [pv, V3(173, 243, x + 9.5 * s)], .010, 'steel', 8); c = V3(174, 243, x + 9.5 * s); q2 = Mesh(); box(q2, -.045, .045, -.008, .008, -.035, .035, 'pedal', .003); q.tris += moved(q2, *c, pitch=math.radians(18)).tris
    # ліва стінка: колесо тримера й важіль; важіль закрилків між кріслами
    if not lo:
        c = V3(201, 236, -53); t, _ = p('trim_wheel', c, (1, 0, 0), move='trimwheel', rng=(-540, 540)); turn(t, [(.0, .0), (.022, .0), (.026, .004), (.062, .004), (.070, .008), (.074, .016), (.070, .024), (.060, .026), (.022, .026), (.0, .030)], 'black', c, (1, 0, 0), 28); pipe(t, [c + (.02, .05, .01), c + (.055, .05, .01)], .009, 'black', 10)
        c = V3(238, 258, -2); q, _ = p('flap_lever', c, (1, 0, 0), move='flaplever', rng=(0, 45)); pipe(q, [c, c + (0, .20, .10)], .010, 'steel', 10); pipe(q, [c + (0, .17, .085), c + (0, .27, .135)], .015, 'black', 12); box(m, -.05, .01, c[1] - .05, c[1] + .06, Hk(262), Hk(256), 'beige_s' if 'beige_s' in Z.REG else 'beige', .006)
        for x, key, y0 in ((-46, 'red', 214), (-42, 'yellow', 214)): a = V3(196, y0, x); q, _ = p('throttle' if key == 'yellow' else 'mixture', a, (0, 1, 0), move='slide', rng=(0, .09)); pipe(q, [a, a - (0, .07, 0)], .005, 'steel', 8); turn(q, [(.005, .06), (.016, .066), (.018, .078), (.014, .090), (.0, .093)], key, a, (0, -1, 0), 16)
        # вогнегасник праворуч
        c = V3(204, 262, 47); turn(m, [(.0, .0), (.048, .002), (.052, .012), (.052, .26), (.040, .295), (.018, .31), (.018, .325), (.0, .33)], 'red', c, (0, 0, 1), 24); pipe(m, [c + (0, 0, .32), c + (0, -.03, .36), c + (-.02, -.10, .345)], .008, 'red', 8); pipe(m, [c + (.01, .02, .32), c + (.055, .03, .24), c + (.058, .03, .10)], .008, 'black', 8, bend=.04)
    # крісла
    for x in ((-27, 27) if not gaw else (-27,)):
        X = x / SC; box(m, X - .19, X + .19, Yk(284), Yk(246), Hk(262), Hk(256), 'metal', .01)
        for s in (1, -1): side = [V3(247, 256), V3(284, 256), V3(281, 239), V3(249, 241)]; [face(m, [np.array([X + .195 * s + e, P[1], P[2]]) for P in side], (math.copysign(1, e), 0, 0), [sw('metal')] * 4) for e in (-.006, .006)]
        face(m, [np.array([X + a, *V3(284, y)[1:]]) for a, y in ((-.19, 256), (.19, 256), (.19, 236), (-.19, 236))], (0, -1, 0), [Z.uv('metal', *u) for u in U4])
        pillow(m, (X, Yk(265), Hk(235.5)), (.225, .225, .070), 'leather', .06, U=((0, .5), (0, 1))); pillow(m, (X, Yk(285.5), Hk(207)), (.215, .325, .058), 'leather', math.radians(100), e=.5, U=((.5, 1), (0, 1)))
        if not lo:
            for s in (1, -1): pipe(m, [np.array([X + .20 * s, Yk(278), Hk(240)]), np.array([X + .19 * s, Yk(268), Hk(226.5)]), np.array([X + .05 * s, Yk(262), Hk(226.8)])], .0, 'black', 4, flat_=(.020, .0022)) if False else belt(m, [np.array([X + .235 * s, Yk(281), Hk(246)]), np.array([X + .215 * s, Yk(272), Hk(230)]), np.array([X + .12 * s, Yk(264), Hk(227.2)]), np.array([X + .02 * s, Yk(260), Hk(227.3)])])
            box(m, X - .035, X + .035, Yk(261) - .025, Yk(261) + .025, Hk(227.4), Hk(226.6), 'steel', .004)
    if not gaw:
        W = .50; box(m, -W, W, Yk(356), Yk(318), Hk(258), Hk(243), 'brown', .02); [pillow(m, (s * .245, Yk(337), Hk(238)), (.255, .235, .072), 'leather', .05, U=((0, .5), (0, 1))) for s in (1, -1)]; [pillow(m, (s * .245, Yk(361), Hk(208)), (.255, .345, .062), 'leather', math.radians(104), e=.45, U=((.5, 1), (0, 1))) for s in (1, -1)]; b = 368; face(m, [V3(b, 256, -52), V3(b, 256, 52), V3(b, 176, 51), V3(b, 176, -51)], (0, -1, 0), [Z.uv('ceil', *u) for u in U4])
        P = F.B.pos(np.full(30, Yk(404)), np.linspace(.3, 1, 30)) * (.96, 1, 1); [strip(m, P * (s, 1, 1), P * (0, 1, 1), (0, 1, 0), sw('beige')) for s in (1, -1)]
    else:                                                                                    # бункер на 800 л за кріслом
        K = [(285, .30, 206, 150), (298, .44, 214, 134), (340, .49, 238, 128), (378, .47, 236, 128), (398, .40, 214, 131)]; n = 8 if lo else 28; A = np.linspace(0, 2 * math.pi, n, endpoint=False); pw = lambda v, e: np.sign(v) * np.abs(v) ** e; R = [[np.array([w * pw(math.cos(t), .45), Yk(x), Hk((yb + yt) / 2) + (yb - yt) / 2 / SC * pw(math.sin(t), .45)]) for t in A] for x, w, yb, yt in K]; loft(m, R, lambda i, j: tuple(uvv('metal', np.asarray(i) / 4, np.asarray(j) / n).T)); face(m, R[0], (0, 1, 0), [sw('metal')] * n)
    # стельова поперечина за лобовим склом, лямки
    if not lo:
        pipe(m, [V3(219.6, 134, -56), V3(219.6, 128.5, -48), V3(219.6, 127.6, 48), V3(219.6, 134, 56)], .013, 'metal_l' if 'metal_l' in Z.REG else 'steel', 10, bend=.04)
        for s in (1, -1): belt(m, [V3(224, 136, 53 * s), V3(223, 146, 52.5 * s), V3(225, 157, 52 * s), V3(228, 146, 52.5 * s), V3(228, 136, 53 * s)], 'grip', .012, (1, 0, 0))


def belt(m, pts, key='black', w=.020, wide=(1, 0, 0)):
    """стрічка ременя з двох боків"""
    from make_stand_equipment import fillet
    P = np.array(fillet(pts, .04, 4)); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); up = np.array([0, 0, 1.]) if wide[0] else np.array(wide, float); W = np.cross(T, up); L = np.linalg.norm(W, axis=1, keepdims=True); W = np.where(L > .2, W / np.maximum(L, 1e-6), (0, 1, 0)); N = np.cross(W, T); [strip(m, P - W * w + N * e, P + W * w + N * e, N * np.sign(e), sw(key)) for e in (.0012, -.0012)]


def disc_(m, c, r, n, key, k=28):
    c, n = np.asarray(c, float), np.asarray(n, float); e1 = np.cross((0, 0, 1.), n); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); A = np.linspace(0, 2 * math.pi, k, endpoint=False); face(m, [c + e1 * r * math.cos(a) + e2 * r * math.sin(a) for a in A], n, [Z.uv(key, .5 + .49 * math.cos(a), .5 + .49 * math.sin(a)) for a in A])


# ---------------------------------------------------------------- текстура кабіни
def paint_cabin(K):
    """ділянки кабіни на аркуші K; розміри ділянок довільні"""
    _, _, w, h = K.reg['panel']; K.fill('panel', (200, 180, 154), 90, 0, .0, .0); K.cut(K.rgb, 'panel')[:] = panel_art(w, h)
    def leather(k, c, amp=.5):
        _, _, w, h = K.reg[k]; s = w / 1024; K.fill(k, c, 95, 0, .010, .03); n = K.n(k, max(3.2 * s, .7)) + .6 * K.n(k, max(7 * s, .8)); cr = np.exp(-np.abs(n) * 5); K.cut(K.rel, k)[:] = -cr * amp; K.cut(K.rgb, k)[:] *= (1 - .10 * cr)[..., None]
    leather('leather', (203, 187, 163)); _, _, w, h = K.reg['leather']; y, x = np.mgrid[0:h, 0:w]; u, v = (x + .5) / w * 2 % 1, (y + .5) / h; R, C = K.cut(K.rel, 'leather'), K.cut(K.rgb, 'leather')
    for d in [np.abs(u - .14), np.abs(u - .86)] + [np.where((u > .14) & (u < .86), np.abs(v - q), 1) for q in (.2, .34, .48, .62, .76)]: e = np.exp(-(d / .010) ** 2); R[:] -= e * 3 * w / 1024; C[:] *= (1 - .34 * e)[..., None]; R[:] += np.exp(-((d - .03) / .02) ** 2) * 1.0 * w / 1024
    for k, c in (('inn', (204, 194, 178)), ('ceil', (214, 208, 196))): leather(k, c, .35)
    _, _, w, h = K.reg['inn']; X, Y = np.meshgrid(186 + (np.arange(w) + .5) / w * 224, 282 - (1 - (np.arange(h) + .5) / h) * 160); low = Y > 211.5 + 0 * X; g = K.n('inn', 2 * max(w / 1024, .5), 5 * max(w / 1024, .5)); C, R = K.cut(K.rgb, 'inn'), K.cut(K.rel, 'inn'); C[low] = np.array((124, 78, 40)) * (1 + .05 * g[low])[:, None]; e = np.exp(-((Y - 211.5) / .9) ** 2); C[:] = C * (1 - e[..., None] * .8) + np.array((78, 50, 28)) * e[..., None] * .8; R[:] += e * 1.5
    s = np.minimum.reduce([np.abs(X - q) for q in (205, 304.5, 345, 405)]); e = np.exp(-(s / .5) ** 2); C[:] *= (1 - .3 * e)[..., None]; R[:] -= e
    K.fill('carpet', (92, 72, 56), 12, 0, .11, .05); K.cut(K.rel, 'carpet')[:] = K.n('carpet', .9) * .5
    for k, c, gl, me in (('beige', (206, 188, 162), 90, 0), ('brown', (118, 74, 40), 70, 0), ('metal', (190, 172, 148), 100, 0), ('dark', (18, 18, 18), 12, 0), ('red', (176, 28, 24), 190, 0), ('yellow', (222, 178, 36), 180, 0), ('yoke', (164, 166, 166), 150, 120), ('pedal', (150, 124, 70), 70, 40), ('grip', (112, 70, 42), 120, 0), ('glass', (150, 168, 176), 240, 0), ('compass', (16, 16, 17), 200, 0), ('rubber', (28, 28, 28), 40, 0), ('alu_s', (160, 163, 163), 130, 150), ('main_s', (206, 188, 162), 90, 0)):
        if k in K.reg: K.fill(k, c, gl, me, .008, .02)
    K.lines('pedal', (), (.2, .4, .6, .8), 2, .7, 1.5)
    def comp(d, w, h):
        q = lambda x: .5 + .40 * math.sin(math.radians(x)); W1, C1 = max(1, w // 70), (232, 232, 220); d.rounded_rectangle([w * .08, h * .20, w * .92, h * .80], h * .12, fill=(34, 35, 36))   # барабан картушки: риски густішають до країв
        for a in range(-70, 71, 10): t = a % 30 == 0; d.line([w * q(a), h * (.50 if t else .56), w * q(a), h * .66], fill=C1, width=W1)
        for a, t in ((-30, '33'), (0, 'N'), (30, '3')): d.text((w * q(a), h * .39), t, fill=C1, anchor='mm', font_size=h * .15)
        d.line([w / 2, h * .20, w / 2, h * .80], fill=(226, 120, 60), width=W1)
    K.draw('compass', comp)
    for k, c, rs, me in (('steel', (152, 154, 153), 2.6, 150), ('black', (26, 27, 28), 3.2, 0), ('yoke_l', (164, 166, 166), 3.4, 110)):
        if k in K.reg and k != 'steel' or (k == 'steel' and K.name.endswith('cabin')): K.paint(k, c, rs, .03, 120, me)


CABIN = ('panel', 'leather', 'inn', 'ceil', 'carpet', 'beige', 'brown', 'metal', 'red', 'yellow', 'yoke', 'pedal', 'grip', 'compass')


def copy_cabin(src, dst):
    """зменшує ділянки кабіни з великого аркуша на спільний"""
    for k in CABIN:
        _, _, w, h = dst.reg[k]
        for a in ('rgb', 'rel', 'gloss', 'metal'): dst.cut(getattr(dst, a), k)[:] = cv2.resize(src.cut(getattr(src, a), k).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
