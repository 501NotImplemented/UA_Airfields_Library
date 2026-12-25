"""Легкий літак Як-12А (aircraft/yak12a, аероклубне пофарбування з прапором і кокардою) та польський сільськогосподарський PZL-101 Gawron (aircraft/pzl101_gawron, жовто-чорний).

Обводи Як-12А - з креслення Kaboldy «Yakovlev Yak-12 3-view line drawing» (Wikimedia Commons, CC BY-SA 3.0); вигляд і вузли - за фото «UR-GENA» (Aeroprints.com, CC BY-SA 3.0) та оглядом літака в ангарі (igor113.livejournal.com, лише для звірки);
Gawron - за фото SP-WAK Музею авіації в Кракові (muzeumlotnictwa.pl, лише для звірки) та Wikimedia Commons; спільний з Як-12М фюзеляж і шасі взято з того ж креслення, відмінні обводи знято з фото на око.
Реєстрацій, імен, емблем і знаків СРСР немає. Припущення: перерізи фюзеляжу між видами креслення, приховані вузли двигуна, начиння бункера, товщина оперення.
Геометрія - yak12_parts.py і yak12_cabin.py; рухомі частини для Plane Maker пише export_yak12_pm.py. Запуск: python make_yak12.py [тека виводу] [yak12a pzl101_gawron]"""
import math
import sys

import cv2
import numpy as np

import make_skp11 as Z
import yak12_cabin as Q
import yak12_parts as Y
from airframe import Skin, sdf as sdf_full, smooth, stand
from asset_kit import Kit, Mesh
from make_ka27 import roundel
from make_il38 import aa
from yak12_parts import G0, SC, X0

SMALL = ('beige', 'rubber', 'dark', 'main_s', 'alu_s', 'glass', 'lred', 'lgrn', 'lwht', 'lampg', 'frame', 'inner', 'white', 'soot', 'vane', 'strap', 'hubcap', 'gear_s', 'brown', 'red', 'yellow', 'yoke', 'grip', 'rocker')
LONG = ('steel', 'black', 'main', 'strut', 'alu', 'gear', 'burnt', 'cuff')
REG = {'fusR': (0, 0, 4096, 1000), 'fusL': (0, 1000, 4096, 1000), 'wtop': (0, 2000, 2360, 760), 'wbot': (0, 2760, 2360, 760), 'cowl': (2360, 2000, 560, 1000), 'fin': (2920, 2000, 1176, 900), 'blade': (2920, 2900, 1176, 100), 'stt': (2360, 3000, 780, 660), 'stb': (3140, 3000, 780, 660),
       **{k: (3920 + 88 * (i % 2), 3000 + 55 * (i // 2), 88, 55) for i, k in enumerate(SMALL)}, 'leg': (0, 3520, 420, 300), 'wheel': (420, 3520, 300, 300), 'wheelb': (720, 3520, 300, 300), 'tread': (1020, 3520, 340, 150), 'twheel': (1020, 3670, 150, 150), 'crank': (1170, 3670, 190, 150), 'plate': (1360, 3520, 1000, 304), **{k: (0, 3824 + 34 * i, 2360, 34) for i, k in enumerate(LONG)},
       'panel': (2360, 3660, 640, 250), 'leather': (3000, 3660, 300, 300), 'inn': (3300, 3660, 420, 300), 'carpet': (3720, 3660, 200, 200), 'ceil': (3920, 3660, 176, 200), 'metal': (3720, 3860, 176, 100), 'compass': (3896, 3860, 100, 100), 'pedal': (3996, 3860, 100, 100), 'fire': (2360, 3910, 186, 186), 'fins': (2546, 3910, 160, 186), 'grille': (2706, 3910, 160, 90), 'oil': (2706, 4000, 160, 96), 'belly': (3000, 3960, 400, 136)}
K = Kit('yak12a', REG, 4096, 4096, LONG, 12)
BIG = {'panel': (0, 0, 2800, 1094), 'leather': (0, 1094, 1500, 1500), 'inn': (1500, 1094, 1600, 1143), 'carpet': (3100, 1094, 996, 996), 'ceil': (1500, 2237, 1000, 1000), 'metal': (2500, 2237, 600, 400), 'compass': (2800, 0, 500, 500), 'pedal': (3300, 0, 400, 400), 'yoke_l': (0, 2600, 1400, 120), 'steel': (0, 2720, 1400, 120), 'black': (0, 2840, 1400, 120), **{k: (3100 + 128 * (i % 6), 2100 + 128 * (i // 6), 128, 128) for i, k in enumerate(('beige', 'brown', 'red', 'yellow', 'yoke', 'grip', 'dark', 'glass', 'rubber', 'alu_s', 'main_s'))}}
KC = Kit('yak12_cabin', BIG, 4096, 4096, ('steel', 'black', 'yoke_l'), 5)
for _k in ('yoke_l',): REG[_k] = REG['alu']                                                   # спільна смуга сріблястої фарби

PAL = {'yak12a': dict(top=(76, 146, 214), navy=(26, 44, 134), low=(236, 238, 238), deck=(30, 29, 34), gear=(34, 48, 132), hub=(214, 176, 40), vane=(66, 138, 206), strut=(206, 210, 212), wing=(226, 230, 232), cap=(188, 36, 30), prop=(168, 171, 172), tip=(226, 200, 48), frame=(76, 146, 214)),
       'pzl101_gawron': dict(top=(228, 190, 44), navy=(20, 20, 21), low=(228, 190, 44), deck=(20, 20, 21), gear=(224, 186, 44), hub=(42, 42, 42), vane=(44, 45, 46), strut=(34, 34, 34), wing=(226, 190, 50), cap=(150, 142, 84), prop=(214, 214, 210), tip=(206, 84, 34), frame=(20, 20, 21))}
F = {'yak12a': Y.Fuse(Y.CAB), 'pzl101_gawron': Y.Fuse(Y.GCAB)}
W = {'yak12a': Y.wing12a(), 'pzl101_gawron': Y.wing101()}
T = {'yak12a': Y.stab12a(), 'pzl101_gawron': Y.stab101()}
FN = {'yak12a': Y.fin12a(), 'pzl101_gawron': Y.fin101()}
CACHE = {}


def sdf(poly, x, y, r=0.):
    """відстань до контуру; на великих ділянках рахується на сітці 1/4 й розтягується: поле гладке, похибка менша за піксель"""
    if x.size < 4e5: return sdf_full(poly, x, y, r)
    h, w = x.shape; q = lambda a: cv2.resize(np.ascontiguousarray(a, np.float32), (w // 4, h // 4), interpolation=cv2.INTER_AREA); P = np.asarray(poly, float); X, Y_ = q(x).astype(float), q(y).astype(float); near = (X > P[:, 0].min() - .4) & (X < P[:, 0].max() + .4) & (Y_ > P[:, 1].min() - .4) & (Y_ < P[:, 1].max() + .4); d = np.full(X.shape, .4); d[near] = np.minimum(sdf_full(poly, X[near], Y_[near], r), .4); return cv2.resize(d.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR).astype(float)


D = lambda pts, x, y, r=0.: sdf([(a / SC, b / SC) for a, b in pts], x / SC, y / SC, r / SC)
rc = lambda x0, x1, y0, y1: [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def curve(pts, n=8):
    """замкнений плавний контур крізь точки (Катмулл-Ром), px"""
    P = np.array(pts, float); q = np.linspace(0, 1, n, endpoint=False)[:, None]; out = []
    for i in range(len(P)): a, b, c, d = P[i - 1], P[i], P[(i + 1) % len(P)], P[(i + 2) % len(P)]; out.append(.5 * (2 * b + (c - a) * q + (2 * a - 5 * b + 4 * c - d) * q ** 2 + (3 * b - a - 3 * c + d) * q ** 3))
    return np.concatenate(out)


def seam(S, d, along, ok=True, riv=.028, off=.014, w=.0040, k=.32):
    """стик листів із двома рядами заклепок; d, along - метри"""
    S.line(d, w, k, 1.8, ok)
    for o in (-off, off): S.rivets(d + o, along, riv, .0040, .13, ok)


def hatch(S, pts, x, y, r=2., riv=.03, k=.42, mask=None): d = D(pts, x, y, r); d = d if mask is None else np.where(mask, d, 1); S.line(d, .005, k, 1.8); S.rivets(d - .014, (x + y) / SC, riv, .0042, .2) if riv else None; return d


# ================================================================ фюзеляж
def tex_fus(v, p):
    gaw = v != 'yak12a'
    for key in ('fusR', 'fusL'):
        x, y, l, t = F[v].grid(K, key); S = Skin(K, key); side = np.where(l > 0, 1, 0); fab = x > 408; near = x < 205; rng = K.rng
        S.fill(p['low'], 165, 0, .004, .007)
        if not gaw:
            edge = np.interp(x, [60, 130, 205, 302, 356, 357, 372, 420, 560, 700, 800], [211, 216, 220, 226, 228, 193, 187.5, 181.5, 176.5, 172, 169]); up = (edge - y) / SC; S.area(aa(up), p['top'])
            door = curve([(100, 219), (130, 220), (205, 224), (270, 228), (299, 229.5), (297, 234), (278, 241.5), (240, 245), (205, 243.5), (130, 231), (100, 226)]); wrap = curve([(248, 243.5), (290, 240), (330, 210), (346, 196), (358, 192.5), (374, 187), (420, 181.2), (560, 176.2), (700, 171.8), (800, 168.7), (800, 171), (700, 175.5), (560, 183), (478, 189.5), (400, 197.5), (377, 202), (378.5, 216), (374, 236), (360, 252), (340, 261), (322, 262), (296, 256)])
            [S.area(aa(-sdf(q / SC, x / SC, y / SC)), p['navy']) for q in (door, wrap)]; S.area(aa(np.minimum(-up, .036 + up)), (242, 244, 244)); S.area(aa((y - np.interp(x, [100, 205, 300, 407, 560, 740, 790], [262, 265, 262.5, 248, 230, 210, 205])) / SC * .5), (168, 174, 178))
            deck = np.interp(x, [100, 153, 172, 206, 214], [195, 195.5, 197, 199.4, 199.4]); S.area(aa((deck - y) / SC) * (x < 205), p['deck'], 60)
        else:
            S.area(aa(-sdf(curve([(100, 232), (205, 234), (300, 232), (420, 224), (560, 208), (640, 199), (640, 200), (560, 214), (420, 238), (300, 249), (205, 251), (100, 249)]) / SC, x / SC, y / SC)), p['navy'])
            S.area(aa(-sdf(curve([(326, 199), (345, 197), (420, 194), (520, 190), (600, 187.5), (600, 188), (520, 194), (420, 201.5), (345, 206), (326, 206)]) / SC, x / SC, y / SC)), p['navy']); band = np.maximum(sdf([(q / SC, r / SC) for q, r in ((190, 110), (366, 110), (352, 164), (327, 199.5), (190, 199.5))], x / SC, y / SC, .02), (x - 366) / SC); S.area(aa(-band) * (l > 20), p['navy']); S.area(aa((200 - y) / SC) * (x < 205), p['navy']); S.area(aa((132 - x) / SC), p['navy'])
            top = aa((l < 7 + (x - 640) * .02) * .5 - .25) * (x > 560) * (y < 175); S.area(top, p['navy'])
        # металева носова частина: листи, лючки
        xm, ym, met = x / SC, y / SC, ~fab
        for q in (131, 165, 205): seam(S, (x - q) / SC, t * 2.6, near | (q == 205))
        for q, a, b in ((183, 131, 170), (199.5, 131, 205)): seam(S, (y - q) / SC, xm, (x > a) & (x < b))
        for q in (236, 304.5, 345, 407): seam(S, (x - q) / SC, t * 2.6, x > 206)
        for lo, hi, a, b in ((262, 262, 205, 407), (142 if not gaw else 150, 170 if not gaw else 158, 300, 407)): seam(S, (y - np.interp(x, [a, 300, b], [lo, lo - 1.5, hi if hi != 262 else 243.5])) / SC, xm, (x > a) & (x < b), .035, .012)
        for q in (270, 322, 375): S.rivets((x - q) / SC, t * 2.6, .035, .0042, .16, (y > 200))
        for q in (0, 20, -20): S.rivets((l - q) / SC, xm, .035, .0042, .16, (y < 199) & near); S.rivets((l - abs(q)) / SC, xm, .035, .0042, .16, (y > 262) & (x < 407))
        hatch(S, rc(133.5, 201.5, 201.5, 256), x, y, 2.5, .034); hatch(S, rc(155.5, 168, 186.5, 194), x, y, 1, 0, .6); [S.area(aa(-np.hypot(x - a, y - b) / SC + .012), (150, 152, 152), 130, 120) for a in (137, 198) for b in (206, 228, 251)]; [S.line(np.hypot(x - a, y - b) / SC - .012, .003, .4) for a in (137, 198) for b in (206, 228, 251)]
        for a, b, r in ((221, 246, 0),) if False else (): pass
        for a, b, r in ((330, 230, .055), (384, 226, .04), (250, 268, .045)): d = np.hypot(x - a, y - b) / SC - r; S.line(d, .004, .4); S.rivets(d + .012, np.arctan2(y - b, x - a) * r, .03, .004, .2)
        if key == 'fusL' and not gaw:                                                         # розетка зовнішнього живлення
            hatch(S, [(317, 259), (317, 245), (323, 241.5), (334, 240.8), (342, 246), (342, 256)], x, y, 1.5, .03); [S.area(aa(.04 - np.hypot(x - a, y - b) / SC), (176, 178, 176), 120, 100) or S.line(np.hypot(x - a, y - b) / SC - .04, .004, .5) for a, b in ((324, 250), (336, 248))]
        # тканинна хвостова балка: стрингери, шви, просідання між ними
        k = np.interp(x, [407, 440], [0, 1]) * (x < 742); z1, z2 = np.interp(x, [407, 490, 560, 640, 704, 740], [243.5, 234, 225.5, 216, 209, 206]), np.interp(x, [407, 740], [170, 167.3]); h = (y - z2) / np.maximum(z1 - z2, 1); sag = np.zeros(x.shape)
        for q in (0., .30, .66, 1.): e = np.exp(-(((y - z2 - q * (z1 - z2)) / SC) / .013) ** 2); sag += e
        for q in (.35, .68, 1.0): e = np.exp(-((l / np.maximum(np.interp(x, [407, 740], [49.6, 17.6]), 1) - q * .92) / .035) ** 2) * ((y < z2) | (y > z1)); sag += e * .8
        fr = np.zeros(x.shape)
        for q in (408.5, 455, 503, 552, 602, 652, 700, 741): e = np.exp(-(((x - q) / SC) / .014) ** 2) * (x > 407); fr += e; S.rivets((x - q) / SC, t * 1.6, .045, .003, .10, x > 407)
        S.rel[:] += (sag * 2.2 + fr * 1.6) * k; S.rgb[:] *= (1 + .035 * np.clip(sag + fr, 0, 1) * k - .018 * k)[..., None]; [S.line((x - q) / SC, .004, .35, 1.5) for q in (407.6, 741.5)]; S.gl[:] = np.where(fab, S.gl - 25, S.gl)
        hatch(S, [(745, 173), (772, 172), (783, 177), (783, 186), (770, 200), (745, 203), (736, 190), (733, 178)], x, y, 3, .035)
        if not gaw: roundel(S, 392 / SC, 217 / SC, .245, -xm if False else xm, ym, True) if False else kokarda(S, xm, ym, 330 / SC, 230 / SC, .25)
        # бруд: вихлоп по днищу, пил біля коліс, затирання під дверима
        n = K.n(key, 40, 4) * .5 + K.n(key, 14, 5) * .4; S.dirt(np.clip(n * .10 + .22 - np.abs(l - 27) / 60, 0, .30) * np.interp(x, [150, 230, 520], [1, .8, 0]) * (y > 255), (46, 42, 38)); S.dirt(np.clip(np.interp(y, [235, 278], [-.05, .13]) + n * .05, 0, .2) * (y > 230), (122, 112, 94)); S.rgb[:] *= (1 + K.n(key, 60)[..., None] * .012)
        S.dirt(np.clip(.12 + n * .1, 0, .2) * np.exp(-((x - 208) / 6) ** 2) * (y > 200), (70, 66, 60))


def kokarda(S, x, y, cx, cy, r):
    """кокарда ЗСУ: синій круг у жовтому колі з білим і синім обідками, як на фото"""
    d = np.hypot(x - cx, y - cy); [S.area(aa(q - d), c, 150) for q, c in ((r, (244, 246, 246)), (r * .95, (246, 206, 36)), (r * .52, (34, 98, 178)))]


# ================================================================ крило й оперення
def ribs(S, s, x, at, x0, x1, amp=2.6, w=.013, tape=.05):
    """тканина на нервюрах: стрічки, просідання між ними, стьобання"""
    m = (x > x0) & (x < x1); at = np.array(sorted(at)); i = np.clip(np.searchsorted(at, s), 1, len(at) - 1); q = np.clip((s - at[i - 1]) / (at[i] - at[i - 1]), 0, 1); d = np.minimum(s - at[i - 1], at[i] - s) / SC; e = np.exp(-(d / w) ** 2); S.rel[:] += (e * amp - .9 * np.sin(np.pi * q) * 2) * m; S.rgb[:] *= (1 + (tape * e - .016) * m)[..., None]; S.line(np.where(m, d - .022, 1), .003, .10, .5); S.rivets(np.where(m, d, 1), x / SC, .06, .0035, .12)


def tex_wing(v, p):
    gaw = v != 'yak12a'; w = W[v]; sp = w.sp
    for key, top in (('wtop', 1), ('wbot', 0)):
        _, _, pw, ph = K.reg[key]; s, x = np.meshgrid(w.s[0] + (np.arange(pw) + .5) / pw * (w.s[1] - w.s[0]), w.x[0] + (np.arange(ph) + .5) / ph * (w.x[1] - w.x[0])); S = Skin(K, key); S.fill(p['wing'], 150, 0, .004, .007); bx = sp['box'](s); h = np.where(s < (sp['ail'][0] - .5), w.hinge['flap'](s), w.hinge['ail'](s)); tr, ld = w.trail(s), w.lead(s)
        if not gaw:
            wave = curve([(40, 150), (600, 150), (600, 420), (560, 420), (548, 340), (520, 300), (480, 270), (420, 246), (340, 232), (250, 226), (150, 226), (90, 230), (72, 250), (66, 300), (60, 400), (40, 400)]) / SC; d = sdf(wave, s / SC, x / SC); S.area(aa(-d), p['top'] if top else p['navy']); S.area(aa(np.minimum(d, .055 - d)), p['navy'] if top else p['top']); S.area(aa((ld + 9 - x) / SC) * (s < 324), (196, 200, 202), 150, 90)
            if s.any(): S.area(aa((sp['slat'][2] - x) / SC) * (s > 324) * (s < 552.5), (200, 204, 206), 150, 90)
        else:
            S.area(aa((ld + (6 if s.any() else 0) - x) / SC), p['navy']); S.area(aa((212 - x) / SC) * (s > 92), p['navy'])
        # металевий кесон спереду: листи й заклепки
        for q in (66.5, 124.5, 179, 237, 296, 325, 354, 412, 470, 528, 552): seam(S, np.where(x < bx, (s - q) / SC, 1), x / SC, True, .03, .011)
        for q in np.arange(95, 550, 29): S.rivets(np.where(x < bx, (s - q) / SC, 1), x / SC, .034, .0042, .18)
        for q in (209.5, 236): S.rivets(np.where(x < bx - 4, (x - q) / SC, 1), s / SC, .032, .0042, .18)
        seam(S, (x - bx) / SC, s / SC, (s > 66), .03, .010); S.line(np.where(x < 330, (s - 66.5) / SC, 1), .004, .35)
        rb = [66.5 + 29 * i for i in range(19)]; fb = np.where((x > bx) & (x < h - 9), 1, 0); ribs(S, s, np.where(fb > 0, x, -1), rb, 0, 400); ribs(S, s, np.where((x > h + 6) & (x < tr - 3), x, -1), [66.5 + 29 * i for i in range(19)], 0, 400, 2.2)
        # щілини рулів, тіньовий стик
        S.line((x - h) / SC, .006, .6, 2.6, s < sp['ail'][1]); S.line(np.where(x > h, (s - (sp['flap'][1] + sp['ail'][0]) / 2) / SC, 1), .006, .6, 2.6); S.rivets((x - h + 7) / SC, s / SC, .04, .004, .14); S.line((x - sp['slat'][2]) / SC, .005, .5, 2., (s > sp['slat'][0]) & (s < sp['slat'][1]))
        S.rel[:] += np.where(np.abs(x - h - 3) < 1.2, 1., 0)
        for a, b, r in ((150, 226, .085), (150, 268, .05), (92, 246, .05), (240, 246, .05)): d = np.hypot(s - a, x - b) / SC - r; S.line(d, .004, .4); S.rivets(d + .012, np.arctan2(s - a, x - b) * r, .03, .004, .2)
        if top and not gaw: kokarda(S, s / SC, x / SC, 455 / SC, 262 / SC, .30)
        n = K.n(key, 22, 5) * .5 + K.n(key, 60, 8) * .4; S.dirt(np.clip(.02 + n * .045 + .05 * (x > h), 0, .12), (110, 108, 100)); S.dirt(np.exp(-((x - h) / 3.) ** 2) * .16, (60, 58, 54)); S.gl[:] = np.where(x > bx, S.gl - 30, S.gl)
        if not top: S.dirt(np.clip(np.exp(-((s - 62) / 14.) ** 2) * .16, 0, .2), (80, 74, 66))


def tex_tail(v, p):
    gaw = v != 'yak12a'; st = T[v]; hx = float(st.hinge(10))
    for key in ('stt', 'stb'):
        _, _, pw, ph = K.reg[key]; s, x = np.meshgrid(st.s[0] + (np.arange(pw) + .5) / pw * (st.s[1] - st.s[0]), st.x[0] + (np.arange(ph) + .5) / ph * (st.x[1] - st.x[0])); S = Skin(K, key); S.fill(p['wing'], 145, 0, .004, .007); ld, tr = st.lead(s), st.trail(s)
        if not gaw: d = np.minimum((ld + 22 - x), 400) / SC; S.area(aa(d), p['top']); S.area(aa(np.minimum(-d, .035 + d)), p['navy'])
        else: S.area(aa((ld + 7 - x) / SC) * (s < 171), p['navy'])
        rb = [6, 13, 27.5, 57, 84, 113, 142, 169] if not gaw else [6, 24, 48, 72, 96, 120, 144, 170]; bl = np.maximum(ld + 14, np.interp(s, [6, 170], [741, 762]) if not gaw else ld + 16); ribs(S, s, np.where((x > bl) & (x < hx - 6), x, -1), rb, 0, 900, 2.); ribs(S, s, np.where((x > hx + 12) & (x < tr - 3), x, -1), rb, 0, 900, 2.); seam(S, (x - bl) / SC, s / SC, x < hx, .034, .009); [S.rivets(np.where(x < bl, (s - q) / SC, 1), x / SC, .034, .004, .18) for q in rb]
        S.line((x - hx) / SC, .006, .6, 2.6); d = D(rc(st.tab[0], st.tab[1], st.tab[2], 900), s, x); S.line(d, .005, .55, 2.2); S.area(aa(-d), tuple(np.array(p['wing']) * .965)); S.line((x - hx - 11) / SC, .003, .16, .8, x < 840); S.dirt(np.exp(-((x - hx) / 2.6) ** 2) * .16, (60, 58, 54)); S.dirt(np.clip(K.n(key, 24, 5) * .04 + .02, 0, .1), (112, 108, 98))
    f = FN[v]; hx = f.hx; _, _, pw, ph = K.reg['fin']; h, x = np.meshgrid(f.s[0] + (np.arange(pw) + .5) / pw * (f.s[1] - f.s[0]), f.x[0] + (np.arange(ph) + .5) / ph * (f.x[1] - f.x[0])); y = G0 - h; S = Skin(K, 'fin'); S.fill(p['top'], 150, 0, .004, .007); ld, tr = f.lead(h), f.trail(h)
    if not gaw:
        for a in ([(754, 72.5), (862, 80), (862, 96)], [(729, 110.5), (862, 121), (862, 132)]): S.area(aa(-D(a, x, y)), (240, 242, 242))
        fl = (740, 782, 78, 106); S.area(aa(-D(rc(fl[0] - 1.2, fl[1] + 1.2, fl[2] - 1.2, fl[3] + 1.2), x, y)), (240, 242, 242)); S.area(aa(-D(rc(fl[0], fl[1], fl[2], (fl[2] + fl[3]) / 2), x, y)), (30, 92, 186)); S.area(aa(-D(rc(fl[0], fl[1], (fl[2] + fl[3]) / 2, fl[3]), x, y)), (250, 206, 30))
    else: l0, l1 = (float(f.lead(np.array([G0 - q]))[0]) for q in (45, 95)); bx = np.maximum(np.where(y < 95, ld, l1 + (y - 95) * (l1 - l0) / 50) + 7, 0) + 30 * np.clip((y - 124) / 28, 0, 1) ** 2.6; S.area(aa((bx - x) / SC), p['navy']); S.area(aa((y - 152) / SC) * (x < hx - 3), p['navy'])
    rb = [G0 - q for q in ((173, 152, 125, 98, 73, 43, 17) if not gaw else (190, 160, 130, 102, 74, 46, 14))]; bl = np.interp(y, [20, 41, 71, 96, 123, 152], [760, 752, 742, 732, 722, 710]); ribs(S, h, np.where((x > bl) & (x < hx - 5), x, -1), rb, 0, 900, 2.); ribs(S, h, np.where((x > hx + 7) & (x < tr - 3), x, -1), rb, 0, 900, 2.); seam(S, (x - bl) / SC, h / SC, x < hx, .034, .009); seam(S, np.where((y > 111) & (x < 712), (x - 680) / SC, 1), h / SC); S.line((x - hx) / SC, .006, .6, 2.6); d = np.hypot(x - 762, y - 145) / SC - .066; S.line(d, .004, .4); S.rivets(d + .012, np.arctan2(y - 145, x - 762) * .066, .03, .004, .2)
    S.dirt(np.exp(-((x - hx) / 2.6) ** 2) * .16, (60, 58, 54)); S.dirt(np.clip(K.n('fin', 5, 24) * .035 + .015, 0, .1), (112, 108, 98))


# ================================================================ капот і решта
def tex_cowl(v, p):
    gaw = v != 'yak12a'; x, y, l, U = Y.cowlgrid(K); S = Skin(K, 'cowl'); S.fill(p['low'], 170, 0, .004, .012); up = (np.interp(x, [41, 130], [211, 216]) - y) / SC
    if not gaw: S.area(aa(up), p['top']); S.area(aa(-sdf(np.array([(66, 214), (131, 219.5), (131, 231)]) / SC, x / SC, y / SC)), p['navy']); S.area(aa(np.minimum(-up, .036 + up)), (242, 244, 244)); S.area(aa((np.interp(x, [44, 58, 130], [178, 193, 195]) - y) / SC), p['deck'], 70)
    else: S.area(aa((np.interp(x, [41, 130], [187, 190]) - y) / SC), p['navy']); S.area(aa((62 - x) / SC), p['navy']); S.area(aa((y - np.interp(x, [41, 130], [238, 246])) / SC), p['navy'])
    T_ = np.arctan2(y - Y.AX, l) * .5; m = x > 47; seam(S, (x - 61.3) / SC, T_, m, .03, .012); seam(S, (y - 218.5) / SC, x / SC, m, .03, .010); S.line((x - 126) / SC, .004, .3); S.rivets((x - 128) / SC, T_, .03, .0042, .2); S.rivets(l / SC - .006, x / SC, .03, .0042, .2, m)
    d = np.hypot(x - 95, (y - 258) * 1.25) / SC - .044; S.line(d, .005, .5, 2); S.rivets(d - .014, np.arctan2(y - 258, x - 95) * .05, .022, .004, .2); [S.line(np.hypot(x - a, y - b) / SC - .010, .003, .45) for a in (66, 122) for b in (200, 214, 224, 240)]
    if gaw: S.area(aa(-D([(50, 249), (66, 249), (66, 254), (50, 254)], x, y, 1)) * (l > 24) * (l < 40), (8, 8, 8), 10); d = D(rc(72, 126, 196, 238), x, y, 6); S.line(d, .004, .3)
    n = K.n('cowl', 5, 22); S.dirt(np.clip(np.exp(-(np.hypot(x - 100, y - 262) / 20) ** 2) * .30 + n * .012, 0, .4) * (x > 80), (48, 44, 40)); S.dirt(np.clip(.03 + n * .012, 0, .12), (96, 90, 80)); S.dirt(aa((44 - x) / SC) * .15, (70, 66, 60))


def discart(k, col, rim_, bolts=8, r0=.42, vent=True):
    _, _, w, h = K.reg[k]; y, x = np.mgrid[0:h, 0:w]; u, v = (x + .5) / w * 2 - 1, (y + .5) / h * 2 - 1; r = np.hypot(u, v) / .98; a = np.arctan2(v, u); S = Skin(K, k); S.fill(rim_, 140, 0, .01, .02); S.area(np.clip((.875 - r) * 60, 0, 1), col, 150)
    for q in (.875, .24, .46): S.line((r - q) * .18, .003, .45, 1.6)
    S.rivets((r - .80) * .18, a * .145, .145 * 2 * math.pi / 24, .0035, .3); S.rivets((r - .32) * .18, a * .058, .058 * 2 * math.pi / bolts, .006, .4); S.area(np.clip((.14 - r) * 60, 0, 1), (168, 168, 164), 150, 120)
    if vent: d = np.hypot(u - .42, v - .42); S.area(np.clip((.075 - d) * 60, 0, 1), (14, 14, 14), 10)
    S.dirt(np.clip(K.n(k, 7) * .10 + .06 + .10 * (r > .8), 0, .3), (96, 84, 66))


def tex(v):
    p = PAL[v]; K.name = K.nml = v; K.bind(); K.alpha[:] = 255; K.rel[:] = 0; K.metal[:] = 0; gaw = v != 'yak12a'
    if 'cabin' not in CACHE: KC.bind(); Q.paint_cabin(KC); CACHE['cabin'] = 1; K.bind()
    for k, c, g, me in (('beige', (206, 188, 162), 90, 0), ('rubber', (30, 30, 30), 40, 0), ('dark', (17, 17, 17), 8, 0), ('main_s', p['wing'], 140, 0), ('alu_s', (164, 167, 168), 140, 160), ('lred', (176, 24, 20), 230, 0), ('lgrn', (24, 128, 66), 230, 0), ('lwht', (226, 226, 214), 230, 0), ('lampg', (214, 216, 210), 240, 40), ('frame', p['frame'], 140, 0), ('inner', (92, 96, 92), 40, 0), ('white', (232, 234, 234), 140, 0), ('soot', (24, 22, 21), 8, 0), ('vane', p['vane'], 120, 0), ('strap', (176, 176, 60), 60, 0), ('hubcap', p['cap'], 200, 0), ('gear_s', p['gear'], 140, 0), ('rocker', (32, 33, 34), 130, 0)): K.fill(k, c, g, me, .008, .02)
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((196, 208, 214), (150, 164, 172), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 46; K.cut(K.gloss, 'glass')[:] = 242
    q = K.cut(K.rgb, 'vane'); q[:] *= np.linspace(1.12, .72, q.shape[0])[:, None, None]; q = K.cut(K.rgb, 'lampg'); q[:] *= np.linspace(.75, 1.15, q.shape[1])[None, :, None]
    for k, c, r, me in (('steel', (152, 154, 153), 2.0, 150), ('black', (27, 28, 29), 3.0, 0), ('main', p['navy'] if gaw else p['gear'], 2.8, 0), ('strut', p['strut'], 3.0, 0), ('alu', (164, 167, 167), 3.2, 140), ('gear', p['gear'], 2.7, 0), ('burnt', (148, 142, 132), 2.4, 110), ('cuff', p['low'] if not gaw else p['strut'], 3, 0)): K.paint(k, c, r, .015, 125, me) if k in ('steel', 'black', 'burnt') else K.fill(k, c, 135, me, .005, .010)
    K.fill('fire', (196, 196, 188), 70, 0, .01, .04); K.lines('fire', (.2, .5, .8), (.25, .6), 2, .7, 1.5, 8); K.blend('fire', np.clip(K.n('fire', 9) * .3 - .05, 0, .5), (70, 60, 48)); K.fill('crank', (66, 70, 72), 110, 0, .02, .05); K.fill('fins', (54, 55, 55), 70, 60, .03, .06); K.fill('oil', (92, 62, 40), 170, 0, .01, .06); K.fill('grille', (54, 56, 56), 60, 60); _, _, w, h = K.reg['grille']; K.lines('grille', np.arange(.02, 1, .03), np.arange(.04, 1, .055), 1, .45, 1.5)
    K.fill('belly', p['deck'] if gaw else (176, 182, 186), 130, 0, .006, .03); K.lines('belly', (.06, .5, .95), (.25, .75), 1, .65, 1.4, 6); K.blend('belly', np.clip(K.n('belly', 6, 20) * .15 + .08, 0, .4), (56, 50, 44))
    S = Skin(K, 'leg'); S.fill(p['gear'], 150, 0, .006, .02); _, _, w, h = K.reg['leg']; u, z = np.meshgrid((np.arange(w) + .5) / w, (np.arange(h) + .5) / h); [S.line((z - q) * .4, .003, .35, 1.4) for q in (.12, .86)]; [S.rivets((z - q) * .4, u, .034, .004, .2) for q in (.16, .82)]; [S.rivets((u - q), z * .4, .034, .004, .2) for q in (.04, .93)]; S.dirt(np.clip((u - .72) * .8 + K.n('leg', 8) * .06, 0, .3), (118, 104, 84))
    K.fill('tread', (36, 36, 35), 26, 0, .03, .05); _, _, w, h = K.reg['tread']; q = K.cut(K.rel, 'tread'); [q.__setitem__((slice(None), slice(int(w * a), int(w * a) + 3)), -2.4) for a in (.40, .455, .5, .545, .60)]; e = np.abs(np.linspace(-1, 1, w)); K.blend('tread', np.clip(1 - e * 2.6, 0, 1)[None] * .30 * np.ones((h, 1)), (104, 96, 84))
    discart('wheel', p['hub'], tuple(np.array(p['hub']) * .94) if not gaw else (36, 36, 36)); discart('wheelb', p['hub'], (150, 150, 146) if not gaw else (40, 40, 40), 10, vent=False); discart('twheel', (142, 142, 138), (120, 120, 116), 6, vent=False)
    S = Skin(K, 'blade'); S.fill(p['prop'], 130, 0, .006, .02); _, _, w, h = K.reg['blade']; u, z = np.meshgrid((np.arange(w) + .5) / w, (np.arange(h) + .5) / h); S.area(np.clip((u - .895) * 300, 0, 1) * gaw, (34, 34, 34)); S.area(np.clip((u - .915) * 300, 0, 1), p['tip']); S.area(np.clip((z - .90) * 60, 0, 1) * (u > .3), (120, 122, 122), 120, 120); S.rivets((z - .84) * .2, u * 1.37, .035, .0035, .35, u > .3); S.rivets((z - .16) * .2, u * 1.37, .04, .003, .12, u > .3); S.dirt(np.clip(K.n('blade', 3, 30) * .05 + .03 + .12 * (z > .86), 0, .25), (92, 88, 80))
    if gaw: S = Skin(K, 'plate'); S.fill(p['low'], 150, 0, .004, .007); _, _, w, h = K.reg['plate']; u, z = np.meshgrid((np.arange(w) + .5) / w - .5, .5 - (np.arange(h) + .5) / h); r = (np.abs(u / .492) ** 2.35 + np.abs(z / .47) ** 2.35) ** (1 / 2.35); a = np.arctan2(z / .47, u / .492); S.area(np.clip((r - .80 - .24 * (lambda q: q * q * (3 - 2 * q))(np.interp(a, [-math.pi, -1.7, -.2, 1.9, 3.1, math.pi], [1, 1, 0, 0, 1, 1]))) * 60, 0, 1), p['navy']); S.line((r - .93) * .4, .003, .3); S.rivets((r - .90) * .4, u * 2.4, .04, .004, .16); S.dirt(np.clip(K.n('plate', 20) * .03 + .02, 0, .1), (112, 104, 88))
    else: K.fill('plate', p['wing'], 140)
    Q.copy_cabin(KC, K); tex_fus(v, p); tex_wing(v, p); tex_tail(v, p); tex_cowl(v, p); K.save()


# ================================================================ збірка
def parts(v, cabin=True, eng=True):
    """усі частини у лінії польоту: Parts із сітками, склом і осями"""
    gaw = v != 'yak12a'; P = Y.Parts(); Y.fuselage(P, F[v], gaw); Y.wing(P, W[v], gaw); Y.tail(P, T[v], FN[v], gaw); Y.struts(P, W[v], F[v], gaw); Y.cowl(P, gaw); Y.prop(P); Y.gear(P, gaw); Y.fittings(P, W[v], F[v], gaw)
    if eng: Y.engine(P)
    if cabin: Q.interior(P, F[v], gaw)
    return P


def merged(v):
    P = parts(v); m, g = Mesh(), Mesh()
    for a, b in P.d.values(): m.tris += a.tris; g.tris += b.tris
    return stand([Z.tidy(m), Z.tidy(g)], Y.Yk(500))


def export(v, lods):
    def get(i):
        if (v, Z.LOW) not in CACHE: CACHE[v, Z.LOW] = merged(v)
        return CACHE[v, Z.LOW][i].tris
    K.name = K.nml = v; K.export('aircraft/' + v, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


LODS = ((False, 0, 250), (True, 250, 4000))
if __name__ == '__main__':
    for v in sys.argv[2:] or ('yak12a', 'pzl101_gawron'): tex(v); export(v, LODS)
