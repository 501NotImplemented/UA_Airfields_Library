"""Геометрія Як-12А та PZL-101 Gawron окремими частинами (рулі, закрилки, передкрилки, двері, колеса, гвинт, штурвал) у польотному положенні; кожна частина має точку й вісь повороту.

Розміри знято з креслення Kaboldy «Yakovlev Yak-12 3-view line drawing» (Wikimedia Commons, CC BY-SA 3.0): x - уздовж літака від носа, y - униз, l - від площини симетрії, пікселі, 92,7 px = 1 м.
Вузли - за фото справжніх машин (перелік у make_yak12.py). Осі моделі: x праворуч, y ніс, z вгору; нуль - під 25 % САХ на землі в лінії польоту."""
import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box as sbox
from shapely.ops import unary_union

import make_skp11 as Z
from asset_kit import Mesh, face, sheet, turn
from airframe import blade, smooth
from hd_surface import Foil, Shell, clark, dens, emit, loft, patch, rim, rings, ringmap, rnd, strip, uvv
from make_stand_equipment import box, pipe

SC, X0, G0 = 92.7, 233., 375.5
Yk = lambda x: (X0 - np.asarray(x, float)) / SC
Hk = lambda y: (G0 - np.asarray(y, float)) / SC
V3 = lambda x, y, l=0.: np.array([l / SC, (X0 - x) / SC, (G0 - y) / SC])
pl = lambda pts: (lambda A: lambda q: np.interp(q, A[:, 0], A[:, 1]))(np.array(sorted(pts), float))
MID = (.5, .5)
sw = lambda k: Z.uv(k, *MID)
AX = 220.5                                                                                   # вісь двигуна


def shell(rows, key): return Shell([(Yk(x), Hk(yb), Hk(y1), w1 / SC, Hk(y2), w2 / SC, Hk(yt), nb, nt) for x, yb, y1, w1, y2, w2, yt, nb, nt in rows], key)


NOSE = [(100, 266, 253, 43, 207, 43.5, 181, 3, 2.1), (128, 271.5, 257, 49.6, 205.5, 49.6, 175, 3, 2.1), (131, 272, 257.5, 50, 205, 50, 174.5, 3, 2.1), (165, 274, 262, 55, 203, 55, 174.5, 3.4, 2.1), (190, 275.5, 262, 57, 200, 57.2, 174.5, 3.6, 2.1), (205, 276.5, 262, 57.5, 199.5, 57.5, 174.5, 3.6, 2.1), (220, 277, 262, 57.5, 199, 57.5, 174.5, 3.6, 2.1)]
CAB = [(204, 276.5, 262, 57.5, 131, 57.5, 125, 3.6, 3), (222, 277, 262, 57.5, 130, 57.5, 124, 3.6, 3), (250, 276.5, 262, 57.5, 130, 57.5, 123.5, 3.6, 3), (300, 273, 259, 57.5, 136, 57.4, 126.5, 3.4, 2.8), (322, 270.5, 257, 57, 141, 57, 129, 3.2, 2.4), (345, 268, 254, 55.8, 147, 55.8, 134.5, 3, 2), (368, 266, 251, 53.6, 156, 53.6, 141, 2.8, 1.8), (390, 263.3, 246.5, 51.4, 165, 51.4, 146, 2.6, 1.6), (407, 261.5, 243.5, 49.6, 170, 49.6, 149, 2.5, 1.55),
       (490, 249.6, 234, 41.8, 169.4, 41.8, 151.3, 2.4, 1.55), (560, 239, 225.5, 35.1, 169, 35.1, 153.5, 2.3, 1.55), (640, 227.6, 216, 27.5, 168.2, 27.5, 155.3, 2.2, 1.6), (704, 218.5, 209, 21.5, 167.6, 21.5, 157, 2.2, 1.7), (740, 213.4, 206, 17.6, 167.3, 17.6, 158, 2.2, 1.8), (770, 209, 203, 11.8, 167, 11.8, 158.8, 2.2, 1.9), (790, 206.3, 201, 6.6, 167, 6.6, 159.5, 2.2, 2)]
GCAB = [(204, 276.5, 262, 57.5, 131, 57.5, 125, 3.6, 3), (222, 277, 262, 57.5, 130, 57.5, 124, 3.6, 3), (300, 273, 259, 57.5, 134, 57.4, 122, 3.4, 2.6), (345, 268.5, 254, 57, 137, 55.5, 121, 3, 2.2), (390, 264, 247, 53.5, 143, 51, 124, 2.8, 2), (440, 258, 241, 48.5, 153, 45.5, 132.5, 2.6, 1.8), (500, 249, 233.5, 42, 163, 39, 144.5, 2.4, 1.7), (560, 239, 225.5, 35.5, 167.5, 34, 151.5, 2.3, 1.6),
        (640, 227.6, 216, 27.5, 168.2, 27.5, 155.3, 2.2, 1.6), (704, 218.5, 209, 21.5, 167.6, 21.5, 157, 2.2, 1.7), (740, 213.4, 206, 17.6, 167.3, 17.6, 158, 2.2, 1.8), (770, 209, 203, 11.8, 167, 11.8, 158.8, 2.2, 1.9), (790, 206.3, 201, 6.6, 167, 6.6, 159.5, 2.2, 2)]
XA, XB = 100., 790.                                                                           # межі розгортки фюзеляжу


class Fuse:
    """ніс і кабіна з хвостом на спільній розгортці: до x = 205 - ніс, далі - кабіна"""
    def __init__(self, cab): self.A, self.B = shell(NOSE, 'fusR'), shell(cab, 'fusR')

    def body(self, x): return self.A if x < 205 else self.B

    def uv(self, side): k = 'fusR' if side > 0 else 'fusL'; return lambda y, t, P: uvv(k, (y - Yk(XB)) / (Yk(XA) - Yk(XB)), t)

    def poly(self, pts, r=0., b=None, d=4.):
        b = b or self.B; p = rnd(pts, r) if not isinstance(pts, Polygon) else pts; return ringmap(dens(p, d), lambda x, y: (Yk(x), b.t(Yk(x), Hk(y))))

    def grid(self, kit, key):
        """пікселі ділянки у координатах креслення: x, y, l та параметр t"""
        _, _, w, h = kit.reg[key]; u = (np.arange(w) + .5) / w; Y = Yk(XB) + u * (Yk(XA) - Yk(XB)); n = int((Y < Yk(205)).sum()); T = 1 - (np.arange(h) + .5) / h; P = np.concatenate([b.pos(*np.meshgrid(q, T)) for b, q in ((self.B, Y[:n]), (self.A, Y[n:]))], 1); return X0 - P[..., 1] * SC, G0 - P[..., 2] * SC, P[..., 0] * SC, np.meshgrid(Y, T)[1]

    def top(self, x, l):
        """висота верху корпусу носа над точкою (x, l), px креслення"""
        x, l = np.broadcast_arrays(np.asarray(x, float), np.asarray(l, float)); T = np.linspace(.45, 1, 260); P = self.A.pos(*np.meshgrid(Yk(x.ravel()), T, indexing='ij')); return np.array([G0 - SC * np.interp(-q / SC, -p[:, 0], p[:, 2]) for p, q in zip(P, l.ravel())]).reshape(x.shape)


# ---------------------------------------------------------------- несучі поверхні
def wing12a():
    tip = [(561.5, 188), (568.5, 190), (574.5, 196), (580, 210), (583, 228), (584, 244)]; lead = pl([(57.5, 209), (58.3, 201), (60, 195), (62.5, 191), (66.5, 188.2), (72, 188)] + tip); trail = pl([(57.5, 368.5), (325, 368.5), (567.5, 325), (571, 321), (575, 312), (578.5, 300), (582, 270), (584, 246)])
    ch = pl([(57.5, 181), (325, 181), (584, 134.4)]); k = lambda s: np.sqrt(np.clip(1 - (np.maximum(s - 552, 0) / 32.4) ** 2, 0, 1))
    def off(s, c, side): t = ch(s) * 1.03; mid = .045 * t; x = lead(s) + (trail(s) - lead(s)) * c; return G0 - (149.5 - .0393 * (s - 57.5)) - .021 * (x - 278) + mid + k(s) * (clark(c, side) * t - mid)
    f = Foil(lead, trail, off, lambda s, x, h: np.stack(np.broadcast_arrays(s / SC, (X0 - x) / SC, h / SC), -1), 'wtop', 'wbot', (57.5, 584.5), (186, 370)); f.hinge = {'flap': lambda s: np.full_like(np.asarray(s, float), 331.5), 'ail': lambda s: 331.5 - (np.asarray(s, float) - 325.5) * .1553}
    f.sp = dict(flap=(58.6, 324.4), ail=(325.6, 567.), slat=(324.4, 552.4, 209.5), box=lambda s: np.interp(s, [57, 160, 270, 325, 560], [301, 280, 258, 256, 240])); return f


def wing101():
    """прямокутне крило Gawron: щілина й передкрилок по всьому розмаху, похилі закінцівки обрізані шайбами"""
    lead = pl([(57.5, 209), (58.3, 201), (60, 195), (62.5, 191), (66.5, 188.2), (72, 188), (584.5, 188)]); trail = pl([(57.5, 368.5), (584.5, 368.5)])
    def off(s, c, side): t = 181 * 1.03; x = 188 + 180.5 * c; return G0 - (149.5 - .030 * (s - 57.5)) - .021 * (x - 278) + clark(c, side) * t
    f = Foil(lead, trail, off, lambda s, x, h: np.stack(np.broadcast_arrays(s / SC, (X0 - x) / SC, h / SC), -1), 'wtop', 'wbot', (57.5, 584.5), (186, 370)); h = lambda s: np.full_like(np.asarray(s, float), 324.); f.hinge = {'flap': h, 'ail': h}
    f.sp = dict(flap=(58.6, 318.), ail=(319.2, 561.), slat=(92., 580., 212.), box=lambda s: np.full_like(np.asarray(s, float), 236.)); return f


def stab12a():
    lead = pl([(6, 691), (7.5, 694), (10, 697.5), (14, 700.5), (19, 703), (24.5, 705.2), (170.5, 746), (174, 748.5), (178, 752.5), (182, 758), (185, 765.5), (186.6, 774)]); trail = pl([(6, 789), (9, 790), (26, 842), (28, 846), (31, 850), (40, 853), (50, 855), (62, 855.2), (75, 853.5), (88, 850), (170.5, 824), (175, 819.5), (179, 813), (183, 801), (185.5, 788), (186.6, 778)])
    ch = pl([(6, 153), (60, 142), (170, 82), (187, 70)]); k = lambda s: np.sqrt(np.clip(1 - (np.maximum(s - 168, 0) / 19) ** 2, 0, 1))
    off = lambda s, c, side: G0 - 160.6 + side * np.maximum(k(s) * ch(s) * .044 * naca(np.clip((lead(s) + (trail(s) - lead(s)) * c - lead(s)) / ch(s), 0, 1)), .12)
    f = Foil(lead, trail, off, lambda s, x, h: np.stack(np.broadcast_arrays(s / SC, (X0 - x) / SC, h / SC), -1), 'stt', 'stb', (6, 187), (689, 857)); f.hinge = lambda s: np.full_like(np.asarray(s, float), 777.); f.tab = (30.5, 82.5, 836.); f.cut = [(7, 700), (7, 789.2), (26, 842.5), (26, 860), (190, 860), (190, 680), (7, 680)]; return f


def naca(c):
    from hd_surface import naca4
    return np.maximum(naca4(c), .0) / .5


def stab101():
    """горизонтальне оперення Gawron: прямокутне, з роговою компенсацією на кінцях руля висоти"""
    lead = pl([(6, 700), (12, 702), (150, 716), (164, 722), (168, 727), (171, 742), (171.5, 742), (172, 714), (181, 713), (186, 718), (188, 732)]); trail = pl([(6, 790), (9, 791), (22, 824), (30, 828), (165, 822), (178, 814), (185, 800), (188, 780)])
    ch = pl([(6, 125), (188, 108)]); k = lambda s: np.sqrt(np.clip(1 - (np.maximum(s - 172, 0) / 16.2) ** 2, 0, 1))
    off = lambda s, c, side: G0 - 160.6 + side * np.maximum(k(s) * ch(s) * .048 * naca(np.clip((lead(s) + (trail(s) - lead(s)) * c - np.where(np.asarray(s) > 171.6, lead(s), np.minimum(lead(s), 702))) / ch(s), 0, 1)), .12)
    f = Foil(lead, trail, off, lambda s, x, h: np.stack(np.broadcast_arrays(s / SC, (X0 - x) / SC, h / SC), -1), 'stt', 'stb', (6, 188.2), (689, 857)); f.hinge = lambda s: np.full_like(np.asarray(s, float), 757.); f.tab = (24., 92., 812.); f.cut = [(7, 680), (7, 789.5), (23, 830), (23, 860), (192, 860), (192, 680)]; return f


def finfoil(LE, TE, T, hx):
    """кіль і кермо: s - висота над землею в пікселях; LE, TE - [(y, x)]"""
    lead, trail, th = ((lambda A: lambda s_: smooth(A[:, 0], A[:, 1], np.clip(s_, A[0, 0], A[-1, 0])))(np.array(sorted((G0 - y, x) for y, x in q), float)) for q in (LE, TE, T))
    def off(s, c, side): a = lead(s); x = a + (trail(s) - a) * c; q = np.clip((x - a) / np.maximum(hx - a, 1e-6) / .7, 0, 1); r = np.clip((x - hx) / np.maximum(trail(s) - hx, 1e-6), 0, 1); return side * np.where(x <= hx, np.maximum(th(s) * np.sqrt(np.clip(1 - (1 - q) ** 2, 0, 1)), .0), th(s) * (1 - r ** 1.15) + .35 * r)
    f = Foil(lead, trail, off, lambda s, x, h: np.stack(np.broadcast_arrays(h / SC, (X0 - x) / SC, s / SC), -1), 'fin', 'fin', (G0 - 208, G0 - 10), (586, 858)); f.hinge = lambda s: np.full_like(np.asarray(s, float), float(hx)); f.hx = hx; f.ybot, f.ytop = max(y for y, _ in TE), min(y for y, _ in LE); return f


def fin12a(): return finfoil([(208, 590), (155, 590), (153.8, 600), (152.4, 613), (150, 630), (146, 647), (141, 660), (133, 680), (127, 690), (118, 700), (107, 708), (95, 713.5), (80, 720), (55, 730), (36, 738), (28, 745), (21, 755), (17.5, 764), (16, 771), (15.5, 776)], [(206.4, 791.5), (206, 794), (204, 808), (198, 825), (186, 840), (172, 850), (157, 855), (140, 855.5), (115, 853), (90, 848), (60, 836), (38, 820), (28, 809), (22, 800), (18.5, 791.5), (16.5, 783), (15.5, 777)], [(208, 6.4), (100, 6.4), (60, 5.6), (30, 4.2), (20, 2.6), (15.5, .4)], 790.5)


def fin101(): return finfoil([(208, 590), (155, 590), (153, 610), (150.5, 640), (146, 672), (140, 690), (130, 703), (118, 712), (100, 721), (70, 732), (40, 744), (22, 754), (12, 765), (10.5, 772), (10.2, 777)], [(208.4, 791.5), (207, 803), (200, 818), (186, 830), (168, 837), (140, 842), (110, 842), (80, 838), (50, 829), (30, 818), (18, 806), (12.5, 793), (10.8, 785), (10.2, 778)], [(208, 6.4), (100, 6.4), (60, 5.6), (30, 4.2), (18, 2.6), (10.2, .4)], 786.5)


# ---------------------------------------------------------------- набір частин
class Parts:
    """частини: назва -> (сітка, скло); info - точка повороту, вісь, опис руху"""
    def __init__(self): self.d, self.info = {}, {}

    def __call__(self, name, pivot=None, axis=None, **k):
        if name not in self.d: self.d[name] = (Mesh(), Mesh())
        if pivot is not None: self.info[name] = dict(pivot=np.asarray(pivot, float), axis=np.asarray(axis, float) / np.linalg.norm(axis), **k)
        return self.d[name]

    def low(self): return Z.LOW


lin = lambda a, b, d: np.linspace(a, b, max(2, int(math.ceil((b - a) / (d * (3 if Z.LOW else 1)))) + 1))
CC = lambda: Foil.C[[0, 3, 6, 9, 12, 15, 17, 19]] if Z.LOW else Foil.C
both = lambda pts, m: [np.asarray(p) * (m, 1, 1) for p in pts]


# ================================================================ фюзеляж
DOOR = [(205.4, 200), (206.8, 199.5), (217.6, 153.8), (302.6, 153.8), (302.6, 232), (292, 235.5), (226, 255.6), (205.4, 257.5)]
DWIN = [(213.4, 197.2), (213.4, 186), (221.6, 161.6), (295.6, 161.6), (295.6, 197.2)]
RWIN = [(308.6, 161), (320, 160.6), (340, 162.6), (360, 165.8), (377, 170.5), (374.5, 178), (352.5, 197.2), (308.6, 197.2)]
BAG = [(407, 170.8), (351, 219), (347.5, 238), (407, 243.4), (470, 237.4), (483, 225), (477, 216.5)]
GDOOR = [(205.4, 200), (206.8, 199.5), (216.6, 157), (263, 157), (263, 240), (252, 249), (226, 255.6), (205.4, 257.5)]
GDWIN = [(213.4, 197), (213.4, 188), (220.4, 162), (258.8, 162), (258.8, 197)]
GWIN = [(269, 162.5), (300, 163), (331, 166), (334, 170), (306, 197.5), (269, 198)]
SKY = (368, 402.5, 33.5)


def rounded_poly(pts, r): return rnd(pts, r)


def fuselage(p, F, gaw):
    m, g = p('fuselage'); A, B = F.A, F.B; lo = Z.LOW; T = np.linspace(0, 1, 15 if lo else 61); XS = [x for x in ((131, 165, 205, 222, 250, 300, 345, 368, 407, 490, 560, 640, 704, 740, 770, 790) if lo else sorted({*np.arange(104, 408, 8), *np.arange(408, 791, 13.6), 131, 205, 222, 368, 407, 740, 770, 785, 790}))]
    door, dwin, rwin = (GDOOR, GDWIN, GWIN) if gaw else (DOOR, DWIN, RWIN); dp, wp, rp, bp = rounded_poly(door, 9), rounded_poly(dwin, 6), rounded_poly(rwin, 5.5 if not gaw else 3), rounded_poly(BAG, 7); t = lambda b, x, y: float(b.t(np.array([Yk(x)]), np.array([Hk(y)]))[0]); ya = lambda x: float(Yk(x)); inn = lambda y, tt, P: uvv('inn', (X0 - P[:, 1] * SC - 186) / 224, (282 - (G0 - P[:, 2] * SC)) / 160)
    nose = dens(Polygon([(ya(XA), 0), (ya(205), 0), *[(ya(x), t(A, x, float(F.top(np.array([min(x, 204.9)]), np.array([41.5 + 15.9 * (x - 172) / 34.6]))[0]))) for x in np.linspace(205, 193, 7)], (ya(193), 1), (ya(XA), 1)]), .05)
    cab = dens(Polygon([(ya(790), 0), (ya(205), 0), (ya(205), t(B, 205, 199.6)), *[(ya(206.0 + 9.3 * q), t(B, 206.0 + 9.3 * q, 199.5 - 50.5 * q)) for q in np.linspace(0, 1, 9)], (ya(217.6), t(B, 218, 138)), (ya(217.6), 1), (ya(790), 1)]), .05); tl = lambda x, l: 1 - l * np.ones_like(x) / SC / np.array([b.line(np.array([Yk(v)]))[2][0, -1] for v, b in ((v, B) for v in np.atleast_1d(x))])
    sky = [] if gaw else [ringmap(dens(rnd([(SKY[0], -20), (SKY[1], -20), (SKY[1], SKY[2]), (SKY[0], SKY[2])], 7), 6), lambda x, l: (Yk(x), np.where(l <= 0, 1.01, tl(x, np.maximum(l, 0)))))]
    if gaw: sky = [ringmap(dens(rnd([(300, 5), (332, 5), (332, 38), (300, 38)], 3), 6), lambda x, l: (Yk(x), tl(x, l)))]
    for s in (1, -1):
        D, W, R = F.poly(dp), F.poly(wp), F.poly(rp); holes = [D, R, *sky]; bag = s < 0 and not gaw; BP = F.poly(bp) if bag else None; holes += [BP] if bag else []; YS = Yk(np.array(XS)); fa, fb, U = A.f(s), B.f(s), F.uv(s)
        patch(m, fa, nose, YS[(YS >= ya(205) - 1e-6)], T, U); patch(m, fb, cab.difference(unary_union(holes)), YS[YS <= ya(205) + 1e-6], T, U)
        for h in holes: [rim(m, fb, r, .030, sw('rubber' if h is D else 'beige')) for r in rings(h) if (r[:, 1] < .999).all()]
        zi = lambda a, b: [q for q in YS if ya(b) <= q <= ya(a)]; ci = sbox(ya(405), .02, ya(206), 1).intersection(cab); patch(m, fa, sbox(ya(205), .02, ya(150), t(A, 190, 197)).intersection(nose), [q for q in YS if ya(205) - 1e-6 <= q <= ya(150)] + [ya(150)], T, lambda y, tt, P_: np.broadcast_to(uvv('beige', .5, .5), (len(y), 2)), True, .012); patch(m, fb, ci.difference(unary_union(holes)), [ya(405), *zi(206, 405), ya(206)], T, inn, True, .032)
        gl = lambda P_, k='glass': [patch(g, fb, P_.buffer(.004), [*zi(200, 410), ya(200), ya(410)], T, lambda y, tt, Q: np.broadcast_to(uvv(k, .5, .5), (len(y), 2)), fl, ins) for fl, ins in ((False, .010), (True, .014))]; gl(R); [gl(q.intersection(sbox(-9, 0, 9, 1))) for q in sky]
        rubber(m, fb, R)
        # двері: окрема частина, шарнір на передній кромці
        dn = 'door_r' if s > 0 else 'door_l'; h0, h1 = V3(205.4, 206, 57.6 * s), V3(205.4, 250, 57.6 * s); dm, dg = p(dn, (h0 + h1) / 2, (0, 0, 1), move='door', side=s, rng=(0, 75)); ds = dp.buffer(-.32); DS = F.poly(ds); zy = [ya(200), *zi(200, 306), ya(306)]; patch(dm, fb, DS.difference(W), zy, T, U); patch(dm, fb, DS.difference(W), zy, T, inn, True, .030); [rim(dm, fb, r, .030, sw('rubber'), out=True) for r in rings(DS)]; [rim(dm, fb, r, .030, sw('beige')) for r in rings(W)]
        for fl, ins in ((False, .012), (True, .016)): patch(dg, fb, W.buffer(.004), zy, T, lambda y, tt, Q: np.broadcast_to(uvv('glass', .5, .5), (len(y), 2)), fl, ins)
        rubber(dm, fb, W)
        if not lo:
            a, b = ((259, 197), (264, 161.8)) if not gaw else ((238, 196), (242, 163.6)); pipe(dm, [V3(*a, 57.2 * s), V3(*b, 57.2 * s)], .008, 'alu', 6); q = door[3][0] - 9; handle(dm, q, 205, 57.6 * s, s); box(dm, *sorted((55.2 / SC * s, 52.6 / SC * s)), Yk(q + 2), Yk(q - 12), Hk(209.5), Hk(206), 'alu', .006)
            for y in (209, 247): box(m, *sorted((57.2 / SC * s, 58.4 / SC * s)), Yk(207), Yk(203.6), Hk(y + 2.4), Hk(y - 2.4), 'alu', .004)
            handle(m, 316 if not gaw else 300, 205, 57.55 * s, s)
        if bag:
            bm, _ = p('baggage_door', V3(407, 171, -49.6), (0, 1, 0), move='baggage', rng=(0, 100)); Q = F.poly(bp.buffer(-.3)); zz = [ya(345), *zi(345, 486), ya(486)]; patch(bm, fb, Q, zz, T, U); patch(bm, fb, Q, zz, T, lambda y, tt, P_: np.broadcast_to(uvv('beige', .5, .5), (len(y), 2)), True, .012); [rim(bm, fb, r, .012, sw('alu_s'), out=True) for r in rings(Q)]; well(m, fb, BP)
    # торець хвостової балки й силова перегородка за двигуном
    P = B.pos(np.full(40, Yk(789.9)), np.linspace(0, 1, 40)); [strip(m, P[::1] * (s, 1, 1), P * (0, 1, 1), (0, -1, 0), sw('dark')) for s in (1, -1)]
    P = A.pos(np.full(48, Yk(129)), np.linspace(0, 1, 48)); [strip(m, P * (s, 1, 1), P * (0, 1, 1), (0, 1, 0), None, *[np.stack([.5 + q[:, 0] * s * .8, .5 + (q[:, 2] - 1.6) * .8], -1) @ np.zeros((2, 2)) + uvv('fire', .5 + q[:, 0] * s * .85, .5 + (q[:, 2] - 1.63) * .85) for q in (P * (s, 1, 1) / np.array([s, 1, 1]), P * (0, 1, 1))]) for s in (1, -1)]
    windscreen(p, F, gaw)


def rubber(m, f, P_):
    """гумове ущільнення навколо скла: валик по контуру"""
    if Z.LOW: return
    for r in rings(P_):
        Q, N = f(r[:, 0], r[:, 1]); T = np.roll(Q, -1, 0) - np.roll(Q, 1, 0); B = np.cross(T, N); B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9); R = [np.array([q + N[i] * .0045 * math.sin(a) + B[i] * .0075 * math.cos(a) for i, q in enumerate(Q)]) for a in np.linspace(0, math.pi, 5)]; n = [N * math.sin(a) + B * math.cos(a) for a in np.linspace(0, math.pi, 5)]
        for i in range(4): strip(m, R[i], R[i + 1], (n[i], n[i + 1]), sw('rubber'), close=True)


def handle(m, x, y, l, s):
    """ручка: утоплена чашка й планка"""
    box(m, *sorted((l / SC, l / SC + .010 * s)), Yk(x + 4.2), Yk(x - 4.2), Hk(y + 1.5), Hk(y - 1.5), 'alu', .003); pipe(m, both([V3(x - 3, y, abs(l) + .8), V3(x - 3, y, abs(l) + 2.0), V3(x + 3, y, abs(l) + 2.0), V3(x + 3, y, abs(l) + .8)], s), .0045, 'steel', 6, bend=.008)


def well(m, f, P_):
    """багажна ніша за дверцятами: стінки вглиб"""
    for r in rings(P_): rim(m, f, r, .05, sw('beige'))
    n = 7; x0, x1 = 347, 483; U = ((0, 0), (1, 0), (1, 1), (0, 1)); face(m, [V3(x0, 244, -46), V3(x1, 238, -38), V3(x1, 238, 30), V3(x0, 244, 40)], (0, 0, 1), [Z.uv('carpet', *u) for u in U]); face(m, [V3(x0, 246, 34), V3(x1, 240, 27), V3(x1, 174, 27), V3(x0, 162, 34)], (-1, 0, 0), [Z.uv('ceil', *u) for u in U]); face(m, [V3(x1, 243, -36), V3(x1, 243, 27), V3(x1, 174, 27), V3(x1, 174, -38)], (0, 1, 0), [Z.uv('ceil', *u) for u in U])


def windscreen(p, F, gaw):
    """лобове скло з двох гнутих половин і двох кутових шибок у рамі"""
    m, g = p('fuselage'); lo = Z.LOW; Cx, Cy = (lambda b: np.interp(b, [0, .55, .78, .92, 1], [153, 189, 204, 212.5, 219])), (lambda b: smooth([0, .55, .78, .92, 1], [174.5, 141.5, 130.5, 126.3, 124.2], b)); K = lambda b: (np.interp(b, [0, .7, 1], [172, 205, 218.6]), np.interp(b, [0, .7, 1], [182.5, 149, 133.5]), np.interp(b, [0, .7, 1], [41.5, 51.8, 56.6])); L = lambda b: (206.6 + 12.2 * b, 199.5 - 66 * b, np.full_like(b, 57.5))
    la = np.linspace(0, 41.5, 40); dA = F.top(153 + 19 * la / 41.5, la); lq = np.linspace(0, 1, 40); dB = F.top(172 + 34.6 * lq, 41.5 + 15.9 * lq)
    def f1(side):
        def pos(a, b): kx, ky, kl = K(b); x = Cx(b) * (1 - a) + kx * a; y = Cy(b) * (1 - a) + ky * a; y = y + (np.interp(a * 41.5, la, dA) - (174.5 + 8 * a)) * (1 - b) ** 3; x = x - 3.2 * np.sin(np.pi * a) * np.clip(1 - b, 0, 1) * b * 2; y = y - 2.6 * np.sin(np.pi * np.minimum(a * 1.0, 1)) * b ** 4; return np.stack([kl * a, x, y], -1)
        return surf(pos, side)
    def f2(side):
        def pos(a, b): kx, ky, kl = K(b); ax, ay, al = L(b); x, y, l = kx * (1 - a) + ax * a, ky * (1 - a) + ay * a, kl * (1 - a) + al * a; y = y + (np.interp(a, lq, dB) - (182.5 + 17 * a)) * (1 - b) ** 3; return np.stack([l, x, y], -1)
        return surf(pos, side)
    n = 6 if lo else 18; G = np.linspace(0, 1, n); sq = sbox(0, 0, 1, 1); fr = lambda k: lambda a, b, P: np.broadcast_to(uvv(k, .5, .5), (len(a), 2))
    for s in (1, -1):
        for f, hole in ((f1(s), rnd([(.055, .075), (.935, .085), (.945, .955), (.055, .965)], .02)), (f2(s), rnd([(.13, .10), (.865, .075), (.80, .955), (.20, .955)], .02))):
            patch(m, f, dens(sq.difference(hole), .05), G, G, fr('frame')); patch(m, f, dens(sq.difference(hole), .05), G, G, fr('beige'), True, .022); [rim(m, f, r, .022, sw('beige')) for r in rings(hole)]
            for fl, ins in ((False, .008), (True, .012)): patch(g, f, dens(hole.buffer(.01), .05), G, G, fr('glass'), fl, ins)


def surf(pos, side):
    """поверхня з формули (l, x, y) у пікселях -> (P, N) з нормаллю назовні й угору"""
    q = lambda a, b: (lambda v: np.stack([v[..., 0] * side / SC, (X0 - v[..., 1]) / SC, (G0 - v[..., 2]) / SC], -1))(pos(a, b))
    def f(a, b): e = 1e-3; da = q(np.minimum(a + e, 1), b) - q(np.maximum(a - e, 0), b); db = q(a, np.minimum(b + e, 1)) - q(a, np.maximum(b - e, 0)); N = np.cross(da, db); N *= np.sign(N @ np.array([side * .5, 1, .6]))[:, None]; return q(a, b), N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return f


# ================================================================ крило
def wing(p, W, gaw):
    m, g = p('wing'); lo = Z.LOW; C = CC(); sp = W.sp; f0, f1 = sp['flap']; a0, a1 = sp['ail']; s0, s1, sx = sp['slat']; hf, ha = W.hinge['flap'], W.hinge['ail']; end = W.s[1] if gaw else 584.5
    SS = np.unique(np.r_[[57.5, 58.3, 60, 62.5, 66.5, 72], lin(72, 324.5, 29), lin(324.5, 552, 29), ([560, 568, 574, 578, 581, 583, 584.2] if not gaw else [560, 580, 584.5])])
    hinge = Polygon([(f0 - .8, 400), (f0 - .8, float(hf(f0))), (f1 + .5, float(hf(f1))), *[(s, float(ha(s))) for s in lin(f1 + .7, a1 + .6, 60)], (a1 + .6 - (9 if gaw else 0), 400)]); slat = lambda x: sbox(s0, 100, s1, x)
    for s in (1, -1):
        mir = s; U = {1: 0, -1: 0}; light = sbox(249.5, 100, 274.5, 196.8) if s < 0 and not gaw else None
        for side in (1, -1):
            cut = [hinge.buffer(.5 if side > 0 else 1.6), slat(sx if side > 0 else 191.5)] + ([light] if light else []); base = sbox(57.5, 100, end, 400).difference(unary_union(cut)); W.skin(m, base, SS, side, s, C)
        if light is not None:
            [W.skin(g, light, [249.5, 262, 274.5], side, s, C) for side in (1, -1)]; [W.skin(g, light, [249.5, 262, 274.5], side, s, C, .004, True) for side in (1, -1)]; W.wall(m, np.array([249.5, 274.5]), 196.8, s, sw('alu_s'), 1); c = W.at(np.array([262.]), np.array([194.]), 1, s)[0] * .5 + W.at(np.array([262.]), np.array([194.]), -1, s)[0] * .5
            [W.rib(m, q, 188.1, 196.8, s, (n, 0, 0), sw('alu_s'), 6) for q, n in ((249.5, 1), (274.5, -1))]; turn(m, [(.062, -.03), (.066, .004), (.058, .006), (.0, .014)], 'lampg', c - (0, .02, 0), (0, 1, 0), 20)
        # ніша передкрилка: заглиблений носок
        [W.skin(m, sbox(s0, 100, s1, sx + 1.5 if side > 0 else 193.5), SS, side, s, C, .020) for side in (1, -1)]; [W.rib(m, q, 188.2, sx, s, (n, 0, 0), sw('alu_s'), 8) for q, n in ((s0, 1), (s1, -1))]
        # ніші закрилка й елерона
        for a, b, h in ((f0 - .8, f1 + .5, hf), (f1 + .7, a1 + .6, ha)): W.wall(m, lin(a, b, 29), (lambda s_, h=h: h(s_) - 9), s, sw('dark'), -1); [W.skin(m, Polygon([(a, float(h(a)) - 9), (b, float(h(b)) - 9), (b, float(h(b)) + (1 if side > 0 else 0)), (a, float(h(a)) + (1 if side > 0 else 0))]), lin(a, b, 29), side, s, C, .003, True) for side in (1, -1)]
        W.rib(m, a1 + .6, float(ha(a1)) - 9, float(W.trail(a1 + .6)) - .3, s, (-1, 0, 0), sw('main_s'), 10)
        if gaw: W.rib(m, end, 188.2, 368.3, s, (1, 0, 0), sw('main_s'), 20)
        # рулі
        for nm, (a, b), h, mv in (('flap', (f0, f1), hf, 'flap'), ('aileron', (a0, a1), ha, 'aileron')):
            ha_, hb_ = [(W.at(np.array([q]), h(np.array([q])), 1, s)[0] + W.at(np.array([q]), h(np.array([q])), -1, s)[0]) / 2 for q in (a, b)]; ax = (hb_ - ha_) * (1 if s > 0 else -1); c, _ = p(nm + ('_r' if s > 0 else '_l'), (ha_ + hb_) / 2, ax, move=mv, side=s, rng=(0, 40) if nm == 'flap' else (-25, 20)); S = lin(a, b, 29); q = Polygon([(a, float(h(a))), (b, float(h(b))), (b - (10 if gaw and nm == 'aileron' else 0), 400), (a, 400)])
            [W.skin(c, q, S, side, s, C) for side in (1, -1)]; W.nose(c, S, h, s, sw('main_s'), 3 if lo else 8); [W.rib(c, e, float(h(e)), float(W.trail(e)) - .05, s, (n, 0, 0), sw('main_s'), 8) for e, n in ((a, -1), (b, 1)) if not (gaw and nm == 'aileron' and n > 0)]; W.wall(c, S, lambda q_: W.trail(q_) - .02, s, sw('main_s'), -1)
            if gaw and nm == 'aileron': u = np.linspace(0, 1, 9); W.rib(c, b, float(h(b)), 368.4, s, (1, -.1, 0), sw('main_s'), 9, line=lambda q_: b - 10 * q_ * (368.4 - 324) / 76)
            if not lo:
                for e in np.linspace(a + (b - a) * .10, b - (b - a) * .10, 3): bracket(m, c, W, e, float(h(e)), s)
        if not lo and not gaw: x = 347; e = np.array([442., 463.]); A = W.at(e, W.trail(e) - .3, 1, s); sheet(p('aileron_' + ('r' if s > 0 else 'l'))[0], [A[0], A[1], A[1] - (0, .045, .002), A[0] - (0, .045, .002)], (0, 0, 1), 'alu_s', .002)
        # передкрилок: тонка оболонка з внутрішньою стінкою; рух - уперед і вниз
        sm, _ = p('slat_' + ('r' if s > 0 else 'l'), W.at(np.array([(s0 + s1) / 2]), np.array([sx]), 1, s)[0], (1, 0, 0), move='slat', side=s, rng=(0, 1)); S = lin(s0 + .5, s1 - .5, 29); d = np.array([0, .055, -.012]) if gaw else np.zeros(3); q = Mesh()
        for side, x in ((1, sx - .6), (-1, 191)): W.skin(q, sbox(s0 + .5, 100, s1 - .5, x), S, side, s, C); W.skin(q, sbox(s0 + .5, 100, s1 - .5, x), S, side, s, C, .010, True)
        for side, x, n in ((1, sx - .6, (0, -1, .1)), (-1, 191, (0, -1, -.2))): a = W.at(S, x, side, s); N = W.f(side, s)(S, (x - W.lead(S)) / (W.trail(S) - W.lead(S)))[1]; strip(q, a, a - N * .010, n, sw('alu_s'))
        for e, n in ((s0 + .5, -1), (s1 - .5, 1)):
            for side, x in ((1, sx - .6), (-1, 191)): X = 188.02 + (x - 188.02) * np.linspace(0, 1, 9) ** 2; a = W.at(np.full(9, e), X, side, s); N = W.f(side, s)(np.full(9, e), (X - W.lead(np.full(9, e))) / (W.trail(np.full(9, e)) - W.lead(np.full(9, e))))[1]; strip(q, a, a - N * .010, (n * s, 0, 0), sw('alu_s'))
        sm.tris += [tuple((P + d, N, u) for P, N, u in t) for t in q.tris]
        if gaw:
            for e in lin(s0 + 14, s1 - 14, 80): a, b = W.at(np.array([e, e]), np.array([190., 206.]), 1, s); box(m, a[0] - .006, a[0] + .006, b[1], a[1] + .035, a[2] - .060, a[2] - .034, 'main', .002)
            endplate(p, W, s)
        if not lo:
            for e in ((66.5, 0),): pass
            fuel = W.at(np.array([150.]), np.array([226.]), 1, s)[0]; turn(m, [(.050, -.002), (.050, .006), (.044, .010), (.0, .011)], 'alu', fuel, (0, 0, 1), 20)
        lights(m, g, W, s, gaw)


def endplate(p, W, s):
    """кінцева шайба: витягнутий овал, нахилений носом догори"""
    m, _ = p('wing'); c = np.array([584.5 / SC * s, Yk(284), float(Hk(121))]); n = 18 if Z.LOW else 56; A = np.linspace(0, 2 * math.pi, n, endpoint=False); e = 2.35; u, v = np.sign(np.cos(A)) * np.abs(np.cos(A)) ** (2 / e) * 1.19, np.sign(np.sin(A)) * np.abs(np.sin(A)) ** (2 / e) * (.335 + .05 * np.cos(A)); th = math.radians(4.5); y, z = u * math.cos(th) - v * math.sin(th), u * math.sin(th) + v * math.cos(th)
    R = [np.stack([np.full(n, h * s), y * k, z * (1 - (1 - k) * 3 if k else 0)], -1) + c for h, k in ((-.004, 0), (-.004, .97), (.004, .994), (.016, 1.), (.030, .994), (.038, .97), (.038, 0))]; uu = np.stack([.5 + u / 2.42, .5 + v / .82], -1); K = [0, .97, .994, 1, .994, .97, 0]; loft(m, R, lambda i, j: tuple(uvv('plate', .5 + (uu[np.asarray(j) % n, 0] - .5) * np.array(K)[i], .5 + (uu[np.asarray(j) % n, 1] - .5) * np.array(K)[i]).T), hard=(1, 5))


def bracket(m, c, W, e, h, s):
    """кронштейн навішування руля під крилом"""
    a, b = W.at(np.array([e, e]), np.array([h - 12, h + 1.]), -1, s); P = [a + (0, 0, .002), b + (0, 0, .004), b + (0, -.004, -.034), b + (0, .022, -.036)]
    for q in (-.004, .004): face(m, [t + (q, 0, 0) for t in P], (math.copysign(1, q), 0, 0), [sw('main_s')] * 4)
    strip(m, [P[0] - (.004, 0, 0), P[3] - (.004, 0, 0), P[2] - (.004, 0, 0)], [P[0] + (.004, 0, 0), P[3] + (.004, 0, 0), P[2] + (.004, 0, 0)], (0, .3, -1), sw('main_s')); d = b + (0, 0, -.030); pipe(m, [d - (.012, 0, 0), d + (.012, 0, 0)], .006, 'steel', 6); a2 = W.at(np.array([e]), np.array([h + 10.]), -1, s)[0]; sheet(c, [d + (.007, 0, 0), d + (.007, 0, .034), a2 + (.007, 0, .004), a2 + (.007, 0, -.004)], (1, 0, 0), 'main_s', .004)


def lights(m, g, W, s, gaw):
    k = 'lgrn' if s > 0 else 'lred'
    if gaw: c = np.array([(584.5 / SC + .040) * s, Yk(176), float(Hk(110))]); ax = (0, 1, 0); turn(m, [(.012, -.045), (.020, -.02), (.022, .0), (.018, .025), (.008, .042), (.0, .045)], k, c, ax, 12)
    else: c = W.at(np.array([583.2]), np.array([231.]), 1, s)[0] * .5 + W.at(np.array([583.2]), np.array([231.]), -1, s)[0] * .5; turn(m, [(.026, -.015), (.025, .008), (.019, .024), (.010, .032), (.0, .034)], k, c, (s, 0, 0), 16)


# ================================================================ оперення
def tail(p, T, FN, gaw):
    lo = Z.LOW; C = CC(); H = 777. if not gaw else 757.; m, g = p('tail'); mark = 'stab'
    for s in (1, -1):
        base = Polygon(T.cut); hx = float(T.hinge(10)); S = np.unique(np.r_[[7, 8.5, 10, 14, 19, 24.5], lin(26, 168, 21), ([170.5, 172, 174, 176, 178, 180, 182, 183.5, 185, 185.8, 186.5] if not gaw else [171.2, 171.8, 176, 181, 185, 187.8])]); fx = base.intersection(sbox(0, 600, 190 if not gaw else 171.4, hx - .5))
        for side in (1, -1): T.skin(m, fx, S, side, s, C)
        S1 = S[(S > 7) & (S < (186 if not gaw else 171))]; T.wall(m, S1, lambda q: np.maximum(np.full_like(q, hx - 6), T.lead(q)), s, sw('dark'), -1)
        t0, t1, tx = T.tab; a, b = (T.at(np.array([12.]), np.array([hx]), 1, s)[0] + T.at(np.array([12.]), np.array([hx]), -1, s)[0]) / 2, None; a[0] = 0; e, _ = p('elevator_' + ('r' if s > 0 else 'l'), a, (1, 0, 0), move='elevator', side=s, rng=(-28, 22)); tabp = sbox(t0, tx, t1, 900); el = base.intersection(sbox(9 if not gaw else 9, hx + .3, 190, 900)).difference(tabp.buffer(.35))
        if gaw: el = el.union(base.intersection(sbox(171.9, 600, 190, 900)))
        for side in (1, -1): T.skin(e, el, S, side, s, C)
        S2 = S[(S >= 9.9) & (S < (186 if not gaw else 171.4))]; T.nose(e, S2, lambda q: np.full_like(q, hx + .3), s, sw('main_s'), 3 if lo else 8); T.wall(e, S2, lambda q: np.where((q > t0) & (q < t1), tx - .4, T.trail(q) - .02), s, sw('main_s'), -1); i0 = 10.; q = np.linspace(0, 1, 8); L = lambda k: i0 + k * (15.8 if not gaw else 12.)
        a_, b_ = (np.array([T.at(np.array([L(k)]), np.array([hx + .3 + k * ((842 if not gaw else 822) - hx)]), sd, s)[0] for k in q]) for sd in (1, -1)); strip(e, a_, b_, (-s, 0, 0), sw('main_s'))
        if gaw: S4 = S[S >= 171.9]; T.rib(e, 187.75, float(T.lead(187.75)) + .1, float(T.trail(187.75)) - .1, s, (1, 0, 0), sw('main_s'), 12); T.wall(e, S4, lambda q: T.trail(q) - .02, s, sw('main_s'), -1); T.rib(m, 171.35, float(T.lead(171.35)) + .1, hx - .6, s, (1, 0, 0), sw('main_s'), 12); T.rib(e, 171.9, 714.5, hx, s, (-1, 0, 0), sw('main_s'), 12)
        c = (T.at(np.array([(t0 + t1) / 2]), np.array([tx]), 1, s)[0] + T.at(np.array([(t0 + t1) / 2]), np.array([tx]), -1, s)[0]) / 2; tb, _ = p('elevator_tab_' + ('r' if s > 0 else 'l'), c, (1, 0, 0), move='tab', side=s, rng=(-15, 15), parent='elevator_' + ('r' if s > 0 else 'l')); S3 = lin(t0, t1, 13); [T.skin(tb, base.intersection(tabp), S3, side, s, C) for side in (1, -1)]; T.wall(tb, S3, tx, s, sw('main_s'), 1); T.wall(tb, S3, lambda q: T.trail(q) - .02, s, sw('main_s'), -1); [T.rib(tb, q, tx, float(T.trail(q)) - .05, s, (n, 0, 0), sw('main_s'), 4) for q, n in ((t0, -1), (t1, 1))]
        # підкоси стабілізатора
        d = 14 if gaw else 0; x1, x2 = 787 - d * 1.2, 773 - d
        if gaw: [pipe(m, [V3(758, 88, 5 * s), V3(q, 156, 96 * s)], .003, 'black', 5) for q in (722, 800 - 46)]; rod(m, V3(x2, 166.4, 90 * s), V3(x1, 200, 7 * s), .034, .018, 'strut')
        else: [rod(m, a, b, .018, .009, 'strut') for a, b in ((V3(x1, 74, 5.2 * s), V3(x2, 155, 90 * s)), (V3(x2, 166.4, 90 * s), V3(x1, 200, 7 * s)))]
        if not lo: [box(m, *sorted(((90 - 3) / SC * s, (90 + 3) / SC * s)), Yk(x2 + 3), Yk(x2 - 3), Hk(y + 1.4), Hk(y - 1.4), 'steel', .003) for y in (154.6, 166.8)]
    # кіль і кермо напряму
    fs = sw('main_s') if gaw else uvv('fin', .93, .96); hx = FN.hx; yb = 158.; S = np.unique(G0 - np.array([yb, 155, 153, 150, 146, 141, 137, 133, 130, 127, 122.5, 118, 112, 107, 101, 95, 87, 80, 67, 55, 45, 36, 32, 28, 24, 21, 19, 17.5, 16.6, FN.ytop + .4, FN.ytop + .05] if not lo else [yb, 153, 146, 133, 118, 95, 67, 36, 21, FN.ytop + .05])); q = sbox(G0 - yb, 500, G0 - FN.ytop, hx - .5); D = np.unique(np.r_[C, .5, .58, .64, .72])
    [FN.skin(m, q, S, side, 1, D) for side in (1, -1)]; FN.wall(m, S[S < G0 - 20], hx - 5, 1, sw('dark'), -1)
    a, b = V3(hx, 200), V3(hx, 30); r, _ = p('rudder', (a + b) / 2, (0, 0, 1), move='rudder', rng=(-28, 28)); SR = np.unique(G0 - np.array([FN.ybot - .1, 204, 198, 192, 186, 179, 172, 164, 157, 148, 140, 127, 115, 102, 90, 82, 75, 67, 60, 53, 47, 42, 38, 33, 28, 25, 22, 19.5, 18, FN.ytop + .8] if not lo else [FN.ybot - .1, 198, 186, 157, 115, 75, 38, 24, FN.ytop + .8])); SR = SR if lo else np.unique(np.r_[SR, (SR[1:] + SR[:-1]) / 2]); q = sbox(SR[0], hx + .3, SR[-1], 900); [FN.skin(r, q, SR, side, 1, D) for side in (1, -1)]; FN.nose(r, SR, lambda s: np.full_like(s, hx + .3), 1, fs, 3 if lo else 8, .9); FN.wall(r, SR, lambda s: FN.trail(s) - .02, 1, fs, -1)
    if not lo: turn(p('rudder')[0], [(.013, -.01), (.013, .012), (.009, .022), (.0, .026)], 'lwht', V3(float(FN.trail(G0 - 125)) - .4, 125), (0, -1, 0), 12); [pipe(m, [V3(hx + 2, 196, 6 * s), V3(hx + 4, 196, 17 * s)], .006, 'steel', 6) for s in (1, -1)]; [box(r, *sorted((6 / SC * s, 17 / SC * s)), Yk(hx + 5), Yk(hx + 2), Hk(197), Hk(195), 'steel', .003) for s in (1, -1)]


def rod(m, a, b, ch, th, key, n=12, long=(0, 1, 0)):
    """обтічний підкіс: хорда ch уздовж літака, товщина th"""
    a, b = np.asarray(a, float), np.asarray(b, float); d = (b - a) / np.linalg.norm(b - a); f = np.array(long, float); f -= d * (f @ d); f /= np.linalg.norm(f); u = np.cross(d, f); n = 6 if Z.LOW else n; A = np.linspace(0, 2 * math.pi, n, endpoint=False); L = np.linalg.norm(b - a); prof = [(ch * (.42 * math.cos(q) if math.cos(q) > 0 else .58 * math.cos(q)), th / 2 * math.sin(q) * (1 - .25 * min(math.cos(q), 0) * -1)) for q in A]; P = np.array([f * x + u * y for x, y in prof]); st = np.random.default_rng(int(L * 1000)).uniform(0, max(0, 1 - L / 4)); k = max(2, int(L / .6)); R = np.array([a + (b - a) * q + P for q in np.linspace(0, 1, k)]); loft(m, R, lambda i, j: tuple(uvv(key, st + np.asarray(i) / (k - 1) * L / 4, np.asarray(j) / n).T), side=1)
    for c, s in ((a, -1), (b, 1)): face(m, [c + q for q in P], d * s, [sw(key + '_s' if key + '_s' in Z.REG else key)] * n)


def struts(p, W, F, gaw):
    m, _ = p('wing'); lo = Z.LOW
    #                                                                                # зализ між крилом і дахом кабіни
    for s in (1, -1):
        X = np.r_[191.4, 192.6, 194.5, 197, 200, lin(205, 300, 12), 306, 312, 318, 323, 327.]; a = W.at(np.full(len(X), 61.), X, 1, s) + (0, 0, .0015); P = F.B.pos(*np.meshgrid(Yk(np.maximum(X, 204.5)), np.linspace(.5, 1, 200), indexing='ij')); b = np.stack([np.full(len(X), 46. / SC * s), a[:, 1], np.array([np.interp(-46. / SC, -r[:, 0], r[:, 2]) for r in P]) + .0015], -1); k = np.clip(np.minimum((X - 203) / 15, (327 - X) / 26), 0, 1)[:, None]; k = k * k * (3 - 2 * k); b = b * k + (a * (0, 1, 1) + np.array([58.6 / SC * s, 0, -.001])) * (1 - k); c = np.stack([np.full(len(X), 58.3 / SC * s), a[:, 1], np.minimum(a[:, 2], b[:, 2]) + .002], -1); q = np.linspace(0, 1, 4 if lo else 9)[:, None, None]; R = (1 - q) ** 2 * a + 2 * q * (1 - q) * c + q * q * b + np.sin(np.pi * q) * k * (0, 0, .007)
        loft(m, list(R), lambda i, j: tuple(uvv('frame', .5 + 0 * np.asarray(j), .5).T), close=False, auto=False, side=-s)
    for s in (1, -1):
        up = lambda x, l, d=0.: W.at(np.array([float(l)]), np.array([float(x)]), -1, s)[0] + (0, 0, d)
        if not gaw:
            A = np.linspace(0, 2 * math.pi, 8 if lo else 24, endpoint=False); a, b = V3(199, 262.5, 57 * s), up(246.5, 321, .012); rod(m, a, b, .112, .054, 'strut', 20); d = b - a; c = a + d * .625; rod(m, c + (0, .0, 0), up(222, float(abs(c[0]) * SC), .01), .034, .014, 'strut', 10)
            loft(m, [a + d / np.linalg.norm(d) * q + np.stack([.0 * A, w * np.cos(A) - .02 * (w - .058) / .09, h * np.sin(A)], -1) for q, w, h in ((-.03, .098, .044), (.02, .088, .040), (.07, .079, .0365), (.13, .071, .0335), (.20, .0635, .031), (.30, .0585, .029))], lambda i, j: tuple(uvv('cuff', .2 + .02 * np.asarray(i), np.asarray(j) / len(A)).T))
            if not lo: box(m, b[0] - .035, b[0] + .035, b[1] - .03, b[1] + .03, b[2] - .02, b[2] + .01, 'alu', .008); box(m, c[0] - .02, c[0] + .02, c[1] - .025, c[1] + .025, c[2] - .01, c[2] + .03, 'alu', .006)
        else:
            a = V3(196, 263, 57 * s); f, r = up(214, 330, .012), up(296, 330, .012); rod(m, a, f, .075, .036, 'strut', 16); rod(m, a - (0, .05, 0), r, .070, .034, 'strut', 16); q = .60; cf, cr = a + (f - a) * q, a + (r - a) * q; l = float(abs(cf[0]) * SC); [rod(m, *x, .030, .014, 'strut', 8) for x in ((cf, up(214, l, .01)), (cr, up(296, l, .01)), (cf, cr), (cf, up(214, l - 42, .01)), (cr, up(296, l - 42, .01)))]
            if not lo: [box(m, e[0] - .03, e[0] + .03, e[1] - .03, e[1] + .03, e[2] - .02, e[2] + .01, 'steel', .006) for e in (f, r)]


# ================================================================ капот, двигун, гвинт
def cowlrings(N):
    rows = [(49, 31.6, 31.6, 31.6, 2, 2), (45.5, 31.4, 31.4, 31.4, 2, 2), (43, 32.2, 32.2, 32.2, 2, 2), (41.4, 34.2, 34.2, 34, 2, 2), (41, 36.6, 36.6, 36, 2, 2), (41.7, 39.6, 39.6, 38, 2, 2), (43.6, 42.2, 42, 39.5, 2, 2.02), (47, 44.4, 44, 40.6, 2, 2.05), (51.5, 45.9, 45.4, 41.4, 2, 2.1), (56.5, 46.8, 46, 42.3, 2.02, 2.15), (61.3, 47.7, 46, 43.6, 2.03, 2.2), (75, 50.6, 46, 46.4, 2.05, 2.35), (95, 54.9, 46, 49, 2.08, 2.55), (112, 58.6, 46, 50.6, 2.1, 2.7), (130.5, 62.5, 46, 51.8, 2.12, 2.8)]
    R = []; q = np.linspace(-math.pi / 2, math.pi / 2, 400)
    for x, w, t, b, nt, nb in rows:
        n = np.where(q > 0, nt, nb); X = w * np.clip(np.cos(q), 0, 1) ** (2 / n); H = np.where(q > 0, t, b) * np.sign(q) * np.abs(np.sin(q)) ** (2 / n); L = np.r_[0, np.cumsum(np.hypot(np.diff(X), np.diff(H)))]; u = np.linspace(0, L[-1], N // 2 + 1); a, h = np.interp(u, L, X), np.interp(u, L, H); a[0] = a[-1] = 0; X, H = np.r_[a, -a[-2:0:-1]], np.r_[h, h[-2:0:-1]]; R.append(np.stack([X / SC, np.full(N, (X0 - x) / SC), (G0 - AX + H) / SC], -1))
    return np.array(R), rows


def cowlgrid(kit):
    """координати пікселів розгортки капота: x, y, l у пікселях креслення"""
    R, rows = cowlrings(400); d = np.linalg.norm(np.diff(R[:, 100], axis=0), axis=1); U = np.r_[0, np.cumsum(d)]; U /= U[-1]; _, _, w, h = kit.reg['cowl']; u = (np.arange(w) + .5) / w; v = 1 - (np.arange(h) + .5) / h; V = np.linspace(0, 1, 201); H = R[:, :201]; out = []
    for c in range(3): A = np.array([np.interp(u, U, H[:, j, c]) for j in range(201)]); out.append(np.array([np.interp(v, V, A[:, i]) for i in range(w)]).T)
    return X0 - out[1] * SC, G0 - out[2] * SC, out[0] * SC, U


def cowl(p, gaw):
    m, _ = p('cowl'); lo = Z.LOW; N = 24 if lo else 88; R, rows = cowlrings(N); d = np.linalg.norm(np.diff(cowlrings(400)[0][:, 100], axis=0), axis=1); U = np.r_[0, np.cumsum(d)] / d.sum(); k = [0, 2, 4, 6, 8, 10, 12, 14] if lo else range(len(rows)); R = R[list(k)]; U = U[list(k)]; v = lambda j: 1 - np.abs(1 - 2 * np.asarray(j) / N); loft(m, R, lambda i, j: tuple(uvv('cowl', U[i], v(j)).T))
    I = np.array([(r - (0, 0, Hk(AX))) * (.982, 1, .982) + (0, 0, Hk(AX)) for r in R[-(3 if lo else 6):]]); loft(m, I, lambda i, j: tuple(uvv('inner', np.full(np.shape(j), .5), .5).T), side=-1); strip(m, R[-1], I[-1], (0, -1, 0), sw('main_s'), close=True)
    # маслорадіатор під капотом
    K = [(55, 23, 262, 270), (57.5, 24.5, 261, 271.3), (70, 24.5, 262, 272.6), (110, 23, 266, 275.4), (140, 21, 270, 277.5), (155, 19.5, 270, 278), (159.5, 18.5, 271, 274)]; n = 8 if lo else 22; A = np.linspace(-math.pi / 2, math.pi / 2, n); sec = lambda w, a, b: [(np.sign(q) * abs(math.sin(q)) ** .5 * w, a + (b - a) * max(math.cos(q), 0) ** .35) for q in A]; kw = .46 if gaw else 1; K = [(x, w * kw, a, b) for x, w, a, b in K]; RR = [np.array([V3(x, y, l) for l, y in sec(w, a, b)]) for x, w, a, b in K]; loft(m, RR, lambda i, j: tuple(uvv('belly', np.asarray(i) / 6, np.asarray(j) / (n - 1)).T), close=False, side=1); RI = [np.array([V3(x, y, l) for l, y in sec(w - 1, a, b - 1)]) for x, w, a, b in K[:3]]; loft(m, RI, lambda i, j: tuple(uvv('inner', np.full(np.shape(j), .5), .5).T), close=False, side=-1); strip(m, RR[0], RI[0], (0, 1, 0), sw('main_s')); face(m, [V3(66, 262.5, -21 * kw), V3(66, 262.5, 21 * kw), V3(66, 270.6, 21 * kw), V3(66, 270.6, -21 * kw)], (0, 1, 0), [Z.uv('grille', *u) for u in ((0, 1), (1, 1), (1, 0), (0, 0))]); q = RR[-1]; strip(m, q, q * (1, 1, 0) + (0, 0, Hk(270)), (0, -1, 0), sw('dark'))
    for s in (1, -1):                                                                        # вихлопні патрубки (у Gawron не видно назовні)
        if gaw: break
        a, b = V3(92, 256, 27.5 * s), V3(105, 280.5, 27.5 * s); d = (b - a) / np.linalg.norm(b - a); pipe(m, [a, b], .033, 'burnt', 20, bend=0, caps=False); turn(m, [(.028, -.07), (.028, -.001), (.033, .0)], 'soot', b, d, 20) if lo else (turn(m, [(.033, -.012), (.0345, -.006), (.0345, .0), (.029, .0)], 'burnt', b, d, 20), inside(m, a + d * .12, b, .029, 'soot'))
        if not lo:
            for x in (48, 78.5, 108): e = np.interp(x, [r[0] for r in rows[4:]], [r[1] for r in rows[4:]]) + .2; box(m, *sorted((e / SC * s, (e + .55) / SC * s)), Yk(x + 1.5), Yk(x - 1.5), Hk(224), Hk(218.5), 'alu', .002)
    # жалюзі охолодження
    c = V3(46, AX); n = 18 if lo or gaw else 26; r0, r1 = 13.6 / SC, 31.8 / SC
    if gaw:                                                                                  # у Gawron жалюзі немає: видно картер, 18 трубок штовхачів і розтяжки кільця
        C = lambda r, a, x: V3(x, AX) + np.array([math.cos(a) * r, 0, math.sin(a) * r])
        for i in range(18):
            a = math.pi / 2 + 2 * math.pi * (i + .5) / 18; b, d = C(.165, a, 58), C(.352, a, 63); e = (d - b) / np.linalg.norm(d - b); pipe(m, [b, d], .0088, 'alu_s', 4 if lo else 12)
            if not lo: turn(m, [(.015, -.012), (.015, .010), (.0105, .018)], 'rocker', b, e, 12); turn(m, [(.0105, -.016), (.014, -.010), (.014, .014)], 'rocker', d, e, 12)
        for q in (90, 270):
            for k in (-1, 1): pipe(m, [C(.15, math.radians(q + 24 * k), 47), C(r1, math.radians(q + 2 * k), 48)], .007, 'black', 4 if lo else 8)
        if not lo:
            for i in range(9): a = math.pi / 2 + 2 * math.pi * i / 9 + .12; pipe(m, [C(.17, a, 60), C(.25, a + .16, 58), C(.33, a + .10, 62)], .0035, 'steel', 5, bend=.04)
    for i in range(0 if gaw else n):
        a = 2 * math.pi * i / n; e, t = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)]); y = np.array([0, 1., 0]); w0, w1 = r0 * math.pi / n * .92, r1 * math.pi / n * (1.0 if not gaw else .40); q = math.radians(17 if not gaw else 76); f = lambda r, w, h: c + e * r + (t * math.cos(q) + y * math.sin(q)) * w * h; nn = -t * math.sin(q) + y * math.cos(q); P = [f(r0, w0, -1), f(r1, w1, -1), f(r1, w1, 1), f(r0, w0, 1)]; sheet(m, P, nn, 'vane', .002)
    for a, b in ((12.6, 14.4), (30.6, 32.4))[gaw:]: turn(m, [(a / SC, .014), (b / SC, .014)] if False else [(b / SC, -.012), (b / SC, .010), (a / SC, .010), (a / SC, -.012)], 'vane', c, (0, 1, 0), 36)


def inside(m, a, b, r, key):
    """внутрішня поверхня труби"""
    a, b = np.asarray(a, float), np.asarray(b, float); d = (b - a) / np.linalg.norm(b - a); e = np.cross(d, (1, 0, 0)); e /= np.linalg.norm(e); f = np.cross(d, e); A = np.linspace(0, 2 * math.pi, 16, endpoint=False); q = np.array([e * math.cos(t) + f * math.sin(t) for t in A]); strip(m, a + q * r, b + q * r, -q, sw(key), close=True); face(m, [a + t * r for t in q], d, [sw(key)] * 16)


def engine(p):
    """АІ-14Р: дев'ять циліндрів, колектори, маслобак і рама за капотом"""
    m, _ = p('engine'); lo = Z.LOW; c = V3(72, AX); ax = (0, 1, 0)
    turn(m, [(.05, -.36), (.16, -.33), (.20, -.22), (.215, -.10), (.215, .09), (.19, .12), (.175, .20), (.13, .27), (.085, .31), (.06, .36), (.0, .36)], 'crank', c, ax, 12 if lo else 36)
    if lo: turn(m, [(.44, -.08), (.44, .08), (.2, .08)], 'fins', c, ax, 18); return
    for i in range(9):
        a = math.pi / 2 + 2 * math.pi * i / 9; e, t = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)]); y = np.array([0, 1., 0]); prof = [(.066, .20)]
        for k in range(9): r = .20 + .014 * k; prof += [(.066, r + .004), (.084, r + .005), (.084, r + .009), (.066, r + .010)]
        for k in range(7): r = .335 + .013 * k; prof += [(.074, r + .003), (.094 - .003 * max(k - 4, 0), r + .004), (.094 - .003 * max(k - 4, 0), r + .008), (.074, r + .009)]
        turn(m, prof + [(.05, .437), (.0, .44)], 'fins', c, e, 18, 25)
        for sgn in (1, -1):
            b = c + e * .415 + y * .052 * sgn; q = Mesh(); box(q, -.026, .026, -.045, .045, -.03, .032, 'rocker', .012); M = np.stack([t, y, e], 1); m.tris += [tuple((M @ P + b, M @ N, u) for P, N, u in tr) for tr in q.tris]
        for w in (-.028, .028): pipe(m, [c + e * .185 + y * .135 + t * w, c + e * .39 + y * .10 + t * w * 1.6], .009, 'black', 8)
        pipe(m, [c + e * .17 - y * .15 + t * .04, c + e * .26 - y * .19 + t * .05, c + e * .36 - y * .11 + t * .05], .020, 'black', 8, bend=.06)                # впускна труба
        pipe(m, [c + e * .385 - y * .07 - t * .03, c + e * .40 - y * .15 - t * .03, c + e * .35 - y * .235 - t * .02], .021, 'burnt', 8, bend=.04)
        pipe(m, [c + e * .40 + y * .03 + t * .07, c + e * .36 + y * .13 + t * .08, c + e * .22 + y * .17 + t * .05], .004, 'steel', 5, bend=.03)
    for s in (1, -1):                                                                        # вихлопний колектор півколом до патрубка
        A = np.linspace(math.radians(78), math.radians(-52), 14); pts = [c + np.array([math.cos(a) * .355 * s, -.245, math.sin(a) * .355]) for a in A]; pipe(m, pts + [V3(94, 254, 27.5 * s)], .031, 'burnt', 12, bend=.03)
        for z, l in ((192, 34), (250, 30)): pipe(m, [c + np.array([.15 * s, -.20, .12 if z < 220 else -.12]), V3(129, z, l * s)], .012, 'steel', 8); pipe(m, [c + np.array([.15 * s, -.20, -.12 if z < 220 else .12]), V3(129, z, l * s)], .012, 'steel', 8)
    q = V3(119, 190); turn(m, [(.05, -.27), (.105, -.262), (.12, -.24), (.12, .24), (.105, .262), (.05, .27), (.0, .27)], 'oil', q, (1, 0, 0), 24); [turn(m, [(.1215, -.018), (.123, -.016), (.123, .016), (.1215, .018)], 'strap', q + (x, 0, 0), (1, 0, 0), 24) for x in (-.15, .15)]; turn(m, [(.045, .10), (.045, .135), (.038, .145), (.0, .147)], 'black', q, (0, 0, 1), 18); b = V3(120, 222, 34); turn(m, [(.02, -.12), (.07, -.10), (.09, -.05), (.09, .05), (.07, .10), (.02, .12), (.0, .122)], 'black', b, (0, 0, 1), 20)


def prop(p):
    """двоплатевий В530-Д11 з противагами"""
    c = V3(31, AX); m, _ = p('propeller', c, (0, 1, 0), move='prop', rng=(0, 360)); lo = Z.LOW; R = 2.75 / 2
    turn(m, [(.050, -.16), (.050, -.075), (.066, -.070), (.066, .070), (.058, .080), (.058, .095)], 'steel', c, (0, 1, 0), 24); turn(m, [(.056, .09), (.060, .10), (.060, .135), (.050, .155), (.030, .168), (.0, .172)], 'hubcap', c, (0, 1, 0), 24)
    st = [(.105, .072, .070, 34), (.15, .075, .068, 34), (.18, .095, .058, 33.5), (.215, .135, .046, 32.5), (.26, .165, .038, 31), (.34, .186, .030, 28.5), (.45, .206, .024, 25), (.58, .216, .019, 21.5), (.70, .221, .0155, 19), (.82, .222, .012, 17), (.92, .220, .0095, 15.5), (.965, .214, .008, 15), (.988, .198, .0065, 14.7), (1.0, .160, .004, 14.5)]; st = st[::2] + [st[-1]] if lo else st
    for i in (0, 1):
        a = math.radians(158) + math.pi * i; e = np.array([math.cos(a), 0, math.sin(a)]); blade(m, R, 'blade', st, c, a, 14); turn(m, [(.058, .05), (.058, .085), (.066, .09), (.066, .125), (.050, .135), (.044, .165), (.036, .19)], 'steel', c, e, 24)
        if not lo:
            t = np.array([-math.sin(a), 0, math.cos(a)]); w = c + e * .108 + np.array([0, .075, 0]) + t * .035; pipe(m, [c + e * .108 + t * .045, w + (0, .02, 0), w + t * .02 + (0, .05, 0)], .012, 'steel', 8, bend=.02); turn(m, [(.022, -.02), (.026, -.014), (.026, .014), (.022, .02), (.0, .02)], 'steel', w + t * .02 + (0, .065, 0), t, 14)
            for k in range(6): q = 2 * math.pi * k / 6; turn(m, [(.007, .0), (.007, .008), (.0, .010)], 'steel', c + e * .118 + (t * math.cos(q) + np.array([0, 1, 0]) * math.sin(q)) * .064, t * math.cos(q) + np.array([0, 1, 0]) * math.sin(q), 6)


# ================================================================ шасі
def wheel(m, c, ax, r, w, key='wheel', back='wheelb', n=44, rk=.60):
    """колесо 595 x 185: шина з канавками, біле кільце обода, диск із ковпаком"""
    ax = np.asarray(ax, float); rim_ = r * rk; prof = [(rim_, -w * .36), (rim_ * 1.06, -w * .43), (r * .74, -w * .49), (r * .84, -w * .485), (r * .92, -w * .42), (r * .97, -w * .30), (r * .993, -w * .15), (r, 0), (r * .993, w * .15), (r * .97, w * .30), (r * .92, w * .42), (r * .84, w * .485), (r * .74, w * .49), (rim_ * 1.06, w * .43), (rim_, w * .36)]
    turn(m, prof, 'tread', c, ax, n, 60)
    for s, k in ((1, key), (-1, back)): D = [(rim_, .37), (rim_ * .985, .40), (rim_ * .90, .385), (rim_ * .87, .33), (rim_ * .84, .335), (rim_ * .45, .36), (rim_ * .24, .37), (rim_ * .20, .42), (rim_ * .12, .47), (0, .485)] if s > 0 else [(rim_, .37), (rim_ * .985, .40), (rim_ * .90, .385), (rim_ * .86, .20), (rim_ * .4, .18), (0, .18)]; dished(m, [(a, b * w) for a, b in D], k, c, ax * s, n, rim_)


def dished(m, prof, key, c, ax, n, R):
    """диск із радіальною розгорткою на картинку ділянки"""
    n = 12 if Z.LOW else n; c = np.asarray(c, float); ax = np.asarray(ax, float); ref = np.array([0, 0, 1.]); e1 = np.cross(ref, ax); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1); A = np.linspace(0, 2 * math.pi, n, endpoint=False); u = np.array([e1 * math.cos(a) + e2 * math.sin(a) for a in A]); rs = [q[0] for q in prof]; G = [c + u * r + ax * h for r, h in prof]; loft(m, G, lambda i, j: tuple(uvv(key, .5 + .49 * np.array(rs)[i] / R * np.cos(2 * np.pi * np.asarray(j) / n), .5 + .49 * np.array(rs)[i] / R * np.sin(2 * np.pi * np.asarray(j) / n)).T), side=1 if np.cross(u[1] - u[0], G[1][0] - G[0][0]) @ ax > 0 else -1, auto=False)


def gear(p, gaw):
    lo = Z.LOW; m, _ = p('gear')
    for s in (1, -1):
        cam = math.radians(8); ax = np.array([s * math.cos(cam), 0, -math.sin(cam) * 1]); c = V3(169.5, 347, 109 * s); w, _ = p('wheel_' + ('r' if s > 0 else 'l'), c, ax * s, move='wheel', side=s, rng=(0, 360)); wheel(w, c, ax, .3015, .19)
        # нога: пласка обтічна балка, ширша вгорі
        k = 5 if lo else 14; n = 8 if lo else 24; A = np.linspace(0, 2 * math.pi, n, endpoint=False); a, b = V3(0, 269, 51.5 * s), V3(0, 348, 93.5 * s); R = []
        d = (b - a) / np.linalg.norm(b - a); nn = np.cross(d, (0, 1, 0)); nn /= np.linalg.norm(nn)
        for q in np.linspace(0, 1, k): x0, x1 = 164.8 + .4 * q, 206 - 24.5 * min(q / .86, 1) ** .92; th = .030 - .006 * q; P = a + (b - a) * q; xm = (x0 + x1) / 2; h = (x1 - x0) / 2 / SC; R.append([P * (1, 0, 1) + np.array([0, Yk(xm) - h * np.sign(math.cos(t)) * abs(math.cos(t)) ** .8, 0]) + nn * th * np.sign(math.sin(t)) * abs(math.sin(t)) ** .9 * (.55 + .45 * (math.cos(t) < 0)) for t in A])
        loft(m, R, lambda i, j: tuple(uvv('leg', np.asarray(i) / (k - 1), np.abs(1 - 2 * np.asarray(j) / n)).T), side=1); face(m, R[-1], d, [sw('main_s')] * n)
        rod(m, V3(178, 349, 92 * s), V3(197, 275.5, 18 * s), .044, .036, 'gear' if gaw else 'strut', 12); hub = V3(169.5, 347, 98 * s)
        turn(m, [(.10, -.02), (.112, -.012), (.112, .018), (.05, .032), (.045, .075), (.0, .078)], 'gear_s', hub + ax * .015, -ax, 24)
        if not lo:
            pipe(m, [V3(171, 340, 92.2 * s), V3(168, 325, 84.2 * s), V3(168, 300, 71 * s), V3(168, 276, 58.5 * s)], .006, 'black', 6, bend=.04); box(m, *sorted((14 / SC * s, 22 / SC * s)), Yk(202), Yk(192), Hk(278), Hk(273), 'steel', .006); pipe(m, [hub + (0, -.10, .0), hub + (0, -.10, 0) - ax * .05], .012, 'steel', 8)
        # обтічник у корені ноги й підкоса
        T = np.linspace(-math.pi / 2, math.pi / 2, 5 if lo else 13); X = [(189.5 - 30.5 * math.cos(q), math.sin(q) ** .75 if 0 < q < 3.14 else 0.) for q in np.linspace(0, math.pi, 7 if lo else 19)]; RR = [[V3(x, 268 + 7.2 * math.sin(t) * e ** .8 * (1 if math.sin(t) > 0 else .85), (46.0 + 5.4 * min(1, e * 1.5) + 4.6 * e * abs(math.cos(t)) ** .6) * s) for t in T] for x, e in X]; loft(m, RR, lambda i, j: tuple(uvv('main_s', .5 + 0 * np.asarray(j), .5).T), close=False)
    # хвостове колесо на поворотній вилці
    c = V3(768, 229); piv = V3(758, 215); f, _ = p('tailwheel_fork', piv, (0, 0, 1), move='tailsteer', rng=(-30, 30)); w, _ = p('tailwheel', c, (1, 0, 0), move='tailwheel', rng=(0, 360), parent='tailwheel_fork'); wheel(w, c, (1, 0, 0), .160, .105, 'twheel', 'twheel', 32, .52)
    turn(m, [(.040, -.02), (.044, .0), (.044, .05), (.034, .06)], 'steel', V3(758, 214), (0, 0, 1), 18); turn(f, [(.030, -.01), (.036, .0), (.034, .03), (.0, .032)], 'steel', V3(758, 219), (0, 0, 1), 16)
    for s in (1, -1): rod(f, V3(758.5, 216.5, 3 * s), V3(767.5, 230, 6.4 * s), .050, .012, 'steel', 12); turn(f, [(.018, .0), (.018, .012), (.0, .016)], 'steel', c + (6.7 / SC * s, 0, 0), (s, 0, 0), 12)
    box(f, -.040, .040, Yk(761), Yk(755), Hk(219), Hk(216), 'steel', .008); pipe(m, [V3(748, 211), V3(762, 219)], .018, 'black', 10) if not lo else None


# ================================================================ дрібне
def fittings(p, W, F, gaw):
    m, g = p('fuselage'); lo = Z.LOW; top = float(G0 - SC * F.B.pos(np.array([Yk(246)]), np.array([1.]))[0, 2]); wm = p('wing')[0]
    def fin_(x0, x1, x2, x3, y0, y1, th, key): a = [V3(x0, y0), V3(x1, y0), V3(x3, y1), V3(x2, y1)]; k = 6; R = []; n = 6 if lo else 14; A = np.linspace(0, 2 * math.pi, n, endpoint=False); R = [[np.array([th * math.sin(t) * (1 - .35 * q), (1 - q) * (a[0][1] + a[1][1]) / 2 + q * (a[2][1] + a[3][1]) / 2 + ((1 - q) * (a[0][1] - a[1][1]) + q * (a[3][1] - a[2][1])) / 2 * math.cos(t), a[0][2] * (1 - q) + a[2][2] * q]) for t in A] for q in np.linspace(0, 1, k)]; loft(m, R, lambda i, j: tuple(uvv(key, .5 + 0 * np.asarray(j), .5).T)); face(m, R[-1], (0, 0, 1), [sw(key)] * n)
    if not gaw: fin_(240, 250, 241.5, 248.5, top + 1, 85, .014, 'black'); y = float(G0 - SC * F.B.pos(np.array([Yk(414)]), np.array([1.]))[0, 2]); turn(m, [(.040, -.02), (.034, .035), (.020, .05), (.0, .052)], 'black', V3(414, y), (0, 0, 1), 16); pipe(m, [V3(414, y - 3), V3(414, 45)], .008, 'black', 8)
    else: pipe(m, [V3(262, 122), V3(262, 62)], .006, 'main', 8); turn(m, [(.03, -.01), (.026, .02), (.012, .035), (.0, .036)], 'black', V3(262, 121), (0, 0, 1), 14)
    if lo: return
    if not gaw:                                                                              # приймач повітряного тиску на лівому крилі
        a = W.at(np.array([292.]), np.array([188.1]), 1, -1)[0]; pipe(wm, [a + (0, -.03, 0), V3(113, float(G0 - a[2] * SC), -292)], .015, 'alu', 12); turn(wm, [(.024, -.01), (.024, .03), (.016, .05)], 'alu', a, (0, 1, 0), 12)
    for s in (1, -1):                                                                        # підніжка-скоба
        y0 = 268.5; x0, x1 = (264.5, 291) if not gaw else (222, 262); pipe(m, both([V3(x0 + 1, y0, 44), V3(x0 + 1, 288, 50), V3(x1 - 1, 288, 50), V3(x1 - 1, y0, 44)], s), .011, 'gear' if gaw else 'strut', 10, bend=.05)
        if gaw: x0, x1 = 300, 322; pipe(m, both([V3(x0, 266, 44), V3(x0, 284, 48), V3(x1, 284, 48), V3(x1, 264, 44)], s), .010, 'gear', 8, bend=.04)
    for x, l in ((236, -9), (258, 12)): pipe(m, [V3(x, 276, l), V3(x + 2, 281, l)], .006, 'alu', 6)                          # дренажі
