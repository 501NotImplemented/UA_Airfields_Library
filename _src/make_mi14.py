"""Вертоліт-амфібія Мі-14 ВМС України на стоянці: aircraft/mi14_pl (протичовновий, світло-сірий із блакитним днищем) і mi14_bt (тральник, бірюзовий із синім днищем).

Розміри: несний гвинт 21,29 м, кермовий 3,91 м - https://en.wikipedia.org/wiki/Mil_Mi-14. Решту знято з фото Wikimedia Commons спільною прив'язкою камер (похибка 1-3 пікселі, масштаб за відстанню між осями гвинтів):
бік - «Mil Mi-14 PL Submarine hunter pic2/3/4/6», ширини - «Flugausstellung Hermeskeil MIL MI-14 PL» (KlausNahr); фарба, прапори й обладнання - київські машини («Mil Mi-14 at the Ukraine State Aviation Museum», «Mi-14 Kiev3»,
«Mil Mi-14BT, Ukraine - Navy AN2336701», «53 Red Mil MI-14 BT») і «Mil Mi-14PL Haze, Ukraine - Navy JP7146076»; кабіна - «Mil Mi-14 Cockpit».
Припущення: перерізи між виміряними шпангоутами, профіль стабілізатора, обладнання салону за вікнами, кут лопатей. Бортових номерів, написів і знаків СРСР немає; прапор ВМС, кокарди й червоні стрілки - як на фото.
Осі: x праворуч, y ніс, z вгору; вісь несного гвинта в нулі. Запуск: python make_mi14.py [тека виводу] [pl bt]"""
import math
import sys

import cv2
import numpy as np

import make_skp11 as Z
from airframe import Body, Skin, Wing, blade, smooth, soft, stand
from asset_kit import Kit, Mesh, face, made, moved, sheet, turn
from make_aeroclub import beads, common, tyre
from make_il38 import aa, ensign, window
from make_mi2 import sdf
from make_stand_equipment import box, pipe

REG = {'fusR': (0, 0, 4096, 1100), 'fusL': (0, 1100, 4096, 1100), 'bot': (0, 2200, 3000, 440), 'cowl': (3000, 2200, 1096, 700), 'boomR': (0, 2640, 2400, 400), 'boomL': (0, 3040, 2400, 400), 'nac': (2400, 2640, 600, 400), 'rdm': (2400, 3040, 600, 400),
       'float': (3000, 2900, 1096, 460), 'pyl': (0, 3440, 640, 400), 'stt': (640, 3440, 560, 200), 'stb': (640, 3640, 560, 200), 'inR': (1200, 3440, 1100, 200), 'inL': (1200, 3640, 1100, 200), 'blisR': (3000, 3360, 330, 330), 'blisL': (3330, 3360, 330, 330),
       'panel': (3660, 3360, 436, 330), 'ped': (2300, 3440, 200, 360), 'cowlf': (2500, 3440, 320, 200), 'fan': (2820, 3440, 180, 180), 'seat': (2500, 3640, 160, 160), 'wheel': (2660, 3640, 160, 160), 'deck': (2820, 3620, 180, 180), 'pod': (3000, 3690, 640, 200), 'wall': (3640, 3690, 256, 200), 'floor': (3896, 3690, 200, 200),
       'blade': (0, 3840, 2300, 90), 'tblade': (0, 3930, 900, 80), 'hub': (900, 3930, 200, 160), 'rubber': (1100, 3930, 64, 64), 'glass': (1164, 3930, 64, 64), 'dark': (1228, 3930, 64, 64), 'lred': (1292, 3930, 64, 64), 'lgrn': (1356, 3930, 64, 64), 'plug': (1420, 3930, 160, 160), 'wheeln': (1580, 3930, 160, 160), 'inner': (1740, 3930, 64, 64), 'side': (1804, 3930, 160, 100), 'lamp': (1964, 3930, 100, 100),
       'steel': (2300, 3890, 1700, 40), 'black': (2300, 3930, 1700, 40), 'main': (2300, 3970, 1700, 40), 'low': (2300, 4010, 1700, 40), 'alu': (2300, 4050, 1700, 40)}
K = Kit('mi14_pl', REG, 4096, 4096, ('steel', 'black', 'main', 'low', 'alu'), 14); K.nml = 'mi14'
LIN = lambda t, y, i: np.interp(y, [q[0] for q in t], [q[i] for q in t])
# верх, найбільша ширина: (y, верх, рівень найбільшої ширини, півширина, опуклість верху, опуклість боку до скули)
TOP = ((-4.915, 2.72, 2.50, .10, 2, 2), (-4.905, 2.76, 2.46, .22, 2, 2), (-4.87, 2.78, 2.36, .38, 2, 2), (-4.75, 2.79, 2.20, .56, 2, 2), (-4.55, 2.79, 2.04, .72, 2, 2), (-4.3, 2.78, 1.88, .87, 2, 2), (-4.0, 2.77, 1.75, .99, 2, 2), (-3.5, 2.75, 1.60, 1.13, 2, 2), (-3.0, 2.74, 1.52, 1.21, 2, 2), (-2.5, 2.74, 1.49, 1.25, 2, 2),
       (3.3, 2.74, 1.49, 1.25, 2, 2), (3.7, 2.70, 1.47, 1.24, 2.03, 2), (4.0, 2.655, 1.42, 1.225, 2.06, 2), (4.3, 2.59, 1.32, 1.20, 2.1, 2), (4.6, 2.515, 1.13, 1.155, 2.05, 2), (4.72, 2.475, 1.02, 1.13, 1.98, 2), (4.78, 2.43, .97, 1.115, 1.93, 2), (4.86, 2.33, .90, 1.09, 1.86, 2), (5.0, 2.135, .87, 1.01, 1.80, 2),
       (5.12, 1.97, .955, .92, 1.78, 2), (5.25, 1.80, 1.08, .82, 1.8, 2), (5.33, 1.72, 1.145, .735, 1.85, 2), (5.38, 1.695, 1.18, .67, 1.9, 2), (5.43, 1.66, 1.22, .56, 1.95, 2), (5.49, 1.625, 1.25, .40, 2, 2), (5.55, 1.575, 1.24, .27, 2, 2), (5.60, 1.51, 1.215, .165, 2, 2), (5.64, 1.42, 1.19, .085, 2, 2), (5.662, 1.31, 1.175, .035, 2, 2), (5.67, 1.19, 1.17, .008, 2, 2))
# кіль і скула: (y, кіль, x скули, z скули, угнутість днища, округлість днища)
LOW = ((-4.915, 2.42, .06, 2.43, 0, 1), (-4.905, 2.30, .16, 2.35, 0, 1), (-4.87, 2.06, .28, 2.14, 0, 1), (-4.75, 1.68, .42, 1.82, 0, 1), (-4.55, 1.34, .54, 1.52, 0, 1), (-4.3, 1.05, .65, 1.25, 0, 1), (-4.0, .78, .75, .99, 0, 1), (-3.5, .37, .89, .64, 0, .8), (-3.0, .06, 1.0, .37, 0, .4), (-2.5, -.08, 1.06, .20, 0, 0), (0, -.10, 1.07, .165, 0, 0), (2.6, -.075, 1.07, .175, 0, 0),
       (3.25, -.05, 1.075, .19, .1, 0), (3.6, -.015, 1.10, .21, .3, 0), (4.0, .04, 1.13, .27, .55, 0), (4.3, .10, 1.145, .36, .75, 0), (4.6, .18, 1.14, .515, .9, 0), (4.83, .265, 1.10, .66, 1, 0), (5.0, .35, 1.01, .82, 1, 0), (5.12, .415, .92, .95, 1, 0), (5.25, .495, .82, 1.08, 1, 0), (5.33, .57, .735, 1.145, 1, 0), (5.38, .62, .67, 1.18, 1, 0), (5.43, .67, .56, 1.22, 1, 0), (5.49, .745, .40, 1.25, 1, 0), (5.55, .835, .27, 1.24, 1, 0), (5.60, .93, .165, 1.215, 1, 0), (5.64, 1.03, .085, 1.19, 1, 0), (5.662, 1.11, .035, 1.175, 1, 0), (5.67, 1.16, .008, 1.17, 1, 0))
NR = 181


class Shell(Body):
    """половина корпусу човна: part 's' - борт від скули (t=0) до верху (t=1), 'b' - днище від кіля до скули; скула - гостре ребро"""
    def __init__(self, part, key): self.part, self.key = part, key; self.y0, self.y1 = TOP[0][0], TOP[-1][0]; self.S = np.array(TOP)

    def rows(self, Y):
        T, L = np.array(TOP), np.array(LOW); q = lambda A, i: smooth(A[:, 0], A[:, i], Y)[:, None]; k = .06 * np.clip((Y - 4.6) / .2, 0, 1) * np.clip((5.5 - Y) / .15, 0, 1); zt, zm, w, nu = (sum(smooth(T[:, 0], T[:, i], Y + k * d) * e for d, e in ((-1, .25), (-.5, .25), (.5, .25), (1, .25)))[:, None] for i in range(1, 5)); zk, xc, zc, hol, rnd = (q(L, i) for i in range(1, 6)); xc = np.minimum(xc, w); zm = np.maximum(zm, zc + 1e-4)
        if self.part == 's':
            u = np.linspace(-1, 1, NR)[None]; lo = u < 0; a = np.clip(u, 0, 1) ** 1.0 * math.pi / 2; el = np.minimum(1, (zm - zc) / np.maximum(zm - zk, 1e-6)); xl = (1 - rnd) * (w - (w - xc) * u ** 2) + rnd * w * np.sqrt(np.clip(1 - (el * u) ** 2, 0, 1)); x = np.where(lo, xl, w * np.clip(np.cos(a), 0, 1) ** (2 / nu)); z = np.where(lo, zm + (zm - zc) * u, zm + (zt - zm) * np.abs(np.sin(a)) ** (2 / nu)); return x, z
        u = np.linspace(0, 1, NR)[None]; f = u * (1 - hol) + np.sin(math.pi / 2 * u) ** .9 * hol; k = np.minimum(xc / np.maximum(w, 1e-6), .95); r = (1 - np.sqrt(1 - (u * k) ** 2)) / (1 - np.sqrt(1 - k * k)); return xc * u, zk + (zc - zk) * (f * (1 - rnd) + r * rnd)

    def pos(self, y, t):
        y, t = np.broadcast_arrays(np.asarray(y, float), np.asarray(t, float)); s = y.shape; Y, k = np.unique(np.round(np.clip(y.ravel(), self.y0, self.y1), 6), return_inverse=True); k = k.ravel(); X, Q = self.rows(Y); L = np.concatenate([np.zeros((len(Y), 1)), np.cumsum(np.hypot(np.diff(X, axis=1), np.diff(Q, axis=1)), 1)], 1); L /= L[:, -1:]
        x, z, T = np.zeros(len(k)), np.zeros(len(k)), np.clip(t.ravel(), 0, 1); o = np.argsort(k, kind='stable'); e = np.searchsorted(k[o], np.arange(len(Y) + 1))
        for i in range(len(Y)): q = o[e[i]:e[i + 1]]; x[q] = np.interp(T[q], L[i], X[i]); z[q] = np.interp(T[q], L[i], Q[i])
        return np.stack([x.reshape(s), y, z.reshape(s)], -1)

    def nrm(self, y, t):
        """на носі нормалі усереднено вздовж корпусу: обшивка гладка, без брижів між шпангоутами"""
        y, t = np.broadcast_arrays(np.asarray(y, float), np.asarray(t, float)); n = self.nrm0(y, t)
        if self.part == 's' and np.any(y > 4.6): k = np.clip((y - 4.6) / .2, 0, 1) * .055 * np.clip((5.67 - y) / .2, .1, 1); n = sum(self.nrm0(np.clip(y + k * d, self.y0, self.y1), t) * w for d, w in ((-2, .5), (-1, .85), (0, 1), (1, .85), (2, .5)))
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)

    def nrm0(self, y, t):
        y, t = np.asarray(y, float), np.asarray(t, float); e = 2e-3; ya, yb = np.clip(y - e, self.y0, self.y1), np.clip(y + e, self.y0, self.y1); A = self.pos(yb, t) - self.pos(ya, t); tt = np.clip(t, .006, .994); B = self.pos(y, tt + .005) - self.pos(y, tt - .005); n = np.cross(A, B)
        if self.part == 's': n = np.where((t > .994)[..., None], n * (0, 1, 1), n)
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


SIDE, BOT = Shell('s', 'fusR'), Shell('b', 'bot')
BOOM = Body([(-12.23, 2.90, 3.06, 2.98, .02, 2, 2), (-12.18, 2.83, 3.12, 2.98, .035, 2, 2), (-12.02, 2.755, 3.19, 2.97, .08, 2, 2), (-11.65, 2.705, 3.215, 2.96, .16, 2, 2), (-11.3, 2.68, 3.225, 2.955, .235, 2, 2), (-10.5, 2.625, 3.235, 2.94, .285, 2, 2), (-9.5, 2.575, 3.26, 2.92, .335, 2, 2), (-8, 2.50, 3.30, 2.90, .40, 2, 2), (-6.5, 2.43, 3.35, 2.89, .46, 2, 2),
             (-5.1, 2.35, 3.405, 2.87, .525, 2, 2), (-4, 2.30, 3.43, 2.85, .60, 2, 2), (-3, 2.25, 3.42, 2.76, .665, 2, 2), (-2.2, 2.2, 3.28, 2.65, .69, 2, 2), (-1.6, 2.2, 3.1, 2.6, .69, 2, 2)], 'boomR')
COWL = Body([(1.60, 2.3, 3.70, 2.45, .88, 2, 2), (1.585, 2.3, 3.79, 2.45, .91, 1.95, 2), (1.54, 2.3, 3.87, 2.45, .935, 1.9, 2), (1.45, 2.3, 3.92, 2.45, .95, 1.85, 2), (1.30, 2.3, 3.955, 2.45, .97, 1.8, 2), (.6, 2.3, 4.015, 2.45, .995, 1.76, 2), (0, 2.3, 4.05, 2.45, 1.0, 1.74, 2), (-.5, 2.3, 4.055, 2.45, .99, 1.74, 2), (-.8, 2.3, 4.015, 2.45, .98, 1.74, 2), (-1.2, 2.3, 4.00, 2.45, .96, 1.75, 2), (-1.6, 2.3, 3.98, 2.45, .93, 1.77, 2),
             (-1.95, 2.3, 3.90, 2.45, .89, 1.82, 2), (-2.2, 2.3, 3.76, 2.45, .86, 1.87, 2), (-2.4, 2.3, 3.61, 2.45, .82, 1.92, 2), (-2.6, 2.3, 3.49, 2.45, .78, 2, 2), (-2.8, 2.3, 3.42, 2.45, .73, 2, 2), (-3.0, 2.3, 3.36, 2.45, .65, 2, 2)], 'cowl')
NAC = Body([(2.84, 2.875, 3.485, 3.18, .305, 2, 2), (2.6, 2.84, 3.505, 3.175, .335, 2, 2), (2.2, 2.78, 3.535, 3.13, .41, 2, 2), (1.8, 2.70, 3.56, 3.05, .485, 2, 2), (1.4, 2.62, 3.54, 2.98, .47, 2, 2), (.9, 2.60, 3.35, 2.95, .32, 2, 2)], 'nac')
DECK = Body([(2.76, 2.4, 2.86, 2.5, .50, 2, 2), (2.70, 2.4, 2.95, 2.5, .60, 2, 2), (2.55, 2.4, 3.04, 2.5, .70, 1.9, 2), (2.2, 2.4, 3.16, 2.52, .86, 1.85, 2), (1.8, 2.35, 3.28, 2.54, .925, 1.85, 2), (1.6, 2.3, 3.32, 2.5, .945, 1.85, 2), (1.42, 2.3, 3.33, 2.5, .94, 1.85, 2), (1.2, 2.3, 3.25, 2.5, .85, 1.85, 2)], 'deck')
class Nose(Body):
    """обтічник локатора: біля полюса нормалі сходяться до напрямку вперед, щоб не було зірки затінення"""
    def nrm(self, y, t):
        n, P = super().nrm(y, t), self.pos(y, t); r = np.hypot(P[..., 0], P[..., 2] - .24); k = (np.clip(1 - r / .20, 0, 1) * (P[..., 1] > 4.8))[..., None]; k = k * k * (3 - 2 * k); n = n * (1 - k) + np.array([0, 1., 0]) * k; return n / np.linalg.norm(n, axis=-1, keepdims=True)


RDM = Nose([(4.918, .215, .265, .24, .02, 2, 2), (4.912, .16, .31, .235, .10, 2, 2), (4.895, .09, .36, .22, .22, 2, 2), (4.84, .0, .42, .20, .38, 2.2, 2.2), (4.74, -.12, .48, .16, .50, 2.6, 2.5), (4.58, -.24, .50, .12, .60, 2.8, 2.6), (4.3, -.345, .50, .08, .675, 3, 2.7), (3.95, -.405, .50, .06, .70, 3, 2.7), (3.65, -.405, .48, .06, .675, 2.8, 2.6), (3.42, -.355, .44, .06, .60, 2.6, 2.4), (3.26, -.26, .36, .06, .47, 2.4, 2.2), (3.15, -.13, .26, .06, .30, 2.2, 2), (3.11, -.02, .16, .07, .10, 2, 2)], 'rdm')
FX = 1.38
FLOAT = Body([(-.15, .55, .65, .60, .08, 2, 2), (-.17, .48, .71, .60, .22, 2.1, 2.1), (-.23, .41, .78, .60, .36, 2.3, 2.3), (-.36, .34, .855, .60, .50, 2.5, 2.4), (-.58, .28, .92, .60, .61, 2.8, 2.6), (-.9, .225, .965, .60, .685, 3, 2.8), (-1.3, .175, .97, .58, .70, 3, 2.8), (-2.25, .11, .895, .53, .70, 3, 2.8), (-3.1, .13, .845, .50, .69, 3, 2.8), (-3.6, .235, .805, .52, .66, 3, 2.8), (-4.0, .36, .775, .56, .62, 3, 2.8)], 'float')
PYL = Wing([(z - 2.9, (0, y, z), y - e, t / (y - e), 0) for z, y, e, t in ((2.90, -10.55, -12.15, .40), (3.05, -11.02, -12.26, .38), (3.22, -11.32, -12.38, .36), (3.6, -11.72, -12.60, .32), (4.0, -12.12, -12.77, .28), (4.3, -12.43, -12.86, .25), (4.46, -12.58, -12.90, .23))], 'pyl', 'pyl', (1, 0, 0), 0, 0, .3)
STAB = Wing([(0, (0, -9.72, 2.95), .74, .12, 0), (.3, (.3, -9.72, 2.95), .74, .12, 0), (1.80, (1.80, -9.74, 2.95), .60, .11, 0)], 'stt', 'stb', (0, 0, 1), 0, .12, .35)
HZ, TIP = 4.60, (-1.0, -12.66, 4.47)                                                      # площина несного гвинта, вісь кермового
WL = [(2.69, 1.72), (2.0, 1.715), (1.07, 1.71), (.14, 1.70), (-.56, 1.70), (-1.57, 1.71)]; WR = [(2.04, 1.72), (1.14, 1.71), (.20, 1.70), (-.55, 1.70), (-1.57, 1.71)]
PC = [(-.24, 1.755), (.24, 1.755), (.205, 2.375), (-.205, 2.375)]; P1 = [(.305, 1.735), (.70, 1.655), (.585, 2.27), (.27, 2.36)]; P2 = [(5.00, 1.585), (4.63, 1.47), (4.35, 2.14), (4.58, 2.24)]; BL = [(4.42, 1.35), (3.69, 1.37), (3.70, 2.13), (4.10, 2.13)]; BF = [(4.52, 1.26), (3.59, 1.26), (3.59, 2.21), (4.17, 2.21)]
PAL = {'pl': dict(base=(176, 183, 188), low=(78, 138, 186), stripe=(44, 78, 104), lip=(26, 27, 28), hot=(28, 32, 44), hatch=(176, 40, 44), strip=(168, 176, 178), tip=(214, 170, 60)),
       'bt': dict(base=(132, 186, 190), low=(26, 86, 112), stripe=(24, 32, 52), lip=(132, 186, 190), hot=(42, 38, 40), hatch=(176, 34, 32), strip=(136, 178, 184), tip=(222, 170, 40))}
_n = lambda *q: np.array(q) / np.linalg.norm(q); EXH = {'pl': (_n(.91, -.12, .36), np.array([.945, .66, 3.14]), np.zeros(3)), 'bt': (_n(.97, -.10, .20), np.array([1.07, .40, 3.11]), np.array([.02, -.42, 0]))}      # вихлоп: нормаль зрізу, центр зрізу, скіс труби
CACHE = {}


# ================================================================ текстура
def panes(y, ax, z):
    """скління кабіни: середня, передні бічні, задні бічні шибки (усередині від'ємна)"""
    f = y > 4.70; return [np.where(f & (ax < .5), sdf(PC, ax, z, .035), 1), np.where((y > 4.52) & (ax < .85), sdf(P1, ax, z, .04), 1), np.where(ax > .5, sdf(P2, y, z, .05), 1)]


def paint(S, v, y, z, part='fus'):
    """ліврея: низ до скули, темна смуга над ним, верх"""
    p = PAL[v]
    if part in ('fus', 'float'): a = .645 if part == 'fus' else .60; S.area(soft(a - z), p['low']); S.area(soft(.045 - np.abs(z - a - .025)), p['stripe'])


def roundel(S, u, w, r):
    """кокарда ВМС: жовте кільце, блакитне осердя"""
    d = np.hypot(u, w); S.area(soft(r - d), (232, 180, 34)); S.area(soft(r * .58 - d), (52, 132, 186))


def panel(d, w, h):
    """приладова дошка за фото кабіни: бірюзова, чорні прилади, козирок"""
    d.rectangle([0, 0, w, h], fill=(24, 118, 110)); u = w / 6.2
    def dial(x, y, r, a, c=(20, 22, 22)):
        X, Y, R = x * u, y * u, r * u; d.ellipse([X - R - 2, Y - R - 2, X + R + 2, Y + R + 2], fill=(12, 14, 14)); d.ellipse([X - R, Y - R, X + R, Y + R], fill=c, outline=(120, 122, 118), width=1)
        for i in range(10): q = math.radians(130 + i * 31); d.line([X + R * .72 * math.cos(q), Y + R * .72 * math.sin(q), X + R * .92 * math.cos(q), Y + R * .92 * math.sin(q)], fill=(224, 222, 206), width=1)
        d.line([X, Y, X + R * .7 * math.cos(a), Y + R * .7 * math.sin(a)], fill=(236, 232, 214), width=2)
    for x, y, r, a in ((.6, .85, .36, 1), (1.65, .75, .50, 4), (2.65, .6, .34, 2), (4.0, .95, .32, 5), (.6, 1.85, .36, 3), (1.75, 2.0, .46, 1), (2.8, 1.75, .33, 2), (3.6, 1.75, .33, 0), (4.8, 2.05, .32, 2), (.65, 2.8, .36, 4), (2.0, 3.35, .40, 5), (2.95, 3.3, .36, 1), (3.8, 3.25, .36, 3), (.65, 3.75, .28, 2), (5.0, 3.05, .27, 4)): dial(x, y, r, a)
    for x, y in ((3.45, .45), (4.35, 1.4), (5.3, 1.4)): d.rectangle([x * u, y * u, (x + .34) * u, (y + .2) * u], fill=(60, 20, 20), outline=(176, 40, 36), width=2)


def pedestal(d, w, h):
    d.rectangle([0, 0, w, h], fill=(24, 118, 110)); s = w / 200
    for a, b, c, e in ((24, 14, 176, 92), (30, 104, 170, 146), (22, 160, 178, 250), (56, 266, 150, 340)): d.rounded_rectangle([a * s, b * s, c * s, e * s], 8, fill=(30, 32, 34), outline=(16, 18, 18))
    for x, y, r, c in ((100, 54, 20, (180, 30, 30)), (50, 228, 12, (70, 72, 72)), (92, 228, 12, (70, 72, 72)), (134, 228, 12, (70, 72, 72)), (48, 184, 6, (190, 40, 36)), (100, 180, 6, (40, 140, 110)), (150, 184, 6, (190, 40, 36)), (84, 292, 6, (220, 160, 30)), (118, 292, 6, (220, 160, 30)), (100, 318, 12, (150, 150, 146))): d.ellipse([(x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s], fill=c)


def tex(v):
    p = PAL[v]; K.name = 'mi14_' + v; K.alpha[:] = 255; K.rel[:] = 0; base = p['base']; common(K); left_ = v == 'pl'
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((96, 108, 116), (62, 72, 80), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 92; K.cut(K.gloss, 'glass')[:] = 238
    K.fill('inner', (126, 146, 150), 40); K.fill('wall', (128, 148, 152), 40); K.fill('floor', (92, 100, 104), 50, 0, .04, .05); K.fill('lgrn', (24, 120, 60), 200); K.fill('plug', (170, 28, 26), 50, 0, .04, .05); K.fill('seat', (142, 120, 102), 30, 0, .03, .04); K.fill('side', (122, 142, 148), 60)
    for k, c, r, q in (('steel', (118, 122, 122), 1.7, 110), ('black', (32, 33, 33), 2.3, 0), ('main', base, 2.4, 0), ('low', p['low'], 2.4, 0), ('alu', (172, 176, 178), 2.2, 140)): K.paint(k, c, r, .06, 110, q)
    for k in ('fusR', 'fusL', 'cowl', 'boomR', 'boomL', 'nac', 'pyl', 'stt', 'stb', 'float', 'blisR', 'blisL', 'cowlf', 'deck', 'pod'): K.fill(k, base, 120, 0, .010, .026)
    for k in ('bot', 'rdm'): K.fill(k, p['low'], 110, 0, .010, .03)
    K.fill('hub', (98, 104, 103), 110, 60, .03, .06)
    # борти
    Y, T, P, L = SIDE.grid(K); ax, z = P[..., 0], P[..., 2]; G = panes(Y, ax, z); hole = sdf(BL, Y, z, .06)
    for k in ('fusR', 'fusL'):
        S = Skin(K, k); left = k == 'fusL'; paint(S, v, Y, z); W = [np.hypot(Y - a, z - b) - .183 for a, b in (WL if left else WR)]; bh = np.where(ax > .6, sdf([(a + (.05 if a > 4 else -.05), b + (.05 if b > 1.7 else -.05)) for a, b in BL], Y, z, .06), 1); gl = np.minimum.reduce(G + W + [bh]); out = gl > .04
        for q in (4.62, 4.06, 3.2, 2.24, 1.60, .74, -.18, -1.05, -1.98, -2.62, -3.42, -4.15): ok = out & (z < 2.62); S.line(Y - q, .004, .30, 1.2, ok); S.rivets(Y - q + .02, L, .036, .0045, .17, ok); S.rivets(Y - q - .02, L, .036, .0045, .17, ok)
        for q, a, b in ((2.30, -4.6, 3.6), (1.28, -4.5, 3.4), (.98, -3.6, 4.9)): e = out & (Y > a) & (Y < b); S.line(z - q, .004, .26, 1, e); S.rivets(z - q - .018, Y, .038, .0045, .15, e); S.rivets(z - q + .018, Y, .038, .0045, .15, e)
        for q in np.arange(-4.4, 4.5, .23): S.rivets(Y - q, L, .055, .004, .08, out & (z < 2.45))
        S.rivets(L - L.max(0) + .035, Y, .036, .0045, .2, Y > -3.4); S.line(L - L.max(0) + .07, .004, .3, 1, Y > -3.4)                                                  # накладка вздовж скули
        for d in G: S.rivets(d - .050, Y + z, .05, .0045, .22); window(S, d, .022, (150, 158, 160) if v == 'pl' else (110, 154, 158))
        for d in W: window(S, d, .026, (66, 70, 72)); S.rivets(d - .045, np.arctan2(z - 1.7, Y % .7), .16, .0045, .2)
        S.al[:] = np.minimum(S.al, aa(bh) * 255)
        if left:
            S.line(sdf([(3.14, .665), (2.27, .665), (2.27, 2.13), (3.14, 2.13)], Y, z, .05), .009, .7, 2.6); S.line(sdf([(2.23, .665), (1.38, .665), (1.38, 2.15), (2.23, 2.15)], Y, z, .03), .006, .5, 2); S.line(sdf([(2.92, .95), (2.45, .95), (2.45, 1.30), (2.92, 1.30)], Y, z, .02), .004, .4, 1.4)
            S.area(soft(.035 - np.abs(Y - 3.05)) * soft(.09 - np.abs(z - 1.25)), (44, 46, 46)); hs = ((.98, 1.34, .20, .12), (.70, .98, .24, .07), (-1.06, 1.68, .13, .11), (-2.72, 1.93, .11, .12), (-3.35, 1.17, .16, .07))
        else:
            S.line(sdf([(-1.30, 1.26), (-1.84, 1.26), (-1.84, 2.12), (-1.30, 2.12)], Y, z, .07), .008, .7, 2.4); hs = ((-.98, 1.42, .09, .10), (-2.05, 1.40, .06, .09), (3.42, 1.13, .16, .09), (.95, 1.42, .09, .09), (-.12, 1.35, .13, .09), (-3.2, 1.35, .15, .12))
        for a, b, c, d in hs: S.line(sdf([(a - c, b - d), (a + c, b - d), (a + c, b + d), (a - c, b + d)], Y, z, .03), .005, .5, 1.8)
        q = sdf([(-2.83, 1.84), (-2.59, 1.84), (-2.59, 2.02), (-2.83, 2.02)], Y, z, .02)
        if left: S.area(soft(.012 - np.abs((z - 1.93) % .06 - .03)) * (q < 0), (34, 36, 36), 30)
        lm = np.hypot(Y - 4.93, z - 1.17); m = ax > .7; S.area(soft(.085 - lm) * m, (46, 48, 50), 80); S.area(soft(.066 - lm) * m, (132, 140, 142), 235, 60); S.area(soft(.026 - lm) * m, (214, 218, 214), 235); S.line(np.where(m, sdf([(5.17, 1.13), (5.06, 1.13), (5.06, 1.23), (5.17, 1.23)], Y, z, .01), 1), .004, .5, 1.5)     # фара з люком
        S.line(np.where(Y > 5.0, z - 1.40 - ax * .02, 1), .004, .3, 1.2)
        if v == 'pl': roundel(S, Y + 2.42, z - 1.72, .36); S.area(soft(.06 - np.abs(Y - 3.42)) * soft(.025 - np.abs(z - 1.13)) * (not left), (176, 40, 44))
        else: roundel(S, Y + 2.42, z - 1.90, .45)
        e = np.interp(Y, [4.2, 4.9], [1, 0]); S.dirt(np.clip(K.n(k, 46, 16) * .05 + np.interp(z, [.6, 1.2], [.10, 0]) - .05, 0, .2) * e); S.dirt(np.clip(K.n(k, 6, 60) * .05 + np.interp(z, [1.9, 2.6], [0, .10]) - .06, 0, .20) * e); S.dirt(np.clip(K.n(k, 3, 90) * .07 - .10, 0, .14) * (z < 1.6) * e)
    a0, a1 = -2.3, 5.2
    for k, q in (('inR', 'fusR'), ('inL', 'fusL')):
        a = K.cut(K.alpha, q); n = a.shape[1]; c = [int((e - SIDE.y0) / (SIDE.y1 - SIDE.y0) * n) for e in (a0, a1)]; _, _, w, h = K.reg[k]; K.fill(k, (126, 146, 150), 40, 0, .02, .03); K.cut(K.alpha, k)[:] = np.where(cv2.resize(a[:, c[0]:c[1]].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) < 128, 0, 255)
        S = Skin(K, k); uu = np.arange(w)[None] / w * 7.5 * np.ones((h, 1)); vv = np.arange(h)[:, None] / h * 3.4 * np.ones((1, w)); [S.line(uu - e, .014, .25, 1.5) for e in np.arange(.3, 7.5, .46)]; [S.line(vv - e, .014, .2, 1.2) for e in (.7, 1.5, 2.4)]
    # днище
    S = Skin(K, 'bot'); Y, T, P, L = BOT.grid(K); ax, z = P[..., 0], P[..., 2]
    for q in (4.62, 4.06, 3.2, 2.24, 1.60, .74, -.18, -1.05, -1.98, -2.62, -3.42): S.line(Y - q, .004, .3, 1.2); S.rivets(Y - q + .02, L, .04, .0045, .17); S.rivets(Y - q - .02, L, .04, .0045, .17)
    for q in (.27, .54, .80): S.rivets(ax - q, Y, .045, .0045, .16)
    S.line(ax - .035, .004, .35, 1.4); S.rivets(L - L.max(0) + .04, Y, .036, .0045, .2)
    for q in np.arange(-4, 5.5, .22): S.rivets(Y - q, L, .055, .004, .09)
    if v == 'pl': S.line(np.where(ax < .45, np.minimum(np.abs(Y - 1.9), np.abs(Y + .9)), 1), .008, .6, 2.4, ax < .45); S.line(ax - .45, .008, .6, 2.4, (Y < 1.9) & (Y > -.9))       # стулки відсіку озброєння
    wb = np.hypot((ax - .90) / .19, np.maximum(np.abs(Y - 3.92) - .42, 0) / .24) - 1; S.al[:] = np.minimum(S.al, aa(wb * .19) * 255); S.line(np.where(wb > 0, wb * .19 - .02, 1), .006, .4, 1.4)                                                          # ніші передніх коліс
    q = Y < -1.9; S.area(soft(z - .645) * q, base); S.area(soft(.045 - np.abs(z - .67)) * q, p['stripe'])                                                                          # на кормі лінія фарби йде рівнем, а не скулою
    S.dirt(np.clip(K.n('bot', 40, 10) * .08 + np.interp(Y, [2, 5], [.12, .02]) - .02, 0, .25))
    # капот, гондоли, палуба, балка
    S = Skin(K, 'cowl'); Y, T, P, L = COWL.grid(K); ax, z = P[..., 0], P[..., 2]; a, c, d = EXH[v]; q = P - c; q = q - d / .5 * (q @ a)[..., None]; q = np.linalg.norm(q - a * (q @ a)[..., None], axis=-1) - .262; S.al[:] = np.minimum(S.al, np.where(ax > .3, aa(q), 1) * 255); ed = np.minimum.reduce([z - 2.55, 3.33 - z, np.interp(z, [2.5, 3.4], [1.0, .80]) - Y, Y - np.interp(z, [2.5, 3.4], [-2.75, -1.55])]); S.area(soft(ed) * (ax > .3), p['hot'], 40)
    for q in (1.20, .50, -.32, -.96, -1.70, -2.25): S.line(Y - q, .005, .45, 1.8); S.rivets(Y - q + .02, L, .036, .0045, .18); S.rivets(Y - q - .02, L, .036, .0045, .18)
    for q, a, b in ((3.38, -1.7, 1.5), (3.72, -1.7, 1.4), (2.62, -2.6, 1.4)): e = (Y > a) & (Y < b) & (ax > .1); S.line(z - q, .005, .4, 1.6, e); S.rivets(z - q - .02, Y, .036, .0045, .17, e)
    d = np.where(ax > .2, np.hypot(Y + 1.97, z - 3.62) - .105, 1); S.area(soft(-d), (18, 19, 20), 20); S.line(d, .008, .5, 2)
    d = np.where(ax > .2, sdf([(-1.36, 3.55), (-1.60, 3.55), (-1.60, 3.80), (-1.36, 3.80)], Y, z, .02), 1); S.area(soft(-d) * (.4 + .6 * (np.sin(Y * 160) > 0)), (44, 48, 52)); S.line(d, .006, .4, 1.5)
    d = np.where(ax > .3, np.hypot(Y - 1.22, z - 2.98) - .055, 1); S.area(soft(-d), (26, 27, 28)); S.dirt(np.clip(.5 - np.abs(z - 3.1) * 1.6, 0, .35) * np.interp(Y, [-3, -1.8, .3, .6], [.25, .6, 1, 0]) * (ax > .4), (40, 38, 38)); S.dirt(np.clip(K.n('cowl', 40, 12) * .08 - .03, 0, .16))
    for k, B, q in (('nac', NAC, (2.45, 1.95)), ('deck', DECK, (2.3, 1.7))):
        S = Skin(K, k); Y, T, P, L = B.grid(K, k); [(S.line(Y - e, .005, .4, 1.6), S.rivets(Y - e + .02, L, .036, .0045, .17)) for e in q]; S.dirt(np.clip(K.n(k, 30, 12) * .08 - .03, 0, .16))
    if v == 'pl': S = Skin(K, 'nac'); Y, T, P, L = NAC.grid(K); ensign(S, 2.42 - Y, P[..., 2] - 2.95 + .05 * np.sin((Y - 1.8) * 5), .72, .42, P[..., 0] > .12)
    for k in ('boomR', 'boomL'):
        S = Skin(K, k); Y, T, P, L = BOOM.grid(K); ax, z = P[..., 0], P[..., 2]
        for q in (-3.6, -4.95, -5.8, -6.7, -7.6, -8.5, -9.35, -10.2, -11.05, -11.75): S.line(Y - q, .006, .4, 1.6); S.rivets(Y - q + .024, L, .04, .005, .18); S.rivets(Y - q - .024, L, .04, .005, .18)
        S.line(z - np.interp(Y, [-12, -5], [3.12, 3.14]), .005, .25, 1, Y < -5); e = np.maximum(-9.30 - Y, 0); q = z - 2.90; S.area(np.maximum(soft(.045 - np.abs(q)) * (Y < -9.6) * (Y > -10.95), soft(np.minimum(.13 - np.abs(q) - np.maximum(-10.95 - Y, 0) * .55, -10.95 - Y)) * (Y > -11.2)) * (ax > .05), p['hatch'])     # стрілка до кермового гвинта
        S.dirt(np.clip(K.n(k, 40, 12) * .08 + np.interp(Y, [-9, -5], [0, .05]) - .05, 0, .18)); S.dirt(np.clip(K.n(k, 4, 50) * .05 - .06, 0, .12))
    for k in ('stt', 'stb'):
        S = Skin(K, k); s, c, _ = STAB.grid(K, k); q = c * STAB.ch(s)
        for f in (.32, .65, .98, 1.3, 1.62): S.line(s - f, .004, .28, 1); S.rivets(s - f, q, .036, .0045, .14)
        S.line(q - .30 * STAB.ch(s), .004, .3, 1); S.dirt(np.clip(K.n(k, 14, 10) * .1 - .03, 0, .14))
    S = Skin(K, 'pyl'); s, c, _ = PYL.grid(K, 'pyl')
    for f in (.32, .62, .92, 1.22): S.line(s - f, .005, .35, 1.3); S.rivets(s - f - .02, c * PYL.ch(s), .036, .0045, .17)
    S.line(c - .30, .005, .3, 1); S.line(c - .72, .005, .3, 1); S.dirt(np.clip(K.n('pyl', 16, 10) * .1 - .03, 0, .16))
    # поплавці, обтічник локатора, накладні деталі
    S = Skin(K, 'float'); Y, T, P, L = FLOAT.grid(K); z = P[..., 2]; paint(S, v, Y, z, 'float')
    for q in (-.58, -1.30, -2.1, -2.95, -3.55): S.line(Y - q, .005, .4, 1.6); S.rivets(Y - q + .02, L, .038, .0045, .17); S.rivets(Y - q - .02, L, .038, .0045, .17)
    S.line(z - .33, .004, .3, 1.2, Y < -.6); S.dirt(np.clip(K.n('float', 30, 12) * .09 - .03, 0, .18))
    S = Skin(K, 'rdm'); Y, T, P, L = RDM.grid(K); S.line(Y - 3.55, .005, .3, 1.2, P[..., 2] < 1); S.dirt(np.clip(K.n('rdm', 30, 14) * .07 - .03, 0, .14))
    for k in ('blisR', 'blisL'):
        S = Skin(K, k); _, _, w, h = K.reg[k]; yy, zz = np.meshgrid(3.55 + (np.arange(w) + .5) / w, 2.23 - (np.arange(h) + .5) / h); d = sdf(BL, yy, zz, .06); f = sdf(BF, yy, zz, .08); S.line(f + .012, .006, .5, 2); S.rivets(f + .035, yy + zz, .05, .005, .25); window(S, d, .016, (54, 58, 60)); S.dirt(np.clip(K.n(k, 30, 10) * .06 - .03, 0, .12))
    S = Skin(K, 'cowlf'); S.rgb[:] = p['lip'] if v == 'pl' else base
    def fan(d, w, h):
        c = w / 2; d.rectangle([0, 0, w, h], fill=(16, 17, 18)); [d.line([c, c, c + c * .98 * math.cos(q), c + c * .98 * math.sin(q)], fill=(92, 96, 98), width=3) for q in np.linspace(0, 2 * math.pi, 25)[:-1]]; d.ellipse([c * .52, c * .52, c * 1.48, c * 1.48], fill=(168, 172, 172), outline=(60, 62, 62), width=2)
        for q in np.linspace(0, 2 * math.pi, 13)[:-1]: x, y = c + c * .33 * math.cos(q), c + c * .33 * math.sin(q); d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(24, 25, 26))
    K.draw('fan', fan)
    S = Skin(K, 'pod'); _, _, w, h = K.reg['pod']; uu = np.arange(w)[None] / w * np.ones((h, 1)); [S.line((uu - q) * 1.6, .006, .45, 1.8) for q in (.22, .62, .84)]; S.dirt(np.clip(K.n('pod', 30, 12) * .09 - .03, 0, .18))
    # лопаті
    K.fill('blade', (112, 118, 118), 70, 0, .02, .05); S = Skin(K, 'blade'); _, _, w, h = K.reg['blade']; u = np.ones((h, 1)) * (np.arange(w)[None] / w); vv = np.arange(h)[:, None] / h * np.ones((1, w)); S.area(u > .972, p['tip'], 90); S.area(((vv > .84) & (u > .2) & (u < .972)) * .55, (52, 54, 56), 60)
    for f in np.linspace(.215, .955, 22): S.line((u - f) * 10.64, .012, .35, .8, vv < .78)
    K.fill('tblade', p['strip'], 80, 20); S = Skin(K, 'tblade'); _, _, w, h = K.reg['tblade']; u = np.ones((h, 1)) * (np.arange(w)[None] / w); S.area(u > .90, (186, 34, 36), 90); S.area((np.arange(h)[:, None] / h > .86) * np.ones((1, w)) * .6, (70, 74, 76), 90)
    def wheel(rim):
        def f(d, w, h):
            c = w / 2; C = lambda r, **k: d.ellipse([c - r * c, c - r * c, c + r * c, c + r * c], **k); C(1.4, fill=rim); C(.94, outline=tuple(int(q * .55) for q in rim), width=3); C(.60, outline=tuple(int(q * .6) for q in rim), width=3); C(.32, fill=(118, 122, 122), outline=(60, 62, 62), width=3); C(.14, fill=(56, 58, 58))
            for i in range(8): a = math.pi * i / 4; x, y = c + c * .77 * math.cos(a), c + c * .77 * math.sin(a); d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=tuple(int(q * .5) for q in rim))
        return f
    K.draw('wheel', wheel((38, 122, 84))); K.draw('wheeln', wheel((120, 126, 128))); K.draw('panel', panel); K.draw('ped', pedestal); K.cut(K.gloss, 'panel')[:] = 90
    def lamp(d, w, h): c = w / 2; d.rectangle([0, 0, w, h], fill=(60, 62, 62)); d.ellipse([4, 4, w - 4, h - 4], fill=(214, 220, 218), outline=(30, 32, 32), width=4)
    K.draw('lamp', lamp); S = Skin(K, 'seat'); _, _, w, h = K.reg['seat']; beads(S, np.arange(w)[None] / w * np.ones((h, 1)), .125, .02, .22); S = Skin(K, 'floor'); beads(S, np.arange(200)[:, None] / 200 * np.ones((1, 200)), .06, .010, .12); S = Skin(K, 'wall'); yy, xx = np.mgrid[0:200, 0:256]; S.line((xx % 64) - 32., 2, .3, 1); S.line((yy % 66) - 33., 2, .3, 1)
    K.save(nml=v == 'pl')


# ================================================================ геометрія
def hx(y, z): T = np.linspace(0, 1, 300); P = SIDE.pos(np.full(300, float(y)), T); return float(np.interp(z, P[:, 2], P[:, 0]))


def top(B, y, x): T = np.linspace(.3, 1, 240); P = B.pos(np.full(240, float(y)), T); return float(np.interp(-abs(x), -P[:, 0], P[:, 2]))


def bx(B, y, z): T = np.linspace(0, 1, 300); P = B.pos(np.full(300, float(y)), T); return float(np.interp(z, P[:, 2], P[:, 0]))


def shell(m, B, key, n, k, at=(0, 0, 0), t0=0., sides=(1, -1), extra=()):
    ys = sorted(set(B.S[:, 0]) | set(np.linspace(B.y0, B.y1, n)) | set(extra)); ys = sorted(set(ys[::4]) | {ys[-1]}) if Z.LOW else ys; q = Mesh(); B.mesh(q, ys, np.linspace(t0, 1, max(5, k // 3) if Z.LOW else k), key, sides=sides); B.cut(q, B.y1, 1, key, N=9, uvf=lambda p: Z.uv(key, .998, .5)) if t0 == 0 and key != 'nac' else None; m.tris += moved(q, *at).tris


def disc(m, c, n, r, key, N=24):
    """круг лицем у бік n з розгорткою на всю ділянку"""
    N = 10 if Z.LOW else N; c, n = np.array(c, float), np.array(n, float) / np.linalg.norm(n); e1 = np.cross((0, 0, 1.) if abs(n[2]) < .9 else (0, 1., 0), n); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); A = np.linspace(0, 2 * math.pi, N + 1); q = lambda a: (c + (e1 * math.cos(a) + e2 * math.sin(a)) * r, Z.uv(key, .5 + .49 * math.cos(a), .5 + .49 * math.sin(a)))
    for a, b in zip(A, A[1:]): (p, u), (s, w) = q(a), q(b); Z.add_tri(m, (c, p, s), [n] * 3, (Z.uv(key, .5, .5), u, w))


def intakes(m, v):
    lip = 'black' if v == 'pl' else 'main'
    for s in (-1, 1):
        shell(m, NAC, 'nac', 9, 21, (s * .32, 0, 0)); c = (s * .32, 2.83, 3.18); a = (0, 1, 0)
        turn(m, [(.305, -.02), (.322, .02), (.325, .07), (.305, .13), (.272, .155), (.236, .14), (.212, .09), (.205, 0), (.205, -.22)], lip, c, a, 40, 40); disc(m, (c[0], c[1] - (.20 if v == 'pl' else -.06), c[2]), a, .212, 'plug' if v == 'bt' or s else 'dark', 28)
        if v == 'bt': pipe(m, [(c[0] - .06, c[1] + .06, c[2]), (c[0] - .05, c[1] + .10, c[2]), (c[0] + .05, c[1] + .10, c[2]), (c[0] + .06, c[1] + .06, c[2])], .010, 'black', 6, bend=.02)
    shell(m, DECK, 'deck', 6, 17, t0=.05); DECK.cut(m, DECK.y1, 1, 'main', uvf=lambda p: Z.uv('main', .5, .5))
    # вхід вентилятора над двигунами: передня стінка капота, обичайка, диск із лопатками
    COWL.cut(m, COWL.y1, 1, 'cowlf', N=24, uvf=lambda p: Z.uv('cowlf', .5, .5)); c = (0, 1.57, 3.56); turn(m, [(.36, -.06), (.375, .02), (.372, .07), (.345, .11), (.31, .10), (.295, .05)], lip, c, (0, 1, 0), 36, 40); disc(m, (0, 1.615 if v == 'pl' else 1.64, 3.56), (0, 1, 0), .30, 'fan' if v == 'pl' else 'plug', 32)
    if not Z.LOW and v == 'pl': turn(m, [(.12, 0), (.11, .05), (.05, .08), (0, .085)], 'alu', (0, 1.62, 3.56), (0, 1, 0), 18, 40)


def exhaust(m, s, v):
    bt = v == 'bt'; a, c, d = EXH[v]; f = np.array([s, 1, 1]); a, c, d = a * f, c * f, d * f; L = .50; p = c - a * L - d; q = Mesh()
    turn(q, [(.262, 0), (.275, L - .12), (.298, L - .02), (.308, L), (.300, L + .010), (.286, L - .005), (.268, L - .10), (.245, .05)], 'black', (0, 0, 0), a, 40, 40); disc(q, a * (L - .035 if bt else .10), a, .284 if bt else .249, 'plug' if bt else 'dark', 28)
    for t in q.tris: m.tris.append(tuple((np.array(u) + d * (np.dot(u, a) / L) + p, (lambda k: k / np.linalg.norm(k))(np.array(n) - a * (np.dot(n, d) / L)), w) for u, n, w in t))                                   # труба БТ скошена назад, зріз дивиться вбік
    B = Body([(.14, -.03, .03, 0, .05, 2, 2), (.09, -.09, .09, 0, .13, 2, 2), (-.02, -.13, .13, 0, .20, 2, 2), (-.20, -.15, .15, 0, .23, 2, 2), (-.40, -.13, .13, 0, .18, 2, 2), (-.55, -.08, .08, 0, .08, 2, 2), (-.62, -.02, .02, 0, .02, 2, 2)], 'side'); q = Mesh(); B.mesh(q, np.linspace(B.y0, B.y1, 4 if Z.LOW else 14), np.linspace(0, 1, 5 if Z.LOW else 11), uvf=lambda y, t: Z.uv('dark' if v == 'pl' else 'main', .3 + .4 * t, .5)); m.tris += moved(q, s * .69, 0, 3.17).tris


def floats(m, s):
    shell(m, FLOAT, 'float', 16, 29, (s * FX, 0, 0)); T = np.linspace(0, 1, 7 if Z.LOW else 25); P = FLOAT.pos(np.full(len(T), FLOAT.y0), T); C = (s * FX, 0, 0)
    for a, b, ta, tb in zip(P, P[1:], T, T[1:]): u, w = Z.uv('float', .002, ta), Z.uv('float', .002, tb); face(m, [tuple(np.multiply(q, (e, 1, 1)) + C) for q, e in ((a, -1), (a, 1), (b, 1), (b, -1))], (0, -1, 0), [u, u, w, w])
    x = s * 1.74; P = [(-2.30, .16), (-2.46, -.05), (-2.59, -.10), (-3.96, .30), (-3.96, .42)]
    for e in (-1, 1): face(m, [(x + e * .014, *p) for p in P], (e, 0, 0), [Z.uv('low', .3 + p[0] / 8, .5) for p in P])
    for a, b in zip(P[:4], P[1:4]): n = np.array([0, b[1] - a[1], a[0] - b[0]]); n = n if n[2] < 0 else -n; face(m, [(x - .014, *a), (x + .014, *a), (x + .014, *b), (x - .014, *b)], n / np.linalg.norm(n), [Z.uv('low', .4, .5)] * 4)
    turn(m, [(.05, -.02), (.05, .02), (.035, .05), (0, .06)], 'lgrn' if s > 0 else 'lred', (s * (FX + .695), -1.43, .60), (s, 0, 0), 14, 40)
    # трапецієвий обтічник стійки під поплавцем
    A, B = [(1.27, -.60), (1.97, -.60), (1.97, -1.02), (1.27, -1.02)], [(1.46, -.66), (1.76, -.66), (1.76, -.93), (1.46, -.93)]; f = lambda Q, z: [np.array([s * x, y, z]) for x, y in Q]; A, B = f(A, .30), f(B, -.14)
    for i in range(4): j = (i + 1) % 4; P = [A[i], A[j], B[j], B[i]]; n = np.cross(P[1] - P[0], P[3] - P[0]); c = np.mean(P, 0) - (s * 1.61, -.81, .1); n = n if n @ c > 0 else -n; face(m, P, n / np.linalg.norm(n), [Z.uv('rdm', *u) for u in ((.35, .15), (.55, .15), (.55, .4), (.35, .4))])
    face(m, B, (0, 0, -1), [Z.uv('rdm', .5, .3)] * 4)


def maingear(m, s):
    x, y, z = s * 1.59, -1.14, -.61
    for e in (-1, 1): tyre(m, x + e * .17, y, z, .30, .17, 'wheel', 36)
    pipe(m, [(x - .20, y, z), (x + .20, y, z)], .045, 'steel', 14); pipe(m, [(x, -.80, -.10), (x, -.76, -.36)], .062, 'alu', 16); pipe(m, [(x, -.76, -.34), (x, -.72, -.55)], .045, 'steel', 14); turn(m, [(.075, 0), (.08, .02), (.08, .07), (.06, .085)], 'alu', (x, -.77, -.33), (0, .1, 1), 18, 40)
    for e in (-1, 1): pipe(m, [(x + e * .055, -.72, -.54), (x + e * .055, y, z)], .032, 'alu', 10)                                                       # важіль
    pipe(m, [(x, -1.04, -.56), (x, -.95, -.24)], .034, 'steel', 12); pipe(m, [(x, -.95, -.26), (x, -.92, -.10)], .046, 'alu', 12); pipe(m, [(x, -.82, -.24), (x, -1.40, -.12), (x, -1.86, .16)], .032, 'low', 10, bend=.05); pipe(m, [(x - s * .20, -1.62, .14), (x, -1.30, -.14)], .022, 'steel', 8)
    if not Z.LOW: pipe(m, [(x + .08, -.70, .0), (x + .10, -.68, -.3), (x + .07, -.90, -.52)], .010, 'black', 6, bend=.05); box(m, x - .09, x + .09, -.80, -.66, -.62, -.50, 'steel', .015)


def nosegear(m, s):
    x, y, z = s * .95, 3.06, -.655; tyre(m, x, y, z, .235, .19, 'wheeln', 34); pipe(m, [(x - .16, y, z), (x + .16, y, z)], .032, 'steel', 12)
    pipe(m, [(x, 3.27, .30), (x, 3.29, -.14)], .062, 'alu', 16); pipe(m, [(x, 3.29, -.12), (x, 3.31, -.40)], .046, 'steel', 14); turn(m, [(.075, 0), (.08, .02), (.08, .07), (.06, .085)], 'alu', (x, 3.29, -.18), (0, 0, 1), 18, 40); turn(m, [(.05, -.09), (.06, -.07), (.06, .07), (.05, .09)], 'alu', (x, 3.31, -.42), (1, 0, 0), 14, 40)
    for e in (-1, 1): pipe(m, [(x + e * .07, 3.40, -.44), (x + e * .135, 3.24, -.54), (x + e * .135, y, z)], .030, 'alu', 10, bend=.04); pipe(m, [(x + e * .07, 3.30, -.42), (x + e * .07, 3.41, -.44)], .028, 'alu', 8)
    pipe(m, [(x, 3.36, -.10), (x, 3.42, -.44)], .024, 'steel', 8); pipe(m, [(x - s * .02, 3.23, -.02), (x - s * .02, 2.72, .13)], .030, 'alu', 10)
    if not Z.LOW: pipe(m, [(x + .07, 3.24, .10), (x + .10, 3.22, -.15), (x + .08, 3.30, -.38)], .010, 'black', 6, bend=.05); box(m, x - .05, x + .05, 3.17, 3.24, -.08, .02, 'steel', .012)
    # ніша колеса: темна коробка за прорізом днища
    zc = .98; lz = lambda x_, y_: float(np.interp(x_, *BOT.pos(np.full(40, y_), np.linspace(0, 1, 40))[:, [0, 2]].T)) + .015; ys = np.linspace(3.22, 4.60, 3 if Z.LOW else 7); f = [Z.uv('side', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]
    for a, b in zip(ys, ys[1:]):
        face(m, [(s * .69, a, lz(.69, a)), (s * .69, b, lz(.69, b)), (s * .69, b, zc), (s * .69, a, zc)], (s, 0, 0), f); xa, xb = (float(BOT.pos(np.array([q]), np.array([1.]))[0, 0]) - .03 for q in (a, b)); face(m, [(s * .69, a, zc), (s * xa, a, zc), (s * xb, b, zc), (s * .69, b, zc)], (0, 0, -1), [Z.uv('dark', .5, .5)] * 4)
        face(m, [(s * xa, a, lz(xa, a)), (s * xb, b, lz(xb, b)), (s * xb, b, zc), (s * xa, a, zc)], (-s, 0, 0), f)
    for y_, n in ((3.22, 1), (4.60, -1)): e = float(BOT.pos(np.array([y_]), np.array([1.]))[0, 0]) - .03; face(m, [(s * .69, y_, lz(.69, y_)), (s * e, y_, lz(e, y_)), (s * e, y_, zc), (s * .69, y_, zc)], (0, n, 0), f)


def rotor(m):
    lo = Z.LOW; turn(m, [(.36, 0), (.36, .02), (.27, .05), (.22, .055)], 'hub', (0, 0, 4.03), (0, 0, 1), 28, 40); pipe(m, [(0, 0, 4.0), (0, 0, 4.72)], .105, 'steel', 20)
    turn(m, [(.12, 0), (.31, .005), (.335, .035), (.31, .07), (.14, .08)], 'hub', (0, 0, 4.19), (0, 0, 1), 30, 40); turn(m, [(.12, 0), (.25, .01), (.26, .05), (.12, .065)], 'steel', (0, 0, 4.29), (0, 0, 1), 26, 40)                                     # автомат перекосу
    turn(m, [(.10, -.13), (.22, -.12), (.245, -.07), (.245, .07), (.22, .115), (.17, .13)], 'hub', (0, 0, HZ), (0, 0, 1), 30, 40); turn(m, [(.10, .12), (.10, .20), (.175, .205), (.18, .22), (.18, .37), (.165, .405), (.10, .42), (0, .422)], 'alu', (0, 0, HZ), (0, 0, 1), 26, 30)     # втулка й бачок
    if not lo:
        for q in range(8): a = q * math.pi / 4; pipe(m, [(.13 * math.cos(a), .13 * math.sin(a), HZ + .11), (.13 * math.cos(a), .13 * math.sin(a), HZ + .21)], .010, 'steel', 6)
    S = [(.120, .15, .070, 7), (.150, .20, .055, 7), (.180, .26, .050, 6), (.188, .50, .058, 6), (.196, .52, .060, 6), (.35, .52, .060, 4), (.55, .52, .058, 3), (.75, .52, .056, 2), (.90, .52, .054, 1), (.988, .52, .050, 1), (1.0, .47, .024, 1)]
    one = moved(made(blade, 10.645, 'blade', S if not lo else [S[i] for i in (0, 2, 4, 7, 10)], (0, 0, 0), 0), pitch=math.pi / 2); one.tris = [tuple((np.array(p) - (0, 0, .74 * (p[0] / 10.645) ** 2), n, u) for p, n, u in t) for t in one.tris]
    for k in range(5):
        a = math.radians(20 + 72 * k); e = np.array([math.cos(a), math.sin(a), 0]); f = np.array([-e[1], e[0], 0]); P = lambda r, h=0, w=0: tuple(e * r + f * w + (0, 0, HZ + h)); m.tris += moved(one, 0, 0, HZ, a).tris
        pipe(m, [P(.18), P(.52)], .085, 'hub', 14); turn(m, [(.07, 0), (.105, .015), (.105, .14), (.07, .155)], 'black', P(.38), e, 18, 40); turn(m, [(.08, 0), (.105, .02), (.098, .28), (.12, .33), (.12, .40), (.07, .41)], 'hub', P(.54), e, 20, 35); pipe(m, [P(.93), P(1.36, -.012)], .058, 'steel', 12)
        if lo: continue
        for h in (-.07, .07): sheet(m, [P(.90, h, -.08), P(1.34, h * .7, -.10), P(1.34, h * .7, .10), P(.90, h, .08)], (0, 0, np.sign(h)), 'steel', .018)
        for r in (.97, 1.10, 1.24):
            for w in (-.05, .05): pipe(m, [P(r, -.078, w), P(r, .078, w)], .015, 'steel', 6)
        pipe(m, [P(.28, 0, .10), P(.33, .03, .26)], .050, 'hub', 12); pipe(m, [P(.40, .02, .13), P(.72, .03, .15)], .038, 'black', 12); pipe(m, [P(.62, -.04, -.07), P(.58, -.05, -.24), P(.42, -.06, -.28)], .030, 'steel', 8, bend=.04); pipe(m, [P(.42, -.07, -.28), P(.30, -.35, -.14)], .018, 'steel', 8); pipe(m, [P(.16, .13, .04), P(.60, .11, .04)], .010, 'black', 6)
    if not lo: pipe(m, [(0, -.30, 4.05), (0, -.32, 4.24)], .028, 'steel', 8)


def tail(m):
    PYL.mesh(m, 14, sides=(1,)); x, y, z = TIP                                                               # кільова балка: x - товщина, лівий бік тим самим листом
    turn(m, [(0, -.25), (.10, -.245), (.17, -.20), (.195, -.10), (.195, .10), (.215, .105), (.215, .135), (.18, .14), (.165, .24), (.125, .32), (.115, .60), (.145, .61), (.145, .67), (.07, .69)], 'main', (.02, y - .06, z), (-1, 0, 0), 26, 35); pipe(m, [(-.62, y - .06, z), (x + .04, y - .06, z)], .045, 'steel', 14)
    c = np.array([x, y - .06, z]); turn(m, [(.05, -.09), (.11, -.08), (.12, .03), (.08, .09), (.05, .10), (.05, .16), (0, .165)], 'black', c, (-1, 0, 0), 22, 40)
    S = [(.13, .12, .055, 9), (.20, .14, .045, 9), (.235, .28, .040, 8), (.6, .28, .034, 6), (.95, .28, .030, 5), (1.0, .25, .014, 5)]; one = made(blade, 1.955, 'tblade', S if not Z.LOW else [S[i] for i in (0, 2, 5)], (0, 0, 0), 0)
    for k in range(3):
        a = math.radians(95 + 120 * k); q = moved(one, roll=-a); m.tris += moved(q, *c, math.pi / 2).tris; e = np.mean([p for t in q.tris for p, _, _ in t], 0); e = np.array([-e[1], e[0], e[2]]); e[0] = 0; e /= np.linalg.norm(e); pipe(m, [tuple(c + e * .05), tuple(c + e * .40)], .048, 'black', 12)
        if not Z.LOW: f = np.cross(e, (1, 0, 0)); pipe(m, [tuple(c + e * .25 + f * .07), tuple(c + e * .25 + f * .09 - (.12, 0, 0)), tuple(c + e * .06 - (.15, 0, 0))], .014, 'steel', 6, bend=.02); turn(m, [(.055, 0), (.065, .02), (.065, .10), (.05, .12)], 'steel', tuple(c + e * .16), e, 14, 40)
    turn(m, [(0, 0), (.035, 0), (.035, .05), (0, .08)], 'lred', (.02, -12.90, 4.42), (0, -1, 0), 14, 40)
    # хвостовий поплавець на фермі
    B = Body([(-11.66, -.02, .02, 0, .03, 2, 2), (-11.60, -.05, .035, 0, .11, 2, 2), (-11.42, -.085, .05, 0, .20, 2, 2), (-11.10, -.10, .06, 0, .245, 2, 2), (-10.78, -.085, .05, 0, .20, 2, 2), (-10.60, -.05, .035, 0, .11, 2, 2), (-10.54, -.02, .02, 0, .03, 2, 2)], 'side'); q = Mesh(); B.mesh(q, np.linspace(B.y0, B.y1, 5 if Z.LOW else 15), np.linspace(0, 1, 5 if Z.LOW else 13), uvf=lambda y, t: Z.uv('main', .4, min(max(t, .1), .9))); m.tris += moved(q, 0, 0, 1.79).tris
    for s in (-1, 1): pipe(m, [(s * .19, -10.16, 2.68), (s * .10, -10.86, 1.82)], .026, 'main', 10); pipe(m, [(s * .17, -11.02, 2.72), (s * .10, -11.10, 1.82)], .030, 'main', 10)
    pipe(m, [(0, -11.03, 2.70), (0, -11.30, 1.82)], .022, 'main', 8); turn(m, [(.05, 0), (.05, .07), (.03, .09), (0, .095)], 'black', (0, -11.15, 1.70), (0, 0, -1), 12, 40)


def fittings(m, v):
    lo = Z.LOW; X = lambda y, z, s, o=.0: s * (hx(y, z) + o)
    box(m, -.31, .31, -6.98, -5.95, 2.17, 2.55, 'main', .03); [disc(m, (s * .155, -6.46, 2.168), (0, 0, -1), .13, 'dark', 20) for s in (-1, 1)]                                                                      # доплерівський блок
    for y, h, w, l in ((-6.10, .42, .20, .22), (-7.45, .36, .17, .18)):
        z = top(BOOM, y, 0); P = [(y + w / 2, z - .04), (y - w / 2, z - .04), (y - w / 2 - l, z + h), (y + w / 2 - l - .05, z + h)]
        for e in (-1, 1): face(m, [(e * .014, *q) for q in P], (e, 0, 0), [Z.uv('main', .4 + q[0] / 40, .5) for q in P])
        for a, b in zip(P, P[1:] + P[:1]): n = np.array([0, b[1] - a[1], a[0] - b[0]]); n = n if n[1:] @ (np.add(a, b) / 2 - np.mean(P, 0)) > 0 else -n; face(m, [(-.014, *a), (.014, *a), (.014, *b), (-.014, *b)], n / np.linalg.norm(n), [Z.uv('main', .4, .5)] * 4)
    pipe(m, [(0, -5.35, 3.38), (0, -5.35, 3.78)], .012, 'main', 6); turn(m, [(.055, 0), (.055, .03), (.045, .07), (.02, .10), (0, .105)], 'lred', (0, -6.88, top(BOOM, -6.88, 0) - .01), (0, 0, 1), 16, 40)
    # рейки й двері, відкосувачі, ручки, гачок лебідки
    pipe(m, [(X(y, 2.17, -1, .025), y, 2.17) for y in (3.18, 1.30)], .022, 'black', 8, bend=0); pipe(m, [(X(y, .635, -1, .03), y, .635) for y in (3.18, 1.45)], .020, 'main', 8, bend=0)
    for s in (-1, 1):
        x = s * .95; pipe(m, [(s * .90, 4.31, 2.18), (s * 1.17, 4.33, 2.52)], .016, 'alu', 8); pipe(m, [(s * 1.17, 4.24, 2.525), (s * 1.17, 4.46, 2.525)], .020, 'alu', 8)                                             # приймачі тиску над кабіною
        pipe(m, [(X(y, 2.235, s, .035), y, 2.235) for y in (4.22, 3.9, 3.55)], .012, 'main', 6, bend=0); box(m, *sorted((s * (hx(4.1, 1.22) + .0), s * (hx(4.1, 1.22) + .06))), 3.57, 4.55, 1.205, 1.235, 'main', .006)                        # водостік і полиця блистера
        if lo: continue
        q = lambda x_, z_, o=.02: _front(s * x_, z_, o); pipe(m, [q(.62, 1.55), q(.62, 1.56, .06), q(.50, 1.80, .05), q(.47, 2.05, .03)], .010, 'black', 6, bend=.02); pipe(m, [q(.35, 1.80, .02), q(.44, 2.0, .02), q(.52, 2.2, .02)], .010, 'black', 6, bend=0); pipe(m, [q(.66, 1.56), q(.55, 1.85, .04)], .007, 'black', 6)
    for y in (3.98, 3.86): pipe(m, [(.12, y, top(SIDE, y, .12) - .02), (.12, y - .03, top(SIDE, y, .12) + .22)], .009, 'alu', 6)
    # лебідка над лівими дверима
    if not lo:
        a = X(2.95, 2.2, -1); pipe(m, [(a, 2.98, 2.24), (a - .30, 2.92, 2.44), (a - .34, 2.62, 2.42)], .022, 'black', 8, bend=.05); pipe(m, [(a, 2.62, 2.26), (a - .34, 2.62, 2.42)], .020, 'black', 8); pipe(m, [(a + .03, 2.80, 2.36), (a - .33, 2.80, 2.43)], .018, 'black', 8); turn(m, [(.05, 0), (.075, .01), (.075, .16), (.05, .17)], 'steel', (a - .30, 2.52, 2.40), (0, 1, 0), 16, 40); pipe(m, [(a - .36, 2.80, 2.42), (a - .36, 2.80, 2.20)], .008, 'steel', 6); turn(m, [(.02, 0), (.035, .01), (.035, .06), (.02, .07)], 'black', (a - .36, 2.80, 2.13), (0, 0, 1), 12, 40)
        for y, z in ((-1.02, 1.93), (-2.65, 1.62), (-3.52, 1.18), (.95, 2.32)): b = X(y, z, -1); pipe(m, [(b, y + .08, z), (b - .05, y + .08, z), (b - .05, y - .08, z), (b, y - .08, z)], .009, 'main', 6, bend=.02)
        for y, z in ((-1.05, 1.93), (-2.6, 1.40)): b = X(y, z, 1); pipe(m, [(b, y + .08, z), (b + .05, y + .08, z), (b + .05, y - .08, z), (b, y - .08, z)], .009, 'main', 6, bend=.02)
        pipe(m, [(0, -2.9, 3.44), (0, -2.95, 3.56), (0, -9.0, 3.40)], .004, 'black', 4, bend=0)
    if v == 'bt':
        # паливний обігрівач і довга рейка на правому борту
        B = Body([(2.16, -.12, .10, 0, .12, 2.2, 2.2), (2.12, -.21, .19, 0, .20, 2.4, 2.4), (2.0, -.265, .25, 0, .265, 2.6, 2.6), (1.40, -.27, .27, 0, .28, 2.6, 2.6), (.52, -.27, .27, 0, .275, 2.6, 2.6), (.30, -.23, .23, 0, .235, 2.4, 2.4), (.18, -.14, .14, 0, .14, 2, 2)], 'pod'); q = Mesh(); B.mesh(q, sorted(set(B.S[:, 0]) | set(np.linspace(.18, 2.16, 7))), np.linspace(0, 1, 7 if lo else 19)); B.cut(q, B.y1, 1, 'pod', N=9); B.cut(q, B.y0, -1, 'pod', N=9); m.tris += moved(q, 1.09, 0, 2.36).tris
        turn(m, [(.10, 0), (.115, .02), (.11, .08), (.085, .08), (.08, .01)], 'main', (1.17, 2.12, 2.37), (0, 1, 0), 20, 40); disc(m, (1.17, 2.17, 2.37), (0, 1, 0), .085, 'dark', 18); turn(m, [(.05, 0), (.055, .05), (.035, .06)], 'black', (1.345, 1.55, 2.40), (1, 0, .1), 14, 40)
        P = [(X(y, 1.13, 1, .02), y, 1.13) for y in (1.75, -1.90)]; [pipe(m, [(x, y, z + d) for x, y, z in P], .062, 'main', 10, bend=0) for d in (-.045, .0, .045)]


def _front(x, z, o):
    """точка на лобі кабіни над (x, z), винесена на o вперед-угору"""
    ys = np.linspace(4.4, 5.6, 160); q = np.array([hx(y, z) if LIN(TOP, y, 1) > z else 0. for y in ys]); y = float(np.interp(-abs(x), -np.maximum.accumulate(q[::-1])[::-1], ys)); return (x, y + o * .75, z + o * .65)


def blister(m, g, s):
    """випуклі зсувні вікна льотчиків: рама зі скругленням і шибка"""
    n = 6 if Z.LOW else 17; c = np.array(BF, float); w = np.linspace(0, 1, n); V, U = np.meshgrid(w, w, indexing='ij'); Y, Q = ((1 - U) * (1 - V) * c[1][i] + U * (1 - V) * c[0][i] + U * V * c[3][i] + (1 - U) * V * c[2][i] for i in (0, 1))                       # сітка точно по чотирикутнику рами
    e = np.minimum.reduce([U, 1 - U, V, 1 - V]) * 1.0; X = np.array([[hx(y, z) for y, z in zip(a, b)] for a, b in zip(Y, Q)]) + np.where(e < 1e-6, -.012, .018 + .075 * np.sqrt(np.clip(e / .30, 0, 1))); P = np.stack([X, Y, Q], -1); N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); N *= np.where(N[..., :1] < 0, -1, 1); N /= np.linalg.norm(N, axis=2, keepdims=True); f = np.array([s, 1, 1])
    for M, key, o in ((m, 'blis' + ('R' if s > 0 else 'L'), 0.), (g, 'glass', .008)):
        uv = (lambda p: Z.uv(key, p[1] - 3.55, p[2] - 1.23)) if key != 'glass' else (lambda p: Z.uv('glass', .5, min(max(p[2] - 1.23, .05), .95)))
        for i in range(n - 1):
            for j in range(n - 1):
                I = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                if key == 'glass' and min(e[k] for k in I) < 1e-6: continue
                for t in ((0, 1, 2), (0, 2, 3)):
                    p = [P[I[k]] - N[I[k]] * o for k in t]; Z.add_tri(M, [a * f for a in p], [N[I[k]] * f for k in t], [uv(a) for a in p]); Z.add_tri(M, [(a - (.004, 0, 0)) * f for a in p], [-N[I[k]] * f for k in t], [uv(a) for a in p])


def interior(m):
    lo = Z.LOW; zf = .78; U = ((0, 0), (1, 0), (1, 1), (0, 1)); q = lambda x0, x1, y0, y1, z, k: face(m, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], (0, 0, 1), [Z.uv(k, *u) for u in U]); q(-1.05, 1.05, 3.3, 4.75, zf, 'floor'); q(-1.10, 1.10, -2.25, 3.3, .55, 'floor')
    for y, n in ((3.30, 1), (3.26, -1), (-2.25, 1)): W = lambda z: hx(y, z) - .06; [face(m, [(a * W(.7), y, .6), (b * W(.7), y, .6), (b * W(1.6), y, 1.6), (a * W(1.6), y, 1.6)], (0, n, 0), [Z.uv('wall', *u) for u in U]) or face(m, [(a * W(1.6), y, 1.6), (b * W(1.6), y, 1.6), (b * W(2.4), y, 2.4), (a * W(2.4), y, 2.4)], (0, n, 0), [Z.uv('wall', *u) for u in U]) for a, b in ((-1, 1),)]
    # приладові дошки льотчиків, пульт між ними
    for x in (-.52, .52):
        A = [(x - .33, 4.78, 1.10), (x + .33, 4.78, 1.10), (x + .33, 4.90, 1.60), (x - .33, 4.90, 1.60)]; face(m, A, (0, -.97, .23), [Z.uv('panel', *u) for u in U]); face(m, [(a, b + .06, c) for a, b, c in A], (0, .97, -.23), [Z.uv('dark', .5, .5)] * 4); sheet(m, [(x - .35, 4.70, 1.62), (x + .35, 4.70, 1.62), (x + .33, 4.98, 1.60), (x - .33, 4.98, 1.60)], (0, 0, 1), 'dark', .02)
    box(m, -.19, .19, 4.35, 4.85, zf, 1.02, 'side', .02); face(m, [(-.17, 4.34, 1.03), (.17, 4.34, 1.03), (.17, 4.80, 1.40), (-.17, 4.80, 1.40)], (0, -.63, .78), [Z.uv('ped', *u) for u in U]); [face(m, [(s * .17, 4.34, 1.03), (s * .17, 4.80, 1.03), (s * .17, 4.80, 1.40)], (s, 0, 0), [Z.uv('side', .5, .5)] * 3) for s in (-1, 1)]
    sheet(m, [(-.95, 4.72, 1.08), (.95, 4.72, 1.08), (.55, 5.25, 1.30), (-.55, 5.25, 1.30)], (0, -.2, 1), 'side', .02); box(m, -.42, .42, 3.95, 4.40, 2.36, 2.46, 'dark', .02)
    for x in (-.52, .52):
        y = 3.98; box(m, x - .24, x + .24, y - .22, y + .26, 1.10, 1.22, 'seat', .04); r = Mesh(); box(r, -.24, .24, -.06, .06, 0, .68, 'seat', .045); m.tris += moved(r, x, y - .24, 1.18, pitch=.15).tris; r = Mesh(); box(r, -.13, .13, -.05, .05, .70, .90, 'seat', .04); m.tris += moved(r, x, y - .24, 1.18, pitch=.15).tris; box(m, x - .20, x + .20, y - .20, y + .20, zf, 1.10, 'black', .02)
        if not lo: pipe(m, [(x, y + .45, zf), (x, y + .50, 1.05), (x, y + .30, 1.32), (x, y + .30, 1.46)], .020, 'black', 8, bend=.08); pipe(m, [(x - .30, y - .1, .95), (x - .30, y + .28, 1.22)], .022, 'black', 8); [box(m, x + e * .12 - .05, x + e * .12 + .05, 4.70, 4.76, .92, 1.06, 'steel', .01) for e in (-1, 1)]
    # салон: пульти оператора й лави
    box(m, .55, 1.02, 1.9, 2.9, .55, 1.45, 'side', .03); box(m, .62, .98, 2.0, 2.8, 1.45, 1.85, 'dark', .03); box(m, .60, 1.05, -.9, 1.2, .95, 1.02, 'seat', .03); box(m, -1.05, -.60, -1.9, 1.0, .95, 1.02, 'seat', .03)


def build(v):
    lo = Z.LOW; m, g = Mesh(), Mesh(); S = [q[0] for q in TOP]; F = [3.2, 3.45, 3.85, 4.15, 4.45, 4.52, 4.66, 4.93, 5.06, 5.19, 5.29, 5.355, 5.405, 5.46, 5.52, 5.575, 5.62, 5.65]; R = [-4.65, -4.42, -4.15, -3.75, -3.25, -2.75, -2.3, -1.5, -.75, 0, .75, 1.5, 2.25, 2.8]
    ys = sorted({round(q, 4) for q in (*S, *F, *R)}); ys = sorted({ys[0], ys[-1], -4.87, -4.55, -4.0, -3.0, 0, 3.3, 4.0, 4.6, 4.78, 5.0, 5.25, 5.43, 5.55, 5.64}) if lo else ys; ts, tb = np.linspace(0, 1, 13 if lo else 43), np.linspace(0, 1, 5 if lo else 15)
    SIDE.mesh(m, ys, ts, 'fusR', sides=(1,)); SIDE.mesh(m, ys, ts, 'fusL', sides=(-1,)); BOT.mesh(m, ys, tb, 'bot')
    P = [SIDE.pos(np.full(9, SIDE.y0), np.linspace(0, 1, 9)), BOT.pos(np.full(5, SIDE.y0), np.linspace(1, 0, 5))]; r = np.concatenate([P[0][::-1], P[1]]); r = np.concatenate([r, r[::-1] * (-1, 1, 1)]); Z.cap(m, list(r), (0, -1, 0), lambda p, n, c: Z.uv('fusR', .001, .6))
    r = np.concatenate([SIDE.pos(np.full(7, SIDE.y1), np.linspace(1, 0, 7)), BOT.pos(np.full(5, SIDE.y1), np.linspace(1, 0, 5))]); r = np.concatenate([r, r[::-1] * (-1, 1, 1)]); Z.cap(m, list(r), (0, 1, 0), lambda p, n, c: Z.uv('fusR', .999, .3))
    a0, a1 = -2.3, 5.2; yi = sorted({a0, a1} | {y for y in ys if a0 < y < a1}); [SIDE.mesh(m, yi, ts[::1 if lo else 2], inset=.05, flip=True, sides=(s,), uvf=lambda y, t, k=k: Z.uv(k, (y - a0) / (a1 - a0), t)) for s, k in ((1, 'inR'), (-1, 'inL'))]
    f = lambda y, t: Z.uv('glass', .5, min(max(float(t), .05), .95)); tw = [t for t in ts if .28 < t < .55]
    for Q, T in (([y for y in ys if 4.25 < y < 5.5], [t for t in ts if t > .18]), ([y for y in ys if -2.4 < y < 3.25], tw)): SIDE.mesh(g, Q, T, inset=.016, flip=True, uvf=f); SIDE.mesh(g, Q, T, inset=.014, uvf=f)
    for s in (-1, 1): blister(m, g, s); exhaust(m, s, v); floats(m, s); maingear(m, s); nosegear(m, s)
    shell(m, BOOM, 'boomR', 14, 29, sides=(1,)); shell(m, BOOM, 'boomL', 14, 29, sides=(-1,)); shell(m, COWL, 'cowl', 16, 31, t0=.08); shell(m, RDM, 'rdm', 18, 25); intakes(m, v); STAB.mesh(m, 12); tail(m); rotor(m); interior(m); fittings(m, v); return stand([m, g], 1)


def export(v, lods):
    def get(i):
        k = v, Z.LOW
        if k not in CACHE: CACHE[k] = build(v)
        return CACHE[k][i].tris
    K.name = 'mi14_' + v; K.export('aircraft/mi14_' + v, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


LODS = ((False, 0, 300), (True, 300, 5000))
if __name__ == '__main__':
    for v in sys.argv[2:] or ('pl', 'bt'): tex(v); export(v, LODS)
