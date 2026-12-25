"""Важкий вертоліт Мі-26 на стоянці: aircraft/mi26_white (білий) і mi26_camo (піщано-оливковий камуфляж), обидва без розпізнавальних знаків.

Розміри: несний гвинт 32,0 м, кермовий 7,61 м, фюзеляж 33,73 м, довжина з гвинтами 40,03 м, висота до втулки 8,15 м, база шасі 8,95 м - загальновідомі дані типу; решту знято з фото Wikimedia Commons спільною прив'язкою шести камер (похибка 1-3 пікселі):
«Mil Mi-26, United Nations (Ukraine - Army) AN2340982» (Igor Bubin), «Mil Mi-26, United Nations AN1351910», «AN1509728», «Mi-26 095» (Geromat), «RA-06087 Mil Mi-26T (7410082064)» і фото київського музею.
Деталі: «Mil Mi-26T AN1743680», «Миль Ми-26-27 34001212007, Минск - Боровая RP16073» (Pavel Adzhigildaev).
Припущення: колія шасі взята за фото (зовнішні колеса на 3,03 м від осі), перерізи між виміряними шпангоутами, профілі оперення, кабіна за склом, малюнок камуфляжу. Бортових номерів, емблем і знаків СРСР немає.
Осі: x праворуч, y ніс, z вгору; вісь несного гвинта в нулі. Запуск: python make_mi26.py [тека виводу] [mi26_white mi26_camo]"""
import math
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import make_skp11 as Z
from airframe import Body, Skin, Wing, blade, soft, stand
from asset_kit import Kit, Mesh, face, made, moved, sheet, turn
from make_aeroclub import beads, common, tyre
from make_il38 import aa, window
from make_mi2 import sdf
from make_stand_equipment import box, pipe

YS, YN, YK = -4.5, 10.72, 9.3                                                             # шпангоут за салоном, рознім обтічника РЛС, початок згущеної розгортки носа
REG = {'fusR': (0, 0, 4096, 1040), 'fusL': (0, 1040, 4096, 1040), 'rear': (0, 2080, 1740, 680), 'boom': (1740, 2080, 1260, 420), 'under': (1740, 2500, 1260, 260), 'lob': (3000, 2080, 1096, 1096),
       'nac': (0, 2760, 620, 416), 'naci': (620, 2760, 280, 416), 'pyl': (900, 2760, 900, 416), 'fanc': (1800, 2760, 420, 300), 'dome': (2220, 2760, 260, 260), 'exh': (2220, 3020, 260, 156), 'side': (1800, 3060, 236, 116), 'fin': (2480, 2760, 520, 416),
       'bladeT': (0, 3176, 2560, 110), 'bladeB': (0, 3286, 2560, 110), 'stT': (0, 3396, 640, 170), 'stB': (0, 3566, 640, 170), 'tblade': (640, 3396, 1000, 100), 'inR': (640, 3496, 1280, 160), 'inL': (640, 3656, 1280, 160), 'hub': (1640, 3396, 200, 100),
       'rubber': (1840, 3396, 64, 64), 'glass': (1904, 3396, 64, 64), 'dark': (1968, 3396, 64, 64), 'lred': (2032, 3396, 64, 64), 'lgrn': (2096, 3396, 64, 64), 'inner': (2160, 3396, 64, 64), 'lamp': (2240, 3396, 100, 100), 'grille': (2340, 3396, 200, 100),
       'wheel': (1920, 3500, 180, 180), 'wheeln': (2100, 3500, 180, 180), 'fan': (2280, 3500, 180, 180), 'seat': (1920, 3684, 160, 160), 'floor': (2080, 3684, 200, 160), 'wall': (2280, 3684, 200, 160), 'panel': (0, 3740, 300, 200),
       'steel': (2560, 3176, 1536, 40), 'black': (2560, 3216, 1536, 40), 'main': (2560, 3256, 1536, 40), 'alu': (2560, 3296, 1536, 40), 'arm': (2560, 3336, 1536, 40), 'tread': (2560, 3376, 1536, 256)}
K = Kit('mi26', REG, 4096, 4096, ('steel', 'black', 'main', 'alu', 'arm'), 26); K.nml = 'mi26'
FONT = 'C:/Windows/Fonts/arialbd.ttf'

# фюзеляж: (y, низ, верх, рівень найбільшої ширини, півширина, показники опуклості верху й низу)
FUS = Body([(12.08, 2.13, 2.17, 2.15, .02, 2, 2), (12.065, 2.05, 2.26, 2.15, .11, 2, 2), (12.0, 1.96, 2.40, 2.16, .23, 2, 2), (11.84, 1.86, 2.55, 2.17, .37, 2, 2), (11.5, 1.68, 2.77, 2.19, .57, 2, 2), (11.2, 1.56, 2.90, 2.21, .71, 2, 2), (10.95, 1.48, 2.98, 2.23, .825, 2, 2), (10.72, 1.42, 3.02, 2.26, .925, 2.05, 2.05),
            (10.66, 1.40, 3.04, 2.28, .945, 2.1, 2.05), (10.60, 1.385, 3.13, 2.29, .965, 2.2, 2.1), (10.41, 1.34, 3.42, 2.33, 1.03, 2.5, 2.15), (10.24, 1.30, 3.67, 2.37, 1.08, 2.6, 2.2), (10.14, 1.28, 3.74, 2.38, 1.11, 2.55, 2.2), (10.0, 1.255, 3.82, 2.39, 1.16, 2.45, 2.25), (9.56, 1.20, 4.00, 2.42, 1.315, 2.25, 2.35), (9.3, 1.175, 4.09, 2.44, 1.38, 2.2, 2.4), (8.6, 1.10, 4.29, 2.47, 1.54, 2.2, 2.6), (7.7, 1.02, 4.46, 2.49, 1.69, 2.25, 2.8),
            (6.1, .85, 4.60, 2.50, 1.81, 2.4, 3), (5.4, .81, 4.64, 2.50, 1.85, 2.5, 3), (4, .765, 4.67, 2.50, 1.90, 2.6, 3.1), (2, .69, 4.72, 2.5, 1.93, 2.7, 3.2), (0, .63, 4.95, 2.52, 1.94, 2.65, 3.2), (-2, .565, 5.25, 2.55, 1.94, 2.45, 3.2), (-3.4, .57, 5.36, 2.58, 1.94, 2.25, 3.2), (-4.5, .64, 5.38, 2.62, 1.94, 2.1, 3.1), (-5.5, .74, 5.385, 2.68, 1.93, 2, 3), (-6.7, .905, 5.36, 2.74, 1.91, 1.95, 2.8), (-7.8, 1.16, 5.33, 2.82, 1.88, 1.9, 2.6), (-8.7, 1.42, 5.29, 2.90, 1.84, 1.9, 2.4), (-9.3, 1.75, 5.27, 2.98, 1.80, 1.9, 2.3), (-9.7, 1.96, 5.25, 3.05, 1.75, 1.9, 2.2),
            (-10.2, 2.27, 5.12, 3.2, 1.62, 1.9, 2.1), (-10.7, 2.60, 4.95, 3.4, 1.42, 1.9, 2), (-11.15, 2.98, 4.75, 3.6, 1.17, 1.9, 2), (-11.6, 3.45, 4.5, 3.85, .82, 1.9, 2), (-11.95, 3.93, 4.2, 4.05, .30, 2, 2)], 'fusR')


class Part(Body):
    """частина розгортки фюзеляжу між двома шпангоутами: та сама поверхня, своя ділянка атласу; ніс розгорнуто втричі щільніше"""
    def __init__(self, B, a, b, key, nose=False): self.B, self.S, self.key, self.y0, self.y1 = B, B.S, key, a, b; self.f = (np.array([a, YK, b]), np.array([0, 1 - .225, 1])) if nose else (np.array([a, b]), np.array([0., 1]))

    def nrm(self, y, t): return self.B.nrm(np.asarray(y, float), t)

    def u(self, y): return np.interp(y, *self.f)

    def _pixels(self, kit, key):
        _, _, w, h = kit.reg[key or self.key]; y = np.interp((np.arange(w) + .5) / w, self.f[1], self.f[0]); t = 1 - (np.arange(h) + .5) / h; Y, T = np.meshgrid(y, t); P = self.pos(Y, T); d = np.linalg.norm(np.diff(P, axis=0, append=P[-1:]), axis=2); return Y, T, P, np.cumsum(d[::-1], 0)[::-1]


class Boom(Body):
    """балка: лише дуга над гострим нижнім ребром; пласке дно окремо"""
    def angle(self, y, t):
        u = np.linspace(0, 1, 121); a = u ** 1.5 * math.pi / 2; Y, k = np.unique(np.round(y, 6), return_inverse=True); k = k.reshape(y.shape); _, zt, zc, w, n, _ = (q[:, None] for q in self.sec(Y)); x, z = w * np.clip(np.cos(a), 0, 1) ** (2 / n), (zt - zc) * np.sin(a) ** (2 / n)
        L = np.concatenate([np.zeros((len(Y), 1)), np.cumsum(np.hypot(np.diff(x, axis=1), np.diff(z, axis=1)), 1)], 1); L /= L[:, -1:]; out = np.zeros(y.shape)
        for i in range(len(Y)): out[k == i] = np.interp(t[k == i], L[i], a)
        return out


class Pylon(Body):
    """обтічник редуктора: перерізи горизонтальні, рядок (рівень 0..1, задня й передня точки, найширше місце, півширина, показники спереду й ззаду); верхній зріз похилий"""
    def ztop(self, y): return np.interp(y, [-4.3, -3.6, -2.6, -1.8, 0, 1.3], [7.60, 7.62, 7.40, 7.23, 7.07, 6.98])

    def pos(self, y, t): P = super().pos(y, t); q = P[..., 2]; return np.stack([P[..., 0], q, 4.3 + P[..., 1] * (self.ztop(q) - 4.3)], -1)

    def nrm(self, y, t): n = super().nrm(y, t); P = self.pos(y, t); m = self.sec(np.asarray(y, float))[2]; s = np.sign(n[..., 0] * P[..., 0] + n[..., 1] * (P[..., 1] - m)); return n * np.where(s == 0, 1, s)[..., None]

    def _pixels(self, kit, key):
        _, _, w, h = kit.reg[key or self.key]; T, S = np.meshgrid((np.arange(w) + .5) / w, 1 - (np.arange(h) + .5) / h); P = self.pos(S, T); d = np.linalg.norm(np.diff(P, axis=1, append=P[:, -1:]), axis=2); return S, T, P, np.cumsum(d, 1)


FR, FL_, RE = Part(FUS, YS, YN, 'fusR', True), Part(FUS, YS, YN, 'fusL', True), Part(FUS, -11.95, YS, 'rear')
BOOM = Boom([(-9.0, 3.90, 5.24, 3.90, 1.60, 1.75, 2), (-9.7, 3.90, 5.25, 3.90, 1.60, 1.75, 2), (-11, 3.885, 5.15, 3.885, 1.44, 1.8, 2), (-12.5, 3.865, 5.04, 3.865, 1.22, 1.9, 2), (-14, 3.845, 4.95, 3.845, .99, 1.95, 2), (-15.6, 3.82, 4.84, 3.82, .75, 2, 2), (-17, 3.805, 4.70, 3.805, .53, 2, 2), (-17.6, 3.795, 4.55, 3.795, .36, 2, 2), (-17.9, 3.79, 4.35, 3.79, .07, 2, 2)], 'boom')
NAC = Body([(5.14, 4.86, 5.87, 5.365, .505, 2, 2), (5.10, 4.80, 5.91, 5.36, .555, 2, 2), (5.0, 4.74, 5.935, 5.35, .60, 2, 2), (4.7, 4.55, 5.945, 5.33, .635, 2, 2.2), (4.2, 4.30, 5.95, 5.30, .67, 2, 2.8), (3, 4.2, 5.955, 5.25, .715, 2.1, 3.2), (2, 4.2, 5.95, 5.2, .74, 2.15, 3.4), (1.0, 4.2, 5.90, 5.15, .75, 2.1, 3.4), (.4, 4.2, 5.80, 5.1, .74, 2.05, 3.4)], 'nac')
MID = Body([(4.72, 4.3, 5.10, 4.7, .5, 4, 4), (4.60, 4.3, 5.62, 4.8, .62, 5, 4), (4.3, 4.3, 5.80, 4.9, .7, 5, 4), (1.0, 4.3, 5.88, 4.9, .8, 5, 4)], 'naci')
PYL = Pylon([(0, -6.0, 2.7, -.6, 1.80, 3, 2.2), (.12, -6.6, 2.65, -.6, 1.765, 3, 2.0), (.26, -6.75, 2.5, -.6, 1.64, 3, 1.9), (.377, -6.15, 2.3, -.7, 1.47, 3, 1.9), (.478, -5.0, 2.0, -.8, 1.30, 2.8, 2.0), (.56, -4.40, 1.6, -.9, 1.14, 2.6, 2.1), (.638, -4.14, 1.35, -1.0, 1.02, 2.5, 2.2), (.78, -4.13, 1.3, -1.1, .92, 2.5, 2.4), (.88, -4.25, 1.3, -1.1, .88, 2.5, 2.5), (.96, -4.24, 1.28, -1.1, .855, 2.5, 2.5), (1, -4.15, 1.2, -1.1, .82, 2.5, 2.5)], 'pyl')
FANC = Body([(2.36, 6.02, 6.82, 6.42, .40, 2, 2), (2.32, 5.985, 6.865, 6.42, .435, 2, 2), (2.2, 5.95, 6.90, 6.42, .465, 2, 2), (1.8, 5.85, 6.94, 6.40, .53, 2.15, 2.1), (1.2, 5.7, 6.99, 6.37, .64, 2.4, 2.4), (.4, 5.7, 7.02, 6.35, .74, 2.6, 2.6), (-.6, 5.7, 6.95, 6.3, .70, 2.6, 2.6)], 'fanc')
FIN = Wing([(z - 3.80, (0, a, z), a - b, t / (a - b), 0) for z, a, b, t in ((3.80, -14.9, -17.9, .62), (4.3, -15.12, -18.35, .66), (4.75, -15.52, -18.76, .63), (5.1, -15.98, -19.08, .58), (5.6, -16.62, -19.53, .53), (6.56, -17.82, -20.40, .47), (7.3, -18.70, -21.07, .43), (7.86, -19.37, -21.58, .40))], 'fin', 'fin', (1, 0, 0), 0, .30, .55)
STAB = Wing([(.62, (.62, -15.60, 5.26), 1.22, .13, .04), (1.2, (1.2, -15.61, 5.26), 1.24, .13, .04), (3.0, (3.0, -15.66, 5.265), 1.18, .115, .04)], 'stT', 'stB', (0, 0, 1), 0, .12, .25)
HZ, TIP, TR = 7.45, np.array([1.62, -20.22, 7.98]), 3.805                                 # площина несного гвинта, втулка й радіус кермового
WR, WL = [(-3.83, 2.44), (.29, 2.58), (2.87, 2.68), (5.46, 2.77)], [(-3.8, 2.45), (.33, 2.59), (2.92, 2.69)]; R5 = (7.68, 3.18)
WS = [np.array(q, float) for q in ([(-.235, 3.625), (.235, 3.625), (.245, 3.075), (-.245, 3.075)], [(.305, 3.615), (.785, 3.50), (.965, 2.83), (.36, 3.055)])]
PW = [(9.99, 3.49), (9.60, 3.50), (9.47, 3.38), (9.47, 2.86), (9.62, 2.73), (10.32, 2.76)]; rect = lambda a, b: [(a, 2.69), (a, 3.45), (b, 3.45), (b, 2.69)]
SIDE = {1: ([rect(8.77, 8.20)], True), -1: ([rect(8.86, 8.20)], True), 'двоє': ([rect(8.90, 8.24), rect(8.18, 7.58)], False)}      # вікна за кабіною й чи є за ними круглий ілюмінатор; у білого зліва здвоєне
DOOR = [(6.04, 1.61), (6.04, 3.38), (5.03, 3.39), (5.03, 1.60)]; DOOR2 = [(-2.19, 1.28), (-2.19, 2.92), (-3.02, 2.92), (-3.02, 1.28)]
SOOT_ = [(2.60, 4.17), (-1.78, 4.05), (-.62, 5.68), (1.2, 5.72), (2.42, 5.98)]
EXN, EXC, EXA, EXB = np.array([.955, -.16, .16]), np.array([1.66, 1.56, 5.35]), .50, .62     # вихлоп: нормаль, центр зрізу, півосі вздовж літака й угору
EXN = EXN / np.linalg.norm(EXN); EXU = np.array([0, 1., 0]) - EXN * EXN[1]; EXU /= np.linalg.norm(EXU); EXV = np.cross(EXN, EXU); EXV *= np.sign(EXV[2])
PAL = {'mi26_white': dict(base=(219, 221, 217), belly=(212, 214, 210), camo=None, soot=(38, 39, 40), dome=(214, 216, 212), blade=((204, 206, 203), (176, 179, 177)), dirt=1., text=(26, 28, 30)),
       'mi26_camo': dict(base=(150, 141, 108), belly=(148, 163, 166), camo=(84, 87, 50), soot=(44, 45, 44), dome=(150, 141, 108), blade=((120, 126, 122), (84, 90, 90)), dirt=1.4, text=None)}
CACHE = {}


# ================================================================ текстура
def side(v, s): return SIDE['двоє' if s < 0 and v == 'mi26_white' else s]


def panes(y, ax, z, v, s):
    """скління кабіни, усередині від'ємна"""
    f = y > 9.78; B, o = side(v, s); return [np.where(f, sdf(q, ax, z, .035), 1) for q in WS] + [np.where((ax > .6) & (y < 10.5) & (y > 9.0), sdf(PW, y, z, .07), 1), *[np.where((ax > 1) & (y < 9.2), sdf(q, y, z, .13), 1) for q in B]] + ([np.where(ax > 1, np.hypot(y - R5[0], z - R5[1]), 9) - .165] if o else [])


def panel(d, w, h):
    d.rectangle([0, 0, w, h], fill=(34, 92, 88)); u = w / 9
    for i in range(8):
        for j in range(3):
            X, Y, r = (.95 + i * 1.02) * u, (1.2 + j * 1.75) * u, (.40 if (i + j) % 3 else .32) * u; d.ellipse([X - r, Y - r, X + r, Y + r], fill=(18, 20, 20), outline=(122, 124, 118), width=2); a = i * 1.7 + j * 2.3; d.line([X, Y, X + r * .7 * math.cos(a), Y + r * .7 * math.sin(a)], fill=(236, 232, 214), width=2)


def streak(S, Y, z, a, z0, w, L, k, m, c=(70, 66, 60)):
    """патьок від люка чи петлі: вузький, згасає донизу"""
    q = np.clip((z0 - z) / L, 0, 1); S.dirt(np.exp(-((Y - a) / (w * (1 - .4 * q) + .012)) ** 2) * (z < z0) * (1 - q) * k * m, c)


def seams(S, Y, L, z, ys, zs, ok, r=.0045):
    """поперечні шви з подвійними рядами заклепок і поздовжні стрингери"""
    for q in ys: S.line(Y - q, .004, .30, 1.2, ok); S.rivets(Y - q + .02, L, .036, r, .18, ok); S.rivets(Y - q - .02, L, .036, r, .18, ok)
    for q, a, b in zs: e = ok & (Y > a) & (Y < b); S.line(z - q, .004, .26, 1, e); S.rivets(z - q - .018, Y, .038, r, .16, e); S.rivets(z - q + .018, Y, .038, r, .16, e)


def louvres(S, Y, z, a, b, z0, z1, st, dark=.0, m=True):
    """штамповані жалюзі: стоячі горбики з темною щілиною позаду"""
    u = (Y - a) / st; k = u - np.floor(u); e = soft(np.minimum(np.minimum(Y - a, b - Y), np.minimum(z - z0, z1 - z)), .012) * m; g = np.clip(1 - np.abs(k - .40) / .30, 0, 1) * e; S.rel[:] += g * 6; S.area(np.clip(1 - np.abs(k - .76) / .20, 0, 1) * e * .92, (30, 32, 33)); S.area(np.clip(1 - np.abs(k - .34) / .18, 0, 1) * e * .5, (206, 212, 214))


def paint(S, p, Y, z, s, belly=True):
    """камуфляж за координатами машини: плями сходяться на межах ділянок; знизу блакитно-сірий"""
    if p['camo']:
        q = np.sin(1.75 * Y + 1.1 * np.sin(.95 * z + s) + 1.9 * s) + .65 * np.sin(1.02 * Y - .75 * z + 2.3 * s + .5) + .45 * np.sin(3.1 * Y + 1.25 * z - .8 * s) + .30 * np.sin(5.3 * Y - 2.9 * z + s) + .15 * np.sin(11 * Y + 7 * z); S.area(soft(q - .36, .07), p['camo'])
        if belly: S.area(soft(1.42 + .10 * np.sin(1.3 * Y) + .05 * np.sin(4.1 * Y + s) + np.clip(-8.6 - Y, 0, 9) * 1.0 - z, .10) * (Y > -11.96), p['belly'])
    k = K.n(S.key, 70, 26); S.area(np.clip(k * .05 + .03, 0, .16), (236, 236, 228) if p['camo'] else (188, 190, 184))


def soot(S, p, Y, ax, z): d = np.where(ax > .5, sdf(SOOT_, Y, z), 1); S.area(soft(-d, .012), p['soot'], 40); S.dirt(np.clip(K.n(S.key, 20, 12) * .10 + .03, 0, .3) * soft(-d), (96, 94, 88)); return d


def text(S, Y, z, s, t, c, yc, zc, h):
    f = ImageFont.truetype(FONT, 160); b = f.getbbox(t); im = Image.new('L', (b[2] - b[0] + 20, b[3] - b[1] + 20), 0); ImageDraw.Draw(im).text((10 - b[0], 10 - b[1]), t, 255, f); a = np.asarray(im).astype(np.float32) / 255; k = (b[3] - b[1]) / h; u = (Y - yc) * s * k + a.shape[1] / 2; v = a.shape[0] / 2 - (z - zc) * k
    S.area(cv2.remap(a, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderValue=0) * .94, c)


def skin(v, k, s):
    """передня частина борту: s = 1 правий, -1 лівий"""
    p = PAL[v]; S = Skin(K, k); Y, T, P, L = (FR if s > 0 else FL_).grid(K, k); ax, z = P[..., 0], P[..., 2]; paint(S, p, Y, z, s); G = panes(Y, ax, z, v, s); W = [np.where(ax > 1.2, np.hypot(Y - a, z - b), 9) - .185 for a, b in (WR if s > 0 else WL)]; gl = np.minimum.reduce(G + W); so = soot(S, p, Y, ax, z); ok = gl > .06
    if p['text']: text(S, Y, np.where(ax > .5, z, 9), s, 'Мі-26', p['text'], 9.72, 2.36, .20)
    seams(S, Y, L, z, (10.45, 9.36, 8.98, 7.95, 7.35, 6.32, 4.75, 3.62, 2.42, 1.15, -.42, -1.60, -3.20, -4.30), ((3.62, -4.5, 8.0), (2.18, -4.5, 10.6), (1.32, -4.5, 10.2), (1.02, -4.5, 7.5), (4.12, -4.5, 7.6)), ok & (z < 4.5))
    for q in np.arange(-4.3, 10.6, .30): S.rivets(Y - q, L, .060, .004, .075, ok & (z < 4.5))
    for q in np.arange(1.15, 4.4, .20): S.rivets(z - q, Y, .060, .004, .065, ok & (Y < 10.2))
    for d in G: S.rivets(d - .048, Y + z, .05, .0045, .2); window(S, d, .022, tuple(int(q * .84) for q in p['base']))
    for d in W: window(S, d, .022, (86, 90, 90)); S.rivets(d - .040, Y + z, .05, .0045, .2)
    d = np.where(ax > .9, sdf([(9.05, 2.52), (9.05, 3.62), (side(v, s)[0][-1][2][0] - .16, 3.64), (side(v, s)[0][-1][2][0] - .16, 2.52)], Y, z, .10), 1); S.line(d, .007, .5, 2)
    for q in ([DOOR] if s < 0 else []) + [DOOR2]:
        d = np.where(ax > 1, sdf(q, Y, z, .12), 1); S.line(d, .010, .80, 3); S.rivets(d + .05, Y + z, .05, .0045, .2); S.area(soft(.016 - np.abs(d - .02)) * (.8 if not p['camo'] else .0), (142, 74, 66)); S.area(soft(.035 - np.abs(np.where(ax > 1, np.hypot(Y - q[2][0] - .13, z - q[0][1] - .62), 1))), (60, 62, 62))
    # люки й лючки
    H = [(10.02, 1.80, .30, .16), (8.30, 1.75, .20, .16), (6.70, 1.55, .16, .12), (3.45, 1.30, .20, .13), (2.35, 1.28, .20, .13), (1.6, 1.95, .10, .10), (-.7, 1.75, .16, .10), (-1.3, 3.3, .20, .14), (6.75, 3.85, .16, .12), (4.2, 3.35, .24, .10)]
    for a, b, c, d in H: q = np.where(ax > .4, sdf([(a - c, b - d), (a + c, b - d), (a + c, b + d), (a - c, b + d)], Y, z, .03), 1); S.line(q, .005, .5, 1.8); S.rivets(q + .02, Y + z, .04, .004, .16)
    louvres(S, Y, z, 8.86, 9.18, 2.00, 2.16, .05, m=ax > .5); q = np.where(ax > .4, np.hypot(Y - 9.62, z - 1.70), 9); S.area(soft(.115 - q), (26, 27, 28), 20); S.line(q - .125, .007, .6, 2)                 # решітка й повітрозабірник під кабіною
    for a, b in ((8.10, 2.02), (8.10, 1.92), (3.0, 1.62), (7.55, 1.86)): S.area(soft(np.minimum(.07 - np.abs(Y - a), .022 - np.abs(z - b))) * (ax > .6), (28, 29, 30))
    for a, b in ((9.95, 2.02), (7.25, 2.05)): S.area(soft(np.minimum(.055 - np.abs(Y - a), .014 - np.abs(z - b))) * (ax > .6), (170, 40, 34))
    e = p['dirt']; S.dirt(np.clip(K.n(k, 46, 16) * .04 + np.interp(z, [.6, 1.5], [.20, 0]) - .03, 0, .32) * e); S.dirt(np.clip(K.n(k, 8, 70) * .035 + np.interp(z, [2.6, 4.2], [0, .05]) - .035, 0, .14) * e)
    for a, b, c, d in H: streak(S, Y, z, a, b - d, c * .3, .4 + (a * 7.3 % 1) * .5, .26 * e ** .5, ax > .4)
    for a, b, c, w in ((1.9, 4.10, 1.3, .07), (1.2, 4.08, 1.7, .10), (.5, 4.08, 1.1, .06), (-.2, 4.07, 1.5, .09), (-1.0, 4.06, .9, .06)): streak(S, Y, z, a, b, w, c, .30, ax > .8, (62, 60, 56))
    S.dirt(np.clip(np.interp(Y, [-4.5, -1.8, 1.8], [.16, .22, 0]) * np.interp(z, [2.4, 4.0], [0, 1]) + K.n(k, 40, 14) * .05 - .04, 0, .3) * (ax > .5), (92, 90, 86))
    return Y, P, G


def treads():
    """ромбічний протектор: дві сім'ї навскісних канавок, гладкі боковини"""
    S = Skin(K, 'tread'); _, _, w, h = K.reg['tread']; u, q = np.meshgrid((np.arange(w) + .5) / w * 4.15, ((np.arange(h) + .5) / h - .5) * .62); on = soft(.215 - np.abs(q), .012); d = np.minimum(*[np.abs((u + s * q * 1.15) % .0943 - .0471) for s in (-1, 1)]); g = soft(.0075 - np.abs(d), .004) * on; S.rel[:] -= g * 7; S.area(g * .75, (20, 20, 20)); S.dirt(np.clip(on * .16 + K.n('tread', 20, 8) * .05, 0, .3), (112, 104, 90))


def tex(v):
    p = PAL[v]; K.name = v; K.alpha[:] = 255; K.rel[:] = 0; base = p['base']; common(K); w_ = v == 'mi26_white'; gb = 110 if w_ else 48
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((118, 130, 136), (70, 80, 86), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 124; K.cut(K.gloss, 'glass')[:] = 240
    for k, c, g in (('inner', (150, 158, 152), 40), ('lgrn', (24, 120, 60), 200), ('seat', (70, 74, 70), 30), ('side', (118, 130, 126), 60), ('floor', (104, 106, 102), 50), ('wall', (164, 168, 160), 40), ('tread', (50, 50, 49), 22)): K.fill(k, c, g, 0, .03, .05)
    treads(); [K.paint(k, c, r, .06, 100, q) for k, c, r, q in (('steel', (124, 126, 124), 2.4, 120), ('black', (34, 35, 35), 3.4, 0), ('main', base, 3.2, 0), ('alu', (156, 158, 156), 2.8, 150), ('arm', (84, 80, 72), 1.2, 70))]; K.paint('hub', (62, 60, 56), 1.0, .12, 90, 60)
    for k in ('fusR', 'fusL', 'rear', 'boom', 'lob', 'nac', 'naci', 'pyl', 'fanc', 'fin', 'stT', 'stB'): K.fill(k, base, gb, 0, .010, .025)
    K.fill('under', (150, 150, 142) if w_ else p['belly'], 60, 0, .02, .05); K.fill('dome', p['dome'], gb, 0, .01, .03); K.fill('exh', (40, 41, 41), 50, 0, .03, .08)
    for k, s in (('fusR', 1), ('fusL', -1)): skin(v, k, s)
    # обтічник РЛС: пряма проєкція на шпангоут
    S = Skin(K, 'lob'); _, _, w, h = K.reg['lob']; X, Q = np.meshgrid(((np.arange(w) + .5) / w - .5) * 1.9, 3.08 - (np.arange(h) + .5) / h * 1.72); r = np.hypot(X / .925, (Q - 2.24) / .80); an = np.arctan2(X, Q - 2.24)
    if not w_: S.area(np.ones(X.shape), (206, 206, 196), 70)
    S.line((r - .975) * .86, .005, .35, 1.6); S.rivets((r - .988) * .86, an * .86, .05, .004, .16); S.dirt(np.clip(K.n('lob', 30, 40) * .06 + np.interp(Q, [1.4, 2.1], [.18, 0]) - .03, 0, .26) * p['dirt'] ** .5); S.dirt(np.clip(1 - r * 1.9, 0, 1) * .10 + np.clip(K.n('lob', 4, 4) * .5 - .9, 0, .4) * (r < .5) * .5)
    for k, q in (('inR', 'fusR'), ('inL', 'fusL')):
        _, _, w, h = K.reg[k]; K.fill(k, (150, 158, 152), 40, 0, .02, .03); K.cut(K.alpha, k)[:] = np.where(cv2.resize(K.cut(K.alpha, q).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) < 150, 0, 255); S = Skin(K, k); uu = np.arange(w)[None] * np.ones((h, 1)) % 42 - 21; S.line(uu, 1.2, .3, 1.5)
    # задня частина зі стулками
    S = Skin(K, 'rear'); Y, T, P, L = RE.grid(K); ax, z = P[..., 0], P[..., 2]; paint(S, p, Y, z, 0); e = np.ones(Y.shape, bool); seams(S, Y, L, z, (-5.1, -6.0, -6.9, -7.75, -8.6, -9.3), ((3.62, -9.5, -4.5), (2.18, -8, -4.5), (4.12, -9.5, -4.5), (4.65, -9.5, -4.5)), e)
    for q in np.arange(-11.8, -4.5, .28): S.rivets(Y - q, L, .06, .004, .08)
    for q in np.arange(1.0, 5.2, .20): S.rivets(z - q, Y, .06, .004, .07)
    q = np.where((z < 3.92) & (z > 1.0), (z - 3.90 + (Y + 9.85) * .51) * .89, 1)
    S.area(soft(.007 - np.abs(q)), (112, 114, 112), 40); S.rivets(q - .05, Y, .05, .005, .22); S.rivets(q + .05, Y, .05, .005, .22); S.line(np.where(z < 3.6, ax - .012, 1), .010, .7, 2.5, Y < -5.2)       # рознім вантажних стулок
    for a, b in ((-9.62, 3.80), (-7.4, 2.38), (-6.0, 1.50)): S.area(soft(.06 - np.hypot(Y - a, z - b)), (96, 98, 96)); S.line(np.hypot(Y - a, z - b) - .08, .005, .5, 1.8)
    S.dirt(np.clip(K.n('rear', 40, 12) * .05 + np.interp(z, [.7, 2.2], [.26, 0]) - .03, 0, .36) * p['dirt']); [streak(S, Y, z, a, b, .05, c, .30, ax > .2) for a, b, c in ((-5.4, 3.6, .9), (-6.3, 4.1, 1.2), (-7.4, 2.3, .6), (-8.2, 4.1, .8), (-6.0, 1.45, .4))]; S.dirt(np.clip(np.interp(z, [4.0, 5.2], [0, .22]) + K.n('rear', 26, 18) * .06 - .06, 0, .3) * np.interp(Y, [-11, -5], [.4, 1]), (92, 90, 86))
    S = Skin(K, 'boom'); Y, T, P, L = BOOM.grid(K); ax, z = P[..., 0], P[..., 2]; paint(S, p, Y, z, 0, False); seams(S, Y, L, z, tuple(np.arange(-17.5, -9.8, .85)), ((4.35, -17, -9.7), (4.72, -15.6, -9.7)), np.ones(Y.shape, bool), .005); S.line(z - 3.90 + .0, .01, .3, 1.5); S.rivets(L - L.min() - .05, Y, .045, .005, .2)
    for q in np.arange(-17.8, -9.0, .2833): S.rivets(Y - q, L, .06, .0045, .08)
    S.dirt(np.clip(K.n('boom', 30, 12) * .06 - .02, 0, .2) * p['dirt'])
    S = Skin(K, 'under'); _, _, w, h = K.reg['under']; uu, vv = np.meshgrid((np.arange(w) + .5) / w * 8.9, (np.arange(h) + .5) / h); beads(S, vv * 1.0, 1 / 22, .012, .30); [S.line(uu - q, .008, .2, 1.0) for q in np.arange(.8, 8.8, .85)]; S.dirt(np.clip(K.n('under', 30, 10) * .10 + .08, 0, .35), (84, 80, 72))
    # мотогондоли, обтічник редуктора, канал вентилятора
    def vent(S, Y, z, a, b, c, d, m, n=3):
        q = np.where(m, sdf([(a, b), (c, b), (c, d), (a, d)], Y, z, .02), 1); S.area(soft(-q), (24, 25, 26), 20); st = (c - a) / n; u = ((Y - a) / st) % 1; S.area(soft(-q) * np.clip(1 - np.abs(u - .5) / .22, 0, 1) * .85, tuple(int(x * .8) for x in base)); S.line(q - .02, .006, .5, 1.8); S.rel[:] += soft(-q) * np.clip(1 - np.abs(u - .5) / .3, 0, 1) * 4
    S = Skin(K, 'nac'); Y, T, P, L = NAC.grid(K); z = P[..., 2]; o = P[..., 0]; paint(S, p, Y, z, 0, False); [vent(S, Y, z, a, b, a + .34, b + .25, o > .2) for a, b in ((3.72, 5.43), (3.16, 5.43), (2.60, 5.43), (3.62, 4.96), (3.05, 4.96))]
    q = np.where(o > .2, np.hypot((Y - 4.60) / .75, z - 5.50), 9) - .15; S.line(q, .008, .6, 2); S.area(soft(-q) * (np.abs((Y * 1.) % .05 - .025) < .012), (30, 31, 32)); seams(S, Y, L, z, (4.86, 4.30, 2.38), ((4.78, .4, 4.9),), np.ones(Y.shape, bool), .0045); [S.rivets(z - q, Y, .055, .004, .08) for q in (5.2, 5.35, 5.72, 5.85)]
    q = np.where(o > .2, sdf([(2.42, 4.70), (4.20, 4.70), (4.20, 5.78), (2.42, 5.78)], Y, z, .04), 1); S.line(q, .008, .6, 2.2); [S.area(soft(np.minimum(.05 - np.abs(Y - a), .02 - np.abs(z - b))), (110, 112, 110)) for a in (2.7, 3.3, 3.9) for b in (4.72, 5.76)]
    S.area(soft(2.42 - Y, .02), p['soot'], 40); S.dirt(np.clip(np.interp(Y, [2.42, 3.4], [.30, 0]) + K.n('nac', 20, 10) * .06 - .03, 0, .4), (70, 68, 64))
    S = Skin(K, 'naci'); Y, T, P, L = NAC.grid(K, 'naci'); paint(S, p, Y, P[..., 2], 0, False); [S.line(Y - q, .008, .35, 1.4) for q in (4.86, 4.3, 3.3, 2.38)]; S.area(soft(1.9 - Y, .02), p['soot'], 40); S.dirt(np.clip(K.n('naci', 14, 10) * .08 + .02, 0, .2))
    S = Skin(K, 'pyl'); _, T, P, L = PYL.grid(K); ax, Y, z = P[..., 0], P[..., 1], P[..., 2]; paint(S, p, Y, z, 0, False); soot(S, p, Y, ax, z); m = ax > .35
    [vent(S, Y, z, a, b, c, d, m, n) for a, b, c, d, n in ((.80, 6.44, 1.24, 6.76, 5), (-.36, 6.22, .06, 6.50, 5), (-.98, 6.27, -.70, 6.50, 4), (-1.40, 6.27, -1.12, 6.50, 4), (-3.55, 5.75, -3.1, 5.98, 5))]
    seams(S, Y, z, z, (1.0, -1.75, -3.7), ((5.98, -7, 3), (6.95, -4.2, 1.2)), m, .0045); q = np.where(m, sdf([(-.50, 6.05), (.20, 6.05), (.20, 6.72), (-.50, 6.72)], Y, z, .08), 1); S.line(q, .007, .6, 2.2); q = np.where(m, Y + 1.75 + (z - 7.3) * .55, 1); S.line(q, .008, .5, 2); S.rivets(q - .03, z, .045, .005, .22)
    for q in np.arange(5.0, 7.6, .22): S.rivets(z - q, Y, .055, .004, .08)
    S.dirt(np.clip(np.interp(z, [5.6, 7.2], [.02, .16]) + K.n('pyl', 30, 16) * .07 - .04, 0, .34), (92, 88, 82)); [streak(S, Y, z, a, 7.2, .05, .9, .32, m, (64, 60, 54)) for a in (.7, -.1, -.8, -1.5, -2.4, -3.2)]
    S = Skin(K, 'fanc'); Y, T, P, L = FANC.grid(K); paint(S, p, Y, P[..., 2], 0, False); [(S.line(Y - q, .006, .45, 1.6), S.rivets(Y - q + .025, L, .04, .005, .2)) for q in (2.18, 1.72, .9)]; S.dirt(np.clip(K.n('fanc', 16, 10) * .09, 0, .2))
    S = Skin(K, 'dome'); vv = np.arange(260)[:, None] / 260 * np.ones((1, 260)); S.dirt(np.clip(K.n('dome', 20, 14) * .08 + .02, 0, .2))
    S = Skin(K, 'fin'); s, c, _ = FIN.grid(K, 'fin'); paint(S, p, _, s + 3.8, 0, False); [(S.line(s - f, .006, .35, 1.4), S.rivets(s - f - .025, c * FIN.ch(s), .04, .005, .2)) for f in (.85, 1.5, 2.2, 2.9, 3.6)]; [(S.line((c - f) * FIN.ch(s), .006, .35, 1.3), S.rivets((c - f) * FIN.ch(s) + .025, s, .04, .005, .2)) for f in (.16, .42, .72)]; [S.rivets(s - f, c * FIN.ch(s), .055, .0045, .1) for f in np.arange(.2, 4.2, .22)]; S.dirt(np.clip(K.n('fin', 16, 26) * .08 - .02, 0, .2) * p['dirt'], (120, 118, 110))
    for k in ('stT', 'stB'):
        S = Skin(K, k); s, c, _ = STAB.grid(K, k); q = c * STAB.ch(s); [(S.line(s - f, .005, .3, 1.2), S.rivets(s - f - .022, q, .04, .005, .16)) for f in (1.0, 1.5, 2.0, 2.5)]; [(S.line((c - f) * 1.2, .005, .3, 1.1), S.rivets((c - f) * 1.2 + .025, s, .04, .005, .15)) for f in (.14, .60)]; S.dirt(np.clip(K.n(k, 30, 14) * .10 + (.10 if k == 'stB' else .02), 0, .34) * p['dirt']); S.area(soft(s - 2.80, .01), (172, 34, 34), 90)
    for k, c in zip(('bladeT', 'bladeB'), p['blade']):
        K.fill(k, c, 60, 0, .02, .05); S = Skin(K, k); _, _, w, h = K.reg[k]; u = np.ones((h, 1)) * (np.arange(w)[None] / w); vv = np.arange(h)[:, None] / h * np.ones((1, w)); S.area(soft(vv - .87, .01) * .9, (52, 54, 54), 50)
        for f in np.linspace(.165, .985, 27): S.line((u - f) * 16., .013, .45, 1.0, vv < .87)
        S.line((vv - .60) * .835, .006, .25, .8); S.dirt(np.clip(K.n(k, 30, 6) * .10 - .01, 0, .24))
    K.fill('tblade', (206, 208, 204) if w_ else (120, 126, 122), 80, 0, .02, .04); S = Skin(K, 'tblade'); _, _, w, h = K.reg['tblade']; u = np.ones((h, 1)) * (np.arange(w)[None] / w); vv = np.arange(h)[:, None] / h * np.ones((1, w)); S.area(u > .945, (176, 34, 34), 80); S.area((vv > .84) * .8 * (u > .24), (112, 114, 112), 110, 60); S.dirt(np.clip(K.n('tblade', 14, 5) * .1 - .02, 0, .2))
    def wheel(rim, holes):
        def f(d, w, h):
            c = w / 2; C = lambda r, **k: d.ellipse([c - r * c, c - r * c, c + r * c, c + r * c], **k); C(1.4, fill=rim); C(.95, outline=tuple(int(q * .6) for q in rim), width=4); C(.66, fill=tuple(int(q * .86) for q in rim), outline=tuple(int(q * .5) for q in rim), width=3); C(.34, fill=(138, 142, 140), outline=(60, 62, 62), width=3); C(.15, fill=(66, 68, 68))
            for i in range(holes): a = 2 * math.pi * i / holes; x, y = c + c * .50 * math.cos(a), c + c * .50 * math.sin(a); d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(30, 32, 32))
        return f
    K.draw('wheel', wheel((126, 142, 134), 10)); K.draw('wheeln', wheel((126, 138, 132), 8)); K.draw('panel', panel); K.cut(K.gloss, 'panel')[:] = 90
    def lamp(d, w, h): c = w / 2; d.rectangle([0, 0, w, h], fill=(60, 62, 62)); d.ellipse([4, 4, w - 4, h - 4], fill=(214, 220, 218), outline=(30, 32, 32), width=4)
    def grille(d, w, h): d.rectangle([0, 0, w, h], fill=(20, 21, 22)); [d.line([0, y, w, y], fill=(84, 88, 88), width=3) for y in range(6, h, 12)]
    def fan(d, w, h):
        c = w / 2; d.rectangle([0, 0, w, h], fill=(16, 17, 18)); [d.line([c, c, c + c * .98 * math.cos(q), c + c * .98 * math.sin(q)], fill=(98, 102, 102), width=3) for q in np.linspace(0, 2 * math.pi, 25)[:-1]]; d.ellipse([c * .62, c * .62, c * 1.38, c * 1.38], fill=(130, 134, 132), outline=(60, 62, 62), width=2)
    K.draw('lamp', lamp); K.draw('grille', grille); K.draw('fan', fan); S = Skin(K, 'seat'); _, _, w, h = K.reg['seat']; beads(S, np.arange(w)[None] / w * np.ones((h, 1)), .125, .02, .22)
    S = Skin(K, 'floor'); beads(S, np.arange(160)[:, None] / 160 * np.ones((1, 200)), .06, .010, .12); S = Skin(K, 'wall'); yy, xx = np.mgrid[0:160, 0:200]; S.line((xx % 50) - 25., 2, .3, 1); S.line((yy % 53) - 26., 2, .3, 1); K.save(nml=w_)


# ================================================================ геометрія
_T = np.linspace(0, 1, 260); _Q = {}


def ring(B, y):
    k = id(B), round(float(y), 4)
    if k not in _Q: _Q[k] = B.pos(np.full(260, float(y)), _T)
    return _Q[k]


def hx(y, z, B=FUS): P = ring(B, y); return float(np.interp(z, P[:, 2], P[:, 0]))


def top(B, y, x=0.): P = ring(B, y)[90:]; return float(np.interp(-abs(x), -np.maximum.accumulate(P[::-1, 0])[::-1], P[:, 2]))


def bot(y, x=0.): P = ring(FUS, y)[:100]; return float(np.interp(abs(x), P[:, 0], P[:, 2]))


_YF = np.linspace(9.3, 11.9, 400)


def front(x, z, o=0.):
    """точка носа над (x, z) у передній проєкції, винесена на o по нормалі"""
    w = np.array([hx(y, z) if ring(FUS, y)[0, 2] < z < ring(FUS, y)[-1, 2] else 0. for y in _YF]); w = np.maximum.accumulate(w[::-1])[::-1]; y = float(np.interp(-abs(x), -w, _YF)); P = ring(FUS, y); t = float(np.interp(z, P[:, 2], _T)); n = FUS.nrm(np.array([y]), np.array([t]))[0]; return np.array([x, y, z]) + n * (np.sign(x) or 1, 1, 1) * o


def flank(y, z, s, o=0., B=FUS): P = ring(B, y); n = B.nrm(np.array([y]), np.array([float(np.interp(z, P[:, 2], _T))]))[0]; return (np.array([hx(y, z, B), y, z]) + n * o) * (s, 1, 1)


def loop(P, r=.05, n=4, grow=0.):
    """замкнена ламана зі скругленими кутами, grow - розсунути від центра"""
    P = np.array(P, float); c = P.mean(0); P = P + (P - c) / np.linalg.norm(P - c, axis=1, keepdims=True) * grow; Q = []
    for a, b, d in zip(np.roll(P, 1, 0), P, np.roll(P, -1, 0)): e, f = (a - b) / np.linalg.norm(a - b), (d - b) / np.linalg.norm(d - b); q = min(r, np.linalg.norm(a - b) * .45, np.linalg.norm(d - b) * .45); Q += [(1 - t) ** 2 * (b + e * q) + 2 * t * (1 - t) * b + t * t * (b + f * q) for t in np.linspace(0, 1, n)] + [b + f * q + (d - b - 0 * f) * 0 + (d - b) * u * .5 for u in (.5,) if np.linalg.norm(d - b) > .25]
    return Q + Q[:1]


def disc(m, c, n, r, key, N=24, rb=None, u=None):
    """круг чи еліпс (rb, u - напрям півосі r) лицем у бік n з розгорткою на всю ділянку"""
    N = 10 if Z.LOW else N; c, n = np.array(c, float), np.array(n, float) / np.linalg.norm(n); e1 = np.cross((0, 0, 1.) if abs(n[2]) < .9 else (0, 1., 0), n) if u is None else np.array(u, float); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); A = np.linspace(0, 2 * math.pi, N + 1); q = lambda a: (c + e1 * math.cos(a) * r + e2 * math.sin(a) * (rb or r), Z.uv(key, .5 + .49 * math.cos(a), .5 + .49 * math.sin(a)))
    for a, b in zip(A, A[1:]): (p, w), (s, v) = q(a), q(b); Z.add_tri(m, (c, p, s), [n] * 3, (Z.uv(key, .5, .5), w, v))


def shell(m, B, key, ys, k, at=(0, 0, 0), sides=(1, -1), uvf=None, t0=0.):
    ys = sorted(set(B.S[:, 0]) | set(ys)); ys = sorted(set(ys[::4]) | {ys[-1]}) if Z.LOW else ys; q = Mesh(); B.mesh(q, ys, np.linspace(t0, 1, max(5, k // 3) if Z.LOW else k), key, sides=sides, uvf=uvf); m.tris += moved(q, *at).tris


def intakes(m):
    """кулі пилозахисту, кільця входів двигунів і вентилятор маслорадіаторів"""
    a = (0, 1, 0); lo = Z.LOW
    for s in (-1, 1):
        ys = np.linspace(NAC.y0, NAC.y1, 9); shell(m, NAC, 'nac', ys, 23, (s * .80, 0, 0), (s,)); shell(m, NAC, 'nac', ys, 23, (s * .80, 0, 0), (-s,), lambda y, t: Z.uv('naci', (y - NAC.y0) / (NAC.y1 - NAC.y0), t))
        c = np.array([s * .80, 5.14, 5.365]); turn(m, [(.50, -.03), (.545, .0), (.565, .06), (.555, .13), (.515, .185), (.455, .205), (.395, .185), (.355, .13), (.335, .05), (.33, -.35)], 'steel', tuple(c), a, 44, 40); disc(m, tuple(c - (0, .30, 0)), a, .335, 'fan', 32)
        d = np.array([s * .80, 5.76, 5.33]); q = np.linspace(-1.05, math.pi / 2, 15 if not lo else 6); P = [(.475 * math.cos(t), .475 * math.sin(t)) for t in q]; P[-1] = (0, .475); turn(m, P, 'dome', tuple(d), a, 32, 60); turn(m, [(.20, -.95), (.21, -.55), (.24, -.41)], 'steel', tuple(d), a, 24, 40)
        if lo: continue
        turn(m, [(.478, -.012), (.486, -.008), (.486, .008), (.478, .012)], 'main', tuple(d + (0, .06, 0)), a, 40, 40)
        for g in (35, 145, 215, 325): e = np.array([math.cos(math.radians(g)), 0, math.sin(math.radians(g))]); pipe(m, [tuple(d + e * .40 + (0, -.18, 0)), tuple(c + e * .47 + (0, .17, 0))], .045, 'alu', 12)
        pipe(m, [tuple(d + (-.13, .10, .455)), tuple(d + (-.12, .08, .54)), tuple(d + (.12, .08, .54)), tuple(d + (.13, .10, .455))], .010, 'main', 6, bend=.03); pipe(m, [tuple(c + (-.14, -.10, .575)), tuple(c + (-.13, -.10, .66)), tuple(c + (.13, -.10, .66)), tuple(c + (.14, -.10, .575))], .010, 'main', 6, bend=.03)
    shell(m, MID, 'naci', np.linspace(1, 4.6, 5), 17, uvf=lambda y, t: Z.uv('naci', (y - NAC.y0) / (NAC.y1 - NAC.y0), .55 + .45 * t))
    shell(m, FANC, 'fanc', np.linspace(-.6, 2.3, 8), 23); c = (0, 2.36, 6.42); turn(m, [(.42, -.06), (.468, .0), (.465, .06), (.425, .10), (.375, .09), (.345, .04), (.34, -.45)], 'main', c, a, 40, 40); disc(m, (0, 1.98, 6.42), a, .345, 'fan', 32)
    if not lo: turn(m, [(.12, 0), (.11, .08), (.07, .15), (0, .18)], 'alu', (0, 1.98, 6.42), a, 20, 40)


def pylon(m):
    lo = Z.LOW; S = [.0, .12, .26, .377, .478, .56, .638, .78, .96, 1] if lo else sorted(set(PYL.S[:, 0]) | set(np.linspace(0, 1, 15))); t = np.linspace(0, 1, 17 if lo else 41); PYL.mesh(m, S, t, 'pyl', uvf=lambda y, q: Z.uv('pyl', q, y))
    P = PYL.pos(np.ones(len(t)), t); R = [np.array(q) for q in P] + [np.array(q) * (-1, 1, 1) for q in P[::-1]]; c = np.array([0, -1.2, float(PYL.ztop(-1.2)) - .05])
    for a, b in zip(R, R[1:] + R[:1]): Z.add_tri(m, (c, a, b), [(0, 0, 1)] * 3, [Z.uv('fanc', .3 + (q[1] + 1.2) * .08, .7 + abs(q[0]) * .2) for q in (c, a, b)])
    if lo: return
    pipe(m, [tuple(q + (0, 0, .004)) for q in R[::2] + R[:1]], .016, 'main', 6, bend=0); turn(m, [(.62, 0), (.60, .05), (.46, .09), (.42, .12)], 'main', (0, 0, 7.02), (0, 0, 1), 32, 40)
    for y in (1.0, .4, -.3, -1.0): turn(m, [(.03, 0), (.045, .01), (.045, .05), (0, .06)], 'steel', (.62, y, float(PYL.ztop(y)) - .01), (0, 0, 1), 10, 40)


def exhaust(m, s):
    """вихлоп: короткий овальний патрубок із відігнутою кромкою, темне нутро"""
    f = np.array([s, 1, 1]); N = 14 if Z.LOW else 48; A = np.linspace(0, 2 * math.pi, N + 1); e = lambda a, k, d: (EXC + EXU * math.cos(a) * EXA * k + EXV * math.sin(a) * EXB * k + EXN * d)
    prof = [(1.04, -.75, 'exh'), (1.03, -.30, 'exh'), (1.0, -.05, 'exh'), (1.015, -.035, 'exh'), (1.03, -.02, 'exh'), (1.03, .012, 'exh'), (1.0, .02, 'exh'), (.965, .0, 'exh'), (.94, -.10, 'black'), (.90, -.35, 'black'), (.84, -.60, 'black')]
    G = np.array([[e(a, k, d) for a in A] for k, d, _ in prof]); M = np.cross(np.gradient(G, axis=1), np.gradient(G, axis=0)); M /= np.maximum(np.linalg.norm(M, axis=2, keepdims=True), 1e-9); M *= np.sign((M[0, 0] @ EXU) or 1)
    for i in range(len(prof) - 1):
        key = prof[i + 1][2]
        for j in range(N):
            I = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]; U = [Z.uv(key, b / N, 1 - a / 7 if key == 'exh' else .5) for a, b in I]
            for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [G[I[x]] * f for x in t], [M[I[x]] * f for x in t], [U[x] for x in t])
    disc(m, (EXC - EXN * .58) * f, EXN * f, EXA * .86, 'dark', 40, EXB * .86, EXU * f)
    if Z.LOW: return
    c = (EXC - EXN * .50) * f; turn(m, [(.24, 0), (.22, .10), (.12, .20), (0, .24)], 'steel', tuple(c), EXN * f, 22, 40)
    for q in (.7, 2.3, 3.9, 5.5): pipe(m, [tuple(c + EXN * f * .05), tuple((EXC + EXU * math.cos(q) * EXA * .88 + EXV * math.sin(q) * EXB * .88 - EXN * .45) * f)], .022, 'black', 8)
    a, b = flank(2.14, 4.50, s, .02), flank(1.02, 4.50, s, .02); n = np.array([s * .75, 0, -.25]); sheet(m, [tuple(a), tuple(b), tuple(b + n * .32), tuple(a + n * .32)], (0, 0, 1), 'exh', .02)              # щиток під вихлопом


def treaded(T, c, w):
    """гуму колеса розгорнути на ромбічний протектор"""
    out = []
    for t in T:
        P = np.array([p for p, _, _ in t]) - c; R = np.hypot(P[:, 1], P[:, 2])
        if R.min() < .40: out.append(t); continue
        a = np.arctan2(P[:, 2], P[:, 1]) / (2 * math.pi) % 1; a = a + (a < .5) * 1. if np.ptp(a) > .5 else a; q = np.clip(np.sign(P[:, 0]) * (np.abs(P[:, 0]) + np.maximum(.52 - R, 0) * .5) / (w * 1.28) + .5, .01, .99); out.append(tuple((p, n, Z.uv('tread', min(x, 1), y)) for (p, n, _), x, y in zip(t, a, q)))
    return out


def gear(m, s):
    """головна опора: два колеса, важіль, амортизатор і піраміда підкосів"""
    lo = Z.LOW; W = [np.array([s * x, -1.48, .56]) for x in (3.03, 2.37)]; ax = np.array([s * 2.70, -1.48, .56])
    for w in W: m.tris += treaded(made(tyre, *w, .56, .45, 'wheel', 44).tris, w, .45)
    pipe(m, [tuple(W[0]), tuple(W[1])], .07, 'steel', 14); T, B = np.array([s * 2.70, -.80, 1.34]), np.array([s * 2.70, -.88, .66]); A = flank(.26, 1.27, s, -.03); I = np.array([s * 1.35, -.92, bot(-.92, 1.35) + .02]); U = flank(-.84, 1.38, s, -.03)
    pipe(m, [tuple(A), tuple(T)], .062, 'main', 14); pipe(m, [tuple(A - (0, .02, .06)), tuple(B)], .062, 'main', 14); pipe(m, [tuple(U), tuple(T)], .062, 'main', 14); pipe(m, [tuple(I), tuple(B)], .070, 'main', 14); pipe(m, [tuple(T), tuple(B)], .055, 'main', 14); pipe(m, [tuple(T - (0, .35 * .4, 0)), tuple(T)], .06, 'main', 12)
    pipe(m, [tuple(B), tuple(ax)], .095, 'main', 16); t = T + (0, -.10, .06); b = ax + (0, .10, .10); e = (t - b) / np.linalg.norm(t - b); L = float(np.linalg.norm(t - b)); P = lambda d: tuple(b + e * d); pipe(m, [P(0), P(L * .5)], .060, 'alu', 18); pipe(m, [P(L * .42), P(L)], .088, 'main', 18)
    for q, r, n in ((T, .10, (1, 0, 0)), (B, .115, (1, 0, 0)), (ax, .12, (1, 0, 0))): turn(m, [(r * .7, -.12), (r, -.10), (r, .10), (r * .7, .12)], 'steel', tuple(q), n, 20, 40)
    if lo: return
    for q in (A, A - (0, .02, .06), U): box(m, *sorted((q[0] - s * .02, q[0] + s * .10)), q[1] - .09, q[1] + .09, q[2] - .09, q[2] + .09, 'main', .02)
    turn(m, [(.088, 0), (.105, .01), (.105, .05), (.088, .06)], 'steel', P(L * .42), e, 20, 40); pipe(m, [P(L * .9), tuple(np.array(P(L * .5)) + (0, -.15, 0)), tuple(ax + (0, -.02, .13))], .014, 'black', 6, bend=.05); pipe(m, [tuple(A + (0, -.1, .066)), tuple(T + (0, .06, .066))], .010, 'steel', 6)


def nosegear(m):
    y, z = 7.34, .45; b = bot(y)
    for s in (-1, 1): tyre(m, s * .40, y, z, .45, .30, 'wheeln', 40)
    pipe(m, [(-.42, y, z), (.42, y, z)], .055, 'steel', 14); pipe(m, [(0, y + .10, b + .12), (0, y + .04, z + .30)], .095, 'main', 20); pipe(m, [(0, y + .05, z + .36), (0, y, z)], .068, 'alu', 18); turn(m, [(.09, -.10), (.105, -.08), (.105, .08), (.09, .10)], 'steel', (0, y, z), (1, 0, 0), 20, 40); turn(m, [(.095, 0), (.125, .015), (.125, .08), (.095, .095)], 'steel', (0, y + .045, z + .29), (0, 0, 1), 22, 40)
    pipe(m, [(0, y + .95, bot(y + .95) + .05), (0, y + .13, z + .36)], .052, 'main', 14)
    if Z.LOW: return
    pipe(m, [(0, y - .07, z + .34), (0, y - .20, z + .20), (0, y - .06, z + .05)], .026, 'steel', 8, bend=.03); [pipe(m, [(q * .10, y + .10, b + .05), (q * .15, y + .06, z + .30), (q * .10, y + .03, z + .05)], .012, 'black', 6, bend=.05) for q in (-1, 1)]; box(m, -.11, .11, y + .05, y + .14, z + .42, z + .62, 'main', .02)
    disc(m, (0, y + .09, b - .008), (0, 0, -1), .22, 'dark', 24)


def rotor(m):
    """восьмилопатевий гвинт: титанова втулка, шарніри, комлі-труби, провислі лопаті"""
    lo = Z.LOW; Tn = lambda P, k, c, n=28: turn(m, P, k, (0, 0, c), (0, 0, 1), n, 40)
    pipe(m, [(0, 0, 6.9), (0, 0, 7.8)], .24, 'steel', 24); Tn([(.24, 0), (.48, .01), (.50, .05), (.48, .11), (.30, .14)], 'arm', 7.10, 34); Tn([(.24, -.24), (.40, -.22), (.52, -.12), (.54, 0), (.52, .12), (.40, .20), (.25, .22)], 'hub', HZ, 34); Tn([(.25, .18), (.30, .22), (.30, .26), (.235, .30), (.225, .68), (.20, .715), (0, .72)], 'main', HZ, 28)
    R = 16.; S = [(.158, .20, .13, 7), (.172, .34, .125, 7), (.205, .835, .115, 7), (.32, .835, .112, 6.5), (.45, .835, .108, 5.5), (.60, .835, .10, 4.5), (.75, .835, .092, 3.5), (.90, .835, .085, 3), (.985, .835, .08, 3), (1.0, .78, .03, 3)]; S = [S[i] for i in (0, 2, 4, 6, 8, 9)] if lo else S; one = Mesh()
    for key, i in (('bladeT', 0), ('bladeB', 1)): q = made(blade, R, key, S, (0, 0, 0), 0).tris; one.tris += q[:len(q) // 2] if i == 0 else q[len(q) // 2:]
    one = moved(one, pitch=math.pi / 2); n0 = one.tris; up = np.mean([n[2] for t in n0[:40] for _, n, _ in t]) > 0
    if not up: one.tris = [tuple((p, n, (u[0], u[1] + (110 / 4096 if (1 - u[1]) * 4096 >= 3286 else -110 / 4096))) for p, n, u in t) for t in one.tris]
    for k in range(8):
        a = math.radians(103 + 45 * k); g_ = .0098 * (1 + .07 * math.sin(k * 2.4)); dz = lambda r: .035 * max(r - .6, 0) + g_ * max(r - 1.6, 0) ** 2                                         # провис лопатей на стоянці
        q = Mesh(); q.tris = [tuple((np.array(p) - (0, 0, dz(p[0])), n, u) for p, n, u in t) for t in one.tris]; m.tris += moved(q, 0, 0, HZ, a).tris; e = np.array([math.cos(a), math.sin(a), 0]); f = np.array([-e[1], e[0], 0]); P = lambda r, h=0, w=0: tuple(e * r + f * w + (0, 0, HZ + h - dz(r))); g = np.array(P(2.4)) - P(1.3); g /= np.linalg.norm(g)
        for q in (-1, 1): sheet(m, [P(.40, q * .10, -.13), P(.82, q * .10, -.10), P(.82, q * .10, .10), P(.40, q * .10, .13)], (0, 0, q), 'hub', .05)
        pipe(m, [P(.74, -.16), P(.74, .16)], .060, 'steel', 12); turn(m, [(.07, 0), (.125, .015), (.135, .06), (.13, .30), (.11, .33), (.125, .35), (.125, .48), (.10, .52)], 'arm', P(.66), g, 22, 40); pipe(m, [P(1.10), P(1.56)], .098, 'main', 18)
        for w in (-.085, .085): pipe(m, [P(1.58, -.15, w), P(1.58, .15, w)], .032, 'steel', 10)
        turn(m, [(.095, 0), (.15, .015), (.15, .06), (.12, .08), (.12, .16), (.15, .18), (.15, .23), (.10, .25)], 'hub', P(1.46), g, 22, 40); pipe(m, [P(1.70), P(2.62)], .105, 'main', 18); turn(m, [(.105, 0), (.135, .01), (.135, .06), (.105, .07)], 'main', P(2.46), g, 20, 40)
        if lo: continue
        q = [P(1.02, .02, -.13), P(.80, .07, -.34), P(.45, .10, -.38)]; pipe(m, q[:2], .038, 'steel', 10); turn(m, [(.03, 0), (.070, .01), (.070, .26), (.05, .28)], 'main', q[1], np.array(q[2]) - q[1], 16, 40)
        pipe(m, [P(.98, -.02, .11), P(.96, -.04, .30), P(.70, -.06, .34)], .045, 'arm', 10, bend=.04); b = e * .70 + f * .34; pipe(m, [tuple(b + (0, 0, HZ - .06)), tuple(b * .72 + (0, 0, 7.16))], .024, 'steel', 10); turn(m, [(.04, -.05), (.065, -.04), (.065, .04), (.04, .05)], 'steel', tuple(b * .72 + (0, 0, 7.16)), (-f[0], -f[1], 0), 12, 40)
        pipe(m, [P(.45, .20, .08), P(.85, .22, .10), P(1.25, .15, .12), P(1.6, .19, .05), P(2.1, .13, .03), P(2.6, .09, 0)], .014, 'black', 6, bend=.08); pipe(m, [P(.52, .20), P(.60, .36)], .035, 'main', 8)


def tail(m):
    lo = Z.LOW; FIN.mesh(m, 14, sides=(1,)); STAB.mesh(m, 12); x, y, z = TIP; c = np.array(TIP)
    ys = np.array([-9.0, -9.7, -10.3, -11, -12.5, -14, -15.6, -17, -17.9] if lo else sorted(set(BOOM.S[:, 0]) | set(np.linspace(-17.9, -9, 13)))); BOOM.mesh(m, ys, np.linspace(0, 1, 9 if lo else 21), 'boom'); W = [(float(q), float(BOOM.sec(np.array(q))[3]), float(BOOM.sec(np.array(q))[2])) for q in sorted(ys)]
    for (a, w, h), (b, v, g) in zip(W, W[1:]): face(m, [(-w, a, h), (w, a, h), (v, b, g), (-v, b, g)], (0, 0, -1), [Z.uv('under', (q + 17.9) / 8.9, .5 + e / 3.3) for e, q in ((-w, a), (w, a), (v, b), (-v, b))])
    BOOM.cut(m, -17.9, -1, 'boom', N=9, uvf=lambda p: Z.uv('boom', .01, .6))
    # стабілізатор: труба-лонжерон, гофрований чохол, кронштейни
    for s in (-1, 1):
        pipe(m, [(s * .10, -16.02, 5.24), (s * .75, -16.02, 5.26)], .125, 'main', 18); turn(m, [(.13, 0), (.19, .02), (.20, .05), (.165, .07), (.20, .09), (.20, .12), (.165, .14), (.20, .16), (.19, .19), (.13, .21)], 'main', (s * .50, -16.02, 5.255), (s, 0, 0), 24, 35)
        if not lo: pipe(m, [(s * .72, -16.35, 5.20), (s * .27, -16.42, 4.92)], .030, 'main', 8); sheet(m, [(s * .60, -15.93, 5.14), (s * .60, -16.12, 5.14), (s * .27, -16.10, 4.85), (s * .27, -15.95, 4.85)], (s * -.5, 0, .8), 'main', .03)
    # кутовий редуктор і вал кермового гвинта
    turn(m, [(.30, -.05), (.31, .10), (.27, .30), (.215, .55), (.20, .60), (.24, .61), (.24, .67), (.17, .68), (.13, .74), (.13, 1.22), (.17, 1.24), (.17, 1.34), (.10, 1.36)], 'main', (.08, y, z - .02), (1, 0, 0), 30, 38); B = Body([(-21.30, -.25, .02, 0, .06, 2, 2), (-21.2, -.38, .10, 0, .15, 2, 2), (-20.95, -.45, .19, 0, .23, 2, 2), (-20.4, -.45, .28, 0, .29, 2, 2), (-19.9, -.40, .27, 0, .27, 2, 2), (-19.62, -.32, .18, 0, .18, 2, 2), (-19.50, -.18, .05, 0, .06, 2, 2)], 'main'); q = Mesh(); B.mesh(q, np.linspace(B.y0, B.y1, 5 if lo else 15), np.linspace(0, 1, 5 if lo else 13), uvf=lambda a, t: Z.uv('main', .4, min(max(t, .1), .9))); m.tris += moved(q, 0, 0, 7.92).tris
    turn(m, [(.10, -.14), (.20, -.12), (.23, -.02), (.20, .08), (.12, .12), (.10, .24), (0, .26)], 'arm', c, (1, 0, 0), 26, 40)
    S = [(.150, .14, .10, 12), (.185, .26, .085, 12), (.235, .55, .070, 12), (.40, .55, .060, 11), (.62, .53, .050, 9), (.85, .50, .038, 7), (.985, .48, .028, 6), (1.0, .44, .012, 6)]; one = made(blade, TR, 'tblade', S if not lo else [S[i] for i in (0, 2, 5, 7)], (0, 0, 0), 0)
    for k in range(5):
        q = moved(one, roll=-math.radians(8 + 72 * k)); q = moved(q, *c, math.pi / 2); m.tris += q.tris; e = np.mean([p for t in q.tris for p, _, _ in t], 0) - c; e[0] = 0; e /= np.linalg.norm(e); pipe(m, [tuple(c + e * .12), tuple(c + e * .36)], .085, 'arm', 14); pipe(m, [tuple(c + e * .34), tuple(c + e * .74)], .060, 'steel', 14)
        if not lo: f = np.cross(e, (1, 0, 0)); turn(m, [(.07, 0), (.10, .02), (.10, .12), (.07, .14)], 'hub', tuple(c + e * .50), e, 18, 40); pipe(m, [tuple(c + e * .52 + f * .10), tuple(c + e * .46 + f * .16 + (.16, 0, 0)), tuple(c + e * .10 + (.22, 0, 0))], .024, 'steel', 8, bend=.03); turn(m, [(.05, -.09), (.075, -.07), (.075, .07), (.05, .09)], 'hub', tuple(c + e * .28), f, 14, 40)
    p = (0, -21.30, 7.55); turn(m, [(0, 0), (.04, 0), (.04, .06), (0, .09)], 'lred', p, (0, -1, 0), 14, 40)
    [pipe(m, [(s * .16, -17.35, 3.80), (0, -17.85, 2.93)], .034, 'main', 10) for s in (-1, 1)]; pipe(m, [(0, -16.72, 3.80), (0, -17.80, 2.95)], .034, 'main', 10); turn(m, [(.05, 0), (.085, .01), (.085, .05), (.05, .06)], 'steel', (0, -17.87, 2.86), (0, 0, 1), 16, 40)       # хвостова опора


def frames(m, v):
    """рамки шибок і вікон, козирки, поручні, антени, дрібне обладнання"""
    if Z.LOW: return
    for s in (-1, 1):
        for i, q in enumerate(WS):
            if i or s > 0: pipe(m, [tuple(front(s * a if i else a, b, .004)) for a, b in loop(q, .05, 3, .022)], .010, 'main', 6, bend=0)
        for q, r, g in ((PW, .09, .016), *[(q, .14, .018) for q in side(v, s)[0]]): pipe(m, [tuple(flank(a, b, s, .008)) for a, b in loop(q, r, 5, g)], .018, 'main', 6, bend=0)
        for a, b, r in [(*q, .19) for q in (WL if s < 0 else WR)] + ([(*R5, .165)] if side(v, s)[1] else []): c, n = flank(a, b, s), flank(a, b, s, 1.) - flank(a, b, s); turn(m, [(r, -.02), (r + .024, .003), (r + .024, .013), (r + .006, .018), (r - .006, .006)], 'main', tuple(c), n, 26, 40)
        P = [flank(y, 3.60, s, .0) for y in (10.0, 9.28)]; B = Body([(9.28, -.012, .016, 0, .03, 2.4, 2.4), (9.34, -.018, .022, 0, .09, 3, 3), (9.85, -.018, .022, 0, .09, 3, 3), (9.98, -.02, .03, 0, .02, 2.4, 2.4)], 'main'); r = Mesh(); B.mesh(r, np.linspace(9.28, 9.98, 8), np.linspace(0, 1, 11), uvf=lambda y, t: Z.uv('main', .3 + y / 30, min(max(t, .1), .9)))      # дощовий козирок
        r.tris = [tuple((np.array(p) + flank(p[1], 3.60, s, .035) * (1, 0, 0) + (0, 0, 3.60), n, u) for p, n, u in t) for t in r.tris]; m.tris += r.tris
        for y0, y1, z in ((10.34, 9.40, 2.69), (9.0, 7.96, 2.60)): pipe(m, [tuple(flank(y, z, s, .012)) for y in np.linspace(y0, y1, 5)], .014, 'main', 6, bend=0)
        pipe(m, [tuple(flank(y, 3.72, s, .012)) for y in np.linspace(9.05, 7.0, 7)], .012, 'main', 6, bend=0)
        for y, z in ((10.45, 1.95), (10.45, 2.60), (10.5, 1.62)): p = flank(y, z, s); box(m, *sorted((p[0] - .03, p[0] + s * .035)), y - .07, y + .07, z - .025, z + .025, 'steel', .01)                       # замки обтічника
        p = flank(10.05, 2.12, s, .0); box(m, *sorted((p[0] - .05, p[0] + s * .07)), 9.96, 10.14, 2.08, 2.17, 'main', .03)
        # ТРД-поручні на мотогондолах, скоби
        X = .80; H = [(s * X, y, top(NAC, y) + .09) for y in (4.2, 3.3, 2.4)]; pipe(m, [(s * X, 4.3, top(NAC, 4.3)), *H, (s * X, 2.3, top(NAC, 2.3))], .014, 'main', 8, bend=.04); pipe(m, [(s * X, 3.3, top(NAC, 3.3)), (s * X, 3.3, top(NAC, 3.3) + .09)], .011, 'main', 6)
        for y, z in ((6.9, 3.3), (4.4, 1.7), (-.6, 3.6)): p = flank(y, z, s); d = flank(y, z, s, 1) - p; pipe(m, [tuple(p + (0, .08, 0)), tuple(p + d * .05 + (0, .08, 0)), tuple(p + d * .05 - (0, .08, 0)), tuple(p - (0, .08, 0))], .009, 'main', 6, bend=.02)
        p = flank(-.1, 3.05, s); turn(m, [(.05, 0), (.05, .02), (.035, .05), (0, .06)], 'lgrn' if s > 0 else 'lred', tuple(p), (s, 0, 0), 14, 40)
        for q in ([DOOR] if s < 0 else []) + [DOOR2]:
            for f in (.2, .8): z = q[0][1] + (q[1][1] - q[0][1]) * f; y = q[0][0] + .02; p = flank(y, z, s); box(m, *sorted((p[0] - s * .02, p[0] + s * .045)), y - .07, y + .07, z - .035, z + .035, 'main', .012)
        # двірники
        P = [front(s * a, b, .020) for a, b in ((.60, 3.02), (.63, 3.2), (.66, 3.42))]; pipe(m, [tuple(p) for p in P], .010, 'black', 6, bend=0); P = [front(s * a, b, .028) for a, b in ((.66, 3.42), (.52, 3.30), (.42, 3.14))]; pipe(m, [tuple(p) for p in P], .008, 'black', 6, bend=0)
    # скоби-східці на лівому борту
    for z in np.arange(1.75, 4.95, .33): p = flank(-4.05, z, -1); d = flank(-4.05, z, -1, 1) - p; pipe(m, [tuple(p + (0, .16, 0)), tuple(p + d * .07 + (0, .16, 0)), tuple(p + d * .07 - (0, .16, 0)), tuple(p - (0, .16, 0))], .011, 'main', 6, bend=.02)
    # обтічник під носом, фара, маяки
    B = Body([(10.70, 1.27, 1.44, 1.38, .22, 5, 4), (10.45, 1.17, 1.44, 1.36, .25, 5, 4), (10.2, 1.13, 1.42, 1.34, .26, 5, 4), (9.6, 1.09, 1.35, 1.28, .24, 4, 3), (9.0, 1.07, 1.25, 1.2, .15, 2, 2)], 'main'); B.mesh(m, np.linspace(9.0, 10.70, 7), np.linspace(0, 1, 13), uvf=lambda y, t: Z.uv('main', .1 + (y - 9) / 5, min(max(t, .1), .9))); B.cut(m, 10.70, 1, 'main', N=9, uvf=lambda p: Z.uv('main', .5, .5)); disc(m, (0, 10.706, 1.355), (0, 1, 0), .06, 'lamp', 20)
    turn(m, [(.20, 0), (.19, .05), (.13, .10), (0, .12)], 'main', (0, 8.55, bot(8.55) + .02), (0, 0, -1), 24, 40); turn(m, [(.055, 0), (.055, .03), (.045, .07), (.02, .10), (0, .105)], 'lred', (0, -9.9, top(BOOM, -9.9) - .01), (0, 0, 1), 16, 40); turn(m, [(.055, 0), (.055, .03), (.045, .07), (.02, .10), (0, .105)], 'lred', (0, 3.0, bot(3.0) + .01), (0, 0, -1), 16, 40)
    y = 8.2; h = top(FUS, y); sheet(m, [(0, y - .14, h - .02), (0, y + .10, h - .02), (0, y - .02, h + .30), (0, y - .10, h + .30)], (1, 0, 0), 'main', .025)                                    # ножові антени
    y = -5.9; h = top(FUS, y); sheet(m, [(0, y - .25, h - .02), (0, y + .20, h - .02), (0, y - .20, h + .50), (0, y - .32, h + .50)], (1, 0, 0), 'main', .03)
    for x, y in ((-.9, 7.9), (.9, 7.9)): h = top(FUS, y, x); pipe(m, [(x, y, h - .02), (x, y + .05, h + .10), (x, y + .28, h + .12)], .014, 'steel', 8, bend=.03)
    for x, y in ((-1.2, 3.2), (1.2, 1.2)): h = bot(y, x); pipe(m, [(x, y, h + .02), (x * 1.05, y - .30, h - .28)], .012, 'main', 6)
    pipe(m, [(-.45, -10.6, top(BOOM, -10.6, .45)), (-.45, -10.7, top(BOOM, -10.6, .45) + .35)], .010, 'main', 6); pipe(m, [(-.45, -10.7, top(BOOM, -10.6, .45) + .34), (-.20, -16.6, 5.75)], .004, 'black', 4)


def interior(m):
    U = ((0, 0), (1, 0), (1, 1), (0, 1)); q = lambda x0, x1, y0, y1, z, k: face(m, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], (0, 0, 1), [Z.uv(k, *u) for u in U]); lo = Z.LOW
    for a in (7.0, 4.7, 2.4, .1, -2.2): w = min(hx(a, 1.2), hx(max(a - 2.3, -4.4), 1.2)) - .08; q(-w, w, max(a - 2.3, -4.4), a, 1.2, 'floor')
    w = hx(9.0, 1.95) - .08; q(-w, w, 7.05, 9.1, 1.95, 'floor'); w = hx(10.4, 1.95) - .06; q(-w, w, 9.1, 10.4, 1.95, 'floor')
    for y, n in ((7.02, 1), (6.98, -1), (-4.38, 1)):
        for z0, z1 in ((1.0, 2.0), (2.0, 3.2), (3.2, 4.1)): a, b = hx(y, z0) - .07, hx(y, z1) - .07; face(m, [(-a, y, z0), (a, y, z0), (b, y, z1), (-b, y, z1)], (0, n, 0), [Z.uv('wall', *u) for u in U])
    A = [(-.86, 10.10, 2.45), (.86, 10.10, 2.45), (.78, 10.26, 2.98), (-.78, 10.26, 2.98)]; face(m, A, (0, -.95, .31), [Z.uv('panel', *u) for u in U]); face(m, [(a, b + .05, c) for a, b, c in A], (0, .95, -.31), [Z.uv('side', *u) for u in U]); sheet(m, [(-.80, 10.0, 3.0), (.80, 10.0, 3.0), (.70, 10.36, 2.98), (-.70, 10.36, 2.98)], (0, 0, 1), 'dark', .02); box(m, -.22, .22, 9.2, 10.12, 1.95, 2.50, 'side', .03)
    for x, y, z in ((-.60, 9.30, 1.95), (.60, 9.30, 1.95), (-.75, 8.35, 1.95), (.75, 8.35, 1.95)):
        box(m, x - .25, x + .25, y - .22, y + .26, z + .34, z + .46, 'seat', .04); r = Mesh(); box(r, -.25, .25, -.06, .06, 0, .72, 'seat', .045); m.tris += moved(r, x, y - .24, z + .42, pitch=.12).tris; box(m, x - .20, x + .20, y - .20, y + .20, z, z + .34, 'black', .02)
        if y > 9 and not lo: pipe(m, [(x, y + .42, z), (x, y + .48, z + .42), (x, y + .30, z + .70)], .020, 'black', 8, bend=.08); pipe(m, [(x - .14, y + .30, z + .76), (x - .10, y + .30, z + .64), (x + .10, y + .30, z + .64), (x + .14, y + .30, z + .76)], .016, 'black', 8, bend=.04)
    for s in (-1, 1): box(m, *sorted((s * 1.25, s * 1.66)), -3.4, 6.6, 1.62, 1.68, 'seat', .02)


def build(v):
    lo = Z.LOW; m, g = Mesh(), Mesh(); D = {round(float(q), 4) for q in FUS.S[:, 0]}; LO = [YS, -2, 0, 2, 4, 6.1, 7.7, 9.3, 10.0, 10.24, 10.66, YN]; ys = LO if lo else sorted({y for y in D if YS <= y <= YN} | {round(float(q), 4) for q in np.linspace(YS, 9.3, 17)} | {9.45, 9.7, 9.85, 10.07, 10.19, 10.3, 10.36, 10.48, 10.54, 10.63, 10.69}); ts = np.linspace(0, 1, 15 if lo else 41)
    yn = [YN, 10.95, 11.5, 11.84, 12.0, 12.065, 12.08] if lo else sorted({y for y in D if y >= YN} | {10.83, 11.08, 11.35, 11.67, 11.93, 12.04}); h = lambda s: (lambda y, t: (lambda p: Z.uv('lob', .5 + s * p[0] / 1.9, (p[2] - 1.36) / 1.72))(FUS.pos(np.array(float(y)), np.array(float(t)))))
    for s, k, B in ((1, 'fusR', FR), (-1, 'fusL', FL_)): B.mesh(m, ys, ts, k, sides=(s,), uvf=lambda y, t, k=k, B=B: Z.uv(k, float(B.u(y)), t)); FUS.mesh(m, yn, ts[::1 if lo else 2], 'lob', sides=(s,), uvf=h(s))
    FUS.cut(m, 12.08, 1, 'lob', N=9, uvf=lambda p: Z.uv('lob', .5 + p[0] / 1.9, (p[2] - 1.36) / 1.72))
    yr = [-11.95, -11.6, -11.15, -10.2, -9.3, -7.8, -6.7, YS] if lo else sorted({q for q in D if q <= YS} | {round(float(q), 4) for q in np.linspace(-11.8, YS, 13)}); RE.mesh(m, yr, ts, 'rear'); FUS.cut(m, -11.95, -1, 'rear', N=9, uvf=lambda p: Z.uv('rear', .001, .5))
    yi = [y for y in ys if y < 10.62]; [FUS.mesh(m, yi, ts[::1 if lo else 2], inset=.05, flip=True, sides=(s,), uvf=lambda y, t, k=k: Z.uv(k, float(FR.u(y)), t)) for s, k in ((1, 'inR'), (-1, 'inL'))]
    f = lambda y, t: Z.uv('glass', .5, min(max(float(t), .05), .95)); Q, T = [y for y in ys if y > 7.2 and y < 10.71], [t for t in ts if t > .30]; FUS.mesh(g, Q, T, inset=.012, uvf=f); FUS.mesh(g, Q, T, inset=.015, flip=True, uvf=f)
    for s in (-1, 1):
        for a, b in (WL if s < 0 else WR): c, n = flank(a, b, s), flank(a, b, s, 1.) - flank(a, b, s); turn(g, [(.19, -.004), (.17, .018), (.13, .036), (.07, .048), (0, .052)] if not lo else [(.19, 0), (0, .03)], 'glass', tuple(c), n, 22, 60)
        exhaust(m, s); gear(m, s)
    intakes(m); pylon(m); tail(m); nosegear(m); rotor(m); interior(m); frames(m, v); return stand([m, g], 3)


def export(v, lods):
    def get(i):
        k = v, Z.LOW
        if k not in CACHE: CACHE[k] = build(v)
        return CACHE[k][i].tris
    K.name = v; K.export('aircraft/' + v, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


LODS = ((False, 0, 350), (True, 350, 6000))
if __name__ == '__main__':
    for v in sys.argv[2:] or tuple(PAL): tex(v); export(v, LODS); CACHE.clear()
