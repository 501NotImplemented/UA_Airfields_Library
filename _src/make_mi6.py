"""Важкий вертоліт Мі-6А на стоянці: aircraft/mi6 (світло-сірий, кокарди ПС ЗСУ) і mi6_stored (законсервований: вицвілий бірюзовий, без знаків, отвори закрито червоними заглушками).

Розміри: несний гвинт 35,0 м, кермовий 6,3 м, фюзеляж 33,18 м, висота до втулки 6,71 м - https://airvectors.net/avhvmil.html; база шасі 9,09 м, колія 7,5 м, розмах крила 15,3 м - довідник Janes.
Решту знято з фото Wikimedia Commons спільною прив'язкою семи камер (похибка 1-3 пікселі): «Mil Mi-6A, Russia - Air Force AN1947888» і «AN2342932» (Igor Bubin), «78 Blue Mil Mi-6 A Ukrainian Airforce» (Aeroprints.com),
«Kiev ukraine 1076 state aviation museum zhulyany (124)» (David Holt), «Mil Mi-6A Kyiv 2019 01», «Mi-6A Kyiv 04/12» (VargaA). Деталі: «Mi-6A Kyiv 05, 08, 09, 11», «Mil Mi-6A Kyiv 2019 05», «Mi-6A Kyiv Museum 2018 G1» (George Chernilevsky).
Припущення: перерізи між виміряними шпангоутами, профілі крила й оперення, кабіна та салон за склом, однакова обшивка обох бортів за заднім шпангоутом, вигляд законсервованої машини. Бортових номерів, написів і знаків СРСР немає.
Осі: x праворуч, y ніс, z вгору; вісь несного гвинта в нулі. Запуск: python make_mi6.py [тека виводу] [mi6 stored]"""
import math
import sys

import cv2
import numpy as np

import make_skp11 as Z
from airframe import Body, Skin, Wing, blade, soft, stand
from asset_kit import Kit, Mesh, face, made, moved, sheet, turn
from make_aeroclub import beads, common, tyre
from make_il38 import aa, window
from make_mi2 import sdf
from make_stand_equipment import box, pipe

YS = -4.1                                                                                 # шпангоут, за яким борти однакові
REG = {'fusR': (0, 0, 4096, 1120), 'fusL': (0, 1120, 4096, 1120), 'rear': (0, 2240, 3000, 680), 'cowl': (0, 2920, 2400, 520), 'lob': (2400, 2920, 560, 520), 'wingT': (2960, 2920, 1136, 260), 'wingB': (2960, 3180, 1136, 260),
       'nac': (3000, 2240, 520, 340), 'fin': (3520, 2240, 576, 340), 'stT': (3000, 2580, 560, 170), 'stB': (3000, 2750, 560, 170), 'panel': (3560, 2580, 300, 200), 'exh': (3860, 2580, 236, 200), 'hump': (3560, 2780, 300, 140), 'side': (3860, 2780, 236, 140),
       'bladeT': (0, 3440, 2560, 110), 'bladeB': (0, 3550, 2560, 110), 'tblade': (0, 3660, 1000, 100), 'inR': (0, 3760, 1280, 160), 'inL': (0, 3920, 1280, 160), 'hub': (1000, 3660, 200, 100), 'wheel': (1280, 3760, 160, 160), 'wheeln': (1280, 3920, 160, 160),
       'plug': (1440, 3760, 160, 160), 'seat': (1440, 3920, 160, 160), 'floor': (1600, 3760, 200, 160), 'wall': (1600, 3920, 200, 160), 'rubber': (1200, 3660, 64, 64), 'glass': (1264, 3660, 64, 64), 'dark': (1328, 3660, 64, 64), 'lred': (1392, 3660, 64, 64), 'lgrn': (1456, 3660, 64, 64), 'inner': (1520, 3660, 64, 64),
       'lamp': (1584, 3660, 100, 100), 'grille': (1684, 3660, 200, 100), 'fan': (1800, 3760, 160, 160), 'steel': (2560, 3440, 1536, 40), 'black': (2560, 3480, 1536, 40), 'main': (2560, 3520, 1536, 40), 'alu': (2560, 3560, 1536, 40), 'arm': (2560, 3600, 1536, 40), 'tread': (2560, 3650, 1536, 256), 'blis': (1264, 3727, 64, 32)}
K = Kit('mi6', REG, 4096, 4096, ('steel', 'black', 'main', 'alu', 'arm'), 6); K.nml = 'mi6'


class Fus(Body):
    """біля полюса носа нормалі сходяться вперед, щоб скло не мало зірки затінення"""
    def nrm(self, y, t):
        n, P = super().nrm(y, t), self.pos(y, t); r = np.hypot(P[..., 0], P[..., 2] - 2.06); k = (np.clip(1.25 - r / .34, 0, 1) * (P[..., 1] > 10.5))[..., None]; n = n * (1 - k) + np.array([0, 1., 0]) * k; return n / np.linalg.norm(n, axis=-1, keepdims=True)


# фюзеляж із балкою: (y, низ, верх, рівень найбільшої ширини, півширина, показники опуклості)
FUS = Fus([(10.70, 2.02, 2.10, 2.06, .04, 2, 2), (10.695, 1.92, 2.20, 2.06, .14, 2, 2), (10.675, 1.80, 2.32, 2.06, .26, 2, 2), (10.64, 1.70, 2.42, 2.06, .36, 2, 2), (10.60, 1.635, 2.48, 2.06, .42, 2, 2), (10.40, 1.46, 2.56, 2.05, .58, 2, 2), (10.1, 1.29, 2.68, 2.03, .76, 2, 2), (9.7, 1.13, 2.82, 2.01, .94, 2, 2), (9.35, 1.02, 2.93, 2.0, 1.06, 2, 2), (9.22, .985, 2.98, 2.0, 1.10, 2, 2),
           (9.12, .96, 3.05, 2.0, 1.13, 2.02, 2), (8.95, .93, 3.21, 2.0, 1.17, 2.06, 2), (8.78, .90, 3.35, 2.0, 1.205, 2.1, 2), (8.6, .88, 3.425, 2.0, 1.235, 2.13, 2), (8.4, .86, 3.47, 2.0, 1.265, 2.16, 2), (8.0, .82, 3.52, 2.0, 1.31, 2.2, 2.1), (7.2, .77, 3.57, 2.0, 1.36, 2.2, 2.2), (6, .72, 3.62, 2.0, 1.40, 2.2, 2.2), (4, .64, 3.64, 2.0, 1.44, 2.2, 2.2), (0, .50, 3.66, 2.0, 1.45, 2.2, 2.2),
           (-3, .45, 4.9, 2.05, 1.46, 2, 2.2), (-4.1, .475, 4.87, 2.07, 1.46, 2, 2.15), (-5, .52, 4.84, 2.1, 1.46, 2, 2.1), (-6.5, .68, 4.75, 2.2, 1.44, 2, 2), (-7.5, .92, 4.66, 2.35, 1.38, 2, 2), (-8.5, 1.38, 4.55, 2.52, 1.27, 2, 2), (-9.3, 1.90, 4.47, 2.66, 1.13, 2, 2), (-9.8, 2.26, 4.41, 2.86, 1.02, 2, 2), (-10.12, 2.50, 4.38, 3.18, .945, 2, 2), (-10.24, 2.572, 4.37, 3.42, .905, 2, 2),
           (-11, 2.58, 4.30, 3.44, .86, 2, 2), (-13, 2.58, 4.14, 3.36, .77, 2, 2), (-15, 2.58, 3.99, 3.28, .67, 2, 2), (-16.8, 2.58, 3.80, 3.2, .56, 2, 2), (-18.2, 2.59, 3.6, 3.1, .42, 2, 2), (-19.0, 2.72, 3.42, 3.06, .24, 2, 2), (-19.45, 2.90, 3.2, 3.05, .07, 2, 2)], 'fusR')


class Part(Body):
    """частина розгортки фюзеляжу між двома шпангоутами: та сама поверхня, своя ділянка атласу"""
    def __init__(self, B, a, b, key): self.B, self.S, self.key, self.y0, self.y1 = B, B.S, key, a, b

    def nrm(self, y, t): return self.B.nrm(np.asarray(y, float), t)


FR, FL_, RE = Part(FUS, YS, 10.70, 'fusR'), Part(FUS, YS, 10.70, 'fusL'), Part(FUS, -19.45, YS, 'rear')
COWL = Body([(7.12, 2.7, 3.66, 3.45, 0.6, 2.2, 2.4), (7.05, 2.7, 3.74, 3.45, 0.78, 2.3, 2.4), (6.92, 2.7, 3.8, 3.45, 0.93, 2.4, 2.4), (6.76, 2.7, 3.84, 3.45, 1.04, 2.5, 2.4), (6.57, 2.7, 3.87, 3.45, 1.11, 2.6, 2.4), (6.55, 2.7, 4.7, 3.75, 1.12, 2.6, 2.6), (6.2, 2.7, 4.76, 3.75, 1.14, 2.6, 2.6), (5, 2.7, 4.85, 3.75, 1.18, 2.5, 2.6), (3.6, 2.7, 4.93, 3.75, 1.23, 2.45, 2.6), (2.6, 2.7, 5.05, 3.75, 1.27, 2.35, 2.6), (1.5, 2.7, 5.3, 3.75, 1.32, 2.2, 2.3), (0.5, 2.7, 5.43, 3.75, 1.35, 2.05, 2.3),
             (-0.5, 2.7, 5.43, 3.75, 1.36, 1.95, 2.3), (-1.4, 2.7, 5.32, 3.75, 1.36, 1.95, 2.3), (-2.1, 2.7, 5.13, 3.75, 1.36, 1.95, 2.3), (-2.7, 2.7, 4.94, 3.75, 1.36, 1.95, 2.3), (-3.4, 2.7, 4.72, 3.75, 1.34, 1.95, 2.3)], 'cowl')
NAC = Body([(7.12, 3.67, 4.65, 4.16, .49, 2, 2), (7.0, 3.655, 4.67, 4.16, .505, 2, 2), (6.62, 3.61, 4.725, 4.14, .58, 2.05, 2), (6.1, 3.6, 4.75, 4.1, .60, 2.1, 2), (5.6, 3.6, 4.74, 4.05, .57, 2.1, 2)], 'nac')
HUMP = Body([(2.56, 4.7, 5.50, 5.12, .33, 2.1, 2), (2.50, 4.7, 5.53, 5.12, .365, 2.1, 2), (2.2, 4.7, 5.55, 5.12, .39, 2.1, 2), (1.2, 4.7, 5.585, 5.12, .44, 2.1, 2), (.3, 4.7, 5.61, 5.12, .52, 2.1, 2), (-.5, 4.7, 5.585, 5.1, .56, 2.1, 2), (-1.3, 4.7, 5.50, 5.05, .58, 2.1, 2), (-1.95, 4.7, 5.40, 5.0, .57, 2.2, 2), (-2.12, 4.7, 5.37, 5.0, .55, 2.2, 2)], 'hump')
WING = Wing([(0, (1.0, -.38, 4.46), 3.05, .17, .27), (.6, (1.6, -.46, 4.45), 2.94, .165, .27), (6.35, (7.35, -1.02, 4.24), 1.80, .13, .25)], 'wingT', 'wingB', (0, 0, 1), .02, .30, .45)
STAB = Wing([(0, (.2, -14.98, 3.30), 1.62, .13, .10), (1.95, (2.15, -15.14, 3.30), 1.36, .11, .10)], 'stT', 'stB', (0, 0, 1), 0, .25, .4)
FIN = Wing([(z - 2.92, (0, y, z), y - e, t / (y - e), 0) for z, y, e, t in ((2.92, -16.1, -19.42, .50), (3.2, -16.45, -19.72, .56), (3.74, -17.1, -20.2, .52), (4.4, -18.12, -20.68, .46), (5.0, -18.95, -21.12, .41), (5.6, -19.72, -21.56, .37), (6.12, -20.32, -21.94, .34))], 'fin', 'fin', (1, 0, 0), 0, .28, .3)
HZ, TIP = 6.62, (1.37, -20.96, 6.39)                                                      # площина несного гвинта, втулка кермового
# ілюмінатори (y, z) лівого й правого бортів; двері, вікна, шибки носа
WL = [(6.33, 2.62), (5.35, 2.575), (4.39, 2.53), (3.12, 2.475), (1.46, 2.40), (.04, 2.335), (-.94, 2.29), (-2.35, 2.225), (-3.47, 2.16)]; WR = [(-3.36, 2.17), (-2.27, 2.265), (-.92, 2.33), (.05, 2.37), (1.41, 2.43), (2.34, 2.475), (3.29, 2.52), (4.23, 2.555), (5.18, 2.60), (6.12, 2.635)]
PW = [(8.86, 2.51), (8.29, 2.50), (8.20, 2.97), (8.61, 2.97)]; W3 = [(7.84, 2.53), (7.28, 2.52), (7.18, 2.95), (7.68, 2.95)]; W4 = [(7.66, 2.66), (7.44, 2.66), (7.35, 3.05), (7.57, 3.05)]
NO = [np.array(q, float) for q in ([(.33, 2.37), (.41, 2.45), (.49, 2.42), (.61, 2.24), (.63, 2.10), (.52, 2.085), (.47, 2.18)], [(.46, 2.52), (.57, 2.52), (.68, 2.42), (.80, 2.25), (.825, 2.10), (.695, 2.09), (.67, 2.18)], [(.49, 2.00), (.63, 1.99), (.64, 1.90), (.585, 1.74), (.53, 1.735), (.48, 1.83)], [(.675, 1.92), (.825, 1.90), (.80, 1.69), (.70, 1.56), (.625, 1.63)], [(.05, 2.545), (.17, 2.545), (.28, 2.50), (.25, 2.43), (.15, 2.445), (.06, 2.46)])]
WS = [np.array(q, float) for q in ([(.035, 2.87), (.505, 2.83), (.405, 3.165), (.035, 3.20)], [(.56, 2.81), (.965, 2.655), (.79, 3.09), (.465, 3.15)], [(.30, 3.265), (.68, 3.19), (.62, 3.30), (.36, 3.345)])]
DOORN = [(9.44, 1.52), (9.44, 2.33), (9.54, 2.44), (10.06, 2.46), (10.19, 2.28), (10.13, 1.60), (10.02, 1.47), (9.52, 1.45)]; WN = [(9.73, 2.12), (9.72, 2.32), (10.04, 2.35), (10.12, 2.13)]
EXN, EXC, EXA, EXB = np.array([.885, -.07, .46]), np.array([1.16, 1.56, 4.72]), .74, .50                                 # вихлоп: нормаль, центр зрізу, півосі вздовж літака й угору
EXN = EXN / np.linalg.norm(EXN); EXU = np.array([0, 1., 0]) - EXN * EXN[1]; EXU /= np.linalg.norm(EXU); EXV = np.cross(EXN, EXU); EXV *= np.sign(EXV[2])
PAL = {'mi6': dict(base=(138, 146, 150), band=(58, 60, 60), nacband=(166, 168, 168), dirt=1.), 'stored': dict(base=(88, 131, 135), band=(62, 72, 70), nacband=(88, 131, 135), dirt=1.7)}
CACHE = {}


# ================================================================ текстура
def panes(y, ax, z, s):
    """скління носа й кабіни (усередині від'ємна), s - борт: праворуч замість великих шибок двері штурмана"""
    f = y > 9.75; r = np.hypot(ax, z - 2.06); an = np.degrees(np.arctan2(ax, z - 2.06)); G = [np.where(y > 10.45, r - .335, 1), np.where(y > 10.3, np.maximum(np.maximum(.445 - r, r - .555), np.maximum(4 - an, an - 92) * .0087), 1)]
    G += [np.where(f, sdf(NO[i], ax, z, .025) - .014, 1) for i in ((0, 1, 2, 3, 4) if s < 0 else (0, 2, 4))] + [np.where((y > 8.45) & (y < 9.6), sdf(q, ax, z, .03), 1) for q in WS]
    G += [np.where(ax > .5, sdf(PW, y, z, .05), 1), np.where(ax > .5, sdf(W3 if s < 0 else W4, y, z, .04), 1)] + ([] if s < 0 else [np.where(ax > .4, sdf(WN, y, z, .04), 1)]); return G


def roundel(S, u, w, r, n):
    """кокарда ПС ЗСУ: жовте кільце, блакитне осердя; фарба вицвіла"""
    d = np.hypot(u, w); S.area(soft(r - d) * np.clip(.93 - n * .06, .6, 1), (222, 184, 74)); S.area(soft(r * .50 - d) * np.clip(.93 - n * .06, .6, 1), (96, 160, 196))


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


def skin(v, k, s):
    """передня частина борту: s = 1 правий, -1 лівий"""
    p = PAL[v]; S = Skin(K, k); Y, T, P, L = (FR if s > 0 else FL_).grid(K, k); ax, z = P[..., 0], P[..., 2]; G = panes(Y, ax, z, s); W = [np.where(ax > .8, np.hypot(Y - a, z - b), 9) - .20 for a, b in (WR if s > 0 else WL)]; gl = np.minimum.reduce(G + W); ok = gl > .05; low = z < 3.45
    seams(S, Y, L, z, (10.28, 9.32, 8.08, 6.86, 5.86, 4.86, 3.86, 2.30, .56, -.40, -1.55, -2.62, -3.55), ((2.92, -4.1, 7.0), (1.86, -4.1, 9.2), (1.38, -4.1, 8.9), (.93, -4.1, 7.0)), ok & low)
    for q in np.arange(-3.9, 9.9, .245): S.rivets(Y - q, L, .055, .004, .085, ok & low)
    for q in np.arange(.75, 3.4, .155): S.rivets(z - q, Y, .055, .004, .075, ok & (Y < 9.2))
    for d in G: S.rivets(d - .050, Y * 1.0 + z, .05, .0045, .22); window(S, d, .022, tuple(int(q * .86) for q in p['base']))
    for d in W: window(S, d, .024, (84, 90, 92)); S.rivets(d - .042, np.where(True, Y + z, 0), .05, .0045, .2)
    if s < 0:
        S.line(np.where(ax > .5, sdf([(9.17, 2.02), (8.60, 3.07), (8.48, 3.15), (8.13, 3.15), (8.05, 3.06), (8.20, 2.08), (8.33, 1.96), (9.06, 1.98)], Y, z, .03), 1), .008, .65, 2.4); S.line(np.where(ax > .5, sdf([(7.97, 2.0), (7.79, 3.04), (7.62, 3.13), (7.10, 3.13), (7.04, 3.06), (7.26, 2.0), (7.36, 1.91), (7.82, 1.91)], Y, z, .03), 1), .008, .65, 2.4)
        d = np.where(ax > .6, sdf([(3.58, 1.19), (3.58, 2.99), (2.66, 2.99), (2.66, 1.19)], Y, z, .10), 1); S.line(d, .009, .75, 2.8); S.rivets(d + .05, Y + z, .05, .0045, .2)
        d = np.where(ax > .5, sdf([(8.86, 1.24), (8.86, 1.52), (7.42, 1.50), (7.42, 1.17)], Y, z, .03), 1); S.line(d, .007, .6, 2.2); S.line(np.where(d < 0, Y - 8.10, 1), .005, .5, 1.8); [S.area(soft(.012 - np.abs(Y - q)) * soft(.016 - np.abs(z - 1.47)), (44, 46, 46)) for q in (8.7, 8.45, 8.2, 7.95, 7.7, 7.5)]
        H = ((8.60, 1.89, .11, .09), (7.31, 1.74, .19, .15), (5.0, 1.10, .13, .09), (1.05, 2.1, .16, .12), (-1.6, 1.5, .10, .12), (-1.2, 1.42, .16, .06))
    else:
        d = np.where(ax > .3, sdf(DOORN, Y, z, .06), 1); S.line(d, .009, .75, 2.8); S.rivets(d + .05, Y + z, .05, .0045, .2)
        S.line(np.where(ax > .5, sdf([(9.12, 2.03), (8.74, 2.98), (8.56, 3.13), (8.14, 3.13), (8.05, 3.02), (8.20, 2.06), (8.33, 1.97), (9.05, 1.99)], Y, z, .03), 1), .008, .65, 2.4)
        d = np.where(ax > .5, sdf([(-2.98, .97), (-2.98, 2.64), (-3.92, 2.64), (-3.92, .97)], Y, z, .10), 1); S.line(d, .009, .75, 2.8); S.rivets(d + .05, Y + z, .05, .0045, .2); H = ((-1.72, 1.32, .14, .14), (6.05, 1.75, .10, .18), (-.65, 1.9, .06, .30), (3.4, 1.3, .12, .09))
    for a, b, c, d in H: q = np.where(ax > .4, sdf([(a - c, b - d), (a + c, b - d), (a + c, b + d), (a - c, b + d)], Y, z, .03), 1); S.line(q, .005, .5, 1.8); S.rivets(q + .02, Y + z, .04, .004, .16)
    if v == 'mi6': q = np.where(ax > .4, sdf([(7.12, 1.60), (7.50, 1.60), (7.50, 1.88), (7.12, 1.88)], Y, z, .05), 1); S.area(soft(-q) * .7 * (s < 0), (132, 128, 116), 60)
    e = np.interp(Y, [8.6, 9.8], [1, .35]) * p['dirt']; S.dirt(np.clip(K.n(k, 46, 16) * .05 + np.interp(z, [.5, 1.2], [.16, 0]) - .04, 0, .3) * e); S.dirt(np.clip(K.n(k, 6, 60) * .03 + np.interp(z, [2.3, 3.4], [0, .06]) - .03, 0, .12) * e)
    for a, b, c, d in H + ((8.12, 1.5, .02, .3), (6.86, 2.6, .02, .2), (-2.94, 1.25, .03, .1), (2.62, 1.4, .03, .1), (4.4, 2.3, .06, .05), (-.94, 2.1, .06, .05)): streak(S, Y, z, a, b - d, c, .35 + (a * 7.3 % 1) * .45, .30 * p['dirt'] ** .5, ax > .4)
    hw = np.interp(z, [.5, 1.3, 2.9], [1.05, .85, .35]) + K.n(k, 10, 45) * .22; q = np.clip((hw - np.abs(Y + .1 + K.n(k, 60, 200) * .15)) / .45, 0, 1); S.dirt(q * np.interp(z, [.5, 1.2, 2.2, 2.9], [.34, .30, .16, 0]) * np.clip(.8 + K.n(k, 14, 10) * .25, .3, 1.2) * e, (58, 56, 52)); [streak(S, Y, z, a, b, .035, c, .30, ax > .4, (52, 50, 47)) for a, b, c in ((-.55, 2.1, .8), (-.15, 2.5, .9), (.3, 1.9, .6), (.62, 1.5, .5))]      # масляна пляма під редуктором
    if v == 'stored': S.area(np.clip(K.n(k, 60, 24) * .08 + np.interp(z, [2.4, 3.5], [0, .20]) - .02, 0, .30), (168, 186, 182)); S.area(np.clip((K.n(k, 2, 2) * .5 + K.n(k, 14, 12) * .7 - 1.75) * 2, 0, .8), (124, 112, 96))
    else: S.area(np.clip((K.n(k, 1.6, 1.6) * .5 + K.n(k, 12, 9) * .75 - 2.05) * 2, 0, .7), (128, 122, 110))
    return Y, P, G


def treads():
    """ромбічний протектор: дві сім'ї навскісних канавок, гладкі боковини"""
    S = Skin(K, 'tread'); _, _, w, h = K.reg['tread']; u, q = np.meshgrid((np.arange(w) + .5) / w * 4.15, ((np.arange(h) + .5) / h - .5) * .62); on = soft(.215 - np.abs(q), .012); d = np.minimum(*[np.abs((u + s * q * 1.15) % .0943 - .0471) for s in (-1, 1)]); g = soft(.0075 - np.abs(d), .004) * on; S.rel[:] -= g * 7; S.area(g * .75, (20, 20, 20)); S.dirt(np.clip(on * .16 + K.n('tread', 20, 8) * .05, 0, .3), (112, 104, 90))


def tex(v):
    p = PAL[v]; K.name = 'mi6' if v == 'mi6' else 'mi6_' + v; K.alpha[:] = 255; K.rel[:] = 0; base = p['base']; common(K); mark = v == 'mi6'
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((112, 122, 128), (72, 82, 88), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 78 if mark else 104; K.cut(K.gloss, 'glass')[:] = 238
    K.fill('inner', (122, 146, 140), 40); K.fill('wall', (122, 146, 140), 40); K.fill('floor', (96, 100, 98), 50, 0, .04, .05); K.fill('lgrn', (24, 120, 60), 200); K.fill('plug', (158, 40, 32), 50, 0, .04, .06); K.fill('seat', (92, 84, 70), 30, 0, .03, .04); K.fill('side', (112, 136, 130), 60); K.fill('blis', (164, 172, 175), 235, 0, 0, 0); K.cut(K.alpha, 'blis')[:] = 118; K.fill('tread', (50, 50, 49), 22, 0, .03, .06); treads()
    for k, c, r, q in (('steel', (128, 130, 128), 2.4, 110), ('black', (34, 35, 35), 3.4, 0), ('main', base, 3.0, 0), ('alu', (150, 152, 150), 2.8, 140), ('arm', (98, 94, 86), .9, 70)): K.paint(k, c, r, .06, 100, q)
    for k in ('fusR', 'fusL', 'rear', 'cowl', 'lob', 'wingT', 'wingB', 'nac', 'fin', 'stT', 'stB', 'hump', 'exh'): K.fill(k, base, 95 if mark else 60, 0, .010, .03)
    K.paint('hub', (66, 64, 60), .9, .12, 90, 60)
    for k, s in (('fusR', 1), ('fusL', -1)): skin(v, k, s)
    # лоб: пряма проєкція на площину шпангоута, обидва борти поруч
    S = Skin(K, 'lob'); _, _, w, h = K.reg['lob']; X, Q = np.meshgrid((np.arange(w) + .5) / w * 1.8 - .9, 2.86 - (np.arange(h) + .5) / h * 1.68); ax = np.abs(X); r = np.hypot(X, Q - 2.06); an = np.arctan2(X, Q - 2.06); y9 = np.full(X.shape, 10.6)
    A, B = (panes(y9, ax, Q, s)[:7 if s < 0 else 5] for s in (1, -1)); S.area(soft(np.minimum(r - .335, .415 - r)), (138, 144, 146) if mark else base, 140); S.line(r - .42, .005, .6, 2.2); S.rivets(r - .39, an * .39, .035, .004, .3)
    for d, m in [(d, X > 0) for d in A] + [(d, X <= 0) for d in B]: d = np.where(m, d, 1); S.rivets(d - .045, X + Q, .045, .0045, .22, m); window(S, d, .020, tuple(int(q * .86) for q in base))
    S.line(np.where(Q < 1.62, np.abs(X) - .36, 1), .004, .35, 1.6, r > .5); [S.rivets(np.where(Q < 1.95, r - q, 1), an * q, .04, .0045, .16) for q in (.50, .57, .63, .72)]; S.dirt(np.clip(K.n('lob', 24, 12) * .07 + np.interp(Q, [1.3, 1.9], [.14, 0]) - .04, 0, .24))
    a = K.cut(K.alpha, 'fusR').shape[1]; c = [int((e - YS) / (10.70 - YS) * a) for e in (IN0, IN1)]
    for k, q in (('inR', 'fusR'), ('inL', 'fusL')):
        _, _, w, h = K.reg[k]; K.fill(k, (122, 146, 140), 40, 0, .02, .03); K.cut(K.alpha, k)[:] = np.where(cv2.resize(K.cut(K.alpha, q)[:, c[0]:c[1]].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) < 150, 0, 255)
        S = Skin(K, k); uu = np.arange(w)[None] / w * (IN1 - IN0) * np.ones((h, 1)); [S.line(uu - e, .016, .3, 1.5) for e in np.arange(.3, IN1 - IN0, .5)]
    # задня частина з балкою
    S = Skin(K, 'rear'); Y, T, P, L = RE.grid(K); ax, z = P[..., 0], P[..., 2]; pod = np.interp(Y, [-10.2, -6.45], [2.50, 2.475]); on = np.ones(Y.shape, bool)
    seams(S, Y, L, z, (-5.55, -6.45, -7.45, -8.45, -9.35, -10.22, -11.4, -12.6, -13.8, -14.75, -16.2, -17.4, -18.4), ((3.55, -10.2, -4.1), (1.86, -8.9, -4.1), (3.40, -18.5, -10.2)), on)
    for q in np.arange(-18.9, -4.2, .245): S.rivets(Y - q, L, .055, .004, .085)
    for q in np.arange(.6, 4.7, .155): S.rivets(z - q, Y, .055, .004, .075, Y > -10.2)
    S.area(soft(.020 - np.abs(z - pod)) * (Y < -6.45) * (Y > -10.24), (22, 23, 23), 20); S.line(np.where((Y < -6.45) & (Y > -10.24), z - pod + .05, 1), .006, .4, 1.6); q = (Y + 6.45) * .60 + (z - 2.475) * .79; S.area(soft(.010 - np.abs(q)) * (z < 2.475) * (z > .93) * (Y > -6.6), (26, 27, 27), 20)      # рознім стулок вантажного люка й трос до замка
    for a, b in ((-6.45, 2.475), (-4.47, .96)): S.area(soft(.07 - np.hypot(Y - a, z - b)), (74, 76, 74)); S.line(np.hypot(Y - a, z - b) - .09, .005, .5, 1.8)
    q = np.minimum.reduce([Y + 7.52, -7.10 - Y, z - 2.10, 2.34 - z]); S.area(soft(q) * (np.abs((Y * 1.0) % .055 - .0275) < .012), (24, 25, 26), 20); S.line(np.where(ax > .5, sdf([(-7.56, 2.07), (-7.06, 2.07), (-7.06, 2.37), (-7.56, 2.37)], Y, z, .02), 1), .005, .5, 1.8)
    q = np.hypot((Y + 6.52) / .16, (z - 1.66) / .20) - 1; S.line(q * .17, .006, .5, 2); S.line(np.where(Y < -9.9, ax - .02, 1), .006, .4, 1.5, z < 2.6); S.line(np.where((Y < -4.6) & (Y > -10.2) & (z < pod), ax - .012, 1), .010, .7, 2.5, z < 2.4)
    if mark: roundel(S, Y + 4.87, z - 2.655, .485, K.n('rear', 5, 5))
    S.dirt(np.clip(K.n('rear', 40, 12) * .04 + np.interp(z, [.5, 1.5], [.16, 0]) * (Y > -10) - .04, 0, .3) * p['dirt']); [streak(S, Y, z, a, b, .03, c, .30, ax > .2) for a, b, c in ((-4.47, .9, .3), (-6.45, 2.4, .6), (-7.2, 2.06, .5), (-7.4, 2.06, .4), (-6.52, 1.44, .35), (-8.6, 2.45, .5), (-9.4, 2.45, .4))]
    if not mark: S.area(np.clip(K.n('rear', 60, 24) * .08 + np.interp(z, [3.2, 4.8], [0, .20]) - .05, 0, .34), (168, 186, 182)); S.area(np.clip((K.n('rear', 2, 2) * .5 + K.n('rear', 14, 12) * .7 - 1.75) * 2, 0, .8), (124, 112, 96))
    # капот двигунів і редуктора
    S = Skin(K, 'cowl'); Y, T, P, L = COWL.grid(K); ax, z = P[..., 0], P[..., 2]; seams(S, Y, L, z, (6.62, 4.86, 2.80, .92, -.42, -1.45, -2.5), ((4.42, 2.8, 6.5), (3.98, .92, 6.5), (3.53, .92, 6.5)), z > 3.4, .0045)
    q = P * (1, 1, 1) - EXC; ex = np.hypot((q @ EXU) / EXA, (q @ EXV) / EXB) - 1; ex = np.where(ax > .4, ex * .6, 1); S.al[:] = np.minimum(S.al, aa(ex + .02) * 255); S.rivets(ex - .07, Y + z, .05, .005, .24)
    for a, b in ((5.01, 5.62), (2.97, 4.70), (1.28, 2.65)): louvres(S, Y, z, a, b, 3.64, 3.87, .115, m=ax > .6)
    for a, b in ((4.72, 5.24), (3.18, 3.60), (-1.35, -.75)): louvres(S, Y, z, a, b, 4.13, 4.37, .10, m=ax > .5)
    for a, b in ((4.92, 6.42), (2.86, 4.80), (1.02, 2.74)): q = np.where(ax > .6, sdf([(a, 3.57), (b, 3.57), (b, 3.95), (a, 3.95)], Y, z, .04), 1); S.rel[:] += soft(-q, .012) * 5; S.line(q, .007, .6, 2.4); S.rivets(q + .028, Y + z, .045, .0045, .22)
    for q in (4.55, 4.435, 4.32, 4.205, 4.09): S.area(soft(np.minimum(.022 - np.abs(Y - q), .11 - np.abs(z - 3.755))), (18, 19, 20), 20)
    for a, b, c, d in ((5.75, 4.38, .13, .10), (3.95, 4.36, .16, .11), (2.55, 4.32, .10, .07), (-.05, 3.95, .16, .10), (-.9, 4.7, .28, .22)): q = np.where(ax > .4, sdf([(a - c, b - d), (a + c, b - d), (a + c, b + d), (a - c, b + d)], Y, z, .03), 1); S.line(q, .005, .5, 1.8); S.rivets(q + .02, Y + z, .04, .004, .16)
    for a, b in ((4.42, 4.36), (2.92, 4.36)): S.area(soft(.07 - np.where(ax > .4, np.hypot(Y - a, z - b), 9)) * .7, (188, 186, 166)); S.line(np.where(ax > .4, np.hypot(Y - a, z - b), 9) - .075, .005, .4, 1.5)
    q = np.minimum.reduce([Y + 2.35, -1.30 - Y, z - 4.55, 5.05 - z]); S.line(q, .006, .5, 2); S.dirt(np.clip(np.interp(np.hypot((Y - .9) * .6, z - 4.45), [.3, 1.3], [.45, 0]) + K.n('cowl', 20, 8) * .06 - .04, 0, .5) * (ax > .5) * .8, (58, 55, 52)); [streak(S, Y, z, a, 4.30, .05, .9, .34, ax > .5, (50, 48, 46)) for a in (.95, 1.22, 1.5, 1.8, 2.05)]; S.dirt(np.clip(K.n('cowl', 30, 12) * .04 - .02, 0, .1) * p['dirt'])
    if not mark: S.area(np.clip(K.n('cowl', 40, 20) * .12 + .06, 0, .3), (168, 186, 182))
    S = Skin(K, 'nac'); Y, T, P, L = NAC.grid(K); S.area(soft(np.minimum(Y - 6.63, 7.0 - Y)), p['nacband'], 175 if mark else 70, 190 if mark else 0); [(S.line(Y - q, .006, .5, 2), S.rivets(Y - q + .025, L, .036, .0045, .22), S.rivets(Y - q - .025, L, .036, .0045, .22)) for q in (6.63, 7.0)]; S.dirt(np.clip(K.n('nac', 20, 10) * .08 - .02, 0, .2))
    S = Skin(K, 'hump'); Y, T, P, L = HUMP.grid(K); [(S.line(Y - q, .006, .4, 1.6), S.rivets(Y - q + .025, L, .036, .0045, .18)) for q in (2.2, 1.2, .3, -.6, -1.5)]; S.dirt(np.clip(K.n('hump', 16, 10) * .09 - .02, 0, .2))
    S = Skin(K, 'exh'); _, _, w, h = K.reg['exh']; vv = (np.arange(h)[:, None] + .5) / h * np.ones((1, w)); uu = (np.arange(w)[None] + .5) / w * np.ones((h, 1)); S.rivets(vv * .5 - .08, uu * 4, .05, .006, .25); S.rivets(vv * .5 - .40, uu * 4, .05, .006, .25); S.dirt(np.clip(K.n('exh', 16, 8) * .1 + .06, 0, .3), (92, 80, 68))
    # крило, кіль, стабілізатор
    for k, W, fs in (('wingT', WING, (.6, 1.3, 2.5, 3.6, 4.7, 5.7)), ('wingB', WING, (.6, 1.3, 2.5, 3.6, 4.7, 5.7)), ('stT', STAB, (.55, 1.0, 1.45, 1.9)), ('stB', STAB, (.55, 1.0, 1.45, 1.9))):
        S = Skin(K, k); s, c, _ = W.grid(K, k); q = c * W.ch(s)
        if W is WING: S.area(soft(2.55 - s) * soft(s - .62), p['band'], 70)
        for f in fs: S.line(s - f, .005, .3, 1.2); S.rivets(s - f - .022, q, .04, .005, .16); S.rivets(s - f + .022, q, .04, .005, .16)
        for f in (.14, .38, .70): S.line((c - f) * W.ch(s), .005, .3, 1.1); S.rivets((c - f) * W.ch(s) + .025, s, .04, .005, .15)
        if k == 'wingB': S.line(np.where(s > .7, (c - .72) * W.ch(s), 1), .012, .85, 3); [S.area(soft(.10 - np.abs(s - f)) * soft(.014 - np.abs((c - .30) * W.ch(s))) * .9, (26, 27, 28)) for f in (1.5, 3.1, 4.6)]
        for f in np.arange(.8, 6.4, .32): S.rivets(s - f, q, .06, .0045, .09)
        S.dirt(np.clip(K.n(k, 18, 10) * .1 - .02, 0, .2) * p['dirt'])
    S = Skin(K, 'fin'); s, c, _ = FIN.grid(K, 'fin'); [(S.line(s - f, .006, .35, 1.4), S.rivets(s - f - .025, c * FIN.ch(s), .04, .005, .18)) for f in (.95, 1.5, 2.05, 2.6, 3.15)]; [(S.line((c - f) * FIN.ch(s), .006, .35, 1.3), S.rivets((c - f) * FIN.ch(s) + .025, s, .04, .005, .17)) for f in (.22, .66)]; S.dirt(np.clip(K.n('fin', 16, 26) * .12 - .02, 0, .26) * p['dirt'], (120, 118, 110))
    # лопаті: верх світлий, низ темний, гумова смуга передньої кромки
    for k, c in (('bladeT', (98, 102, 101)), ('bladeB', (70, 73, 73))):
        K.fill(k, c, 60, 0, .02, .05); S = Skin(K, k); _, _, w, h = K.reg[k]; u = np.ones((h, 1)) * (np.arange(w)[None] / w); vv = np.arange(h)[:, None] / h * np.ones((1, w)); S.area(soft(vv - .86, .01) * .9, (44, 46, 46), 50)
        for f in np.linspace(.155, .985, 21): S.line((u - f) * 17.5, .014, .45, 1.0, vv < .86)
        S.line((vv - .62) * 1.0, .008, .25, .8); S.dirt(np.clip(K.n(k, 30, 6) * .10 - .02, 0, .22))
    K.fill('tblade', (150, 154, 152), 70, 0, .02, .04); S = Skin(K, 'tblade'); _, _, w, h = K.reg['tblade']; u = np.ones((h, 1)) * (np.arange(w)[None] / w); vv = np.arange(h)[:, None] / h * np.ones((1, w)); S.area(u > .945, (168, 42, 42), 80); S.area((vv > .84) * .8 * (u > .22), (96, 100, 100), 110, 60); S.dirt(np.clip(K.n('tblade', 14, 5) * .1 - .02, 0, .2))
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
    def plug(d, w, h): c = w / 2; d.ellipse([3, 3, w - 3, h - 3], outline=(96, 24, 20), width=3); d.line([c, 0, c, h], fill=(112, 28, 24), width=2); d.line([0, c, w, c], fill=(112, 28, 24), width=2)
    K.draw('lamp', lamp); K.draw('grille', grille); K.draw('fan', fan); K.draw('plug', plug); S = Skin(K, 'seat'); _, _, w, h = K.reg['seat']; beads(S, np.arange(w)[None] / w * np.ones((h, 1)), .125, .02, .22)
    S = Skin(K, 'floor'); beads(S, np.arange(160)[:, None] / 160 * np.ones((1, 200)), .06, .010, .12); S = Skin(K, 'wall'); yy, xx = np.mgrid[0:160, 0:200]; S.line((xx % 50) - 25., 2, .3, 1); S.line((yy % 53) - 26., 2, .3, 1); K.save(nml=mark)


# ================================================================ геометрія
IN0, IN1 = -4.0, 10.1
_T = np.linspace(0, 1, 260); _Q = {}


def ring(B, y):
    k = id(B), round(float(y), 4)
    if k not in _Q: _Q[k] = B.pos(np.full(260, float(y)), _T)
    return _Q[k]


def hx(y, z, B=FUS): P = ring(B, y); return float(np.interp(z, P[:, 2], P[:, 0]))


def top(B, y, x=0.): P = ring(B, y)[90:]; return float(np.interp(-abs(x), -np.maximum.accumulate(P[::-1, 0])[::-1], P[:, 2]))


def bot(y, x=0.): P = ring(FUS, y)[:100]; return float(np.interp(abs(x), P[:, 0], P[:, 2]))


_YF = np.linspace(8.3, 10.69, 300)


def front(x, z, o=0.):
    """точка носа над (x, z) у передній проєкції, винесена на o по нормалі"""
    w = np.array([hx(y, z) if ring(FUS, y)[0, 2] < z < ring(FUS, y)[-1, 2] else 0. for y in _YF]); w = np.maximum.accumulate(w[::-1])[::-1]; y = float(np.interp(-abs(x), -w, _YF)); P = ring(FUS, y); t = float(np.interp(z, P[:, 2], _T)); n = FUS.nrm(np.array([y]), np.array([t]))[0]; return np.array([x, y, z]) + n * (np.sign(x) or 1, 1, 1) * o


def flank(y, z, s, o=0., B=FUS): P = ring(B, y); n = B.nrm(np.array([y]), np.array([float(np.interp(z, P[:, 2], _T))]))[0]; return (np.array([hx(y, z, B), y, z]) + n * o) * (s, 1, 1)


def loop(P, r=.05, n=4, grow=0.):
    """замкнена ламана зі скругленими кутами, grow - розсунути від центра"""
    P = np.array(P, float); c = P.mean(0); P = P + (P - c) / np.linalg.norm(P - c, axis=1, keepdims=True) * grow; Q = []
    for a, b, d in zip(np.roll(P, 1, 0), P, np.roll(P, -1, 0)): e, f = (a - b) / np.linalg.norm(a - b), (d - b) / np.linalg.norm(d - b); q = min(r, np.linalg.norm(a - b) * .45, np.linalg.norm(d - b) * .45); Q += [(1 - t) ** 2 * (b + e * q) + 2 * t * (1 - t) * b + t * t * (b + f * q) for t in np.linspace(0, 1, n)] + [b + f * q + (d - b - 0 * f) * 0 + (d - b) * u * .5 for u in (.5,) if np.linalg.norm(d - b) > .25]
    return Q + Q[:1]


def shell(m, B, key, n, k, at=(0, 0, 0), t0=0., sides=(1, -1), cap=True):
    ys = sorted(set(B.S[:, 0]) | set(np.linspace(B.y0, B.y1, n))); ys = sorted(set(ys[::4]) | {ys[-1]}) if Z.LOW else ys; q = Mesh(); B.mesh(q, ys, np.linspace(t0, 1, max(5, k // 3) if Z.LOW else k), key, sides=sides); B.cut(q, B.y1, 1, key, N=9, uvf=lambda p: Z.uv(key, .995, .5)) if cap else None; m.tris += moved(q, *at).tris


def disc(m, c, n, r, key, N=24, rb=None, u=None):
    """круг чи еліпс (rb, u - напрям півосі r) лицем у бік n з розгорткою на всю ділянку"""
    N = 10 if Z.LOW else N; c, n = np.array(c, float), np.array(n, float) / np.linalg.norm(n); e1 = np.cross((0, 0, 1.) if abs(n[2]) < .9 else (0, 1., 0), n) if u is None else np.array(u, float); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); A = np.linspace(0, 2 * math.pi, N + 1); q = lambda a: (c + e1 * math.cos(a) * r + e2 * math.sin(a) * (rb or r), Z.uv(key, .5 + .49 * math.cos(a), .5 + .49 * math.sin(a)))
    for a, b in zip(A, A[1:]): (p, w), (s, v) = q(a), q(b); Z.add_tri(m, (c, p, s), [n] * 3, (Z.uv(key, .5, .5), w, v))


def intakes(m, v):
    a = (0, 1, 0); cov = v == 'stored'
    for s in (-1, 1):
        shell(m, NAC, 'nac', 9, 25, (s * .53, 0, 0), cap=False); c = (s * .53, 7.10, 4.16)
        turn(m, [(.49, -.03), (.497, .03), (.495, .10), (.475, .165), (.435, .215), (.385, .235), (.340, .215), (.305, .16), (.285, .08), (.275, -.05), (.27, -.50)], 'main', c, a, 44, 40); disc(m, (c[0], c[1] + (.10 if cov else -.42), c[2]), a, .29 if cov else .275, 'plug' if cov else 'fan', 32)
        if cov: pipe(m, [(c[0] - .07, c[1] + .10, c[2]), (c[0] - .06, c[1] + .15, c[2]), (c[0] + .06, c[1] + .15, c[2]), (c[0] + .07, c[1] + .10, c[2])], .012, 'black', 6, bend=.02)
        elif not Z.LOW: turn(m, [(.12, 0), (.11, .06), (.06, .12), (0, .14)], 'alu', (c[0], c[1] - .42, c[2]), a, 18, 40)
    # вхід вентилятора перед редуктором
    HUMP.cut(m, HUMP.y1, 1, 'dark', N=20, uvf=lambda p: Z.uv('dark', .5, .5)); P = ring(HUMP, HUMP.y1); P = P[P[:, 2] > 5.0][::12]; R = [tuple(q + (0, .015, 0)) for q in P] + [tuple(q * (-1, 1, 1) + (0, .015, 0)) for q in P[::-1]]; pipe(m, R, .030, 'main', 8, bend=0)
    c = (0, 2.575, 5.22); disc(m, c, a, .285, 'plug' if cov else 'fan', 28); shell(m, HUMP, 'hump', 12, 21, t0=.12, cap=False); HUMP.cut(m, HUMP.y0, -1, 'grille', N=20, uvf=lambda p: Z.uv('grille', .5 + p[0] / 1.2, min(max((p[2] - 4.9) / .5, 0), 1)))


def exhaust(m, s, v):
    """овальний вихлоп: обтічник, відігнута кромка, труба вглиб, темне дно або заглушка"""
    f = np.array([s, 1, 1]); N = 14 if Z.LOW else 48; A = np.linspace(0, 2 * math.pi, N + 1); e = lambda a, k, d: (EXC + EXU * math.cos(a) * EXA * k + EXV * math.sin(a) * EXB * k + EXN * d)
    prof = [(1.30, -.30, 'exh'), (1.20, -.13, 'exh'), (1.09, -.02, 'exh'), (1.03, .035, 'exh'), (.985, .045, 'exh'), (.955, .025, 'exh'), (.93, -.05, 'black'), (.86, -.30, 'black'), (.78, -.55, 'black')]
    G = np.array([[e(a, k, d) for a in A] for k, d, _ in prof]); M = np.cross(np.gradient(G, axis=1), np.gradient(G, axis=0)); M /= np.maximum(np.linalg.norm(M, axis=2, keepdims=True), 1e-9); M *= np.sign((M[0, 0] @ (EXU * .8 + EXN * .3)) or 1)
    for i in range(len(prof) - 1):
        key = prof[i + 1][2]
        for j in range(N):
            I = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]; U = [Z.uv(key, b / N, 1 - a / 5 if key == 'exh' else .5) for a, b in I]
            for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [G[I[x]] * f for x in t], [M[I[x]] * f for x in t], [U[x] for x in t])
    cov = v == 'stored'; disc(m, (EXC + EXN * (.0 if cov else -.52)) * f, EXN * f, EXA * (.965 if cov else .80), 'plug' if cov else 'dark', 40, EXB * (.965 if cov else .80), EXU * f)
    if cov or Z.LOW: return
    for q in (-.35, .35): pipe(m, [tuple((EXC + EXU * q * EXA * .8 + EXV * w * EXB * .84 - EXN * .30) * f) for w in (-1, 1)], .022, 'black', 8)


def treaded(T, c):
    """гуму колеса (усе далі .45 від осі) розгорнути на ромбічний протектор"""
    out = []
    for t in T:
        P = np.array([p for p, _, _ in t]) - c; R = np.hypot(P[:, 1], P[:, 2])
        if R.min() < .43: out.append(t); continue
        a = np.arctan2(P[:, 2], P[:, 1]) / (2 * math.pi) % 1; a = a + (a < .5) * 1. if np.ptp(a) > .5 else a; v = np.clip(np.sign(P[:, 0]) * (np.abs(P[:, 0]) + np.maximum(.60 - R, 0) * .5) / .62 + .5, .01, .99); out.append(tuple((p, n, Z.uv('tread', min(x, 1), y)) for (p, n, _), x, y in zip(t, a, v)))
    return out


def gear(m, s):
    lo = Z.LOW; w = np.array([s * 3.75, -2.07, .63]); m.tris += treaded(made(tyre, *w, .66, .48, 'wheel', 48).tris, w); h = np.array([s * 3.36, -2.07, .64]); pipe(m, [tuple(h + (s * .08, 0, -.02)), tuple(w)], .085, 'steel', 14)
    t = np.array([s * 1.43, -1.75, 3.78]); e = t - h; L = np.linalg.norm(e); e /= L; P = lambda d: tuple(h + e * d)
    pipe(m, [P(-.10), P(.36)], .115, 'main', 18); pipe(m, [P(.34), P(.72)], .098, 'alu', 18); pipe(m, [P(.70), P(1.45)], .118, 'main', 18); pipe(m, [P(1.43), P(L)], .082, 'main', 16)
    for d, r in ((.0, .145), (.33, .135), (.70, .140), (1.06, .135), (1.42, .135)): turn(m, [(r * .75, -.035), (r, -.025), (r, .025), (r * .75, .035)], 'steel', P(d), e, 20, 40)
    for y, z, r in ((-1.20, 1.07, .058), (-2.95, 1.0, .064)):
        a = flank(y, z, s, -.03); b = h + (-s * .05, .10 * (1 if y > -2 else -1), -.02); pipe(m, [tuple(a), tuple(b)], r, 'main', 14); d = (b - a) / np.linalg.norm(b - a); turn(m, [(r, 0), (r * 1.3, .02), (r * 1.3, .10), (r, .12)], 'steel', tuple(a + d * .12), d, 16, 40)
        if not lo: box(m, *sorted((a[0] - s * .02, a[0] + s * .10)), y - .08, y + .08, z - .09, z + .09, 'steel', .02)
    if not lo: pipe(m, [P(.55), tuple(np.array(P(.75)) + (0, -.19, 0)), tuple(np.array(P(1.5)) + (0, -.16, 0)), P(1.9)], .012, 'black', 6, bend=.05); pipe(m, [tuple(h + (0, .14, .02)), tuple(h + e * .30 + (0, .19, 0)), tuple(h + e * .62 + (0, .13, 0))], .018, 'steel', 8, bend=.03); pipe(m, [tuple(flank(-1.30, 1.10, s, .03)), tuple(h + (-s * .4, .05, .06)), tuple(h)], .010, 'black', 6, bend=.08)


def nosegear(m):
    y, z = 7.03, .36
    for s in (-1, 1): tyre(m, s * .27, y, z, .36, .27, 'wheeln', 38)
    pipe(m, [(-.30, y, z), (.30, y, z)], .045, 'steel', 14); pipe(m, [(0, y + .03, 1.0), (0, y + .02, .66)], .088, 'main', 20); pipe(m, [(0, y + .02, .68), (0, y, .32)], .066, 'alu', 18); turn(m, [(.085, 0), (.11, .015), (.11, .08), (.088, .095)], 'steel', (0, y + .02, .62), (0, 0, 1), 22, 40); turn(m, [(.07, -.07), (.085, -.05), (.085, .05), (.07, .07)], 'steel', (0, y, z), (1, 0, 0), 18, 40)
    disc(m, (0, y + .03, bot(y) - .006), (0, 0, -1), .20, 'dark', 24)
    if not Z.LOW: pipe(m, [(0, y - .09, .70), (0, y - .21, .54), (0, y - .07, .40)], .022, 'steel', 8, bend=.03); pipe(m, [(.07, y + .06, .95), (.12, y + .08, .62), (.08, y + .04, .40)], .010, 'black', 6, bend=.05)


def rotor(m):
    lo = Z.LOW; T = lambda P, k, c, n=28: turn(m, P, k, (0, 0, c), (0, 0, 1), n, 40)
    T([(.52, 0), (.52, .03), (.40, .07), (.36, .10)], 'main', 5.55); pipe(m, [(0, 0, 5.5), (0, 0, 6.7)], .19, 'steel', 24); T([(.20, 0), (.34, .01), (.36, .05), (.36, .12), (.30, .16), (.20, .17)], 'hub', 5.66, 32); T([(.20, 0), (.40, .01), (.43, .05), (.43, .10), (.38, .15), (.20, .16)], 'arm', 5.86, 34); T([(.20, 0), (.33, .02), (.33, .10), (.24, .13), (.20, .14)], 'hub', 6.05, 30)
    T([(.20, -.20), (.33, -.19), (.40, -.12), (.42, 0), (.40, .11), (.30, .15), (.20, .16)], 'arm', HZ, 32); T([(.20, .15), (.20, .20), (.155, .22), (.155, .33), (.13, .36), (0, .365)], 'steel', HZ, 24)
    R = 17.5; S = [(.139, 1.0, .125, 8), (.142, 1.0, .125, 8), (.25, 1.0, .12, 7.5), (.40, 1.0, .115, 6.5), (.55, 1.0, .11, 5.5), (.70, 1.0, .105, 4.5), (.85, 1.0, .10, 3.5), (.95, 1.0, .095, 3), (.985, 1.0, .09, 3), (1.0, .93, .03, 3)]; S = [S[i] for i in (0, 2, 4, 6, 8, 9)] if lo else S; one = Mesh()
    for key, i in (('bladeT', 0), ('bladeB', 1)): q = made(blade, R, key, S, (0, 0, 0), 0).tris; one.tris += q[:len(q) // 2] if i == 0 else q[len(q) // 2:]
    one = moved(one, pitch=math.pi / 2); n0 = one.tris; up = np.mean([n[2] for t in n0[:40] for _, n, _ in t]) > 0
    if not up: one.tris = [tuple((p, n, (u[0], u[1] + (110 / 4096 if (1 - u[1]) * 4096 >= 3550 else -110 / 4096))) for p, n, u in t) for t in one.tris]
    dz = lambda r: .075 * max(r - .5, 0) + .0035 * max(r - .5, 0) ** 2                                      # провис лопатей на стоянці
    one.tris = [tuple((np.array(p) - (0, 0, dz(p[0])), n, u) for p, n, u in t) for t in one.tris]
    for f in (S[0][0] * R,):
        # торець комля
        xs = [p for t in one.tris for p, _, _ in t if abs(p[0] - f) < 1e-3]; P = np.array(sorted(xs, key=lambda q: q[1])); c = P.mean(0); a = np.arctan2(P[:, 2] - c[2], P[:, 1] - c[1]); P = P[np.argsort(a)]; [Z.add_tri(one, (c, p, q), [(-1, 0, 0)] * 3, [Z.uv('black', .5, .5)] * 3) for p, q in zip(P, np.roll(P, -1, 0))]
    for k in range(5):
        a = math.radians(90 + 72 * k); e = np.array([math.cos(a), math.sin(a), 0]); f = np.array([-e[1], e[0], 0]); P = lambda r, h=0, w=0: tuple(e * r + f * w + (0, 0, HZ + h - dz(r))); m.tris += moved(one, 0, 0, HZ, a).tris; g = np.array(P(2.3)) - P(1.4); g /= np.linalg.norm(g)
        box_ = lambda r0, r1, w, h, key: [face(m, [P(r0, -h, -w), P(r1, -h, -w), P(r1, h, -w), P(r0, h, -w)], -f, [Z.uv(key, *u) for u in ((.1, 0), (.3, 0), (.3, 1), (.1, 1))]), face(m, [P(r0, -h, w), P(r1, -h, w), P(r1, h, w), P(r0, h, w)], f, [Z.uv(key, *u) for u in ((.1, 0), (.3, 0), (.3, 1), (.1, 1))]), *[face(m, [P(r0, q * h, -w), P(r1, q * h, -w), P(r1, q * h, w), P(r0, q * h, w)], (0, 0, q), [Z.uv(key, *u) for u in ((.1, 0), (.3, 0), (.3, 1), (.1, 1))]) for q in (-1, 1)], face(m, [P(r1, -h, -w), P(r1, -h, w), P(r1, h, w), P(r1, h, -w)], e, [Z.uv(key, .2, .5)] * 4)]
        box_(.30, .64, .13, .10, 'hub'); pipe(m, [P(.52, 0, -.20), P(.52, 0, .20)], .085, 'steel', 14)                              # горизонтальний шарнір
        turn(m, [(.10, 0), (.185, .015), (.20, .06), (.195, .20), (.175, .22), (.19, .24), (.19, .34), (.17, .36), (.18, .38), (.17, .46), (.09, .47)], 'arm', P(.62), g, 24, 40)       # корпус осьового шарніра
        for q in (-1, 1): sheet(m, [P(1.02, q * .10, -.19), P(1.30, q * .10, -.15), P(1.30, q * .10, .15), P(1.02, q * .10, .19)], (0, 0, q), 'arm', .045)
        for w in (-.13, .13): pipe(m, [P(1.17, -.17, w), P(1.17, .17, w)], .035, 'steel', 10)
        turn(m, [(.05, 0), (.13, .02), (.135, .14), (.105, .36), (.09, .42)], 'main', P(1.22), g, 20, 35); pipe(m, [P(1.60), P(2.50)], .085, 'main', 16); turn(m, [(.085, 0), (.115, .01), (.115, .05), (.085, .06)], 'main', P(1.90), g, 18, 40)
        if lo: continue
        q = [P(1.10, .02, -.20), P(.72, .05, -.40), P(.42, .06, -.44)]; pipe(m, q[:2], .040, 'steel', 10); turn(m, [(.03, 0), (.075, .01), (.075, .24), (.055, .26)], 'arm', q[1], np.array(q[2]) - q[1], 16, 40); pipe(m, [P(.50, .06, -.43), P(.24, .05, -.34)], .030, 'main', 10)     # гаситель коливань
        pipe(m, [P(.80, -.02, .16), P(.80, -.03, .34), P(.62, -.05, .36)], .045, 'arm', 10, bend=.04); b = e * .62 + f * .36; pipe(m, [tuple(b + (0, 0, HZ - .07)), tuple(b + (0, 0, 5.95))], .024, 'steel', 10); pipe(m, [tuple(b * .52 + (0, 0, 5.94)), tuple(b * 1.04 + (0, 0, 5.92))], .055, 'arm', 12); turn(m, [(.04, -.05), (.07, -.04), (.07, .04), (.04, .05)], 'steel', tuple(b + (0, 0, 5.92)), (-f[0], -f[1], 0), 14, 40)   # повідок і тяга автомата перекосу
        pipe(m, [P(.45, .14, .10), P(.85, .20, .12), P(1.25, .16, .16), P(1.55, .20, .06), P(1.95, .10, .03), P(2.45, .06, 0)], .014, 'black', 6, bend=.08)
        for r in (.36, .60): pipe(m, [P(r, .10, 0), P(r, .135, 0)], .045, 'steel', 8)
    if not lo: [pipe(m, [(.30 * math.cos(q), .30 * math.sin(q), 5.6), (.34 * math.cos(q), .34 * math.sin(q), 5.9)], .028, 'steel', 8) for q in np.radians((40, 160, 280))]


def tail(m):
    FIN.mesh(m, 14, sides=(1,)); STAB.mesh(m, 12); x, y, z = TIP; c = np.array([x, y, z])
    turn(m, [(.10, -.06), (.22, -.02), (.23, .06), (.19, .22), (.135, .45), (.115, .70), (.115, 1.05), (.15, 1.08), (.15, 1.16), (.08, 1.18)], 'main', (.10, y, z - .02), (1, 0, 0), 28, 40); B = Body([(-21.72, -.12, .06, 0, .05, 2, 2), (-21.5, -.24, .10, 0, .13, 2, 2), (-21.1, -.26, .14, 0, .19, 2, 2), (-20.8, -.26, .15, 0, .20, 2, 2), (-20.5, -.20, .11, 0, .15, 2, 2), (-20.3, -.12, .04, 0, .05, 2, 2)], 'main'); q = Mesh(); B.mesh(q, np.linspace(B.y0, B.y1, 5 if Z.LOW else 15), np.linspace(0, 1, 5 if Z.LOW else 13), uvf=lambda a, t: Z.uv('main', .4, min(max(t, .1), .9))); m.tris += moved(q, 0, 0, 6.32).tris
    turn(m, [(.08, -.10), (.17, -.08), (.19, .02), (.13, .10), (.08, .12), (.075, .20), (0, .21)], 'black', c, (1, 0, 0), 24, 40)
    S = [(.12, .16, .10, 14), (.20, .24, .085, 14), (.30, .47, .07, 13), (.36, .50, .062, 12), (.6, .43, .048, 10), (.85, .35, .034, 8), (.985, .31, .024, 7), (1.0, .28, .012, 7)]; one = made(blade, 3.15, 'tblade', S if not Z.LOW else [S[i] for i in (0, 3, 5, 7)], (0, 0, 0), 0)
    for k in range(4):
        q = moved(one, roll=-math.radians(68 + 90 * k)); m.tris += moved(q, *c, math.pi / 2).tris; e = np.mean([p for t in q.tris for p, _, _ in t], 0); e = np.array([-e[1], e[0], e[2]]); e[0] = 0; e /= np.linalg.norm(e); pipe(m, [tuple(c + e * .10), tuple(c + e * .52)], .062, 'black', 12)
        if not Z.LOW: f = np.cross(e, (1, 0, 0)); pipe(m, [tuple(c + e * .40 + f * .09), tuple(c + e * .38 + f * .11 + (.15, 0, 0)), tuple(c + e * .10 + (.17, 0, 0))], .018, 'steel', 6, bend=.03); turn(m, [(.07, 0), (.09, .02), (.09, .14), (.07, .16)], 'steel', tuple(c + e * .22), e, 16, 40)
    turn(m, [(0, 0), (.04, 0), (.04, .06), (0, .09)], 'lred', (0, -21.80, 6.05), (0, -1, 0), 14, 40)
    for s in (-1, 1): pipe(m, [(s * .20, -18.45, 2.70), (0, -18.42, 2.16)], .030, 'main', 10)                                 # хвостова опора
    pipe(m, [(0, -17.80, 2.60), (0, -18.42, 2.16)], .034, 'main', 10); turn(m, [(.05, 0), (.075, .01), (.075, .045), (.05, .055)], 'steel', (0, -18.42, 2.10), (0, 0, 1), 16, 40)


def frames(m, v):
    """випуклі рамки шибок, ілюмінатори-блістери, поручні й дрібне обладнання"""
    lo = Z.LOW
    if lo: return
    for s in (-1, 1):
        for q in [NO[i] for i in ((0, 1, 2, 3, 4) if s < 0 else (0, 2, 4))] + WS: pipe(m, [tuple(front(s * max(a, .02), b, .004)) for a, b in loop(q, .05, 3, .026)], .010, 'main', 6, bend=0)
        for q in (PW, W3 if s < 0 else W4) + (() if s < 0 else (WN,)): pipe(m, [tuple(flank(a, b, s, .006)) for a, b in loop(q, .06, 3, .016)], .014, 'main', 6, bend=0)
        for a, b in (WL if s < 0 else WR):
            c, n = flank(a, b, s), flank(a, b, s, 1.) - flank(a, b, s); turn(m, [(.203, -.02), (.226, .004), (.226, .016), (.208, .022), (.198, .010)], 'main', tuple(c), n, 26, 40)
        # козирки над вікнами, водостоки
        a = np.linspace(8.62, 7.0, 7); pipe(m, [tuple(flank(y, 3.17, s, .012)) for y in a], .012, 'main', 6, bend=0); P = [flank(y, 3.24, s, .0) for y in (7.60, 6.92)]; q = P[0] - P[1]
        B = Body([(6.90, -.05, .06, 0, .05, 2.4, 2.4), (6.94, -.07, .075, 0, .11, 2.6, 2.6), (7.50, -.07, .075, 0, .11, 2.6, 2.6), (7.60, -.055, .06, 0, .085, 2.4, 2.4)], 'main'); r = Mesh(); B.mesh(r, B.S[:, 0], np.linspace(0, 1, 13), uvf=lambda y, t: Z.uv('main', .3 + y / 30, min(max(t, .1), .9))); B.cut(r, 7.60, 1, 'dark', N=9, uvf=lambda p: Z.uv('dark', .5, .5)); B.cut(r, 6.90, -1, 'main', N=9, uvf=lambda p: Z.uv('main', .5, .5)); m.tris += moved(r, *(np.mean(P, 0) * (1, 0, 1) + (s * .03, 0, .02)), roll=s * .75).tris
        for y0, y1 in ((8.95, 8.12), (7.98, 7.05)) if s < 0 else ((8.95, 8.12),): pipe(m, [tuple(flank(y, 2.455, s, .012)) for y in np.linspace(y0, y1, 4)], .013, 'main', 6, bend=0)
        # поручні на капоті
        X = .62; H = [(s * X, y, top(COWL, y, X) + .085) for y in (6.2, 5.2, 4.2, 3.2)]; pipe(m, [(s * X, 6.3, top(COWL, 6.3, X)), *H, (s * X, 3.1, top(COWL, 3.1, X))], .014, 'main', 8, bend=.04); [pipe(m, [(s * X, y, top(COWL, y, X)), (s * X, y, top(COWL, y, X) + .085)], .011, 'main', 6) for y in (5.2, 4.2)]
        X = .80; H = [(s * X, y, top(COWL, y, X) + .09) for y in (.45, -.4, -1.2, -1.9)]; pipe(m, [(s * X, .55, top(COWL, .55, X)), *H, (s * X, -2.0, top(COWL, -2.0, X))], .014, 'main', 8, bend=.04)
        for y, z in ((9.62, 1.45), (9.32, 2.12), (4.0, 1.7)): p = flank(y, z, s); d = flank(y, z, s, 1) - p; pipe(m, [tuple(p + (0, .07, 0)), tuple(p + d * .05 + (0, .07, 0)), tuple(p + d * .05 - (0, .07, 0)), tuple(p - (0, .07, 0))], .009, 'main', 6, bend=.02)
        turn(m, [(.05, 0), (.05, .02), (.035, .05), (0, .06)], 'lgrn' if s > 0 else 'lred', (s * 7.66, -1.75, 4.02), (s, 0, 0), 14, 40)
        # завіси дверей і замки стулок
        D = [(-2.93, 1.25), (-2.93, 2.35)] if s > 0 else [(2.61, 1.42), (2.61, 2.72)]; D += [(-4.47, .96), (-6.45, 2.475)]
        for y, z in D: p = flank(y, z, s); box(m, *sorted((p[0] - s * .02, p[0] + s * .045)), y - .07, y + .07, z - .035, z + .035, 'main', .012)
        # склоочисники
        P = [front(s * a, b, .022) for a, b in ((.66, 3.13), (.70, 3.0), (.76, 2.86), (.80, 2.76))]; pipe(m, [tuple(p) for p in P], .008, 'black', 6, bend=0); P = [front(s * a, b, .030) for a, b in ((.60, 3.18), (.66, 3.05), (.735, 2.92))]; pipe(m, [tuple(p) for p in P], .012, 'black', 6, bend=0)
    p = np.linspace(4.60, 1.68, 8); pipe(m, [tuple(flank(y, 3.03, -1, .022)) for y in p], .024, 'main', 8, bend=0)                                      # водостік над дверима
    turn(m, [(.42, -.07), (.425, -.035), (.395, .024), (.355, .028), (.335, .0)], 'steel' if v == 'mi6' else 'main', (0, 10.638, 2.06), (0, 1, 0), 48, 40)                      # кільце переднього скла
    pipe(m, [(0, 10.62, 2.44), (.01, 10.70, 2.42), (.04, 10.725, 2.24), (.10, 10.725, 2.02)], .009, 'black', 6, bend=.02)
    box(m, -.12, .12, 10.36, 10.60, 1.41, 1.53, 'main', .04); disc(m, (0, 10.604, 1.47), (0, 1, 0), .046, 'lamp', 16)                                       # посадкова фара
    a, b = front(-.49, 1.37), flank(9.41, 1.20, -1); n = np.array([-.35, .1, -.9]); sheet(m, [tuple(a), tuple(b), tuple(b + n * .20), tuple(a + n * .14)], np.cross(b - a, n), 'main', .015)      # щиток перед колесом
    pipe(m, [(0, 9.22, 3.0), (0, 9.52, 3.76)], .020, 'main', 8); pipe(m, [(0, 9.51, 3.74), (.42, 9.0, 3.14)], .004, 'black', 4)
    for x in (-.10, -.04, .04, .10): q = front(x, 2.60); pipe(m, [tuple(q - (0, .02, .02)), tuple(q + (0, .05, .13))], .006, 'black', 5)
    for x, y in ((-.20, 5.6), (.25, 3.6), (0, -4.4)): z = bot(y, x); pipe(m, [(x, y, z + .02), (x, y - .10, z - .28)], .010, 'main', 6)
    turn(m, [(.055, 0), (.055, .03), (.045, .07), (.02, .10), (0, .105)], 'lred', (0, -7.2, top(FUS, -7.2) - .01), (0, 0, 1), 16, 40); turn(m, [(.055, 0), (.055, .03), (.045, .07), (.02, .10), (0, .105)], 'lred', (0, 1.0, bot(1.0) + .01), (0, 0, -1), 16, 40)
    pipe(m, [(0, -4.6, top(FUS, -4.6)), (0, -4.7, top(FUS, -4.6) + .30)], .010, 'main', 6); pipe(m, [(0, -4.7, top(FUS, -4.6) + .29), (0, -20.35, 6.30)], .004, 'black', 4)


def interior(m):
    U = ((0, 0), (1, 0), (1, 1), (0, 1)); q = lambda x0, x1, y0, y1, z, k: face(m, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], (0, 0, 1), [Z.uv(k, *u) for u in U]); lo = Z.LOW
    for a in (6.9, 4.7, 2.5, .3, -1.9): w = min(hx(a, .92), hx(max(a - 2.1, -3.95), .92)) - .07; q(-w, w, max(a - 2.2, -3.95), a, .92, 'floor')
    q(-1.05, 1.05, 6.95, 8.95, 1.62, 'floor'); q(-.62, .62, 8.95, 10.05, 1.50, 'floor')
    for y, n in ((6.92, 1), (6.88, -1), (-3.95, 1)):
        for z0, z1 in ((.92, 1.6), (1.6, 2.5), (2.5, 3.3)): a, b = hx(y, z0) - .06, hx(y, z1) - .06; face(m, [(-a, y, z0), (a, y, z0), (b, y, z1), (-b, y, z1)], (0, n, 0), [Z.uv('wall', *u) for u in U])
    A = [(-.92, 8.72, 2.18), (.92, 8.72, 2.18), (.86, 8.88, 2.66), (-.86, 8.88, 2.66)]; face(m, A, (0, -.95, .31), [Z.uv('panel', *u) for u in U]); face(m, [(a, b + .05, c) for a, b, c in A], (0, .95, -.31), [Z.uv('side', *u) for u in U]); sheet(m, [(-.92, 8.62, 2.69), (.92, 8.62, 2.69), (.78, 9.02, 2.67), (-.78, 9.02, 2.67)], (0, 0, 1), 'dark', .02); box(m, -.17, .17, 8.0, 8.75, 1.62, 2.10, 'side', .03)
    for x, y, z in ((-.58, 8.02, 1.62), (.58, 8.02, 1.62), (0, 9.42, 1.50)):
        box(m, x - .25, x + .25, y - .22, y + .26, z + .32, z + .44, 'seat', .04); r = Mesh(); box(r, -.25, .25, -.06, .06, 0, .66, 'seat', .045); m.tris += moved(r, x, y - .24, z + .40, pitch=.15).tris; box(m, x - .20, x + .20, y - .20, y + .20, z, z + .32, 'black', .02)
        if y < 9 and not lo: pipe(m, [(x, y + .42, z), (x, y + .48, z + .40), (x, y + .30, z + .66)], .020, 'black', 8, bend=.08); pipe(m, [(x - .14, y + .30, z + .72), (x - .10, y + .30, z + .60), (x + .10, y + .30, z + .60), (x + .14, y + .30, z + .72)], .016, 'black', 8, bend=.04)
    box(m, -.40, .40, 9.95, 10.12, 1.50, 1.80, 'side', .03); box(m, .30, .56, 9.3, 9.9, 1.50, 2.0, 'side', .03)
    for s in (-1, 1): box(m, *sorted((s * .82, s * 1.24)), -2.4, 6.4, 1.36, 1.42, 'seat', .02); [pipe(m, [(s * .84, y, .92), (s * .84, y, 1.37)], .016, 'steel', 6) for y in ((-2.3, 0, 2, 4, 6.3) if not lo else ())]


def build(v):
    lo = Z.LOW; m, g = Mesh(), Mesh(); D = {round(float(q), 4) for q in FUS.S[:, 0]}; ys = sorted(D | {round(float(q), 4) for q in np.linspace(YS, 8.2, 23)} | {8.3, 8.5, 8.7, 8.86, 9.04, 9.5, 9.85, 10.0, 10.2, 10.3, 10.5, 10.55, 10.62, 10.66, 10.685}); ys = [y for y in ys if y >= YS]
    LO = [YS, -2, 0, 2.5, 5, 7.2, 8.4, 8.78, 8.95, 9.12, 9.35, 10.1, 10.4, 10.6, 10.675, 10.7]; ys = LO if lo else ys; ts = np.linspace(0, 1, 13 if lo else 45); Yl = 10.1
    for s, k, B in ((1, 'fusR', FR), (-1, 'fusL', FL_)):
        B.mesh(m, [y for y in ys if y <= Yl], ts, k, sides=(s,)); h = lambda y, t, s=s: (lambda p: Z.uv('lob', .5 + s * p[0] / 1.8, (p[2] - 1.18) / 1.68))(FUS.pos(np.array(float(y)), np.array(float(t)))); FUS.mesh(m, [y for y in ys if y >= Yl], ts, 'lob', sides=(s,), uvf=h)
    FUS.cut(m, 10.70, 1, 'lob', N=9, uvf=lambda p: Z.uv('lob', .5 + p[0] / 1.8, (p[2] - 1.18) / 1.68))
    yr = sorted({q for q in D if q <= YS} | ({round(float(q), 4) for q in np.linspace(-19.2, YS, 26)} if not lo else set())); yr = [-19.45, -18.2, -15, -11, -10.24, -9.8, -8.5, -6.5, YS] if lo else yr; RE.mesh(m, yr, ts, 'rear'); FUS.cut(m, -19.45, -1, 'rear', N=9, uvf=lambda p: Z.uv('rear', .001, .5))
    yi = sorted({IN0, IN1} | {y for y in ys if IN0 < y < IN1}); [FUS.mesh(m, yi, ts[::1 if lo else 2], inset=.05, flip=True, sides=(s,), uvf=lambda y, t, k=k: Z.uv(k, (y - IN0) / (IN1 - IN0), t)) for s, k in ((1, 'inR'), (-1, 'inL'))]
    f = lambda y, t: Z.uv('glass', .5, min(max(float(t), .05), .95)); Q, T = [y for y in ys if y > 7.0], [t for t in ts if t > .24]
    FUS.mesh(g, Q, T, inset=.014, uvf=f); FUS.mesh(g, Q, T, inset=.016, flip=True, uvf=f); FUS.cut(g, 10.70, 1, 'glass', N=9, uvf=lambda p: Z.uv('glass', .5, .5))
    for s in (-1, 1):
        for a, b in (WL if s < 0 else WR):
            c, n = flank(a, b, s), flank(a, b, s, 1.) - flank(a, b, s); dome = [(.206, -.004), (.19, .022), (.15, .046), (.08, .062), (0, .067)] if not lo else [(.206, 0), (0, .03)]; turn(g, dome, 'blis', tuple(c), n, 22, 60)
        exhaust(m, s, v); gear(m, s)
    shell(m, COWL, 'cowl', 26, 33, t0=.12); intakes(m, v); WING.mesh(m, 16); tail(m); nosegear(m); rotor(m); interior(m); frames(m, v); box(m, -.28, .28, 2.15, 2.90, .34, .62, 'black', .05); return stand([m, g], 3)


def export(v, lods):
    def get(i):
        k = v, Z.LOW
        if k not in CACHE: CACHE[k] = build(v)
        return CACHE[k][i].tris
    K.name = 'mi6' if v == 'mi6' else 'mi6_' + v; K.export('aircraft/' + K.name, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


LODS = ((False, 0, 350), (True, 350, 6000))
if __name__ == '__main__':
    for v in sys.argv[2:] or ('mi6', 'stored'): tex(v); export(v, LODS)
