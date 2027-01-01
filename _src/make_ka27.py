"""Корабельні вертольоти Камова ВМС України на стоянці: aircraft/ka27_pl (протичовновий, бірюзовий), ka27_ps (рятувальний, біло-синій з помаранчевим днищем) і ka29 (десантний, сірий камуфляж).

Розміри: гвинти 15,90 м, висота 5,40 м, колії 3,50 і 1,40 м, база 3,00 м, пілони 5,65 м - довідник Janes (Ka-29/31). Решту знято з фото Wikimedia Commons спільною прив'язкою камер (похибка 1-6 пікселів):
бік - «Kamov Ka-29 '62 yellow'» і «'16 yellow'» (Alan Wilson), «Admiral Tributs - KA-27 Side View» (Rhk111), «Ukrainian Kamov Ka-27 Helix at Kulbakino Air Base»; ніс, кабіна, фарба, прапори - «Kamov Ka-27 helicopter Ukrainian Navy-1/2», «Ukrainian Ka-27PS on USS Taylor»,
«Kamov Ka-27 Ukraine - Navy AN2087297», «Kamov Ka-27PL Helix A Ukraine - Navy JP7212140»; фарба Ка-29 - фото українського борту в статті militarnyi.com/uk/articles/ka-29.
Припущення: перерізи між виміряними шпангоутами, кабіна за склом, кут лопатей, малюнок камуфляжу на лівому борту Ка-29, бак лише на правому борту Ка-27ПС. Бортових номерів, написів і знаків СРСР немає; прапор ВМС і кокарди - як на фото.
Осі: x праворуч, y ніс, z вгору; вісь гвинтів у нулі, земля z = 0. Запуск: python make_ka27.py [тека виводу] [pl ps 29]"""
import math
import sys

import cv2
import numpy as np

import make_skp11 as Z
from airframe import Body, Skin, Wing, blade, soft, stand
from asset_kit import Kit, Mesh, face, made, moved, sheet, turn
from make_aeroclub import beads, common, tyre
from make_il38 import aa, ensign, window
from make_mi14 import panel, pedestal
from make_mi2 import sdf
from make_stand_equipment import box, pipe

REG = {'fusR': (0, 0, 4096, 1150), 'fusL': (0, 1150, 4096, 1150), 'cowl': (0, 2300, 2300, 740), 'nac': (2300, 2300, 500, 420), 'rdm': (2800, 2300, 700, 200), 'lob': (2800, 2500, 700, 220), 'finO': (3500, 2300, 596, 620), 'finI': (3500, 2920, 596, 620), 'stt': (2300, 2720, 700, 420), 'stb': (2300, 3140, 700, 420),
       'inR': (0, 3040, 1100, 330), 'inL': (1100, 3040, 1100, 330), 'blisR': (0, 3370, 420, 330), 'blisL': (420, 3370, 420, 330), 'flo': (840, 3370, 600, 300), 'tank': (1440, 3370, 600, 300), 'panel': (2040, 3370, 220, 200), 'ped': (2040, 3570, 110, 170), 'wheel': (3000, 2720, 260, 260), 'wheeln': (3260, 2720, 240, 240),
       'plug': (3000, 2980, 160, 160), 'grille': (3160, 2980, 200, 140), 'lamp': (3360, 2980, 100, 100), 'wall': (3000, 3140, 256, 200), 'floor': (3256, 3140, 200, 200), 'seat': (3000, 3340, 200, 160), 'side': (3200, 3340, 160, 100), 'hub': (3200, 3440, 200, 120), 'slat': (3000, 3560, 500, 60), 'stub': (0, 3700, 800, 140),
       'inner': (800, 3700, 64, 64), 'rubber': (864, 3700, 64, 64), 'glass': (928, 3700, 64, 64), 'dark': (992, 3700, 64, 64), 'lred': (1056, 3700, 64, 64), 'lgrn': (1120, 3700, 64, 64), 'dome': (1184, 3700, 64, 64), 'blade': (0, 3840, 2300, 90),
       'steel': (2300, 3640, 1700, 40), 'black': (2300, 3680, 1700, 40), 'main': (2300, 3720, 1700, 40), 'low': (2300, 3760, 1700, 40), 'alu': (2300, 3800, 1700, 40), 'gear': (2300, 3840, 1700, 40)}
K = Kit('ka27_pl', REG, 4096, 4096, ('steel', 'black', 'main', 'low', 'alu', 'gear'), 27)
YN, LX, LZ = 4.30, .82, (1.0, 2.04)                                                       # плаский лоб кабіни: своя проєкція спереду (шпангоут, півширина, висоти)


class Hull(Body):
    """фюзеляж разом із балкою; на носі нормалі усереднено вздовж корпусу, щоб обшивка була гладка"""
    def nrm(self, y, t):
        y, t = np.broadcast_arrays(np.asarray(y, float), np.asarray(t, float)); n = super().nrm(y, t)
        if np.any(y > 3.3): k = np.clip((y - 3.3) / .3, 0, 1) * .05 * np.clip((self.y1 - y) / .25, .05, 1); n = sum(super(Hull, self).nrm(np.clip(y + k * d, self.y0, self.y1), t) * w for d, w in ((-2, .5), (-1, .85), (0, 1), (1, .85), (2, .5)))
        if np.any(y > 4.4): P = self.pos(y, t); r = np.hypot(P[..., 0] / .42, (P[..., 2] - self.S[-1, 3]) / .16); k = (np.clip(1 - r, 0, 1) * (y > 4.4))[..., None]; k = k * k * (3 - 2 * k); n = n * (1 - k) + np.array([0, 1., 0]) * k
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


REAR = [(-6.52, 1.73, 2.16, 1.95, .175, 2, 2), (-6.0, 1.58, 2.19, 1.92, .235, 2, 2), (-5.2, 1.39, 2.235, 1.86, .34, 2.2, 2.2), (-4.5, 1.21, 2.28, 1.78, .455, 2.5, 2.4), (-3.9, 1.07, 2.32, 1.72, .565, 3, 2.7), (-3.6, .95, 2.34, 1.65, .625, 3.3, 2.9), (-3.3, .70, 2.355, 1.58, .685, 3.6, 3.1), (-3.0, .50, 2.37, 1.5, .74, 4, 3.3),
        (-2.7, .385, 2.38, 1.45, .79, 4.3, 3.5), (-2.4, .345, 2.39, 1.4, .83, 4.6, 3.6), (-1.6, .35, 2.40, 1.38, .89, 5, 3.8), (-.5, .365, 2.40, 1.38, .905, 5, 3.8), (.8, .38, 2.41, 1.38, .905, 5, 3.8)]
H27 = Hull(REAR + [(1.6, .395, 2.44, 1.42, .91, 4.6, 3.6), (2.2, .42, 2.60, 1.5, .915, 3.4, 3.3), (2.6, .45, 2.74, 1.56, .92, 2.8, 3.1), (2.9, .48, 2.785, 1.6, .925, 2.6, 3.0), (3.2, .52, 2.765, 1.62, .925, 2.5, 2.9), (3.45, .565, 2.70, 1.63, .92, 2.45, 2.8), (3.65, .62, 2.60, 1.64, .91, 2.4, 2.7), (3.85, .69, 2.47, 1.65, .885, 2.4, 2.6),
                   (4.05, .80, 2.30, 1.65, .845, 2.4, 2.5), (4.2, .92, 2.13, 1.64, .79, 2.4, 2.5), (4.3, 1.03, 2.00, 1.63, .73, 2.4, 2.5), (4.38, 1.15, 1.89, 1.62, .65, 2.4, 2.5), (4.43, 1.26, 1.81, 1.61, .55, 2.4, 2.4), (4.465, 1.37, 1.735, 1.60, .42, 2.3, 2.3), (4.485, 1.47, 1.67, 1.59, .26, 2.1, 2.1), (4.495, 1.56, 1.61, 1.585, .08, 2, 2), (4.497, 1.584, 1.586, 1.585, .001, 2, 2)], 'fusR')
H29 = Hull(REAR + [(1.05, .385, 2.43, 1.4, .93, 5, 3.6), (1.3, .39, 2.46, 1.42, .99, 4.8, 3.4), (1.65, .40, 2.54, 1.44, 1.08, 4.4, 3.0), (2.0, .42, 2.62, 1.45, 1.11, 4.1, 2.8), (2.6, .48, 2.765, 1.48, 1.105, 3.7, 2.7), (3.0, .535, 2.76, 1.5, 1.07, 3.6, 2.7), (3.3, .60, 2.735, 1.5, 1.035, 3.6, 2.7), (3.5, .65, 2.68, 1.5, 1.0, 3.6, 2.7),
                   (3.65, .69, 2.58, 1.5, .98, 3.6, 2.7), (3.75, .735, 2.45, 1.49, .955, 3.6, 2.7), (3.9, .80, 2.245, 1.48, .93, 3.6, 2.7), (4.1, .92, 1.965, 1.46, .88, 3.5, 2.7), (4.22, 1.0, 1.80, 1.45, .84, 3.4, 2.7), (4.30, 1.055, 1.745, 1.44, .80, 3.2, 2.7), (4.36, 1.10, 1.72, 1.43, .77, 3, 2.7), (4.44, 1.16, 1.67, 1.42, .69, 2.8, 2.7), (4.50, 1.22, 1.61, 1.42, .62, 2.8, 2.6), (4.53, 1.28, 1.555, 1.42, .50, 2.6, 2.4), (4.545, 1.34, 1.49, 1.42, .32, 2.3, 2.2), (4.552, 1.419, 1.421, 1.42, .001, 2, 2)], 'fusR')
HULL = {'pl': H27, 'ps': H27, '29': H29}
COWL = Body([(2.30, 2.2, 3.29, 2.75, .875, 2.6, 6), (2.1, 2.2, 3.35, 2.75, .90, 2.5, 6), (1.4, 2.2, 3.41, 2.75, .93, 2.4, 6), (.5, 2.2, 3.39, 2.75, .935, 2.4, 6), (-.5, 2.2, 3.31, 2.72, .93, 2.4, 6), (-1.2, 2.2, 3.22, 2.70, .915, 2.4, 6), (-1.9, 2.2, 3.11, 2.66, .86, 2.3, 6), (-2.4, 2.2, 3.02, 2.62, .765, 2.2, 6), (-2.9, 2.2, 2.90, 2.56, .62, 2.1, 5),
             (-3.2, 2.2, 2.79, 2.50, .485, 2, 5), (-3.4, 2.2, 2.66, 2.44, .36, 2, 4), (-3.55, 2.2, 2.52, 2.38, .22, 2, 3), (-3.63, 2.2, 2.41, 2.32, .09, 2, 2), (-3.65, 2.2, 2.34, 2.28, .02, 2, 2)], 'cowl')
NZ, NX, NY = 2.975, .50, 2.52                                                               # вісь повітрозабірників і зріз гондоли
NAC = Body([(NY, NZ - .345, NZ + .345, NZ, .345, 2, 2), (2.3, NZ - .36, NZ + .365, NZ, .362, 2, 2), (1.9, NZ - .38, NZ + .385, NZ, .385, 2, 2), (1.5, NZ - .37, NZ + .37, NZ, .36, 2, 2), (1.1, NZ - .32, NZ + .30, NZ, .29, 2, 2)], 'nac')


class Round(Body):
    """обтічник локатора: на тупому лобі нормалі сходяться вперед без зірки затінення"""
    def nrm(self, y, t):
        n, P = super().nrm(y, t), self.pos(y, t); r = np.hypot(P[..., 0] / .62, (P[..., 2] - .63) / .40); k = (np.clip(1.15 - r, 0, 1) * (P[..., 1] > 4.2))[..., None]; k = k * k * (3 - 2 * k); n = n * (1 - k) + np.array([0, 1., 0]) * k; return n / np.linalg.norm(n, axis=-1, keepdims=True)


RDM = Round([(4.3125, .629, .631, .63, .001, 2, 2), (4.312, .60, .66, .63, .02, 2, 2), (4.308, .50, .78, .63, .20, 2.4, 2.4), (4.295, .42, .88, .63, .35, 2.8, 2.8), (4.265, .345, .96, .63, .47, 3.2, 3.2), (4.20, .285, 1.02, .64, .57, 3.4, 3.4), (4.08, .25, 1.04, .65, .635, 3.6, 3.4), (3.9, .235, 1.04, .65, .665, 3.6, 3.2), (3.6, .235, 1.0, .64, .67, 3.4, 3), (3.3, .26, .95, .62, .65, 3, 2.6), (3.05, .31, .85, .60, .59, 2.6, 2.3), (2.85, .38, .75, .58, .49, 2.3, 2), (2.7, .46, .66, .56, .36, 2, 2), (2.62, .52, .60, .56, .15, 2, 2)], 'rdm')
FZ0 = .90
FIN = Wing([(z - FZ0, (0, a, z), a - b, t / (a - b), 0) for z, a, b, t in ((.90, -5.46, -5.62, .02), (.985, -5.30, -6.09, .06), (1.10, -5.24, -6.60, .10), (1.16, -5.225, -6.79, .115), (1.30, -5.21, -6.86, .13), (1.9, -5.255, -6.87, .14), (2.3, -5.30, -6.82, .13), (2.5, -5.33, -6.77, .12), (2.61, -5.36, -6.73, .105), (2.72, -5.41, -6.38, .085), (2.80, -5.48, -6.08, .06), (2.86, -5.62, -5.78, .02))], 'finO', 'finI', (1, 0, 0), 0, 0, .3)
SLAT = Wing([(0, (0, -5.02, 1.16), .17, .16, 0), (1.36, (0, -5.11, 2.52), .17, .16, 0)], 'slat', 'slat', (1, 0, 0), .06, 0, .3)
finx = lambda y: 1.36 + .28 * (-5.24 - y)
STAB = Wing([(0, (0, -5.42, 2.03), 1.08, .11, 0), (.3, (.3, -5.42, 2.03), 1.08, .11, 0), (1.50, (1.50, -5.46, 2.03), 1.0, .11, 0)], 'stt', 'stb', (0, 0, 1), 0, 0, .3)
HU, HL, R = 5.20, 3.74, 7.95                                                               # площини гвинтів і радіус
ROT = {HU: (1, (95, 215, 335), .52), HL: (-1, (30, 150, 270), .30)}
BW = [(3.42, 1.79), (2.70, 1.72), (2.42, 1.86), (2.42, 2.29), (2.62, 2.42), (3.12, 2.43)]; BF = [(3.52, 1.65), (2.32, 1.65), (2.32, 2.50), (3.17, 2.50)]                                               # випукле вікно дверей кабіни: шибка й рама
W27 = {'R': [(1.31, 1.65, 1.93, 2.24), (-1.47, -1.13, 1.88, 2.17)], 'L': [(-.20, .12, 1.92, 2.20), (-1.85, -1.55, 1.90, 2.18)]}; W29 = {'R': [(1.50, 1.92, 1.86, 2.23), (-2.24, -1.86, 1.78, 2.15)], 'L': [(1.23, 1.61, 1.87, 2.24), (-2.42, -2.03, 1.78, 2.15)]}
PAL = {'pl': dict(base=(66, 120, 146), low=(66, 120, 146), gear=(70, 120, 146), rdm=(176, 188, 192), rim=(66, 112, 124), tip=(178, 52, 62), hub=(74, 82, 86)),
       'ps': dict(base=(214, 217, 214), low=(60, 104, 124), gear=(64, 118, 152), rdm=(76, 130, 158), rim=(58, 98, 118), tip=(178, 52, 62), hub=(66, 72, 75)),
       '29': dict(base=(168, 176, 179), low=(168, 176, 179), gear=(134, 144, 149), rdm=(34, 35, 36), rim=(120, 128, 132), tip=(206, 164, 60), hub=(84, 95, 101))}
BLUE, FRONT, RED, MID = (58, 102, 122), (64, 120, 152), (212, 76, 38), (104, 115, 123)
_n = lambda *q: np.array(q) / np.linalg.norm(q); EN, EC = _n(.99, -.10, .05), np.array([1.07, .36, 2.975])                                                                     # вихлоп: нормаль і центр зрізу
CACHE = {}


# ================================================================ текстура
def rmax(D, r):
    """перетин півплощин із заокругленими кутами: D - відстані (усередині від'ємні)"""
    E = np.stack(np.broadcast_arrays(*D)) + r; return np.linalg.norm(np.maximum(E, 0), axis=0) + np.minimum(E.max(0), 0) - r


def rect(a, b, c, d, Y, Q, r=.05): return sdf([(a, c), (b, c), (b, d), (a, d)], Y, Q, r)


def panes(v, Y, ax, z, side):
    """скління кабіни (усередині від'ємна)"""
    f = Y > 3.0
    if v != '29':
        arch = 3.71 - .33 * (z - 1.78) + .36 * (1 - np.clip(ax / .9, 0, 1) ** 2) * np.clip((z - 1.95) / .6, 0, 1)
        w = rmax([.055 - ax, 1.80 - .06 * ax - z, (arch - Y) * .86], .09); small = v == 'pl' and side == 'R'
        c = rmax([(.78 if small else .75) - ax, z - 1.675 + .03 * ax, (1.34 if small else 1.06) - z, 3.66 + .22 * (1.66 - z) - Y, ((3.96 - Y) - (z - 1.06)) * .7 - .10], .06); return [np.where(f, w, 1), np.where(f, c, 1)]
    top, sill = 2.505, 1.815; k = (z - sill) / (top - sill)
    return [np.where(f if i < 3 else ax > .5, rmax(q, .045), 1) for i, q in enumerate(([ax - .265 + .02 * k, sill - z, z - top], [.325 - .02 * k - ax, ax - .80 + .13 * k, sill - z, z - top + .03, 3.55 - Y], [.865 - .13 * k - ax, sill - z, z - top + .08, 3.42 - .30 * (z - 1.77) - Y], [2.53 - Y, Y - 3.32 + .34 * (z - 1.77), 1.77 - z, z - 2.375]))]


def paint(S, v, Y, ax, z, part):
    """ліврея в метрах літака"""
    if v == 'ps':
        if part == 'cowl': S.area(np.ones(z.shape), BLUE); S.area(soft(.60 - ax) * soft(Y - .55) * soft(2.02 - Y) * (z > 3.0), RED)
        elif part == 'fus':
            e = np.interp(Y, [-3.5, -.6, 2.2], [.99, 1.18, 1.23]); S.area(aa(e - z) * soft(Y + 3.62), BLUE); S.area(aa(Y - 2.16), FRONT); S.area(aa(np.interp(Y, [-3.62, -3.2, -2.7, -2.2, 1.9], [1.1, .82, .53, .42, .41]) - z) * soft(2.0 - Y), RED)
    if v == '29':
        q = np.sin(1.95 * Y + 1.1 * np.sin(1.9 * z + .6) + .5) * .8 + .5 * np.sin(2.9 * Y - 1.9 * z + 1.4) + .3 * np.sin(3.3 * z + .8 * Y) + (.35 if part == 'cowl' else 0) + np.clip(1.0 - z, 0, .5) * .7; S.area(np.clip(.5 + (q - .20) * 3.6, 0, 1), MID)


def roundel(S, u, w, r, c=(42, 118, 170)): d = np.hypot(u, w); S.area(aa(r - d), (228, 178, 38)); S.area(aa(r * .53 - d), c)


def seams(S, Y, L, frames, ok=True, step=.036):
    for q in frames: S.line(Y - q, .004, .30, 1.2, ok); S.rivets(Y - q + .02, L, step, .0045, .17, ok); S.rivets(Y - q - .02, L, step, .0045, .17, ok)


def tex(v):
    p = PAL[v]; ka29 = v == '29'; B = HULL[v]; K.name = 'ka29' if ka29 else 'ka27_' + v; K.nml = K.name; K.alpha[:] = 255; K.rel[:] = 0; base = p['base']; common(K)
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((96, 108, 116), (62, 72, 80), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 84; K.cut(K.gloss, 'glass')[:] = 238
    K.fill('inner', (96, 108, 112), 40); K.fill('wall', (104, 118, 122), 40); K.fill('floor', (74, 80, 84), 50, 0, .04, .05); K.fill('lgrn', (24, 120, 60), 200); K.fill('plug', (170, 28, 26), 50, 0, .04, .05); K.fill('seat', (104, 88, 72), 30, 0, .03, .04); K.fill('side', (92, 104, 110), 60); K.fill('dome', (226, 120, 44) if not ka29 else (222, 214, 190), 230)
    for k, c, r, q in (('steel', (112, 116, 117), 1.8, 110), ('black', (23, 24, 25), 3.4, 0), ('main', base, 2.4, 0), ('low', p['low'], 2.4, 0), ('alu', (172, 176, 178), 2.2, 140), ('gear', p['gear'], 3.4, 0)): K.paint(k, c, r, .06, 110, q)
    for k in ('fusR', 'fusL', 'cowl', 'nac', 'finO', 'finI', 'stt', 'stb', 'blisR', 'blisL', 'flo', 'tank', 'slat', 'stub'): K.fill(k, base, 120, 0, .010, .026)
    K.fill('rdm', p['rdm'], 90, 0, .010, .03); K.fill('hub', p['hub'], 110, 60, .03, .06)
    Y, T, P, L = B.grid(K); ax, z = P[..., 0], P[..., 2]
    for k in ('fusR', 'fusL'):
        S = Skin(K, k); s = k[-1]; G = panes(v, Y, ax, z, s); W = [np.where(ax > .5, rect(*q, Y, z, .045), 1) for q in (W29 if ka29 else W27)[s]]; paint(S, v, Y, ax, z, 'fus')
        bh = np.where((ax > .5) & (not ka29), sdf([(a + (.05 if a > 2.8 else -.05) * -1, b + (.05 if b < 2 else -.05)) for a, b in BF], Y, z, .05), 1); gl = np.minimum.reduce(G + W + [bh]); ok = gl > .045; nr = Y > 3.55
        seams(S, Y, L, (-6.2, -5.75, -5.2, -4.55, -3.92, -3.35, -2.75, -2.52, -1.02, -.45, .12, .72, 1.22, 1.95, 2.2), ok); seams(S, Y, L, (3.60,), ok & (z < 1.7))
        for q, a, b in ((1.24, -3.4, 3.6), (.80, -3.0, 3.6), (1.78, -5.4, 2.1), (2.10, -3.8, 2.1)): e = ok & (Y > a) & (Y < b) & (ax > .2); S.line(z - q, .004, .24, 1, e); S.rivets(z - q - .018, Y, .038, .0045, .15, e); S.rivets(z - q + .018, Y, .038, .0045, .15, e)
        for q in np.arange(-6.4, 3.4, .21): S.rivets(Y - q, L, .055, .004, .08, ok)
        S.line(L - .30, .004, .25, 1, (Y > -2.6) & (Y < 3)); S.line(L - .62, .004, .25, 1, (Y > -2.6) & (Y < 3))
        for d in G: S.rivets(d - .045, Y + z + ax, .045, .0045, .24); window(S, d, .022, p['rim'])
        for d in W: window(S, d, .022, (58, 62, 64)); S.rivets(d - .04, Y + z, .05, .0045, .2)
        S.al[:] = np.minimum(S.al, aa(bh) * 255); hs = [(-3.15, 1.12, .11, .10), (-2.62, 1.05, .07, .07), (-3.55, 1.55, .06, .05), (2.45, 1.02, .16, .15), (.95, 1.55, .08, .11)]
        if not ka29:
            S.line(np.where(ax > .4, rect(2.13, 3.44, 1.25, 2.52, Y, z, .04), 1), .007, .55, 2.2)                                                                                 # зсувні двері кабіни
            d = rect(-2.28, -1.62, 1.32, 2.20, Y, z, .14) if s == 'R' else rect(-2.36, -1.08, 1.07, 2.27, Y, z, .10); S.line(d, .008, .65, 2.4); S.rivets(d - .03, Y + z, .04, .0045, .2)
            S.line(np.where(ax > .4, sdf([(2.78, 1.20), (3.42, 1.16), (3.72, .92), (2.78, .78)], Y, z, .03), 1), .006, .5, 1.8); f = np.where(Y > 4.0, rmax([ax - .47, 1.03 - z, z - 1.635, (ax - .47) * .7 + (1.17 - z) * .7], .04), 1); S.line(f, .008, .6, 2); S.rivets(f - .03, ax + z, .04, .0045, .22)     # носовий люк
            if v == 'pl':
                S.area(aa(.009 - np.abs(f)), (214, 178, 44)); S.area(aa(.011 - np.abs(np.where(ax > .4, sdf([(2.78, 1.20), (3.42, 1.16), (3.72, .92), (2.78, .78)], Y, z, .03), 1))), (206, 172, 48)); ensign(S, (1.13 - Y) if s == 'R' else (2.12 - Y), z - 1.62 - (0 if s == 'R' else .02), .70, .40, ax > .4)
                S.area(aa(-np.where(ax > .5, rect(-.40, -.33, 1.42, 1.72, Y, z, .034), 1)), (190, 160, 110))
            d = np.where(ax > .4, rect(2.30, 2.60, .84, 1.17, Y, z, .02), 1); S.line(d, .005, .5, 1.8); S.area(aa(.012 - np.abs((Y - 2.45 + .1) % .05 - .025)) * (d < -.05) * .8, (30, 34, 36))
        else:
            d = rect(-2.40, -1.70, 1.26, 2.26, Y, z, .14) if s == 'R' else rect(-2.86, -1.60, .84, 2.25, Y, z, .12); S.line(d, .009, .65, 2.6); S.rivets(d - .03, Y + z, .04, .0045, .2)
            for q in (rect(2.42, 3.62, 1.52, 2.46, Y, z, .04), rect(1.36 - (s == 'L') * .28, 2.10 - (s == 'L') * .20, 1.42, 2.34, Y, z, .05), rect(1.36, 2.30, .78, 1.40, Y, z, .03), rect(3.20, 3.42, 1.16, 1.42, Y, z, .02)): d = np.where(ax > .4, q, 1); S.line(d, .007, .55, 2.2); S.rivets(d - .03, Y + z, .045, .0045, .18)
            n = np.where(Y > 3.9, rmax([ax - .83, 1.185 - z, z - 1.70], .10), 1); S.area(aa(-n), (32, 33, 34), 90); S.line(n, .006, .4, 1.6); S.line(np.where(n < 0, ax - .10, 1), .010, .35, 2); S.area(aa(-np.where(ax > .5, rect(2.14, 2.22, 1.50, 1.78, Y, z, .035), 1)), (150, 152, 140))
            d = np.where(ax > .4, rect(2.40, 2.60, 1.17, 1.32, Y, z, .01), 1); S.area(aa(.012 - np.abs((Y + .02) % .05 - .025)) * (d < 0), (30, 34, 36))
        for a, b, c, e in hs: d = np.where(ax > .35, rect(a - c, a + c, b - e, b + e, Y, z, .02), 1); S.line(d, .005, .5, 1.8)
        d = np.where(ax > .2, rect(-3.86, -3.60, 1.20, 1.235, Y, z, .012), 1); S.area(aa(-d), (30, 32, 33))
        tip = np.interp(Y, [4.0, 4.35], [1, 0]); S.dirt(np.clip(K.n(k, 46, 16) * .05 + np.interp(z, [.4, 1.0], [.12, 0]) - .05, 0, .22) * tip); S.dirt(np.clip(K.n(k, 6, 60) * .05 + np.interp(z, [1.9, 2.4], [0, .09]) - .06, 0, .2) * tip); S.dirt(np.clip(K.n(k, 3, 90) * .07 - .10, 0, .14) * (z < 1.7) * tip); S.dirt(np.clip(.35 - np.abs(z - 2.15) * .9, 0, .16) * np.interp(Y, [-5.6, -3.5, -.8, -.4], [0, .6, 1, 0]), (44, 42, 42))
    S = Skin(K, 'lob'); _, _, w, h = K.reg['lob']; xx, z = np.meshgrid((np.arange(w) + .5) / w * 2 * LX - LX, LZ[1] - (np.arange(h) + .5) / h * (LZ[1] - LZ[0])); K.fill('lob', base, 120, 0, .010, .026); S = Skin(K, 'lob'); ax = np.abs(xx); Y = np.full(z.shape, 4.4); paint(S, v, Y, ax, z, 'fus'); GG = [panes(v, Y, ax, z, q) for q in 'RL']; G = [np.where(xx > 0, a, b) for a, b in zip(*GG)]
    for d in G: S.rivets(d - .045, z + ax, .045, .0045, .24); window(S, d, .022, p['rim'])
    if ka29: n = rmax([ax - .83, 1.185 - z, z - 1.70], .10); S.area(aa(-n), (32, 33, 34), 90); S.line(n, .006, .4, 1.6)
    else:
        f = rmax([ax - .47, 1.03 - z, z - 1.635, (ax - .47) * .7 + (1.17 - z) * .7], .04); S.line(f, .008, .6, 2); S.rivets(f - .03, ax + z, .04, .0045, .22); S.area(aa(.009 - np.abs(f)), (214, 178, 44)) if v == 'pl' else None
        d = rect(-.036, .036, 1.33, 1.54, xx, z, .034); S.area(aa(-d), (196, 142, 50) if v == 'pl' else (150, 104, 74)); S.line(d, .005, .4, 1.4); S.rivets(d + .010, xx + z, .035, .004, .3); S.line(rect(.10, .36, 1.12, 1.50, xx, z, .05), .004, .35, 1.4); S.line(rect(-.60, -.50, 1.36, 1.60, xx, z, .05), .004, .3, 1.2)
    a0, a1 = -2.9, 4.3
    for k, q in (('inR', 'fusR'), ('inL', 'fusL')):
        a = K.cut(K.alpha, q); n = a.shape[1]; c = [int((e - B.y0) / (B.y1 - B.y0) * n) for e in (a0, a1)]; _, _, w, h = K.reg[k]; K.fill(k, (104, 118, 124), 40, 0, .02, .03); K.cut(K.alpha, k)[:] = np.where(cv2.resize(a[:, c[0]:c[1]].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) < 128, 0, 255)
        S = Skin(K, k); uu = np.arange(w)[None] / w * 7.2 * np.ones((h, 1)); vv = np.arange(h)[:, None] / h * 3.6 * np.ones((1, w)); [S.line(uu - e, .014, .25, 1.5) for e in np.arange(.3, 7.2, .46)]; [S.line(vv - e, .014, .2, 1.2) for e in (.8, 1.6, 2.5)]
    # капот двигунів
    S = Skin(K, 'cowl'); Y, T, P, L = COWL.grid(K); ax, z = P[..., 0], P[..., 2]; paint(S, v, Y, ax, z, 'cowl'); q = P - EC; q = np.linalg.norm(q - EN * (q @ EN)[..., None], axis=-1) - .285; S.al[:] = np.minimum(S.al, np.where(ax > .4, aa(q), 1) * 255)
    hot = np.where(ax > .4, rmax([-.86 - Y, Y - .42, 2.545 - z, z - 3.14], .06), 1); S.area(aa(-hot), (27, 28, 30), 40); out = (hot > .03) & (q > .02)
    seams(S, Y, L, (1.55, .78, -.92, -1.45, -2.22, -2.86), out)
    for q, a, b in ((2.42, -3.4, 2.2), (3.18, -.9, 1.5)): e = (Y > a) & (Y < b) & (ax > .1) & out; S.line(z - q, .005, .4, 1.6, e); S.rivets(z - q - .02, Y, .036, .0045, .17, e)
    S.line(ax - .20, .004, .3, 1.2, Y < 2.2); S.rivets(ax - .22, Y, .036, .0045, .16)
    d = np.where(ax > .1, np.hypot(Y + 2.45, z - 2.72) - .115, 1); S.area(aa(-d), (18, 19, 20), 20); S.line(d, .008, .5, 2)
    for a, b in ((-2.12, -1.93), (-1.84, -1.66)): d = np.where(ax > .3, rect(a, b, 2.52, 2.85, Y, z, .02), 1); S.area(aa(-d) * (.6 + .4 * (np.sin(Y * 220) * np.sin(z * 220) > -.2)), (28, 31, 33)); S.line(d, .006, .4, 1.5)
    for a, b, c, e in ((-1.34, -.98, 2.98, 3.12), (-.92, -.80, 2.98, 3.12), (-1.30, -1.0, 2.70, 2.88)): d = np.where(ax > .3, rect(a, b, c, e, Y, z, .01), 1); S.area(aa(.013 - np.abs(Y % .06 - .03)) * (d < 0), (26, 29, 31), 30); S.rel[:] += 1.2 * (d < 0) * (np.abs(Y % .06 - .03) > .02)
    d = np.where(ax > .3, np.hypot(Y - 1.10, z - 2.60) - .048, 1); S.area(aa(-d), (22, 23, 24)); S.dirt(np.clip(.5 - np.abs(z - 2.95) * 1.5, 0, .35) * np.interp(Y, [-3.2, -1.8, -.7, .5, .6], [.25, .6, 1, .6, 0]) * (ax > .4), (40, 38, 38)); S.dirt(np.clip(K.n('cowl', 40, 12) * .08 - .03, 0, .16))
    S = Skin(K, 'nac'); Y, T, P, L = NAC.grid(K); paint(S, v, Y, P[..., 0] + NX, P[..., 2], 'cowl') if v != 'ps' else S.area(np.ones(Y.shape), BLUE); seams(S, Y, L, (2.35, 1.85)); S.dirt(np.clip(K.n('nac', 30, 12) * .08 - .03, 0, .16))
    # кілі: s - висота, c - частка хорди
    for k in ('finO', 'finI'):
        S = Skin(K, k); s, c, y = FIN.grid(K, k); z = s + FZ0; paint(S, v, y * 1.1, 0 * y, z, 'fin'); S.area(aa(1.13 - z), BLUE) if v == 'ps' else None; hin = -6.12 - .05 * np.sin((z - .9) * 1.7)
        if k == 'finO': roundel(S, y + 6.02, z - 1.93, {'pl': .31, 'ps': .33, '29': .40}[v], (30, 76, 160) if ka29 else (42, 118, 170))
        S.area(np.clip(.4 * (y < hin) * np.exp(-np.abs(y - hin) / .05), 0, 1), tuple(q * .6 for q in base)); S.line(y - hin, .009, .55, 3.5)
        for q in (1.12, 1.30, 1.62, 1.95, 2.28, 2.56, 2.70): S.line(z - q, .004, .2, 1.4); S.rivets(z - q - .018, y, .036, .0045, .16)
        for q in (-5.55, -5.85, -6.45): S.rivets(y - q, z, .04, .0045, .13)
        for q in (1.47, 2.36): d = rmax([y + 6.03, -6.25 - y, np.abs(z - q) - .012 - (y + 6.25) * .10], .004); S.area(aa(-d), (30, 32, 34))
        S.dirt(np.clip(K.n(k, 16, 10) * .1 - .03, 0, .16))
    for k in ('stt', 'stb'):
        S = Skin(K, k); s, c, y = STAB.grid(K, k); paint(S, v, y, s, s + 1.2, 'fin'); q = c * STAB.ch(s)
        for f in (.25, .55, .85, 1.15, 1.42): S.line(s - f, .004, .28, 1); S.rivets(s - f, q, .036, .0045, .14)
        S.line(q - .76, .009, .6, 2.6); S.line(q - .30, .004, .3, 1); S.dirt(np.clip(K.n(k, 14, 10) * .1 - .03, 0, .14))
    S = Skin(K, 'rdm'); Y, T, P, L = RDM.grid(K); S.dirt(np.clip(K.n('rdm', 30, 14) * .07 - .03, 0, .14) * np.interp(Y, [3.9, 4.2], [1, 0]))
    front = FRONT if v == 'ps' else base
    for k in ('blisR', 'blisL'):
        S = Skin(K, k); S.rgb[:] = S.rgb / np.array(base) * front; _, _, w, h = K.reg[k]; yy, zz = np.meshgrid(2.28 + (np.arange(w) + .5) / w * 1.28, 2.54 - (np.arange(h) + .5) / h * .92); d = sdf(BW, yy, zz, .10); f = sdf(BF, yy, zz, .10); S.line(f + .012, .006, .5, 2); S.rivets(f + .035, yy + zz, .05, .005, .25); window(S, d, .018, p['rim']); S.dirt(np.clip(K.n(k, 30, 10) * .06 - .03, 0, .12))
    S = Skin(K, 'flo'); S.rgb[:] = S.rgb / np.array(base) * (FRONT if v == 'ps' else tuple(min(q * 1.04, 255) for q in base)); _, _, w, h = K.reg['flo']; vv = np.arange(h)[:, None] / h * np.ones((1, w)); uu = np.arange(w)[None] / w * np.ones((h, 1)); e = np.exp(-((((vv * 7) % 1) - .5) / .14) ** 2) * (uu > .06) * (uu < .94) * (vv > .06) * (vv < .94); S.rel[:] += 5 * e; S.rgb[:] *= (1 + .13 * (e - .3))[..., None]; S.dirt(np.clip(K.n('flo', 30, 12) * .09 - .03, 0, .18))
    S = Skin(K, 'tank'); _, _, w, h = K.reg['tank']; uu, vv = np.meshgrid(np.arange(w) / w * 1.5, 1 - np.arange(h) / h); vv = vv * .86; ensign(S, uu - .36, vv - .24, .80, .40, True); S.line(uu - 1.24, .006, .4, 1.6); S.line(rect(1.28, 1.36, .28, .52, uu, vv, .03), .005, .5, 1.6); S.dirt(np.clip(K.n('tank', 30, 12) * .09 - .03, 0, .18))
    S = Skin(K, 'stub'); _, _, w, h = K.reg['stub']; uu = np.arange(w)[None] / w * 2.0 * np.ones((h, 1)); vv = np.arange(h)[:, None] / h * .5 * np.ones((1, w)); [(S.line(uu - q, .005, .4, 1.6), S.rivets(uu - q - .02, vv, .03, .0045, .25), S.rivets(uu - q + .02, vv, .03, .0045, .25)) for q in np.arange(.2, 2, .3)]; S.line(vv - .30, .004, .35, 1.4); S.rivets(vv - .285, uu, .035, .0045, .22); S.dirt(np.clip(K.n('stub', 30, 12) * .09 - .03, 0, .18))
    def grille(d, w, h): d.rectangle([0, 0, w, h], fill=(24, 26, 27)); [d.line([x, 0, x - h, h], fill=(96, 102, 104), width=2) for x in range(0, w + h, 9)]; [d.line([x - h, 0, x, h], fill=(96, 102, 104), width=2) for x in range(0, w + h, 9)]
    K.draw('grille', grille)
    # лопаті: вузький лонжерон, далі секції
    K.fill('blade', (76, 80, 83), 70, 0, .02, .05); S = Skin(K, 'blade'); _, _, w, h = K.reg['blade']; u = np.ones((h, 1)) * (np.arange(w)[None] / w); vv = np.arange(h)[:, None] / h * np.ones((1, w)); S.area(u > .955, p['tip'], 90); S.area(((vv > .80) & (u > .12) & (u < .955)) * .55, (52, 54, 56), 60); S.area((u < .315) * .55, (46, 50, 54))
    for f in np.linspace(.36, .94, 14): S.line((u - f) * R, .010, .35, .8, vv < .78)
    def wheel(rim):
        def f(d, w, h):
            c = w / 2; C = lambda r, **k: d.ellipse([c - r * c, c - r * c, c + r * c, c + r * c], **k); C(1.4, fill=rim); C(.94, outline=tuple(int(q * .55) for q in rim), width=3); C(.62, outline=tuple(int(q * .6) for q in rim), width=3); C(.32, fill=(118, 122, 122), outline=(60, 62, 62), width=3); C(.14, fill=(56, 58, 58))
            for i in range(8): a = math.pi * i / 4; x, y = c + c * .78 * math.cos(a), c + c * .78 * math.sin(a); d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=tuple(int(q * .45) for q in rim))
        return f
    g = tuple(int(q) for q in p['gear']) if ka29 else (38, 112, 76); K.draw('wheel', wheel(g)); K.draw('wheeln', wheel(g)); K.draw('panel', panel); K.draw('ped', pedestal); K.cut(K.gloss, 'panel')[:] = 90
    K.cut(K.rgb, 'panel')[:] *= (.8, .74, .78)
    def lamp(d, w, h): c = w / 2; d.rectangle([0, 0, w, h], fill=(60, 62, 62)); d.ellipse([4, 4, w - 4, h - 4], fill=(214, 220, 218), outline=(30, 32, 32), width=4)
    K.draw('lamp', lamp); S = Skin(K, 'seat'); _, _, w, h = K.reg['seat']; beads(S, np.arange(w)[None] / w * np.ones((h, 1)), .125, .02, .22); S = Skin(K, 'floor'); beads(S, np.arange(200)[:, None] / 200 * np.ones((1, 200)), .06, .010, .12)
    K.save()


# ================================================================ геометрія
def hx(B, y, z): T = np.linspace(0, 1, 300); P = B.pos(np.full(300, float(y)), T); return float(np.interp(z, P[:, 2], P[:, 0]))


def top(B, y, x=0.): T = np.linspace(.3, 1, 240); P = B.pos(np.full(240, float(y)), T); return float(np.interp(-abs(x), -P[:, 0], P[:, 2]))


def shell(m, B, key, n, k, at=(0, 0, 0), t0=0.):
    ys = sorted(set(B.S[:, 0]) | set(np.linspace(B.y0, B.y1, n))); ys = sorted(set(ys[::4]) | {ys[-1]}) if Z.LOW else ys; q = Mesh(); B.mesh(q, ys, np.linspace(t0, 1, max(5, k // 3) if Z.LOW else k), key); m.tris += moved(q, *at).tris


def disc(m, c, n, r, key, N=24):
    """круг лицем у бік n з розгорткою на всю ділянку"""
    N = 10 if Z.LOW else N; c, n = np.array(c, float), np.array(n, float) / np.linalg.norm(n); e1 = np.cross((0, 0, 1.) if abs(n[2]) < .9 else (0, 1., 0), n); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); A = np.linspace(0, 2 * math.pi, N + 1); q = lambda a: (c + (e1 * math.cos(a) + e2 * math.sin(a)) * r, Z.uv(key, .5 + .49 * math.cos(a), .5 + .49 * math.sin(a)))
    for a, b in zip(A, A[1:]): (p, u), (s, w) = q(a), q(b); Z.add_tri(m, (c, p, s), [n] * 3, (Z.uv(key, .5, .5), u, w))


def plate(m, P, t, key, ax=0, b=0., uv=None):
    """плита сталої товщини 2t з опуклого обводу P (два інші виміри), нормаль уздовж осі ax; b - фаска"""
    o = [i for i in range(3) if i != ax]; c = np.mean(P, 0); f = lambda q, e: (lambda v: (v.__setitem__(ax, q[2] + e * t if len(q) > 2 else e * t), v.__setitem__(o[0], q[0]), v.__setitem__(o[1], q[1]), v)[-1])([0., 0., 0.])
    I = [tuple(np.array(q[:2]) - np.sign(np.array(q[:2]) - c[:2]) * b) + tuple(q[2:]) for q in P]; t0 = t - b
    for e in (-1, 1): n = [0, 0, 0]; n[ax] = e; face(m, [f(q, e) for q in I], n, [uv(q) if uv else Z.uv(key, .3 + (q[0] - c[0]) / 4, .5) for q in I])
    for a, b_ in zip(P, list(P[1:]) + [P[0]]): d = np.array([b_[1] - a[1], a[0] - b_[0]], float); d = d if d @ ((np.add(a, b_) / 2 - c)[:2]) > 0 else -d; n = [0., 0., 0.]; n[o[0]], n[o[1]] = d / np.linalg.norm(d); g = lambda q, e: f((q[0], q[1], (q[2] if len(q) > 2 else 0)), e * t0 / t); face(m, [g(a, -1), g(a, 1), g(b_, 1), g(b_, -1)], n, [Z.uv(key, .4, .5)] * 4)
    if b:
        for (p, i), (q, j) in zip(zip(P, I), list(zip(P, I))[1:] + [(P[0], I[0])]):
            for e in (-1, 1): A = [f((p[0], p[1], 0), e * t0 / t), f((q[0], q[1], 0), e * t0 / t), f((j[0], j[1], 0), e), f((i[0], i[1], 0), e)]; n = np.cross(np.subtract(A[1], A[0]), np.subtract(A[3], A[0])); n = n * np.sign(n[ax] * e); face(m, A, n / np.linalg.norm(n), [Z.uv(key, .4, .5)] * 4)


def intakes(m, v):
    for s in (-1, 1):
        shell(m, NAC, 'nac', 9, 25, (s * NX, 0, 0)); c = (s * NX, NY, NZ); a = (0, 1, 0)
        turn(m, [(.345, -.02), (.366, .015), (.370, .07), (.352, .135), (.318, .165), (.275, .150), (.240, .10), (.222, .03), (.215, -.05), (.215, -.19)], 'black', c, a, 44, 40); disc(m, (c[0], c[1] - .17, c[2]), a, .22, 'dark', 28); turn(m, [(.095, -.17), (.088, -.08), (.055, .0), (0, .03)], 'black', c, a, 18, 50)
        if not Z.LOW: [pipe(m, [(c[0] + .08 * math.cos(q), c[1] - .10, c[2] + .08 * math.sin(q)), (c[0] + .215 * math.cos(q), c[1] - .10, c[2] + .215 * math.sin(q))], .012, 'black', 6) for q in np.arange(4) * math.pi / 2 + .8]
    B = COWL; B.cut(m, B.y1, 1, 'cowl', N=24, uvf=lambda p: Z.uv('cowl', .985, .80)); face(m, [(-.15, B.y1 + .004, 2.84), (.15, B.y1 + .004, 2.84), (.15, B.y1 + .004, 2.97), (-.15, B.y1 + .004, 2.97)], (0, 1, 0), [Z.uv('grille', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]); turn(m, [(.05, 0), (.055, .05), (.03, .06), (0, .05)], 'black', (0, B.y1, 3.07), (0, 1, 0), 14, 40)


def exhaust(m, s):
    f = np.array([s, 1, 1]); a, c = EN * f, EC * f; L = .46; p = c - a * L
    turn(m, [(.285, 0), (.292, L - .10), (.306, L - .02), (.312, L), (.304, L + .012), (.292, L - .005), (.278, L - .10), (.262, .02)], 'black', p, a, 40, 40); disc(m, p + a * .04, a, .27, 'dark', 28); turn(m, [(.16, .04), (.15, .16), (.10, .24), (0, .27)], 'black', p, a, 20, 50)
    if not Z.LOW: q = np.cross(a, (0, 0, 1)); [pipe(m, [tuple(p + a * .18 + e * .12), tuple(p + a * .18 + e * .275)], .016, 'black', 6) for e in (q, -q, np.array([0, 0, 1.]), np.array([0, 0, -1.]))]


def tail(m, v):
    q = Mesh(); FIN.mesh(q, 14, sides=(1,)); g = Mesh(); SLAT.mesh(g, 8, sides=(1,))
    for M, dx in ((q, 0), (g, -.035)):
        for t in M.tris:
            P = [np.array(p) + (finx(p[1]) + dx, 0, 0) for p, _, _ in t]; N = [np.array([n[0], n[1] + .28 * n[0], n[2]]) for _, n, _ in t]
            for s in (-1, 1): Z.add_tri(m, [p * (s, 1, 1) for p in P], [n * (s, 1, 1) / np.linalg.norm(n) for n in N], [u for _, _, u in t])
    STAB.mesh(m, 12); B = HULL[v]
    for s in (-1, 1):
        [pipe(m, [(s * (finx(-5.22) - .02), -5.25, z), (s * (finx(-5.15) - .04), -5.13, z)], .012, 'main', 6) for z in (1.35, 1.85, 2.35)]; pipe(m, [(s * .10, -5.78, B.sec(np.array([-5.78]))[0][0] + .02), (s * 1.32, -5.72, 1.97)], .028, 'black' if v == 'pl' else 'main', 10)
        x = finx(-5.75) + .07; turn(m, [(.03, 0), (.034, .03), (.018, .05), (0, .052)], 'lgrn' if s > 0 else 'lred', (s * x, -5.62, 1.88), (s, 0, 0), 12, 40)
    # кінцевий ліхтар і короткий кіль над стабілізатором
    turn(m, [(.178, 0), (.182, .01), (.176, .03)], 'steel', (0, -6.52, 1.945), (0, -1, 0), 26, 40); q = Mesh(); turn(q, [(.172, 0), (.165, .06), (.140, .13), (.095, .19), (.045, .222), (0, .23)], 'dome', (0, 0, 0), (0, -1, 0), 24, 60); m.tris += [tuple((np.array(p) * (1, 1, 1.2) + (0, -6.54, 1.945), n, u) for p, n, u in t) for t in q.tris]
    plate(m, [(-5.60, 2.12), (-6.50, 2.10), (-6.46, 2.47), (-5.98, 2.50)], .075, 'main'); turn(m, [(.04, 0), (.04, .05), (.02, .085), (0, .09)], 'lred', (0, -6.2, 2.47), (0, 0, 1), 12, 40)
    # підбалковий обтічник
    A = [(-3.95, 1.09), (-5.02, 1.36), (-4.95, .95), (-4.10, .93)]; plate(m, A, .19, 'main')
    if v != '29': box(m, -.15, .15, -4.70, -4.15, .90, .945, 'dark', .01)


def rotor(m):
    lo = Z.LOW; t = lambda *a, k='hub', z=0., n=26: turn(m, list(a), k, (0, 0, z), (0, 0, 1), n, 40)
    t((.40, 0), (.40, .02), (.30, .06), (.24, .16), (.22, .20), z=3.32, n=30); pipe(m, [(0, 0, 3.3), (0, 0, 5.15)], .095, 'black', 18)
    for z, r, g0 in ((3.52, .27, 25), (4.02, .27, 25), (4.47, .335, 75), (4.86, .24, 20)):                        # автомати перекосу: кільце з трьома вилками
        t((.10, 0), (.17, .004), (.185, .025), (.185, .065), (.17, .085), (.10, .09), z=z, n=30)
        for k in range(3):
            c, q = math.cos(math.radians(g0 + 120 * k)), math.sin(math.radians(g0 + 120 * k)); pipe(m, [(.16 * c, .16 * q, z + .045), ((r + .015) * c, (r + .015) * q, z + .045)], .034, 'hub', 10)
            if not lo: [pipe(m, [((r - .06) * c - e * q, (r - .06) * q + e * c, z + .045), ((r + .045) * c - e * q, (r + .045) * q + e * c, z + .045)], .013, 'hub', 8) for e in (-.038, .038)]; turn(m, [(0, -.055), (.02, -.05), (.02, .05), (0, .055)], 'steel', ((r + .02) * c, (r + .02) * q, z + .045), (-q, c, 0), 8, 50)
    t((.10, 0), (.165, .01), (.165, .26), (.10, .27), z=4.16); t((.10, 0), (.14, .02), (.14, .20), (.10, .22), z=4.60); t((.10, 0), (.15, .01), (.13, .10), (.10, .11), k='steel', z=4.95)
    for H, (hand, az, dr) in ROT.items():
        turn(m, [(.10, -.12), (.20, -.11), (.225, -.06), (.225, .06), (.20, .10), (.15, .12)], 'hub', (0, 0, H), (0, 0, 1), 26, 40)
        if H == HU: turn(m, [(.15, .10), (.15, .16), (.11, .19), (.05, .20), (.05, .24), (0, .245)], 'steel', (0, 0, H), (0, 0, 1), 20, 40)
        S = [(.130, .20, .050, 9), (.20, .21, .046, 9), (.312, .23, .040, 8), (.3125, .48, .052, 8), (.42, .48, .050, 7), (.56, .48, .048, 6), (.70, .48, .046, 5), (.84, .48, .044, 4), (.955, .48, .040, 3), (.985, .42, .030, 3), (1.0, .26, .012, 3)]
        one = moved(made(blade, R, 'blade', S if not lo else [S[i] for i in (0, 2, 3, 6, 10)], (0, 0, 0), 0, hand=hand), pitch=math.pi / 2); C = [q[0] * R for q in S], [q[1] for q in S]
        one.tris = [tuple((np.array(p) + (0, -hand * .38 * (.48 - np.interp(p[0], *C)) * (p[0] < .955 * R), -dr * max(p[0] / R - .1, 0) ** 1.8), n, u) for p, n, u in q) for q in one.tris]                    # носок лонжерона й секцій на одній лінії
        for j, g in enumerate(az):
            a = math.radians(g); e = np.array([math.cos(a), math.sin(a), 0]); f = np.array([-e[1], e[0], 0]) * hand; P = lambda r, h=0., w=0.: tuple(e * r + f * w + (0, 0, H + h)); m.tris += moved(one, 0, 0, H, a).tris
            pipe(m, [P(.15), P(.40)], .075, 'hub', 14); turn(m, [(.06, -.12), (.085, -.11), (.085, .11), (.06, .12)], 'hub', P(.34), (0, 0, 1), 16, 40); turn(m, [(.05, 0), (.095, .02), (.095, .12), (.075, .15), (.075, .30), (.10, .32), (.10, .37), (.06, .38)], 'hub', P(.48), e, 20, 35); pipe(m, [P(.84), P(1.22, -.002)], .050, 'steel', 12)
            if lo: continue
            for h in (-.055, .055): sheet(m, [P(.30, h, -.09), P(.55, h, -.09), P(.55, h, .09), P(.30, h, .09)], (0, 0, np.sign(h)), 'hub', .03); sheet(m, [P(.86, h * .8, -.075), P(1.16, h * .6, -.09), P(1.16, h * .6, .09), P(.86, h * .8, .075)], (0, 0, np.sign(h)), 'steel', .016)
            for r in (.92, 1.02, 1.11): [pipe(m, [P(r, -.06, w), P(r, .06, w)], .013, 'steel', 6) for w in (-.045, .045)]
            pipe(m, [P(.42, .03, -.15), P(.80, .02, -.13)], .034, 'steel', 12); pipe(m, [P(.20, .02, -.16), P(.42, .03, -.15)], .018, 'alu', 8)                                               # демпфер
            pipe(m, [P(.62, 0, .05), P(.66, 0, .13), P(.60, .10, .16), P(.42, .12, .12)], .014, 'black', 6, bend=.03); pipe(m, [P(.40, .10, .10), P(.40, .16, .02), P(.30, .20, -.02)], .020, 'steel', 8, bend=.02); turn(m, [(.03, 0), (.035, .02), (.035, .07), (0, .08)], 'steel', P(.36, .11), (0, 0, 1), 10, 40)
            zb = {HU: 4.90, HL: 4.06}[H]; q = P(.27, 0, .10); pipe(m, [(q[0], q[1], zb), P(.33, -.02, .14)], .014, 'steel', 8)                                                                      # тяги керування кроком
            if H == HL:                                                                    # маятникові гасники вібрацій
                k = lambda r, h, w: P(r, h - dr * (r / R - .1) ** 1.8, w); box(m, *(lambda A: [v for i in range(3) for v in (min(A[0][i], A[1][i]), max(A[0][i], A[1][i]))])((np.array(k(2.30, .03, -.03)), np.array(k(2.36, .07, .03)))), 'black', .006); pipe(m, [k(2.33, .055, -.20), k(2.33, .055, .20)], .024, 'black', 10)
                for w in (-.19, .19): pipe(m, [k(2.33, .05, w), k(2.36, -.13, w * 1.15)], .014, 'black', 8); turn(m, [(0, -.045), (.032, -.034), (.045, 0), (.032, .034), (0, .045)], 'black', k(2.363, -.15, w * 1.15), (0, 0, 1), 14, 60)
    if lo: return
    for a, r, z0, z1 in [(25 + 120 * k, .26, 3.56, 4.05) for k in range(3)] + [(75 + 120 * k, .30, 4.06, 4.52) for k in range(3)] + [(20 + 120 * k, .22, 4.52, 4.90) for k in range(3)]: c, s = math.cos(math.radians(a)) * r, math.sin(math.radians(a)) * r; pipe(m, [(c, s, z0), (c, s, z1)], .017, 'alu', 8); [turn(m, [(0, -.035), (.03, -.02), (.03, .02), (0, .035)], 'steel', (c, s, z), (0, 0, 1), 10, 50) for z in (z0, z1)]
    for g in (40, 160, 280): a = math.radians(g); pipe(m, [(.12 * math.cos(a), .12 * math.sin(a), 4.72), (.30 * math.cos(a), .30 * math.sin(a), 4.74), (.32 * math.cos(a + .3), .32 * math.sin(a + .3), 4.52)], .020, 'hub', 8, bend=.02)


def maingear(m, s, v):
    B = HULL[v]; X = lambda y, z: s * (hx(B, y, z) - .02); x, y, z = s * 1.75, -.90, .31; g = 'gear'; tyre(m, x, y, z, .31, .18, 'wheel', 40); pipe(m, [(x - .17, y, z), (x + .17, y, z)], .040, 'steel', 14)
    for e in (-1, 1): pipe(m, [(x + e * .05, y, .73), (x + e * .135, y, .60), (x + e * .135, y, z)], .032, g, 10, bend=.06)                                                              # вилка
    pipe(m, [(x, y, .70), (x, y, 1.36)], .052, g, 16); turn(m, [(.06, 0), (.075, .02), (.075, .09), (.06, .11)], g, (x, y, .66), (0, 0, 1), 18, 40); turn(m, [(.06, 0), (.072, .02), (.072, .10), (.05, .12)], g, (x, y, 1.27), (0, 0, 1), 18, 40)
    a, b = np.array([x, y, 1.36]), np.array([X(-.62, 2.22), -.62, 2.22]); d = b - a; pipe(m, [tuple(a), tuple(a + d * .42)], .038, 'alu', 14); pipe(m, [tuple(a + d * .40), tuple(a + d * .97)], .056, g, 16); turn(m, [(.055, 0), (.070, .01), (.070, .06), (.055, .07)], g, tuple(a + d * .40), d / np.linalg.norm(d), 18, 40); turn(m, [(.03, -.05), (.05, -.04), (.05, .04), (.03, .05)], g, tuple(b - d * .015), (0, 1, 0), 12, 40)
    for zz, r in ((1.28, .026), (.62, .026)):
        for yy in (-.25, -1.42): zb = zz - (.10 if zz > 1 else .06); pipe(m, [(x - s * .02, y, zz), (X(yy, zb), yy, zb)], r, g, 10); turn(m, [(.05, -.01), (.05, .02), (.03, .03)], g, (X(yy, zb) + s * .015, yy, zb), (s, 0, 0), 12, 40)
    if not Z.LOW: pipe(m, [(x - s * .06, y + .05, .75), (x - s * .06, y + .05, 1.25), (X(-.4, 1.35), -.4, 1.35)], .009, 'black', 6, bend=.06)


def nosegear(m, s, v):
    x, y, z = s * .70, 2.10, .21; tyre(m, x, y, z, .21, .15, 'wheeln', 36); pipe(m, [(x - .13, y, z), (x + .13, y, z)], .028, 'steel', 12); g = 'gear'
    pipe(m, [(x, y + .20, .78), (x, y + .20, .50)], .050, g, 16); turn(m, [(.05, 0), (.066, .01), (.066, .07), (.05, .08)], 'steel', (x, y + .20, .44), (0, 0, 1), 16, 40)
    for e in (-1, 1): pipe(m, [(x + e * .03, y + .22, .47), (x + e * .105, y + .12, .40), (x + e * .105, y, z)], .022, g, 10, bend=.04)
    pipe(m, [(x, y + .23, .60), (x, y + .30, .42), (x, y + .13, .41)], .018, 'steel', 8, bend=.03); pipe(m, [(x, y + .19, .62), (x - s * .04, y - .16, .56)], .024, g, 10)
    if not Z.LOW: pipe(m, [(x + .05, y + .18, .62), (x + .10, y + .30, .52), (x + .06, y + .10, .36)], .008, 'black', 6, bend=.05)


def blister(m, g, s, v):
    """випукле вікно зсувних дверей кабіни: рама зі скругленням і шибка"""
    B = HULL[v]; n = 7 if Z.LOW else 25; c = np.array(BF, float); w = np.linspace(0, 1, n); V, U = np.meshgrid(w, w, indexing='ij'); Y, Q = ((1 - U) * (1 - V) * c[1][i] + U * (1 - V) * c[0][i] + U * V * c[3][i] + (1 - U) * V * c[2][i] for i in (0, 1)); e = np.minimum.reduce([U, 1 - U, V, 1 - V]); g0 = lambda t: 1 - np.abs(2 * t - 1) ** 2.6; A = lambda y, z: np.stack([y * 0 + 1, y, z, y * y, y * z, z * z, y ** 3, y * y * z, y * z * z, z ** 3], -1)
    X = np.array([[hx(B, y, z) for y, z in zip(a, b)] for a, b in zip(Y, Q)]); q = A(Y - 2.9, Q - 2.1).reshape(-1, 10); X = (q @ np.linalg.lstsq(q, X.ravel(), rcond=None)[0]).reshape(X.shape) + .014 + .115 * g0(U) * g0(V); P = np.stack([X, Y, Q], -1); N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); N *= np.where(N[..., :1] < 0, -1, 1); N /= np.linalg.norm(N, axis=2, keepdims=True); P[..., 0] -= np.where(e < 1e-6, .026, 0); f = np.array([s, 1, 1])
    for M, key, o in ((m, 'blis' + ('R' if s > 0 else 'L'), 0.), (g, 'glass', .008)):
        uv = (lambda p: Z.uv(key, (p[1] - 2.28) / 1.28, (p[2] - 1.62) / .92)) if key != 'glass' else (lambda p: Z.uv('glass', .5, min(max((p[2] - 1.62) / .92, .05), .95)))
        for i in range(n - 1):
            for j in range(n - 1):
                I = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                if key == 'glass' and min(e[k] for k in I) < 1e-6: continue
                for t in ((0, 1, 2), (0, 2, 3)): p = [P[I[k]] - N[I[k]] * o for k in t]; Z.add_tri(M, [a * f for a in p], [N[I[k]] * f for k in t], [uv(a) for a in p]); Z.add_tri(M, [(a - (.004, 0, 0)) * f for a in p], [-N[I[k]] * f for k in t], [uv(a) for a in p])


def frames(m, v):
    """об'ємні рами скління: валик уздовж контуру кожної шибки"""
    if Z.LOW: return
    B = HULL[v]; n = 700; yy, tt = np.meshgrid(np.linspace(2.35 if v == '29' else 3.05, 4.49, n), np.linspace(.02, 1, n)); P = B.pos(yy, tt)
    for s in (1, -1):
        for d in panes(v, yy, P[..., 0], P[..., 2], 'R' if s > 0 else 'L'):
            C = cv2.findContours((d < .006).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            for c in C:
                if len(c) < 80: continue
                c = c[:, 0]; Q = P[c[:, 1], c[:, 0]]; Q = np.stack([(np.roll(Q, 6, 0)[:, i] + 2 * Q[:, i] + np.roll(Q, -6, 0)[:, i]) / 4 for i in range(3)], 1); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([Q, Q[:1]]), axis=0), axis=1))]; q = np.linspace(0, L[-1], max(24, int(L[-1] / .06)) + 1)
                Q = np.stack([np.interp(q, L, np.r_[Q[:, i], Q[0, i]]) for i in range(3)], 1); pipe(m, [(s * a, b, e) for a, b, e in Q], .015, 'gear', 6, bend=0)


def rbox(m, x0, x1, y0, y1, z0, z1, key, s, r=.10, back=False):
    """навісний контейнер із заокругленими ребрами; лице - повна ділянка key (носом праворуч на правому борту)"""
    n = 3 if Z.LOW else 6; q = np.linspace(0, math.pi / 2, n); C = [(1, 1, 0), (-1, 1, math.pi / 2), (-1, -1, math.pi), (1, -1, 1.5 * math.pi)]; ring = lambda d: [(((y0 + y1) / 2 + a * ((y1 - y0) / 2 - r) + (r - d) * math.cos(t + b)), ((z0 + z1) / 2 + c * ((z1 - z0) / 2 - r) + (r - d) * math.sin(t + b)), math.cos(t + b), math.sin(t + b)) for a, c, b in C for t in q]
    uv = lambda y, z: Z.uv(key, (y - y0) / (y1 - y0), (z - z0) / (z1 - z0)); L = [(x0, ring(0), 0.)] + [(x1 - r + r * math.sin(t), ring(r - r * math.cos(t)), math.sin(t)) for t in q]
    for (xa, A, na), (xb, D, nb) in zip(L, L[1:]):
        for i in range(len(A)):
            j = (i + 1) % len(A); T = [(xa, A[i], na), (xb, D[i], nb), (xb, D[j], nb), (xa, A[j], na)]
            for t in ((0, 1, 2), (0, 2, 3)):
                p = [np.array([s * T[k][0], T[k][1][0], T[k][1][1]]) for k in t]
                if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) > 1e-9: Z.add_tri(m, p, [np.array([s * T[k][2], *(np.array(T[k][1][2:]) * math.sqrt(1 - T[k][2] ** 2))]) for k in t], [uv(*T[k][1][:2]) for k in t])
    Z.cap(m, [(s * x1, a[0], a[1]) for a in L[-1][1]], (s, 0, 0), lambda p, n_, c: uv(p[1], p[2]))


def fittings(m, v):
    lo, B, ka29 = Z.LOW, HULL[v], v == '29'; X = lambda y, z, o=0.: hx(B, y, z) + o; low = 'low'
    # щогли, маяк, повітрозабірники на капоті
    turn(m, [(.05, 0), (.05, .03), (.042, .09), (.02, .125), (0, .13)], 'lred', (0, -2.95, top(COWL, -2.95) - .01), (0, 0, 1), 16, 40)
    if ka29: turn(m, [(.20, 0), (.185, .05), (.165, .30), (.165, .42), (.15, .44), (.14, .43), (.13, .30)], 'main', (0, -2.42, 2.97), (0, 0, 1), 26, 40); disc(m, (0, -2.42, 3.30), (0, 0, 1), .135, 'dark', 20)
    elif v == 'ps': [(turn(m, [(r + .02, 0), (r, .04), (r, h - .02), (r - .02, h), (r - .035, h - .01)], 'low', (0, y, top(COWL, y) - .03), (0, 0, 1), 22, 40), disc(m, (0, y, top(COWL, y) - .03 + h - .012), (0, 0, 1), r - .02, 'dark', 18)) for y, r, h in ((-2.45, .155, .34), (-1.30, .10, .24))]
    else: turn(m, [(.18, 0), (.17, .10), (.14, .16), (.06, .19), (0, .195)], 'main', (0, -2.40, top(COWL, -2.4) - .02), (0, 0, 1), 24, 40)
    for y, h, w in ((-1.25, .26, .12), (-1.95, .30, .07)) if not ka29 and v == 'pl' else (): z = top(COWL, y); plate(m, [(y + w, z - .03), (y - w, z - .03), (y - w * .9, z + h), (y - w * .2, z + h)], .012, 'main')
    for y in (-.75, -1.0, -1.65, .9): pipe(m, [(.30, y + .10, top(COWL, y, .30) - .02), (.30, y + .10, top(COWL, y, .30) + .05), (.30, y - .10, top(COWL, y, .30) + .045), (.30, y - .10, top(COWL, y, .30) - .03)], .009, 'main', 6, bend=.02)
    y = -4.35; z = top(B, y); plate(m, [(y + .10, z - .02), (y - .12, z - .02), (y - .34, z + .24), (y - .22, z + .25)], .014, 'main'); box(m, -.05, .05, y - .52, y - .06, z + .24, z + .262, 'main', .005)
    for s in (-1, 1):
        # козирок стику, підніжка, скоби, відкосувач
        ys = np.linspace(-3.3, 1.9, 4 if lo else 12); pipe(m, [(s * X(y, 2.265, .008), y, 2.265) for y in ys], .012, low if v == 'ps' else 'main', 6, bend=0)
        plate(q := Mesh(), [(1.72, .80), (2.10, .80), (2.0, .30), (1.74, .30)], .018, 'gear'); m.tris += moved(q, s * (X(1.9, .8) - .06), 0, 0, roll=-s * .10).tris; box(m, *sorted((s * (X(1.9, .82) - .10), s * (X(1.9, .82) + .05))), 1.80, 2.22, .77, .86, 'gear', .02)
        if not lo:
            for y, z in ((-.35, 1.98), (-.35, 1.62), (-.35, .95), (-2.75, 1.75), (1.20, 2.12) if not ka29 else (.55, 2.12), (-.95, 2.14)): b = X(y, z); pipe(m, [(s * b, y + .11, z), (s * (b + .05), y + .11, z), (s * (b + .05), y - .11, z), (s * b, y - .11, z)], .009, 'main', 6, bend=.02)
            turn(m, [(.05, 0), (.052, .03), (.03, .05), (0, .05)], 'lred' if s < 0 else 'lgrn', (s * X(3.05, 1.12), 3.05, 1.12), (s, 0, 0), 12, 40) if not ka29 else None
            pipe(m, [(s * .42, 2.95, top(B, 2.95, .42) - .02), (s * .44, 3.05, top(B, 2.95, .42) + .07), (s * .44, 3.16, top(B, 2.95, .42) + .07)], .016, 'alu', 8, bend=.02)
        if not ka29:
            # балонети з клиновим обтічником попереду
            rbox(m, .80, 1.27, .25, 1.72, .60, 1.27, 'flo', s, .09); U = ((.06, .06), (.94, .06), (.94, .94), (.06, .94)); a, b = X(2.16, .66, .01), X(2.02, 1.25, .01); F = [np.array(q) * (s, 1, 1) for q in ((1.235, 1.66, .64), (a, 2.20, .64), (b, 2.02, 1.23), (1.235, 1.66, 1.23))]; n = np.cross(F[1] - F[0], F[3] - F[0]); n = n if n[1] > 0 else -n; face(m, F, n / np.linalg.norm(n), [Z.uv('flo', *u) for u in U])
            for A, nz in (([(1.235, 1.66, 1.23), (b, 2.02, 1.23), (.80, 1.66, 1.23)], 1), ([(1.235, 1.66, .64), (a, 2.20, .64), (.75, 1.66, .64)], -1)): face(m, [np.array(q) * (s, 1, 1) for q in A], (0, 0, nz), [Z.uv('flo', .5, .03)] * 3)
            C = Body([(-.62, -.02, .02, 0, .02, 2, 2), (-.60, -.06, .06, 0, .06, 2, 2), (-.50, -.115, .115, 0, .115, 2, 2), (-.34, -.14, .14, 0, .14, 2, 2), (.02, -.14, .14, 0, .14, 2, 2), (.12, -.10, .10, 0, .10, 2, 2), (.16, -.03, .03, 0, .03, 2, 2)], 'main'); q = Mesh(); C.mesh(q, C.S[:, 0], np.linspace(0, 1, 6 if lo else 13), uvf=lambda y, t: Z.uv('gear', .3 + y / 8, min(max(t, .1), .9)))
            if v == 'pl': m.tris += moved(q, s * 1.09, 0, .88).tris; box(m, *sorted((s * .85, s * 1.02)), -.30, -.10, .80, .96, 'gear', .01)
            # антенні крильця під носом
            y = 3.55; x = X(y, 1.0) - .10; box(m, *sorted((s * x, s * (x + .42))), y - .10, y + .14, .90, .985, 'gear', .035)
        else:
            # пілони на фермі: балка, два тримачі, W-подібні розкоси
            q = Mesh(); W = Body([(-.12, -.03, .03, 0, .10, 2, 2), (-.05, -.07, .07, 0, .10, 2.6, 2.6), (.85, -.07, .07, 0, .10, 2.6, 2.6), (.98, -.02, .02, 0, .10, 2, 2)]); L = 3 if lo else 6
            pts = [(-.12, 0), (.02, .065), (.70, .075), (.94, .04), (1.0, 0), (.94, -.04), (.70, -.06), (.02, -.05)]
            for (ya, za), (yb, zb) in zip(pts, pts[1:] + pts[:1]): n = np.array([0, zb - za, ya - yb]); n = n if n @ (0, (ya + yb) / 2 - .4, (za + zb) / 2) > 0 else -n; face(m, [(s * .85, ya, 1.33 + za), (s * 2.86, ya * .9 + .05, 1.30 + za), (s * 2.86, yb * .9 + .05, 1.30 + zb), (s * .85, yb, 1.33 + zb)], n / np.linalg.norm(n), [Z.uv('stub', *u) for u in ((.02, .1 + ya * .8), (.98, .1 + ya * .8), (.98, .1 + yb * .8), (.02, .1 + yb * .8))])
            face(m, [(s * 2.86, a * .9 + .05, 1.30 + b) for a, b in pts], (s, 0, 0), [Z.uv('stub', .5, .5)] * len(pts))
            for x in (2.05, 2.82): plate(q := Mesh(), [(-.42, 1.16), (-.30, 1.22), (.98, 1.24), (1.24, 1.18), (1.22, 1.06), (-.36, 1.04)], .075, 'gear', b=.018, uv=lambda q: Z.uv('stub', (q[0] + .5) / 2, (q[1] - .98) / .5)); m.tris += moved(q, s * x).tris; plate(q := Mesh(), [(-.20, 1.22), (.90, 1.24), (.70, 1.42), (.0, 1.42)], .055, 'main', b=.014, uv=lambda q: Z.uv('stub', (q[0] + .5) / 2, (q[1] - .98) / .5)); m.tris += moved(q, s * x).tris; [(box(m, s * x - .03, s * x + .03, y - .04, y + .04, .985, 1.05, 'steel', .008), pipe(m, [(s * x - .13, y, 1.0), (s * x - .05, y, 1.045), (s * x + .05, y, 1.045), (s * x + .13, y, 1.0)], .014, 'steel', 8, bend=.01), [turn(m, [(0, 0), (.022, 0), (.022, .012), (0, .012)], 'steel', (s * x + e * .13, y, .985), (0, 0, 1), 10, 40) for e in (-1, 1)]) for y in (.12, .72)]
            H, D = [(s * X(.82, 2.2, -.02), .82, 2.22), (s * X(-.52, 2.2, -.02), -.52, 2.22)], [(s * 2.02, .86, 1.39), (s * 2.02, .12, 1.39)]
            for a, b in ((H[0], D[0]), (H[0], D[1]), (H[1], D[1])): pipe(m, [a, b], .032, 'gear', 12); [turn(m, [(.03, -.045), (.045, -.035), (.045, .035), (.03, .045)], 'gear', c, (0, 1, 0), 12, 40) for c in (a, b)]
            pipe(m, [(s * X(.40, .95, -.02), .40, .95), (s * 1.98, .40, 1.27)], .026, 'gear', 10)
            # клин під бронедверима
            P = [(1.34, .74), (2.32, .74), (2.32, 1.42), (1.34, 1.42)]; a, b = 1.06, 1.135; F = [np.array(q) * (s, 1, 1) for q in ((a, 1.34, .72), (a, 2.32, .72), (b, 2.32, 1.40), (b, 1.34, 1.40))]; face(m, F, (s, 0, -.1), [Z.uv('fusR' if s > 0 else 'fusL', (q[0] - B.y0) / (B.y1 - B.y0), B.tz(*q)) for q in P])
            for i, j in ((1, 2), (3, 0), (2, 3), (0, 1)): c, d = F[i], F[j]; k = [np.array([s * .85, q[1], q[2]]) for q in (c, d)]; n = {1: (0, 1, 0), 3: (0, -1, 0), 2: (0, 0, 1), 0: (0, 0, -1)}[i]; face(m, [c, d, k[1], k[0]], n, [Z.uv('main', .5, .5)] * 4)
            box(m, *sorted((s * .66, s * .92)), 3.30, 3.62, .72, .86, 'gear', .03)
    if not ka29:
        pipe(m, [(.14, 4.36, 1.745), (.16, 4.72, 1.76)], .026, 'gear', 10); pipe(m, [(.16, 4.70, 1.76), (.18, 5.12, 1.775)], .018, 'gear', 10); pipe(m, [(.18, 5.10, 1.775), (.185, 5.30, 1.782)], .010, 'alu', 8); shell(m, RDM, 'rdm', 18, 25)
        turn(m, [(.07, 0), (.075, .05), (.06, .09), (0, .10)], 'lred', (.40, 4.02, .86), (0, 0, -1), 14, 40)
        # замок накидного упора передньої двері та дзеркала-козирки над склом
        for s in (-1, 1) if not lo else (): [pipe(m, [_front(B, s * np.interp(e, range(len(q)), [a for a, _ in q]), np.interp(e, range(len(q)), [b for _, b in q]), .014) for e in np.linspace(0, len(q) - 1, 9)], .010, 'black', 6, bend=0) for q in (((.30, 1.79), (.34, 1.95), (.50, 2.14)), ((.40, 1.90), (.47, 2.06), (.62, 2.28)))]
    else:
        x, y, z = -.62, 4.36, 1.50; P = [(x, a, z + .02 * (a - y)) for a in (y, 4.75, 5.0, 5.25, 5.5, 5.75, 6.02)]
        for i, (a, b) in enumerate(zip(P, P[1:])): pipe(m, [a, b], .026 - .0025 * i, 'black' if i % 2 == 0 else 'alu', 10)
        turn(m, [(.07, 0), (.06, .06), (.03, .12)], 'black', (x, y + .02, z), (0, 1, 0), 14, 40); pipe(m, [P[3], (-.25, 4.30, 1.70)], .010, 'black', 6); pipe(m, [P[3], (-.35, 4.32, 1.13)], .010, 'black', 6)
        for e in (-.10, .10): pipe(m, [(x + e, 5.42, z + .03), (x + e, 5.86, z + .04)], .009, 'alu', 6); pipe(m, [(x, 5.62, z + .025), (x + e, 5.62, z + .035)], .008, 'alu', 6)
        for s in (-1, 1) if not lo else (): pipe(m, [_front(B, s * .28 + a, b, .02) for a, b in ((0, 1.84), (.10, 2.0), (.22, 2.16))], .011, 'black', 6, bend=.01); pipe(m, [_front(B, s * .28 + a, b, .03) for a, b in ((.10, 2.16), (.34, 1.94))], .014, 'black', 6, bend=0)
        for x in (.22, .50): disc(m, (x, 3.72, .725), (0, .45, -.89), .075, 'lamp', 20)
        turn(m, [(.05, 0), (.055, .02), (.04, .07), (0, .08)], 'main', (0, 3.0, top(B, 3.0) - .01), (0, 0, 1), 14, 40)
    if v == 'ps':
        # паливний бак правого борту (з прапором) і люлька маркерів
        rbox(m, .80, 1.30, -.42, .98, 1.36, 2.22, 'tank', 1, .13); b = X(-2.05, .8); [box(m, b - .02, b + .10, y - .025, y + .025, .52, .98, 'steel', .008) for y in (-2.17, -1.93)]; [box(m, b, b + .08, -2.19, -1.91, z, z + .03, 'steel', .006) for z in (.56, .74, .92)]
        x = X(1.95, 2.3); pipe(m, [(x - .10, 1.95, 2.34), (x + .10, 1.95, 2.50), (x + .36, 1.95, 2.50)], .040, 'gear', 12, bend=.06); pipe(m, [(x - .06, 1.70, 2.30), (x + .22, 1.93, 2.48)], .022, 'gear', 10)          # лебідка: балка, корпус, трос із гаком
        turn(m, [(0, -.17), (.07, -.17), (.095, -.15), (.10, -.10), (.10, .10), (.095, .15), (.07, .17), (0, .17)], 'gear', (x + .30, 1.95, 2.38), (0, 1, 0), 20, 40); pipe(m, [(x + .30, 1.95, 2.30), (x + .30, 1.95, 2.10)], .006, 'black', 6); turn(m, [(0, -.04), (.022, -.03), (.022, .03), (0, .04)], 'steel', (x + .30, 1.95, 2.10), (0, 0, 1), 10, 50); pipe(m, [(x + .30, 1.95, 2.07), (x + .30, 1.985, 2.04), (x + .30, 1.95, 2.00), (x + .30, 1.92, 2.03)], .008, 'steel', 6, bend=.012)
    if not lo:                                                                             # дротові антени від капота до кілів
        for s in (-1, 1): pipe(m, [(s * .30, -3.0, top(COWL, -3.0, .30)), (s * (finx(-5.4) + .0), -5.42, 2.70)], .004, 'black', 4, bend=0)


def _front(B, x, z, o):
    """точка на лобі кабіни над (x, z), винесена на o вперед-угору"""
    ys = np.linspace(3.2, 4.54, 160); t = np.array([top(B, y, x) if hx(B, y, 1.7) > abs(x) else 0. for y in ys]); y = float(np.interp(-z, -np.minimum.accumulate(t), ys)); return (x, y + o * .75, z + o * .65)


def interior(m, v):
    """кабіна за склом: підлога, перегородка, дошки, пульт, крісла, лава"""
    lo, B = Z.LOW, HULL[v]; zf = .95; U = ((0, 0), (1, 0), (1, 1), (0, 1)); q = lambda x0, x1, y0, y1, z, k: face(m, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], (0, 0, 1), [Z.uv(k, *u) for u in U]); q(-.84, .84, 2.2, 3.75, zf, 'floor'); q(-.78, .78, -2.8, 2.2, .72, 'floor')
    for y, n in ((2.20, 1), (2.16, -1), (-2.8, 1)):
        W = lambda z: hx(B, y, z) - .06
        for a, b in ((.8, 1.6), (1.6, 2.34)): face(m, [(-W(a), y, a), (W(a), y, a), (W(b), y, b), (-W(b), y, b)], (0, n, 0), [Z.uv('wall', *u) for u in U])
    for x in (-.42, .42):
        A = [(x - .33, 3.80, 1.28), (x + .33, 3.80, 1.28), (x + .33, 3.90, 1.74), (x - .33, 3.90, 1.74)]; face(m, A, (0, -.97, .23), [Z.uv('panel', *u) for u in U]); face(m, [(a, b + .06, c) for a, b, c in A], (0, .97, -.23), [Z.uv('dark', .5, .5)] * 4); sheet(m, [(x - .36, 3.70, 1.765), (x + .36, 3.70, 1.765), (x + .34, 4.0, 1.75), (x - .34, 4.0, 1.75)], (0, 0, 1), 'dark', .02)
        y = 2.98; box(m, x - .23, x + .23, y - .22, y + .26, 1.27, 1.39, 'seat', .04); box(m, x - .19, x + .19, y - .20, y + .20, zf, 1.27, 'black', .02)
        for a in ((-.23, .23, -.06, .06, 0, .66), (-.13, .13, -.05, .05, .68, .88)): r = Mesh(); box(r, *a, 'seat', .04); m.tris += moved(r, x, y - .24, 1.35, pitch=.12).tris
        if not lo: pipe(m, [(x, y + .42, zf), (x, y + .47, 1.20), (x, y + .28, 1.45), (x, y + .28, 1.60)], .020, 'black', 8, bend=.08); pipe(m, [(x - .28, y - .1, 1.10), (x - .28, y + .26, 1.38)], .022, 'black', 8)
    box(m, -.07, .07, 3.30, 3.85, zf, 1.36, 'side', .02); face(m, [(-.07, 3.34, 1.365), (.07, 3.34, 1.365), (.07, 3.79, 1.66), (-.07, 3.79, 1.66)], (0, -.55, .83), [Z.uv('ped', *u) for u in U]); box(m, -.36, .36, 2.95, 3.35, 2.48, 2.58, 'dark', .02)
    box(m, -.78, -.35, -1.0, 1.9, 1.12, 1.19, 'seat', .03); box(m, .35, .78, -1.0, 1.9, 1.12, 1.19, 'seat', .03)


def build(v):
    lo, B = Z.LOW, HULL[v]; m, g = Mesh(), Mesh(); S = list(B.S[:, 0]); ys = sorted({round(q, 4) for q in (*S, *np.arange(-6.2, 3.0, .45), 2.75, 3.05, 3.3, 3.55, 3.75, 3.95, 4.13, 4.25, 4.34, 4.41, 4.45, 4.475)}); ys = [q for i, q in enumerate(ys) if i == 0 or q - ys[i - 1] > .0015]; ys = sorted({ys[0], ys[-1], -5.2, -3.9, -3.3, -2.7, -1.6, .8, 2.0, 2.6, 3.2, 3.6, 3.9, 4.1, 4.3, 4.43}) if lo else ys; ts = np.linspace(0, 1, 15 if lo else 57)
    yb, yl = [q for q in ys if q <= YN + 1e-6], [q for q in ys if q >= YN - 1e-6]; B.mesh(m, yb, ts, 'fusR', sides=(1,)); B.mesh(m, yb, ts, 'fusL', sides=(-1,))
    for s in (1, -1): B.mesh(m, yl, ts, 'lob', sides=(s,), uvf=lambda y, t, s=s: (lambda P: Z.uv('lob', (s * abs(P[0]) + LX) / 2 / LX, (P[2] - LZ[0]) / (LZ[1] - LZ[0])))(B.pos(np.array([y]), np.array([t]))[0]))
    B.cut(m, B.y0, -1, 'main', uvf=lambda p: Z.uv('main', .5, .5))
    a0, a1 = -2.9, 4.3; yi = sorted({a0, a1} | {y for y in ys if a0 < y < a1}); [B.mesh(m, yi, ts[::1 if lo else 2], inset=.045, flip=True, sides=(s,), uvf=lambda y, t, k=k: Z.uv(k, (y - a0) / (a1 - a0), t)) for s, k in ((1, 'inR'), (-1, 'inL'))]
    f = lambda y, t: Z.uv('glass', .5, min(max(float(t), .05), .95)); t0 = B.tz(3.7, .95); Q = [y for y in ys if (2.3 if v == '29' else 3.0) < y < 4.47]; Q = Q if len(Q) > 2 else ys[-6:]; T = [t for t in ts if t > t0]; W = [y for y in ys if -2.75 < y < 2.25]; tw = [t for t in ts if B.tz(0, 1.6) < t < B.tz(0, 2.36)]
    for a, b in ((Q, T), (W, tw)): B.mesh(g, a, b, inset=.016, flip=True, uvf=f); B.mesh(g, a, b, inset=.013, uvf=f)
    for s in (-1, 1): exhaust(m, s); maingear(m, s, v); nosegear(m, s, v); blister(m, g, s, v) if v != '29' else None
    shell(m, COWL, 'cowl', 20, 33); intakes(m, v); frames(m, v); tail(m, v); rotor(m); interior(m, v); fittings(m, v); return stand([m, g], .5)


def export(v, lods):
    def get(i):
        k = v, Z.LOW
        if k not in CACHE: CACHE[k] = build(v)
        return CACHE[k][i].tris
    n = 'ka29' if v == '29' else 'ka27_' + v; K.name = K.nml = n; K.export('aircraft/' + n, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


LODS = ((False, 0, 300), (True, 300, 5000))
if __name__ == '__main__':
    for v in sys.argv[2:] or ('pl', 'ps', '29'): tex(v); export(v, LODS)
