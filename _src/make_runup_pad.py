"""Майданчик випробування двигунів винищувача (apron/runup_pad_fighter): бетонна плита з упорами під колодки, швартувальними анкерами й розміткою.

Склад майданчика - за правилами охорони праці для авіатехніки (dnaop.com/html/44316_6.html, п. 261, 267): перевірка двигунів на максимальному й
форсажному режимах лише на майданчиках зі швартувальними пристроями, вузлами для додаткового тросового кріплення й упорами під колодки, колодки по центру коліс.
Фото й креслень не знайдено, тому розміри прийняті: плита 20 x 24 м, упори основних опор - сталеві балки на бетонних тумбах на 1,0-2,4 м від осі
(колія МіГ-21, МіГ-23, МіГ-29, Су-24 від 2,7 до 3,3 м), анкерні рими в чотирьох приямках обабіч і один хвостовий. Без написів.
Осі: x схід, y північ, z вгору; як у газовідбійників: при курсі 0 літак стоїть носом на південь, основні колеса впираються в упори біля y = 0 (центр колеса МіГ-29
на y = +1,1), сопла дивляться на північ, тож газовідбійник (`apron/blast_deflector_*`) з тим самим курсом ставиться впритул до північного краю плити (y = +14). Запуск: python make_runup_pad.py [тека виводу]"""
import math

import numpy as np

import make_aa8 as E
import make_skp11 as Z
from asset_kit import Kit, made, moved, turn
from make_stand_equipment import box, pipe

V = np.array
X0, X1, Y0, Y1, TH = -10., 10., -14., 10., .14                                                # плита і її товщина
REG = {'slab': (0, 0, 1024, 1229), 'edge': (1030, 0, 512, 64), 'stripe': (1030, 70, 512, 64), 'steel': (1030, 140, 512, 48), 'block': (1030, 200, 256, 128), 'pit': (1300, 200, 128, 128), 'ring': (1440, 200, 64, 64)}
K = Kit('runup_pad', REG, 2048, 2048, (), 261)


def textures():
    E.K = K; K.concrete('slab', (150, 147, 138), .35, (int(1024 / 4), int(1229 / 4.8)), 0, .15); s = K.cut(K.rgb, 'slab'); _, _, w, h = REG['slab']
    P = lambda x, y: (int((x - X0) / (X1 - X0) * (w - 1)), int((Y1 - y) / (Y1 - Y0) * (h - 1)))
    def paint(x0, x1, y0, y1, c, a=.85):
        (a0, b1), (a1, b0) = P(x0, y0), P(x1, y1); s[b0:b1, a0:a1] = s[b0:b1, a0:a1] * (1 - a) + V(c, float) * a
    for y in np.arange(Y0 + .5, Y1 - .5, 1.6): paint(-.08, .08, y, y + .9, (214, 180, 46))                    # пунктир осі
    for sg in (-1, 1): paint(*sorted((sg * 1.0, sg * 2.5)), -.75, -.55, (200, 40, 34))                         # смуга перед упорами
    for sg in (-1, 1):
        for y in (-5.0, 3.0): paint(sg * 4.0 - .9, sg * 4.0 + .9, y - .9, y + .9, (214, 180, 46), .25)          # кола біля анкерів (квадрат)
    paint(-.9, .9, -9.9, -8.1, (214, 180, 46), .25)
    K.blend('slab', np.clip(K.n('slab', 40, 40) * .4 - .1, 0, 1) * np.clip(1 - np.abs(np.linspace(-1, 1, w))[None] * 2.2, 0, 1) * np.clip(np.linspace(0, 1.6, h)[:, None] - .6, 0, 1) * .55, (54, 50, 44))   # кіптява за соплами
    K.concrete('edge', (138, 136, 128), .4, None, 0, .3); K.concrete('block', (150, 148, 140), .3, None, 0, .2); K.concrete('pit', (70, 68, 64), .2, None, 0, .3)
    K.paint('stripe', (214, 180, 46), 1.4, .12, 80, 40, .3); _, _, w, h = REG['stripe']; yy, xx = np.mgrid[0:h, 0:w]; K.cut(K.rgb, 'stripe')[((xx + yy) // 32) % 2 == 0] = (30, 30, 28)
    K.paint('steel', (92, 94, 92), .9, .1, 80, 120, .4); K.paint('ring', (70, 70, 68), .6, .1, 80, 120)
    K.save()


def quad(m, P, reg, U=((0, 0), (1, 0), (1, 1), (0, 1))):
    P = [V(p, float) for p in P]; n = np.cross(P[1] - P[0], P[3] - P[0]); n = n / np.linalg.norm(n); E.face(m, P, n, [Z.uv(reg, *u) for u in U])


def slab(m):
    u = lambda x: (x - X0) / (X1 - X0); v = lambda y: (y - Y0) / (Y1 - Y0)
    quad(m, [(X0, Y0, TH), (X1, Y0, TH), (X1, Y1, TH), (X0, Y1, TH)], 'slab', [(0, 0), (1, 0), (1, 1), (0, 1)])
    C = [(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)]
    for i in range(4):                                                                        # укоси країв до землі
        a, b = V(C[i]), V(C[(i + 1) % 4]); d = b - a; L = np.linalg.norm(d); o = V((d[1], -d[0])) / L * .35
        quad(m, [(*(a + o), -.05), (*(b + o), -.05), (*b, TH), (*a, TH)], 'edge', [(0, 0), (L / 8, 0), (L / 8, 1), (0, 1)])


def stops(m):
    """упори під колодки: сталева балка на двох бетонних тумбах, анкерні болти"""
    hi = not Z.LOW
    for sg in (-1, 1):
        a, b = sorted((sg * 1.0, sg * 2.45))
        for x in (a + .15, b - .15): box(m, x - .18, x + .18, -.62, -.18, TH, TH + .18, 'block', .02)
        box(m, a, b, -.48, -.32, TH + .18, TH + .34, 'stripe', .01); box(m, a, b, -.50, -.30, TH + .18, TH + .20, 'steel', .005)
        if hi:
            for x in (a + .15, b - .15):
                for dy in (-.08, .08): turn(m, [(.022, 0), (.022, .02), (0, .026)], 'steel', (x + dy, -.40, TH + .34), (0, 0, 1), 8)


def anchors(m):
    """приямки з римами й тросовими петлями"""
    hi = not Z.LOW
    for x, y in [(sg * 4.0, yy) for sg in (-1, 1) for yy in (-5.0, 3.0)] + [(0, -9.0)]:
        box(m, x - .32, x + .32, y - .32, y + .32, TH - .002, TH + .025, 'block', .01); quad(m, [(x - .22, y - .22, TH + .026), (x + .22, y - .22, TH + .026), (x + .22, y + .22, TH + .026), (x - .22, y + .22, TH + .026)], 'pit')
        if hi:
            c = V((x, y, TH + .09)); t = np.linspace(0, 2 * math.pi, 17); pipe(m, [c + V((math.cos(a) * .07, 0, math.sin(a) * .07)) for a in t], .014, 'ring', 6, bend=0, caps=False)
        else: box(m, x - .08, x + .08, y - .015, y + .015, TH + .02, TH + .16, 'ring', .002)


def pad(m): m.tris += moved(made(lambda q: (slab(q), stops(q), anchors(q))), yaw=math.pi).tris                       # креслимо носом на північ і розвертаємо


def main():
    textures(); K.export('apron/runup_pad_fighter', pad, ((False, 0, 400), (True, 400, 3000)))


if __name__ == '__main__': main()
