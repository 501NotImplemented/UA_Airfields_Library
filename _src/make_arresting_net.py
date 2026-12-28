"""Аварійна гальмівна установка АТУ-2М (ground_equipment/arresting_net_raised, arresting_net_lowered): сітка поперек кінця смуги, стояки й гальмівні машини.

Будова - за фото АТУ-2М у статті Adamowicz, Poświata, Wesołowski (Journal of KONBiN 51/1, 2021, doi 10.2478/jok-2021-0008): стояк із двома підкосами, шків, відтяжка до анкера,
арковий кожух барабана на полозах, шафа приводу, сітка з вертикальних стрічок, шини біля вузлів. Довжина сітки 62 м і висота посередині 4,4 м - норматив РЭСА ЭА, додаток 17.
Решту знято з фото за висотою горизонту, приблизно: стояк 6,3 м, між стояками 88 м, крок стрічок 1,6 м. Опущений стан - припущення: стояки стоять, сітка лежить на землі.
Осі: x схід, y північ, z вгору; при курсі 0 літак котиться на північ, гальмівні машини північніше сітки. Запуск: python make_arresting_net.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
import make_stand_equipment as E
from asset_kit import DUST, Kit, face, moved, made, turn
from make_stand_equipment import box, pipe
from xpobj import Mesh

V = np.array
XM, XE, HM, HC, HE, STEP = 44., 31., 6.3, 4.4, 4.95, 1.6                                      # стояк, край сітки, висоти стояка, сітки посередині й на краю, крок стрічок
REG = {'net': (0, 0, 2048, 160), 'red': (0, 170, 1024, 96), 'hood': (0, 280, 512, 384), 'arch': (520, 280, 384, 384), 'cab': (910, 280, 384, 384), 'cabtop': (1300, 280, 192, 192), 'plain': (1500, 280, 256, 192),
       'black': (1300, 480, 256, 48), 'strap': (0, 672, 1024, 32), 'rope': (0, 712, 1024, 24), 'tyre': (1030, 170, 512, 96), 'tread': (1550, 170, 256, 96), 'steel': (1300, 540, 256, 48), 'wood': (1300, 600, 512, 48), 'white': (1600, 480, 64, 48), 'dark': (1700, 480, 64, 48)}
K = Kit('arresting_net', REG, 2048, 768, ('red', 'strap', 'rope', 'steel', 'wood', 'black'), 51)
RED = (188, 52, 32)


def sag(x): return HC + (HE - HC) * (x / XE) ** 2


def straps():
    """стрічки сітки: (x, нахил x, нахил y, скрут, обрив) - один набір для всіх рівнів"""
    r = np.random.default_rng(12); n = int(round(2 * XE / STEP)); return [(-XE + i * 2 * XE / n, r.normal(0, .10), r.normal(0, .16), r.uniform(-1.6, 1.6), r.uniform() < .06 and 0 < i < n) for i in range(n + 1)]


def textures():
    E.K = K; K.paint('red', RED, 1.7, .05, 70, 30, .2)
    for k in ('hood', 'arch', 'cab', 'plain'): K.paint(k, RED, 1.7, .05, 70, 30, .25)
    s = K.cut(K.rgb, 'hood'); h = s.shape[0]; t = np.clip(1 - np.abs(np.linspace(-1, 1, h)) * 1.6, 0, 1)[:, None] * np.ones((1, s.shape[1])); K.blend('hood', t * .14 + np.clip(K.n('hood', 30) * .1, 0, .2) * t, (222, 170, 150))   # вигорілий верх
    K.lines('hood', (.02, .5, .98), (.02, .98), 2, .6, 1.4, 22); K.lines('cab', (.03, .5, .97), (.03, .97), 3, .5, 1.6, 26); K.lines('plain', (.04, .96), (.04, .96), 2, .6, 1.4, 24)
    def vents(d, w, h):
        for sx in (.12, .62):
            for i in range(9): y = int(h * (.14 + i * .028)); d.rectangle([int(w * sx), y, int(w * (sx + .26)), y + 4], fill=(56, 22, 18))
        for sx in (.44, .56): d.rectangle([int(w * sx) - 4, int(h * .50), int(w * sx) + 4, int(h * .60)], fill=(40, 40, 38))
    K.draw('cab', vents)
    K.draw('arch', lambda d, w, h: (d.ellipse([w * .42, h * .50, w * .58, h * .66], fill=(70, 30, 24)), d.ellipse([w * .455, h * .535, w * .545, h * .625], fill=(120, 116, 108))))
    K.paint('cabtop', (134, 136, 132), 1.4, .2, 60, 60); K.paint('black', (34, 34, 33), 1.7, .12, 50, 20); K.fill('dark', (13, 12, 11), 8); K.paint('white', (206, 204, 196), 1.8, .1, 40)
    K.fill('strap', (44, 43, 40), 18, 0, .10, .10); y = np.arange(32); K.cut(K.rgb, 'strap')[:] *= (1 - .25 * (np.minimum(y, 31 - y) < 3))[:, None, None]; K.blend('strap', np.clip(K.n('strap', 40, 20) * .25, 0, .4), DUST)
    K.fill('rope', (72, 70, 66), 45, 90, .06, .05); q = np.add.outer(np.arange(24) * 2, np.arange(1024)) % 12 < 3; K.cut(K.rgb, 'rope')[q] *= .6
    K.paint('steel', (96, 95, 90), .9, .15, 70, 120, .3); K.wood('wood', (150, 136, 110), 2)
    for k in ('tyre', 'tread'): K.fill(k, (38, 38, 37), 22, 0, .05, .06); K.blend(k, np.clip(K.n(k, 18) * .2 + .18, 0, .45), DUST)
    x = np.arange(256) % 32; K.cut(K.rgb, 'tread')[:, x < 6] *= .5; K.cut(K.rel, 'tread')[:, x < 6] -= 2
    # дальній рівень: уся сітка на одній площині, 62 x 5 м
    _, _, w, h = REG['net']; K.fill('net', (46, 45, 42), 15); a = np.zeros((h, w)); X = lambda x: (x + XE) / (2 * XE) * (w - 1); Y = lambda z: (1 - z / HE) * (h - 1)
    for i in range(w): yt = int(Y(sag(i / (w - 1) * 2 * XE - XE))); a[yt:yt + 5, i] = 255
    a[-4:] = 255
    for x, dx, dy, tw, cut in straps():
        for j in range(h):
            z = (1 - j / (h - 1)) * HE; zt = sag(x)
            if z > zt or cut and z < zt * .45: continue
            c = int(X(x + dx * (1 - z / zt))); a[j, max(c - 1, 0):c + 3] = 255
    K.cut(K.alpha, 'net')[:] = a; K.save(1)


def ribbon(m, P, A, w, reg='strap'):
    """стрічка завширшки w уздовж точок P, A - напрямки ширини; з двох боків"""
    P = [V(p, float) for p in P]; s = 0
    for i in range(len(P) - 1):
        L = np.linalg.norm(P[i + 1] - P[i]); a, b = V(A[i], float) * w / 2, V(A[i + 1], float) * w / 2; n = np.cross(P[i + 1] - P[i], A[i]); l = np.linalg.norm(n)
        if l < 1e-9: continue
        n /= l; u0, u1 = s % 3, s % 3 + min(L, 1.); Q = [P[i] - a, P[i + 1] - b, P[i + 1] + b, P[i] + a]; U = [Z.uv(reg, u / 4, v) for u, v in ((u0, 0), (u1, 0), (u1, 1), (u0, 1))]; s += L
        nn = np.cross(Q[1] - Q[0], Q[3] - Q[0]); nn /= np.linalg.norm(nn); 
        for t in ((0, 1, 2), (0, 2, 3)):                                                      # обидва боки з тих самих трикутників: на перекруті чотирикутник перехрещується
            q = [Q[k] for k in t]; f = np.cross(q[1] - q[0], q[2] - q[0]); f = nn if f @ nn > 0 else -nn
            for g in (f, -f): Z.add_tri(m, q, [g] * 3, [U[k] for k in t])


def net_up(m):
    if Z.LOW:
        P = [V(p) for p in ((-XE, 0, .03), (XE, 0, .03), (XE, 0, HE), (-XE, 0, HE))]; U = [Z.uv('net', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]
        face(m, P, V((0, -1., 0)), U); face(m, P[::-1], V((0, 1., 0)), U[::-1]); return
    xs = np.linspace(-XE, XE, 40); r = np.random.default_rng(5); up = [(0, 0, 1)] * 40
    ribbon(m, [(x, 0, sag(x)) for x in xs], up, .14); ribbon(m, [(x, r.normal(0, .06), .05) for x in xs], [(0, 1, 0)] * 40, .10)
    for x, dx, dy, tw, cut in straps():
        h = sag(x); t = np.linspace(0, .55 if cut else 1, 9); P = [(x + dx * q + .03 * math.sin(6 * q + tw), dy * q * (1.4 - .4 * q), h - .05 - (h - .10) * q) for q in t]; a = [tw * q * 2 + tw for q in t]
        ribbon(m, P, [(math.cos(b), math.sin(b), 0) for b in a], .085)
        if r.uniform() < .30:                                                                 # вільний кінець біля вузла
            L = r.uniform(.12, .24); s = r.choice((-1, 1)); ribbon(m, [(x + .02, .03, h), (x + s * .04, .05, h - L * .4), (x + s * .03, .06, h - L)], [(0, 1, 0)] * 3, .07)
    for sg in (-1, 1):                                                                        # край сітки: стрічка від верхнього кута до вузла на землі
        ribbon(m, [(sg * XE, 0, sag(XE)), (sg * (XE + 2.2), .1, 2.5), (sg * (XE + 4.4), .2, .32)], [(0, 1, 0)] * 3, .09)


def net_down(m):
    """сітка лежить двома стрічками, поперечні складено петлями"""
    r = np.random.default_rng(9); n = 24 if Z.LOW else 60; xs = np.linspace(-XE, XE, n)
    for y0, z in ((-.25, .035), (.95, .045)): ribbon(m, [(x, y0 + (0 if Z.LOW else r.normal(0, .05)), z) for x in xs], [(0, 1, 0)] * n, .12)
    if not Z.LOW:
        for x, dx, dy, tw, cut in straps():
            s = r.choice((-1, 1)) * r.uniform(.35, .62); k = np.linspace(0, 1, 9); P = [(x + s * math.sin(math.pi * 2 * q) + dx * q, -.25 + 1.2 * q + .25 * math.sin(4 * math.pi * q), .055 + .02 * math.sin(math.pi * q) + .004 * i) for i, q in enumerate(k)]
            D = [np.subtract(P[min(i + 1, 8)], P[max(i - 1, 0)]) for i in range(9)]; ribbon(m, P, [V((-d[1], d[0], 0)) / math.hypot(d[0], d[1]) for d in D], .085)
    for sg in (-1, 1): ribbon(m, [(sg * XE, .95, .045), (sg * (XE + 2), .7, .05), (sg * (XE + 4.4), .2, .20)], [(0, 1, 0)] * 3, .09)


def ibeam(m, a, b, w, t=.016):
    """двотавр від a до b: дві полиці вздовж x і стінка"""
    a, b = V(a, float), V(b, float); d = b - a; L = np.linalg.norm(d); d /= L; ex = V((1., 0, 0)); ex -= d * np.dot(ex, d); ex /= np.linalg.norm(ex); ey = np.cross(d, ex)
    if Z.LOW: S = [(w / 2, w / 2, 0, 0)]
    else: S = [(w / 2, t / 2, 0, w / 2), (w / 2, t / 2, 0, -w / 2), (t / 2, w / 2, 0, 0)]
    for hx, hy, ox, oy in S:
        o = a + ex * ox + ey * oy; C = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        for i in range(4):
            p, q = C[i], C[(i + 1) % 4]; e = V((q[1] - p[1], -(q[0] - p[0]))); n = ex * e[0] + ey * e[1]; n /= np.linalg.norm(n); k = np.linalg.norm(V(q) - V(p)) / .375
            for s in np.arange(0, L, 4.):
                g = min(s + 4, L); face(m, [o + ex * p[0] + ey * p[1] + d * s, o + ex * q[0] + ey * q[1] + d * s, o + ex * q[0] + ey * q[1] + d * g, o + ex * p[0] + ey * p[1] + d * g], n, [Z.uv('red', 0, 0), Z.uv('red', 0, k), Z.uv('red', (g - s) / 4, k), Z.uv('red', (g - s) / 4, 0)])
        for s, n in ((0, -d), (L, d)): P = [o + ex * p + ey * q + d * s for p, q in C]; face(m, P if s else P[::-1], n, [Z.uv('red', u, v) for u, v in ((.1, .1), (.12, .1), (.12, .3), (.1, .3))])


def hood(m, x0, x1, y0, y1, z0, z1):
    """арковий кожух барабана: вісь уздовж y, прямі боки знизу, розхилена спідниця"""
    r = (x1 - x0) / 2; cx = (x0 + x1) / 2; zs = z1 - r * .82; n = 6 if Z.LOW else 18; A = [(cx + r * math.cos(t), zs + r * .82 * math.sin(t)) for t in np.linspace(0, math.pi, n + 1)]; P = [(x1 + .10, z0)] + A + [(x0 - .10, z0)]
    N = []
    for i, (x, z) in enumerate(P):
        a, b = P[max(i - 1, 0)], P[min(i + 1, len(P) - 1)]; d = V((b[0] - a[0], b[1] - a[1])); d /= np.linalg.norm(d); N.append(V((d[1], 0, -d[0])))
    s = np.r_[0, np.cumsum([math.dist(a, b) for a, b in zip(P, P[1:])])]; s /= s[-1]
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]; Q = [V((a[0], y0, a[1])), V((a[0], y1, a[1])), V((b[0], y1, b[1])), V((b[0], y0, b[1]))]; U = [Z.uv('hood', u, v) for u, v in ((0, s[i]), (1, s[i]), (1, s[i + 1]), (0, s[i + 1]))]; M = [N[i], N[i], N[i + 1], N[i + 1]]
        for j in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [Q[k] for k in j], [M[k] for k in j], [U[k] for k in j])
    W, H = x1 - x0 + .2, z1 - z0; f = lambda p: Z.uv('arch', (p[0] - x0 + .1) / W, (p[1] - z0) / H)
    face(m, [V((x, y0, z)) for x, z in P[::-1]][::-1], V((0, -1., 0)), [f(p) for p in P]); face(m, [V((x, y1, z)) for x, z in P[::-1]], V((0, 1., 0)), [f(p) for p in P[::-1]])
    if Z.LOW: return
    e = .012
    for y in (y0 - .012, y1 - .02): pipe(m, [(x, y + .016, z + (.012 if 0 < i < len(P) - 1 else 0)) for i, (x, z) in enumerate(P)], .018, 'red', 6)      # окантовка торців


def tyre(m, x, y, a=0.):
    R, r, w = .60, .33, .30
    turn(m, [(r, .02), (R - .07, 0), (R - .02, .03)], 'tyre', (x, y, .01), n=28, rep=1); turn(m, [(R - .02, .03), (R, .07), (R, w - .07), (R - .02, w - .03)], 'tread', (x, y, .01), n=28, rep=4)
    turn(m, [(R - .02, w - .03), (R - .07, w), (r, w - .02), (r + .04, w - .07), (r + .06, .07)], 'tyre', (x, y, .01), n=28, rep=1)


def side(m, up=True):
    """західний бік: стояк, підкоси, барабан, привід; осі відносно стояка"""
    hi = not Z.LOW
    ibeam(m, (0, 0, .06), (0, 0, HM - .22), .17)
    for s in (-1, 1): ibeam(m, (s * .42, 1.22, .16), (s * .07, .10, 5.25), .12)
    box(m, -.50, .50, 1.14, 1.30, .08, .22, 'red', .008); box(m, -.22, .22, -.20, .20, .03, .07, 'steel', .004)
    pipe(m, [(-.34, 1.10, .62), (-.02, .08, 1.12)], .045, 'red', 8); pipe(m, [(.34, 1.10, .62), (.02, .08, 1.12)], .045, 'red', 8)
    for s in (-.62, .62): box(m, s - .08, s + .08, -.55, 4.25, .0, .09, 'wood', .008)                      # дерев'яні полози
    if hi:
        for s in (-1, 1): pipe(m, [(s * .36, 1.16, .34), (s * .55, .15, .11)], .032, 'red', 8)
        box(m, -.10, .10, -.10, .10, HM - .22, HM - .19, 'black', .004)
        for s in (-1, 1): box(m, s * .06 - .008, s * .06 + .008, -.09, .09, HM - .20, HM + .02, 'black', .002)
        turn(m, [(.03, -.03), (.10, -.03), (.075, 0), (.10, .03), (.03, .03)], 'steel', (0, 0, HM - .07), (1, 0, 0), 20); pipe(m, [(0, 0, HM), (0, 0, HM + .16)], .02, 'black', 8)
    # барабан на рамі
    for x in (-1.05, .75): box(m, x - .07, x + .07, 1.45, 4.05, .09, .24, 'red', .01)
    for x in (-1.05, .75):
        for y in (1.6, 2.75, 3.9): box(m, x - .12, x + .12, y - .12, y + .12, -.05, .09, 'wood', .008)
    for y in (1.52, 2.2, 3.1, 3.98): box(m, -1.05, .75, y - .05, y + .05, .09, .20, 'red', .008)
    hood(m, -1.10, .80, 2.12, 3.92, .30, 1.62)
    turn(m, [(.05, 0), (.62, 0), (.62, 1.5), (.05, 1.5)], 'dark', (-.15, 2.27, .92 - .15), (0, 1, 0), 20)
    for x in (-1.05, .75):
        for y in (2.2, 3.84): box(m, x - .06, x + .06, y - .06, y + .06, .24, .34, 'red', .006)
    panel_box(m, -.62, .42, 1.50, 2.05, .24, 1.18, 'plain')
    # шафа приводу з двигуном
    panel_box(m, 1.45, 2.65, 2.75, 3.65, .18, 1.86, 'cab', 'cabtop')
    for x in (1.6, 2.5): box(m, x - .06, x + .06, 2.6, 3.8, .0, .18, 'black', .008)
    pipe(m, [(2.4, 3.4, 1.86), (2.4, 3.4, 2.18), (2.4, 3.56, 2.26)], .035, 'steel', 8, .05); pipe(m, [(.80, 3.2, .45), (1.45, 3.2, .45)], .05, 'black', 8)
    panel_box(m, 1.55, 2.35, 4.55, 5.15, .30, .80, 'plain', 'cabtop')                                      # малий агрегат на ніжках
    for x in (1.62, 2.28):
        for y in (4.62, 5.08): box(m, x - .03, x + .03, y - .03, y + .03, 0, .30, 'red', .004)
    if hi: turn(m, [(.03, 0), (.16, .02), (.16, .68), (.03, .70)], 'white', (1.60, 4.85, 1.0), (1, 0, 0), 16)
    # відтяжка від шківа повз барабан до анкера, трос до сітки
    anchor = V((-1.75, 2.75, .12)); pipe(m, [(-.07, .05, HM - .05), anchor], .010 if hi else .02, 'rope', 6)
    if hi:
        a = V((-.07, .05, HM - .05)); d = anchor - a; pipe(m, [a + d * .52, a + d * .66], .022, 'black', 6); pipe(m, [a + d * .80, a + d * .92], .020, 'steel', 6)
        pipe(m, [anchor + (.03, -.02, .12), anchor + (-.10, .08, -.2)], .022, 'white', 8)
    end = V((XM - XE, 0., HE)) if up else V((XM - XE, .95, .06)); q = np.linspace(0, 1, 8 if hi else 3); droop = .12 if up else 1.6
    pipe(m, [V((.07, 0, HM - .05)) * (1 - t) + end * t - V((0, 0, droop * 4 * t * (1 - t) * (1 if up else (1 - t)))) for t in q], .010 if hi else .02, 'rope', 6)
    # гальмівна стрічка від вузла сітки до барабана, вузол
    k = V((XM - XE - 4.4, .2, .0)); ribbon(m, [k + (0, 0, .10), k + (-2., .25, .03), (2.6, .9, .03), (1.2, 1.35, .05), (.05, 1.56, .32)], [(0, 1, 0), (0, 1, 0), (.2, .98, 0), (.35, .94, 0), (.7, .7, 0)], .16)
    if hi:
        box(m, k[0] - .12, k[0] + .12, k[1] - .05, k[1] + .05, .06, .20, 'steel', .01); pipe(m, [k + (.05, 0, .16), k + (.28, 0, .36)], .025, 'white', 8); pipe(m, [k + (-.1, .1, .02), k + (-.02, .06, .30)], .02, 'black', 6)
    tyre(m, -.3, -2.4); tyre(m, -1.4, -4.7)


def panel_box(m, x0, x1, y0, y1, z0, z1, reg, top=None):
    a, b, c, d = V((x0, y0, 0.)), V((x1, y0, 0.)), V((x1, y1, 0.)), V((x0, y1, 0.)); lo, hi = V((0, 0, z0)), V((0, 0, z1)); U = [Z.uv(reg, *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]; T = [Z.uv(top or reg, *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]
    for p, q, n in ((a, b, (0, -1, 0)), (b, c, (1, 0, 0)), (c, d, (0, 1, 0)), (d, a, (-1, 0, 0))): face(m, [p + lo, q + lo, q + hi, p + hi], V(n, float), U)
    face(m, [a + hi, b + hi, c + hi, d + hi], V((0, 0, 1.)), T)
    if top and not Z.LOW: box(m, x0 - .04, x1 + .04, y0 - .04, y1 + .04, z1, z1 + .035, 'steel', .006); e = V((0, 0, .037)); face(m, [a + hi + e, b + hi + e, c + hi + e, d + hi + e], V((0, 0, 1.)), T)


def build(m, up=True):
    s = made(side, up); m.tris += moved(s, -XM).tris; F = V((-1., 1, 1))                         # схід - дзеркало заходу
    m.tris += [tuple((np.asarray(p) * F + (XM, 0, 0), np.asarray(n) * F, u) for p, n, u in t[::-1]) for t in s.tris]
    (net_up if up else net_down)(m)


if __name__ == '__main__':
    textures()
    for k, up in (('raised', True), ('lowered', False)): K.export('ground_equipment/arresting_net_' + k, build, ((False, 0, 260), (True, 260, 2000)), ('GLOBAL_no_blend 0.5',), up=up)
