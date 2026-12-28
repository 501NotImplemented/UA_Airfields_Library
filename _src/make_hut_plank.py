"""Дощана хатина з Дрогобича (buildings/hut_plank): стіни з вертикальних дощок, двосхилий дах із хвилястого азбестоцементного шиферу, двері на схід.

Габарит, дах, двері й точка прив'язки - зі старого ассета з аеродрому Дрогобич (6 x 5 м, звис 0,3 м, карниз 2,1 м, гребінь 3,2 м). Шифер за ГОСТ 30340-95: лист 40/150 на 8 хвиль,
1,75 x 1,13 м, 5,8 мм, напуск на хвилю й 15 см уздовж схилу, цвяхи в гребені хвиль. Припущення (фото хатини в сховищі немає): дошка 15 см з нащільниками, лежні на цеглі, засув із замком.
Осі: x схід, y північ, z вгору. Запуск: python make_hut_plank.py [тека]"""
import math

import numpy as np

from asset_kit import DUST, MOSS, Kit, Z, face, turn
from make_stand_equipment import box, pipe

LONG = ('beam', 'steel', 'grey')
REG = {'planks': (0, 0, 2048, 520), 'slate': (0, 530, 1130, 900), 'slate2': (1140, 530, 900, 717), 'brick': (0, 1440, 400, 200), 'ridge': (410, 1440, 700, 120), 'soffit': (0, 1650, 1100, 200), **{k: (1140, 1260 + 72 * i, 900, 64) for i, k in enumerate(LONG)}}
X, Y, EZ, RZ, B = 3.0, 2.5, 2.2, 3.2, .15


def textures(K):
    K.wood('planks', (112, 96, 78), 40, 'y', 16); K.blend('planks', np.clip(K.n('planks', 40, 14) * .3 + .15, 0, .6), (128, 124, 116)); K.blend('planks', np.clip(K.n('planks', 60, 3) * .3 + np.linspace(-1.2, .5, 520)[:, None], 0, .6), (70, 62, 50))
    k = np.clip((K.n('planks', 3, 5) - 2.7) * 3, 0, 1); K.blend('planks', k * .8, (52, 40, 30)); K.blend('planks', np.clip(K.n('planks', 16) * .3 + np.linspace(-2.4, .5, 520)[:, None], 0, .5), MOSS)                  # сучки, мох унизу
    for v in (.12, .5, .9):
        for i in range(40):
            for d in (.3, .7): a, b = int((i + d) * 51.2), int((1 - v) * 520); K.rgb[b - 1:b + 2, a - 1:a + 2] = (74, 56, 44); K.rgb[b + 2:b + 14, a:a + 2] *= .82
    for n, m in (('slate', .8), ('slate2', .5)):                                                       # шифер: цемент, лишайник у западинах, патьоки, край темніший
        _, _, w, h = REG[n]; K.fill(n, (140, 141, 137), 16, 0, .05, .06); s = np.cos(np.arange(w) / w * 16 * math.pi)[None] * np.ones((h, 1)); K.cut(K.rgb, n)[:] *= (1 + .05 * s)[..., None]
        K.blend(n, np.clip(K.n(n, 80, 4) * .3 - s * .12 - .05, 0, .5), (92, 90, 82)); K.blend(n, np.clip((K.n(n, 7) * .5 + K.n(n, 40) * .7 - s * .35 - 1.0) * 1.6, 0, 1) * m, (92, 96, 58)); K.blend(n, np.clip((K.n(n, 5) - 2.3) * 3, 0, 1) * .8, (186, 176, 126)); K.blend(n, np.clip(np.linspace(-6, .5, h)[:, None], 0, .5) * np.ones((1, w)), (74, 74, 68)); K.cut(K.rel, n)[:] += K.n(n, 1.6) * .3
    K.brick('brick', (150, 82, 62), (150, 146, 136), 400); K.paint('ridge', (132, 134, 132), 1.1, .15, 60, 50, .5); K.wood('soffit', (120, 104, 84), 5); K.wood('beam', (110, 94, 76)); K.paint('steel', (92, 88, 82), .9, .15, 60, 60); K.wood('grey', (128, 120, 106))


def planks(m, o, d, L, n, top, tex0, holes=()):
    """обшивка: дошки 150 мм товщиною 22 мм врозбіг і нащільники 40 x 15 мм; top(u) - висота верху"""
    o, d, n = (np.asarray(q, float) for q in (o, d, n)); c = round(L / B); rng = np.random.default_rng(int(L * 7) + tex0)
    P = lambda u, z, t=0.: o + d * u + (0, 0, z) + n * t; uv = lambda k, f, z: Z.uv('planks', ((k + tex0) % 40 + .03 + .94 * f) / 40, min(z / 3.3, 1))
    if Z.LOW:
        for a, b in ((0, L / 2), (L / 2, L)): face(m, [P(a, .1), P(b, .1), P(b, top(b)), P(a, top(a))], n, [Z.uv('planks', u / 6, z / 3.3) for u, z in ((a, .1), (b, .1), (b, top(b)), (a, top(a)))])
        return
    for k in range(c):
        a, b = k * B + .002, (k + 1) * B - .002; z = .10 + rng.uniform(-.015, .015); t = rng.uniform(-.002, .002)
        for z0, z1 in ([(z, None)] if not any(h[0] < (a + b) / 2 < h[1] for h in holes) else [(h[2], None) for h in holes if h[0] < (a + b) / 2 < h[1]]):
            ta, tb = (top(a), top(b)); face(m, [P(a, z0, t), P(b, z0, t), P(b, tb, t), P(a, ta, t)], n, [uv(k, 0, z0), uv(k, 1, z0), uv(k, 1, tb), uv(k, 0, ta)]); face(m, [P(a, z0, t), P(b, z0, t), P(b, z0, t - .022), P(a, z0, t - .022)], (0, 0, -1), [uv(k, 0, z0), uv(k, 1, z0), uv(k, 1, z0), uv(k, 0, z0)])
            for u, s in ((a, -1), (b, 1)): face(m, [P(u, z0, t), P(u, z0, t - .022), P(u, top(u), t - .022), P(u, top(u), t)], d * s, [uv(k, .5 + s * .48, z0), uv(k, .5 + s * .4, z0), uv(k, .5 + s * .4, top(u)), uv(k, .5 + s * .48, top(u))])
        if k and not any(h[0] - .01 < a < h[1] + .01 for h in holes):                                     # нащільник
            u0, u1, h0, z0 = a - .022, a + .018, .016, .11 + rng.uniform(-.01, .02); zt = min(top(u0), top(u1)) - .005; w = lambda f, z: uv(k + 7, .3 + .3 * f, z)
            face(m, [P(u0, z0, h0), P(u1, z0, h0), P(u1, zt, h0), P(u0, zt, h0)], n, [w(0, z0), w(1, z0), w(1, zt), w(0, zt)])
            for u, s in ((u0, -1), (u1, 1)): face(m, [P(u, z0, 0), P(u, z0, h0), P(u, zt, h0), P(u, zt, 0)], d * s, [w(0, z0), w(.2, z0), w(.2, zt), w(0, zt)])


def roof(m):
    sl = math.hypot(Y + .3, (RZ - EZ) / Y * (Y + .3)); g = (RZ - EZ) / Y; W, SH, A, S, TH = 6.6, 1.75, .02, .15, .006
    for s in (-1, 1):
        dn = np.array([0, s, -g]) / math.hypot(1, g); up = np.array([0, s * g, 1]) / math.hypot(1, g); top = np.array([0, 0, RZ + .055]); xs = [-W / 2]; step = 1.05
        while xs[-1] + step < W / 2 - .2: xs.append(xs[-1] + step)
        for r, (a, b) in enumerate(((0, SH), (SH - .15, sl + .02))):
            for i, x0 in enumerate(xs):
                x1 = min(x0 + 1.13, W / 2 + .02); N = 8 if Z.LOW else round((x1 - x0) / S * 10); lift = (.012 if r == 0 else 0) + .0035 * (i % 2); reg = 'slate' if (i + r) % 3 else 'slate2'; sk = np.random.default_rng(i * 5 + r).uniform(-.008, .008)
                H = lambda x: A * math.cos((x + W / 2) / S * 2 * math.pi) + lift; q = [x0 + (x1 - x0) * j / N for j in range(N + 1)]; P = lambda x, l, t=0.: top + (x, 0, 0) + dn * (l + sk * (l > 0)) + up * (H(x) + t)
                nr = lambda x: up + np.array([A * 2 * math.pi / S * math.sin((x + W / 2) / S * 2 * math.pi), 0, 0]); U = lambda x, l: Z.uv(reg, (x - x0) / 1.13, 1 - (l - a) / SH)
                for u, v in zip(q, q[1:]):
                    for t, f in ((0, 1), (-TH, -1)):
                        c = [P(u, a, t), P(v, a, t), P(v, b, t), P(u, b, t)]; nn = [f * nr(u), f * nr(v), f * nr(v), f * nr(u)]; uu = [U(u, a), U(v, a), U(v, b), U(u, b)]
                        for tri in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, *[[w[k] for k in tri] for w in (c, nn, uu)])
                    if not Z.LOW: face(m, [P(u, b), P(v, b), P(v, b, -TH), P(u, b, -TH)], dn, [U(u, b)] * 4)
                if not Z.LOW:
                    for e, f in ((x0, -1), (x1, 1)): face(m, [P(e, a), P(e, b), P(e, b, -TH), P(e, a, -TH)], (f, 0, 0), [U(e, a), U(e, b), U(e, b), U(e, a)])
                    for l in (a + .09, b - .10):                                                          # цвяхи з шайбами у 2-й і 6-й хвилях
                        for w in (2, 6):
                            x = -W / 2 + (round((x0 + W / 2) / S) + w) * S
                            if x < x1 - .05: turn(m, [(.013, 0), (.013, .002), (.007, .004), (0, .006)], 'steel', P(x, l), up, n=8)
        for w in ((.30, .0, .10), (.05, .0, .0)): pass
        z = lambda l: top + dn * l
        for l in (.25, .95, 1.62, 2.35, sl - .12):                                                       # лати під шифером, видно на звисах
            c = z(l) - up * .045; box(m, -W / 2 + .03, W / 2 - .03, c[1] - .025, c[1] + .025, c[2] - .022, c[2] + .018, 'beam', .003)
        if not Z.LOW:
            for x in (-X - .27, -X + .06, -1.5, 0, 1.5, X - .06, X + .27):                                    # крокви з випуском
                a, b = z(.02) - up * .12, z(sl - .05) - up * .12; m.bar(tuple(a + (x, 0, 0)), tuple(b + (x, 0, 0)), .045, lambda t, q_: Z.uv('beam', min(t / 3.3, 1), .2 + .6 * abs(1 - 2 * q_)), .10)
    t = RZ + .055                                                                                       # гребінь: гнутий оцинкований лист
    for s in (-1, 1):
        a, b = (0, t + .062), (s * .17, t + .062 - .17 * g); n = np.array([0, s * g, 1])
        for h, f in ((0, 1), (-.002, -1)): face(m, [(-W / 2 - .02, a[0], a[1] + h), (W / 2 + .02, a[0], a[1] + h), (W / 2 + .02, b[0], b[1] + h), (-W / 2 - .02, b[0], b[1] + h)], n * f, [Z.uv('ridge', *u) for u in ((0, .5 + .02 * s), (1, .5 + .02 * s), (1, .5 + .45 * s), (0, .5 + .45 * s))])


def door(m):
    """двері на лежнях у східному фронтоні: 1,0 x 1,9 м, дошки, дві поперечини й розкіс, стрілчасті завіси, засув із замком"""
    x = X; w = .5; z0, z1 = .12, 1.98
    for a, b, c, d in ((-w - .07, -w, .05, z1 + .07), (w, w + .07, .05, z1 + .07), (-w - .07, w + .07, z1, z1 + .07)): box(m, x - .06, x + .035, a, b, c, d, 'beam', .004)
    box(m, x - .06, x + .05, -w - .07, w + .07, .05, .11, 'beam', .006)
    for k in range(7 if not Z.LOW else 1):
        n = 7 if not Z.LOW else 1; a, b = -w + .006 + k * .988 / n, -w + .006 + (k + 1) * .988 / n - .004; U = [Z.uv('planks', (k + 11 + f) / 40, z / 3.3) for f, z in ((.04, z0), (.96, z0), (.96, z1), (.04, z1))]
        face(m, [(x + .006, a, z0), (x + .006, b, z0), (x + .006, b, z1 - .006), (x + .006, a, z1 - .006)], (1, 0, 0), U)
        if not Z.LOW:
            for y, s in ((a, -1), (b, 1)): face(m, [(x + .006, y, z0), (x - .016, y, z0), (x - .016, y, z1), (x + .006, y, z1)], (0, s, 0), U)
    if Z.LOW: return
    face(m, [(x - .02, -w, z0), (x - .02, w, z0), (x - .02, w, z1), (x - .02, -w, z1)], (1, 0, 0), [Z.uv('planks', .3, .01)] * 4)
    for z in (.42, 1.66): box(m, x + .006, x + .028, -w + .03, w - .03, z - .055, z + .055, 'beam', .004)
    m.bar((x + .017, w - .07, .49), (x + .017, -w + .07, 1.59), .10, lambda t, s: Z.uv('beam', min(t / 3, 1), .2 + .6 * abs(1 - 2 * s)), .02)
    for z in (.42, 1.66):
        box(m, x + .028, x + .032, w - .52, w + .01, z - .018, z + .018, 'steel', .001); turn(m, [(0, -.05), (.011, -.049), (.011, .049), (0, .05)], 'steel', (x + .037, w + .005, z), n=12); box(m, x + .035, x + .039, w + .006, w + .065, z - .045, z + .045, 'steel', .001)
        for y in (.0, .16, .34): turn(m, [(.007, 0), (.006, .003), (0, .0045)], 'steel', (x + .032, w - .48 + y, z), (1, 0, 0), 8)
    box(m, x + .008, x + .013, -w - .05, -w + .22, 1.02, 1.055, 'steel', .001); pipe(m, [(x + .036, -w - .035, 1.022), (x + .062, -w - .035, 1.022), (x + .062, -w - .035, 1.052), (x + .036, -w - .035, 1.052)], .004, 'steel', 8, .008)
    pipe(m, [(x + .055, -w - .047, .985), (x + .055, -w - .047, 1.036), (x + .055, -w - .021, 1.036), (x + .055, -w - .021, .985)], .0035, 'steel', 8, .012); box(m, x + .043, x + .067, -w - .063, -w - .005, .935, .988, 'steel', .005)
    pipe(m, [(x + .006, -w + .16, .90), (x + .045, -w + .16, .90), (x + .045, -w + .16, 1.0), (x + .006, -w + .16, 1.0)], .006, 'steel', 8, .015)


def hut(m):
    g = (RZ - EZ) / Y; gable = lambda L: (lambda u: EZ + g * (Y - abs(u - Y))); eave = lambda u: EZ
    planks(m, (-X, -Y, 0), (1, 0, 0), 2 * X, (0, -1, 0), eave, 0); planks(m, (X, Y, 0), (-1, 0, 0), 2 * X, (0, 1, 0), eave, 9)
    f = gable(0)
    if Z.LOW: planks(m, (X, -Y, 0), (0, 1, 0), 2 * Y, (1, 0, 0), f, 3)
    else: planks(m, (X, -Y, 0), (0, 1, 0), 2 * Y, (1, 0, 0), f, 3, ((Y - .52, Y + .52, 2.03),))
    planks(m, (-X, Y, 0), (0, -1, 0), 2 * Y, (-1, 0, 0), f, 17)
    for a, b, c, d in ((-X, X, -Y - .01, -Y + .12), (-X, X, Y - .12, Y + .01), (-X - .01, -X + .12, -Y, Y), (X - .12, X + .01, -Y, Y)): box(m, a, b, c, d, .02, .13, 'beam', .008)                  # нижня обв'язка
    if not Z.LOW:
        for x in (-X, -1.5, 0, 1.5, X):
            for y in (-Y, 0, Y):
                if y or abs(x) == X: box(m, x - .13, x + .13, y - .13, y + .13, -.2, .03, 'brick', .006)
        for sx in (-1, 1):
            for sy in (-1, 1): box(m, sx * X - .022 * (sx < 0) - .0 , sx * X + .022 * (sx > 0) + .0001, sy * Y - .1 * (sy > 0), sy * Y + .1 * (sy < 0), .1, EZ - .02, 'grey', .003); box(m, sx * X - .1 * (sx > 0), sx * X + .1 * (sx < 0), sy * Y - .022 * (sy < 0), sy * Y + .022 * (sy > 0) + .0001, .1, EZ - .02, 'grey', .003)
    door(m); roof(m)


if __name__ == '__main__':
    K = Kit('plank_hut', REG, 2048, 2048, LONG, 41); K.bind(); textures(K); K.save(); K.export('buildings/hut_plank', hut, ((False, 0, 160), (True, 160, 1500)))
