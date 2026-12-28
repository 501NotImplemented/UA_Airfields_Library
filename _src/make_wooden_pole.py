"""masts/wooden_pole_8m: просочений сосновий стовп - 7,3 м, 24 см унизу й 15 см угорі, сталеві хомути й штир блискавковідводу (розміри й місце старі, 1.0.0).

З 1.0.1: круглий стовбур з тріщинами, сучками й потьоками просочення, хомути зі смуги з болтом замість товстих кілець, дротяний спуск від штиря.
Приблизне: рисунок деревини, хомути, спуск. Осі: x схід, y північ, z вгору. Запуск: python make_wooden_pole.py [тека виводу]"""
import math

import numpy as np

from asset_kit import Kit, Z, turn
from make_stand_equipment import box, pipe

H, RB, RT = 7.3, .12, .075; r = lambda z: RB + (RT - RB) * z / H
REG = {'wood': (0, 0, 512, 2048), 'end': (512, 0, 256, 256), 'steel': (512, 260, 512, 64), 'wire': (512, 330, 512, 64)}


def textures(K):
    k = 'wood'; K.fill(k, (112, 98, 82), 18, 0, .05, .05); R, G = K.cut(K.rgb, k), K.cut(K.rel, k); y, x = np.mgrid[0:2048, 0:512]; g = K.n(k, 60, .8); g2 = K.n(k, 90, 3)
    R[:] *= (1 + .10 * g + .10 * g2)[..., None]; G[:] += g * .5 + g2 * .5; rng = K.rng
    K.blend(k, np.clip(K.n(k, 120, 9) * .35 + .28 * (y / 2048) + .05, 0, .75), (62, 50, 40)); K.blend(k, np.clip(K.n(k, 80, 7) * .4 - .15, 0, .45), (148, 142, 130))                  # просочення темніше донизу, зверху деревина посіріла
    for _ in range(34):                                                                      # поздовжні тріщини всихання
        a, L, w = rng.integers(0, 2048), rng.integers(150, 900), rng.uniform(1., 3.2); t = (y[:, 0] - a) / L; xc = rng.integers(0, 512) + np.cumsum(rng.normal(0, .10, 2048)); q = np.clip(w * np.sin(np.pi * np.clip(t, 0, 1)), 0, None)[:, None]; d = np.abs((x - xc[:, None] + 256) % 512 - 256); m = np.clip(q + .5 - d, 0, 1) * (q > .1); K.blend(k, m * .85, (26, 21, 17)); G[:] -= m * 3.5
    for _ in range(26):                                                                      # сучки
        a, b, s = rng.integers(20, 2028), rng.integers(0, 512), rng.uniform(9, 20); d = np.hypot(((x - b + 256) % 512 - 256) / 1.0, (y - a) * 2.4) / s; K.blend(k, np.clip(1.15 - d, 0, 1) * .35, (62, 47, 36)); K.blend(k, np.exp(-((d - 1.5) * 2.2) ** 2) * .30, (150, 132, 108)); G[:] += np.clip(1.3 - d, 0, 1) * 2
    K.blend(k, np.clip((y - 1960) / 88 + K.n(k, 8) * .15, 0, 1) * .55, (92, 84, 68))                                                                                            # земля й бризки біля комля
    K.fill('end', (120, 108, 92), 18, 0, .06, .05); y, x = np.mgrid[-128:128, -128:128]; d = np.hypot(x, y) + K.n('end', 14) * 2.5; w = np.sin(d * .75); K.cut(K.rgb, 'end')[:] *= (1 + .10 * w)[..., None]; K.cut(K.rel, 'end')[:] += w * .5; an = np.arctan2(y, x)
    for a in (.4, 2.1, 3.9, 5.2): m = np.clip(1.6 - np.abs(np.angle(np.exp(1j * (an - a)))) * d, 0, 1) * (d > 12); K.blend('end', m * .8, (28, 22, 18)); K.cut(K.rel, 'end')[:] -= m * 3
    K.paint('steel', (118, 116, 112), 1.0, .12, 70, 150); K.paint('wire', (124, 122, 118), 1.5, .1, 70, 150)


def pole(m):
    lo = Z.LOW; n = 10 if lo else 28; turn(m, [(r(z), z) for z in ((0, H) if lo else (0, 1.8, 3.6, 5.5, H - .006))] + ([] if lo else [(RT - .006, H)]), 'wood', n=n, rep=1)
    q = RT if lo else RT - .006; P = [(q * math.cos(2 * math.pi * i / n), q * math.sin(2 * math.pi * i / n)) for i in range(n)]; U = [Z.uv('end', .5 + .49 * x / q, .5 + .49 * y / q) for x, y in P]; c = (0, 0, H), 0, Z.uv('end', .5, .5)
    for i in range(n): j = (i + 1) % n; m.tri(c[0], (*P[i], H), (*P[j], H), c[2], U[i], U[j], (0, 0, 1))
    pipe(m, [(0, 0, H - .02), (0, 0, H + .5)], .009, 'wire', 10)
    if lo: return
    for z in (2.5, 4.9):
        a = r(z + .04); turn(m, [(a - .002, z), (a + .004, z), (a + .004, z + .08), (a - .002, z + .08)], 'steel', n=28, rep=2)
        for s in (-1, 1): box(m, *sorted((s * .006, s * .011)), a, a + .038, z, z + .08, 'steel', .001)                                                                            # вушка хомута, стягнуті болтом
        pipe(m, [(-.030, a + .022, z + .04), (.030, a + .022, z + .04)], .005, 'steel', 8)
        for s in (-1, 1): turn(m, [(0, 0), (.010, 0), (.010, .008), (0, .008)], 'steel', (s * .0155 - .004, a + .022, z + .04), (1, 0, 0), n=6)
    pipe(m, [(0, 0, H + .02), (.05, -.05, H + .012), (r(H) * .72 + .004, -r(H) * .72 - .004, H - .08), (r(3.6) * .7071 + .004, -r(3.6) * .7071 - .004, 3.6), (RB * .7071 + .004, -RB * .7071 - .004, 0)], .004, 'wire', 6, bend=.03)
    for z in np.arange(.6, 7.2, .82): a = r(z) * .7071; pipe(m, [(a - .012, -a - .006, z), (a + .002, -a - .010, z), (a + .012, -a + .010, z)], .0025, 'wire', 5, bend=.003)            # скоби спуску


if __name__ == '__main__': K = Kit('wooden_pole', REG, 1024, 2048, ('steel', 'wire'), 65); textures(K); K.save(); K.export('masts/wooden_pole_8m', pole, ((False, 0, 120), (True, 120, 2000)))
