"""Червона стрілка-вказівник із посадкового майданчика Цунів (signs/arrow_red): щит-стрілка з білою облямівкою, вістря на захід (-x), два низькі стовпчики.

Джерело: кадр відео з Цунева; дві-три білі літери на справжньому знаку не прочитати, тому щит без напису. Форма й пропорції близькі до рулёжного знака за черт. 8 ГОСТ 25269-82.
Розмір 0,85 x 0,46 м знято з кадру. Припущення: сталевий лист 2 мм із відбортовкою, стійки з кутника 40 x 40, болти. Лице на південь (при курсі 0), ззаду та сама стрілка.
Запуск: python make_arrow_sign.py [тека]"""
import math

import numpy as np

from asset_kit import DUST, RUST, Kit, Z, face, turn
from make_stand_equipment import box

L, HH, TIP, Z0 = .85, .46, .20, .15
REG = {'front': (0, 0, 1000, 560), 'back': (0, 570, 1000, 380), 'dark': (0, 956, 1000, 64)}
P = [(-L / 2, 0), (-L / 2 + TIP, -HH / 2), (L / 2, -HH / 2), (L / 2, HH / 2), (-L / 2 + TIP, HH / 2)]


def textures(K):
    K.paint('front', (222, 221, 214), 9, 0, 85); s = 1000 / .9; X = lambda x, y: ((x + .45) * s, 280 - y * s); b = .035; c = b * 2.0
    I = [(-L / 2 + c, 0), (-L / 2 + TIP + b * .42, -HH / 2 + b), (L / 2 - b, -HH / 2 + b), (L / 2 - b, HH / 2 - b), (-L / 2 + TIP + b * .42, HH / 2 - b)]; K.draw('front', lambda d, w, h: d.polygon([X(*p) for p in I], fill=(170, 34, 30)))
    f = K.cut(K.rgb, 'front'); f[:] = f * (1 + K.n('front', 1.2) * .015 + K.n('front', 40) * .035)[..., None]; K.blend('front', np.clip(np.linspace(.28, .02, 560)[:, None] + K.n('front', 60) * .06, 0, .4), (196, 150, 140))   # вигоріла зверху
    m = np.clip((K.n('front', 1.6) * .5 + K.n('front', 9) * .8 - 1.5) * 2.4, 0, 1)
    for x, y in ((-.12, .17), (-.12, -.17), (.33, .17), (.33, -.17)):                                  # іржа й патьок від болтів
        a, q = X(x, y); yy, xx = np.mgrid[0:560, 0:1000]; m = np.maximum(m, np.clip(1.3 - np.hypot(xx - a, yy - q) / 13 + K.n('front', 3) * .25, 0, .9)); m = np.maximum(m, np.clip(1 - np.abs(xx - a) / 5, 0, 1) * np.clip(1 - (yy - q) / 110, 0, 1) * (yy > q) * .45)
    K.blend('front', m, RUST); K.cut(K.rel, 'front')[:] -= m * .5; K.blend('front', np.clip(K.n('front', 24) * .12 + np.linspace(-.9, .45, 560)[:, None], 0, .5), DUST); K.blend('front', np.clip(K.n('front', 80, 3) * .3 - .35, 0, .3), (96, 80, 64))
    K.paint('back', (118, 116, 110), 1.2, .12, 60, 60, .4); K.paint('dark', (56, 54, 52), 1.3, .14, 60, 40, .2)


def arrow(m):
    zc = Z0 + HH / 2; U = lambda x, z: Z.uv('front', (x + .45) / .9, .5 + z / (.9 * .56)); r = .006
    for s in (-1, 1): face(m, [(x, s * .010, zc + z) for x, z in P], (0, s, 0), [U(x, z) for x, z in P])
    for i in range(5): (a, b), (c, d) = P[i], P[(i + 1) % 5]; n = np.array([d - b, 0, a - c]); face(m, [(a, -.010, zc + b), (c, -.010, zc + d), (c, .010, zc + d), (a, .010, zc + b)], n / np.linalg.norm(n), [U(a * .99, b * .99), U(c * .99, d * .99), U(c * .97, d * .97), U(a * .97, b * .97)])
    for x in (-.12, .33):
        box(m, x - .02, x + .02, .010, .014, -.25, Z0 + HH - .02, 'dark', .001); box(m, x - .02, x - .016, .014, .050, -.25, Z0 + HH - .02, 'dark', .001)
        if Z.LOW: continue
        for z in (-.17, .17): turn(m, [(.011, 0), (.011, .002), (.0085, .0021), (.0075, .007), (0, .0075)], 'dark', (x, -.010, zc + z), (0, -1, 0), 12, 25); turn(m, [(.012, 0), (.012, .002), (.0085, .0021), (.0085, .009), (.005, .0091), (.005, .016), (0, .0165)], 'dark', (x + .004, .014, zc + z), (0, 1, 0), 6, 25)


if __name__ == '__main__':
    K = Kit('arrow_red', REG, 1024, 1024, ('dark',), 5); K.bind(); textures(K); K.save(); K.export('signs/arrow_red', arrow, ((False, 0, 60), (True, 60, 700)))
