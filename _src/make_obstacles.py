"""Загородження: фундаментні блоки ФБС і протитанкові їжаки.

ФБС за ГОСТ 13579-78 (https://files.stroyinf.ru/Data2/1/4294853/4294853378.htm): 24.6.6 = 2380 x 600 x 580 мм, 24.5.6 і 24.4.6 вужчі (500, 400),
12.6.6 = 1180, 9.6.6 = 880; на торцях паз під розчин 160/220/280 мм завширшки й 40 мм завглибшки, монтажні петлі П1 у вирізах 50 x 60 мм на 80 мм від торця, верх
петлі на 30 мм нижче верху блока (рис. 1 і 2 стандарту).
Їжак: три кутники L140 x 140 x 13 мм завдовжки 2 м, зварені навхрест під прямими кутами, стоїть на трьох кінцях, висота 1.15 м
(https://en.wikipedia.org/wiki/Czech_hedgehog, https://ru.wikipedia.org/wiki/Противотанковый_ёж). Варіант із рейок Р50 (висота 152 мм)
та косинки в центрі - припущення, як і кольори, бруд, мох і відколи; *_old - старий блок.
Нуль - центр основи. Блоки довгою стороною вздовж x. Осі: x схід, y північ, z вгору. Запуск: python make_obstacles.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

from library_paths import object_path, texture_path
from make_earthworks import face
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

W, H = 1024, 2048
REGION = {'side': (0, 0, 1024, 320), 'top': (0, 320, 1024, 320), 'end': (0, 640, 320, 320), 'rust': (320, 640, 704, 160), 'rail': (320, 800, 704, 160), 'dark': (0, 960, 64, 64),
          'rust_in': (320, 960, 704, 64), 'side_old': (0, 1024, 1024, 320), 'top_old': (0, 1344, 1024, 320), 'end_old': (0, 1664, 320, 320)}
PPM = 1024 / 2.38                                                            # пікселів на метр бічної грані


def textures():
    rng = np.random.default_rng(2023); n = lambda h, w, *s: noise(rng, h, w, *s)
    atlas, relief, gloss = np.full((H, W, 3), 90.0), np.zeros((H, W)), np.full((H, W), 18.0)
    mix = lambda a, b, t: a * (1 - t[..., None]) + np.asarray(b, float) * t[..., None]

    def put(name, c, height=0, gl=18.0): x, y, w, h = REGION[name]; atlas[y:y + h, x:x + w] = c; relief[y:y + h, x:x + w] = height; gloss[y:y + h, x:x + w] = gl

    def concrete(h, w, ground, old, edges):
        """Бетон зі сталевої форми: рівний сірий, раковини, шов форми посередині висоти, відколи по ребрах (edges: які краї - верх/низ/боки)."""
        yy, xx = np.mgrid[0:h, 0:w]; v = yy / h
        c = np.array((126., 126., 124.)) + (n(h, w, .8) * 4 + n(h, w, 10) * 2 + n(h, w, 45) * 2.5)[..., None]
        hair = np.clip(n(h, w, .5, 25) - 2.6, 0, 1); c = mix(c, (104, 104, 102), hair * .5)              # рідкі сліди форми
        pores = np.clip(n(h, w, .6) - 1.9, 0, 1); c = mix(c, (78, 78, 76), pores * .9)
        border = np.full((h, w), 1e9)
        if 'top' in edges: border = np.minimum(border, yy)
        if 'bottom' in edges: border = np.minimum(border, h - 1 - yy)
        if 'sides' in edges: border = np.minimum(border, np.minimum(xx, w - 1 - xx))
        chip = (border < 4 + 14 * np.clip(n(h, w, 6) - (0.3 if old else 1.2), 0, 2)) & (border < 30)       # відколи: світліший свіжий злам
        c = mix(c, (150, 148, 142), chip * .75); r = n(h, w, 1.5) * .12 - pores * 1.2 - chip * 1.5
        c = mix(c, (96, 88, 74), np.clip(ground * (v - .6) * 1.6 + n(h, w, 8) * .08, 0, .5))                # земля знизу
        if old:
            c = c * .88 + 8
            drip = np.clip(n(h, w, 40, 2.5) * .5 - .15, 0, 1) * np.clip(1.15 - v * 1.4, 0, 1) * (1 if edges else 0)   # патьоки від верхнього краю вниз
            c = mix(c, (66, 66, 62), drip * .55)
            low = np.clip((v - .7) * 3.3, 0, 1) * ground + np.clip(.35 - np.minimum(xx, w - 1 - xx) / w * 4, 0, .35) * ground
            moss = np.clip(n(h, w, 9) * .45 + n(h, w, 2.5) * .25 + low * 1.1 - .55, 0, .7); c = mix(c, (92, 100, 76), moss)  # мох знизу й по кутах
            lichen = np.clip(n(h, w, 1.2) - 1.9, 0, 1) * (n(h, w, 20) > 0); c = mix(c, (150, 146, 118), lichen * .7)
            wet = np.clip(n(h, w, 14) * .3 - .2, 0, .3) * np.clip(v - .75, 0, 1) * 4 * ground; c = mix(c, (70, 70, 66), wet)
        return c, r
    for suffix, old in (('', False), ('_old', True)):
        put('side' + suffix, *concrete(320, 1024, 1, old, {'top': 1, 'bottom': 1, 'seam': 1}))
        put('end' + suffix, *concrete(320, 320, 1, old, {'top': 1, 'bottom': 1, 'sides': 1, 'seam': 1}))
        put('top' + suffix, *concrete(320, 1024, 0, old, {}))
    h, w = 160, 704; r = np.clip(n(h, w, 3) * .25 + n(h, w, .9) * .25 + .45, 0, 1)
    rust = mix(np.array((72., 50., 38.)), (118, 66, 40), r) + (n(h, w, .6) * 6)[..., None]
    rust = mix(rust, (64, 66, 62), np.clip(n(h, w, 5) * .3 - .45, 0, .5))                                  # залишки фарби й окалини
    put('rust', rust, n(h, w, 1.2) * .4 - r * .3, 30)
    x, y, ww, hh = REGION['rust_in']; put('rust_in', rust[:hh, :ww] * .62, 0, 20)                      # внутрішні грані кутника в тіні
    rail = mix(np.array((70., 52., 40.)), (112, 64, 40), r) + (n(h, w, .6) * 6)[..., None]; yy = np.mgrid[0:h, 0:w][0]
    rail = mix(rail, (92, 90, 86), ((yy < 30) * (.75 + .1 * n(h, w, 4)).clip(0, 1)))                  # голова рейки натерта
    put('rail', rail, n(h, w, 1.2) * .4, np.where(yy < 30, 140, 30)); put('dark', (40, 40, 38))
    Image.fromarray(atlas.clip(0, 255).astype(np.uint8)).save(texture_path('obstacles.png'), optimize=True)
    Image.fromarray(normal_map(relief, gloss), 'RGBA').resize((W // 2, H // 2), Image.BOX).save(texture_path('obstacles_NML.png'), optimize=True)


def uv(name, u, v):
    x, y, w, h = REGION[name]; u, v = min(max(u, 0), 1), min(max(v, 0), 1)
    return (x + 1.5 + u * (w - 3)) / W, 1 - (y + h - 1.5 - v * (h - 3)) / H


def fbs(length, width, shift, old=False):
    """Блок заввишки 0.58 м; паз на торці 160/220/280 мм для ширини 400/500/600; shift зсуває текстуру; old - стара текстура."""
    m = Mesh(); h, b, H = length / 2, width / 2, .58; g, gd = {.4: .08, .5: .11, .6: .14}[width], .04; o = '_old' if old else ''
    su = lambda x: (x + h) / 2.38 * (2.38 / length) * (length / 2.38) + shift
    side = lambda x, z: uv('side' + o, min(su(x), 1), 1 - z / H * .96)
    top = lambda x, y: uv('top' + o, min(su(x), 1), (y + b) / .6 * .62 + .1)
    for s in (-1, 1):                                                        # друга бічна грань дзеркальна, щоб не повторювати першу
        u = (lambda x: x) if s < 0 else (lambda x: -x)
        face(m, [(-h, s * b, 0), (h, s * b, 0), (h, s * b, H), (-h, s * b, H)], [side(u(-h), 0), side(u(h), 0), side(u(h), H), side(u(-h), H)], (0, s, 0))
    for s in (-1, 1):                                                        # торець з пазом: бічні смуги + дно паза + щоки
        x, xi = s * h, s * (h - gd); E = lambda y, z: uv('end' + o, (y + b) / (2 * b), 1 - z / H)
        for y0, y1 in ((-b, -g), (g, b)): face(m, [(x, y0, 0), (x, y1, 0), (x, y1, H), (x, y0, H)], [E(y0, 0), E(y1, 0), E(y1, H), E(y0, H)], (s, 0, 0))
        face(m, [(xi, -g, 0), (xi, g, 0), (xi, g, H), (xi, -g, H)], [E(-g, 0), E(g, 0), E(g, H), E(-g, H)], (s, 0, 0))
        for q in (-1, 1): y0 = q * g; face(m, [(x, y0, 0), (xi, y0, 0), (xi, y0, H), (x, y0, H)], [E(y0, 0), E(y0 - q * .04, 0), E(y0 - q * .04, H), E(y0, H)], (0, -q, 0))
    # верх: смуги вздовж x; навпроти паза торця смуга коротша, середня смуга перервана вирізами під петлі
    cut = lambda s: sorted((s * (h - .13), s * (h - .08)))
    strips = [(-b, -g, h), (-g, -.03, h - gd), (-.03, .03, None), (.03, g, h - gd), (g, b, h)]
    for y0, y1, end in strips:
        spans = [(-end, end)] if end else [(-(h - gd), cut(-1)[0]), (cut(-1)[1], cut(1)[0]), (cut(1)[1], h - gd)]
        for xa, xb in spans: face(m, [(xa, y0, H), (xb, y0, H), (xb, y1, H), (xa, y1, H)], [top(xa, y0), top(xb, y0), top(xb, y1), top(xa, y1)], (0, 0, 1))
    for s in (-1, 1):                                                        # виріз: стінки, дно, петля
        x0, x1 = cut(s); d = uv('dark', .5, .5)
        for p in ([(x0, -.03), (x1, -.03)], [(x1, .03), (x0, .03)], [(x0, .03), (x0, -.03)], [(x1, -.03), (x1, .03)]):
            (a, c), (bq, e) = p; face(m, [(a, c, H), (bq, e, H), (bq, e, H - .10), (a, c, H - .10)], [side(a, H - .05)] * 4, (-(e - c), bq - a, 0))
        face(m, [(x0, -.03, H - .10), (x1, -.03, H - .10), (x1, .03, H - .10), (x0, .03, H - .10)], [d] * 4, (0, 0, 1))
        xc = (x0 + x1) / 2; pts = [(xc + .006 * s, .02 * math.cos(t), H - .10 + .065 * math.sin(t)) for t in np.linspace(0, math.pi, 7)]
        for p, q in zip(pts, pts[1:]): m.bar(p, q, .010, uv('rust', .5, .5))
    return m


def oriented_box(m, c, axes, half, tex, inner=None):
    """Брус з центром c і осями axes (одиничні), половини розмірів half; tex(вздовж, поперек) -> uv."""
    e = [np.asarray(a, float) * s for a, s in zip(axes, half)]; c = np.asarray(c, float)
    for k in range(3):
        a, b = e[(k + 1) % 3], e[(k + 2) % 3]
        for s in (-1, 1):
            p = c + s * e[k]; P = [p - a - b, p + a - b, p + a + b, p - a + b]
            L = [np.dot(q - c, axes[0]) for q in P]; dark = inner is not None and np.dot(s * e[k], inner) > 1e-6
            T = [uv('rust_in', (l + 1.1) / 2.2, i / 3) if dark else tex(l, i / 3) for i, l in enumerate(L)]
            face(m, P, T, s * e[k])


def hedgehog(profile, near, length=2.0):
    """Три профілі вздовж осей куба; куб повернуто так, що діагональ (1,1,1) вертикальна: їжак стоїть на трьох кінцях."""
    m = Mesh(); z = np.array((1., 1., 1.)) / math.sqrt(3); xh = np.array((1., -1., 0)) / math.sqrt(2); R = np.array([xh, np.cross(z, xh), z])
    E = [R @ v for v in np.eye(3)]; name = 'rail' if profile == 'rail' else 'rust'
    for i in range(3):
        a, b, c = E[i], E[(i + 1) % 3], E[(i + 2) % 3]; tex = lambda l, s, i=i: uv(name, (l + length / 2) / 2.2 * .9 + .05 * i, .15 + .7 * s)
        parts = [((0, .0, .0), (.07, .0065, .07)), ((0, .0, .0), (.0065, .07, .07))] if profile == 'angle' else [((0, 0, .0645), (.036, .0115, .0)), ((0, 0, 0), (.008, .0645, 0)), ((0, 0, -.068), (.066, .0055, 0))]
        if not near: parts = [((0, 0, 0), (.07, .07, 0))]
        for k, (off, (hw, hd, extra)) in enumerate(parts):
            if profile == 'rail' and near and k == 0: tex = lambda l, s, i=i: uv(name, (l + length / 2) / 2.2 * .9 + .05 * i, .86 + .12 * s)    # голова рейки - натерта смуга
            elif profile == 'rail': tex = lambda l, s, i=i: uv(name, (l + length / 2) / 2.2 * .9 + .05 * i, .1 + .6 * s)
            if profile == 'angle' and near:                                  # кутник: дві полиці від спільного ребра, ребро на осі
                w1, w2 = (hw, hd) if hw > hd else (hd, hw)
                cpos = a * 0 + (b * hw + c * hd) if hw > hd else (b * hw + c * hd)
                oriented_box(m, cpos, (a, b, c), (length / 2, hw, hd), tex, inner=(c if hw > hd else b))
            else:
                cpos = b * off[2] if profile == 'rail' else 0 * a
                oriented_box(m, cpos, (a, c, b) if profile == 'rail' else (a, b, c), (length / 2, hw, hd if profile == 'rail' else hd), tex)
    if near:
        for i in range(3): oriented_box(m, np.zeros(3), (E[i], E[(i + 1) % 3], E[(i + 2) % 3]), (.006, .16, .16), lambda l, s, i=i: uv('rust', .2 + .3 * s + .2 * i, .2 + .5 * s))      # косинки в центрі
    p = np.array([v for t in m.tris for v, _, _ in t]); dz = -p[:, 2].min() - .02
    return m.transformed(0, (0, 0, dz))


if __name__ == '__main__':
    textures()
    objects = [('fbs_24_6_6', [(fbs(2.38, .6, 0), 0, 1500)]), ('fbs_24_5_6', [(fbs(2.38, .5, 0), 0, 1500)]), ('fbs_24_4_6', [(fbs(2.38, .4, 0), 0, 1500)]),
               ('fbs_12_6_6', [(fbs(1.18, .6, .25), 0, 1200)]), ('fbs_9_6_6', [(fbs(.88, .6, .55), 0, 1200)]),
               ('fbs_24_6_6_old', [(fbs(2.38, .6, 0, True), 0, 1500)]), ('fbs_12_6_6_old', [(fbs(1.18, .6, .4, True), 0, 1200)]),
               ('hedgehog_angle', [(hedgehog('angle', True), 0, 200), (hedgehog('angle', False), 200, 1200)]), ('hedgehog_rail', [(hedgehog('rail', True), 0, 200), (hedgehog('rail', False), 200, 1200)])]
    for name, lods in objects:
        write_obj8(object_path('obstacles/%s.obj' % name), lods, '../../textures/obstacles.png', '../../textures/obstacles_NML.png')
        p = np.array([v for t in lods[0][0].tris for v, _, _ in t]); print(name, [len(l[0].tris) for l in lods], 'tris', np.round(p.min(0), 3), np.round(p.max(0), 3))
