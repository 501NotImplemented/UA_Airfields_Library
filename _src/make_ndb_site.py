"""Приводна радіостанція (дальній і ближній привід): Т-подібні антени 20 і 5 м, апаратна кабіна, щогла маркерного маяка.

Антени, ПАР-10: дві щогли 20 м за 75 м одна від одної, полотно 70 м з трьох проводів, п'ять ярусів відтяжок на чотири кілки, дюралеві
коліна по 2 м (https://studfile.net/preview/9689287/page:4/); провід через 0.5 м, ближній привід 5 м заввишки й 50 м завдовжки, вигляд
за рис. 6.3 (https://studfile.net/preview/7099486/page:2/). Маркер МРМ-95 там само, рис. 6.5: півхвильові вібратори на 75 МГц (2 м),
між верхніми третина хвилі (1.33 м), нижній ще на 0.5 м нижче; решту висот і смуги знято з фото за цим масштабом.
Кабіна: смуги й блоки за фото апаратної з того ж документа (рис. 6.10); розміри 6 x 2.4 x 2.4 м, двері й прохідний ізолятор - припущення.
Припущення також: товщина й смуги щогл, винос кілків (10 м, приблизно з рис. 9), провисання 1.5 м. Проводи товщі за справжні 5 мм,
інакше їх не видно; противаги немає, бо на стаціонарних приводах вона в землі.
Нуль антени - під її серединою, там само нуль кабіни: став обидва об'єкти в одну точку, спуск прийде на ізолятор кабіни.
Антена тягнеться вздовж x (схід-захід), двері кабіни з півдня, вібратори маркера вздовж y: курс маркера = курс ЗПС.
Осі: x схід, y північ, z вгору. Запуск: python make_ndb_site.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

from library_paths import object_path, texture_path
from make_earthworks import face
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

SIZE = 1024
REGION = {'side': (0, 0, 1024, 410), 'back': (0, 410, 1024, 410), 'end': (0, 820, 204, 204), 'roof': (204, 820, 308, 204), 'concrete': (512, 820, 128, 204),
          'red': (640, 820, 96, 204), 'white': (736, 820, 96, 204), 'steel': (832, 820, 96, 204), 'wood': (928, 820, 48, 204), 'dark': (976, 820, 48, 204)}
RED, WHITE = np.array((176., 40., 34.)), np.array((216., 216., 208.))
FLOOR, TOP, LEAD = .40, 2.80, 3.22                                            # низ і верх кабіни, верх прохідного ізолятора


def textures():
    rng = np.random.default_rng(1717); n = lambda h, w, *s: noise(rng, h, w, *s)
    atlas, relief, gloss = np.full((SIZE, SIZE, 3), 90.0), np.zeros((SIZE, SIZE)), np.full((SIZE, SIZE), 30.0)
    mix = lambda a, b, t: a * (1 - t[..., None]) + np.asarray(b, float) * t[..., None]

    def put(name, c, height=0, gl=30.0): x, y, w, h = REGION[name]; atlas[y:y + h, x:x + w] = c; relief[y:y + h, x:x + w] = height; gloss[y:y + h, x:x + w] = gl

    def wear(c, h, w, rust=.30):                                             # вигоріла емаль, патьоки, іржа знизу
        yy = np.mgrid[0:h, 0:w][0] / h; c = c + (n(h, w, .8) * 3 + n(h, w, 24) * 7)[..., None]
        c = mix(c, (120, 112, 98), np.clip(n(h, w, 30, 2) * .13 + .03, 0, .3))
        return mix(c, (112, 66, 42), np.clip(n(h, w, 6, 3) * .30 - .62 + rust * yy ** 3, 0, .7))

    def wall(w, h, door):
        yy, xx = np.mgrid[0:h, 0:w]; s = h / 2.4; base = np.where((np.abs(yy / h - .5) < 1 / 6)[..., None], WHITE, RED); c = wear(base, h, w)
        seam = (xx % (1.0 * s) < 1.6); c = mix(c, (70, 60, 56), seam * .45); r = seam * -1.2; frame = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)) < 5; c = mix(c, (96, 34, 30), frame * .4)
        if door:                                                             # двері 0.8 x 1.8 м, решітка вентиляції, щиток введення
            x0, x1, y0 = int(4.35 * s), int(5.15 * s), int(.42 * s); d = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy < h - int(.12 * s)); e = d & ~((xx > x0 + 3) & (xx < x1 - 3) & (yy > y0 + 3) & (yy < h - int(.12 * s) - 4))
            c = mix(c, (52, 40, 38), e * .75); r = r - e * 1.5; k = (np.abs(xx - x0 - 14) < 4) & (np.abs(yy - h * .56) < 13); c = mix(c, (40, 40, 40), k * .9)
            g = (np.abs(xx - 1.2 * s) < .33 * s) & (np.abs(yy - .62 * s) < .2 * s); c = mix(c, (58, 56, 54), g * np.where(yy % 9 < 4, .9, .45)); r = r + g * (yy % 9 < 4) * -1.5
            b = (np.abs(xx - 2.9 * s) < .2 * s) & (np.abs(yy - 1.45 * s) < .27 * s); c = mix(c, (132, 136, 132), b * .9); r = r + b * 1.5
        else:
            for q in (1.5, 4.5):
                g = (np.abs(xx - q * s) < .28 * s) & (np.abs(yy - .55 * s) < .17 * s); c = mix(c, (58, 56, 54), g * np.where(yy % 9 < 4, .9, .45))
        return c, r + n(h, w, 1.5) * .06
    put('side', *wall(1024, 410, True)); put('back', *wall(1024, 410, False)); put('end', *wall(204, 204, False))
    flat = lambda colour, name, rust: put(name, wear(np.full((204, REGION[name][2], 3), np.asarray(colour, float)), 204, REGION[name][2], rust))
    flat((150, 148, 142), 'roof', .1); flat(RED, 'red', .15); flat(WHITE, 'white', .15); flat((142, 144, 142), 'steel', .25); flat((58, 56, 54), 'dark', 0); flat((134, 110, 80), 'wood', 0)
    put('concrete', np.array((148., 145., 136.)) + (n(204, 128, .8) * 5 + n(204, 128, 18) * 8)[..., None], n(204, 128, 2) * .2, 20)
    Image.fromarray(atlas.clip(0, 255).astype(np.uint8)).save(texture_path('ndb_site.png'), optimize=True)
    Image.fromarray(normal_map(relief, gloss), 'RGBA').resize((SIZE // 2, SIZE // 2), Image.BOX).save(texture_path('ndb_site_NML.png'), optimize=True)


def uv(name, u, v):
    x, y, w, h = REGION[name]; u, v = min(max(u, 0), 1), min(max(v, 0), 1)
    return (x + 1.5 + u * (w - 3)) / SIZE, 1 - (y + h - 1.5 - v * (h - 3)) / SIZE


def tri(a): return abs((a + 1) % 2 - 1)                                       # дзеркальний повтор


def skin(name, shift=0.0): return lambda f, p: uv(name, tri((p[0] if f in 'nstb' else p[1]) / 1.5 + shift), tri((p[2] if f in 'nsew' else p[1]) / 2 + shift))


def rope(m, a, b, width, name='dark'):
    """Провід: тригранник без торців."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = (b - a) / np.linalg.norm(b - a); s = np.cross(d, (0, 0, 1.) if abs(d[2]) < .9 else (1., 0, 0)); s /= np.linalg.norm(s); t = np.cross(s, d)
    c = [(s * math.cos(q) + t * math.sin(q)) * width / 2 for q in (math.pi / 2, math.pi * 7 / 6, math.pi * 11 / 6)]
    for i in range(3): p, q = c[i], c[(i + 1) % 3]; face(m, [a + p, a + q, b + q, b + p], [uv(name, .2, .1), uv(name, .8, .1), uv(name, .8, .9), uv(name, .2, .9)], p + q)


def insulator(m, x, y, z, along):
    """Ланцюжок ізоляторів уздовж проводу: три тарілки."""
    for k in range(3): p = np.array((x, y, z)) + np.asarray(along, float) * (k - 1) * .16; m.box(p[0] - .05, p[0] + .05, p[1] - .06, p[1] + .06, p[2] - .06, p[2] + .06, lambda f, q: uv('white', .5, .5))


def mast(m, x, height, section, radius, tiers, stake, sides, near):
    """Щогла з колін; смуги червоні й білі, верхня червона. Відтяжки навхрест: вздовж антени й поперек."""
    count = round(height / section)
    for k in range(count): name = 'red' if (count - k) % 2 else 'white'; m.cyl(x, 0, k * section, (k + 1) * section, radius, lambda u, v, t=name: uv(t, tri(u * 2), v), (lambda u, v, t=name: uv(t, .5, .5)) if k == count - 1 else None, N=sides)
    m.box(x - .35, x + .35, -.35, .35, -.10, .06, skin('concrete'), 'nsewt')
    if not near: return
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        foot = (x + dx * stake, dy * stake, .12); m.box(foot[0] - .05, foot[0] + .05, foot[1] - .05, foot[1] + .05, -.1, .22, skin('steel'), 'nsewt')
        for z in tiers: rope(m, (x + dx * radius, dy * radius, z - .05), foot, .022)
    for z in tiers: m.cyl(x, 0, z - .09, z - .02, radius * 1.7, lambda u, v: uv('steel', u, v), lambda u, v: uv('steel', .5, .5), N=sides)


def antenna(height, spacing, sheet, sag, near):
    m = Mesh(); tall = height > 10; half = sheet / 2; top = height - .15
    for x in (-spacing / 2, spacing / 2): mast(m, x, height, 2.0 if tall else 1.0, .06 if tall else .045, (4, 8, 12, 16, 20) if tall else (4.8,), 10.0 if tall else 3.5, 8 if near else 4, near)
    z = lambda x: top - .10 - sag * (1 - (x / half) ** 2)
    if near:
        xs = np.linspace(-half, half, 13)
        for y in (-.5, 0, .5):
            for a, b in zip(xs, xs[1:]): rope(m, (a, y, z(a)), (b, y, z(b)), .025)
            for s in (-1, 1): rope(m, (s * half, y, z(half)), (s * (spacing / 2 - .06), 0, top), .025)
            rope(m, (0, y, z(0)), (0, 0, z(0) - min(1.2, (z(0) - LEAD) * .5)), .025)
        for s in (-1, 1): insulator(m, s * (half + .5 * (spacing / 2 - half)), 0, (z(half) + top) / 2, (1, 0, 0))
        for x in (-half, -half / 2, 0, half / 2, half): m.box(x - .03, x + .03, -.6, .6, z(x) - .03, z(x) + .03, skin('wood'))
        rope(m, (0, 0, z(0) - min(1.2, (z(0) - LEAD) * .5)), (0, 0, LEAD), .03)
        if tall:
            for x in (-spacing / 2, spacing / 2): m.cyl(x, 0, height, height + .22, .07, lambda u, v: uv('red', u, v), lambda u, v: uv('red', .5, .5), N=8)
    return m


def cabin(near):
    m = Mesh(); L, W = 3.0, 1.2
    def tex(f, p):
        v = (p[2] - FLOOR) / (TOP - FLOOR)
        if f in 'ns': return uv('side' if f == 's' else 'back', (p[0] + L) / (2 * L) if f == 's' else (L - p[0]) / (2 * L), v)
        return uv('end', (p[1] + W) / (2 * W), v) if f in 'ew' else uv('roof', (p[0] + L) / (2 * L), (p[1] + W) / (2 * W)) if f == 't' else uv('dark', .5, .5)
    m.box(-L, L, -W, W, FLOOR, TOP, tex, 'nsewtb')
    for x in (-2.4, 0, 2.4): m.box(x - .2, x + .2, -W + .02, W - .02, -.15, FLOOR, skin('concrete', x), 'nsew')
    if not near: return m
    e = .03                                                                  # обв'язка даху
    for y0, y1 in ((-W - e, -W + .05), (W - .05, W + e)): m.box(-L - e, L + e, y0, y1, TOP - .05, TOP + .05, skin('red'))
    for x0, x1 in ((-L - e, -L + .05), (L - .05, L + e)): m.box(x0, x1, -W + .05, W - .05, TOP - .05, TOP + .05, skin('red'))
    m.cyl(0, 0, TOP, TOP + .06, .20, lambda u, v: uv('steel', u, v), lambda u, v: uv('steel', .5, .5), N=12)
    for k in range(4): m.cyl(0, 0, TOP + .06 + k * .08, TOP + .14 + k * .08, .11, lambda u, v: uv('white', u, v), lambda u, v: uv('white', .5, .5), N=12, r1=.05)
    m.cyl(0, 0, TOP + .36, LEAD + .02, .02, lambda u, v: uv('steel', u, v), lambda u, v: uv('steel', .5, .5), N=6)
    for x in (-2.2, 1.9):                                                    # грибки вентиляції
        m.cyl(x, .5, TOP, TOP + .22, .09, lambda u, v: uv('steel', u, v), None, N=10, caps=False); m.cyl(x, .5, TOP + .22, TOP + .32, .19, lambda u, v: uv('steel', u, v), lambda u, v: uv('steel', .5, .5), N=10, r1=.05)
    for k, (d, z) in enumerate(((.62, .0), (.34, .20))): m.box(1.33, 2.17, -W - d, -W - d + .30 + .02 * (1 - k), z + .14, z + .20, skin('steel', k), 'nsewtb')     # приставні сходи
    for x in (1.33, 2.13): m.box(x, x + .04, -W - .62, -W - .01, -.05, .14, skin('steel'), 'nsew'); m.box(x, x + .04, -W - .34, -W - .01, .14, .34, skin('steel'), 'nsew')
    return m


def marker(near):
    m = Mesh(); sides = 10 if near else 4
    levels = [(0, .72, 'white'), (.72, 2.28, 'red'), (2.28, 2.79, 'white'), (2.79, 3.32, 'red'), (3.32, 3.84, 'white'), (3.84, 4.35, 'red'), (4.35, 4.85, 'white')]
    for k, (a, b, t) in enumerate(levels): r = .045 if b <= 3.32 else .032; m.cyl(0, 0, a, b, r, lambda u, v, t=t: uv(t, tri(u * 2), v), (lambda u, v, t=t: uv(t, .5, .5)) if k in (3, 6) else None, N=sides)
    m.box(-.9, .9, -.9, .9, -.15, .05, skin('concrete'), 'nsewt'); m.box(-.22, .22, -.22, .22, .05, .08, skin('white'), 'nsewt')
    for z in (2.97, 3.47, 4.80):                                             # контрольний вібратор, рефлектор, верхній вібратор
        if near: m.box(-.05, .05, -.07, .07, z - .06, z + .06, skin('dark')); m.bar((.06, -1, z), (.06, 1, z), .025, lambda t, s: uv('red', s, t / 2))
        else: m.bar((.06, -1, z), (.06, 1, z), .03, uv('red', .5, .5))
    m.box(.04, .24, -.17, .17, 1.30, 1.72, skin('white'))                    # шафа передавача
    if near:
        for q in (90, 210, 330): a = math.radians(q); f = (2.3 * math.cos(a), 2.3 * math.sin(a), .05); rope(m, (0, 0, 2.76), f, .025, 'white'); m.box(f[0] - .12, f[0] + .12, f[1] - .12, f[1] + .12, -.1, .07, skin('concrete'), 'nsewt')
    return m


if __name__ == '__main__':
    textures()
    beacon = lambda *xs: ['LIGHT_NAMED\tobs_red_night %g 20.32 0' % x for x in xs]
    for name, make, split, end, attrs in (('ndb_antenna_20m', lambda n: antenna(20, 75, 70, 1.5, n), 450, 5000, beacon(-37.5, 37.5)), ('ndb_antenna_5m', lambda n: antenna(5, 55, 50, .35, n), 300, 1500, []),
                                          ('ndb_cabin', cabin, 250, 3000, []), ('marker_beacon_mast', marker, 250, 1500, [])):
        near, far = make(True), make(False)
        write_obj8(object_path('navaids/%s.obj' % name), [(0, split, [(near, attrs)]), (split, end, [(far, attrs)])], '../../textures/ndb_site.png', '../../textures/ndb_site_NML.png')
        p = np.array([v for t in near.tris for v, _, _ in t]); print(name, len(near.tris), len(far.tris), 'tris', np.round(p.min(0), 2), np.round(p.max(0), 2))
