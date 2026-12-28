"""Старт аероклубу: посадкове «Т», межові прапорці, вітровказ-конус і вітровий прапор на жердині, стартовий столик.

ГОСТ 25269-82 «Дневная маркировка грунтовых аэродромов» (https://dnaop.com/html/65447/):
«Т» - два полотнища 5 x 1 м, білі, червоні або чорні, ліворуч за напрямом посадки, 3-15 м від краю ГЗПС і 50-200 м від її початку;
межові прапорці білі, червоні або чорні через 50 м; смуги конуса 0.2 м, крайні червоні; на тимчасових полях прапор 1 x 0.75 м.
Конус - за черт. 10: 1,0 м, 0,5 -> 0,2 м, п'ять смуг. Припущення: жердини 5 та 3 м; прапорець 0.5 x 0.4 м на древку 1 м; столик, лави й навіс типові, без фото.
Конус і вітровий прапор повертає вітер, тому їхній курс у WED не має значення. «Т» при курсі 0 - посадка на північ.
Осі: x схід, y північ, z вгору. Запуск: python make_flying_start.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

S = 1024
REGION = {'white': (0, 0, 1024, 192), 'red': (0, 192, 1024, 192), 'sock': (0, 384, 512, 256), 'wood': (512, 384, 512, 256),
          'tarp': (0, 640, 384, 384), 'metal': (384, 640, 128, 128), 'dark': (512, 640, 128, 128), 'paper': (640, 640, 128, 128)}
CONE, R0, R1, STRIPE = 1.0, .25, .10, .2
PSI = ['ANIM_begin', 'ANIM_rotate\t0 1 0\t0 1\t0 1\tsim/graphics/animation/draw_object_psi',        # як вітровказ на дахах X-Plane:
       'ANIM_rotate\t0 -1 0\t0 1\t0 1\tsim/graphics/animation/windsock_psi']                        # курс об'єкта компенсовано


def textures():
    rng = np.random.default_rng(25); n = lambda h, w, *s: noise(rng, h, w, *s)
    atlas, relief = np.full((S, S, 3), 90.0), np.zeros((S, S))

    def put(name, c, height): x, y, w, h = REGION[name]; atlas[y:y + h, x:x + w] = c; relief[y:y + h, x:x + w] = height

    def cloth(name, colour, dirt):                                           # складки, кромка, бруд від трави
        _, _, w, h = REGION[name]; folds = n(h, w, 14, 30) * .6 + n(h, w, 5, 9) * .4; y, x = np.mgrid[0:h, 0:w]
        hem = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y))
        c = np.array(colour, float) * (1 + .045 * folds + .015 * n(h, w, .7))[..., None]
        soil = np.clip(n(h, w, 22) * .14 + n(h, w, 5) * .07 - .02, 0, .3)[..., None] * dirt; c = c * (1 - soil) + np.array((104, 98, 70)) * soil
        put(name, c * np.where((hem > 5) & (hem < 8), .86, 1)[..., None], folds * 1.6)
    cloth('white', (222, 220, 210), 1); cloth('red', (176, 38, 34), .7); cloth('tarp', (88, 98, 70), .6)
    _, _, w, h = REGION['sock']; band = (np.arange(w) / w * CONE / STRIPE).astype(int) % 2 == 0
    c = np.where(band[None, :, None], (188., 44., 36.), (220., 217., 206.)) * np.ones((h, 1, 1))
    put('sock', c * (1 + .04 * n(h, w, 12, 5) + .015 * n(h, w, .7))[..., None], n(h, w, 12, 5) * .8)
    _, _, w, h = REGION['wood']; y = np.arange(h); board = y // 64; gap = (y % 64 < 2)[:, None, None]
    grain = n(h, w, .8, 60) * .6 + n(h, w, 3, 90) * .5; tone = np.array((0, -9, 7, -4))[board][:, None, None]
    c = np.array((139., 118., 91.)) + tone + grain[..., None] * np.array((10, 10, 9)); put('wood', np.where(gap, c * .35, c), grain * .5 - gap[..., 0] * 2)
    put('metal', np.array((128., 130., 128.)) + (n(128, 128, 1) * 4 + n(128, 128, 14) * 6)[..., None], 0); put('dark', np.array((38., 40., 40.)) + (n(128, 128, 1) * 2)[..., None], 0)
    y, x = np.mgrid[0:128, 0:128]; line = ((y % 10 < 1) & (x > 6) & (x < 122)) | ((x % 24 < 1) & (y > 10))
    put('paper', np.where(line[..., None], (150., 158., 172.), (228., 226., 216.)), 0)
    gloss = np.full((S, S), 20.0); x, y, w, h = REGION['metal']; gloss[y:y + h, x:x + w] = 110
    Image.fromarray(atlas.clip(0, 255).astype(np.uint8)).save(texture_path('flying_start.png'), optimize=True)
    Image.fromarray(normal_map(relief, gloss), 'RGBA').resize((S // 2, S // 2), Image.BOX).save(texture_path('flying_start_NML.png'), optimize=True)


def uv(name, u, v):
    x, y, w, h = REGION[name]; u, v = min(max(u, 0), 1), min(max(v, 0), 1)
    return (x + 1.5 + u * (w - 3)) / S, 1 - (y + h - 1.5 - v * (h - 3)) / S


def two_sided(m, p, t): m.quad(*p, *t); m.quad(*p[::-1], *t[::-1])


def plank(m, a, b, w, h, row=0):
    """Дошка вздовж a-b: волокно йде за довжиною, рядок дощок у текстурі - row."""
    size = math.dist(a, b) / 2.6; m.bar(a, b, w, lambda t, s: uv('wood', t / math.dist(a, b) * size, (row % 4 + .12 + .7 * abs(1 - 2 * s)) / 4), h)


def pole(m, r0, r1, z1, name='wood', n=8):
    m.cyl(0, 0, -.3, z1, r0, lambda u, v: uv(name, v, .03 + .19 * abs(1 - 2 * u)), lambda u, v: uv(name, .5, .1), n, r1)


def landing_t(colour):
    cloth, pegs = Mesh(), Mesh()
    for x0, x1, y0, y1, along in ((-2.5, 2.5, 4, 5, True), (-.5, .5, -1, 4, False)):      # перекладина - дальній край за посадкою
        q = [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]
        cloth.quad(*q, *([uv(colour, 0, 0), uv(colour, 1, 0), uv(colour, 1, 1), uv(colour, 0, 1)] if along else [uv(colour, 0, 1), uv(colour, 0, 0), uv(colour, 1, 0), uv(colour, 1, 1)]))
        for x in (x0 + .06, x1 - .06):
            for y in (y0 + .06, y1 - .06): pegs.bar((x, y, -.05), (x, y, .07), .035, uv('metal', .5, .5))
    cloth, pegs = cloth.transformed(0, (0, -2, 0)), pegs.transformed(0, (0, -2, 0))        # нуль об'єкта - середина «Т»
    drape = ['ATTR_draped']
    return [(0, 400, [(cloth, drape), (pegs, ['ATTR_no_draped'])])], ['TEXTURE_DRAPED\t../../textures/flying_start.png', 'TEXTURE_DRAPED_NORMAL\t1 ../../textures/flying_start_NML.png', 'ATTR_LOD_draped\t4000', 'ATTR_layer_group_draped\tmarkings\t1']


def flag_cloth(m, colour, length, height, z1, wave, start=0.0, cells=6):
    """Полотнище від древка на південь; wave - розмах хвилі, росте до вільного краю."""
    p = lambda i: (wave * (i / cells) * math.sin(i / cells * 7.5), -(start + length * i / cells * .97), z1 - .10 * length * (i / cells) ** 2)
    for i in range(cells):
        a, b = p(i), p(i + 1); u0, u1 = i / cells * length / 5, (i + 1) / cells * length / 5
        nn = [np.array((1., (p(min(j + 1, cells))[0] - p(max(j - 1, 0))[0]) / (length * .97 / cells * (min(j + 1, cells) - max(j - 1, 0))), 0)) for j in (i, i + 1)]; nn = [v / np.linalg.norm(v) for v in nn]
        P = [np.array(q, float) for q in ((a[0], a[1], a[2] - height), (b[0], b[1], b[2] - height), b, a)]; U = [uv(colour, u0, 0), uv(colour, u1, 0), uv(colour, u1, height), uv(colour, u0, height)]; N = [nn[0], nn[1], nn[1], nn[0]]
        for t in ((0, 1, 2), (0, 2, 3)):                                                       # гладкі нормалі: складки без граней
            f = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]]); o = t if f[0] > 0 else t[::-1]; m.tris.append(tuple((P[k], N[k], U[k]) for k in o)); m.tris.append(tuple((P[k], -N[k], U[k]) for k in o[::-1]))


def boundary_flag(colour):
    near, far = Mesh(), Mesh()
    for m, cells, n in ((near, 16, 12), (far, 1, 3)): pole(m, .012, .010, 1.0, n=n); flag_cloth(m, colour, .5, .4, .98, .05, .008, cells)
    return [(near, 0, 150), (far, 150, 1200)], []


def wind_flag(colour):
    """Прапор 1 x 0.75 м: за вітру розгорнутий, у штиль звисає складками."""
    lods = []
    for a, b, cells in ((0, 300, 20), (300, 2000, 2)):
        fly, calm, mast = Mesh(), Mesh(), Mesh(); flag_cloth(fly, colour, 1, .75, 2.98, .10, .02, cells); k = 7 if a == 0 else 2
        x = lambda i: .05 * (-1) ** i * (1 if 0 < i < k else .2)
        for i in range(k):
            y0, y1 = -.02 - .24 * i / k, -.02 - .24 * (i + 1) / k; drop = lambda i: 2.98 - .55 * i / k
            two_sided(calm, [(x(i), y0, drop(i) - .75), (x(i + 1), y1, drop(i + 1) - .75), (x(i + 1), y1, drop(i + 1)), (x(i), y0, drop(i))], [uv(colour, i / k / 5, 0), uv(colour, (i + 1) / k / 5, 0), uv(colour, (i + 1) / k / 5, .75), uv(colour, i / k / 5, .75)])
        pole(mast, .025, .018, 3.05, n=14 if a == 0 else 4); the = 'sim/graphics/animation/windsock_the'
        lods.append((a, b, [(fly, PSI + ['ANIM_begin', 'ANIM_hide\t-25 100\t' + the]), (calm, ['ANIM_end', 'ANIM_begin', 'ANIM_hide\t-200 -25\t' + the]), (mast, ['ANIM_end', 'ANIM_end'])]))
    return lods, []


def windsock(bend=0.0):
    """Конус: перша секція на обручах, далі шарніри, що гнуться за windsock_the (-90 сильний вітер, 0 штиль).
    bend - лише для превью: кут кожного шарніра, градуси."""
    H, top, lods = 5.0, 5.0 - R0 - .08, []
    joints = [.2, .4, .6, .75, .88]; ends = joints + [CONE]; rad = lambda d: R0 + (R1 - R0) * d / CONE
    for lo, hi, n in ((0, 400, 28), (400, 3000, 6)):
        parts, matrix = [], lambda p: p
        for i, (d0, d1) in enumerate(zip([0] + joints, ends)):
            m = Mesh(); a = max(d0 - (.05 if i else 0), 0); ra, rb = rad(a) - (.004 if i else 0), rad(d1)
            for k in range(n):
                t0, t1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n; P = lambda d, r, t: np.array((r * math.sin(t), -(.1 + d), top - r * math.cos(t))); N = lambda t: np.array((math.sin(t), 0, -math.cos(t)))
                q = [P(a, ra, t0), P(a, ra, t1), P(d1, rb, t1), P(d1, rb, t0)]; ns = [N(t0), N(t1), N(t1), N(t0)]
                w = [uv('sock', d / CONE, t / 2 / math.pi) for d, t in ((a, t0), (a, t1), (d1, t1), (d1, t0))]
                for tri in ((0, 1, 2), (0, 2, 3)):
                    s = 1 if np.dot(np.cross(q[tri[1]] - q[tri[0]], q[tri[2]] - q[tri[0]]), ns[tri[0]]) > 0 else -1
                    m.tris.append(tuple((q[j], ns[j], w[j]) for j in tri[::s])); m.tris.append(tuple((q[j], -ns[j], w[j]) for j in tri[::-s]))
            if i == 0 and lo == 0:
                for d in (0, .2):                                            # обручі й тяги до вертлюга
                    c = [P(d, rad(d) + .006, 2 * math.pi * k / n) for k in range(n + 1)]
                    for u, v in zip(c, c[1:]): m.bar(u, v, .014, uv('metal', .5, .5))
                for t in (0, math.pi): m.bar(P(0, R0, t), P(.2, rad(.2), t), .012, uv('metal', .5, .5)); m.bar((0, 0, top - R0 * math.cos(t)), P(0, R0, t), .02, uv('metal', .5, .5))
            if i == 0: m.bar((0, 0, top - R0 - .05), (0, 0, top + R0 + .03), .04, uv('metal', .4, .4))
            if bend and i:                                                   # превью: ті самі шарніри, що їх зробить X-Plane
                c, s = math.cos(math.radians(bend)), math.sin(math.radians(bend)); y0 = -(.1 + d0); prev = matrix
                matrix = lambda p, prev=prev, y0=y0: prev(np.array((p[0], y0 + (p[1] - y0) * c - (p[2] - top) * s, top + (p[1] - y0) * s + (p[2] - top) * c)))
            if bend: m.tris = [tuple((matrix(p), nn, t) for p, nn, t in tri) for tri in m.tris]
            z = .1 + d0; attr = PSI if i == 0 else ['ANIM_begin', 'ANIM_trans\t0 %.3f %.3f\t0 %.3f %.3f\t0 0\tnone' % (top, z, top, z),
                'ANIM_rotate\t1 0 0\t0 %g\t-90 0\tsim/graphics/animation/windsock_the' % (17 if i < 5 else 14), 'ANIM_trans\t0 %.3f %.3f\t0 %.3f %.3f\t0 0\tnone' % (-top, -z, -top, -z)]
            parts.append((m, attr))
        mast = Mesh(); pole(mast, .055, .035, top - R0 - .04, n=16 if lo == 0 else 5)
        if lo == 0:                                                          # відтяжки на кілках
            for k in range(3):
                t = math.radians(30 + 120 * k); g = (2.2 * math.cos(t), 2.2 * math.sin(t)); mast.bar((0, 0, 3.4), (*g, .05), .008, uv('dark', .5, .5)); mast.bar((*g, -.1), (*g, .15), .04, uv('wood', .3, .1))
        parts.append((mast, ['ANIM_end'] * (len(joints) + 1))); lods.append((lo, hi, parts))
    return lods, []


def table(m, detail):
    for i in range(5): plank(m, (-.9, -.28 + .14 * i, .74), (.9, -.28 + .14 * i, .74), .135, .03, i)
    for x in (-.7, .7):
        plank(m, (x, -.33, 0), (x, .22, .70), .05, .09, 1); plank(m, (x + .05, .33, 0), (x + .05, -.22, .70), .05, .09, 2); plank(m, (x, -.3, .70), (x, .3, .70), .05, .05, 3)
    for y in (-.75, .75):
        for d in (-.075, .075): plank(m, (-.9, y + d, .44), (.9, y + d, .44), .14, .035, 2)
        for x in (-.65, .65):
            for d in (-.1, .1): plank(m, (x, y + d, 0), (x, y + d, .42), .05, .05, 1)
    if detail:                                                               # журнал, планова таблиця, рація, бінокль
        z = .757
        for x, y, a, b, r in ((-.35, -.08, .30, .42, 8), (-.02, .06, .42, .30, -5)):
            p = Mesh(); p.box(-a / 2, a / 2, -b / 2, b / 2, 0, .012, lambda f, q: uv('paper', q[0] / a + .5, q[1] / b + .5), 'nsewt'); m.extend(p.transformed(r, (x, y, z)))
        dark = lambda f, q: uv('dark', .5, .5); m.box(.42, .70, -.02, .16, z, z + .14, dark, 'nsewt'); m.bar((.66, .13, z + .14), (.66, .13, z + .75), .008, uv('metal', .5, .5))
        m.box(.48, .64, -.026, -.02, z + .03, z + .11, lambda f, q: uv('metal', .5, .5), 's')
        m.box(.20, .32, -.16, -.03, z, z + .06, dark, 'nsewt')


def start_table(canopy):
    near, far = Mesh(), Mesh(); table(near, True)
    far.box(-.9, .9, -.35, .35, .70, .755, lambda f, p: uv('wood', (p[0] + .9) / 2.6, .1))
    for y in (-.75, .75): far.box(-.9, .9, y - .14, y + .14, .40, .455, lambda f, p: uv('wood', (p[0] + .9) / 2.6, .1))
    for m in (near, far) if canopy else ():                                  # брезент 3.4 x 2.8 м на шести жердинах
        for x in (-1.6, 0, 1.6):
            for y in (-1.3, 1.3):
                m.bar((x, y, -.2), (x, y, 2.1), .045, lambda z, s: uv('wood', z / 2.6, .03 + .19 * abs(1 - 2 * s)))
        for x in (-1.6, 0, 1.6):
            for s in (-1, 1): m.bar((x, s * 1.3, 2.05), (x, 0, 2.39), .035, uv('wood', .3, .1))
        ys = [(-1.42, 1.93), (-1.36, 2.13), (-.68, 2.28), (0, 2.485), (.68, 2.28), (1.36, 2.13), (1.42, 1.93)]; xs = [-1.7, -.8, 0, .8, 1.7]
        sag = lambda x, y: -.05 * (1 if abs(x) == .8 else 0) * (1 if abs(y) < 1.3 else .4)
        for x0, x1 in zip(xs, xs[1:]):
            for (y0, z0), (y1, z1) in zip(ys, ys[1:]):
                two_sided(m, [(x0, y0, z0 + sag(x0, y0)), (x1, y0, z0 + sag(x1, y0)), (x1, y1, z1 + sag(x1, y1)), (x0, y1, z1 + sag(x0, y1))], [uv('tarp', (a + 1.7) / 3.4, (b + 1.42) / 2.84) for a, b in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
    return [(near, 0, 120), (far, 120, 900)], []


def save(name, made):
    lods, header = made; print(name, write_obj8(object_path('flying_start/%s.obj' % name), lods, '../../textures/flying_start.png', '../../textures/flying_start_NML.png', extra_header=header)[1], 'tris')


if __name__ == '__main__':
    textures()
    for colour in ('white', 'red'): save('landing_t_' + colour, landing_t(colour)); save('boundary_flag_' + colour, boundary_flag(colour)); save('wind_flag_' + colour, wind_flag(colour))
    save('windsock_pole_5m', windsock()); save('table_with_benches', start_table(False)); save('table_under_canopy', start_table(True))
