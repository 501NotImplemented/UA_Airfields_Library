"""Знаки денного маркування ґрунтового аеродрому (flying_start/sign_*) за рисунками ГОСТ 25269-82; «Т», конус і прапорці - у make_flying_start.py.

Розміри з рисунків стандарту (скани сторінок 2-9, files.stroyinf.ru, документ 21765; текст - https://dnaop.com/html/65447/):
черт. 1 - знак центру ГЗПС: жовте коло 1,4 м під 45 градусів, нижній край на землі, стійка ззаду; черт. 3 - зона приземлення: призма 3,0 м, сторона 0,9 м,
бік до посадки білий, протилежний червоний (п. 2.4); черт. 5 - вхідний знак: призма 4,9 м, основа 1,2 м, висота 1,0 м, 7 смуг по 0,7 м, крайні чорні;
черт. 6 - межі КПБ: щит 1,2 x 1,2 м, верх на 1,4 м, на червоному біла діагональ знизу зліва вгору вправо (катети червоних трикутників 0,8 м),
або призма 1,5 м зі стороною 0,7 м, п'ять смуг по 0,3 м, крайні червоні; черт. 7 - денний орієнтир: рівносторонній трикутник 3,0 м під 45 градусів, смуги-кутники
0,4 червона, 0,3 чорна, 0,4 червона, 0,3 чорна, 0,1 червона по основі від краю, стійки на чвертях довжини; черт. 11 - небезпечні місця: призма 3,0 м, сторона 0,6 м,
шахівниця 0,3 м; п. 2.6-2.7 - осьовий знак КПБ: білий рівносторонній трикутник зі щебеню 3 м урівень із ґрунтом.
Припущення (стандарт матеріалу не задає): дошки 25 мм на брусках, сталевий диск знака центру, переріз стійок; вершина осьового трикутника - у бік посадки.
Осі: x схід, y північ, z вгору; при курсі 0 посадка на північ, тобто лице знака дивиться на південь. *_old - ті самі знаки з облупленою фарбою.
Запуск: python make_runway_signs.py [тека]"""
import math

import numpy as np

import make_skp11 as Z
from asset_kit import DUST, MOSS, RUST, Kit, face, turn
from make_stand_equipment import pipe
from library_paths import object_path
from xpobj import Mesh, write_obj8

RED, WHITE, BLACK, YELLOW, TIMBER = (172, 34, 30), (222, 221, 212), (34, 34, 34), (222, 178, 32), np.array((139., 126, 108))
REG = {'thr': (0, 0, 1470, 350), 'circ': (1480, 0, 420, 420), 'tdw': (0, 360, 900, 270), 'tdr': (0, 640, 900, 270), 'land': (910, 430, 900, 780), 'chk': (0, 920, 900, 180),
       'kpbp': (0, 1110, 450, 210), 'board': (460, 1110, 360, 360), 'back': (0, 1480, 900, 200), 'wood': (0, 1690, 900, 64), 'metal': (0, 1760, 300, 64), 'eblack': (910, 1220, 200, 180),
       'ered': (910, 1410, 200, 180), 'ewhite': (1120, 1220, 190, 180), 'gravel': (1320, 1220, 700, 610)}
UP = np.array([0, 0, 1.])


def kit(old):
    k = Kit('runway_signs' + '_old' * old, REG, 2048, 2048, ('wood', 'metal'), 27); rng = k.rng
    chip, dust, fade = (.62, .16, .30) if old else (1.75, .05, .08)
    def base(n, c, g=45): k.cut(k.rgb, n)[:] = np.asarray(c, float); k.cut(k.gloss, n)[:] = g
    def pattern(n, fn): k.draw(n, fn)
    base('thr', BLACK); pattern('thr', lambda d, w, h: [d.rectangle([i * w / 7, 0, (i + 1) * w / 7, h], fill=RED) for i in (1, 3, 5)])
    base('kpbp', RED); pattern('kpbp', lambda d, w, h: [d.rectangle([i * w / 5, 0, (i + 1) * w / 5, h], fill=WHITE) for i in (1, 3)])
    base('chk', WHITE); pattern('chk', lambda d, w, h: [d.rectangle([i * w / 10, j * h / 2, (i + 1) * w / 10, (j + 1) * h / 2], fill=RED) for i in range(10) for j in range(2) if (i + j) % 2])
    base('board', WHITE); pattern('board', lambda d, w, h: (d.polygon([(0, 0), (w * 2 / 3, 0), (0, h * 2 / 3)], fill=RED), d.polygon([(w, h), (w, h / 3), (w / 3, h)], fill=RED)))
    base('land', RED)                                                                        # кутники: межі паралельні бічним сторонам
    pattern('land', lambda d, w, h: [d.polygon([(w * a / 3, h), (w / 2, h - h * (3 - 2 * a) / 3), (w * (3 - a) / 3, h)], fill=c) for a, c in ((.4, BLACK), (.7, RED), (1.1, BLACK), (1.4, RED))])
    for n, c in (('tdw', WHITE), ('tdr', RED), ('eblack', BLACK), ('ered', RED), ('ewhite', WHITE)): base(n, c)
    planks = {'thr': 8, 'tdw': 6, 'tdr': 6, 'chk': 4, 'kpbp': 5, 'board': 8, 'land': 18, 'eblack': 6, 'ered': 6, 'ewhite': 6}
    for n, nb in planks.items():                                                             # фарба по дошках: волокно, цвяхи, вигоряння, облуплення до сірого дерева
        x, y, w, h = REG[n]; i = np.minimum((np.arange(h) * nb // h), nb - 1); s = k.cut(k.rgb, n); g = k.n(n, .8, 34); e = np.abs(((np.arange(h) * nb / h + .5) % 1) - .5) * h / nb
        s[:] = s * (1 - fade) + (s.mean(2, keepdims=True) * .55 + np.array((150., 146, 138)) * .45) * fade; s[:] *= (1 + rng.normal(0, .035, nb)[i][:, None] + g * .022 + k.n(n, 30) * .03)[..., None]
        near = np.exp(-e / 5)[:, None]; m = np.clip((k.n(n, 2, 7) * .5 + k.n(n, 8, 26) * .6 + k.n(n, 34) * .35 + near * .55 - chip) * 3.2, 0, 1)
        wood = TIMBER * (.88 + .1 * g + rng.normal(0, .06, nb)[i][:, None])[..., None]; edge = np.clip(m * 4, 0, 1) * np.clip((1 - m) * 4, 0, 1)
        s[:] = (s * (1 - m[..., None]) + wood * m[..., None]) * (1 - .25 * edge)[..., None]; k.cut(k.rel, n)[:] += g * (.18 + .3 * m) - m * 1.1; k.cut(k.gloss, n)[:] -= m * 28
        k.blend(n, np.clip(k.n(n, 26, 10) * .12 + dust, 0, .45), DUST); k.blend(n, np.clip(k.n(n, 40, 3) * .3 - .32, 0, .35), (84, 76, 62))
        low = np.clip(k.n(n, 12) * .22 + np.linspace(-1.5, .55 if old else .30, h)[:, None], 0, .7); k.blend(n, low if n not in ('land', 'board') else low * .4, DUST * .8 + MOSS * .2)
        for u in np.linspace(.03, .97, max(2, round(w / 260) + 1)):                            # цвяхи над брусками, під ними іржа
            for j in range(nb):
                for q in (.3, .7): px, py = x + int(u * w), y + int((j + q) * h / nb); k.rgb[py - 1:py + 2, px - 1:px + 2] = (92, 74, 62); k.rgb[py + 2:py + 8 + 8 * old, px - 1:px + 1] *= np.array((.90, .80, .72)) ** (1 + old); k.rel[py - 1:py + 1, px - 1:px + 1] += .8
    k.fill('circ', YELLOW, 85); m = np.clip((k.n('circ', 1.6) * .5 + k.n('circ', 9) * .8 - (.75 if old else 1.9)) * 2.4, 0, 1); k.blend('circ', m, RUST * (1 + .25 * np.clip(k.n('circ', 2)[..., None], -1, 1)))
    s = k.cut(k.rgb, 'circ'); s[:] = s * (1 - fade * .6) + np.array((206., 190, 130)) * fade * .6; k.blend('circ', np.clip(k.n('circ', 46, 3) * .4 - .35, 0, .5) * (1 + old), RUST); k.blend('circ', np.clip(k.n('circ', 20) * .1 + dust, 0, .4), DUST); k.cut(k.rel, 'circ')[:] -= m * .8; k.cut(k.gloss, 'circ')[:] -= m * 60
    for a in np.arange(24) * math.pi / 12: k.dot(1480 + 210 + int(196 * math.cos(a)), 210 + int(196 * math.sin(a)))
    k.wood('back', (133, 121, 103), 5); k.wood('wood', (126, 113, 95), 1); k.paint('metal', (118, 118, 112), 1.0 if old else 1.6, .14, 80, 60)
    k.fill('gravel', (206, 205, 198), 18); q = k.n('gravel', 1.6); r = k.n('gravel', 3.2); k.cut(k.rgb, 'gravel')[:] *= (1 + .13 * q + .08 * r + .05 * k.n('gravel', 22))[..., None]; k.blend('gravel', np.clip(-q * .5 - r * .3 - .35, 0, .8), (112, 106, 94)); k.blend('gravel', np.clip(k.n('gravel', 30) * .35 - .25, 0, .4), MOSS); k.cut(k.rel, 'gravel')[:] = q * 1.4 + r
    return k


def block(m, o, a, b, n, L, H, t, reg, u, v, edge=None):
    """дошка: лице L x H від кута o уздовж a і b, товщина t углиб від n; u, v - межі текстури лиця"""
    o, a, b, n = (np.asarray(q, float) for q in (o, a, b, n)); P = [o, o + a * L, o + a * L + b * H, o + b * H]; U = [(u[0], v[0]), (u[1], v[0]), (u[1], v[1]), (u[0], v[1])]; e = edge or reg
    face(m, P, n, [Z.uv(reg, *q) for q in U])
    if Z.LOW: return
    face(m, [p - n * t for p in P], -n, [Z.uv('back', min(q * L / 3, 1), .05 + .15 * r) for q, r in ((0, 0), (1, 0), (1, 1), (0, 1))])
    for i, w in ((0, -b), (1, a), (2, b), (3, -a)):
        p, q = P[i], P[(i + 1) % 4]; s, r = U[i], U[(i + 1) % 4]; face(m, [p, q, q - n * t, p - n * t], w, [Z.uv(e, *s), Z.uv(e, *r), Z.uv(e, *r), Z.uv(e, *s)])


def side(m, o, a, b, n, L, H, nb, reg, gap=.005, t=.025):
    """щит із nb дощок уздовж a; далекий LOD - одна площина"""
    nb = 1 if Z.LOW else nb; h = H / nb; j = np.random.default_rng(int(L * 100 + H * 10)).uniform(-.003, .003, nb)
    for i in range(nb): block(m, np.asarray(o, float) + np.asarray(b) * (i * h + gap / 2) + np.asarray(a) * (j[i] if not Z.LOW else 0) + np.asarray(n) * abs(j[i]) * .6, a, b, n, L, h - gap, t, reg, (0, 1), ((i + .03) / nb, (i + .97) / nb))


def prism(m, L, base, H, south, north, end, nb):
    """тригранна призма: два щити з дощок сходяться гребенем, торці зашиті дошками й заглиблені на 2 см, під ними бруски"""
    b = base / 2; S = math.hypot(b, H); x0, x1 = -L / 2, L / 2; z0 = .0 if Z.LOW else .012
    for s, reg in ((-1, south), (1, north)):
        a = np.array([-s, 0, 0.]); up = np.array([0, -s * b, H]) / S; n = np.array([0, s * H, b]) / S; side(m, (x1 if s > 0 else x0, s * b, z0), a, up, n, L, S - z0, nb, reg)
        if not Z.LOW: block(m, (x1 if s > 0 else x0, s * (b - .02), -.14), a, UP, (0, s, 0), L, .15, .03, 'wood', (0, 1), (.1, .9))      # брус-лежень, на схилі ховає щілину
    if not Z.LOW: block(m, (x0, -.022, H - .012 + .012), (1, 0, 0), (0, 1, 0), UP, L, .044, .012, 'metal', (0, 1), (.2, .8))                      # жерстяний гребінь
    ne = 1 if Z.LOW else max(4, nb - 2); i = 0 if Z.LOW else .02
    for x, s in ((x0 + i, -1), (x1 - i, 1)):
        for q in range(ne):
            za, zc = H * q / ne + (.004 if not Z.LOW else 0), H * (q + 1) / ne; wa, wc = (b - .012) * (1 - za / H), (b - .012) * (1 - zc / H); P = [(x, -wa, za), (x, wa, za), (x, wc, zc), (x, -wc, zc)]
            U = [(.5 + .5 * y / b, .02 + .96 * z / H) for _, y, z in P]; face(m, P, (s, 0, 0), [Z.uv(end, *u) for u in U])
            if not Z.LOW and q: face(m, [(x, -wa, za), (x, wa, za), (x - s * .02, wa, za), (x - s * .02, -wa, za)], (0, 0, -1), [Z.uv(end, .1, .5)] * 4)


def strut(m, a, b, w=.05, reg='wood'):
    """брусок між точками a і b"""
    a, b = np.asarray(a, float), np.asarray(b, float); m.bar(tuple(a), tuple(b), w, lambda t, s: Z.uv(reg, min(t / 3, 1), .15 + .7 * abs(1 - 2 * s)))


def touchdown(m): prism(m, 3.0, .9, .9 * math.sqrt(.75), 'tdw', 'tdr', 'ered', 6)
def threshold(m): prism(m, 4.9, 1.2, 1.0, 'thr', 'thr', 'eblack', 8)
def kpb_prism(m): prism(m, 1.5, .7, .7 * math.sqrt(.75), 'kpbp', 'kpbp', 'ered', 5)
def hazard(m): prism(m, 3.0, .6, .6 * math.sqrt(.75), 'chk', 'chk', 'ewhite', 4)


def kpb_board(m):
    """щит 1,2 x 1,2 м на двох стійках, верх на 1,4 м; лице на південь"""
    side(m, (-.6, -.025, .2), (1, 0, 0), UP, (0, -1, 0), 1.2, 1.2, 8, 'board')
    for x in (-.52, .52):
        m.box(x - .035, x + .035, 0, .07, -.35, 1.37, lambda f, p: Z.uv('wood', (p[2] + .35) / 2, .15 + .7 * abs((p[0] - x) / .07 + (p[1] / .07 - .5) * .5)), 'nsewt')
        if not Z.LOW: strut(m, (x, .05, .95), (x, .62, .02), .045)
    if not Z.LOW: m.box(-.5, .5, .002, .04, .75, .82, lambda f, p: Z.uv('wood', (p[0] + .5) / 2, .2 + .6 * (p[2] - .75) / .07), 'ntb')
    if Z.LOW: face(m, [(.6, .005, .2), (-.6, .005, .2), (-.6, .005, 1.4), (.6, .005, 1.4)], (0, 1, 0), [Z.uv('back', u, v) for u, v in ((0, 0), (.4, 0), (.4, 1), (0, 1))])


def centre(m):
    """жовте коло 1,4 м, нижній край на землі, 45 градусів, лице на південь і вгору; дві стійки ззаду"""
    r, c45 = .7, math.sqrt(.5); up = np.array([0, c45, c45]); n = np.array([0, -c45, c45]); ax = np.array([1., 0, 0]); c = up * r + n * .004; N = 16 if Z.LOW else 56; q = [2 * math.pi * k / N for k in range(N + 1)]
    P = lambda a, f=1.: c + (ax * math.cos(a) + up * math.sin(a)) * r * f; T = lambda a, f=1.: Z.uv('circ', .5 + .485 * f * math.cos(a), .5 + .485 * f * math.sin(a)); R = 1 if Z.LOW else .965
    for a, b in zip(q, q[1:]):
        face(m, [c, P(a, R), P(b, R)], n, [T(0, 0), T(a, R), T(b, R)]); g = Z.uv('metal', .5, .5); face(m, [c - n * .003, P(a) - n * .003, P(b) - n * .003], -n, [Z.uv('metal', .5, .5), Z.uv('metal', .5 + .45 * math.cos(a), .5 + .45 * math.sin(a)), Z.uv('metal', .5 + .45 * math.cos(b), .5 + .45 * math.sin(b))])
        if not Z.LOW:                                                                        # відбортований край
            e = ax * math.cos((a + b) / 2) + up * math.sin((a + b) / 2); face(m, [P(a, R), P(a), P(b), P(b, R)], n, [T(a, R), T(a), T(b), T(b, R)]); face(m, [P(a), P(b), P(b) - n * .03, P(a) - n * .03], e, [T(a), T(b), T(b), T(a)])
            face(m, [P(a, .99), P(b, .99), P(b, .99) - n * .03, P(a, .99) - n * .03], -e, [g] * 4)
    t = up * r * 2 * .85
    for s in (-1, 1): pipe(m, [tuple(t + ax * s * .30 - n * .02), (s * .34, 1.155, -.05)], .019, 'metal', 8)
    if not Z.LOW:
        pipe(m, [tuple(t - ax * .36 - n * .018), tuple(t + ax * .36 - n * .018)], .016, 'metal', 8); pipe(m, [(-.33, 1.02, .16), (.33, 1.02, .16)], .012, 'metal', 8)
        for s in (-1, 1): pipe(m, [(s * .22, -.03, -.15), (s * .22, -.03, .17)], .012, 'metal', 8)                                   # кілки, що тримають нижній край


def landmark(m):
    """денний орієнтир: трикутник 3 м із дощок під 45 градусів, нижній край на землі, стійки на 1/4 і 3/4 довжини"""
    H = 3 * math.sqrt(.75); c = math.sqrt(.5); up = np.array([0, c, c]); n = np.array([0, -c, c]); ax = np.array([1., 0, 0]); nb = 1 if Z.LOW else 18; w = lambda s: 1.5 * (1 - s / H); T = lambda x, s: Z.uv('land', .5 + x / 3, s / H)
    for i in range(nb):
        a, b = H * i / nb, H * (i + 1) / nb - (0 if Z.LOW else .005); P = [(-w(a), a), (w(a), a), (w(b), b), (-w(b), b)]; V = [ax * x + up * s + n * .03 for x, s in P]; face(m, V, n, [T(x, s * .998 + .002) for x, s in P])
        B = [v - n * .025 for v in V]; face(m, B, -n, [Z.uv('back', .5 + x / 3, (i % 5 + .1 + .8 * (s - a) / (b - a)) / 5) for x, s in P])
        if Z.LOW: continue
        for j, d in ((0, -up), (1, np.array([.866, .5 * c, .5 * c])), (2, up), (3, np.array([-.866, .5 * c, .5 * c]))): k = (j + 1) % 4; face(m, [V[j], V[k], B[k], B[j]], d, [T(*P[j]), T(*P[k]), T(*P[k]), T(*P[j])])
    for s, xs in ((H * .25, (-.95, .95)), (H * .75, (-.28, .28))):
        for x in xs: p = up * s - n * .02; strut(m, (x, p[1], -.3), (x, p[1], p[2]), .08)
        if not Z.LOW: q = up * s - n * .03; strut(m, q - ax * w(s) * .9, q + ax * w(s) * .9, .06)
    if not Z.LOW:
        for x in (-.55, .55): strut(m, ax * x + up * .04 - n * .03, ax * x + up * 1.55 - n * .03, .05)
        for x in (-.28, .28): strut(m, (x, H * .75 * c, .1), (x * 3.3, H * .25 * c, .42), .045)


def kpb_axis():
    """білий трикутник зі щебеню 3 м урівень із ґрунтом; вершина на північ (у бік посадки), край нерівний"""
    m = Mesh(); s = 3.0; h = s * math.sqrt(.75); V = [np.array(p) for p in ((-s / 2, -h / 3), (s / 2, -h / 3), (0, 2 * h / 3))]; r = np.random.default_rng(4); R = []
    for a, b in zip(V, V[1:] + V[:1]):
        d = (b - a) / s; o = np.array([d[1], -d[0]])
        for t in np.linspace(0, 1, 15)[:-1]: R.append(a + (b - a) * t + (o * r.uniform(-.05, .05) if 0 < t else 0))
    U = lambda p: Z.uv('gravel', (p[0] + 1.6) / 3.2, (p[1] + 1.0) / 3.2 + .01); R = np.array(R)
    for a, b in zip(R, np.roll(R, -1, 0)): face(m, [(0, 0, 0), (*a, 0), (*b, 0)], (0, 0, 1), [U((0, 0)), U(a), U(b)])
    return m


ITEMS = [('sign_runway_centre', centre, 2000), ('sign_touchdown_prism', touchdown, 2500), ('sign_threshold_prism', threshold, 3000), ('sign_strip_edge_board', kpb_board, 2000),
         ('sign_strip_edge_prism', kpb_prism, 2000), ('sign_hazard_prism', hazard, 2000), ('sign_day_landmark', landmark, 4000)]


def main():
    for old in (False, True):
        k = kit(old); k.bind(); k.save()
        for name, fn, far in ITEMS: k.export('flying_start/' + name + '_old' * old, fn, ((False, 0, 120), (True, 120, far)))
        if not old:                                                                          # щебінь урівень із ґрунтом - draped, лягає на рельєф
            tex, nml = '../../textures/runway_signs.png', '../../textures/runway_signs_NML.png'
            write_obj8(object_path('flying_start/sign_strip_axis_triangle.obj'), [(0, 3000, [(kpb_axis(), ['ATTR_draped'])])], tex, nml, extra_header=['TEXTURE_DRAPED\t' + tex, 'TEXTURE_DRAPED_NORMAL\t1 ' + nml, 'ATTR_LOD_draped\t3000', 'ATTR_layer_group_draped\tmarkings\t1'])


if __name__ == '__main__':
    main()
