"""Вертолітний майданчик: helipad/slabs_h_{new,old} і slabs_hospital_{new,old} (плити ПАГ 18 x 18 м з розміткою, лягають на рельєф), helipad/roof_deck_{h,hospital} (така сама площадка для даху: верх у нулі, торець 0,8 м під кронштейни сітки),
helipad/light_{yellow,green} (надземні крайові ліхтарі), helipad/safety_net_{3m,corner} (сітка безпеки навколо дахового майданчика).

Розмітка за пропорціями ІКАО, Додаток 14, том II: H 3 x 1,8 м зі смугою 0,4 м, межа TLOF суцільна біла 0,3 м; для лікарні червона H на білому хресті з п'яти квадратів 3 x 3 м. Сітка завширшки 1,5 м, краєм не вище 0,25 м над майданчиком.
Без фото: вигляд ліхтарів і рами сітки узагальнено. Плити беруть текстуру pag_slabs_* (make_pag_slabs.py), normal map спільна.
Осі: x праворуч, y вперед (північ), z вгору. Сітка: нуль на краю майданчика, сітка йде на +y. Розміри 6 модулів по 3 м і 4 кути дають квадрат 18 x 18 м.
Запуск: python make_helipad.py [тека виводу]"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw

import make_skp11 as Z
from asset_kit import Kit, face, solid, turn
from library_paths import LIBRARY, object_path, texture_path
from make_stand_equipment import box, pipe
from tileable import noise
from xpobj import Mesh, write_obj8

M, S = 18., 2048
K = Kit('helipad', {'net': (0, 0, 512, 256), 'lens': (512, 0, 128, 128), 'conc': (640, 0, 128, 128), 'body': (768, 0, 128, 128), 'dark': (896, 0, 128, 128), 'lensg': (512, 128, 128, 128),
                    'steel': (0, 256, 1024, 96), 'yellow': (0, 352, 1024, 96), 'blue': (0, 448, 1024, 64)}, 1024, 512, ('steel', 'yellow', 'blue'), 61)


def slabs(kind, old):
    """плити з фарбою: вицвіла, стерта по зернах і на швах"""
    rng = np.random.default_rng(90 + old + 2 * (kind == 'hospital')); src = Image.open(os.path.join(LIBRARY, 'textures', 'pag_slabs_%s.png' % ('old' if old else 'new'))).convert('RGB').resize((S, S)); c = np.asarray(src).astype(float); q = 4
    def mask(fn): im = Image.new('L', (S * q // 2, S * q // 2)); d = ImageDraw.Draw(im); k = S * q / 2 / M; fn(lambda x0, x1, y0, y1: d.rectangle([(x0 + M / 2) * k, (M / 2 - y1) * k, (x1 + M / 2) * k - 1, (M / 2 - y0) * k - 1], fill=255), lambda x0, x1, y0, y1: d.rectangle([(x0 + M / 2) * k, (M / 2 - y1) * k, (x1 + M / 2) * k - 1, (M / 2 - y0) * k - 1], fill=0)); return np.asarray(im.resize((S, S), Image.BOX)) / 255.
    def h_(r, _): r(-.9, -.5, -1.5, 1.5); r(.5, .9, -1.5, 1.5); r(-.5, .5, -.2, .2)
    def edge(r, z): r(-8.7, 8.7, -8.7, 8.7); z(-8.4, 8.4, -8.4, 8.4)
    def cross(r, _): r(-4.5, 4.5, -1.5, 1.5); r(-1.5, 1.5, -4.5, 4.5)
    wear = noise(rng, S, S, 1.3) * .45 + noise(rng, S, S, 7) * .45 + noise(rng, S, S, 60) * .5; t = np.clip((wear + (1.15 if not old else .60)) * 1.5, .10 if old else .5, .96 if not old else .86); dark = np.clip(1 - c.mean(2) / np.median(c.mean(2)), 0, .6) * 1.4; t = np.clip(t - dark, 0, 1)
    tyre = np.clip(noise(rng, S, S, 40, 40) * .05 + 1, .85, 1.05)[..., None]
    def put(m, col): nonlocal c; a = (m * t)[..., None]; lum = (c.mean(2) / np.median(c.mean(2))).clip(.6, 1.15)[..., None]; c = c * (1 - a) + np.array(col, float) * lum * tyre * a
    put(mask(edge), (222, 221, 212))
    if kind == 'hospital': put(mask(cross), (224, 223, 215)); put(mask(h_), (172, 42, 34))
    else: put(mask(h_), (224, 223, 215))
    name = 'helipad_%s_%s' % (kind, 'old' if old else 'new'); Image.fromarray(c.clip(0, 255).astype(np.uint8)).save(texture_path(name + '.png'), optimize=True); m = Mesh(); h = M / 2; n = 6
    for i in range(n):                                                                       # дрібніші клітини краще лягають на рельєф
        for j in range(n): q_ = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]; face(m, [(-h + a * 3, -h + b * 3, 0) for a, b in q_], (0, 0, 1), [(a / n, b / n) for a, b in q_])
    nm = '../../textures/pag_slabs_%s_NML.png' % ('old' if old else 'new'); t_ = '../../textures/%s.png' % name
    write_obj8(object_path('helipad/slabs_%s_%s.obj' % (kind, 'old' if old else 'new')), [(0, 500, [(m, ['ATTR_draped'])])], t_, nm, extra_header=['TEXTURE_DRAPED\t' + t_, 'TEXTURE_DRAPED_NORMAL\t1 ' + nm, 'ATTR_LOD_draped\t8000', 'ATTR_layer_group_draped\ttaxiways\t2'])
    if not old:                                                                              # дахова площадка: верх у нулі, торець 0,8 м під кронштейни сітки, торець бере бетон із тієї ж текстури
        r = Mesh(); face(r, [(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], (0, 0, 1), [(0, 0), (1, 0), (1, 1), (0, 1)]); e = Mesh()
        for a in range(4): q_ = math.pi / 2 * a; R = lambda x, y, z: (x * math.cos(q_) - y * math.sin(q_), x * math.sin(q_) + y * math.cos(q_), z); face(e, [R(-h, -h, -.8), R(h, -h, -.8), R(h, -h, 0), R(-h, -h, 0)], R(0, -1, 0), [(0, .100), (1, .100), (1, .1444), (0, .1444)])
        face(e, [(-h, -h, -.8), (-h, h, -.8), (h, h, -.8), (h, -h, -.8)], (0, 0, -1), [(.06, .06), (.06, .22), (.22, .22), (.22, .06)]); write_obj8(object_path('helipad/roof_deck_%s.obj' % kind), [(0, 3000, [(r, ['ATTR_hard_deck concrete']), (e, ['ATTR_no_hard'])])], t_, nm)
    print('slabs', kind, old, len(m.tris))


def textures():
    s = K.cut; K.concrete('conc', (150, 147, 138), .4); K.paint('steel', (148, 152, 153), 2.6, .06, 100, 140, .12); K.paint('yellow', (196, 152, 34), 2.3, .08, 85, 20, .15); K.paint('blue', (44, 76, 120), 2.3, .08, 85, 20); K.paint('body', (186, 146, 36), 2.6, .06, 80, 20); K.fill('dark', (36, 36, 35), 25)
    K.fill('net', (128, 132, 132), 80, 110, .03, .03); y, x = np.mgrid[0:256, 0:512]; a, b = (x + y) % 16, (x - y) % 16; w = (a < 2.2) | (b < 2.2); s(K.alpha, 'net')[~w] = 0      # сітка-рабиця, комірка 4 см у діагоналі 1/32 ділянки
    y, x = np.mgrid[0:128, 0:128]
    for k, c in (('lens', (214, 168, 40)), ('lensg', (44, 150, 84))): K.fill(k, c, 225, 20); s(K.rgb, k)[:] *= (1 + .16 * np.sign(np.sin(y / 128 * math.pi * 14)) * .5 + .10 * np.cos(x / 128 * math.pi * 24))[..., None]; s(K.rel, k)[:] += np.sin(y / 128 * math.pi * 14) * 2
    K.save()
    L = np.zeros((512, 1024, 3))
    for k, c in (('lens', (255, 190, 50)), ('lensg', (60, 255, 130))): X, Y, w, h = K.reg[k]; L[Y:Y + h, X:X + w] = c
    Image.fromarray(L.astype(np.uint8)).save(texture_path('helipad_LIT.png'), optimize=True)


def light(m, lens):
    """крайовий ліхтар заввишки 0,25 м: бетонна підкладка, ламка муфта, корпус і призматичний ковпак"""
    solid(m, -.17, .17, -.17, .17, -.12, .025, 'conc', (1, 1), faces='nsewt'); turn(m, [(.115, .025), (.115, .038), (.045, .045), (.032, .060), (.032, .080), (.026, .085), (.026, .092), (.032, .097), (.032, .112), (.075, .125), (.082, .135), (.082, .165)], 'body', n=28)
    turn(m, [(.074, .165), (.074, .215), (.062, .238), (.030, .250), (0, .252)], lens, n=28, hard=50, rep=2)
    if Z.LOW: return
    for k in range(4): a = math.pi / 2 * k + .78; turn(m, [(.011, .036), (.011, .048), (0, .048)], 'dark', (.095 * math.cos(a), .095 * math.sin(a), 0), n=6)
    for k in range(3): a = 2 * math.pi * k / 3; c, q = math.cos(a), math.sin(a); pipe(m, [(.079 * c, .079 * q, .160), (.079 * c, .079 * q, .212), (.050 * c, .050 * q, .248)], .0035, 'dark', 6, bend=.015)        # дротяний захист
    pipe(m, [(.03, 0, .105), (.10, .02, .07), (.13, .03, .02)], .007, 'dark', 8, bend=.04)


A, B, C0 = np.array([0, .06, -.10]), np.array([0, 1.5, .18]), 'steel'                        # переріз сітки: від краю майданчика до зовнішньої труби


def net(m, P, U):
    for n in (1, -1): q = [np.asarray(p, float) for p in P]; nn = np.cross(q[1] - q[0], q[2] - q[0]); nn = nn / np.linalg.norm(nn) * n; face(m, [p + nn * .002 for p in q], nn, [Z.uv('net', *u) for u in U])


def arm(m, x):
    """кронштейн: верхній пояс, підкіс, опорна плита на торці даху"""
    pipe(m, [(x, *A[1:]), (x, *B[1:])], .024, 'steel', 12); pipe(m, [(x, .04, -.62), (x, .95, A[2] + (B[2] - A[2]) * .62 - .03)], .018, 'steel', 10)
    for z in (-.10, -.62): box(m, x - .07, x + .07, 0, .012, z - .09, z + .09, 'steel', .003)
    if not Z.LOW:
        for z in (-.16, -.04, -.68, -.56):
            for s in (-1, 1): turn(m, [(.010, .012), (.010, .022), (0, .022)], 'dark', (x + s * .045, 0, z), (0, 1, 0), 6)


def net3(m, g):
    for x in (-.95, .95): arm(m, x)
    for p in (A, B): pipe(m, [(-1.5, *p[1:]), (1.5, *p[1:])], .022 if p is A else .026, 'yellow' if p is B else 'steel', 12, caps=False)
    for x in (-1.5, 0, 1.5): pipe(m, [(x, *A[1:]), (x, *B[1:])], .012, 'steel', 8)
    net(g, [(-1.5, *A[1:]), (1.5, *A[1:]), (1.5, *B[1:]), (-1.5, *B[1:])], [(0, 0), (1, 0), (1, 1), (0, 1)])


def corner(m, g):
    """зовнішній кут: майданчик ліворуч знизу (x < 0, y < 0), нуль у його куті; прилягає до модулів, що йдуть на +y і на +x"""
    a, b = (0, *A[1:]), (0, *B[1:]); c, d = (A[1], 0, A[2]), (B[1], 0, B[2]); e = (A[1], A[1], A[2]); f = (B[1], B[1], B[2]); r = 1.5; t = np.linspace(0, math.pi / 2, 3 if Z.LOW else 9); arc = [(r * math.sin(q), r * math.cos(q), B[2]) for q in t]
    pipe(m, arc, .026, 'yellow', 12, bend=0, caps=False); pipe(m, [a, e, c], .022, 'steel', 12, bend=.02, caps=False); k = len(arc) // 2; pipe(m, [e, arc[k]], .024, 'steel', 12); pipe(m, [(.03, .03, -.62), (.62, .62, A[2] + (B[2] - A[2]) * .55 - .03)], .018, 'steel', 10)
    for s_ in (-1, 1): box(m, *((0, .012, -.16, -.02) if s_ > 0 else (-.16, -.02, 0, .012)), -.71, -.53, 'steel', .003); pipe(m, [(.006, -.06, -.62), (.03, .03, -.62)][::1] if s_ > 0 else [(-.06, .006, -.62), (.03, .03, -.62)], .016, 'steel', 8)
    for p, q in ((a, b), (c, d)): pipe(m, [p, q], .012, 'steel', 8)
    U = lambda p: (p[0] / 3, p[1] / 1.5)
    for p, q in zip(arc, arc[1:]): net(g, [e, q, p], [U(e), U(q), U(p)])
    net(g, [a, e, b], [U(a), U(e), U(b)]); net(g, [c, d, e], [U(c), U(d), U(e)])


if __name__ == '__main__':
    for kind in ('h', 'hospital'):
        for old in (False, True): slabs(kind, old)
    textures(); K.bind(); t = '../../textures/helipad'
    for name, lens, lamp in (('yellow', 'lens', 'heli_y'), ('green', 'lensg', 'heli_g')):
        L = []
        for low, a, b in ((False, 0, 60), (True, 60, 600)): Z.LOW = low; m = Mesh(); light(m, lens); L.append((a, b, [(m, [])]))
        p = object_path('helipad/light_%s.obj' % name); write_obj8(p, L, t + '.png', t + '_NML.png', t + '_LIT.png'); o = []
        for l in open(p).read().split('\n'): o += [l] + (['LIGHT_NAMED\t%s\t0 0.3 0' % lamp] if l.startswith('ATTR_LOD') else [])
        open(p, 'w').write('\n'.join(o)); print(name, [len(l[2][0][0].tris) for l in L])
    for name, fn in (('3m', net3), ('corner', corner)):
        L = []
        for low, a, b in ((False, 0, 120), (True, 120, 1000)): Z.LOW = low; m, g = Mesh(), Mesh(); fn(m, g); L.append((a, b, [(m, ['ATTR_no_blend 0.5']), (g, ['ATTR_no_blend 0.35'])]))
        Z.LOW = False; write_obj8(object_path('helipad/safety_net_%s.obj' % name), L, t + '.png', t + '_NML.png'); print(name, [sum(len(q[0].tris) for q in l[2]) for l in L])
