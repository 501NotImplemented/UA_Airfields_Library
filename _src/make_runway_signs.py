"""Знаки денного маркування ґрунтового аеродрому за ГОСТ 25269-82 (https://dnaop.com/html/65447/), окрім «Т», конуса й прапорців
(вони в make_flying_start.py).

З тексту стандарту: знак центру ГЗПС - жовте коло на стояку під 45 градусів, обличчям до посадки, по обидва боки за 10 м від меж (п. 2.1);
знаки зони приземлення - тригранна призма, переріз рівносторонній, бік до посадки білий (взимку чорний), протилежний червоний,
1-5 м від меж, 50-300 м від початку (п. 2.4); вхідний знак - призма з основою 1.2 м, смуги чорні й червоні, крайні чорні, на лінії
початку ГЗПС 1-5 м від меж (п. 2.8); межі КПБ - щит, верх на 1.4 м, червоний з білою діагоналлю знизу зліва вгору вправо,
або призма в червоні й білі смуги, крайні червоні (п. 2.9); осьовий знак КПБ - білий рівносторонній трикутник зі щебеню, бік 3 м,
урівень із ґрунтом, за 200 і 400 м від початку (пп. 2.6-2.7); денний орієнтир - рівносторонній трикутник під 45 градусів,
смуги червоні й чорні, крайня червона, на продовженні осі за 600-1200 м (п. 2.10); небезпечні місця - призма в біло-червону
шахівницю 0.3 x 0.3 м (п. 2.14).
Креслень стандарту в мережі немає, тому припущення: коло 1 м на стояку 1 м; призми завдовжки 2.8 м (7 смуг по 0.4 м),
рівносторонні з боком 0.6 м, вхідна з основою 1.2 і висотою 0.6 м, шахова з боком 0.6 м і завдовжки 2.4 м; щит 1.5 x 0.75 м
на двох стояках; денний орієнтир з боком 3 м, нижній край на землі; «45 градусів» прочитано як нахил назад від вертикалі;
вершина осьового трикутника КПБ - у бік посадки (у тексті не сказано). Знаки РД і МС не робили (номери є в stand_numbers).
Осі: x схід, y північ, z вгору; при курсі 0 посадка на північ, тобто лице знака дивиться на південь. Запуск: python make_runway_signs.py [тека]"""
import math

import numpy as np
from PIL import Image, ImageDraw

from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

W, H = 1024, 256
REG = {'thr': (0, 0, 512, 64), 'kpbp': (0, 64, 512, 64), 'chk': (0, 128, 512, 128), 'board': (512, 128, 256, 128),
       'land': (768, 0, 256, 224), 'white': (512, 0, 64, 64), 'red': (576, 0, 64, 64), 'black': (640, 0, 64, 64),
       'yellow': (704, 0, 64, 64), 'grey': (512, 64, 64, 64), 'gravel': (576, 64, 128, 64), 'wood': (704, 64, 64, 64)}
RED, WHITE, BLACK, YELLOW = (196, 32, 30), (236, 236, 230), (28, 28, 28), (238, 196, 30)


def uv(name, u, v):
    x, y, w, h = REG[name]
    return (x + 1.5 + u * (w - 3)) / W, 1 - (y + h - 1.5 - v * (h - 3)) / H


def textures():
    rng = np.random.default_rng(26); im = Image.new('RGB', (W, H), (128, 128, 128)); d = ImageDraw.Draw(im)
    def stripes(name, cols, n):
        x, y, w, h = REG[name]
        for k in range(n): d.rectangle([x + k * w / n, y, x + (k + 1) * w / n, y + h], fill=cols[k % 2])
    stripes('thr', (BLACK, RED), 7); stripes('kpbp', (RED, WHITE), 7)
    x, y, w, h = REG['chk']                                                     # 2.4 x 0.6 м = 8 x 2 квадрати по 0.3 м
    for i in range(8):
        for j in range(2): d.rectangle([x + i * w / 8, y + j * h / 2, x + (i + 1) * w / 8, y + (j + 1) * h / 2], fill=RED if (i + j) % 2 == 0 else WHITE)
    x, y, w, h = REG['board']; d.rectangle([x, y, x + w, y + h], fill=RED)
    d.polygon([(x, y + h), (x + 22, y + h), (x + w, y + 11), (x + w, y), (x + w - 22, y), (x, y + h - 11)], fill=WHITE)   # діагональ знизу зліва вгору вправо
    x, y, w, h = REG['land']                                                    # трикутник: 5 смуг паралельно основі, крайня (нижня й верхівка) червона
    for k in range(5): d.rectangle([x, y + k * h / 5, x + w, y + (k + 1) * h / 5], fill=RED if k % 2 == 0 else BLACK)
    for name, c in (('white', WHITE), ('red', RED), ('black', BLACK), ('yellow', YELLOW), ('grey', (120, 122, 120)), ('wood', (120, 104, 84))):
        x, y, w, h = REG[name]; d.rectangle([x, y, x + w, y + h], fill=c)
    rgb = np.array(im, float); n = lambda h_, w_, *s: noise(rng, h_, w_, *s)
    rgb *= (1 + n(H, W, 2)[..., None] * .03 - np.clip(n(H, W, 20) - 1.3, 0, 1)[..., None] * .12)                         # фарба вигоріла, брудні плями
    x, y, w, h = REG['gravel']; g = 205 + n(h, w, .7) * 14 + n(h, w, 6) * 6; rgb[y:y + h, x:x + w] = np.stack([g, g, g * .97], -1)
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(texture_path('runway_signs.png'), optimize=True)
    rel = np.zeros((H, W)); x, y, w, h = REG['gravel']; rel[y:y + h, x:x + w] = n(h, w, .7)
    Image.fromarray(normal_map(rel, 30, 0), 'RGBA').resize((W // 2, H // 2), Image.BOX).save(texture_path('runway_signs_NML.png'), optimize=True)


def worn():
    """зношені знаки: той самий атлас удвічі більший, фарба вигоріла й облупилась до сірого дерева чи іржі, бруд і мох знизу"""
    k = 2; w, h = W * k, H * k; rng = np.random.default_rng(27); n = lambda *s: noise(rng, h, w, *s)
    c = np.asarray(Image.open(texture_path('runway_signs.png')).convert('RGB').resize((w, h), Image.BICUBIC)).astype(float)
    g = c.mean(2, keepdims=True); c = c * .82 + g * .10 + np.array((150., 140, 126)) * .08; c *= (1 + n(1.2) * .025 + n(30) * .06)[..., None]      # вигоріла на сонці
    p = np.clip((n(2.2) * .45 + n(9, 16) * .65 + n(34) * .55 - .78) * 5, 0, 1); grain = n(.8, 26) * .10 + n(2, 60) * .08                                  # облуплена фарба, під нею посіріле дерево
    under = np.array((128., 118, 104)) * (1 + grain)[..., None]; x, y, rw, rh = [q * k for q in REG['land']]; mt = np.zeros((h, w)); mt[y:y + rh, x:x + rw] = 1; x, y, rw, rh = [q * k for q in REG['yellow']]; mt[y:y + rh, x:x + rw] = 1
    under = under * (1 - mt[..., None]) + np.array((112., 66, 40)) * (1 + n(2) * .18)[..., None] * mt[..., None]; c = c * (1 - p[..., None]) + under * p[..., None]
    edge = np.clip(p * 4, 0, 1) * np.clip((1 - p) * 4, 0, 1); c *= (1 - .22 * edge)[..., None]
    for name in ('thr', 'kpbp', 'chk', 'white', 'red', 'black'):                             # від землі: бризки ґрунту й зелень
        x, y, rw, rh = [q * k for q in REG[name]]; t = np.linspace(1, 0, rh)[::-1, None]; a = np.clip(t * 1.25 - .55 + n(12)[y:y + rh, x:x + rw] * .22, 0, .75)[..., None]; s = c[y:y + rh, x:x + rw]; s[:] = s * (1 - a) + np.array((104., 98, 70)) * a
    Image.fromarray(c.clip(0, 255).astype(np.uint8)).save(texture_path('runway_signs_old.png'), optimize=True)
    Image.fromarray(normal_map(-p * 1.4 + grain * 2 * p, 16, 0), 'RGBA').resize((w // 2, h // 2), Image.BOX).save(texture_path('runway_signs_old_NML.png'), optimize=True)


def face(m, pts, uvs, out):
    """многокутник (3 або 4 точки) лицем у бік out"""
    p = [np.asarray(q, float) for q in pts]
    if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), out) < 0: p, uvs = p[::-1], uvs[::-1]
    if len(p) == 3: m.tri(*p, *uvs)
    else: m.quad(*p, *uvs)


def prism(m, length, base, height, south, north, ends):
    """призма вздовж x, переріз у площині y-z: основа base, висота height; south/north - функції u (0..1 вздовж) -> uv, v 0..1 від землі до гребеня"""
    x0, x1, b = -length / 2, length / 2, base / 2
    face(m, [(x0, -b, 0), (x1, -b, 0), (x1, 0, height), (x0, 0, height)], [south(0, 0), south(1, 0), south(1, 1), south(0, 1)], (0, -height, b))
    face(m, [(x0, b, 0), (x1, b, 0), (x1, 0, height), (x0, 0, height)], [north(0, 0), north(1, 0), north(1, 1), north(0, 1)], (0, height, b))
    for x, s in ((x0, -1), (x1, 1)):
        e = uv(ends, .5, .5); face(m, [(x, -b, 0), (x, b, 0), (x, 0, height)], [e, e, e], (s, 0, 0))
        face(m, [(x, -b, -.15), (x, b, -.15), (x, b, 0), (x, -b, 0)], [e] * 4, (s, 0, 0))             # спідниця 15 см у ґрунт: на схилі без щілини
    for y, fn in ((-b, south), (b, north)):
        face(m, [(x0, y, -.15), (x1, y, -.15), (x1, y, 0), (x0, y, 0)], [fn(0, 0), fn(1, 0), fn(1, .01), fn(0, .01)], (0, y, 0))


def reg_fn(name):
    return lambda u, v: uv(name, u, v)


def touchdown():
    m = Mesh(); s = .6; prism(m, 2.8, s, s * math.sqrt(3) / 2, reg_fn('white'), reg_fn('red'), 'red'); return m


def threshold():
    m = Mesh(); prism(m, 2.8, 1.2, .6, reg_fn('thr'), reg_fn('thr'), 'black'); return m


def kpb_prism():
    m = Mesh(); s = .6; prism(m, 2.8, s, s * math.sqrt(3) / 2, reg_fn('kpbp'), reg_fn('kpbp'), 'red'); return m


def hazard():
    m = Mesh(); s = .6; f = lambda u, v: uv('chk', u, v)
    prism(m, 2.4, s, s * math.sqrt(3) / 2, f, f, 'white'); return m


def kpb_board():
    """щит 1.5 x 0.75 м, верх на 1.4 м, на двох дерев'яних стояках; лице на південь, зворот сірий"""
    m = Mesh(); w, h, top = 1.5, .75, 1.4
    m.box(-w / 2, w / 2, -.03, -.01, top - h, top, lambda f, p: uv('board', (p[0] + w / 2) / w, (p[2] - top + h) / h) if f == 's' else uv('grey', .5, .5))
    for x in (-.55, .55): m.box(x - .04, x + .04, -.005, .075, -.3, top - .02, lambda f, p: uv('wood', .5, .5), 'nsewt')
    return m


def centre():
    """жовте коло 1 м на стояку, нахил 45 градусів, лице на південь (до посадки)"""
    m = Mesh(); r, zc = .5, 1.0 + .5 * math.sin(math.radians(45)); N = 32
    t = math.radians(45); ax = np.array([1., 0, 0]); up = np.array([0, math.sin(t), math.cos(t)])   # площина кола
    nrm = np.cross(ax, up); nrm = nrm if nrm[1] < 0 else -nrm
    c = np.array([0, 0, zc]); pts = [c + r * (math.cos(2 * math.pi * k / N) * ax + math.sin(2 * math.pi * k / N) * up) for k in range(N)]
    q = lambda reg, k: uv(reg, .5 + .48 * math.cos(2 * math.pi * k / N), .5 + .48 * math.sin(2 * math.pi * k / N))
    for k in range(N):
        face(m, [c + nrm * .005, pts[k] + nrm * .005, pts[(k + 1) % N] + nrm * .005], [uv('yellow', .5, .5), q('yellow', k), q('yellow', k + 1)], nrm)
        face(m, [c - nrm * .005, pts[k] - nrm * .005, pts[(k + 1) % N] - nrm * .005], [uv('grey', .5, .5), q('grey', k), q('grey', k + 1)], -nrm)
    w = uv('wood', .5, .5); top = lambda y: zc + y - .02                                    # стояк за колом, верх зрізано під площину кола
    xs, ys = (-.04, .04), (.07, .13)
    face(m, [(xs[0], ys[0], -.3), (xs[1], ys[0], -.3), (xs[1], ys[0], top(ys[0])), (xs[0], ys[0], top(ys[0]))], [w] * 4, (0, -1, 0))
    face(m, [(xs[0], ys[1], -.3), (xs[1], ys[1], -.3), (xs[1], ys[1], top(ys[1])), (xs[0], ys[1], top(ys[1]))], [w] * 4, (0, 1, 0))
    for x, s in ((xs[0], -1), (xs[1], 1)):
        face(m, [(x, ys[0], -.3), (x, ys[1], -.3), (x, ys[1], top(ys[1])), (x, ys[0], top(ys[0]))], [w] * 4, (s, 0, 0))
    return m


def landmark():
    """денний орієнтир: рівносторонній трикутник 3 м, нахил 45 градусів, нижній край на землі, лице на південь; підкоси ззаду"""
    m = Mesh(); s = 3.0; hgt = s * math.sqrt(3) / 2; t = math.radians(45)
    top = np.array([0, hgt * math.cos(t), hgt * math.sin(t)]); a, b = np.array([-s / 2, 0, -.02]), np.array([s / 2, 0, -.02])
    nrm = np.cross(b - a, top - a); nrm /= np.linalg.norm(nrm); nrm = nrm if nrm[1] < 0 else -nrm
    face(m, [a + nrm * .01, b + nrm * .01, top + nrm * .01], [uv('land', 0, 0), uv('land', 1, 0), uv('land', .5, 1)], nrm)
    g = uv('grey', .5, .5); face(m, [a - nrm * .01, b - nrm * .01, top - nrm * .01], [g, g, g], -nrm)
    m.bar(top - nrm * .05, (0, top[1] + 1.0, 0), .06, uv('wood', .5, .5))
    return m


def kpb_axis():
    """білий трикутник зі щебеню 3 м урівень із ґрунтом; вершина на північ (у бік посадки)"""
    m = Mesh(); s = 3.0; hgt = s * math.sqrt(3) / 2; z = 0
    pts = [(-s / 2, -hgt / 3, z), (s / 2, -hgt / 3, z), (0, 2 * hgt / 3, z)]
    face(m, pts, [uv('gravel', 0, 0), uv('gravel', 1, 0), uv('gravel', .5, 1)], (0, 0, 1)); return m


def main():
    textures(); worn()
    tex, nml = '../../textures/runway_signs.png', '../../textures/runway_signs_NML.png'
    for name, fn, lod in (('sign_runway_centre', centre, 2000), ('sign_touchdown_prism', touchdown, 2000), ('sign_threshold_prism', threshold, 2000),
                          ('sign_strip_edge_board', kpb_board, 2000), ('sign_strip_edge_prism', kpb_prism, 2000), ('sign_hazard_prism', hazard, 2000),
                          ('sign_day_landmark', landmark, 4000), ('sign_strip_axis_triangle', kpb_axis, 3000)):
        m = fn()
        if name == 'sign_strip_axis_triangle':                                   # щебінь урівень із ґрунтом - draped, лягає на рельєф
            write_obj8(object_path('flying_start/%s.obj' % name), [(0, lod, [(m, ['ATTR_draped'])])], tex, nml,
                       extra_header=['TEXTURE_DRAPED\t' + tex, 'TEXTURE_DRAPED_NORMAL\t1 ' + nml, 'ATTR_LOD_draped\t%d' % lod, 'ATTR_layer_group_draped\tmarkings\t1'])
        else:
            write_obj8(object_path('flying_start/%s.obj' % name), [(m, 0, lod)], tex, nml)
            write_obj8(object_path('flying_start/%s_old.obj' % name), [(m, 0, lod)], tex.replace('.png', '_old.png'), nml.replace('_NML', '_old_NML'))
        print(name, len(m.tris))


if __name__ == '__main__':
    main()
