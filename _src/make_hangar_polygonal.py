"""Радянський ангар з багатогранним дахом (полігональна арка з трьох граней на бік), фронтон із вертикальних
складчастих (гофрованих) панелей зі стрічкою вузьких вікон, розсувні ворота з семи стулок під іржавою балкою,
яка виходить за стіни на ґратчасті стійки.

Джерело форми: фото ангара в Ужгороді (UKLU, spotters.net.ua, кадри PA-28R SP-NZP 2012, Citation XLS OE-GSP 2013,
EMB-145 UR-DNT 2015). Самі фото в текстуру не йдуть: усе намальовано процедурно за їхніми кольорами.
Розміри оцінено з пропорцій фото (точних креслень немає): проліт 20 м, ворота 6 м, карниз 6.4 м, гребінь 11.9 м;
довжину 30 м і бічні стіни без отворів прийнято, бо їх на фото не видно. Фронтон - гармошка з кроком 1 м і глибиною
складки 0.3 м, обидві грані кожного ребра похилі, на кожній грані одне вікно без імпостів (у середніх 14 ребрах).
Покрівля теж складчаста: поперечні ребра від карниза до гребеня, крок 1 м, висота 0.25 м. Ворота: 7 стулок на двох коліях, верхня балка спирається на ґратчасті стійки впритул до рогів ангара.
Осі: x схід, y північ, z вгору; при курсі 0 ворота на південь. Запуск: python make_hangar_polygonal.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

W = H = 1024
PPM = 64                                    # пікселів на метр у більшості регіонів
# регіон: (x, y, w, h) у px, розмір у метрах (ширина, висота)
REG = {'panel': (0, 0, 64, 384), 'panel_win': (64, 0, 64, 384), 'lc_P': (128, 0, 46, 384), 'lc_W': (174, 0, 46, 384), 'lc_L': (220, 0, 46, 384), 'lc_H': (266, 0, 46, 384),
       'roof': (496, 0, 384, 384), 'rust': (880, 0, 64, 64), 'conc': (944, 0, 64, 64), 'iwall': (880, 64, 64, 64),
       'glass': (944, 64, 64, 64), 'trim': (880, 128, 64, 64), 'metal': (944, 128, 64, 64), 'ifloor': (880, 192, 128, 128),
       'side': (0, 400, 480, 410), 'lamp': (880, 704, 64, 64), 'lens': (944, 704, 64, 64),  'rear': (496, 400, 384, 410)}
SIZE = {k: (w / PPM, h / PPM) for k, (x, y, w, h) in REG.items()}
for _k in ('lc_P', 'lc_W', 'lc_L', 'lc_H'): SIZE[_k] = (20 / 28, 6.0)

SPAN, LEN = 20.0, 30.0
X2, Y2 = SPAN / 2, LEN / 2
ZE, ZD = 6.4, 6.0                           # карниз, верх воріт
HALF = [(10.0, 6.4), (8.4, 9.0), (5.6, 11.0), (0.0, 11.9)]      # півпрофіль даху: (|x|, z)
PROF = [(-x, z) for x, z in HALF] + [(x, z) for x, z in reversed(HALF[:-1])]   # зліва направо
BAY, FOLD = 1.0, 0.30
RIB, RIB_H = 1.0, 0.25                     # ребра покрівлі: крок і висота складки                       # ширина панелі фронтону, глибина складки
FACE = math.hypot(.5, .3)                   # грань гармошки фронтону: півкроку 0.5 м, глибина складки 0.3 м
WIN = (0.06, 0.52, 0.35, 2.05)              # вікно на кожній грані: u від краю грані, висота над карнизом
GLASS = (36., 46, 60)                       # тон скла за шибками             # вузьке вікно на бічній грані складки: u від зовнішнього краю              # вікно панелі: u0, u1, висота над карнизом z0, z1
# стулка = 4 колонки клітинок по 0.71 м (крок вікон на фото ~0.7 м); колонка: P глуха, W засклені 2 клітинки, L лише нижня, H лише верхня (з фото, зліва направо)
LEAF_COLS = ['PPPP', 'WWPW', 'WWPP', 'PLPH', 'PPWW', 'WWWW', 'PPPP']   # зліва 2+3 вікна, у центрі два вузькі, справа 3+3
CELL_Z = [0.1, 1.5, 2.9, 4.3, 5.92]         # горизонтальні рами стулки; засклюються клітинки 1.5-2.9 і 2.9-4.3


def zp(x):
    ax = abs(x)
    for (x0, z0), (x1, z1) in zip(HALF, HALF[1:]):
        if x1 <= ax <= x0: return z1 + (z0 - z1) * (ax - x1) / (x0 - x1)
    return HALF[0][1]


def uv(name, u, v):
    """u, v у метрах від нижнього лівого кута регіону"""
    x, y, w, h = REG[name]; sw, sh = SIZE[name]
    u = min(max(u / sw, 0), 1); v = min(max(v / sh, 0), 1)
    return (x + 1.5 + u * (w - 3)) / W, 1 - (y + h - 1.5 - v * (h - 3)) / H


def solid(name):
    return uv(name, SIZE[name][0] / 2, SIZE[name][1] / 2)


# ---------------------------------------------------------------- текстура
def textures():
    rng = np.random.default_rng(46); n = lambda h, w, *s: noise(rng, h, w, *s)
    rgb = np.zeros((H, W, 3)); alpha = np.full((H, W), 255.0); relief = np.zeros((H, W)); gloss = np.full((H, W), 30.0); metal = np.zeros((H, W))

    def grid(name):
        x, y, w, h = REG[name]; sw, sh = SIZE[name]; yy, xx = np.mgrid[0:h, 0:w]
        return x, y, w, h, xx / (w - 1) * sw, (h - 1 - yy) / (h - 1) * sh

    def put(name, c, rel=None, gl=30, mt=0, a=None):
        x, y, w, h = REG[name]; rgb[y:y + h, x:x + w] = c
        if rel is not None: relief[y:y + h, x:x + w] = rel
        gloss[y:y + h, x:x + w] = gl; metal[y:y + h, x:x + w] = mt
        if a is not None: alpha[y:y + h, x:x + w] = a

    def weather(c, um, zm, h, w, base_dirt=.45, streak=.25):
        st = np.clip(n(h, w, 40, 1.2) * .5, 0, 1) * streak                    # патьоки вздовж висоти
        c = c * (1 - st[..., None] * .35)
        dirt = np.clip((base_dirt - zm) * 1.6 + n(h, w, 6) * .15, 0, .55)
        return c * (1 - dirt[..., None]) + np.array((92., 86, 72)) * dirt[..., None]

    # грань гармошки фронтону FACE x 6 м (регіон 1 м, решта не вживається; v від карниза): світло-сіра складчаста, шов по краях, патьоки з-під вікон
    for name in ('panel', 'panel_win'):
        x, y, w, h, um, zm = grid(name)
        c = np.array((122., 125, 126)) + (n(h, w, 3) * 3 + n(h, w, 40, 2) * 7)[..., None]
        c = weather(c, um, zm, h, w, base_dirt=.25, streak=.35)
        seam = (um < .02) | ((um > FACE - .02) & (um < FACE + .01)); c[seam] *= .78     # шов по ребру й жолобу
        rel = np.where(seam, -1.0, 0.0) + np.where(abs((zm % 1.5) - .75) < .015, .6, 0)
        a = np.full((h, w), 255.0)
        if name == 'panel_win':
            u0, u1, z0, z1 = WIN
            box = (um >= u0) & (um < u1) & (zm >= z0) & (zm < z1)
            c[box] = (156, 160, 160)                                               # світла сталева рама
            inner = (um >= u0 + .035) & (um < u1 - .035) & (zm >= z0 + .035) & (zm < z1 - .035)   # одна шибка без імпостів
            a[inner] = 0; c[inner] = GLASS                                      # під діркою колір скла: краї й міпмапи не світлі
            below = (um >= u0) & (um < u1) & (zm < z0) & (zm > z0 - 1.2)
            c[below] *= (.86 + .14 * np.clip((z0 - zm) / 1.2, 0, 1))[below][..., None]   # патьок від підвіконня
            c[(um >= u0 - .04) & (um < u1 + .04) & (zm >= z0 - .06) & (zm < z0)] = (120, 122, 120)
            rel = rel + np.where(box & ~inner, 1.5, 0)
        put(name, c, rel, 45, 110, a)

    # колонка стулки 0.95 x 6 м: рама з профілю, клітинки світлого блакитно-сірого листа, засклені клітинки за варіантом
    for name in ('lc_P', 'lc_W', 'lc_L', 'lc_H'):
        x, y, w, h, um, zm = grid(name); sw = SIZE[name][0]
        c = np.array((128., 142, 154)) + (n(h, w, 3) * 4 + n(h, w, 20, 5) * 5)[..., None]
        frame = (um < .04) | (um > sw - .04) | (zm < CELL_Z[0]) | (zm > CELL_Z[-1])
        for r in CELL_Z[1:-1]: frame |= abs(zm - r) < .045
        ribs = (abs(((zm + .2) % .4) - .2) < .012) & ~frame                     # штамповані ребра листа
        c[frame] = c[frame] * .86
        c[ribs] *= .93
        c = weather(c, um, zm, h, w, base_dirt=.6, streak=.2)
        rust = np.clip(n(h, w, 5, 10) * .5 - .7, 0, .6) * (frame | (zm < .5))
        c = c * (1 - rust[..., None]) + np.array((122., 74, 44)) * rust[..., None]
        rel = np.where(frame, 2.0, 0.0) + np.where(ribs, .7, 0)
        a = np.full((h, w), 255.0)
        for z0, z1 in {'lc_P': [], 'lc_W': [(1.5, 2.9), (2.9, 4.3)], 'lc_L': [(1.5, 2.9)], 'lc_H': [(2.9, 4.3)]}[name]:
            box = (zm >= z0) & (zm < z1) & ~frame
            c[box] = (70, 76, 80)
            inner = (um >= .1) & (um < sw - .1) & (zm >= z0 + .08) & (zm < z1 - .08)
            a[inner] = 0; c[inner] = GLASS; rel = rel + np.where(box & ~inner, 1.0, 0)
        put(name, c, rel, 50, 120, a)

    # бічна й задня стіни: вертикальний профлист (хвиля 0.2 м), листи по 1 м, шов на 3.2 м
    for name, base in (('side', (126., 134, 138)), ('rear', (132., 136, 138))):
        x, y, w, h, um, zm = grid(name)
        sheet = (um // 1.0).astype(int) + (zm > 3.2) * 37
        tone = np.array([rng.normal(0, 5) for _ in range(sheet.max() + 1)])[sheet]
        wave = np.cos(um / .2 * 2 * np.pi)
        c = np.array(base) + (tone + wave * 7 + n(h, w, 4) * 3)[..., None]
        c[abs(zm - 3.2) < .03] *= .9
        c = weather(c, um, zm, h, w, base_dirt=.5, streak=.3)
        rust = np.clip(n(h, w, 8, 12) * .5 - .9, 0, .25); c = c * (1 - rust[..., None]) + np.array((120., 84, 60)) * rust[..., None]
        put(name, c, wave * 1.2, 50, 130)

    # покрівля 6 x 6 м: u уздовж ангара, на кожне ребро 1 м (жолоб на краях, гребінь посередині); v вгору по схилу.
    # Без дрібного шуму: здалеку мають читатися ребра, листи й патьоки, а не рябизна.
    x, y, w, h, um, zm = grid('roof')
    col = np.clip(um.astype(int), 0, 5); fr = um - col; seg = (zm // 3.0).astype(int)
    tone = rng.normal(0, 5, (6, 3))[col, seg]                                  # кожен лист трохи іншого тону
    c = np.array((100., 103, 104)) + (tone + n(h, w, 60) * 3)[..., None]
    dv = abs(fr - .5)                                                          # 0 на гребені, .5 у жолобі
    c *= (1.12 - .36 * (dv / .5) ** 1.5)[..., None]                         # від гребеня до жолоба плавно темніше: ребра читаються здалеку
    crest = dv < .015; c[crest] *= 1.08
    valley = dv > .47
    lap = abs(zm % 3.0) < .03; c[lap & ~valley] *= .72                        # поперечний нахлест листів
    # бруд у жолобах: вода збирає пил, найбільше внизу
    vd = np.clip((dv - .38) / .12, 0, 1) * (.35 + .25 * np.clip((3 - zm) / 3, 0, 1))
    c = c * (1 - vd[..., None]) + np.array((78., 74, 64)) * vd[..., None]
    # патьоки іржі від нахлестів униз по схилу: широкі, плавні
    st = np.zeros((h, w))
    for k in range(9):
        u0 = rng.uniform(0, 6); z0 = rng.choice([3.0, 6.0]) - .05; L = rng.uniform(.8, 2.6); wd = rng.uniform(.12, .22)
        a = np.exp(-((um - u0) / wd) ** 2) * np.clip(1 - (z0 - zm) / L, 0, 1) * (zm < z0) * rng.uniform(.15, .3)
        st = np.maximum(st, a)
    c = c * (1 - st[..., None]) + np.array((112., 74, 50)) * st[..., None]
    # вицвіла фарба плямами великого масштабу
    fade = np.clip(n(h, w, 50) * .5, 0, 1) * .12; c = c * (1 - fade[..., None]) + 170 * fade[..., None]
    put('roof', c, np.where(valley | (lap & ~valley), -1.5, 0) + np.where(crest, 1.0, 0), 50, 110)

    x, y, w, h, um, zm = grid('rust')
    put('rust', np.array((70., 44, 36)) + (n(h, w, 2) * 8 + n(h, w, 8) * 6)[..., None], n(h, w, 2) * .4, 25, 60)
    x, y, w, h, um, zm = grid('conc')
    put('conc', np.array((124., 122, 116)) + (n(h, w, 1) * 6 + n(h, w, 6) * 5)[..., None], n(h, w, 1) * .2)
    x, y, w, h, um, zm = grid('ifloor')
    put('ifloor', np.array((96., 94, 90)) + (n(h, w, 2) * 5 + n(h, w, 16) * 6)[..., None], None, 20)
    x, y, w, h, um, zm = grid('iwall')
    put('iwall', np.array((58., 60, 60)) + (n(h, w, 3) * 4)[..., None], None, 20)
    x, y, w, h, um, zm = grid('trim')
    put('trim', np.array((108., 110, 110)) + (n(h, w, 2) * 4)[..., None], None, 60, 150)
    x, y, w, h, um, zm = grid('metal')
    put('metal', np.array((70., 74, 76)) + (n(h, w, 2) * 3)[..., None], None, 70, 160)
    x, y, w, h, um, zm = grid('glass')
    put('glass', np.array((40., 50, 64)) + (zm / SIZE['glass'][1] * 26)[..., None], None, 240, 0, np.full((h, w), 205.0))

    # прожектор: корпус - фарбована сталь з потертостями й темнішою смугою; скло - відбивач із концентричними кільцями
    x, y, w, h, um, zm = grid('lamp')
    c = np.array((34., 35, 36)) + (n(h, w, 2) * 2)[..., None]
    c[(zm > .44) & (zm < .56)] *= .75                                           # смуга-обичайка
    put('lamp', c, np.where((zm > .44) & (zm < .56), 1.0, 0), 70, 140)
    x, y, w, h, um, zm = grid('lens'); rr = np.hypot(um - .5, zm - .5) / .5
    c = np.array((168., 176, 182)) - (rr * 40)[..., None] + (np.cos(rr * 9 * np.pi) * 10)[..., None]
    c[rr > .88] = (60, 62, 62)                                                 # обідок
    c[(abs(um - .5) < .03) & (rr < .25)] = (230, 226, 210)                    # лампа в центрі
    put('lens', c, np.where(rr > .88, 1.0, 0), 230, 40)
    lit = np.zeros((H, W, 3)); x, y, w, h = REG['lens']
    lit[y:y + h, x:x + w] = (np.array((255., 230, 180)) * np.clip(1.15 - rr, 0, 1)[..., None])
    Image.fromarray(lit.clip(0, 255).astype(np.uint8), 'RGB').save(texture_path('hangar_polygonal_LIT.png'), optimize=True)
    rgba = np.dstack([rgb.clip(0, 255), alpha]).astype(np.uint8)
    Image.fromarray(rgba, 'RGBA').save(texture_path('hangar_polygonal.png'), optimize=True)
    Image.fromarray(normal_map(relief, gloss, metal), 'RGBA').save(texture_path('hangar_polygonal_NML.png'), optimize=True)


# ---------------------------------------------------------------- геометрія
def poly(m, pts, uvf, n=None):
    """опуклий багатокутник проти годинникової (з лиця); uvf(p) -> uv"""
    pts = [np.asarray(p, float) for p in pts]
    for i in range(1, len(pts) - 1):
        m.tri(pts[0], pts[i], pts[i + 1], uvf(pts[0]), uvf(pts[i]), uvf(pts[i + 1]), n)


def flip(pts):
    return list(reversed(pts))


def top_pts(xa, xb):
    """верх ділянки фронтону між xa і xb по профілю, справа наліво (для обходу проти годинникової)"""
    ks = [x for x, z in PROF if xa < x < xb]
    return [(xb, zp(xb))] + [(x, zp(x)) for x in reversed(ks)] + [(xa, zp(xa))]


def rbox(m, x0, x1, y0, y1, z0, z1, reg, faces='nsewtb'):
    """коробка з однорідним масштабом регіону (метри)"""
    def f(face, p):
        if face in 'ns': a, b = p[0] - x0, p[2] - z0
        elif face in 'ew': a, b = p[1] - y0, p[2] - z0
        else: a, b = p[0] - x0, p[1] - y0
        if face in 'ns': A, B = x1 - x0, z1 - z0
        elif face in 'ew': A, B = y1 - y0, z1 - z0
        else: A, B = x1 - x0, y1 - y0
        sw, sh = SIZE[reg]                                                     # довша за регіон грань стискається в нього
        return uv(reg, a * min(1, sw / A) if A else 0, b * min(1, sh / B) if B else 0)
    m.box(x0, x1, y0, y1, z0, z1, f, faces)


def gable(m, inner, glass, front):
    """фронтон-гармошка: на кожен крок BAY дві похилі грані під однаковим кутом (ребро виступає на FOLD посередині),
    на кожній грані своє вікно (як на фото: з лівого ракурсу одне вікно широке, друге вузьке); ззаду без вікон"""
    y0 = -Y2 if front else Y2; out = -1 if front else 1
    nb = int(round(SPAN / BAY))
    for i in range(nb):
        xa, xb = -X2 + i * BAY, -X2 + (i + 1) * BAY; xm = (xa + xb) / 2
        win = front and abs(xm) < 8.0
        name = 'panel_win' if win else 'panel'
        for (x0, d0), (x1, d1) in (((xa, 0), (xm, FOLD)), ((xm, FOLD), (xb, 0))):
            dep = lambda x: d0 + (d1 - d0) * (x - x0) / (x1 - x0)
            Y = lambda x, e=0: y0 + out * (dep(x) - e)
            top = top_pts(x0, x1)                                              # справа наліво
            pts = [(x0, Y(x0), ZE), (x1, Y(x1), ZE)] + [(x, Y(x), z) for x, z in top]
            uf = lambda p: uv(name, (p[0] - x0) / (x1 - x0) * FACE, p[2] - ZE)
            if front: poly(m, pts, uf)
            else: poly(m, flip(pts), lambda p: uv(name, (x1 - p[0]) / (x1 - x0) * FACE, p[2] - ZE))
            if win:                                                            # скло на 3 см за гранню
                u0, u1, z0, z1 = WIN; xu = lambda u: x0 + (x1 - x0) * u / FACE
                P = lambda u, z: (xu(u), Y(xu(u), .03), ZE + z)
                gu = lambda p, u0=u0, u1=u1: uv('glass', ((p[0] - x0) / (x1 - x0) * FACE - u0) / (u1 - u0) * SIZE['glass'][0], (p[2] - ZE - z0) / (z1 - z0) * SIZE['glass'][1])
                poly(glass, [P(u0, z0), P(u1, z0), P(u1, z1), P(u0, z1)], gu)
        top = top_pts(xa, xb); yi = y0 - out * .05
        ip = [(xa, yi, ZE), (xb, yi, ZE)] + [(x, yi, z) for x, z in top]
        poly(inner, flip(ip) if front else ip, lambda p: solid('iwall'))
    # відлив по карнизу під гармошкою
    if front: rbox(m, -X2, X2, y0 - FOLD - .12, y0, ZE - .08, ZE, 'trim', 'stb')
    else: rbox(m, -X2, X2, y0, y0 + FOLD + .12, ZE - .08, ZE, 'trim', 'ntb')
    if not front:                                                              # нижня частина задньої стіни, профлист
        sw = SIZE['rear'][0]; k = int(math.ceil(SPAN / sw))
        for j in range(k):
            xa = X2 - j * SPAN / k; xb = X2 - (j + 1) * SPAN / k
            m.quad((xa, y0, 0), (xb, y0, 0), (xb, y0, ZE), (xa, y0, ZE), uv('rear', 0, 0), uv('rear', xa - xb, 0), uv('rear', xa - xb, ZE), uv('rear', 0, ZE))
            inner.quad((xb, y0 - .05, 0), (xa, y0 - .05, 0), (xa, y0 - .05, ZE), (xb, y0 - .05, ZE), *[solid('iwall')] * 4)


def sides(m, inner):
    sw = SIZE['side'][0]; k = int(math.ceil(LEN / sw))
    for sgn in (-1, 1):
        x = sgn * X2
        for j in range(k):
            ya, yb = -Y2 + j * LEN / k, -Y2 + (j + 1) * LEN / k
            if sgn > 0: p = [(x, ya, 0), (x, yb, 0), (x, yb, ZE), (x, ya, ZE)]
            else: p = [(x, yb, 0), (x, ya, 0), (x, ya, ZE), (x, yb, ZE)]
            L = yb - ya
            m.quad(*p, uv('side', 0, 0), uv('side', L, 0), uv('side', L, ZE), uv('side', 0, ZE))
            q = [(pp[0] - sgn * .05, pp[1], pp[2]) for pp in flip(p)]
            inner.quad(*q, *[solid('iwall')] * 4)


def roof(m, inner):
    """покрівля зі складчастих панелей: поперечні ребра від карниза до гребеня, крок RIB, висота RIB_H"""
    ov = .35; ya, yb = -Y2 - FOLD - ov, Y2 + FOLD + ov
    E = [np.array(p, float) for p in PROF]                                     # профіль зі звисом 0.4 м на карнизах
    for i, j in ((0, 1), (-1, -2)):
        d = E[i] - E[j]; E[i] = E[i] + d / np.linalg.norm(d) * .4
    fn = []                                                                    # нормалі граней (x, z), назовні
    for a, b in zip(E, E[1:]):
        t = (b - a) / np.linalg.norm(b - a); fn.append(np.array((-t[1], t[0])))
    vn = [fn[0]] + [(fn[k - 1] + fn[k]) / (1 + fn[k - 1] @ fn[k]) for k in range(1, len(fn))] + [fn[-1]]   # зсув по бісектрисі
    sl = [0.0]
    for a, b in zip(E, E[1:]): sl.append(sl[-1] + np.linalg.norm(b - a))
    nr = int(round((yb - ya) / RIB)); step = (yb - ya) / nr
    P = lambda k, y, h: (E[k][0] + vn[k][0] * h, y, E[k][1] + vn[k][1] * h + .02)
    for r in range(nr):
        ys = (ya + r * step, ya + (r + .5) * step, ya + (r + 1) * step)
        hs = (0, RIB_H, 0)
        for half in (0, 1):
            y0, y1 = ys[half], ys[half + 1]; h0, h1 = hs[half], hs[half + 1]
            u0, u1 = half * step / 2, (half + 1) * step / 2
            for k in range(len(E) - 1):
                # обхід проти годинникової згори: профіль іде з заходу на схід, y зростає
                fl = sl[k + 1] - sl[k]; va, vb = (0, fl) if E[k][1] < E[k + 1][1] else (fl, 0)   # v=0 внизу грані
                cu = (r * 7) % 6                                                   # стовпчик текстури для цього ребра
                m.quad(P(k, y1, h1), P(k, y0, h0), P(k + 1, y0, h0), P(k + 1, y1, h1),
                       uv('roof', u1 + cu, va), uv('roof', u0 + cu, va), uv('roof', u0 + cu, vb), uv('roof', u1 + cu, vb))
        # торці ребра на карнизах (трикутник під гребенем складки)
        for k, sg in ((0, -1), (len(E) - 1, 1)):
            a, c, b = P(k, ys[0], 0), P(k, ys[1], RIB_H), P(k, ys[2], 0)
            if sg < 0: m.tri(a, b, c, uv('trim', 0, 0), uv('trim', 1, 0), uv('trim', .5, .25))
            else: m.tri(a, c, b, uv('trim', 0, 0), uv('trim', .5, .25), uv('trim', 1, 0))
    for (xa, za), (xb, zb) in zip(PROF, PROF[1:]):
        # стеля зсередини
        a, b = (xa, za - .1), (xb, zb - .1)
        inner.quad((a[0], -Y2, a[1]), (a[0], Y2, a[1]), (b[0], Y2, b[1]), (b[0], -Y2, b[1]), *[solid('iwall')] * 4)
        # вітрові дошки по фронтонах: смуга 0.25 м під краєм покрівлі
        for yy, sg in ((ya, -1), (yb, 1)):
            A = np.array((xa, yy, za + .02)); B = np.array((xb, yy, zb + .02)); dz = np.array((0, 0, -.25))
            pts = [A + dz, B + dz, B, A] if sg < 0 else [B + dz, A + dz, A, B]
            m.quad(*pts, uv('trim', 0, 0), uv('trim', 1, 0), uv('trim', 1, .25), uv('trim', 0, .25))
            m.quad(*[p + np.array((0, -sg * .03, 0)) for p in flip(pts)], uv('trim', 0, .25), uv('trim', 1, .25), uv('trim', 1, 0), uv('trim', 0, 0))


def doors(m, inner, glass):
    y0 = -Y2; lw = SPAN / 7
    for i in range(7):
        xa = -X2 + i * lw - (.03 if i else 0); xb = -X2 + (i + 1) * lw + (.03 if i < 6 else 0)
        yy = y0 - (.14 if i % 2 else .28)                                      # дві колії
        m.box(xa, xb, yy - .05, yy, .04, ZD, lambda face, p: solid('metal'), 'ewt')
        cw = (xb - xa) / 4
        for k, v in enumerate(LEAF_COLS[i]):
            x0, x1 = xa + k * cw, xa + (k + 1) * cw; reg = 'lc_' + v; ys = yy - .05
            sw = SIZE[reg][0]
            m.quad((x0, ys, .04), (x1, ys, .04), (x1, ys, ZD), (x0, ys, ZD), uv(reg, 0, .04), uv(reg, sw, .04), uv(reg, sw, ZD), uv(reg, 0, ZD))
            m.quad((x1, yy, .04), (x0, yy, .04), (x0, yy, ZD), (x1, yy, ZD), uv(reg, 0, .04), uv(reg, sw, .04), uv(reg, sw, ZD), uv(reg, 0, ZD))
            for z0, z1 in {'P': [], 'W': [(1.5, 2.9), (2.9, 4.3)], 'L': [(1.5, 2.9)], 'H': [(2.9, 4.3)]}[v]:
                u0, u1, g0, g1 = x0 + (x1 - x0) * .1 / sw, x1 - (x1 - x0) * .1 / sw, z0 + .08, z1 - .08
                P = lambda x, z, yy=yy: (x, yy - .025, z)
                gu = lambda p, u0=u0, u1=u1, g0=g0, g1=g1: uv('glass', (p[0] - u0) / (u1 - u0) * SIZE['glass'][0], (p[2] - g0) / (g1 - g0) * SIZE['glass'][1])
                poly(glass, [P(u0, g0), P(u1, g0), P(u1, g1), P(u0, g1)], gu)
                poly(glass, [P(u1, g0), P(u0, g0), P(u0, g1), P(u1, g1)], gu)          # зсередини
        # ролики знизу
        for xr in (xa + .4, xb - .4):
            rbox(m, xr - .12, xr + .12, yy - .08, yy + .03, 0, .1, 'metal', 'sewt')
    # нижня колія в бетоні
    rbox(m, -X2 - .6, X2 + .6, y0 - .38, y0 - .02, -.2, .03, 'conc', 'snewt')
    # перемичка між верхом воріт і карнизом
    m.quad((-X2, y0, ZD), (X2, y0, ZD), (X2, y0, ZE), (-X2, y0, ZE), uv('side', 0, ZD), uv('side', SPAN, ZD), uv('side', SPAN, ZE), uv('side', 0, ZE))
    # підлога
    poly(inner, [(-X2, -Y2, .02), (X2, -Y2, .02), (X2, Y2, .02), (-X2, Y2, .02)], lambda p: uv('ifloor', (p[0] + X2) % 2, (p[1] + Y2) % 2))


def gantry(m):
    """верхня балка воріт (двотавр 0.55 м), ґратчасті стійки на рогах ангара (як на фото), балка виходить за них на 2.7 м, прожектори над стійками"""
    y0 = -Y2 - .45; xe = X2 + 3.6                                            # як на фото: балка виходить ~2.7 м за стійку
    R = lambda t, s: uv('rust', s * .9, t % 1)                               # смужка іржі вздовж стрижня
    rbox(m, -xe, xe, y0 - .06, y0 + .06, ZD + .05, ZD + .5, 'rust')                    # стінка двотавра
    for z in (ZD, ZD + .5):
        rbox(m, -xe, xe, y0 - .16, y0 + .16, z, z + .05, 'rust')                         # полиці
    for sg in (-1, 1):
        xc = sg * (X2 + .48)
        CX, CY, NP = .38, .22, 12                                              # півширина й півглибина стійки, панелей розкосів
        for dx in (-CX, CX):
            for dy in (-CY, CY):
                m.bar((xc + dx, y0 + dy, 0), (xc + dx, y0 + dy, ZD), .09, R)
        for k in range(NP):                                                    # розкоси й розпірки
            z0, z1 = k * ZD / NP, (k + 1) * ZD / NP
            a, b = (-CX, CX) if k % 2 else (CX, -CX)
            for dy in (-CY, CY):
                m.bar((xc + a, y0 + dy, z0), (xc + b, y0 + dy, z1), .05, R)
            for dx in (-CX, CX):
                m.bar((xc + dx, y0 - CY, z0), (xc + dx, y0 + CY, z1), .045, R)
                m.bar((xc + dx, y0 - CY, z1), (xc + dx, y0 + CY, z1), .045, R)
        rbox(m, xc - .55, xc + .55, y0 - .4, y0 + .4, -.2, .12, 'conc', 'nsewt')   # фундамент
        # тяга від стійки до стіни
        m.bar((xc - sg * CX, y0 + CY, ZD - .3), (sg * (X2 + .02), -Y2 + .02, ZD - .3), .08, R)
        LAMPS.append(floodlight(m, sg * (X2 + .48), y0 - .16, ZD + .27))    # прожектор над стійкою, на розі ангара
    # кабель живлення прожекторів у гофрі під верхньою полицею балки
    m.bar((-X2 - .48, y0 + .2, ZD + .47), (X2 + .48, y0 + .2, ZD + .47), .05, lambda t, s: uv('metal', s * .9, t % 1))


LAMPS = []
TILT = 20                                                                     # прожектор нахилений униз на перон, градусів


def floodlight(m, x, y, z):
    """круглий прожектор (типу ПЗС), темний, на П-подібній скобі, прикрученій до лицьової стінки балки (y - лице балки, z - середина
    її висоти), як на фото: висить перед торцем балки над стійкою й світить уперед-униз (на південь при курсі 0), донизу звисають кабелі.
    Барабан D 0.46 м, довжина 0.42 м, скло спереду, конусна кришка ззаду. Повертає точку й напрям світла."""
    L = lambda t, s: uv('lamp', s * .9, (t * 1.7) % 1)
    c = np.array((x, y - .45, z - .1))                                             # центр барабана (вісь цапф)
    a = math.radians(TILT); ax = np.array((0, -math.cos(a), -math.sin(a)))  # вісь світла
    e1 = np.array((1.0, 0, 0)); e2 = np.cross(ax, e1)                         # базис поперечного перерізу
    N = 24; R, Lf, Lb = .23, .2, .22                                          # радіус, до скла, до кришки
    ring = lambda r, t: [c + ax * t + (e1 * math.cos(2 * math.pi * k / N) + e2 * math.sin(2 * math.pi * k / N)) * r for k in range(N)]
    f, b = ring(R, Lf), ring(R, -Lb); bc = ring(R * .72, -Lb - .1)            # барабан і конусна кришка
    for k in range(N):
        k1 = (k + 1) % N; u0, u1 = k / N, (k + 1) / N
        n0, n1 = (b[k] - c + ax * Lb) / R, (b[k1] - c + ax * Lb) / R           # гладкий барабан: нормалі радіальні
        q = [(b[k], n0, uv('lamp', u0 * .95, .02)), (b[k1], n1, uv('lamp', u1 * .95, .02)), (f[k1], n1, uv('lamp', u1 * .95, .98)), (f[k], n0, uv('lamp', u0 * .95, .98))]
        m.tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        m.quad(bc[k], bc[k1], b[k1], b[k], uv('lamp', u0 * .95, .05), uv('lamp', u1 * .95, .05), uv('lamp', u1 * .95, .3), uv('lamp', u0 * .95, .3))
        m.tri(c - ax * (Lb + .1), bc[k1], bc[k], *[uv('lamp', .5, .1)] * 3)
    # скло: диск у відбивачі на 3 см углибині, обідок-козирок навколо
    fi, fo, fr = ring(R * .9, Lf - .03), ring(R * 1.06, Lf + .04), ring(R, Lf)
    lc = c + ax * (Lf - .03)
    for k in range(N):
        k1 = (k + 1) % N; ca, sa = math.cos(2 * math.pi * k / N), math.sin(2 * math.pi * k / N)
        cb, sb = math.cos(2 * math.pi * k1 / N), math.sin(2 * math.pi * k1 / N)
        m.tri(lc, fi[k], fi[k1], uv('lens', .5, .5), uv('lens', .5 + ca * .44, .5 + sa * .44), uv('lens', .5 + cb * .44, .5 + sb * .44))
        m.quad(fi[k1], fi[k], fr[k], fr[k1], *[uv('lens', .5, .03)] * 4)                    # обідок углиб
        m.quad(fr[k1], fr[k], fo[k], fo[k1], uv('lamp', 0, .5), uv('lamp', .3, .5), uv('lamp', .3, .55), uv('lamp', 0, .55))
        m.quad(fo[k], fo[k1], fr[k1], fr[k], uv('lamp', 0, .45), uv('lamp', .3, .45), uv('lamp', .3, .5), uv('lamp', 0, .5))
    # П-подібна скоба: цапфи з боків барабана, плечі назад до поперечини на лицьовій стінці балки
    yb = y - .02
    for sgn in (-1, 1):
        p0 = c + e1 * sgn * (R + .04)
        m.bar(p0 - e1 * sgn * .05, p0 + e1 * sgn * .02, .07, L)              # цапфа з гайкою
        q0 = p0 + e1 * sgn * .02
        m.bar(q0, np.array((q0[0], yb - .03, q0[2])), .05, L, .03)           # плече скоби
    m.bar(np.array((c[0] - R - .09, yb - .03, c[2])), np.array((c[0] + R + .09, yb - .03, c[2])), .06, L, .05)   # поперечина
    rbox(m, c[0] - .16, c[0] + .16, yb - .01, yb + .02, c[2] - .12, c[2] + .12, 'lamp', 'snewtb')                 # пластина на балці
    # кабелі: з кришки звисають петлею й ідуть униз по стійці
    back = c - ax * (Lb + .08)
    for dx, sag in ((-.04, .5), (.05, .8)):
        p1 = back + np.array((dx, 0, -.05)); p2 = np.array((x + np.sign(x) * (.5 + dx), y - .1, z - sag)); p3 = np.array((x + np.sign(x) * (.5 + dx), y - .1, .3))   # зовні стійки до землі
        m.bar(p1, p2, .025, lambda t, s: uv('lamp', s * .9, .9)); m.bar(p2, p3, .025, lambda t, s: uv('lamp', s * .9, .9))
    return c + ax * (Lf + .05), ax


def plinth(m):
    rbox(m, -X2 - .06, X2 + .06, -Y2 + .02, Y2 + .06, -.3, .22, 'conc', 'ewn')


def trusses(inner):
    """сталеві рами по профілю, видно крізь вікна"""
    R = solid('metal')
    for yy in np.arange(-Y2 + 3, Y2 - 2, 6.0):
        for (xa, za), (xb, zb) in zip(PROF, PROF[1:]):
            inner.bar((xa * .97, yy, za - .45), (xb * .97, yy, zb - .45), .25, R, .5)
        for sg in (-1, 1):
            inner.bar((sg * (X2 - .25), yy, 0), (sg * (X2 - .25), yy, ZE - .4), .35, R)
        inner.bar((-7.5, yy, 8.0), (7.5, yy, 8.0), .12, R)                    # затяжка


def build():
    m, inner, glass = Mesh(), Mesh(), Mesh()
    gable(m, inner, glass, True); gable(m, inner, glass, False); sides(m, inner); roof(m, inner)
    doors(m, inner, glass); gantry(m); plinth(m); trusses(inner)
    return m, inner, glass


def flat_area(meshes):
    a = 0.0
    for mesh in meshes:
        for (p0, _, u0), (p1, _, u1), (p2, _, u2) in mesh.tris:
            t = abs((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u2[0] - u0[0]) * (u1[1] - u0[1])) * W * H / 2
            if t < 2: a += np.linalg.norm(np.cross(p1 - p0, p2 - p0)) / 2
    return a


def main():
    textures()
    m, inner, glass = build()
    tex, nml = '../../textures/hangar_polygonal.png', '../../textures/hangar_polygonal_NML.png'
    path = object_path('buildings/hangar_polygonal_roof_20x30m.obj')
    # світло вночі: пляма на перон перед воротами (OBJ: x, z вгору, -y), колір лампи розжарення
    lights = []
    for p, d in LAMPS:
        lights.append('LIGHT_SPILL_CUSTOM\t%.3f\t%.3f\t%.3f\t1.0\t0.86\t0.66\t1.0\t28.0\t%.3f\t%.3f\t%.3f\t0.7' % (p[0], p[2], -p[1], d[0], d[2], -d[1]))
    vt, tris = write_obj8(path, [(0, 8000, [(inner, ['ATTR_no_blend\t0.5']), (m, []), (glass, ['ATTR_blend'] + lights)])], tex, nml,
                          '../../textures/hangar_polygonal_LIT.png')
    print('hangar_polygonal_roof_20x30m VT %d tris %d, суцільний колір зовні %.1f м2' % (vt, tris, flat_area([m])))


if __name__ == '__main__':
    main()
