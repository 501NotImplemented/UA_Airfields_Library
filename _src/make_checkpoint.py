"""В'їзд до військової частини: будівля КПП, ворота з двох стулок на цегляних стовпах (зачинені й відчинені), шлагбаум (опущений і піднятий).

Без зірок, гербів, табличок і будь-якої символіки.
Джерело: висота огорожі об'єкта з пропускним режимом не менше 2.5 м (РД 78.147-93,
https://noginsky-sc.organizations.mchs.gov.ru/uploads/document/2022-06-22/3c62dc796b1ddb79237099723b61f118.pdf), тому стулки 2.5 м.
Норм на розміри воріт, КПП і шлагбаума не знайдено; усе інше - припущення: проїзд 6 м (дві стулки по 3 м), стовпи 0.51 x 0.51 м
з червоної цегли з бетонною шапкою, стулки з профілю й листа, зелена фарба; КПП 6 x 4 м, 3 м заввишки, плаский дах,
тиньк, вікна ПВХ, цоколь 0.3 м; стріла шлагбаума 4.5 м на висоті 1 м, смуги 0.5 м червоні й білі, противага.
Осі: x схід, y північ, z вгору; при курсі 0 зовнішній бік (дорога ззовні) - південь, частина - північ.
КПП ставиться на схід від проїзду: вхід і велике вікно на південь, вікно на захід (на проїзд), вихід на північ. Ворота: стовпи на x = +-3.25, стулки
відчиняються всередину (на північ). Шлагбаум: тумба в нулі, стріла 4.5 м на схід по південний бік тумби. Запуск: python make_checkpoint.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

W = H = 1024
REG = {'brick': (0, 0, 128, 704), 'leaf': (128, 0, 512, 432), 'fs': (128, 432, 512, 256), 'fn': (128, 688, 512, 256),
       'fw': (640, 0, 384, 288), 'fe': (640, 288, 384, 288), 'conc': (640, 576, 128, 128), 'roof': (768, 576, 128, 128),
       'metal': (896, 576, 128, 128), 'glass': (640, 704, 64, 64), 'dark': (704, 704, 64, 64), 'ceil': (768, 704, 128, 64),
       'stripe': (640, 768, 384, 32), 'post': (640, 800, 128, 64), 'black': (768, 800, 64, 64)}
# вікна й двері фасадів: (u0, u1, z0, z1) у метрах, u зліва направо, якщо дивитися ззовні
OPEN = {'fs': {'win': [(2.2, 5.4, 1.0, 2.3)], 'door': [(0.6, 1.5, 0.3, 2.4)]}, 'fw': {'win': [(1.0, 3.0, 1.0, 2.3)], 'door': []},
        'fn': {'win': [(1.0, 2.5, 1.0, 2.3)], 'door': [(4.5, 5.4, 0.3, 2.4)]}, 'fe': {'win': [(1.5, 2.5, 1.4, 2.3)], 'door': []}}
SIZE = {'fs': (6.0, 3.0), 'fn': (6.0, 3.0), 'fw': (4.0, 3.0), 'fe': (4.0, 3.0)}
GREEN = np.array((52, 74, 54.))


def uv(name, u, v):
    x, y, w, h = REG[name]
    return (x + 1.5 + u * (w - 3)) / W, 1 - (y + h - 1.5 - v * (h - 3)) / H


def textures():
    rng = np.random.default_rng(20); n = lambda h, w, *s: noise(rng, h, w, *s)
    rgb = np.zeros((H, W, 3)); alpha = np.full((H, W), 255.0); relief = np.zeros((H, W)); gloss = np.full((H, W), 25.0); metal = np.zeros((H, W))

    def put(name, c, rel=None, gl=25, mt=0):
        x, y, w, h = REG[name]; rgb[y:y + h, x:x + w] = c
        if rel is not None: relief[y:y + h, x:x + w] = rel
        gloss[y:y + h, x:x + w] = gl; metal[y:y + h, x:x + w] = mt

    # цегла 250 x 65 мм, шов 10 мм, ложковий ряд з перев'язкою; регіон 0.52 x 2.86 м
    x, y, w, h = REG['brick']; ppm = w / 0.52; yy, xx = np.mgrid[0:h, 0:w]
    row = (yy / ppm / .075).astype(int); xo = (xx / ppm + (row % 2) * .13) % .26; zo = (yy / ppm) % .075
    mortar = (xo < .01) | (zo < .01)
    tone = n(h, w, 1) * 6 + np.array([rng.normal(0, 9) for _ in range(row.max() + 1)])[row] * 0
    bc = np.array((150., 72, 52)) + (tone + n(h, w, 4, 12) * 8)[..., None]
    bc[mortar] = (170, 165, 155)
    put('brick', bc, np.where(mortar, -1.0, 0.0) + n(h, w, 1) * .15)
    # стулка 3 x 2.53 м: рама з профілю 60 мм, дві поперечки, раскіс, лист; зелена фарба, іржа, бруд знизу
    x, y, w, h = REG['leaf']; ppm = w / 3.0; yy, xx = np.mgrid[0:h, 0:w]; zm = (h - yy) / ppm; um = xx / ppm
    c = GREEN + (n(h, w, 2) * 3)[..., None]
    rib = (um < .06) | (um > 2.94) | (zm < .06) | (zm > 2.47) | (abs(zm - .9) < .03) | (abs(zm - 1.7) < .03)
    rib |= abs(zm - (.06 + um * (2.41 / 2.94))) < .035
    c[rib] = GREEN * 1.12; c[(abs(um - .06) < .006) | (abs(um - 2.94) < .006)] *= .7
    rust = np.clip(n(h, w, 6, 30) * .5 - .55, 0, .7); c = c * (1 - rust[..., None]) + np.array((110., 70, 46)) * rust[..., None]
    dirt = np.clip((.5 - zm) * 1.5 + n(h, w, 8) * .2, 0, .6); c = c * (1 - dirt[..., None]) + np.array((90., 80, 62)) * dirt[..., None]
    put('leaf', c, np.where(rib, 2.0, 0.0), 45, 90)
    # фасади КПП: тиньк, цоколь 0.3 м, віконні рами ПВХ (білі), двері металеві сірі, отвори вікон прозорі
    for name, (Wm, Hm) in SIZE.items():
        x, y, w, h = REG[name]; ppm = w / Wm; yy, xx = np.mgrid[0:h, 0:w]; zm = (h - yy) / ppm; um = xx / ppm
        c = np.array((214., 204, 178)) + (n(h, w, 2) * 5 + n(h, w, 20) * 6)[..., None]
        streak = np.clip(n(h, w, 30, 3) * .4 - .2, 0, .4) * np.clip((zm - 1.5) / 1.5, 0, 1)
        c = c * (1 - streak[..., None] * .3)
        c[zm < .3] = (128, 126, 120); c[(zm >= .3) & (zm < .34)] = (110, 108, 102)
        c[zm > 2.9] *= .92
        a = np.full((h, w), 255.0)
        for u0, u1, z0, z1 in OPEN[name]['win']:
            box = (um >= u0) & (um < u1) & (zm >= z0) & (zm < z1); c[box] = (236, 236, 232)
            inner = (um >= u0 + .06) & (um < u1 - .06) & (zm >= z0 + .06) & (zm < z1 - .06)
            panes = max(1, int(round((u1 - u0) / 1.0)))
            for k in range(1, panes): inner &= ~(abs(um - (u0 + k * (u1 - u0) / panes)) < .04)
            a[inner] = 0
            sill = (um >= u0 - .05) & (um < u1 + .05) & (zm >= z0 - .06) & (zm < z0); c[sill] = (160, 160, 158)
        for u0, u1, z0, z1 in OPEN[name]['door']:
            box = (um >= u0) & (um < u1) & (zm >= z0) & (zm < z1); c[box] = (112, 116, 114)
            c[box & ((um < u0 + .04) | (um > u1 - .04) | (zm > z1 - .04))] = (84, 86, 86)
            c[(abs(um - (u1 - .12)) < .03) & (abs(zm - 1.3) < .05)] = (40, 40, 40)
        put(name, c, None, 20, 0); alpha[y:y + h, x:x + w] = a
    put('conc', np.array((150., 148, 142)) + (n(128, 128, 1) * 6 + n(128, 128, 10) * 5)[..., None], n(128, 128, 1) * .2)
    put('roof', np.array((62., 60, 58)) + (n(128, 128, 1) * 6)[..., None], n(128, 128, 1) * .3, 15)
    put('metal', np.array((140., 142, 140)) + (n(128, 128, 2) * 4)[..., None], None, 60, 150)
    put('glass', np.array((190., 202, 212)) * np.ones((64, 64, 3)), None, 235, 0); x, y, w, h = REG['glass']; alpha[y:y + h, x:x + w] = 45
    put('dark', np.full((64, 64, 3), 40.0)); put('ceil', np.full((64, 128, 3), 225.0) + (n(64, 128, 2) * 3)[..., None])
    x, y, w, h = REG['stripe']; xx = np.mgrid[0:h, 0:w][1]; ppm = w / 4.5
    put('stripe', np.where(((xx / ppm / .5).astype(int) % 2 == 0)[..., None], np.array((200., 30, 30)), np.array((238., 238, 234))), None, 70, 0)
    put('post', np.array((150., 150, 146)) * np.ones((64, 128, 3)) + (n(64, 128, 2) * 4)[..., None], None, 50, 120)
    put('black', np.full((64, 64, 3), 30.0), None, 40, 0)
    rgba = np.dstack([rgb.clip(0, 255), alpha]).astype(np.uint8)
    Image.fromarray(rgba, 'RGBA').save(texture_path('checkpoint.png'), optimize=True)
    Image.fromarray(normal_map(relief, gloss, metal), 'RGBA').resize((W // 2, H // 2), Image.BOX).save(texture_path('checkpoint_NML.png'), optimize=True)


def rbox(m, x0, x1, y0, y1, z0, z1, reg, faces='nsewtb', scale=None):
    """коробка з одним регіоном: кожна грань розтягнута на регіон (або scale = (м на u, м на v) для однорідного масштабу)"""
    def f(face, p):
        if face in 'ns': a, b, A, B = p[0] - x0, p[2] - z0, x1 - x0, z1 - z0
        elif face in 'ew': a, b, A, B = p[1] - y0, p[2] - z0, y1 - y0, z1 - z0
        else: a, b, A, B = p[0] - x0, p[1] - y0, x1 - x0, y1 - y0
        if scale: return uv(reg, min(a / scale[0], 1), min(b / scale[1], 1))
        return uv(reg, a / A if A else 0, b / B if B else 0)
    m.box(x0, x1, y0, y1, z0, z1, f, faces)


# ---------------------------------------------------------------- КПП
KX, KY, KH = 3.0, 2.0, 3.0


def kpp(near=True):
    m, glass = Mesh(), Mesh()
    walls = {'fs': ((-KX, -KY), (KX, -KY)), 'fe': ((KX, -KY), (KX, KY)), 'fn': ((KX, KY), (-KX, KY)), 'fw': ((-KX, KY), (-KX, -KY))}
    for name, ((ax, ay), (bx, by)) in walls.items():
        m.quad((ax, ay, 0), (bx, by, 0), (bx, by, KH), (ax, ay, KH), uv(name, 0, 0), uv(name, 1, 0), uv(name, 1, 1), uv(name, 0, 1))
        m.quad((ax, ay, -.25), (bx, by, -.25), (bx, by, 0), (ax, ay, 0), uv(name, 0, .01), uv(name, 1, .01), uv(name, 1, .05), uv(name, 0, .05))   # цоколь у землю
        if not near: continue
        Lw = math.hypot(bx - ax, by - ay); tx, ty = (bx - ax) / Lw, (by - ay) / Lw; nx, ny = ty, -tx        # назовні
        P = lambda u, d, z: (ax + tx * u - nx * d, ay + ty * u - ny * d, z)
        m.quad(P(Lw, .2, 0), P(0, .2, 0), P(0, .2, KH), P(Lw, .2, KH), uv(name, 1, 0), uv(name, 0, 0), uv(name, 0, 1), uv(name, 1, 1))  # внутрішній бік стіни 20 см
        for u0, u1, z0, z1 in OPEN[name]['win']:
            g = uv('glass', .5, .5)
            glass.quad(P(u0, .1, z0), P(u1, .1, z0), P(u1, .1, z1), P(u0, .1, z1), g, g, g, g)
            for (pa, pb) in (((u0, z0), (u1, z0)), ((u1, z0), (u1, z1)), ((u1, z1), (u0, z1)), ((u0, z1), (u0, z0))):   # укоси отвору
                c = uv('ceil', .5, .5)
                a0, a1 = P(pa[0], 0, pa[1]), P(pb[0], 0, pb[1]); b0, b1 = P(pa[0], .2, pa[1]), P(pb[0], .2, pb[1])
                m.quad(a1, a0, b0, b1, c, c, c, c)
    if near:
        rbox(m, -KX + .2, KX - .2, -KY + .2, KY - .2, .28, .3, 'conc', 't')                          # підлога
        c = uv('ceil', .5, .5); z = KH - .05
        m.quad((-KX, -KY, z), (-KX, KY, z), (KX, KY, z), (KX, -KY, z), c, c, c, c)                    # стеля, видно знизу
        rbox(m, -KX + .25, -KX + 1.2, -KY + .25, -KY + .9, .3, 1.05, 'dark', 'nsewt')                 # стіл чергового під вікном
    rbox(m, -KX - .3, KX + .3, -KY - .3, KY + .3, KH, KH + .2, 'metal', 'nsew')                       # звис даху з металевим карнизом
    rbox(m, -KX - .3, KX + .3, -KY - .3, KY + .3, KH + .2, KH + .2, 'roof', 't', (1.5, 1.5))
    rbox(m, -KX - .3, KX + .3, -KY - .3, KY + .3, KH, KH, 'ceil', 'b')
    for (u0, u1, z0, z1), side in ((OPEN['fs']['door'][0], 's'), (OPEN['fn']['door'][0], 'n')):      # ґанок 0.3 м перед дверима
        xa, xb = (-KX + u0 - .3, -KX + u1 + .3) if side == 's' else (KX - u1 - .3, KX - u0 + .3)
        sg = -1 if side == 's' else 1; y0 = sg * KY
        for d, z1 in ((.9, .15), (.6, .3)):                                  # дві сходинки по 15 см
            ya, yb = sorted((y0, y0 + sg * d)); rbox(m, xa, xb, ya, yb, -.2, z1, 'conc', 'nsewt', (1, 1))
    return m, glass


# ---------------------------------------------------------------- ворота
PX, PW, PH, LH = 3.25, 0.51, 2.75, 2.5           # вісь стовпа, ширина стовпа, висота стовпа без шапки, висота стулки


def pillar(m, x):
    rbox(m, x - PW / 2 - .03, x + PW / 2 + .03, -PW / 2 - .03, PW / 2 + .03, -.25, .02, 'conc', 'nsewt', (1, 1))   # фундамент
    rbox(m, x - PW / 2, x + PW / 2, -PW / 2, PW / 2, .02, PH, 'brick', 'nsew', (.52, 2.86))
    rbox(m, x - PW / 2 - .05, x + PW / 2 + .05, -PW / 2 - .05, PW / 2 + .05, PH, PH + .1, 'conc', 'nsewt', (1, 1))


def leaf(m, hinge_x, sign, angle):
    """стулка 3 м від завіси в бік sign (-1 ліва, +1 права); angle 0 - зачинена, 90 - відчинена на північ"""
    t = Mesh(); L = 3.0 - .02
    x0, x1 = (0, L) if sign < 0 else (-L, 0)
    um = lambda x: (x - x0) / L
    def f(face, p):
        u = um(p[0]) if sign < 0 else 1 - um(p[0])                          # права стулка дзеркальна до лівої: розкіс симетричний
        if face in 'ns': return uv('leaf', u if face == 's' else 1 - u, (p[2] - .1) / LH)
        return uv('leaf', .01, .5)                                           # торці кольору рами
    t.box(x0, x1, -.025, .025, .1, .1 + LH, f)
    for z in (.45, .1 + LH - .35):                                           # дві завіси
        hx0, hx1 = (-.04, .06) if sign < 0 else (-.06, .04)
        t.box(hx0, hx1, -.04, .04, z, z + .12, lambda fc, p: uv('black', .5, .5))
    rot = (-sign) * angle
    m.extend(t.transformed(rot, (hinge_x, -.12, 0)))


def gates(open_):
    m = Mesh(); pillar(m, -PX); pillar(m, PX)
    hx = PX - PW / 2 - .06                                                  # 6 см від стовпа: відчинена стулка не заходить у цеглу
    leaf(m, -hx, -1, 90 if open_ else 0); leaf(m, hx, 1, 90 if open_ else 0)
    if not open_: rbox(m, -.04, .04, -.08, -.02, .1, 1.0, 'metal', 'nsewt')                         # засув
    rbox(m, -.06, .06, -.06, .06, 0, .05, 'metal', 't')                                               # стопор у землі
    return m


# ---------------------------------------------------------------- шлагбаум
def barrier(up):
    m = Mesh(); rbox(m, -.18, .18, -.15, .15, 0, 1.05, 'post', 'nsewt')                                # тумба з приводом
    rbox(m, -.25, .25, -.2, .2, -.05, .05, 'conc', 'nsewt', (1, 1))
    arm = Mesh(); s = lambda f, p: uv('stripe', min(max((p[0]) / 4.5, 0), 1), .5) if f in 'nstb' else uv('stripe', 0, .5)
    arm.box(-.45, 4.5, -.24, -.16, -.05, .05, s)                                # стріла на осі збоку тумби (південний бік)
    cw = Mesh(); cw.box(-.65, -.25, -.26, -.14, -.09, .09, lambda f, p: uv('black', .5, .5))
    cw.box(-.06, .06, -.16, -.15, -.06, .06, lambda f, p: uv('black', .5, .5))     # вісь
    arm.extend(cw)
    if up:                                                                                             # поворот на 85 градусів навколо осі y у точці (0, 0, 1.0)
        a = math.radians(85); ca, sa = math.cos(a), math.sin(a)
        R = np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]])
        arm.tris = [tuple((R @ p + np.array([0, 0, 1.0]), R @ nn, u) for p, nn, u in t) for t in arm.tris]
    else:
        arm = arm.transformed(0, (0, 0, 1.0))
        rbox(m, 4.32, 4.4, -.24, -.16, 0, .88, 'post', 'nsewt'); rbox(m, 4.25, 4.47, -.27, -.13, .88, .95, 'post', 'nsewt')  # опора з виделкою
    m.extend(arm); return m


def main():
    textures()
    tex, nml = '../../textures/checkpoint.png', '../../textures/checkpoint_NML.png'
    nm, ng = kpp()                                                         # ~100 трикутників: один LOD, інакше здалеку вікна наскрізні
    write_obj8(object_path('buildings/checkpoint_kpp.obj'), [(0, 4000, [(nm, ['ATTR_no_blend\t0.5']), (ng, ['ATTR_blend'])])], tex, nml)
    print('checkpoint_kpp', len(nm.tris) + len(ng.tris))
    for name, mesh, lod in (('gate_steel_6m_closed', gates(False), 2000), ('gate_steel_6m_open', gates(True), 2000),
                            ('barrier_arm_down', barrier(False), 800), ('barrier_arm_up', barrier(True), 800)):
        write_obj8(object_path('fences/%s.obj' % name), [(mesh, 0, lod)], tex, nml, attrs=['ATTR_no_blend\t0.5'])
        print(name, len(mesh.tris))


if __name__ == '__main__':
    main()
