"""Вартова вишка (сталева й дерев'яна) і паркан з колючого дроту на бетонних стовпах з козирком.

Вишка за вимогами до обладнання постів (додаток 5 до загальновійськових статутів, той самий радянський зразок;
https://zakonbase.ru/content/part/733690?print=1): кабіна на висоті не менше 5 м, кабіна 2.5 x 2.5 x 2.5 м, дах не нижче 0.4 м,
бійниці 15 x 35 см, двері 1.8 x 0.6 м. Паркан там же: висота не менше 2 м, відстань між нитками не більше 15 см;
козирок із 3-4 рядів колючого дроту за РД 78.36.003-2002 (https://files.stroyinf.ru/Data2/1/4294853/4294816400.htm).
Припущення: ноги з розставом 3.4 м унизу, розкоси, сходи з майданчиком, стрічка вікон, кольори; стовпи 0.12 x 0.12 м через 3 м,
козирок 0.5 м під 45 градусів назовні (на +X фасаду). Жодної символіки.
Осі вишки: x схід, y північ, z вгору; двері на південь. Запуск: python make_guard_post.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw

from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

W, H = 1024, 2048
REGION = {'wire': (0, 0, 1024, 512), 'outr': (0, 512, 1024, 128),
          'conc': (0, 640, 128, 384), 'steel': (128, 640, 128, 384), 'wood': (256, 640, 128, 384), 'roof': (384, 640, 640, 192),
          'dark': (384, 832, 64, 64), 'tread': (448, 832, 128, 64), 'glass': (576, 832, 64, 64), 'in_wall': (640, 832, 192, 192), 'in_door': (832, 832, 192, 192),
          'wall_steel': (0, 1024, 512, 512), 'door_steel': (512, 1024, 512, 512), 'wall_wood': (0, 1536, 512, 512), 'door_wood': (512, 1536, 512, 512)}
FENCE_H, POST, SEG = 2.45, 0.12, 3.0
STRANDS = [0.10 + 0.15 * k for k in range(16)]                    # 0.10 .. 2.35 м, крок 15 см
OUTR = 0.5                                                        # довжина козирка, 3 нитки


def uv(name, u, v):
    x, y, w, h = REGION[name]
    return (x + 1.5 + u * (w - 3)) / W, 1 - (y + h - 1.5 - v * (h - 3)) / H


def textures():
    rng = np.random.default_rng(21); n = lambda h, w, *s: noise(rng, h, w, *s)
    atlas = np.zeros((H, W, 4)); atlas[..., 3] = 255; relief = np.zeros((H, W)); gloss = np.full((H, W), 20.0); metal = np.zeros((H, W))
    mix = lambda a, b, t: a * (1 - t[..., None]) + np.asarray(b, float) * t[..., None]

    def put(name, c, height=0, gl=20.0, mt=0):
        x, y, w, h = REGION[name]; atlas[y:y + h, x:x + w, :3] = c; relief[y:y + h, x:x + w] = height; gloss[y:y + h, x:x + w] = gl; metal[y:y + h, x:x + w] = mt

    def wire_panel(name, heights, span):
        """колючий дріт: дві скручені нитки й колючки через 10 см; альфа-тест; heights у метрах від низу регіону, span - висота регіону"""
        x, y, w, h = REGION[name]; S = 4
        m = Image.new('L', (w * S, h * S), 0); d = ImageDraw.Draw(m)
        for k, z in enumerate(heights):
            yy = (1 - z / span) * h * S + rng.normal(0, 2)
            sag = lambda u: 2.5 * S * math.sin(math.pi * u / (w * S))       # провисання між стовпами
            for ph in (0, math.pi):
                pts = [(u, yy + sag(u) + 1.2 * S * math.sin(u / (6 * S) + ph)) for u in range(0, w * S + 1, S)]
                d.line(pts, fill=255, width=int(2.6 * S))
            for u in np.arange(rng.uniform(0, 34), w, 34.1):                 # 3 м = 1024 px -> колючка через 10 см
                uu = u * S; c = yy + sag(uu)
                d.line([(uu - 3 * S, c - 3 * S), (uu + 3 * S, c + 3 * S)], fill=255, width=int(1.1 * S))
                d.line([(uu - 3 * S, c + 3 * S), (uu + 3 * S, c - 3 * S)], fill=255, width=int(1.1 * S))
        a = np.array(m.resize((w, h), Image.LANCZOS)).astype(float)
        g = 118 + n(h, w, 1, 40) * 10 + n(h, w, 20) * 8; rust = np.clip(n(h, w, 6, 30) * .5 + .2, 0, 1)
        c = mix(np.stack([g, g + 2, g + 4], -1), (112, 74, 52), rust * .7)
        atlas[y:y + h, x:x + w, :3] = c; atlas[y:y + h, x:x + w, 3] = np.where(a > 70, 255, 0); gloss[y:y + h, x:x + w] = 60; metal[y:y + h, x:x + w] = 200
    wire_panel('wire', STRANDS, 2.45)
    wire_panel('outr', [0.08, 0.25, 0.42], OUTR)

    h, w = 384, 128; v = np.linspace(0, 1, h)[:, None]
    conc = np.array((132., 131., 127.)) + (n(h, w, .7) * 5 + n(h, w, 12) * 4)[..., None]
    conc = mix(conc, (86, 84, 78), np.clip((v - .86) * 5 + n(h, w, 6) * .1, 0, .6) * np.ones((h, w)))     # волога знизу
    conc = mix(conc, (78, 78, 74), np.clip(n(h, w, 1) - 2.0, 0, 1) * .8)
    put('conc', conc, n(h, w, 1) * .1)
    st = np.array((84., 92., 70.)) + (n(h, w, 1) * 4)[..., None]                                          # зелена фарба
    st = mix(st, (104, 70, 46), np.clip(n(h, w, 5, 20) * .45 - .35, 0, .8))                              # іржа патьоками
    put('steel', st, n(h, w, 1) * .1, 45, 120)
    wd = np.array((118., 112., 100.)) + (n(h, w, 40, 1.2) * 9 + n(h, w, 3) * 5)[..., None]                # сіре вивітрене дерево, волокна вздовж
    put('wood', wd, n(h, w, 30, 1) * .5)
    h, w = 192, 640; xx = np.mgrid[0:h, 0:w][1]
    corr = np.sin(xx / w * 2 * math.pi * 26)                                                                 # хвилі профлиста
    rf = np.array((92., 98., 90.)) + (corr * 9 + n(h, w, 3) * 4)[..., None]
    rf = mix(rf, (110, 76, 52), np.clip(n(h, w, 4, 24) * .35 - .3, 0, .6))
    put('roof', rf, corr * 1.5, 40, 90)
    put('dark', np.full((64, 64, 3), 26.0))
    g = np.linspace(0, 1, 64)[:, None, None]; put('glass', np.array((205., 215., 224.)) * (1 - g) + np.array((160., 172., 184.)) * g * np.ones((64, 64, 3)), 0, 235, 0)
    x, y, w, h = REGION['glass']; atlas[y:y + h, x:x + w, 3] = 45
    h, w = 64, 128; put('tread', np.array((96., 98., 92.)) + (n(h, w, 1) * 8)[..., None] + ((np.mgrid[0:h, 0:w][0] % 8 < 2) * -20)[..., None], 0, 30, 100)

    def wall(name, base, door, wood):
        """стіна кабіни 2.5 x 2.5 м (512 px): суцільна до 1.2 м, стрічка вікон 1.2-1.85 м, бійниця 35 x 15 см під вікнами"""
        x, y, w, h = REGION[name]; px = w / 2.5; z = lambda m: int(h - m * px); X = lambda m: int(m * px)
        yy, xx = np.mgrid[0:h, 0:w]
        if wood:
            c = np.array(base) + (n(h, w, 30, 1) * 8 + n(h, w, 2) * 4)[..., None]
            c[(yy % int(.16 * px)) < 2] -= 35                                                                # горизонтальні дошки 16 см
        else:
            c = np.array(base) + (n(h, w, 1) * 4)[..., None]
            c[(xx % int(.5 * px)) < 2] -= 22                                                                 # шви листів
            c = mix(c, (104, 70, 46), np.clip(n(h, w, 4, 30) * .4 - .5, 0, .6))
        c = mix(c, (60, 58, 52), np.clip((yy / h - .9) * 6, 0, .5))
        x0 = X(.85) if door else 0
        c[z(1.85):z(1.2), x0:] = (32, 36, 40)                                                                # скло
        mull = np.linspace(x0, w - 6, 4 if door else 5).astype(int)
        for k in mull: c[z(1.88):z(1.17), k:k + 6] = np.array(base) * .8                                    # рами, шибки рівні
        c[z(1.88):z(1.82), x0:] = np.array(base) * .8; c[z(1.23):z(1.17), x0:] = np.array(base) * .8
        pane = np.zeros((h, w), bool); pane[z(1.82):z(1.23), x0:] = True
        for k in mull: pane[:, k:k + 6] = False
        bx = X(1.6) if door else X(1.075)
        c[z(1.0):z(.85), bx:bx + X(.35)] = (22, 22, 22)                                                       # бійниця
        if door:
            c[z(1.8):z(0), X(.15):X(.75)] = np.array(base) * .88; c[z(1.8):z(1.78), X(.15):X(.75)] = 40
            c[:z(0), X(.15):X(.16)] = 40; c[:z(0), X(.74):X(.75)] = 40; c[z(.95):z(.9), X(.62):X(.7)] = 30   # ручка
        put(name, c, 0, 25 if wood else 40, 0 if wood else 110); atlas[y:y + h, x:x + w, 3] = np.where(pane, 0, 255)
        if name.startswith('wall_steel') or name.startswith('door_steel'):                                  # внутрішні стіни тих самих пропорцій
            rn = 'in_door' if door else 'in_wall'; ix, iy, iw, ih = REGION[rn]
            ci = np.array((150., 152., 140.)) + (n(h, w, 2) * 4)[..., None]
            ci = mix(ci, (90, 88, 80), np.clip((yy / h - .93) * 12, 0, 1)); ci[z(1.88):z(1.17), x0:] = (110, 112, 104)
            if door: ci[z(1.8):z(0), X(.15):X(.75)] = (120, 122, 112)
            a = np.where(pane, 0, 255).astype(np.uint8)
            atlas[iy:iy + ih, ix:ix + iw, :3] = np.array(Image.fromarray(ci.clip(0, 255).astype(np.uint8)).resize((iw, ih), Image.BOX))
            atlas[iy:iy + ih, ix:ix + iw, 3] = np.array(Image.fromarray(a).resize((iw, ih), Image.NEAREST))
    wall('wall_steel', (84, 92, 70), False, False); wall('door_steel', (84, 92, 70), True, False)
    wall('wall_wood', (120, 113, 100), False, True); wall('door_wood', (120, 113, 100), True, True)
    rgba = atlas.clip(0, 255).astype(np.uint8)
    Image.fromarray(rgba, 'RGBA').save(texture_path('guard_post.png'), optimize=True)
    nml = normal_map(relief, gloss, metal)
    Image.fromarray(nml, 'RGBA').resize((W // 2, H // 2), Image.BOX).save(texture_path('guard_post_NML.png'), optimize=True)


# ---------------------------------------------------------------- паркан (фасад типу 2: сегмент уздовж -Z, стіна на +X)
def fence_segment(last):
    VV, II = [], []

    def quad(p, t, nrm):
        """порядок вершин підбирається так, щоб лице дивилося по nrm (X-Plane: лице - за годинниковою)"""
        p = [np.asarray(q, float) for q in p]
        if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), nrm) < 0: p, t = p[::-1], t[::-1]
        b = len(VV); VV.extend((*q, *nrm, *s) for q, s in zip(p, t)); II.extend([b, b + 2, b + 1, b, b + 3, b + 2])

    def fbar(a, b, w, t):
        """брус квадратного перерізу w від a до b"""
        a, b = np.asarray(a, float), np.asarray(b, float); d = (b - a) / np.linalg.norm(b - a)
        s1 = np.cross(d, (0, 0, 1.0)); s1 /= np.linalg.norm(s1); s2 = np.cross(s1, d)
        cs = [(s1 + s2) * w / 2, (-s1 + s2) * w / 2, (-s1 - s2) * w / 2, (s1 - s2) * w / 2]
        for k in range(4):
            c0, c1 = cs[k], cs[(k + 1) % 4]; nrm = (c0 + c1) / np.linalg.norm(c0 + c1)
            quad([a + c0, a + c1, b + c1, b + c0], t, tuple(nrm))
        quad([b + c for c in cs], t, tuple(d)); quad([a + c for c in cs], t, tuple(-d))

    tc = lambda u0, u1, v0=0, v1=1: [uv('conc', u0, v0), uv('conc', u1, v0), uv('conc', u1, v1), uv('conc', u0, v1)]
    k45 = math.sqrt(.5); y0 = FENCE_H - .05; tip = (OUTR * k45, y0 + OUTR * k45)

    def post(zc):
        fbar((0, 0, zc), (0, FENCE_H, zc), POST, tc(0, 1))
        fbar((0, y0, zc), (tip[0], tip[1], zc), .09, tc(.1, .5, .02, .25))      # козирок під 45 градусів назовні (+X)
    post(0.0)
    if last: post(-SEG)
    tw = [uv('wire', 0, 0), uv('wire', 1, 0), uv('wire', 1, 1), uv('wire', 0, 1)]
    pw = [(0, 0, 0), (0, 0, -SEG), (0, FENCE_H, -SEG), (0, FENCE_H, 0)]
    quad(pw, tw, (1, 0, 0)); quad(pw, tw, (-1, 0, 0))
    to = [uv('outr', 0, 0), uv('outr', 1, 0), uv('outr', 1, 1), uv('outr', 0, 1)]
    po = [(0, y0, 0), (0, y0, -SEG), (tip[0], tip[1], -SEG), (tip[0], tip[1], 0)]
    quad(po, to, (-k45, k45, 0)); quad(po, to, (k45, -k45, 0))
    L = ['MESH 0 1500 1 %d %d' % (len(VV), len(II))] + ['VERTEX %.4f %.4f %.4f %.4f %.4f %.4f %.5f %.5f' % v for v in VV]
    for i in range(0, len(II), 12): L.append('IDX ' + ' '.join(map(str, II[i:i + 12])))
    return L


def fence():
    Hd = ['A', '1000', 'FACADE', '', 'RING 0', 'NO_ROOF_MESH', '', 'SHADER_WALL', 'TEXTURE ../../textures/guard_post.png',
          'TEXTURE_NORMAL 1.0 ../../textures/guard_post_NML.png', 'NORMAL_METALNESS', 'NO_BLEND 0.5', '', 'FLOOR Default']
    B = []
    for kind in ('SEGMENT', 'SEGMENT_CURVED'):
        for i, last in enumerate((False, True)): B += ['%s %d' % (kind, i)] + fence_segment(last) + ['']
    B += ['WALL 0 10000 0 360 Barbed']
    for k in range(1, 81): B.append('SPELLING ' + ' '.join(['0'] * (k - 1) + ['1']))
    open(object_path('fences/barbed_wire_concrete_posts.fac'), 'w').write('\n'.join(Hd + B) + '\n')


# ---------------------------------------------------------------- вишка
FZ, CAB, CH, LEG0 = 5.0, 1.25, 2.5, 1.7          # підлога кабіни, напівширина кабіни, висота кабіни, напівширина ніг унизу


def tower(wood, near=True):
    m = Mesh(); glass = Mesh(); mat = 'wood' if wood else 'steel'; lw, bw = (.18, .1) if wood else (.1, .06)
    sk = lambda z, s=0: uv(mat, s, min(z / 8.5, 1))
    leg = lambda z: LEG0 + (CAB - .05 - LEG0) * z / FZ
    corners = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    for sx, sy in corners:
        m.bar((sx * LEG0, sy * LEG0, 0), (sx * (CAB - .05), sy * (CAB - .05), FZ - .05), lw, sk)
        m.box(sx * LEG0 - .22, sx * LEG0 + .22, sy * LEG0 - .22, sy * LEG0 + .22, -.1, .12, lambda f, p: uv('conc', .5, .9))
    if near:
        tiers = [.3, 2.6, FZ - .1]
        for i in range(4):
            (ax, ay), (bx, by) = corners[i], corners[(i + 1) % 4]
            for z in tiers:
                m.bar((ax * leg(z), ay * leg(z), z), (bx * leg(z), by * leg(z), z), bw, sk)
            for z0, z1 in zip(tiers, tiers[1:]):
                m.bar((ax * leg(z0), ay * leg(z0), z0), (bx * leg(z1), by * leg(z1), z1), bw, sk)
                m.bar((bx * leg(z0), by * leg(z0), z0), (ax * leg(z1), ay * leg(z1), z1), bw, sk)
    tf = lambda f, p: uv('tread' if not wood else 'wood', min(max((p[0] + 2.5) / 5, 0), 1), min(max((p[1] + 2.5) / 5, 0), 1))
    m.box(-CAB - .1, CAB + .1, -CAB - .1, CAB + .1, FZ - .08, FZ + .02, tf)                                # підлога
    wm = 'wall_wood' if wood else 'wall_steel'; dm = 'door_wood' if wood else 'door_steel'
    z0, z1 = FZ, FZ + CH; c = CAB
    walls = {'s': ((-c, -c), (c, -c), dm), 'e': ((c, -c), (c, c), wm), 'n': ((c, c), (-c, c), wm), 'w': ((-c, c), (-c, -c), wm)}
    for k, ((ax, ay), (bx, by), rg) in walls.items():
        m.quad((ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1), uv(rg, 0, 0), uv(rg, 1, 0), uv(rg, 1, 1), uv(rg, 0, 1))
        ri = 'in_door' if rg == dm else 'in_wall'                                                            # внутрішній бік з тими самими вікнами
        nx, ny = (-(by - ay), bx - ax); L = math.hypot(nx, ny); nx, ny = nx / L, ny / L
        P = lambda px, py, d, zz: (px + nx * d, py + ny * d, zz)
        m.quad(P(bx, by, .04, z0), P(ax, ay, .04, z0), P(ax, ay, .04, z1), P(bx, by, .04, z1), uv(ri, 1, 0), uv(ri, 0, 0), uv(ri, 0, 1), uv(ri, 1, 1))
        u0 = .85 / (2 * c) if rg == dm else 0.0                                                             # шибки між зовнішньою й внутрішньою стіною
        ga, gb = (ax + (bx - ax) * u0, ay + (by - ay) * u0), (bx, by); gl = uv('glass', .5, .5)
        glass.quad(P(*ga, .02, z0 + 1.2), P(*gb, .02, z0 + 1.2), P(*gb, .02, z0 + 1.85), P(*ga, .02, z0 + 1.85), gl, gl, gl, gl)
    # дах-шатро: звис 0.25 м, підйом 0.5 м
    o, rz = c + .25, z1 + .5; ap = (0, 0, rz); r = 'roof'
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        a = (ax * o, ay * o, z1 - .05); b = (bx * o, by * o, z1 - .05)
        m.tri(a, b, ap, uv(r, 0, 0), uv(r, 1, 0), uv(r, .5, 1))
    wq = lambda px, py: uv('wood', (px + c) / (2 * c), (py + c) / (2 * c))                                 # стеля кабіни
    m.quad((-c, -c, z1 - .02), (-c, c, z1 - .02), (c, c, z1 - .02), (c, -c, z1 - .02), wq(-c, -c), wq(-c, c), wq(c, c), wq(c, -c))
    if not near: return m, glass
    # майданчик перед дверима (південь) і сходи вниз на схід під 60 градусів
    lx0, lx1, ly0, ly1 = -c, .45, -c - 1.0, -c
    m.box(lx0, lx1, ly0, ly1 - .02, FZ - .08, FZ + .01, tf)
    for px, py in ((lx0 + .05, ly0 + .05), (lx1 - .05, ly0 + .05)):
        m.bar((px, py, 0), (px, py, FZ - .08), bw * 1.3, sk)
    rail = lambda a, b: m.bar(a, b, .045, sk)
    for (ax, ay), (bx, by) in (((lx0, ly1), (lx0, ly0)), ((lx0, ly0), (lx1, ly0)), ((lx1, ly1), (lx1, ly0 + .74))):
        rail((ax, ay, FZ + 1.0), (bx, by, FZ + 1.0)); rail((ax, ay, FZ + .5), (bx, by, FZ + .5)); rail((bx, by, FZ), (bx, by, FZ + 1.0))
    run = FZ / math.tan(math.radians(60)); sy0, sy1 = ly0 + .02, ly0 + .72
    for yy in (sy0, sy1):
        m.bar((lx1, yy, FZ), (lx1 + run, yy, 0), .05, sk, .2)                                                 # тятиви
        rail((lx1, yy, FZ + .95), (lx1 + run, yy, .95)); rail((lx1 + run, yy, 0), (lx1 + run, yy, .95))
    m.box(lx1 + run - .2, lx1 + run + .35, sy0 - .1, sy1 + .1, -.05, .1, lambda f, p: uv('conc', .5, .5))          # бетонна подушка під сходами
    for k in range(1, 20):
        z = FZ - k * FZ / 20; x = lx1 + run * k / 20
        m.box(x - .12, x + .12, sy0 + .03, sy1 - .03, z - .03, z, tf)
    return m, glass


def main():
    textures(); fence()
    tex, nml = '../../textures/guard_post.png', '../../textures/guard_post_NML.png'
    for wood, name in ((False, 'guard_tower_steel'), (True, 'guard_tower_wood')):
        (nm, ng), (fm, fg) = tower(wood), tower(wood, False)
        lods = [(0, 500, [(nm, ['ATTR_no_blend\t0.5']), (ng, ['ATTR_blend'])]), (500, 5000, [(fm, ['ATTR_no_blend\t0.5']), (fg, ['ATTR_blend'])])]
        write_obj8(object_path('buildings/%s.obj' % name), lods, tex, nml)
        print(name, len(nm.tris) + len(ng.tris), len(fm.tris) + len(fg.tris))


if __name__ == '__main__':
    main()
