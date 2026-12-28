"""UA_Airfields_Library: red-white apron post on a wooden cross base + An-2 stand enclosure (Drohobych apron photos 2021).
Post 1.4 m, square 6 cm, bands from the ground: white, red, white, red; cross base of two white planks 0.7 m.
Enclosure: posts every ~3 m on an octagon 22 x 17 m (chamfers 3.5 m), white rope at 0.9 m, red painted outline on the ground.
usage: python3 make_barrier_posts.py [тека виводу] -> objects/apron/barrier_post*.obj, an2_stand_barrier.obj + textures/barrier_posts.png"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from asset_kit import Kit, Z, face, turn
from library_paths import object_path
from xpobj import Mesh, write_obj8

H = 1.4
REG = {'post': (0, 0, 160, 1000), 'plank': (170, 0, 854, 200), 'rope': (170, 210, 854, 40), 'line': (170, 260, 854, 60), 'bolt': (170, 330, 64, 64)}
def tex():
    """чотири різні грані стовпчика: фарба поверх волокна, відколи до дерева на ребрах, бруд і іржа від болтів унизу"""
    K = Kit('barrier_posts', REG, 1024, 1024, (), 3); K.bind(); K.wood('post', (150, 128, 98), 4, 'y'); g = K.n('post', 40, .8); z = np.linspace(H, 0, 1000)[:, None]
    c = np.where((((z > .45) & (z < .80)) | (z > 1.05))[..., None], (172., 38, 34), (222., 221, 212)) * np.ones((1, 160, 1)) * (1 + g * .025 + K.n('post', 40) * .03)[..., None]
    x = np.arange(160) % 40; e = np.exp(-np.minimum(x, 39 - x) / 2.2)[None]; m = np.clip((K.n('post', 7, 2) * .5 + K.n('post', 24, 8) * .6 + e * 1.0 - 1.35) * 3, 0, 1); s = K.cut(K.rgb, 'post'); s[:] = c * (1 - m[..., None]) + s * m[..., None]; K.cut(K.rel, 'post')[:] = g * .3 - m
    K.blend('post', np.clip(K.n('post', 14) * .15 + np.clip((.40 - z) * 1.8, 0, .55), 0, .7), (92, 84, 66)); K.blend('post', np.clip(K.n('post', 60, 2) * .3 - .35, 0, .4), (96, 88, 74))
    K.wood('plank', (150, 132, 106), 1); m = np.clip((K.n('plank', 2, 9) * .5 + K.n('plank', 10, 30) * .7 - .95) * 3, 0, 1); s = K.cut(K.rgb, 'plank'); s[:] = np.array((214., 212, 202)) * (1 + K.n('plank', .9, 40) * .03)[..., None] * (1 - m[..., None]) + s * m[..., None]; K.cut(K.rel, 'plank')[:] -= m; K.blend('plank', np.clip(K.n('plank', 16) * .22 + .22, 0, .7), (104, 96, 76))
    K.fill('rope', (206, 202, 188), 14, 0, .06, .05); t = np.sin((np.mgrid[0:40, 0:854][1] + np.mgrid[0:40, 0:854][0] * .9) * .8); K.cut(K.rgb, 'rope')[:] *= (1 + .16 * t)[..., None]; K.cut(K.rel, 'rope')[:] += t * 1.5
    K.fill('line', (150, 52, 44), 25, 0, .06, .08); K.blend('line', np.clip((K.n('line', 3) * .5 + K.n('line', 14) * .7 - .3) * 1.6, 0, .85), (112, 108, 100)); K.paint('bolt', (120, 104, 90), 1.0, .1, 60, 80); K.save()

def rope(t, s=.5): return Z.uv('rope', (t * 1.2) % 1, .1 + .8 * abs(1 - 2 * s))

def post(lean=0.0):
    """брусок 60 x 60 мм, 1,4 м, на хрестовині з двох дощок 0,7 м; болти, фаска на верхівці"""
    m = Mesh(); s = .03; t = math.tan(math.radians(lean)); C = [(-s, -s), (s, -s), (s, s), (-s, s)]; q = lambda x, y, z: (x + t * z, y, z)
    for i in range(4):
        (a, b), (d, e) = C[i], C[(i + 1) % 4]; n = np.array(((a + d) / 2, (b + e) / 2, 0)) / s; U = lambda f, z: Z.uv('post', (i + .02 + .96 * f) / 4, z / H)
        face(m, [q(a, b, .03), q(d, e, .03), q(d, e, H - .01), q(a, b, H - .01)], n, [U(0, .03), U(1, .03), U(1, H - .01), U(0, H - .01)]); k = .7; face(m, [q(a, b, H - .01), q(d, e, H - .01), q(d * k, e * k, H), q(a * k, b * k, H)], n + (0, 0, 1), [U(0, H - .01), U(1, H - .01), U(.85, H), U(.15, H)])
    face(m, [q(a * .7, b * .7, H) for a, b in C], (0, 0, 1), [Z.uv('post', *u) for u in ((.02, .985), (.23, .985), (.23, 1), (.02, 1))])
    for along, z0 in ((0, 0.), (1, .045)):                                                      # дошки 100 x 45 мм, верхня поперек нижньої
        f = lambda face_, p: Z.uv('plank', .02 + .8 * (p[along] + .35) / .7 + .15 * along, .06 + .88 * (min(max((p[1 - along] + .05) / .1, 0), 1) if face_ in 'tb' else (p[2] - z0) / .045 * .4))
        m.box(*((-.35, .35, -.05, .05) if not along else (-.05, .05, -.35, .35)), z0, z0 + .045, f)
    for d in (-1, 1): turn(m, [(.014, 0), (.014, .002), (.009, .0021), (.009, .008), (0, .0085)], 'bolt', (0, d * .042, .09), n=6, hard=25)
    return m

def enclosure(L=22.0, W=17.0, ch=3.5, step=3.0):
    """octagon around an An-2 parked with its nose to +y; origin = stand centre"""
    m = Mesh(); hx, hy = W / 2, L / 2
    poly = [(-hx + ch, -hy), (hx - ch, -hy), (hx, -hy + ch), (hx, hy - ch), (hx - ch, hy), (-hx + ch, hy), (-hx, hy - ch), (-hx, -hy + ch)]
    rng = np.random.default_rng(7); pts = []
    for i in range(len(poly)):
        a, b = np.array(poly[i]), np.array(poly[(i + 1) % len(poly)]); L_ = np.linalg.norm(b - a); n = max(1, int(round(L_ / step)))
        for k in range(n):
            pts.append(a + (b - a) * k / n)
    tops = []
    for p in pts:
        lean = rng.uniform(-4, 4); rot = rng.uniform(0, 90)
        pm = post(abs(lean)).transformed(rot if lean > 0 else rot + 180, (p[0], p[1], 0))
        m.extend(pm); tops.append(np.array([p[0], p[1], 0.9]))
    for i in range(len(tops)):
        a, b = tops[i], tops[(i + 1) % len(tops)]
        P = [a + (b - a) * t + np.array([0, 0, -0.48 * t * (1 - t)]) for t in np.linspace(0, 1, 9)]                     # плавне провисання
        for p_, q_ in zip(P, P[1:]): m.bar(p_, q_, 0.014, rope)
    # painted outline 0.08 m wide, 1 m outside the posts
    hx2, hy2, ch2 = hx + 1.0, hy + 1.0, ch + 0.4
    poly2 = [(-hx2 + ch2, -hy2), (hx2 - ch2, -hy2), (hx2, -hy2 + ch2), (hx2, hy2 - ch2), (hx2 - ch2, hy2), (-hx2 + ch2, hy2), (-hx2, hy2 - ch2), (-hx2, -hy2 + ch2)]
    for i in range(len(poly2)):
        a, b = np.array(poly2[i]), np.array(poly2[(i + 1) % len(poly2)]); d = (b - a) / np.linalg.norm(b - a); nrm = np.array([-d[1], d[0]]) * 0.04
        q = [a - nrm, b - nrm, b + nrm, a + nrm]
        n_ = max(1, round(np.linalg.norm(b - a) / 2)); w = [(q[0] + (q[1] - q[0]) * k / n_, q[3] + (q[2] - q[3]) * k / n_) for k in range(n_ + 1)]                                 # смуга по 2 м, щоб фарба не тяглася
        for (e, f), (g, h) in zip(w, w[1:]): m.quad((*e, .015), (*g, .015), (*h, .015), (*f, .015), Z.uv('line', 0, 0), Z.uv('line', 1, 0), Z.uv('line', 1, 1), Z.uv('line', 0, 1))
    return m

def _rot(m, R, off):
    out = Mesh(); o = np.asarray(off, float)
    for t in m.tris:
        out.tris.append(tuple((R @ np.asarray(p) + o, R @ np.asarray(n), uv) for p, n, uv in t))
    return out

def Rz(a):
    a = math.radians(a); c, s_ = math.cos(a), math.sin(a); return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
def Rx(a):
    a = math.radians(a); c, s_ = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])

def stack(n_lying=10, n_standing=5):
    """posts taken off the stand and dumped in a corner: a loose pile lying on the ground, a few standing together, coiled rope"""
    m = Mesh(); rng = np.random.default_rng(12); p0 = post(0.0)
    for i in range(n_lying):
        # lie the post down: its cross base stands on edge; small random spread and yaw
        yaw = rng.uniform(-8, 8) + (180 if i % 2 else 0); layer = i // 5
        R = Rz(yaw) @ Rx(-90 + rng.uniform(-6, 6))
        off = (rng.uniform(-0.15, 0.15) + (i % 5) * 0.32 - 0.65, rng.uniform(-0.2, 0.2) - 0.7, 0.35 + layer * 0.12)
        m.extend(_rot(p0, R, off))
    for j in range(n_standing):
        R = Rz(rng.uniform(0, 90)) @ Rx(rng.uniform(-3, 3))
        m.extend(_rot(p0, R, (1.4 + (j % 3) * 0.45 + rng.uniform(-0.05, 0.05), -0.2 + (j // 3) * 0.5, 0)))
    for k in range(6):                                   # coil of rope on the ground
        r = 0.32 - k * 0.015; c = np.array([0.2, 0.9, 0.02 + k * 0.012]); N = 14
        for i in range(N):
            a0, a1 = 2 * math.pi * i / N, 2 * math.pi * (i + 1) / N
            m.bar(c + [r * math.cos(a0), r * math.sin(a0), 0], c + [r * math.cos(a1), r * math.sin(a1), 0], 0.014, rope)
    return m

if __name__ == '__main__':
    tex()
    for name, lean in (('barrier_post', 0.0), ('barrier_post_leaning', 6.0)):
        nv, nt = write_obj8(object_path('apron/' + name + '.obj'), [(post(lean), 0, 600)], '../../textures/barrier_posts.png', '../../textures/barrier_posts_NML.png', extra_header=['GLOBAL_specular\t0.5'])
        print(name, nv, nt)
    nv, nt = write_obj8(object_path('apron/an2_stand_barrier.obj'), [(enclosure(), 0, 1500)], '../../textures/barrier_posts.png', '../../textures/barrier_posts_NML.png', extra_header=['GLOBAL_specular\t0.5'])
    print('an2_stand_barrier', nv, nt)
    nv, nt = write_obj8(object_path('apron/barrier_posts_stacked.obj'), [(stack(), 0, 800)], '../../textures/barrier_posts.png', '../../textures/barrier_posts_NML.png', extra_header=['GLOBAL_specular\t0.5'])
    print('barrier_posts_stacked', nv, nt)
