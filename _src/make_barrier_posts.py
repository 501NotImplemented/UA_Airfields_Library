"""UA_Airfields_Library: red-white apron post on a wooden cross base + An-2 stand enclosure (Drohobych apron photos 2021).
Post 1.4 m, square 6 cm, bands from the ground: white, red, white, red; cross base of two white planks 0.7 m.
Enclosure: posts every ~3 m on an octagon 22 x 17 m (chamfers 3.5 m), white rope at 0.9 m, red painted outline on the ground.
usage: python3 make_barrier_posts.py [тека виводу] -> objects/apron/barrier_post*.obj, an2_stand_barrier.obj + textures/barrier_posts.png"""
import os, sys, math
import numpy as np
from PIL import Image, ImageFilter
sys.path.insert(0, os.path.dirname(__file__))
from library_paths import object_path, texture_path
from xpobj import Mesh, write_obj8

H = 1.4
def tex():
    h, w = 256, 64
    rng = np.random.default_rng(3)
    z = np.linspace(H, 0, h)[:, None]
    c = np.where(((z > 0.45) & (z < 0.8)) | (z > 1.05), 1, 0)
    img = np.where(c[..., None] == 1, np.array([178, 42, 38.]), np.array([228, 228, 222.])) * np.ones((1, w, 1))
    n = np.array(Image.fromarray(rng.normal(0, 1, (h // 4, w // 4)).astype(np.float32), 'F').resize((w, h), Image.BICUBIC))
    img *= (0.9 + 0.08 * n)[..., None]
    chip = rng.random((h, w)) > 0.985; chip = np.array(Image.fromarray((chip * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))) > 0
    img[chip] = img[chip] * 0.3 + np.array([120, 66, 36]) * 0.7
    g = np.clip((0.3 - z) / 0.3, 0, 1); img = img * (1 - 0.5 * g[..., None]) + np.array([80, 74, 60]) * 0.5 * g[..., None]
    a = np.zeros((h, w * 4, 3)); a[:, :w] = img
    a[:, 2 * w:3 * w] = np.array([235, 235, 228.]) * (0.9 + 0.08 * n)[..., None]          # rope
    a[:, 3 * w:] = np.array([170, 48, 40.]) * (0.75 + 0.3 * n)[..., None]                 # painted line (worn)
    base = np.broadcast_to(np.array([200, 200, 194.]), (h, w, 3)) * (0.8 + 0.15 * n)[..., None]
    a[:, w:2 * w] = base
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(texture_path('barrier_posts.png'))

def post(lean=0.0):
    m = Mesh(); s = 0.03
    uv_side = lambda z, side=0.5: (0.125, min(max(z / H, 0.01), 0.99))
    top = (math.sin(math.radians(lean)) * H, 0, math.cos(math.radians(lean)) * H)
    m.bar((0, 0, 0.03), top, 2 * s, uv_side)
    bu = (0.375, 0.5)
    m.box(-0.35, 0.35, -0.05, 0.05, 0.0, 0.045, lambda f, p: bu)
    m.box(-0.05, 0.05, -0.35, 0.35, 0.045, 0.09, lambda f, p: bu)
    m.box(top[0] - s - 0.003, top[0] + s + 0.003, -s - 0.003, s + 0.003, top[2] - 0.003, top[2] + 0.01, lambda f, p: (0.125, 0.98))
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
    rope = lambda z, s=0.5: (0.625, 0.5)
    for i in range(len(tops)):
        a, b = tops[i], tops[(i + 1) % len(tops)]
        P = [a + (b - a) * t + np.array([0, 0, -0.48 * t * (1 - t)]) for t in np.linspace(0, 1, 9)]                     # плавне провисання
        for p_, q_ in zip(P, P[1:]): m.bar(p_, q_, 0.014, rope)
    # painted outline 0.08 m wide, 1 m outside the posts
    line = (0.875, 0.5); hx2, hy2, ch2 = hx + 1.0, hy + 1.0, ch + 0.4
    poly2 = [(-hx2 + ch2, -hy2), (hx2 - ch2, -hy2), (hx2, -hy2 + ch2), (hx2, hy2 - ch2), (hx2 - ch2, hy2), (-hx2 + ch2, hy2), (-hx2, hy2 - ch2), (-hx2, -hy2 + ch2)]
    for i in range(len(poly2)):
        a, b = np.array(poly2[i]), np.array(poly2[(i + 1) % len(poly2)]); d = (b - a) / np.linalg.norm(b - a); nrm = np.array([-d[1], d[0]]) * 0.04
        q = [a - nrm, b - nrm, b + nrm, a + nrm]
        m.quad(*[(x[0], x[1], 0.015) for x in q], line, line, line, line)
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
    rope = lambda z, s=0.5: (0.625, 0.5)
    for k in range(6):                                   # coil of rope on the ground
        r = 0.32 - k * 0.015; c = np.array([0.2, 0.9, 0.02 + k * 0.012]); N = 14
        for i in range(N):
            a0, a1 = 2 * math.pi * i / N, 2 * math.pi * (i + 1) / N
            m.bar(c + [r * math.cos(a0), r * math.sin(a0), 0], c + [r * math.cos(a1), r * math.sin(a1), 0], 0.014, rope)
    return m

if __name__ == '__main__':
    tex()
    for name, lean in (('barrier_post', 0.0), ('barrier_post_leaning', 6.0)):
        nv, nt = write_obj8(object_path('apron/' + name + '.obj'), [(post(lean), 0, 600)], '../../textures/barrier_posts.png', extra_header=['GLOBAL_specular\t0.5'])
        print(name, nv, nt)
    nv, nt = write_obj8(object_path('apron/an2_stand_barrier.obj'), [(enclosure(), 0, 1500)], '../../textures/barrier_posts.png', extra_header=['GLOBAL_specular\t0.5'])
    print('an2_stand_barrier', nv, nt)
    nv, nt = write_obj8(object_path('apron/barrier_posts_stacked.obj'), [(stack(), 0, 800)], '../../textures/barrier_posts.png', extra_header=['GLOBAL_specular\t0.5'])
    print('barrier_posts_stacked', nv, nt)
