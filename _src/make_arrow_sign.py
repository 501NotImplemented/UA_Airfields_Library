# UA_Airfields_Library signs/arrow_red.obj — low arrow-shaped pointer: red plate with a white border, pointing -X
# on the +Z face (the back shows the same arrow), on two short dark posts.  The 2-3 white characters on the real sign
# (Tsuniv landing field, video frame) are unreadable, so the plate is left without text.
import numpy as np, sys, os
from PIL import Image, ImageDraw, ImageFilter
from library_paths import object_path, texture_path
rng = np.random.default_rng(5)
L, HH, TIP, Y0, T = 0.85, 0.46, 0.20, 0.15, 0.02           # plate length, height, arrow tip length, bottom, thickness
P = [(-L / 2, 0), (-L / 2 + TIP, -HH / 2), (L / 2, -HH / 2), (L / 2, HH / 2), (-L / 2 + TIP, HH / 2)]   # x, y about centre
W, Hpx = 512, 192; sx = W / L
def px(x, y): return ((x + L / 2) * sx, Hpx / 2 - y * sx)
im = Image.new('RGB', (W, 256), (60, 58, 55)); d = ImageDraw.Draw(im)
d.polygon([px(*p) for p in P], fill=(246, 244, 238))
b = 0.035; c = 0.035 * 2.4                                    # border width; extra inset at the tip
inner = [(-L / 2 + c, 0), (-L / 2 + TIP + b * 0.4, -HH / 2 + b), (L / 2 - b, -HH / 2 + b), (L / 2 - b, HH / 2 - b), (-L / 2 + TIP + b * 0.4, HH / 2 - b)]
d.polygon([px(*p) for p in inner], fill=(176, 36, 34))
a = np.array(im).astype(float); a[:Hpx] *= (0.93 + 0.07 * np.array(Image.fromarray(rng.uniform(0, 255, (Hpx, W)).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))) / 255)[..., None]
a[:Hpx] -= 18 * (np.linspace(0, 1, Hpx)[:, None, None] ** 3)  # grime toward the bottom edge
a[Hpx:] = np.array([40, 38, 36]) + rng.normal(0, 5, (256 - Hpx, W, 1))          # post paint strip
Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(texture_path('arrow_red.png'))
def uvp(x, y): u, v = px(x, y); return (u / W, 1 - v / 256)
V = []; I = []
def poly(pts, uvs, n):
    b = len(V)
    for p, t in zip(pts, uvs): V.append([*p, *n, *t])
    for k in range(1, len(pts) - 1): I.extend([b, b + k + 1, b + k])     # CCW -> X-Plane clockwise
yc = Y0 + HH / 2
front = [(x, yc + y, T / 2) for x, y in P]; back = [(x, yc + y, -T / 2) for x, y in P][::-1]
poly(front, [uvp(x, y) for x, y in P], (0, 0, 1)); poly(back, [uvp(x, y) for x, y in P][::-1], (0, 0, -1))
EDGE = (0.5, 1 - (Hpx / 2 + HH / 2 * sx - 3) / 256)
for k in range(5):                                            # plate rim
    p0 = np.array(front[k]); p1 = np.array(front[(k + 1) % 5]); e = p1 - p0; n = np.cross(e, [0, 0, 1]); n /= np.linalg.norm(n)
    q = [p0 - [0, 0, T], p1 - [0, 0, T], p1, p0]
    if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), n) < 0: q = q[::-1]
    poly([tuple(x) for x in q], [EDGE] * 4, tuple(n))
def post(x):
    w = 0.04; x0, x1, z0, z1 = x - w / 2, x + w / 2, -T / 2 - w, -T / 2; y1 = Y0 + HH - 0.02
    uv = [(0.1, 0.05), (0.3, 0.05), (0.3, 0.2), (0.1, 0.2)]
    poly([(x0, 0, z1), (x1, 0, z1), (x1, y1, z1), (x0, y1, z1)], uv, (0, 0, 1))
    poly([(x1, 0, z0), (x0, 0, z0), (x0, y1, z0), (x1, y1, z0)], uv, (0, 0, -1))
    poly([(x1, 0, z1), (x1, 0, z0), (x1, y1, z0), (x1, y1, z1)], uv, (1, 0, 0))
    poly([(x0, 0, z0), (x0, 0, z1), (x0, y1, z1), (x0, y1, z0)], uv, (-1, 0, 0))
    poly([(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)], uv, (0, 1, 0))
post(-0.12); post(0.33)
Lw = ['I', '800', 'OBJ', '', 'TEXTURE\t../../textures/arrow_red.png', 'POINT_COUNTS\t%d\t0\t0\t%d' % (len(V), len(I)), '']
Lw += ['VT\t' + '\t'.join('%.4f' % x for x in v) for v in V] + [''] + ['IDX\t%d' % i for i in I] + ['', 'ATTR_no_blend\t0.5', 'TRIS\t0 %d' % len(I)]
open(object_path('signs/arrow_red.obj'), 'w').write('\n'.join(Lw) + '\n'); print(len(V), len(I))
