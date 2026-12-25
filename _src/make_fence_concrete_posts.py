# UA_Airfields_Library: chainlink_concrete_posts.fac — grey square concrete posts every 3 m with galvanised chain-link
# (сітка-рабиця) stretched between them (Tsuniv, NE side of the apron by the containers; photo of the KDP tower).
# Own texture textures/chainlink_concrete_posts.png: top half = chain-link tile (1.5 m x 0.75 m, 50 mm diamonds, alpha-tested),
# bottom-left quarter = weathered concrete.  Type-2 facade: segment along -Z from the node, wall faces +X.
import numpy as np, sys, os
from PIL import Image, ImageDraw, ImageFilter
from library_paths import object_path, texture_path
rng = np.random.default_rng(3)
W = 512; T = np.zeros((512, 512, 4), np.uint8)
# chain-link: diamonds 17 px (~50 mm at 341 px/m); wire drawn on a 4x canvas for antialiasing
S = 4; m = Image.new('L', (W * S, 256 * S), 0); d = ImageDraw.Draw(m); c = 17 * S / 1.0
step = W * S / 30                                        # 30 diamonds across 512 px -> tiles seamlessly
for k in range(-40, 80):
    x0 = k * step
    d.line([(x0, 0), (x0 + 256 * S, 256 * S)], fill=255, width=int(1.6 * S))
    d.line([(x0, 256 * S), (x0 + 256 * S, 0)], fill=255, width=int(1.6 * S))
a = np.array(m.resize((W, 256), Image.LANCZOS)).astype(float)
g = 150 + rng.normal(0, 12, (256, W)); g = np.clip(g - 25 * (np.arange(256)[:, None] / 256) ** 2, 0, 255)
T[:256, :, 0] = g; T[:256, :, 1] = g + 3; T[:256, :, 2] = g + 6; T[:256, :, 3] = np.where(a > 60, 255, 0)
# concrete
cn = 128 + rng.normal(0, 9, (256, 128)); cn = np.array(Image.fromarray(cn.astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))).astype(float)
cn -= 18 * (1 - np.arange(256)[:, None] / 256) ** 6                          # damp, darker foot
for _ in range(25): y, x = rng.integers(0, 256), rng.integers(0, 128); cn[y:y + 3, x:x + 2] -= 25      # chips
T[256:, :128, 0] = np.clip(cn + 2, 0, 255); T[256:, :128, 1] = np.clip(cn + 2, 0, 255); T[256:, :128, 2] = np.clip(cn - 2, 0, 255); T[256:, :128, 3] = 255
Image.fromarray(T).save(texture_path('chainlink_concrete_posts.png'))

L_SEG = 3.0; PW = 0.12; PH = 1.85; M0 = 0.08; MH = 0.75     # mesh: two rows of 0.75 m tiles (0.08 .. 1.58 m)
def facemesh():
    VV = []; II = []
    def quad(p, uv, n):                                  # p CCW seen from the side the normal points to
        b = len(VV)
        for q, t in zip(p, uv): VV.append((*q, *n, *t))
        II.extend([b, b + 2, b + 1, b, b + 3, b + 2])   # X-Plane front faces are clockwise
    return VV, II, quad
CON = (0.01, 0.01, 0.24, 0.49)
def post(quad, zc):
    h = PW / 2; x0, x1, z0, z1 = -h, h, zc - h, zc + h; u0, v0, u1, v1 = CON
    uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    quad([(x1, 0, z1), (x1, 0, z0), (x1, PH, z0), (x1, PH, z1)], uv, (1, 0, 0))
    quad([(x0, 0, z0), (x0, 0, z1), (x0, PH, z1), (x0, PH, z0)], uv, (-1, 0, 0))
    quad([(x0, 0, z1), (x1, 0, z1), (x1, PH, z1), (x0, PH, z1)], uv, (0, 0, 1))
    quad([(x1, 0, z0), (x0, 0, z0), (x0, PH, z0), (x1, PH, z0)], uv, (0, 0, -1))
    quad([(x0, PH, z1), (x1, PH, z1), (x1, PH, z0), (x0, PH, z0)], [(u0, v0), (u1, v0), (u1, v0 + 0.03), (u0, v0 + 0.03)], (0, 1, 0))
def panel(quad):
    for r in range(2):
        y0 = M0 + r * MH; y1 = y0 + MH
        for k in range(2):
            za = -k * 1.5; zb = za - 1.5; uv = [(0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)]
            quad([(0, y0, za), (0, y0, zb), (0, y1, zb), (0, y1, za)], uv, (1, 0, 0))
            quad([(0, y0, zb), (0, y0, za), (0, y1, za), (0, y1, zb)], uv, (-1, 0, 0))
    for y in (M0 + 0.01, M0 + 2 * MH - 0.01):                                  # tension wires
        quad([(0.005, y - 0.006, 0), (0.005, y - 0.006, -L_SEG), (0.005, y + 0.006, -L_SEG), (0.005, y + 0.006, 0)], [(0.2, 0.3)] * 4, (1, 0, 0))
def seg(last):
    VV, II, quad = facemesh(); panel(quad); post(quad, 0.0)
    if last: post(quad, -L_SEG)
    Lm = ['MESH 0 1500 1 %d %d' % (len(VV), len(II))] + ['VERTEX %.4f %.4f %.4f %.4f %.4f %.4f %.5f %.5f' % v for v in VV]
    for i in range(0, len(II), 12): Lm.append('IDX ' + ' '.join(map(str, II[i:i + 12])))
    return Lm
H = ['A', '1000', 'FACADE', '', 'RING 0', 'NO_ROOF_MESH', '', 'SHADER_WALL', 'TEXTURE ../../textures/chainlink_concrete_posts.png', 'NO_BLEND 0.5', '', 'FLOOR Default']
B = []
for kind in ('SEGMENT', 'SEGMENT_CURVED'):
    for i, last in enumerate((False, True)): B += ['%s %d' % (kind, i)] + seg(last) + ['']
B += ['WALL 0 10000 0 360 Concrete']
for n in range(1, 81): B.append('SPELLING ' + ' '.join(['0'] * (n - 1) + ['1']))
open(object_path('fences/chainlink_concrete_posts.fac'), 'w').write('\n'.join(H + B) + '\n')
