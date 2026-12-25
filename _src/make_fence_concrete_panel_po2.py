# UA_Airfields_Library: concrete_panel_po2_white.fac / concrete_panel_po2_yellow.fac - standard Soviet precast concrete fence, plates PO-2
# ("плита огорожі ПО-2", 4.0 m x 2.2 m visible, 0.16 m thick) with the "rhombus" relief: flat border frame and an 8 x 4 grid
# of raised pyramids; the yellow variant stands between grey steel posts (2.6 m). Plates stand on two short legs (0.15 m above ground), 2 cm joints. Kamianets-Podilskyi:
# white along the street (bekO-YV2TQI.jpg, 2FMvUZfxyEI.jpg), yellow by the apron (mQXpJEHcJk8.jpg); the same plates
# are everywhere in Ukraine, hence the library.
# Type-2 (v1000) facade: segment along -Z from the node, wall faces +X, both sides textured (plates look alike from both).
#   python make_fence_concrete_panel_po2.py [out dir]   -> textures/concrete_panel_po2.png, textures/concrete_panel_po2_NML.png, objects/fences/concrete_panel_po2_{white,yellow}.fac
import numpy as np, sys, os
from PIL import Image, ImageFilter
from library_paths import object_path, texture_path
rng = np.random.default_rng(17)
L_SEG, H0, H1, TH, GAP = 4.0, 0.15, 2.35, 0.16, 0.02           # segment, plate bottom/top, thickness, joint
W, HH = 1024, 512                                               # one plate face per half: 256 px/m x ~233 px/m
FR = 0.12                                                       # flat border, m
NX, NY = 8, 4                                                   # pyramids (photos: ~8 x 4 rhombi per plate)
SOLID = 32                                                      # bottom rows of the atlas: grey steel for the posts

# ---- height field of one face (0..1): border flat at 0.6, pyramids rise from 0 at their edges to 1 at the apex
u = (np.arange(W) + 0.5) / W * (L_SEG - GAP); v = (np.arange(HH) + 0.5) / HH * (H1 - H0)
U, V = np.meshgrid(u, v)
inner = (U > FR) & (U < L_SEG - GAP - FR) & (V > FR) & (V < H1 - H0 - FR)
cw, ch = (L_SEG - GAP - 2 * FR) / NX, (H1 - H0 - 2 * FR) / NY
fu = ((U - FR) / cw) % 1 - 0.5; fv = ((V - FR) / ch) % 1 - 0.5
pyr = 1 - 2 * np.maximum(np.abs(fu), np.abs(fv))                # square pyramid ("rhombus" seen at an angle)
hgt = np.where(inner, 0.25 + 0.75 * pyr, 0.6)
# facet slopes (for baked light in the albedo and for the normal map)
gy0, gx0 = np.gradient(hgt * 0.035, (H1 - H0) / HH, (L_SEG - GAP) / W)
lit = np.clip(1 + 0.7 * (gy0 * 1.0 + gx0 * 0.4), 0.86, 1.14)       # light from above-left: upper facets lighter (photo)
# ---- albedo: concrete, lit pyramid facets slightly lighter, dirt at the foot, rain streaks
def face(base):
    c = np.array(base, float)[None, None, :] + rng.normal(0, 5, (HH, W, 1))
    n = np.array(Image.fromarray((rng.random((HH, W)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(14))).astype(float) / 255 - 0.5
    c += n[..., None] * 22
    c *= (0.92 + 0.12 * hgt)[..., None] * lit[..., None]        # baked occlusion in the grooves + facet light
    z = (HH - 1 - np.arange(HH))[:, None] / HH * (H1 - H0)       # height above plate bottom
    c -= (np.clip(1 - z / 0.45, 0, 1) ** 1.6)[..., None] * np.array([60, 58, 52])
    s = np.array(Image.fromarray((rng.random((1, W)) * 255).astype(np.uint8)).resize((W, 1)).filter(ImageFilter.GaussianBlur(2))).astype(float)[0] / 255
    streak = np.clip(s - 0.6, 0, 1) * 70 * np.clip(1 - (np.arange(HH)[:, None] / HH) * 1.6, 0, 1)
    c -= streak[..., None]
    return np.clip(c, 0, 255)
A = np.zeros((2 * HH, W, 4), np.uint8); A[..., 3] = 255
A[:HH, :, :3] = face((214, 214, 206))                           # white-washed (street side)
yel = Image.fromarray(face((206, 196, 104)).astype(np.uint8)).resize((W, HH - SOLID), Image.LANCZOS)
A[HH:2 * HH - SOLID, :, :3] = np.asarray(yel)                   # yellow (apron side), squeezed above the solids
A[2 * HH - SOLID:, :, :3] = (128, 131, 134)                     # grey steel posts (yellow fence, mQXpJEHcJk8.jpg)
Image.fromarray(A).save(texture_path('concrete_panel_po2.png'))
# ---- normal map from the height field (relief ~3 cm), X-Plane NORMAL_METALNESS: B metal 0, A gloss low
gy, gx = np.gradient(hgt * 0.035, (H1 - H0) / HH, (L_SEG - GAP) / W)
nx, ny = -gx, gy; nz = np.ones_like(nx); ln = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
N = np.zeros((HH, W, 4), np.uint8)
N[..., 0] = np.clip(128 + 127 * nx / ln, 0, 255); N[..., 1] = np.clip(128 + 127 * ny / ln, 0, 255); N[..., 2] = 0; N[..., 3] = 26
Ny = np.asarray(Image.fromarray(N).resize((W, HH - SOLID), Image.NEAREST))
Ns = np.zeros((SOLID, W, 4), np.uint8); Ns[..., 0] = Ns[..., 1] = 128; Ns[..., 2] = 200; Ns[..., 3] = 90
Image.fromarray(np.concatenate([N, Ny, Ns], 0)).save(texture_path('concrete_panel_po2_NML.png'))

# ---- segment mesh
def seg(v0, v1, posts=()):
    VV, II = [], []
    def quad(p, uv, n):
        b = len(VV)
        for q, t in zip(p, uv): VV.append((*q, *n, *t))
        II.extend([b, b + 2, b + 1, b, b + 3, b + 2])            # X-Plane front faces are clockwise
    h = TH / 2; za, zb = -GAP / 2, -(L_SEG - GAP / 2)
    f = [(0.0, v0), (1.0, v0), (1.0, v1), (0.0, v1)]            # face uv (u along the plate, v up)
    quad([(h, H0, za), (h, H0, zb), (h, H1, zb), (h, H1, za)], f, (1, 0, 0))
    quad([(-h, H0, zb), (-h, H0, za), (-h, H1, za), (-h, H1, zb)], f, (-1, 0, 0))
    e = [(0.0, v1 - 0.004)] * 4                                 # edges: border colour
    quad([(-h, H1, za), (h, H1, za), (h, H1, zb), (-h, H1, zb)], e, (0, 1, 0))
    quad([(-h, H0, za), (-h, H1, za), (h, H1, za), (h, H0, za)], e, (0, 0, 1))
    quad([(h, H0, zb), (h, H1, zb), (-h, H1, zb), (-h, H0, zb)], e, (0, 0, -1))
    for zc in (za - 0.35, zb + 0.35):                           # legs 0.20 x 0.12 under the plate
        lw = 0.1; lt = 0.06
        quad([(lt, 0, zc + lw), (lt, 0, zc - lw), (lt, H0, zc - lw), (lt, H0, zc + lw)], [(0.01, v1 - 0.02)] * 4, (1, 0, 0))
        quad([(-lt, 0, zc - lw), (-lt, 0, zc + lw), (-lt, H0, zc + lw), (-lt, H0, zc - lw)], [(0.01, v1 - 0.02)] * 4, (-1, 0, 0))
    gs = [(0.03, 0.01)] * 4                                     # grey steel (atlas bottom rows)
    for zc in posts:                                            # steel posts 0.10 x 0.10, 2.6 m, at the joints
        s2 = 0.05
        quad([(s2, 0, zc + s2), (s2, 0, zc - s2), (s2, 2.6, zc - s2), (s2, 2.6, zc + s2)], gs, (1, 0, 0))
        quad([(-s2, 0, zc - s2), (-s2, 0, zc + s2), (-s2, 2.6, zc + s2), (-s2, 2.6, zc - s2)], gs, (-1, 0, 0))
        quad([(-s2, 0, zc + s2), (s2, 0, zc + s2), (s2, 2.6, zc + s2), (-s2, 2.6, zc + s2)], gs, (0, 0, 1))
        quad([(s2, 0, zc - s2), (-s2, 0, zc - s2), (-s2, 2.6, zc - s2), (s2, 2.6, zc - s2)], gs, (0, 0, -1))
        quad([(-s2, 2.6, zc + s2), (s2, 2.6, zc + s2), (s2, 2.6, zc - s2), (-s2, 2.6, zc - s2)], gs, (0, 1, 0))
    Lm = ['MESH 0 2000 1 %d %d' % (len(VV), len(II))] + ['VERTEX %.4f %.4f %.4f %.4f %.4f %.4f %.5f %.5f' % v for v in VV]
    for i in range(0, len(II), 12): Lm.append('IDX ' + ' '.join(map(str, II[i:i + 12])))
    return Lm
for name, (v0, v1), posted in (('white', (0.5, 1.0), False), ('yellow', (SOLID / (2 * HH), 0.5), True)):  # fac v=0 at the bottom
    H = ['A', '1000', 'FACADE', '', 'RING 0', 'NO_ROOF_MESH', '', 'SHADER_WALL', 'TEXTURE ../../textures/concrete_panel_po2.png',
         'TEXTURE_NORMAL 1.0 ../../textures/concrete_panel_po2_NML.png', 'NORMAL_METALNESS', 'NO_BLEND 0.5', '', 'FLOOR Default']
    B = []
    for kind in ('SEGMENT', 'SEGMENT_CURVED'):
        if posted:                                              # segment 0: post at its start; 1: + post at the end
            for i, last in enumerate((False, True)):
                B += ['%s %d' % (kind, i)] + seg(v0 + 0.002, v1 - 0.002, (0.0, -L_SEG) if last else (0.0,)) + ['']
        else:
            B += ['%s 0' % kind] + seg(v0 + 0.002, v1 - 0.002) + ['']
    B += ['WALL 0 10000 0 360 Concrete']
    for n in range(1, 81): B.append('SPELLING ' + ' '.join((['0'] * (n - 1) + ['1']) if posted else ['0'] * n))
    open(object_path('fences/concrete_panel_po2_%s.fac' % name), 'w').write('\n'.join(H + B) + '\n')
print('OK concrete_panel_po2')
