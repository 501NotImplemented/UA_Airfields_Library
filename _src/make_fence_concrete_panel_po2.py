# UA_Airfields_Library: concrete_panel_po2_white.fac / concrete_panel_po2_yellow.fac - standard Soviet precast concrete fence, plates PO-2
# ("плита огорожі ПО-2", 4.0 m x 2.2 m visible, 0.16 m thick) with the "rhombus" relief, real geometry since 1.0.1. Cell shape after the works
# drawing of plate PO-2 (series ИЖ 31-77, sheet 16, viewed at komplektst.ru): cells 450 x 450 mm, a 150 mm ridge shifted up (150 mm from the top edge, 300 mm
# from the bottom one), relief 50 mm on a 100 mm slab, frame 160 mm thick, smooth back, tapered feet. The 4 m plate П6-В
# (photo viewed at ugstroys.ru: 4000 x 2500 x 160 mm) has 9 x 4 such cells and a flat band below; scaled from that photo a cell is 415 mm.
# Assumed: frame chamfer, band height and feet width of the 4 m plate (read off photos). The yellow variant stands between grey steel posts (2.6 m). Plates stand on two short legs (0.15 m above ground), 2 cm joints. Kamianets-Podilskyi:
# white along the street (bekO-YV2TQI.jpg, 2FMvUZfxyEI.jpg), yellow by the apron (mQXpJEHcJk8.jpg); the same plates
# are everywhere in Ukraine, hence the library.
# Type-2 (v1000) facade: segment along -Z from the node, wall faces +X, relief towards +X, smooth back towards -X.
#   python make_fence_concrete_panel_po2.py [out dir]   -> textures/concrete_panel_po2.png, textures/concrete_panel_po2_NML.png, objects/fences/concrete_panel_po2_{white,yellow}.fac
import numpy as np, sys, os
from PIL import Image, ImageFilter
from library_paths import object_path, texture_path
rng = np.random.default_rng(17)
L_SEG, H0, H1, TH, GAP = 4.0, 0.15, 2.35, 0.16, 0.02           # segment, plate bottom/top, thickness, joint
W, HH = 1024, 512                                               # one plate face per half: 256 px/m x ~233 px/m
FR = 0.12                                                       # flat border, m
NX, NY = 9, 4                                                   # relief cells per plate
SOLID = 32                                                      # bottom rows of the atlas: grey steel for the posts

# ---- relief: cells 415 x 415 mm, m from the plate corner; z is depth below the frame plane
C, SX, SZ = 0.415, (L_SEG - GAP - NX * 0.415) / 2, 0.42; T1, T2 = C / 3, C * 2 / 3          # cell, side frame, bottom band (rail + flat strip)
TOPZ = SZ + NY * C                                              # top of the cells; the rest up to the plate top is the upper rail
DV, DA, CH = 0.060, 0.010, 0.022                                # valley and ridge below the frame plane, frame chamfer
u = (np.arange(W) + 0.5) / W * (L_SEG - GAP); v = (HH - 0.5 - np.arange(HH)) / HH * (H1 - H0)
U, V = np.meshgrid(u, v); fu, fz = (U - SX) % C, (V - SZ) % C
inner = (U > SX) & (U < SX + NX * C) & (V > SZ) & (V < TOPZ)
pyr = np.clip(np.minimum(np.minimum(fu, C - fu) / T1, np.minimum(fz / T2, (C - fz) / T1)), 0, 1)
hgt = np.where(inner, pyr, 1.0)                                 # only for dirt that gathers in the valleys; the light comes from the geometry
# ---- albedo: concrete, dirt in the valleys and at the foot, rain streaks, pores
def soft(a, q):                                                 # gaussian blur of a float array
    k = np.exp(-np.arange(-6, 7) ** 2 / (2 * q * q)); k /= k.sum(); return sum(w * np.roll(b, i - 6, 1) for b in [sum(w * np.roll(a, i - 6, 0) for i, w in enumerate(k))] for i, w in enumerate(k))
PORE = np.clip(soft(rng.standard_normal((HH, W)), 1.1) * 3.2 - 2.0, 0, 1)
def face(base, back=False):
    c = np.array(base, float)[None, None, :] + rng.normal(0, 5, (HH, W, 1))
    n = np.array(Image.fromarray((rng.random((HH, W)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(14))).astype(float) / 255 - 0.5
    c += n[..., None] * 22
    if not back: c *= (0.90 + 0.10 * np.clip(hgt * 2.2, 0, 1))[..., None]     # dirt along the valleys; the back is smooth
    c *= (1 - 0.35 * PORE)[..., None]
    z = (HH - 1 - np.arange(HH))[:, None] / HH * (H1 - H0)       # height above plate bottom
    c -= (np.clip(1 - z / 0.45, 0, 1) ** 1.6)[..., None] * np.array([60, 58, 52])
    s = np.array(Image.fromarray((rng.random((1, W)) * 255).astype(np.uint8)).resize((W, 1)).filter(ImageFilter.GaussianBlur(2))).astype(float)[0] / 255
    streak = np.clip(s - 0.6, 0, 1) * 70 * np.clip(1 - (np.arange(HH)[:, None] / HH) * 1.6, 0, 1)
    c -= streak[..., None]
    return np.clip(c, 0, 255)
TT = 4 * HH; A = np.zeros((TT, W, 4), np.uint8); A[..., 3] = 255   # white front, white back, yellow front, yellow back (squeezed above the solids)
squeeze = lambda a, m: np.asarray(Image.fromarray(a).resize((W, HH - SOLID), m))
for i, (base, back) in enumerate((((214, 214, 206), False), ((214, 214, 206), True), ((206, 196, 104), False), ((206, 196, 104), True))):
    q = face(base, back).astype(np.uint8); A[i * HH:(i + 1) * HH - (SOLID if i == 3 else 0), :, :3] = squeeze(q, Image.LANCZOS) if i == 3 else q
A[TT - SOLID:, :, :3] = (128, 131, 134)                         # grey steel posts (yellow fence, mQXpJEHcJk8.jpg)
Image.fromarray(A).save(texture_path('concrete_panel_po2.png'))
# ---- normal map: grain and pores only (faint: steel-formed concrete, stronger grain looks like stucco in raking sun), the relief is geometry; X-Plane NORMAL_METALNESS: B metal 0, A gloss low
g = soft(rng.standard_normal((HH, W)), 1.4) * 0.0003 - PORE * 0.0008
gy, gx = np.gradient(g, (H1 - H0) / HH, (L_SEG - GAP) / W)
nx, ny = -gx, gy; nz = np.ones_like(nx); ln = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
N = np.zeros((HH, W, 4), np.uint8)
N[..., 0] = np.clip(128 + 127 * nx / ln, 0, 255); N[..., 1] = np.clip(128 + 127 * ny / ln, 0, 255); N[..., 2] = 0; N[..., 3] = 26
Ny = squeeze(N, Image.NEAREST)
Ns = np.zeros((SOLID, W, 4), np.uint8); Ns[..., 0] = Ns[..., 1] = 128; Ns[..., 2] = 200; Ns[..., 3] = 90
Image.fromarray(np.concatenate([N, N, N, Ny, Ns], 0)).save(texture_path('concrete_panel_po2_NML.png'))

# ---- segment mesh
def seg(v0, v1, w0, w1, posts=()):                              # v0..v1 relief side, w0..w1 smooth back
    VV, II = [], []
    def quad(p, uv, n):
        b = len(VV)
        for q, t in zip(p, uv): VV.append((*q, *n, *t))
        II.extend([b, b + 2, b + 1, b, b + 3, b + 2])            # X-Plane front faces are clockwise
    h = TH / 2; za, zb = -GAP / 2, -(L_SEG - GAP / 2)
    f = [(1.0, w0), (0.0, w0), (0.0, w1), (1.0, w1)]
    LL = L_SEG - GAP; P3 = lambda a, b, d: (h - d, H0 + b, za - a); T3 = lambda a, b: (a / LL, v0 + (v1 - v0) * b / (H1 - H0))
    def poly(q):                                                # convex facet, q = [(along, up, depth)] counter-clockwise seen from +X
        p = np.array([P3(*a) for a in q]); n = np.cross(p[1] - p[0], p[2] - p[0]); n /= np.linalg.norm(n); n = n if n[0] > 0 else -n; b0 = len(VV)
        for a, t in zip(p, q): VV.append((*a, *n, *T3(t[0], t[1])))
        for k in range(1, len(q) - 1): II.extend([b0, b0 + k + 1, b0 + k])
    a0, a1, b0_, b1 = SX, SX + NX * C, SZ, TOPZ; o0, o1, u0_, u1_ = a0 - CH, a1 + CH, b0_ - CH, b1 + CH; bl = 0.13      # opening of the frame; bl = lower rail
    for q in ([(0, 0), (LL, 0), (LL, bl), (0, bl)], [(0, u1_), (LL, u1_), (LL, H1 - H0), (0, H1 - H0)], [(0, bl), (o0, bl), (o0, u1_), (0, u1_)], [(o1, bl), (LL, bl), (LL, u1_), (o1, u1_)]): poly([(a, b, 0) for a, b in q])
    poly([(o0, bl, 0), (o1, bl, 0), (a1, bl + CH, DV), (a0, bl + CH, DV)]); poly([(a0, b1, DV), (a1, b1, DV), (o1, u1_, 0), (o0, u1_, 0)]); poly([(o0, bl, 0), (a0, bl + CH, DV), (a0, b1, DV), (o0, u1_, 0)]); poly([(a1, bl + CH, DV), (o1, bl, 0), (o1, u1_, 0), (a1, b1, DV)])      # chamfers
    poly([(a0, bl + CH, DV), (a1, bl + CH, DV), (a1, b0_, DV), (a0, b0_, DV)])                                          # flat band
    for i in range(NX):
        for j in range(NY):
            x, z = a0 + i * C, b0_ + j * C; A, B_, D, E = (x, z, DV), (x + C, z, DV), (x + C, z + C, DV), (x, z + C, DV); L_, R_ = (x + T1, z + T2, DA), (x + T2, z + T2, DA)
            poly([A, B_, R_, L_]); poly([L_, R_, D, E]); poly([A, L_, E]); poly([B_, D, R_])
    quad([(-h, H0, zb), (-h, H0, za), (-h, H1, za), (-h, H1, zb)], f, (-1, 0, 0))
    e = [(0.0, v1 - 0.004)] * 4                                 # edges: border colour
    quad([(-h, H1, za), (h, H1, za), (h, H1, zb), (-h, H1, zb)], e, (0, 1, 0))
    quad([(-h, H0, za), (h, H0, za), (h, H1, za), (-h, H1, za)], e, (0, 0, 1))
    quad([(h, H0, zb), (-h, H0, zb), (-h, H1, zb), (h, H1, zb)], e, (0, 0, -1))
    g_ = [(0.01, v1 - 0.02)] * 4
    for zc, k in ((za - 0.01, -1), (zb + 0.01, 1)):              # tapered feet at the plate ends: 0.24 m at the plate, 0.15 m at the ground
        t0, t1, b1_ = zc, zc + k * 0.24, zc + k * 0.15; lo, hi = (lambda q: (min(q), max(q)))((t0, t1)); lb, hb = (lambda q: (min(q), max(q)))((t0, b1_)); w = h - 0.004
        quad([(w, 0, hb), (w, 0, lb), (w, H0, lo), (w, H0, hi)], g_, (1, 0, 0)); quad([(-w, 0, lb), (-w, 0, hb), (-w, H0, hi), (-w, H0, lo)], g_, (-1, 0, 0))
        n = np.array((0, -0.51, 0.86)); quad([(-w, 0, hb), (w, 0, hb), (w, H0, hi), (-w, H0, hi)], g_, (0, 0, 1) if k < 0 else tuple(n)); quad([(w, 0, lb), (-w, 0, lb), (-w, H0, lo), (w, H0, lo)], g_, (0, 0, -1) if k > 0 else (0, -0.51, -0.86))
    gs = [(0.03, 0.005)] * 4                                     # grey steel (atlas bottom rows)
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
for name, UV, posted in (('white', (0.752, 0.998, 0.502, 0.748), False), ('yellow', (0.252, 0.498, SOLID / TT + 0.002, 0.248), True)):  # fac v=0 at the bottom
    H = ['A', '1000', 'FACADE', '', 'RING 0', 'NO_ROOF_MESH', '', 'SHADER_WALL', 'TEXTURE ../../textures/concrete_panel_po2.png',
         'TEXTURE_NORMAL 1.0 ../../textures/concrete_panel_po2_NML.png', 'NORMAL_METALNESS', 'NO_BLEND 0.5', '', 'FLOOR Default']
    B = []
    for kind in ('SEGMENT', 'SEGMENT_CURVED'):
        if posted:                                              # segment 0: post at its start; 1: + post at the end
            for i, last in enumerate((False, True)):
                B += ['%s %d' % (kind, i)] + seg(*UV, (0.0, -L_SEG) if last else (0.0,)) + ['']
        else:
            B += ['%s 0' % kind] + seg(*UV) + ['']
    B += ['WALL 0 10000 0 360 Concrete']
    for n in range(1, 81): B.append('SPELLING ' + ' '.join((['0'] * (n - 1) + ['1']) if posted else ['0'] * n))
    open(object_path('fences/concrete_panel_po2_%s.fac' % name), 'w').write('\n'.join(H + B) + '\n')
print('OK concrete_panel_po2')
