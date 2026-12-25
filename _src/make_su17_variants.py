"""Су-17М4Р (розвідник із контейнером ККР-1) і Су-17УМ3 (спарка): aircraft/su17m4r_camo, su17m4r_faded, su17um3_camo, su17um3_faded.

Основа - готовий aircraft/su17_camo (make_su17.py, «SU 17M4 (Subdive Ready)», AndanteOle, CC BY 4.0): сітка й текстури бібліотеки, джерельний GLB не потрібен.
М4Р: літак без змін, під черевом на осьовому пілоні ККР-1. Обриси контейнера - за фото Commons «Su-22» (лише огляд) і силуетом Су-17М3Р;
     довжина 5,4 м знята із силуету, тобто приблизна. Фарба контейнера лежить у вільних місцях атласу su17_*: нових текстур немає.
УМ3: нова передня частина за боковим видом «Авиация и Космонавтика» 1996-03 і фото: дві кабіни, вищий гаргрот до кіля (він же закриває
     повітрозабірник у корені кіля, якого на спарці немає), без лівої гармати. Атлас: рідний стиснуто у верхні 3/4, унизу смуга гаргрота й кабіни.
Осі: x праворуч, y ніс, z вгору, метри. Запуск: python make_su17_variants.py [тека виводу]   (без аргументу пише в _src/_tmp)"""
import os

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from library_paths import LIBRARY, object_path, texture_path
from xpobj import Mesh, write_obj8

PNG = int(os.environ.get('PNG', 9))      # 1 - швидкі проби
N = 4096; rng = np.random.default_rng(17)
PAL = dict(camo=[(38, 48, 33), (64, 90, 48), (150, 106, 68), (58, 43, 34)], faded=[(134, 110, 102), (112, 130, 92), (92, 100, 80)])


# ------------------------------------------------------------------ спільне
def load():
    """трикутники (n, 3, 8) в осях x, ніс, вгору: near, glass, far, farglass"""
    V, I, S = [], [], []
    for l in open(os.path.join(LIBRARY, 'objects/aircraft/su17_camo.obj'), encoding='utf-8'):
        if l.startswith('VT'): V.append([float(q) for q in l.split()[1:9]])
        elif l.startswith('IDX'): I += [int(q) for q in l.split()[1:]]
        elif l.startswith('TRIS'): S.append([int(q) for q in l.split()[1:3]])
    V = np.array(V); V = np.stack([V[:, 0], -V[:, 2], V[:, 1], V[:, 3], -V[:, 5], V[:, 4], V[:, 6], V[:, 7]], 1); T = V[np.array(I).reshape(-1, 3)[:, [0, 2, 1]]]
    return [T[a // 3:(a + n) // 3] for a, n in S]


def parts(T):
    """номер зв'язної деталі кожного трикутника"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    k = np.unique(np.round(T[..., :3].reshape(-1, 3), 3), axis=0, return_inverse=True)[1].reshape(-1, 3); n = k.max() + 1
    return connected_components(coo_matrix((np.ones(2 * len(k)), (np.r_[k[:, 0], k[:, 1]], np.r_[k[:, 1], k[:, 2]])), (n, n)), directed=False)[1][k[:, 0]]


def mesh(T):
    m = Mesh()
    for t in T: m.tris.append(tuple((q[:3], q[3:6], (float(q[6]), float(q[7]))) for q in t))
    return m


def surf(P, uv, flip=False, nor=None):
    """сітка (m, n, 3) з uv (m, n, 2) у пікселях -> трикутники з гладкими нормалями; нульові відкидаються"""
    P = np.asarray(P, float); m, n = P.shape[:2]
    if nor is None:
        nor = np.zeros_like(P)
        for a, b, c in (((slice(0, -1), slice(0, -1)), (slice(1, None), slice(0, -1)), (slice(1, None), slice(1, None))), ((slice(0, -1), slice(0, -1)), (slice(1, None), slice(1, None)), (slice(0, -1), slice(1, None)))):
            k = np.cross(P[b] - P[a], P[c] - P[a])
            for q in (a, b, c): nor[q] += k
        nor /= np.maximum(np.linalg.norm(nor, axis=2, keepdims=True), 1e-9)
    if flip: nor = -nor
    V = np.concatenate([P, nor, uv[..., :1] / N, 1 - uv[..., 1:] / N], 2); a, b, c, d = V[:-1, :-1], V[1:, :-1], V[1:, 1:], V[:-1, 1:]
    T = np.concatenate([np.stack([a, b, c], 2).reshape(-1, 3, 8), np.stack([a, c, d], 2).reshape(-1, 3, 8)])
    if flip: T = T[:, ::-1]
    return T[np.linalg.norm(np.cross(T[:, 1, :3] - T[:, 0, :3], T[:, 2, :3] - T[:, 0, :3]), axis=1) > 1e-7]


def quad(a, b, c, d, r):
    """плаский чотирикутник, лицем до глядача, що бачить a b c d проти годинникової; r - ділянка (x, y, w, h)"""
    P = np.array([[a, d], [b, c]], float); x, y, w, h = r; uv = np.array([[(x, y + h), (x, y)], [(x + w, y + h), (x + w, y)]], float); k = np.cross(P[1, 1] - P[0, 0], P[0, 1] - P[1, 0]); k /= np.linalg.norm(k); return surf(P, uv, nor=np.broadcast_to(k, (2, 2, 3)).copy())


def box(x0, x1, y0, y1, z0, z1, r):
    q = lambda *p: quad(*p, r); A = lambda x, y, z: (x, y, z)
    return np.concatenate([q(A(x0, y0, z0), A(x1, y0, z0), A(x1, y0, z1), A(x0, y0, z1)), q(A(x1, y1, z0), A(x0, y1, z0), A(x0, y1, z1), A(x1, y1, z1)), q(A(x1, y0, z0), A(x1, y1, z0), A(x1, y1, z1), A(x1, y0, z1)),
                           q(A(x0, y1, z0), A(x0, y0, z0), A(x0, y0, z1), A(x0, y1, z1)), q(A(x0, y0, z1), A(x1, y0, z1), A(x1, y1, z1), A(x0, y1, z1)), q(A(x0, y1, z0), A(x1, y1, z0), A(x1, y0, z0), A(x0, y0, z0))])


def cloud(h, w, s): return cv2.resize(cv2.GaussianBlur(rng.normal(size=(int(h / s) + 6, int(w / s) + 6)).astype(np.float32), (0, 0), 1.), (w, h), interpolation=cv2.INTER_CUBIC) * 3


def line(d, w=1.6): return np.clip(w + .5 - np.abs(d), 0, 1)


def nml(h, gloss, metal=0):
    """рельєф h у пікселях -> канали NORMAL_METALNESS"""
    gx, gy = np.gradient(h, axis=1), np.gradient(h, axis=0); return np.stack([128 - gx * 40, 128 - gy * 40, np.broadcast_to(metal, h.shape), np.broadcast_to(gloss, h.shape)], 2).clip(0, 255).astype(np.uint8)


def img(name): return np.array(Image.open(os.path.join(LIBRARY, 'textures', name)).convert('RGBA'))


def tidy(T):
    """одиничні нормалі, узгоджені з обходом"""
    T = T.copy(); n = T[..., 3:6]; n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9); k = np.cross(T[:, 1, :3] - T[:, 0, :3], T[:, 2, :3] - T[:, 0, :3]); l = np.linalg.norm(k, axis=1); bad = (k * n.sum(1)).sum(1) < 0
    n[bad] = (k / np.maximum(l, 1e-12)[:, None])[bad][:, None]; T[..., 3:6] = n; return T[l > 1e-8]


def write(name, tex, near, blend, far, farblend):
    near, blend, far, farblend = map(tidy, (near, blend, far, farblend))
    def lod(a, b, o, g): return (a, b, [(mesh(o), ['ATTR_no_blend\t0.5']), (mesh(g), ['ATTR_blend'])])
    print(name, 'трикутників', len(near) + len(blend), len(far) + len(farblend)); write_obj8(object_path('aircraft/%s.obj' % name), [lod(0, 220, near, blend), lod(220, 3500, far, farblend)], '../../textures/%s.png' % tex[0], '../../textures/%s.png' % tex[1])


# ------------------------------------------------------------------ Су-17М4Р
BODY, CHIN, PYL, MISC = (12, 780, 1792, 160), (1924, 780, 232, 168), (684, 962, 1120, 36), (2612, 780, 120, 256)      # вільні місця атласу su17
NOSE, LEN = 3.35, 5.4      # ніс контейнера, довжина
#        s    верх  низ  півширина
POD = [(0, .741, .739, .001), (.015, .757, .722, .017), (.06, .785, .690, .048), (.25, .855, .590, .135), (.5, .910, .495, .220), (.8, .943, .435, .270), (1.1, .953, .412, .283), (1.4, .955, .405, .285), (1.8, .955, .405, .285), (2.6, .955, .405, .285),
       (3.4, .955, .405, .285), (4.0, .950, .412, .280), (4.4, .935, .440, .255), (4.8, .900, .490, .200), (5.1, .860, .555, .135), (5.3, .820, .620, .070), (5.4, .755, .700, .012)]


def podsec(s, t):
    """точка обшивки: t 0 верх .. 1 низ"""
    a = np.array(POD); zt, zb, w = (np.interp(s, a[:, 0], a[:, i]) for i in (1, 2, 3)); q = t * np.pi; e = 2 / 2.4; c, n = np.cos(q), np.sin(q); return w * np.abs(n) ** e, (zt + zb) / 2 + (zt - zb) / 2 * np.sign(c) * np.abs(c) ** e


def pod(fine=True):
    x, y, w, h = BODY; S = np.unique(np.r_[[p[0] for p in POD], np.linspace(0, 1.4, 11), np.linspace(1.4, 5.4, 15)]) if fine else np.array([0, .25, .8, 1.4, 4, 4.8, 5.4]); t = np.linspace(0, 1, 15 if fine else 6); ss, tt = np.meshgrid(S, t, indexing='ij'); X, Z = podsec(ss, tt); out = []
    uv = np.stack([x + ss / LEN * w, y + tt * h], 2)
    for sg in (1, -1): out.append(surf(np.stack([sg * X, NOSE - ss, Z], 2), uv, flip=sg > 0))
    # гранований обтічник камер під носом: скошене переднє вікно, нижні й бокові вікна
    cx, cy, cw, ch = CHIN; f, g = NOSE - .55, NOSE - 1.0; r = NOSE - 1.45; e = NOSE - 2.2; F = (cx + 4, cy + 4, 104, 76); U = (cx + 120, cy + 4, 108, 76); C, D = (cx + 4, cy + 90, 76, 74), (cx + 88, cy + 90, 140, 74)
    a, b, c = .13, .20, .27      # півширина вікна згори, знизу, борту
    for sg in (1, -1):
        def q(*p, r=D): p = [(sg * v[0], v[1], v[2]) for v in p]; return quad(*(p if sg > 0 else p[::-1]), r)
        out += [q((c, g - .05, .56), (c + .012, r, .56), (b, r, .345), (b, g, .345)), q((a, f, .55), (c, g - .05, .56), (b, g, .345), (a + .01, f - .02, .52), r=C), q((c + .012, r, .56), (.20, e, .47), (.12, e, .40), (b, r, .345))]
    out += [quad((-a, f, .55), (a, f, .55), (b, g, .345), (-b, g, .345), F)[:, ::1], quad((-b, g, .345), (b, g, .345), (b, r, .345), (-b, r, .345), U), quad((-b, r, .345), (b, r, .345), (.12, e, .40), (-.12, e, .40), (cx + 150, cy + 100, 40, 30))]
    # пілон, рейка вздовж верху, верхні антени
    px, py, pw, ph = PYL; out.append(box(-.085, .085, -.85, 1.55, .93, 1.32, (px + 4, py + 4, pw - 8, ph - 8))); out.append(box(-.02, .02, -1.15, 2.35, .94, .972, (px + 4, py + 4, pw - 8, 8)))
    T = np.concatenate(out); return orient(T)


def orient(T):
    """лице назовні від осі контейнера"""
    c = T[..., :3].mean(1); k = np.cross(T[:, 1, :3] - T[:, 0, :3], T[:, 2, :3] - T[:, 0, :3]); A = np.array(POD); o = c.copy(); o[:, 1] = 0; o[:, 2] -= np.interp(NOSE - c[:, 1], A[:, 0], (A[:, 1] + A[:, 2]) / 2); bad = (k * o).sum(1) + k[:, 1] * (np.abs(k[:, 1]) > 3 * np.hypot(k[:, 0], k[:, 2])) * np.sign(c[:, 1] - .6) * 9 < 0
    T = T.copy(); T[bad] = T[bad][:, ::-1]; k[bad] *= -1; k /= np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1e-12); w = (T[..., 3:6] * k[:, None]).sum(2) < 0; T[..., 3:6][w] *= -1; return T


def pod_paint(tex, rel, faded):
    """фарба контейнера у вільних місцях атласу"""
    base = np.array((160, 168, 162) if not faded else (150, 152, 142), np.float32)

    def area(r, c=base):
        x, y, w, h = r; a = np.ones((h, w, 3), np.float32) * c; a *= (1 + cloud(h, w, 26) * .02 + rng.normal(0, .012, (h, w)))[..., None]; return a, np.zeros((h, w), np.float32), np.full((h, w), 95.)

    def put(r, a, hgt, gl):
        x, y, w, h = r; P = 6; a = np.pad(a, ((P, P), (P, P), (0, 0)), 'edge'); tex[y - P:y + h + P, x - P:x + w + P, :3] = a.clip(0, 255); tex[y - P:y + h + P, x - P:x + w + P, 3] = 255
        n = cv2.resize(nml(np.pad(hgt, P, 'edge'), np.pad(gl, P, 'edge')).astype(np.float32), ((w + 2 * P) // 2, (h + 2 * P) // 2), interpolation=cv2.INTER_AREA); rel[(y - P) // 2:(y + h + P) // 2, (x - P) // 2:(x + w + P) // 2] = n

    a, hg, gl = area(BODY); h, w = hg.shape; s = np.arange(w)[None] / w * LEN * np.ones((h, 1)); t = np.arange(h)[:, None] / h * np.ones((1, w)); px = w / LEN; py = h / .85
    L = np.zeros((h, w), np.float32)
    for q in (1.12, 1.85, 2.25, 2.72, 3.12, 3.61, 3.99, 4.4, 4.7): L = np.maximum(L, line((s - q) * px, 1.1))
    L = np.maximum(L, line((t - .46) * h, .8) * (s > 1.12) * (s < 4.62)); L = np.maximum(L, line((t - .13) * h, .7) * (s > .4) * (s < 4.6))
    riv = np.zeros((h, w), np.float32)
    for q in (1.08, 1.16, 1.81, 1.89, 2.21, 2.68, 2.76, 3.08, 3.57, 4.03, 4.44, 4.66): riv = np.maximum(riv, (np.abs(s - q) * px < 1.2) * ((t * h) % 11 < 2.2))
    for q in (.16, .43, .49): riv = np.maximum(riv, (np.abs(t - q) * h < 1.2) * ((s * px) % 15 < 2.6) * (s > .5) * (s < 4.6))
    a *= (1 - .5 * L - .28 * riv)[..., None]; hg -= L * 1.0 + riv * .3
    m = (s > 3.62) & (s < 3.98); a[m] = np.array((74, 88, 62)) * (1 + rng.normal(0, .03, (m.sum(), 1)))      # зелений діелектричний пояс
    rib = (s > 4.06) & (s < 4.36) & ((s * px) % 13 < 2.5); a[rib] *= .72; hg[rib] -= .6
    def disc(q, u, r, c): d = np.hypot((s - q), (t - u) * .85); k = np.clip((r - d) * px / 1.5 + .5, 0, 1)[..., None]; a[:] = a * (1 - k) + np.array(c, np.float32) * k; return d < r
    disc(1.32, .47, .065, (190, 150, 40)); disc(.22, .40, .035, (190, 150, 40)); disc(2.74, .40, .04, (186, 148, 44)); disc(3.0, .40, .035, (186, 148, 44))
    for q, u, r in ((1.62, .77, .062), (2.0, .77, .062)): disc(q, u, r + .018, (112, 118, 114)); gl[disc(q, u, r, (22, 28, 38))] = 235      # бокові камери
    for q in (1.5, 2.45, 2.95): m = (np.abs(s - q) < .10) & (np.abs(t - .32) < .012); a[m] = (150, 128, 70)      # трафарети без тексту
    a *= (1 - .16 * np.clip(cloud(h, w, 40) * .5 + (t - .75) * 1.5, 0, 1))[..., None]; k = np.clip(cloud(h, w, 9) - 2.1, 0, 1)[..., None] * .7; a = a * (1 - k) + np.array((104, 76, 54), np.float32) * k; put(BODY, a, hg, gl)
    a, hg, gl = area(CHIN); x, y = np.meshgrid(np.arange(CHIN[2]), np.arange(CHIN[3]))
    for x0, x1, y0, y1 in ((24, 88, 20, 64), (132, 170, 16, 70), (180, 216, 16, 70), ):
        f = (x >= x0 - 5) & (x < x1 + 5) & (y >= y0 - 5) & (y < y1 + 5); g = (x >= x0) & (x < x1) & (y >= y0) & (y < y1); a[f] *= .62; a[g] = (24, 30, 42); a[g] += ((x + y) % 60 < 14)[g][:, None] * np.array((14, 18, 24)); gl[g] = 240; hg[g] = -1.5
    put(CHIN, a, hg, gl); a, hg, gl = area(PYL, np.array((118, 132, 128), np.float32) if not faded else np.array((126, 128, 116), np.float32)); xx = np.arange(PYL[2])[None] * np.ones((PYL[3], 1)); q = line((xx % 187) - 90, 1.2); a *= (1 - .45 * q)[..., None]; hg -= q; put(PYL, a, hg, gl)


def m4r(T):
    P, Pf = pod(), pod(False); rel = img('su17_NML.png').astype(np.float32)
    for k, v in enumerate(('camo', 'faded')):
        tex = img('su17_%s.png' % v); pod_paint(tex, rel, v == 'faded'); Image.fromarray(tex).save(texture_path('su17_%s.png' % v), compress_level=PNG)
        write('su17m4r_' + v, ('su17_' + v, 'su17_NML'), np.concatenate([T[0], P]), T[1], np.concatenate([T[2], Pf]), T[3])
    Image.fromarray(rel.clip(0, 255).astype(np.uint8)).save(texture_path('su17_NML.png'), compress_level=PNG)


# ------------------------------------------------------------------ Су-17УМ3
KV = .75; Y0, Y1 = 7.1, -4.7; STRIP = (24, 3092, 3720, 960); SW = {k: (3800 + (i % 2) * 140, 3100 + (i // 2) * 140, 120, 120) for i, k in enumerate(('tub', 'dash', 'black', 'seal'))}; ZB = 2.40
TOP = [(7.1, 2.56), (6.65, 2.72), (6.0, 2.87), (5.85, 2.92), (5.0, 3.42), (4.8, 3.54), (4.6, 3.615), (4.3, 3.65), (3.9, 3.66), (3.26, 3.64), (2.5, 3.60), (1.33, 3.52), (.42, 3.43), (-.35, 3.30), (-1.13, 3.20), (-2.4, 3.16), (-3.7, 3.14), (-4.7, 3.13)]
WID = [(7.1, .26), (6.65, .36), (6.0, .43), (5.0, .455), (4, .47), (3, .47), (2, .455), (1, .43), (0, .39), (-1, .35), (-2, .32), (-3, .28), (-4, .21), (-4.7, .13)]


def smooth(tab, y):
    from scipy.interpolate import PchipInterpolator
    a = np.array(sorted(tab)); return PchipInterpolator(a[:, 0], a[:, 1])(y)


def hump(y, t):
    """гаргрот і ліхтар: t 0 правий борт .. 1 лівий"""
    zt, w = smooth(TOP, y), smooth(WID, y); n = np.interp(y, (-4.7, 4.3, 4.9, 5.3, 6.2, 7.1), (2.2, 2.3, 2.5, 3.0, 2.6, 2.2)); q = t * np.pi; c, s = np.cos(q), np.sin(q); return w * np.sign(c) * np.abs(c) ** (2 / n), ZB + (zt - ZB) * np.abs(s) ** (2 / n)


def inside(P, gap):
    """точка глибше gap під новою обшивкою"""
    y = np.clip(P[..., 1], Y1, Y0); zt, w = smooth(TOP, y) - gap, smooth(WID, y) - gap; h = (P[..., 2] - ZB) / (zt - ZB); return (P[..., 1] < Y0) & (P[..., 1] > Y1) & (h > 0) & (h < 1) & (np.abs(P[..., 0]) < w * (1 - np.clip(h, 0, 1) ** 2.3) ** (1 / 2.3))


def split(T, sel, size):
    """дрібнить вибрані трикутники до ребер коротших за size"""
    keep, T = T[~sel], T[sel]
    while len(T):
        e = np.linalg.norm(T[:, [1, 2, 0], :3] - T[:, :, :3], axis=2); k = e.argmax(1); big = e.max(1) > size; keep = np.concatenate([keep, T[~big]]); T, k = T[big], k[big]
        if not len(T): break
        i = np.arange(len(T)); a, b, c = T[i, k], T[i, (k + 1) % 3], T[i, (k + 2) % 3]; m = (a + b) / 2; T = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
    return keep


def carve(T, size):
    """прибирає рідну обшивку там, де тепер кабіна або вона схована під гаргротом"""
    P = T[..., :3]; near = (P[..., 1].min(1) < 5.9) & (P[..., 1].max(1) > 2.35) & (P[..., 2].max(1) > 2.3) & (np.abs(P[..., 0]).min(1) < .43); T = split(T, near, size); c = T[..., :3].mean(1)
    tub = (np.abs(c[:, 0]) < .425) & (c[:, 1] > 2.45) & (c[:, 1] < 5.72) & (c[:, 2] > 2.33); return T[~tub & ~inside(T[..., :3], .012).all(1)]


def squeeze(T): T = T.copy(); T[..., 7] = 1 - (1 - T[..., 7]) * KV; return T


def shell(ny, nt, y0, y1, back=False):
    x, r, w, h = STRIP; y = np.unique(np.r_[np.linspace(y1, y0, ny), [v[0] for v in TOP if y1 < v[0] < y0]])[::-1]; t = np.linspace(0, 1, nt); yy, tt = np.meshgrid(y, t, indexing='ij'); X, Z = hump(yy, tt); uv = np.stack([x + (Y0 - yy) / (Y0 - Y1) * w, r + tt * h], 2); P = np.stack([X, yy, Z], 2)
    T = surf(P, uv); k = np.cross(T[:, 1, :3] - T[:, 0, :3], T[:, 2, :3] - T[:, 0, :3]); up = np.median(k[:, 2]) > 0
    if not up: T = surf(P, uv, flip=True)
    if back: T = T[:, ::-1].copy(); T[..., 3:6] *= -1; T[..., :3] += T[..., 3:6] * .006
    return T


def glass_mask(P):
    """1 - скло, 0 - обшивка; ще відстань до найближчого краю скла, м (для рам)"""
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]; sill = 2.95; best = np.full(x.shape, -9., np.float32); lean = lambda bot, top: bot + (top - bot) * np.clip((z - sill) / .68, 0, 1)
    f = np.interp(y, (4.9, 5.85), (.215, .165)); W = lambda *d: np.min(d, 0)
    arch = lean(4.87, 5.02)
    best = np.maximum(best, W(f - .03 - x, y - arch - .05, 5.78 - y))                                             # лобове скло
    best = np.maximum(best, W(x - f - .03, y - arch - .05, z - sill - .015, 5.72 - y))                                # бокові скла козирка
    best = np.maximum(best, W(arch - .05 - y, y - lean(4.02, 3.84) - .045, z - sill - .02))                              # кришка передньої кабіни
    best = np.maximum(best, W(lean(3.90, 3.58) - y, y - lean(3.16, 3.44), z - sill - .03, 3.50 - z))                       # нерухоме вікно
    best = np.maximum(best, W(lean(3.12, 3.24) - y, y - 2.66, z - sill - .03, x - .17))                                    # кришка задньої кабіни
    return best


def camo_from(T, tex, P, pal):
    """класи плям гаргрота продовжують плями рідної обшивки під ним"""
    q = T[(np.abs(T[..., 0]).max(1) < .8) & (T[..., 2].min(1) > 1.95) & (T[..., 1].max(1) < 7.3) & (T[..., 1].min(1) > -5.6)]; a = np.linalg.norm(np.cross(q[:, 1, :3] - q[:, 0, :3], q[:, 2, :3] - q[:, 0, :3]), axis=1); i = rng.choice(len(q), 90000, p=a / a.sum()); u, v = rng.random((2, 90000)); f = u + v > 1; u[f], v[f] = 1 - u[f], 1 - v[f]
    s = q[i, 0] * (1 - u - v)[:, None] + q[i, 1] * u[:, None] + q[i, 2] * v[:, None]; c = tex[((1 - s[:, 7]) * N).astype(int) % N, (s[:, 6] * N).astype(int) % N, :3].astype(np.float32); pal = np.array(pal, np.float32)
    l = c.mean(1) + 1; d = np.stack([np.abs(c / l[:, None] - k / (k.mean() + 1)).sum(1) * 4 + np.abs(np.log(l / (k.mean() + 1))) for k in pal], 1); k = d.argmin(1); ok = (d.min(1) < .45) & (s[:, 5] > -.1); s, k, c = s[ok], k[ok], c[ok]
    W = np.array([1, 1, .35]); G =  cv2.resize(P.astype(np.float32), (930, 240), interpolation=cv2.INTER_AREA); n = cKDTree(s[:, :3] * W).query(G.reshape(-1, 3) * W, k=60)[1]; vote = np.stack([(k[n] == j).mean(1) for j in range(len(pal))], 1).reshape(240, 930, -1).astype(np.float32)
    vote = cv2.resize(cv2.GaussianBlur(vote, (0, 0), 3), P.shape[1::-1], interpolation=cv2.INTER_CUBIC); best = np.sort(vote, 2)[..., -1:]; w = np.exp((vote - best) / .03); w /= w.sum(2, keepdims=True); col = np.array([np.median(c[k == j], 0) if (k == j).sum() > 50 else pal[j] for j in range(len(pal))], np.float32); print('кольори плям', col.round().tolist()); return w @ col


def um3(T):
    near, _, far, _ = T; c = parts(near); drop = np.zeros(len(near), bool); cab, hud = [], []
    for i in np.unique(c):
        m = c == i; q = near[m][..., :3].reshape(-1, 3); lo, hi = q.min(0), q.max(0)
        if m.sum() < 2500 and lo[1] > 2.4 and hi[1] < 5.5 and lo[2] > 1.88 and np.abs(q[:, 0]).max() < .32: drop |= m; (hud if lo[1] > 5 else cab).append(near[m][:0 if lo[2] > 3.1 else None])
        if -.99 < q[:, 0].mean() < -.87 and 2.2 < lo[1] and hi[1] < 3.2 and lo[2] > 1.7 and hi[2] < 2.05: drop |= m; print('ліву гармату прибрано', m.sum())
    cab = np.concatenate(cab); hud = np.concatenate(hud); move = lambda a, dy, dz: a + np.array([0, dy, dz, 0, 0, 0, 0, 0])
    old = carve(near[~drop], .07); oldf = carve(far, .16); inner = squeeze(np.concatenate([move(cab, .22, .27), move(hud, -.02, .13), move(cab, -.86, .33)]))
    B = SW['black']; D = SW['dash']; U = SW['tub']; w, zs = .37, 2.93
    tub = [quad((w, 2.5, 2.36), (w, 5.42, 2.36), (w * .9, 5.42, zs), (w, 2.5, zs), U)[:, ::-1], quad((-w, 5.42, 2.36), (-w, 2.5, 2.36), (-w, 2.5, zs), (-w * .9, 5.42, zs), U)[:, ::-1], quad((-w, 2.5, 2.36), (w, 2.5, 2.36), (w, 5.7, 2.36), (-w, 5.7, 2.36), B),
           quad((w, 2.5, 2.36), (-w, 2.5, 2.36), (-.36, 2.5, 3.2), (.36, 2.5, 3.2), U), quad((.36, 2.5, 3.2), (-.36, 2.5, 3.2), (-.2, 2.5, 3.5), (.2, 2.5, 3.5), U)]
    for s in (1, -1): p = [(s * w, 2.5, zs), (s * .43, 2.5, zs), (s * .37, 5.42, zs - .02), (s * .33, 5.42, zs - .02)]; tub.append(quad(*(p if s > 0 else p[::-1]), B))
    # козирки приладних дощок: передня під лобовим склом, задня за спинкою переднього крісла
    for y, z, d in ((5.22, 2.99, .42), (3.52, 3.13, .16)):
        tub += [quad((-w, y, 2.45), (w, y, 2.45), (.33, y, z - .04), (-.33, y, z - .04), D), quad((-.33, y, z - .04), (.33, y, z - .04), (.24, y + .04, z), (-.24, y + .04, z), B), quad((-.24, y + .04, z), (.24, y + .04, z), (.17, y + d, z - .14), (-.17, y + d, z - .14), B)]
    tub.append(box(-.36, .36, 3.76, 3.80, 2.4, 3.12, B)); tub = np.concatenate(tub); k = np.cross(tub[:, 1, :3] - tub[:, 0, :3], tub[:, 2, :3] - tub[:, 0, :3]); k /= np.linalg.norm(k, axis=1, keepdims=True); tub[..., 3:6] = k[:, None]
    a, b = 5.95, 2.5; body = np.concatenate([shell(14, 33, Y0, a), shell(34, 33, b, Y1)]); can = shell(50, 41, a, b); inn = shell(50, 41, a, b, True); bodyf = np.concatenate([shell(3, 11, Y0, a), shell(7, 11, b, Y1)]); canf = shell(7, 13, a, b)
    # антена на гаргроті
    ant = [box(-.012, .012, .9, 1.12, 3.45, 3.60, SW['seal'])]
    near2 = np.concatenate([squeeze(old), inner, tub, body] + ant); far2 = np.concatenate([squeeze(oldf), tub, bodyf])
    x, r, W, H = STRIP; yy, tt = np.meshgrid(Y0 - (np.arange(W) + .5) / W * (Y0 - Y1), (np.arange(H) + .5) / H); PX, PZ = hump(yy, tt); P = np.stack([PX, yy, PZ], 2); g = glass_mask(P); px = W / (Y0 - Y1); py = H / 2.6; al = np.clip(g * px + .5, 0, 1)
    L = np.zeros((H, W), np.float32); R = np.zeros((H, W), np.float32)
    for q in (6.55, 5.98, 2.52, 2.2, 1.35, .42, -.75, -1.9, -3.1): L = np.maximum(L, line((yy - q) * px, 1.2))
    for q in (6.6, 6.5, 2.47, 2.25, 2.15, 1.4, 1.3, .47, .37, -.7, -.8, -1.85, -1.95, -3.05, -3.15): R = np.maximum(R, (np.abs(yy - q) * px < 1.3) * ((tt * H) % 13 < 2.6))
    for q in (-1.4, .9, 1.75, -2.5, .0): R = np.maximum(R, (np.abs(yy - q) * px < 1.2) * ((tt * H) % 13 < 2.4) * .7)
    L = np.maximum(L, line((yy - np.interp(PZ, (2.95, 3.63), (4.02, 3.84))) * px, 1.5) * (PZ > 2.9)); L = np.maximum(L, line((yy - np.interp(PZ, (2.95, 3.63), (4.87, 5.02))) * px, 1.5) * (PZ > 2.9)); L = np.maximum(L, line((yy - np.interp(PZ, (2.95, 3.63), (3.14, 3.34))) * px, 1.5) * (PZ > 2.9)); L = np.maximum(L, line((PZ - 2.925) * px, 1.2) * (yy < 4.95) * (yy > 2.52))
    for ya, yb, za, zb in ((1.95, 1.5, 2.85, 3.2), (.9, .55, 2.85, 3.1), (-.2, -.55, 2.8, 3.0), (-1.2, -1.6, 2.8, 2.98)):      # лючки
        d = np.maximum(np.abs(yy - (ya + yb) / 2) - (ya - yb) / 2, np.abs(PZ - (za + zb) / 2) - (zb - za) / 2); L = np.maximum(L, line(d * px, 1.1)); R = np.maximum(R, (np.abs(d + .02) * px < 1.3) * (((yy + PZ) * px) % 14 < 3) * .8)
    L *= 1 - al; R *= 1 - al; frame = np.clip(1 - np.abs(g + .018) / .018, 0, 1); hg = -L * 1.4 - R * .35 + np.clip(frame, 0, 1) * .5; nr = np.zeros((N, N, 4), np.float32)
    src = img('su17_NML.png').astype(np.float32); half = N // 2; M = np.zeros((half, half, 4), np.uint8); M[..., :2] = 128; M[..., 3] = 60; M[:int(half * KV)] = cv2.resize(src, (half, int(half * KV)), interpolation=cv2.INTER_AREA).clip(0, 255)
    pad = lambda a, p=12: np.pad(a, ((p, p), (p, p)) + ((0, 0),) * (a.ndim - 2), 'edge'); n = pad(nml(hg, np.where(al > .5, 245, 92.))).astype(np.float32); M[(r - 12) // 2:(r + H + 12) // 2, (x - 12) // 2:(x + W + 12) // 2] = cv2.resize(n, (n.shape[1] // 2, n.shape[0] // 2), interpolation=cv2.INTER_AREA); Image.fromarray(M).save(texture_path('su17um3_NML.png'), compress_level=PNG)
    for v in ('camo', 'faded'):
        t0 = img('su17_%s.png' % v); col = camo_from(near, t0, P, PAL[v]); shade = 1 + cloud(H, W, 60) * (.035 if v == 'camo' else .06) + cloud(H, W, 12) * .012; col = col * shade[..., None] * (1 - .55 * L - .22 * R)[..., None]; col *= (1 - .07 * np.clip((2.75 - PZ) / .2, 0, 1))[..., None]; e = np.clip(1 - np.abs(g + .008) / .007, 0, 1)[..., None]; col = col * (1 - e * .7) + np.array((40, 40, 36), np.float32) * e * .7
        gc = np.array((128, 148, 156), np.float32) * (1 + .12 * np.clip((PZ - 3.3) / .3, -1, 1))[..., None]; m = al[..., None]; col = col * (1 - m) + gc * m; A = 255 - al * (255 - 58); out = np.zeros((N, N, 4), np.uint8); out[..., :3] = (70, 72, 66); out[..., 3] = 255; out[:int(N * KV)] = cv2.resize(t0, (N, int(N * KV)), interpolation=cv2.INTER_AREA)
        out[r - 12:r + H + 12, x - 12:x + W + 12] = pad(np.dstack([col, A])).clip(0, 255)
        for k, q in dict(tub=(62, 78, 76), dash=(48, 54, 54), black=(26, 27, 27), seal=(62, 80, 50) if v == 'camo' else (98, 108, 82)).items(): a, b_, w_, h_ = SW[k]; out[b_ - 8:b_ + h_ + 8, a - 8:a + w_ + 8, :3] = (np.array(q) * (1 + rng.normal(0, .04, (h_ + 16, w_ + 16, 1)))).clip(0, 255)
        a, b_, w_, h_ = SW['dash']      # прилади
        for i in range(5):
            for j in range(3): cv2.circle(out, (a + 14 + i * 23, b_ + 40 + j * 28), 9, (18, 19, 20, 255), -1, cv2.LINE_AA); cv2.circle(out, (a + 14 + i * 23, b_ + 40 + j * 28), 9, (120, 124, 120, 255), 1, cv2.LINE_AA); cv2.line(out, (a + 14 + i * 23, b_ + 40 + j * 28), (a + 18 + i * 23, b_ + 34 + j * 28), (200, 200, 190, 255), 1, cv2.LINE_AA)
        Image.fromarray(out).save(texture_path('su17um3_%s.png' % v), compress_level=PNG); write('su17um3_' + v, ('su17um3_' + v, 'su17um3_NML'), near2, np.concatenate([inn, can]), far2, canf)


if __name__ == '__main__':
    T_ = load(); m4r(T_); um3(T_)
