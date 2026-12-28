"""Спільні засоби генераторів: аркуш текстури (фарба, бетон, цегла, дерево, іржа, рельєф) і геометрія стін, листів та тіл.

Порядок: kit = Kit('назва', {'ділянка': (x, y, w, h)}, W, H, long=(...)); ділянки long - смуги фарби на 4 м для труб і брусків;
kit.bind() вмикає атлас для Z (make_skp11) та E (make_stand_equipment); kit.paint(...), kit.save(); kit.export('тека/об'єкт', функція, LOD).
Осі: x праворуч, y вперед (північ), z вгору."""
import math

import numpy as np
from PIL import Image, ImageDraw

import make_skp11 as Z
import make_stand_equipment as E
from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

DUST, RUST, SOOT, MOSS = (np.array(c, float) for c in ((128, 115, 95), (112, 62, 36), (48, 45, 41), (84, 92, 62)))


def pot(n):
    """найближчий згори степінь двійки: інші розміри текстур X-Plane не приймає (W/TEX: size that is not a power of 2)"""
    return 1 << (int(n) - 1).bit_length()


def stretch(im):
    """розтягує зображення до сторін - степенів двійки; UV в OBJ - частки, тож моделі не міняються.
    Канали окремо: PIL множить RGB на альфу, а в _NML альфа - це блиск"""
    size = pot(im.width), pot(im.height)
    return im if size == im.size else Image.merge(im.mode, [c.resize(size, Image.BICUBIC) for c in im.split()])


class Kit:
    def __init__(self, name, reg, W=2048, H=2048, long=(), seed=7):
        self.name, self.reg, self.W, self.H, self.long = name, reg, W, H, tuple(long); self.nml = name; self.rng = np.random.default_rng(seed)
        for k, (x, y, w, h) in reg.items(): assert x >= 0 and y >= 0 and x + w <= W and y + h <= H, k
        R = list(reg.items())
        for i, (a, (x, y, w, h)) in enumerate(R):
            for b, (p, q, r, s) in R[i + 1:]: assert x + w <= p or p + r <= x or y + h <= q or q + s <= y, (a, b)
        self.rgb, self.alpha = np.full((H, W, 3), 110.), np.full((H, W), 255.)
        self.rel, self.gloss, self.metal = np.zeros((H, W)), np.full((H, W), 50.), np.zeros((H, W))

    def bind(self):
        Z.REG, Z.W, Z.H = self.reg, self.W, self.H; E.REG, E.W, E.H = self.reg, self.W, self.H; E.LONG = self.long

    # ------------------------------------------------------------ текстура
    def cut(self, a, k): x, y, w, h = self.reg[k]; return a[y:y + h, x:x + w]

    def n(self, k, *s): _, _, w, h = self.reg[k]; return noise(self.rng, h, w, *s)

    def blend(self, k, a, c): s = self.cut(self.rgb, k); a = np.clip(a, 0, 1)[..., None]; s[:] = s * (1 - a) + np.asarray(c, float) * a

    def fill(self, k, c, gloss=50, metal=0, grain=.02, cloud=.03):
        self.cut(self.rgb, k)[:] = np.asarray(c, float) * (1 + self.n(k, 1.2)[..., None] * grain + self.n(k, 24)[..., None] * cloud); self.cut(self.gloss, k)[:] = gloss; self.cut(self.metal, k)[:] = metal

    def paint(self, k, c, rust=1.6, dust=.12, gloss=85, metal=0, streak=.0):
        """фарбований метал: потертості до іржі (менший поріг rust - більше), пил, патьоки"""
        self.fill(k, c, gloss, metal); m = np.clip((self.n(k, 1.5, 2) * .5 + self.n(k, 9, 12) * .75 - rust) * 2.2, 0, 1)
        self.blend(k, m * .9, RUST * (1 + .25 * np.clip(self.n(k, 2)[..., None], -1, 1))); self.blend(k, np.clip(self.n(k, 16, 8) * .10 + dust, 0, .4), DUST)
        if streak: self.blend(k, np.clip(self.n(k, 60, 2.5) * .5 + self.n(k, 20, 12) * .5 - .5, 0, 1) * streak, RUST * .9)
        self.cut(self.rel, k)[:] -= m * .6; self.cut(self.gloss, k)[:] -= m * 60; self.cut(self.metal, k)[:] *= 1 - m

    def concrete(self, k, c=(146, 143, 134), stain=.45, panel=None, boards=0, moss=.25):
        """бетон: пори, патьоки згори, мох унизу; panel - крок швів у пікселях, boards - сліди дощок опалубки"""
        _, _, w, h = self.reg[k]; self.fill(k, c, 20, 0, .045, .05); pore = np.clip(self.n(k, 1.1) - 1.9, 0, 1); self.blend(k, pore * .8, (84, 80, 72)); r = self.cut(self.rel, k); r[:] += self.n(k, 1.5) * .12 - pore * 1.2
        self.blend(k, np.clip(self.n(k, 70, 3) * .5 + self.n(k, 24, 16) * .5 - .55, 0, 1) * stain, (92, 88, 78)); self.blend(k, np.clip(self.n(k, 14) * .4 + np.linspace(-1.2, .9, h)[:, None] - .3, 0, 1) * moss, MOSS)
        if boards:
            y = np.arange(h) % boards; e = np.clip(1.5 - np.minimum(y, boards - y), 0, 1)[:, None]; t = self.rng.normal(0, .025, h // boards + 2)[np.arange(h) // boards][:, None, None]; self.cut(self.rgb, k)[:] *= (1 + t) * (1 - .14 * e[..., None]); r[:] -= e * .7
        if panel:
            for ax, st in ((0, panel[1]), (1, panel[0])):
                q = np.arange((h, w)[ax]) % st; e = np.clip(1.8 - np.minimum(q, st - q), 0, 1); e = e[:, None] * np.ones((1, w)) if ax == 0 else e[None] * np.ones((h, 1)); self.blend(k, e * .75, (74, 70, 62)); r[:] -= e * 2

    def brick(self, k, c=(176, 172, 160), joint=(150, 146, 136), ppm=100, spread=.06):
        """цегла 250 x 65 мм із перев'язкою, ppm пікселів на метр"""
        _, _, w, h = self.reg[k]; nr = max(2, round(h / (ppm * .077)) // 2 * 2); nc = max(1, round(w / (ppm * .26))); y, x = np.mgrid[0:h, 0:w]; ry = y * nr / h; row = ry.astype(int); cx = x * nc / w + (row % 2) * .5; col = cx.astype(int) % nc
        t = self.rng.normal(0, spread, (nr, nc))[row, col]; self.fill(k, c, 22, 0, .05, .03); s = self.cut(self.rgb, k); s[:] *= (1 + t)[..., None]
        e = np.minimum(np.minimum(ry % 1, 1 - ry % 1) * h / nr, np.minimum(cx % 1, 1 - cx % 1) * w / nc); j = np.clip(1.6 - e, 0, 1); self.blend(k, j * .8, joint); self.cut(self.rel, k)[:] -= j * 1.3; self.blend(k, np.clip(self.n(k, 60, 5) * .5 - .55, 0, .5), (104, 98, 86))

    def wood(self, k, c=(128, 108, 82), boards=1, axis='x', gloss=22):
        """дошки з волокнами вздовж u (axis='x') чи v"""
        _, _, w, h = self.reg[k]; s = (.9, 40) if axis == 'x' else (40, .9); self.fill(k, c, gloss, 0, .03, .03); g = self.n(k, *s); self.cut(self.rgb, k)[:] *= 1 + g[..., None] * .085; self.cut(self.rel, k)[:] += g * .35
        self.blend(k, np.clip(self.n(k, *((4, 30) if axis == 'x' else (30, 4))) * .25 - .1, 0, .35), (84, 74, 60)); L = h if axis == 'x' else w; st = L / boards
        if boards > 1:
            q = np.arange(L); i = (q / st).astype(int); e = np.clip(1.6 - np.minimum(q % st, st - q % st), 0, 1); t = self.rng.normal(0, .06, boards + 1)[i]
            e, t = (e[:, None] * np.ones((1, w)), t[:, None] * np.ones((1, w))) if axis == 'x' else (e[None] * np.ones((h, 1)), t[None] * np.ones((h, 1))); self.cut(self.rgb, k)[:] *= (1 + t)[..., None]; self.blend(k, e * .8, (40, 36, 30)); self.cut(self.rel, k)[:] -= e * 2

    def corrugated(self, k, c, waves, rust=1.6, gloss=80, metal=60, axis='x', amp=3.):
        """хвиля або профлист: waves хвиль поперек ділянки"""
        self.paint(k, c, rust, .10, gloss, metal, .4); _, _, w, h = self.reg[k]; q = np.arange(w if axis == 'x' else h) / (w if axis == 'x' else h) * waves * 2 * math.pi; s = np.sin(q); s = s[None] * np.ones((h, 1)) if axis == 'x' else s[:, None] * np.ones((1, w))
        self.cut(self.rgb, k)[:] *= (1 + .10 * s)[..., None]; self.cut(self.rel, k)[:] += s * amp

    def lines(self, k, us=(), vs=(), w=2, dark=.6, depth=1.6, rivets=0, light=False):
        """шви на частках u, v ділянки; rivets - крок заклепок у пікселях поряд зі швом"""
        x, y, rw, rh = self.reg[k]; f = 1 / dark if light else dark
        for u in us: a = x + min(max(int(u * rw), 0), rw - w); self.rgb[y:y + rh, a:a + w] *= f; self.rel[y:y + rh, a:a + w] -= depth
        for v in vs: b = y + min(max(int((1 - v) * rh), 0), rh - w); self.rgb[b:b + w, x:x + rw] *= f; self.rel[b:b + w, x:x + rw] -= depth
        if rivets:
            for u in us:
                for t in range(4, rh - 4, rivets): self.dot(x + min(max(int(u * rw) + 5, 2), rw - 3), y + t)
            for v in vs:
                for t in range(4, rw - 4, rivets): self.dot(x + t, y + min(max(int((1 - v) * rh) + 5, 2), rh - 3))

    def dot(self, px, py): self.rgb[py - 1:py + 2, px - 1:px + 2] *= .86; self.rel[py - 1:py + 2, px - 1:px + 2] += 1.1

    def draw(self, k, fn):
        """малюнок поверх ділянки: fn(ImageDraw, w, h)"""
        _, _, w, h = self.reg[k]; s = self.cut(self.rgb, k); im = Image.fromarray(s.clip(0, 255).astype(np.uint8)); fn(ImageDraw.Draw(im), w, h); s[:] = np.asarray(im).astype(float)

    def save(self, size_nml=2, alpha=None, nml=True):
        alpha = (self.alpha < 255).any() if alpha is None else alpha; im = np.concatenate([self.rgb, self.alpha[..., None]], 2) if alpha else self.rgb
        stretch(Image.fromarray(im.clip(0, 255).astype(np.uint8))).save(texture_path(self.name + '.png'), optimize=True)
        if not nml: return
        nm = np.asarray(normal_map(self.rel, self.gloss, 0)).copy(); nm[..., 2] = self.metal.clip(0, 255); nm = Image.fromarray(nm, 'RGBA')
        stretch(nm.resize((self.W // size_nml, self.H // size_nml), Image.BOX)).save(texture_path(self.nml + '_NML.png'), optimize=True)

    # ------------------------------------------------------------ вивід
    def export(self, path, fn, lods=((False, 0, 150), (True, 150, 1200)), header=(), glass=None, **kw):
        """fn(m, **kw) будує сітку (Z.LOW каже, який LOD); glass(m, **kw) - прозоре скло окремою частиною"""
        self.bind(); L = []; first = None
        for low, a, b in lods:
            Z.LOW = low; E._k[0] = 5; m = Mesh(); fn(m, **kw); Z.tidy(m); parts = [(m, [])]
            if glass: g = Mesh(); glass(g, **kw); parts = [(m, ['ATTR_no_blend 0.5']), (g, ['ATTR_blend'])] if g.tris else parts
            L.append((a, b, parts)); first = first or m
        Z.LOW = False; write_obj8(object_path(path + '.obj'), L, '../../textures/%s.png' % self.name, '../../textures/%s_NML.png' % self.nml, extra_header=header)
        P = np.array([q[0] for t in first.tris for q in t]); print(path, [sum(len(p[0].tris) for p in l[2]) for l in L], P.min(0).round(2), P.max(0).round(2))


# ---------------------------------------------------------------- геометрія
def mirrored(add, uv, reg, tris, lo=0., hi=1.):
    """трикутники [(точка, нормаль, (u, v))] з дзеркальним повтором текстури reg; ріже їх по лініях згину, щоб текстура на них не змазувалася.
    add(точки, нормалі, uv), uv(reg, u, v)"""
    T = [list(t) for t in tris]
    for c in (0, 1):
        out = []
        while T:
            P = T.pop(); v = [q[2][c] for q in P]; cut = np.floor(min(v) + 5e-3) + 1
            if max(v) <= cut + 5e-3: out.append(P); continue
            for s in (-1, 1):
                R = []
                for a, b, d, e in zip(P, P[1:] + P[:1], v, v[1:] + v[:1]):
                    if (d - cut) * s >= 0: R.append(a)
                    if (d - cut) * (e - cut) < -1e-12: f = (cut - d) / (e - d); R.append(tuple(np.asarray(a[i], float) * (1 - f) + np.asarray(b[i], float) * f for i in range(3)))
                if len(R) > 2: (out if s < 0 else T).append(R)
        T = out
    f = lambda q: 1 - abs(q % 2 - 1)
    for P in T:
        for i in range(1, len(P) - 1): t = (P[0], P[i], P[i + 1]); add([q[0] for q in t], [q[1] for q in t], [uv(reg, f(q[2][0]), lo + (hi - lo) * f(q[2][1])) for q in t])


def made(fn, *a, **k): m = Mesh(); fn(m, *a, **k); return m


def moved(src, x=0, y=0, z=0, yaw=0, roll=0, pitch=0, s=1.):
    """крен навколо y, тангаж навколо x, поворот у плані (радіани), перенесення"""
    cy, sy, cr, sr, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cr, 0, sr], [0, 1, 0], [-sr, 0, cr]]); out = Mesh()
    out.tris = [tuple((R @ np.asarray(p) * s + (x, y, z), R @ np.asarray(n), u) for p, n, u in t) for t in src.tris]; return out


def put(m, fn, *a, at=(0, 0, 0), yaw=0, roll=0, pitch=0, s=1., **k): m.tris += moved(made(fn, *a, **k), *at, yaw, roll, pitch, s).tris


def face(m, P, n, U):
    """опукла грань лицем у бік n"""
    P = [np.asarray(p, float) for p in P]
    for i in range(1, len(P) - 1): Z.add_tri(m, (P[0], P[i], P[i + 1]), [n] * 3, (U[0], U[i], U[i + 1]))


def wall(m, o, du, L, H, reg, tile, holes=(), n=None, dv=(0, 0, 1), off=(0, 0), top=None):
    """стіна (чи плита) від точки o уздовж du на L і вздовж dv на H; текстура ділянки reg розміром tile (м, м) повторюється;
    holes [(u0, u1, v0, v1)] - прорізи; n - лице (типово du x dv); off - зсув текстури, м; top(u) - висота похилого верху замість H"""
    o, du, dv = (np.asarray(a, float) for a in (o, du, dv)); n = np.cross(du, dv) if n is None else np.asarray(n, float); tu, tv = tile
    def cuts(T, t, s, i): return sorted({round(c, 5) for c in [0, T] + [k * t - s % t for k in range(1, int((T + s % t) / t) + 1) if 1e-4 < k * t - s % t < T - 1e-4] + [min(max(h[i + j], 0), T) for h in holes for j in (0, 1)]})
    A, B = cuts(L, tu, off[0], 0), cuts(H, tv, off[1], 2)
    for a, b in zip(A, A[1:]):
        for c, d in zip(B, B[1:]):
            u, v = (a + b) / 2, (c + d) / 2
            if b - a < 1e-4 or d - c < 1e-4 or any(h[0] < u < h[1] and h[2] < v < h[3] for h in holes): continue
            q = [(a, c), (b, c), (b, d), (a, d)]
            if top: q = [(x, min(y, top(x))) for x, y in q]
            ku, kv = math.floor((u + off[0]) / tu), math.floor((v + off[1]) / tv)
            face(m, [o + du * x + dv * y for x, y in q], n, [Z.uv(reg, (x + off[0]) / tu - ku, (y + off[1]) / tv - kv) for x, y in q])


def poly(m, pts, n, reg, tile, eu, ev, o=(0, 0, 0)):
    """пласка опукла грань, текстура з плоскої проєкції на eu, ev; ділянка має вміщати всю грань або дзеркально повторюється"""
    f = lambda a: (lambda t: t if t <= 1 else 2 - t)(abs(a) % 2); P = [np.asarray(p, float) for p in pts]; eu, ev, o = (np.asarray(a, float) for a in (eu, ev, o))
    face(m, P, n, [Z.uv(reg, f(np.dot(p - o, eu) / tile[0]), f(np.dot(p - o, ev) / tile[1])) for p in P])


def solid(m, x0, x1, y0, y1, z0, z1, side, tile, top=None, faces='nsewt', off=(0, 0)):
    """будівля чи блок: бокові грані з повторною текстурою, верх окремою ділянкою"""
    T = top or side; H = z1 - z0
    if 's' in faces: wall(m, (x0, y0, z0), (1, 0, 0), x1 - x0, H, side, tile, off=off)
    if 'e' in faces: wall(m, (x1, y0, z0), (0, 1, 0), y1 - y0, H, side, tile, off=off)
    if 'n' in faces: wall(m, (x1, y1, z0), (-1, 0, 0), x1 - x0, H, side, tile, off=off)
    if 'w' in faces: wall(m, (x0, y1, z0), (0, -1, 0), y1 - y0, H, side, tile, off=off)
    if 't' in faces: wall(m, (x0, y0, z1), (1, 0, 0), x1 - x0, y1 - y0, T, tile, dv=(0, 1, 0))
    if 'b' in faces: wall(m, (x0, y0, z0), (1, 0, 0), x1 - x0, y1 - y0, T, tile, dv=(0, 1, 0), n=(0, 0, -1))


def turn(m, prof, reg, at=(0, 0, 0), axis=(0, 0, 1), n=32, hard=32, rep=1):
    """тіло обертання за профілем [(r, a)] від a меншого до більшого: гладкі нормалі, ребра гостріші за hard лишаються; v - навколо, u - вздовж"""
    P = [np.array(p, float) for p in prof]; n = max(6, n // 3) if Z.LOW else n; S = []; ax = np.asarray(axis, float); at = np.asarray(at, float)
    ref = np.array([0, 0, 1.]) if abs(ax[2]) < .9 else np.array([1., 0, 0]); e1 = np.cross(ax, ref); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1); s = [0]
    for a, b in zip(P, P[1:]): d = np.linalg.norm(b - a); t = (b - a) / d; S.append(np.array([t[1], -t[0]])); s.append(s[-1] + d)
    def nrm(i, before):
        a, b = S[max(i - 1, 0)], S[min(i, len(S) - 1)]
        if np.dot(a, b) < math.cos(math.radians(hard)): return a if before else b
        return (a + b) / np.linalg.norm(a + b)
    for i in range(len(S)):
        na, nb = nrm(i, False), nrm(i + 1, True)
        for k in range(n):
            def V(p, q, j, t): c = e1 * math.cos(2 * math.pi * j / n) + e2 * math.sin(2 * math.pi * j / n); w = j / n * rep; return at + c * p[0] + ax * p[1], c * q[0] + ax * q[1], Z.uv(reg, t / s[-1], w - math.floor(k / n * rep + 1e-9))
            a, b, c, d = V(P[i], na, k, s[i]), V(P[i + 1], nb, k, s[i + 1]), V(P[i + 1], nb, k + 1, s[i + 1]), V(P[i], na, k + 1, s[i])
            for t in ((a, b, c), (a, c, d)): Z.add_tri(m, *zip(*t))


def sheet(m, P, n, reg, t=.004, U=((0, 0), (1, 0), (1, 1), (0, 1)), back=None):
    """тонкий лист з двох боків: чотири кути проти годинникової, якщо дивитися з боку n"""
    n = np.asarray(n, float); P = [np.asarray(p, float) for p in P]; face(m, [p + n * t / 2 for p in P], n, [Z.uv(reg, *u) for u in U]); face(m, [p - n * t / 2 for p in P], -n, [Z.uv(back or reg, *u) for u in U])


def tufts(m, pts, reg, size=.6, rng=None, variants=4):
    """кущики трави: дві схрещені площини з прозорим тлом; ділянка reg поділена на variants частин по u"""
    rng = rng or np.random.default_rng(3)
    for x, y, z in pts:
        a = rng.uniform(0, math.pi); s = size * rng.uniform(.7, 1.3); k = rng.integers(variants)
        for q in (a, a + math.pi / 2):
            d = np.array([math.cos(q), math.sin(q), 0]) * s / 2; b = np.array([x, y, z - .03]); P = [b - d, b + d, b + d + (0, 0, s * .8), b - d + (0, 0, s * .8)]; U = [Z.uv(reg, (k + u) / variants, v) for u, v in ((.02, 0), (.98, 0), (.98, 1), (.02, 1))]
            for o in ((0, 1, 2), (0, 2, 3), (2, 1, 0), (3, 2, 0)): m.tris.append(tuple((P[i], np.array([0, 0, 1.]), U[i]) for i in o))


def draw_tufts(kit, k, variants=4, col=((96, 106, 56), (148, 138, 88)), blades=70):
    """малює кущики трави з прозорим тлом"""
    x, y, w, h = kit.reg[k]; S = 4; im = Image.new('RGBA', (w * S, h * S), (*col[0], 0)); d = ImageDraw.Draw(im); r = kit.rng; cw = w * S / variants
    for v in range(variants):
        for _ in range(blades):
            x0 = cw * (v + r.uniform(.38, .62)); L = h * S * r.uniform(.35, .97); lean = r.normal(0, .17) * cw; lean = np.clip(lean, -cw * .34, cw * .34); t = r.uniform(); c = tuple(int(a * (1 - t) + b * t) for a, b in zip(*col)); f = r.uniform(.75, 1.15); c = tuple(min(int(q * f), 255) for q in c); wd = r.uniform(.9, 1.8) * S
            P = [(x0 + lean * q ** 2, h * S - L * q) for q in np.linspace(0, 1, 9)]
            for i in range(8): e = wd * (1 - i / 9); d.line([P[i], P[i + 1]], fill=(*c, 255), width=max(1, int(e)))
    a = np.asarray(im.resize((w, h), Image.BOX)).astype(float); al = a[..., 3]; base = np.array(col[0], float); f = np.clip(al / 255, 0, 1)[..., None]; kit.cut(kit.rgb, k)[:] = np.where(f > .02, a[..., :3], base); kit.cut(kit.alpha, k)[:] = np.clip(al * 1.6, 0, 255); kit.cut(kit.gloss, k)[:] = 12
