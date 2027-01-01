"""Ніс і кабіна Мі-8 (aircraft/mi8_blue, mi8_camo, mi8_rescue, mi8_white): нова обшивка від перегородки кабіни вперед, прозоре скління за справжньою схемою, робоче місце екіпажу.

Основа - обʼєкти версії 1.0.1 (модель «Mi-8MT — Ukrainian Army Aviation», renat3846, CC BY 4.0, див. make_mi8.py): її ніс був рівною півкулею з чотирма однаковими нижніми вікнами, тож обшивку
попереду y = 5,72 знято й побудовано заново. Кути всіх шибок знайдено у просторі спільним зрівнюванням восьми фото Wikimedia Commons (камери невідомі, борти симетричні, база шасі 4,258 м; середня похибка 2 пікселі):
«Green Mil Mi-8 front MW» (спереду), «Mil Mi-8T AN2164013» (відрізана кабіна), «Mi-8 Kyiv Museum 2018 G1», «Aeroflot Mi-8», «B-7803», «MIL Mi 8MTV 111209 6» (бокове вікно), «Albanian Air Force Mil Mi-17 Lofting-1» і
«CIAF 2015 Mi-8 0835 1» (довжина носа відносно коліс). Скління: пласкі лобові шибки з двірниками, вузька середня, бічні чверті із заокругленим заднім кутом, дві середні нижні одна над одною, великі гнуті «щоки», зсувні вікна.
Кабіна: «Gallery of Time museum complex 2026.06.14 47», «Mil Mi-8 cockpit Torpin Tykit 1» (дві дошки на стійках, відкрита середина, верхній пульт, крісла-чаші). Припущення: важелі «крок-газ», педалі й кріплення крісел
узагальнено, набір приладів однаковий на обох дошках.
Осі: x праворуч, y ніс, z вгору. Запуск: python make_mi8_nose.py [тека виводу [назви обʼєктів]]; далі close_holes.py, fix_inside_out.py, make_wreck_aircraft.py"""
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
import io
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

import cockpit as K
import make_mig29 as M
from library_paths import SRC, object_path, texture_path
from xpobj import Mesh, write_obj8

BASE, N = 'a137bae', 4096                                                                  # версія 1.0.1
NAMES = ('mi8_white', 'mi8_blue', 'mi8_camo', 'mi8_rescue')
X0, Y0, CY, CZ, TIP = -.02, 5.72, 6.6, 1.33, 8.42                                          # вісь моделі, стик, центр носової частини
# кути шибок правого борту, м (x від осі)
PT = {'Ct': (.212, 7.895, 2.350), 'Cb': (.254, 8.307, 1.646), 'Wti': (.289, 7.884, 2.328), 'Wto': (.674, 7.704, 2.289), 'Wbi': (.323, 8.254, 1.647), 'Wbo': (.775, 8.052, 1.559), 'Qtf': (.729, 7.650, 2.279), 'Qta': (1.013, 7.412, 2.214),
      'Qba': (1.075, 7.620, 1.395), 'Qbf': (.812, 8.012, 1.525), 'Stf': (1.049, 7.277, 2.229), 'Sta': (1.166, 6.860, 2.229), 'Sba': (1.244, 6.842, 1.400), 'Sbf': (1.116, 7.488, 1.400), 'Ut': (.285, 8.360, 1.550), 'Ub': (.281, 8.374, 1.105),
      'Lt': (.276, 8.346, 1.041), 'Lb': (.281, 7.940, .686), 'Gti': (.353, 8.334, 1.535), 'Gto': (.794, 8.149, 1.458), 'Gba': (.740, 7.999, .910), 'Gbi': (.364, 7.980, .764), 'NL': (1.134, 7.679, 1.089), 'D': (.988, 7.967, 1.232), 'P': (.880, 7.794, .860)}
PANES = {'W': ('Wti Wto Wbo Wbi', (.045, .05, .045, .045)), 'Q': ('Qtf Qta Qba Qbf', (.045, .07, .17, .045)), 'S': ('Stf Sta Sba Sbf', (.05, .05, .04, .04)), 'G': ('Gti Gto Gba Gbi', (.045, .08, .16, .05))}
FR, UP = .055, .012                                                                        # рама зсувного вікна: ширина й висота
TU, TV, PX, GUT = 14, 6, 185, 8                                                            # плитки розгортки, пікселів на метр, запас


def git(path): return subprocess.run(['git', 'show', '%s:%s' % (BASE, path)], cwd=SRC, capture_output=True, check=True).stdout


def read(name):
    vt, ix, out, lod = [], [], [], -1
    for l in git('objects/aircraft/%s.obj' % name).decode().splitlines():
        p = l.split()
        if not p: continue
        if p[0] == 'VT': vt.append([float(a) for a in p[1:9]])
        elif p[0] in ('IDX', 'IDX10'): ix += map(int, p[1:])
        elif p[0] == 'ATTR_LOD': lod += 1; out.append([])
        elif p[0] == 'TRIS': out[lod].append((int(p[1]), int(p[2])))
    v = np.array(vt); w = v.copy(); w[:, 1], w[:, 2], w[:, 4], w[:, 5] = -v[:, 2], v[:, 1], -v[:, 5], v[:, 4]; ix = np.array(ix)
    return [np.concatenate([w[ix[a:a + n]].reshape(-1, 3, 8) for a, n in s])[:, [0, 2, 1]] for s in out]


def parts(t):
    _, i = np.unique(np.round(t[..., :3].reshape(-1, 3) * 2000).astype(int), axis=0, return_inverse=True); i = i.reshape(-1, 3); n = i.max() + 1
    return connected_components(coo_matrix((np.ones(len(i) * 2), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]])), (n, n)), directed=False)[1][i[:, 0]]


def shear(t):
    """старий ніс геть: (лишається, знята обшивка, зняті вікна)"""
    k = parts(t); keep, old = np.ones(len(t), bool), np.zeros(len(t), bool)
    for i in np.unique(k[t[..., 1].max(1) > Y0]):
        m = k == i; q = t[m][..., :3].reshape(-1, 3); lo, hi = q.min(0), q.max(0)
        if lo[1] < -2: old |= m & (t[..., 1].max(1) > Y0)
        elif lo[1] > 5.8 and hi[1] > 6.3 and not (max(-lo[0], hi[0]) < .45 and hi[2] < .68) and lo[2] < 2.5 and hi[2] < 2.75: keep &= ~m
    edge, new = old & (t[..., 1].min(1) < Y0), []
    for q in t[edge]:                                                                      # трикутники на стику обрізано площиною
        p = []
        for i in range(3):
            a, b = q[i], q[(i + 1) % 3]
            if a[1] <= Y0: p.append(a)
            if (a[1] - Y0) * (b[1] - Y0) < 0: p.append(a + (b - a) * (Y0 - a[1]) / (b[1] - a[1]))
        new += [np.stack([p[0], p[i], p[i + 1]]) for i in range(1, len(p) - 1)]
    return np.concatenate([t[keep & ~old], np.array(new)]), t[old], t[~keep]


# ---------------------------------------------------------------- поверхня
def ring_of(t):
    """переріз обшивки в площині стику: радіус за кутом навколо (X0, CZ)"""
    q = t[parts(t) == np.bincount(parts(t)[t[..., 1].min(1) < -2]).argmax()][..., :3]; q = q[(q[..., 1].min(1) < Y0 - .02) & (q[..., 1].max(1) > Y0 - .02)]; s = []
    for a in q:
        p = [a[i] + (a[(i + 1) % 3] - a[i]) * (Y0 - .02 - a[i][1]) / (a[(i + 1) % 3][1] - a[i][1]) for i in range(3) if (a[i][1] - Y0 + .02) * (a[(i + 1) % 3][1] - Y0 + .02) < 0]
        if len(p) == 2: s.append(p[0] + (p[1] - p[0]) * np.linspace(0, 1, 60)[:, None])
    s = np.concatenate(s); th = np.arctan2(s[:, 2] - CZ, s[:, 0] - X0) % (2 * np.pi); r = np.hypot(s[:, 2] - CZ, s[:, 0] - X0); a = np.linspace(0, 2 * np.pi, 721)[:-1]; k = np.round(th / a[1]).astype(int) % 720; R = np.zeros(720); np.maximum.at(R, k, r)
    ok = R > .5; R = np.interp(a, a[ok], R[ok], period=2 * np.pi); return np.append(R, R[0])


class Shape:
    """u - частка довжини обводу від низу, v = 0..1: до VC рівна частина, далі купол до кінчика"""
    VC = 1 / 3

    def __init__(self, ring):
        self.ring = ring; th = np.linspace(0, 2 * np.pi, 721); A, P = [], []
        for y in np.arange(5.9, 6.75, .1): k = np.arange(0, 720, 12); P.append(np.stack([X0 + ring[k] * np.cos(th[k]), np.full(len(k), y), CZ + ring[k] * np.sin(th[k])], 1))
        for s in (1, -1):
            c = {k: np.array([X0 + s * x, y, z]) for k, (x, y, z) in PT.items()}; P.append(np.array([q for k, q in c.items() if k not in ('Sta', 'Sba')])); g = np.linspace(0, 1, 6)
            a, b, d, e = (c[q] for q in PANES['W'][0].split()); P.append(np.array([(a * (1 - i) + b * i) * (1 - j) + (e * (1 - i) + d * i) * j for i in g for j in g])); P.append(np.array([c['Stf'] * (1 - j) + c['Sbf'] * j for j in g]))
        cn = lambda s, k: np.array([X0 + s * PT[k][0], *PT[k][1:]]); P.append(np.array([(cn(1, 'Ct') * (1 - i) + cn(-1, 'Ct') * i) * (1 - j) + (cn(1, 'Cb') * (1 - i) + cn(-1, 'Cb') * i) * j for i in g for j in g]))
        P.append(np.array([(X0 + x, y, z) for x in (-.12, .12) for y, z in ((7.3, .50), (7.6, .54), (7.85, .625), (7.985, .70), (6.9, 2.735), (7.2, 2.70), (7.5, 2.60), (7.75, 2.465))] + [(X0, TIP, 1.33), (X0, TIP - .012, 1.52), (X0, TIP - .015, 1.12), (X0, TIP - .10, .97)]))
        P = np.concatenate(P); d = P - (X0, CY, CZ); r = np.linalg.norm(d, axis=1); d /= r[:, None]; f = RBFInterpolator(d, r, kernel='thin_plate_spline', smoothing=2e-4, neighbors=None); print('відхилення поверхні від точок, мм', np.abs(f(d) - r).mean() * 1000, np.abs(f(d) - r).max() * 1000)
        self.ph = np.linspace(0, np.pi / 2, 121); T, F = np.meshgrid(th[::3], self.ph, indexing='ij'); D = np.stack([np.cos(T) * np.sin(F), np.cos(F), np.sin(T) * np.sin(F)], -1); R = f(D.reshape(-1, 3)).reshape(T.shape)
        w = np.clip((F - np.radians(68)) / np.radians(20), 0, 1); w = w * w * (3 - 2 * w); self.R = R * (1 - w) + ring[::3][:, None] / np.maximum(np.sin(F), .5) * w
        L = np.append(0, np.cumsum(np.hypot(np.diff(ring * np.cos(th)), np.diff(ring * np.sin(th))))); s0 = np.interp(1.5 * np.pi, th, L); self.L = L[-1]; u = np.linspace(0, 1, 721); self.tu = np.interp((s0 + u * L[-1]) % L[-1], L, th); self.tu = np.unwrap(self.tu)

    def rad(self, th, ph):
        r = map_coordinates(self.R, [np.atleast_1d(th % (2 * np.pi)) / (2 * np.pi) * 240, np.atleast_1d(ph) / (np.pi / 2) * 120], order=1, mode='nearest'); return r if np.ndim(th) else float(r[0])

    def at(self, u, v):
        th = np.interp(u, np.linspace(0, 1, 721), self.tu); r = np.interp(th % (2 * np.pi), np.linspace(0, 2 * np.pi, 721), self.ring); a = np.clip((v - self.VC) / (1 - self.VC), 0, 1); ph = np.pi / 2 * (1 - a); q = self.rad(th, ph)
        cap = np.stack([X0 + q * np.sin(ph) * np.cos(th), CY + q * np.cos(ph), CZ + q * np.sin(ph) * np.sin(th)], -1); cyl = np.stack([X0 + r * np.cos(th), Y0 + (CY - Y0) * v / self.VC, CZ + r * np.sin(th)], -1); return np.where((v > self.VC)[..., None], cap, cyl)

    def normal(self, u, v, h=.004):
        n = np.cross(self.at(np.minimum(u + h, 1), v) - self.at(np.maximum(u - h, 0), v), self.at(u, np.minimum(v + h, .9999)) - self.at(u, np.maximum(v - h, 0))); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        c = self.at(u, v) - np.stack([np.full(np.shape(u), X0), np.minimum(self.at(u, v)[..., 1], CY), np.full(np.shape(u), CZ)], -1); s = np.sign((n * c).sum(-1, keepdims=True)); return n * np.where(s == 0, 1, s)

    def inside(self, p):
        """запас до обшивки вздовж променя, м"""
        p = np.asarray(p, float); d = p - (X0, CY, CZ); d[..., 1] = np.maximum(d[..., 1], 0); r = np.linalg.norm(d, axis=-1); return self.rad(np.arctan2(d[..., 2], d[..., 0]), np.arccos(np.clip(d[..., 1] / np.maximum(r, 1e-9), 0, 1))) - r

    def param(self, p):
        """(u, v) точки обшивки"""
        d = np.asarray(p) - (X0, CY, CZ); th = np.arctan2(d[2], d[0]); g = np.linspace(0, 1, 721); u = min((np.interp(q, self.tu, g) for q in (th, th + 2 * np.pi, th - 2 * np.pi, th + 4 * np.pi) if self.tu[0] <= q <= self.tu[-1]), default=0.)
        return np.array([u, (p[1] - Y0) / (CY - Y0) * self.VC if p[1] < CY else 1 - (1 - self.VC) * np.arccos(np.clip(d[1] / np.linalg.norm(d), 0, 1)) / (np.pi / 2)])

    def side(self, s, y, z, off=0.):
        """точка борту s на висоті z"""
        a, b = .1, 1.6
        for _ in range(40): m = (a + b) / 2; a, b = (m, b) if self.inside((X0 + s * m, y, z)) > -off else (a, m)
        return np.array([X0 + s * a, y, z])


def rounded(P, R, n=7):
    out = []
    for i, r in enumerate(R):
        a, b = P[i - 1] - P[i], P[(i + 1) % len(P)] - P[i]; a, b = a / np.linalg.norm(a), b / np.linalg.norm(b); h = np.arccos(np.clip(a @ b, -1, 1)) / 2; c = P[i] + (a + b) / np.linalg.norm(a + b) * r / np.sin(h); u, v = P[i] + a * r / np.tan(h) - c, P[i] + b * r / np.tan(h) - c
        for q in np.linspace(0, 1, n): w = u * (1 - q) + v * q; out.append(c + w / np.linalg.norm(w) * r)
    return np.array(out)


class Pane:
    def __init__(self, P, R): P = np.array(P); self.c = P.mean(0); _, _, V = np.linalg.svd(P - self.c); self.n = V[2] * np.sign(V[2] @ (self.c - (X0, 6.9, 1.4))); self.e = V[:2]; self.q = P; self.p = rounded((P - self.c) @ V[:2].T, R)

    def sd(self, p, n, along=False):
        """відстань до краю шибки в її площині (усередині від'ємна) і місце вздовж краю"""
        o = np.full(p.shape[:-1], 9.); s = np.zeros(o.shape); w = p - self.c; m = (n @ self.n > .25) & (np.abs(w @ self.n) < .4) & (np.linalg.norm(w, axis=-1) < 1.1)
        if not m.any(): return (o, s) if along else o
        a = w[m] @ self.e.T; D, L, l, ins = np.full(len(a), 9.), np.zeros(len(a)), 0., np.zeros(len(a), bool)
        for q, r in zip(self.p, np.roll(self.p, -1, 0)):
            e = r - q; k = np.linalg.norm(e); t = np.clip(((a - q) @ e) / k ** 2, 0, 1); d = np.linalg.norm(a - q - t[:, None] * e, axis=1); L = np.where(d < D, l + t * k, L); D = np.minimum(D, d); l += k
            if q[1] != r[1]: ins ^= ((q[1] > a[:, 1]) != (r[1] > a[:, 1])) & (a[:, 0] < (r[0] - q[0]) * (a[:, 1] - q[1]) / (r[1] - q[1]) + q[0])
        o[m] = np.where(ins, -D, D); s[m] = L; return (o, s) if along else o


def panes():
    g = lambda s, k: np.array([X0 + s * PT[k][0], *PT[k][1:]]); out = {}
    for n, (k, r) in PANES.items():
        for s in (1, -1): out[n + '+-'[s < 0]] = Pane([g(s, q) for q in k.split()], r)
    for n, a, b, r in (('C', 'Ct', 'Cb', .045), ('U', 'Ut', 'Ub', .05), ('L', 'Lt', 'Lb', .045)): out[n] = Pane([g(1, a), g(-1, a), g(-1, b), g(1, b)], (r,) * 4)
    return out


# ---------------------------------------------------------------- атлас
class Atlas:
    def __init__(self, tris):
        b = np.zeros((N, N), np.uint8)
        for t in tris:
            for q in np.round(np.stack([t[..., 6] * N, (1 - t[..., 7]) * N], -1) * 16).astype(np.int32): cv2.fillPoly(b, [q], 255, shift=4)
        self.busy = cv2.dilate(b, np.ones((9, 9), np.uint8)) > 0; self.busy[:140, -140:] = True; self.busy[:4] = self.busy[-4:] = True; self.busy[:, :4] = self.busy[:, -4:] = True; self.I = None

    def take(self, h, w):
        """вільний прямокутник: рядок і стовпець"""
        I = cv2.integral(self.busy.astype(np.uint8)); f = np.argwhere((I[h:, w:] - I[:-h, w:] - I[h:, :-w] + I[:-h, :-w])[::2, ::2] == 0)
        if not len(f): raise SystemExit('немає місця в атласі: %d x %d' % (h, w))
        r, c = f[0] * 2; self.busy[r:r + h, c:c + w] = True; return r, c


class Tiles:
    def __init__(self, S, W, at):
        self.box = {}; todo = []
        for i in range(TU):
            for j in range(TV):
                u, v = np.meshgrid(np.linspace(i / TU, (i + 1) / TU, 25), np.linspace(j / TV, (j + 1) / TV, 25)); p, n = S.at(u, v), S.normal(u, v); d = np.min([w.sd(p, n) for w in W.values()], 0)
                if d.max() < 0: continue
                a = np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1).max(); b = np.linalg.norm(np.diff(p, axis=0), axis=2).sum(0).max(); todo.append((int(np.ceil(b * PX)) + 1, int(np.ceil(a * PX)) + 1, i, j))
        for h, w, i, j in sorted(todo, key=lambda t: -t[0] * t[1]): r, c = at.take(h + 2 * GUT, w + 2 * GUT); self.box[i, j] = (r + GUT, c + GUT, h, w)
        print('плиток', len(self.box), 'пікселів', sum((h + 16) * (w + 16) for _, _, h, w in self.box.values()))

    def uv(self, u, v, c):
        """c - середина трикутника в (u, v): вибір плитки"""
        i, j = np.minimum((c * (TU, TV)).astype(int), (TU - 1, TV - 1)).T; B = np.array([self.box.get(k, (0, 0, 1, 1)) for k in zip(i.tolist(), j.tolist())], float)[:, None]
        return np.stack([(B[..., 1] + .5 + (u * TU - i[:, None]) * (B[..., 3] - 1)) / N, 1 - (B[..., 0] + .5 + (v * TV - j[:, None]) * (B[..., 2] - 1)) / N], -1)

    def texels(self):
        """усі пікселі плиток разом із запасом: рядок, стовпець, u, v"""
        o = []
        for (i, j), (r, c, h, w) in self.box.items():
            y, x = np.mgrid[-GUT:h + GUT, -GUT:w + GUT]; o.append(np.stack([(r + y).ravel(), (c + x).ravel(), np.clip((i + x.ravel() / (w - 1)) / TU, 0, 1), np.clip((j + y.ravel() / (h - 1)) / TV, 0, .9999)], 1))
        o = np.concatenate(o); return o[:, 0].astype(int), o[:, 1].astype(int), o[:, 2], o[:, 3]


# ---------------------------------------------------------------- сітка носа
def split(T, f, level):
    """трикутники в (u, v) розрізано по лінії f = level; нова вершина уточнюється поділом навпіл"""
    d = f(T.reshape(-1, 2)).reshape(-1, 3) - level; d[np.abs(d) < 1e-5] = 0; mix = (d.max(1) > 0) & (d.min(1) < 0); o = [T[~mix]]; T, d = T[mix], d[mix]
    if not len(T): return o[0]
    def root(a, b, da):
        lo, hi = np.zeros(len(a)), np.ones(len(a))
        for _ in range(14): m = (lo + hi) / 2; g = (f(a + (b - a) * m[:, None]) - level) * np.sign(da) > 0; lo, hi = np.where(g, m, lo), np.where(g, hi, m)
        return a + (b - a) * ((lo + hi) / 2)[:, None]
    s = np.sign(d); z = (s == 0).any(1)
    for k in range(3):                                                                     # одна вершина вже на лінії
        m = z & (s[:, k] == 0); a, b, c = T[m][:, k], T[m][:, (k + 1) % 3], T[m][:, (k + 2) % 3]
        if m.any(): q = root(b, c, d[m][:, (k + 1) % 3]); o += [np.stack([a, b, q], 1), np.stack([a, q, c], 1)]
        m = ~z & (s[:, k] != s[:, (k + 1) % 3]) & (s[:, k] != s[:, (k + 2) % 3])           # самотня вершина k
        if m.any(): a, b, c = T[m][:, k], T[m][:, (k + 1) % 3], T[m][:, (k + 2) % 3]; p, q = root(a, b, d[m][:, k]), root(a, c, d[m][:, k]); o += [np.stack([a, p, q], 1), np.stack([p, b, c], 1), np.stack([p, c, q], 1)]
    return np.concatenate(o)


def refine(T, f, k):
    """трикутники біля ліній f = 0 і f = FR діляться навпіл по сторонах; рішення для сторони спільне, тож щілин немає"""
    a, b = T, T[:, [1, 2, 0]]; m = (a + b) / 2; d, L = f(m.reshape(-1, 2)).reshape(-1, 3), f.size(a, b); s = np.abs(d) < k * L; c = np.sign(f(T.reshape(-1, 2)).reshape(-1, 3)); s |= (np.sign(d) != c) & (np.sign(d) != c[:, [1, 2, 0]]); n = s.sum(1); o = [T[n == 0]]; t, q = T[n == 3], m[n == 3]; o += [np.stack([t[:, i], q[:, i], q[:, i - 1]], 1) for i in range(3)] + [q]
    for i in range(3):
        j, h = (i + 1) % 3, (i + 2) % 3; e = (n == 1) & s[:, i]; A, B, C, M = T[e][:, i], T[e][:, j], T[e][:, h], m[e][:, i]; o += [np.stack([A, M, C], 1), np.stack([M, B, C], 1)]
        e = (n == 2) & ~s[:, i]; A, B, C, P, Q = T[e][:, i], T[e][:, j], T[e][:, h], m[e][:, j], m[e][:, h]; o += [np.stack([Q, P, C], 1), np.stack([A, B, P], 1), np.stack([A, P, Q], 1)]
    return np.concatenate(o)


def pack(p, n, uv): return np.concatenate([p, n, uv], -1)


def face(t):
    """порядок вершин за нормаллю, без вироджених"""
    c = np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3]); t, c = t[np.linalg.norm(c, axis=1) > 2e-8], c[np.linalg.norm(c, axis=1) > 2e-8]; bad = (c * t[..., 3:6].sum(1)).sum(1) < 0; t = t.copy(); t[bad] = t[bad][:, ::-1]; return t


def back(t): t = t[:, ::-1].copy(); t[..., 3:6] *= -1; return t


def polish(t):
    """рівне скло: край кожної шибки на місці, середина - плівка сталої кривини, найближча до заміряної поверхні; нормалі з неї самої, тож відбиття не мнуться"""
    q = t[..., :3].reshape(-1, 3); e = cKDTree(q).query_pairs(2e-4, output_type='ndarray'); _, a, k = np.unique(connected_components(sp.csr_matrix((np.ones(len(e)), e.T), (len(q),) * 2), False)[1], return_index=True, return_inverse=True); F = k.reshape(-1, 3); x = t[..., :3].reshape(-1, 3)[a].copy(); n = t[..., 3:6].reshape(-1, 3)[a].copy(); ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0]); G = F[ok]; V = len(x)
    def lap(x):
        i, j, w = [], [], []; ar = np.linalg.norm(np.cross(x[G[:, 1]] - x[G[:, 0]], x[G[:, 2]] - x[G[:, 0]]), axis=1) / 2
        for q in range(3): o, b, c = G[:, q], G[:, (q + 1) % 3], G[:, (q + 2) % 3]; e, f = x[b] - x[o], x[c] - x[o]; ct = np.clip((e * f).sum(1) / np.maximum(np.linalg.norm(np.cross(e, f), axis=1), 1e-12), -20, 20) / 2; i += [b, c]; j += [c, b]; w += [ct, ct]
        A = sp.csr_matrix((np.concatenate(w), (np.concatenate(i), np.concatenate(j))), (V, V)); return sp.diags(np.asarray(A.sum(1)).ravel()) - A, np.bincount(G.ravel(), np.repeat(ar / 3, 3), V)
    def normals(x, like): c = np.cross(x[G[:, 1]] - x[G[:, 0]], x[G[:, 2]] - x[G[:, 0]]); m = np.stack([np.bincount(G.ravel(), np.repeat(c[:, q], 3), V) for q in range(3)], 1); m[np.linalg.norm(m, axis=1) < 1e-12] = like[np.linalg.norm(m, axis=1) < 1e-12]; return m / np.linalg.norm(m, axis=1, keepdims=True)
    E = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1); E, cnt = np.unique(E, axis=0, return_counts=True); rim = np.zeros(V, bool); rim[E[cnt == 1]] = True; rim[np.setdiff1d(np.arange(V), G)] = True
    C = connected_components(sp.csr_matrix((np.ones(len(E)), E.T), (V, V)), False)[1]; x0 = x.copy(); inn = np.flatnonzero(~rim); e = E[cnt == 1]; loop = connected_components(sp.csr_matrix((np.ones(len(e)), e.T), (V, V)), False)[1]; loops = {c: len(np.unique(loop[e[:, 0]][C[e[:, 0]] == c])) for c in np.unique(C[inn])}; print('скло: шибок', len(loops), 'контурів у кожній', sorted(loops.values()), 'ребер із 3+ гранями', int((cnt > 2).sum()))
    for _ in range(4):
        m = normals(x, n); L, M = lap(x); A = spla.splu((L[inn][:, inn] + sp.eye(len(inn)) * 1e-9).tocsc()); flat = A.solve(-(L[inn][:, np.flatnonzero(rim)] @ x0[rim])); push = A.solve(M[inn, None] * m[inn]); y = x0.copy()
        for c in np.unique(C[inn]): q = C[inn] == c; w = M[inn][q, None]; h = (w * (x0[inn][q] - flat[q]) * push[q]).sum() / (w * push[q] ** 2).sum(); y[inn[q]] = flat[q] + h * push[q]
        x = y
    m = normals(x, n); L, M = lap(x); m = spla.splu((sp.diags(np.maximum(M, 1e-12)) + 9e-4 * L).tocsc()).solve(M[:, None] * m); m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    e = np.degrees(np.arccos(np.clip((m[E[:, 0]] * m[E[:, 1]]).sum(1), -1, 1))) / np.maximum(np.linalg.norm(x[E[:, 0]] - x[E[:, 1]], axis=1), .004) / 100; z = np.linalg.norm(x - x0, axis=1); print('скло: найбільший зсув біля', x0[z.argmax()].round(2)); print('скло: зсув, мм 95 %% і найбільший %.1f %.1f; поворот нормалі, град/см: медіана %.2f, 95 %% %.2f' % (*np.percentile(np.linalg.norm(x - x0, axis=1) * 1000, [95, 100]), *np.percentile(e, [50, 95])))
    return face(pack(x[F], m[F], t[..., 6:]))


def nose(S, W, tl, pt, nu, nv, low):
    """(обшивка з рамами, скло)"""
    fld = lambda ks: lambda q: np.min([W[k].sd(S.at(q[:, 0], q[:, 1]), S.normal(q[:, 0], q[:, 1])) for k in ks], 0); allp, sl = fld(W), fld(['S+', 'S-'])
    u, v = np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1); a, b = np.meshgrid(np.arange(nu), np.arange(nv), indexing='ij'); q = lambda i, j: np.stack([u[a + i], v[b + j]], -1).reshape(-1, 2)
    T = np.concatenate([np.stack([q(0, 0), q(1, 0), q(1, 1)], 1), np.stack([q(0, 0), q(1, 1), q(0, 1)], 1)]); allp.size = lambda a, b: np.linalg.norm(S.at(a[..., 0], a[..., 1]) - S.at(b[..., 0], b[..., 1]), axis=-1)
    for h in (.6, 0) if low else (.5, .33, 0, 0): T = refine(T, allp, h)
    T = split(T, allp, 0.); T = T if low else split(T, sl, FR)
    A, B = T[..., 0], T[..., 1]; p, n, c = S.at(A, B), S.normal(A, B), T.mean(1); g = allp(c) < 0; uv = tl.uv(A, B, c); fr = (sl(c) < FR) & (sl(c) > 0) & (not low); e = fr[:, None, None] * UP
    skin = face(pack(p + n * e, n, uv)[~g]); d = np.minimum(W['S+'].sd(p[g], n[g]), W['S-'].sd(p[g], n[g])); puff = np.where(d < 0, .035 * (1 - np.exp(d / .16)), 0)[..., None]; gl = polish(face(pack(p[g] + n[g] * (puff - .006), n[g], pt.dot('glass', p[g].shape[:2]))))
    out = [skin]
    if low: lin = pack(p - n * .02, n, pt.dot('lining', p.shape[:2]))[~g & (p[..., 1].min(1) > 6.4)]; return np.concatenate(out + [back(face(lin))]), gl
    def wall(sel, f, lev, h0, h1, k, flip):                                                # стінка по лінії розрізу
        t = T[sel]; d = np.abs(f(t.reshape(-1, 2)).reshape(-1, 3) - lev) < 2e-4; w = []
        for i in range(3):
            j = (i + 1) % 3; m = d[:, i] & d[:, j]; x, y = t[m][:, i], t[m][:, j]
            if not m.any(): continue
            P, R, a, b = S.at(*x.T), S.at(*y.T), S.normal(*x.T), S.normal(*y.T); z = S.at(*t[m].mean(1).T); o = z - (P + R) / 2; e = (R - P) / np.maximum(np.linalg.norm(R - P, axis=1, keepdims=True), 1e-9); o -= (o * e).sum(1, keepdims=True) * e; o -= (o * a).sum(1, keepdims=True) * a
            o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9); o *= flip; U = pt.dot(k, (len(x),)) if k else tl.uv(*np.stack([x, x, x], 1).transpose(2, 0, 1), t[m].mean(1))[:, 0]; V = lambda p, n, h: pack(p + n * h, o, U); w += [np.stack([V(P, a, h0), V(R, b, h0), V(R, b, h1)], 1), np.stack([V(P, a, h0), V(R, b, h1), V(P, a, h1)], 1)]
        return face(np.concatenate(w))
    rs = fr & ~g; out += [wall(~g & ~fr, allp, 0., 0, -.028, 'seal', -1), wall(rs, allp, 0., UP, -.028, 'seal', -1), wall(rs, sl, FR, 0, UP, None, -1)]
    m = ~g & (p[..., 1].max(1) > 6.42); lu = np.stack([np.abs((A * TU) % 2 - 1), np.abs((B * TV) % 2 - 1)], -1); out.append(back(face(pack(p - n * .028, n, pt.uv('lining', lu[..., 0], lu[..., 1]))[m]))); return np.concatenate(out), gl


# ---------------------------------------------------------------- дрібні тіла
class Kit:
    def __init__(self, pt): self.t, self.pt = [], pt

    def hull(self, P, k, smooth=False):
        P = np.asarray(P, float); h = ConvexHull(P); c = P.mean(0); n = h.equations[:, :3]; t = P[h.simplices]; lo, sz = P.min(0), np.maximum(np.ptp(P, 0), 1e-6); f = (t - lo) / sz; ax = np.abs(n).argmax(1); i, j = np.where(ax == 0, 1, 0), np.where(ax == 2, 1, 2); r = np.arange(len(t))
        U = self.pt.uv(k, np.take_along_axis(f, np.broadcast_to(i[:, None, None], (len(t), 3, 1)), 2)[..., 0], np.take_along_axis(f, np.broadcast_to(j[:, None, None], (len(t), 3, 1)), 2)[..., 0]); nr = (t - c) / np.linalg.norm(t - c, axis=2, keepdims=True) if smooth else np.repeat(n[:, None], 3, 1); self.t.append(face(pack(t, nr, U)))

    def box(self, c, s, k, R=np.eye(3), b=.006):
        s = np.array(s) / 2; b = min(b, s.min() * .9); g = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float); self.hull(np.concatenate([g * (s - b * (1 - np.eye(3)[i])) for i in range(3)]) @ np.asarray(R).T + c, k)

    def grid(self, G, k, both=False, thick=0., look=None):
        G = np.asarray(G, float); n = np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9); n = -n if look is not None and (n @ np.array(look, float)).sum() < 0 else n; a, b = np.meshgrid(np.linspace(0, 1, G.shape[1]), np.linspace(0, 1, G.shape[0])); V = pack(G, n, self.pt.uv(k, a, b)); q = lambda i, j: V[i:len(V) - 1 + i, j:V.shape[1] - 1 + j].reshape(-1, 8)
        t = np.concatenate([np.stack([q(0, 0), q(1, 0), q(1, 1)], 1), np.stack([q(0, 0), q(1, 1), q(0, 1)], 1)]); self.t.append(face(t))
        if both: s = back(face(t)); s[..., :3] += s[..., 3:6] * thick; self.t.append(s)

    def tube(self, P, r, k, seg=8, caps=True):
        P = np.asarray(P, float); r = np.broadcast_to(np.asarray(r, float), (len(P),)); d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); a = np.cross(d[0], (0, 0, 1) if abs(d[0][2]) < .9 else (1, 0, 0)); th = np.linspace(0, 2 * np.pi, seg + 1); C, U = [], []
        for i in range(len(P)): a = a - (a @ d[i]) * d[i]; a /= np.linalg.norm(a); b = np.cross(d[i], a); C.append(np.cos(th)[:, None] * a + np.sin(th)[:, None] * b)
        C = np.array(C); x, y = np.meshgrid(np.linspace(0, 1, seg + 1), np.linspace(0, 1, len(P))); V = pack(P[:, None] + C * r[:, None, None], C, self.pt.uv(k, x, y)); q = lambda i, j: V[i:len(P) - 1 + i, j:seg + j].reshape(-1, 8); self.t.append(face(np.concatenate([np.stack([q(0, 0), q(1, 0), q(1, 1)], 1), np.stack([q(0, 0), q(1, 1), q(0, 1)], 1)])))
        for i, s in ((0, -1), (-1, 1)) if caps else ():
            e = V[i].copy(); e[:, 3:6] = d[i] * s; m = e[0].copy(); m[:3] = P[i]; self.t.append(face(np.stack([np.repeat(m[None], seg, 0), e[:-1], e[1:]], 1)))


def rot(ax, deg): a = np.radians(deg); c, s = np.cos(a), np.sin(a); return np.array({'x': [[1, 0, 0], [0, c, -s], [0, s, c]], 'z': [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[ax])


FLOOR, DIALS = .755, [(.17, .24, 'speed'), (.38, .20, 'alt'), (.60, .20, 'rpm'), (.16, .54, 'vario'), (.40, .52, 'adi'), (.64, .52, 'compass'), (.84, .42, 'temp'), (.17, .82, 'clock'), (.40, .84, 'rpm'), (.62, .83, 'fuel'), (.83, .74, 'small')]
DW, DH = .52, .36                                                                          # приладова дошка


def cabin(S, k):
    """підлога, перегородка, дошки, крісла, важелі, верхній пульт"""
    ys, w = np.linspace(6.5, 7.93, 16), []
    for y in ys:
        a, b = 0, 1.3
        for _ in range(30): m = (a + b) / 2; a, b = (m, b) if S.inside((X0 + m, y, FLOOR)) > .035 else (a, m)
        w.append(a)
    k.grid([[(X0 + a * q, y, FLOOR) for a in np.linspace(-1, 1, 5)] for y, q in zip(ys, w)], 'floor', look=(0, 0, 1)); th = np.linspace(0, 2 * np.pi, 49); r = np.interp(th, np.linspace(0, 2 * np.pi, 721), S.ring) - .018
    k.grid([[(X0 + q * f * np.cos(a), 6.50, CZ + q * f * np.sin(a)) for a, q in zip(th, r)] for f in (1, .02)], 'wall', look=(0, 1, 0)); k.box((X0, 6.515, 1.55), (.66, .03, 1.58), 'grey', b=.01); k.box((X0, 6.535, 1.55), (.54, .02, 1.44), 'wall', b=.008); k.tube([(X0 + .2, 6.55, 1.5), (X0 + .2, 6.60, 1.5), (X0 + .13, 6.60, 1.5)], .008, 'alu', 6)
    for s in (1, -1): k.box((X0 + s * .72, 6.60, 1.55), (.42, .18, .95), 'black', b=.015); [k.box((X0 + s * .72, 6.70, z), (.36, .03, .20), 'over', b=.005) for z in (1.25, 1.5, 1.75)]
    for s in (1, -1):
        c, R = np.array([X0 + s * .54, 7.70, 1.43]), rot('x', -14) @ rot('z', s * -8); O = np.array([(-.26, .155), (.24, .175), (.26, .10), (.20, -.17), (-.23, -.18), (-.26, -.14)]) * (s, 1); g = lambda a, y, b: c + R @ np.array([a, y, b])
        k.hull([g(a, 0, b) for a, b in O] + [g(a * .86, .15, b * .82 - .01) for a, b in O], 'black'); F = [(X0, 0)]; f = np.array([(x * .95, -.004, z * .94) for x, z in O]); q = pack(c + f @ R.T, np.tile(R @ (0, -1, 0), (6, 1)), k.pt.uv('dash', .5 + f[:, 0] / DW, .5 + f[:, 2] / DH)); k.t.append(face(np.array([[q[0], q[i], q[i + 1]] for i in range(1, 5)])))
        for u, v, _ in DIALS:                                                              # обідки приладів
            m = np.array([(u - .5) * DW, -.006, (.5 - v) * DH]); a = np.linspace(0, 2 * np.pi, 13); k.tube([c + R @ (m + (.031 * np.cos(t), 0, .031 * np.sin(t))) for t in a], .0035, 'black', 4, False)
        k.grid([[g(s * a, y, .172 + .012 * np.cos(a * 6) - .03 * (y > -.02)) for a in np.linspace(-.27, .25, 7)] for y in (-.07, -.02, .10)], 'black', True, .006)      # козирок
        k.tube([c + (-s * .20, .05, -.16), c + (-s * .24, .05, -.30), c + (-s * .25, .03, -.45), (c[0] - s * .25, 7.71, FLOOR)], .022, 'black', 8); x = X0 + s * .56      # стійка дошки
        k.box((x, 7.02, 1.10), (.42, .40, .09), 'cushion', b=.03); k.box((x, 6.84, 1.45), (.40, .08, .58), 'cushion', rot('x', 8), .03); a = np.linspace(-1, 1, 9)
        k.grid([[(x + .245 * np.sign(t) * abs(t) ** .7, 6.74 + .02 * abs(t) - .10 * (z - 1.1) + .30 * max(0, abs(t) - .55) * (1.9 - z), z) for t in a] for z in np.linspace(1.02, 1.80, 9)], 'seat', True, .012)      # чаша спинки
        k.grid([[(x + .245 * t, y, 1.04 + .16 * max(0, abs(t) - .7)) for t in a] for y in np.linspace(6.78, 7.25, 5)], 'seat', True, .012)
        for dx in (-.17, .17): k.tube([(x + dx, 6.80, 1.03), (x + dx, 6.95, FLOOR + .03)], .016, 'alu', 8); k.tube([(x + dx, 7.20, 1.03), (x + dx, 7.02, FLOOR + .03)], .016, 'alu', 8); k.box((x + dx, 7.0, FLOOR + .012), (.04, .62, .024), 'alu')
        k.tube([(x, 7.50, FLOOR), (x, 7.50, .93), (x, 7.40, 1.10), (x, 7.36, 1.22)], .013, 'black', 8); k.tube([(x, 7.36, 1.20), (x, 7.345, 1.27), (x, 7.36, 1.36)], [.018, .021, .017], 'black', 8); k.tube([(x, 7.50, FLOOR), (x, 7.50, FLOOR + .07)], [.055, .03], 'rubber', 10)      # ручка керування
        h = x - .29; k.tube([(h, 6.92, .86), (h, 7.12, .93), (h, 7.30, 1.02)], .014, 'black', 8); k.tube([(h, 7.28, 1.01), (h, 7.41, 1.075)], .022, 'black', 8); k.box((h, 6.92, FLOOR + .05), (.07, .16, .10), 'grey')      # «крок-газ»
        for dx in (-.11, .11): k.tube([(x + dx, 7.62, FLOOR), (x + dx, 7.72, .96)], .010, 'alu', 6); k.tube([(x + dx - .05, 7.72, .97), (x + dx + .05, 7.72, .97)], .020, 'rubber', 8)
    p = [(7.12, 2.47), (7.42, 2.40), (7.70, 2.26)]                                         # верхній пульт: дві похилі площини
    for (a, za), (b, zb), hw, hv in ((p[0], p[1], .62, .62), (p[1], p[2], .62, .52)):
        k.hull([(X0 + q * x, y, z + d) for q, y, z in ((hw, a, za), (hv, b, zb)) for x in (-1, 1) for d in (0, .035)], 'black'); G = np.array([[(X0 + t * q, y, z - .003) for t in np.linspace(-.96, .96, 3)] for q, y, z in ((hw, a + .01, za), (hv, b - .01, zb))]); n = np.cross(G[1, 0] - G[0, 0], G[0, 2] - G[0, 0]); n *= -np.sign(n[2]) / np.linalg.norm(n)
        u, v = np.meshgrid((0, .5, 1), (0, 1)); V = pack(G, np.tile(n, (2, 3, 1)), k.pt.uv('over', u, v)); k.t.append(face(np.array([[V[0, j], V[1, j], V[1, j + 1]] for j in (0, 1)] + [[V[0, j], V[1, j + 1], V[0, j + 1]] for j in (0, 1)])))


def outside(S, W, k, low, tl):
    """двірники, приймачі повітряного тиску, аеронавігаційні вогні, рейки зсувних вікон"""
    seg = 5 if low else 10
    for s, w in ((1, W['W+']), (-1, W['W-'])):
        q = w.q; g = lambda a, b, h: (q[0] * (1 - a) + q[1] * a) * (1 - b) + (q[3] * (1 - a) + q[2] * a) * b + w.n * h
        k.tube([g(.42, 1.07, -.01), g(.42, 1.07, .035)], .016, 'black', seg); k.tube([g(.42, 1.07, .03), g(.70, .78, .045), g(.92, .52, .035)], .006, 'alu', 6); k.tube([g(.47, 1.06, .03), g(.74, .80, .045), g(.92, .58, .035)], .004, 'alu', 5); k.box(g(.93, .52, .022), (.012, .014, .40), 'rubber', np.stack([np.cross(w.n, (d := (g(.95, .8, 0) - g(.92, .25, 0)) / np.linalg.norm(g(.95, .8, 0) - g(.92, .25, 0)))), w.n, d], 1), .003)
        b = np.array([X0 + s * PT['P'][0], *PT['P'][1:]]); n = np.array([s * .55, .30, -.78]); n /= np.linalg.norm(n); e = b + n * .47; k.tube([b - n * .03, b + n * .015], [.06, .045], 'boom', 14 if not low else 6); k.tube([b, b + n * .25, e], [.021, .018, .014], 'boom', seg); k.tube([e - (0, .05, 0), e + (0, .10, 0), e + (0, .17, 0), e + (0, .30, 0)], [.011, .015, .010, .007], 'alu', seg)
        c = S.side(s, PT['NL'][1], PT['NL'][2]); t = np.linspace(-1, 1, 9); k.tube([c + (0, .085 * a, 0) for a in t * (1, 1, 1, 1, 1, 1, 1, 1, 1)], .001 + .032 * np.sqrt(np.clip(1 - t ** 2, 0, 1)) * (1 + .25 * t), 'green' if s > 0 else 'red', seg)
        for y0, y1, z0, z1, h in ((6.52, 7.56, 1.325, 1.325, .022), (6.50, 7.30, 2.300, 2.300, .026)):      # нижня й верхня напрямні
            y = np.linspace(y0, y1, 5 if low else 12); G = np.array([S.side(s, a, b) for a, b in zip(y, np.linspace(z0, z1, len(y)))]); o = np.array([s, 0, 0]); i0 = len(k.t); k.grid([G + (0, 0, h / 2), G + (s * h, 0, h / 2), G + (s * h, 0, -h / 2), G + (0, 0, -h / 2)], 'alu', look=o); [k.box(G[i] + o * h / 2, (h, .004, h), 'alu', b=.001) for i in (0, -1)]
            for t in k.t[i0:]:                                                             # фарба - як у сусідньої обшивки
                c = np.array([S.param(q + (0, 0, .05 if z0 > 2 else -.04)) for q in t[..., :3].mean(1)]); t[..., 6:8] = tl.uv(c[:, :1], c[:, 1:], c)


# ---------------------------------------------------------------- фарба
class Patches:
    """дрібні ділянки: k -> (рядок, стовпець, висота, ширина)"""
    def __init__(self, at):
        rng = np.random.default_rng(8); n = lambda h, w, s: cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), s) * s * 3; self.b, self.im, self.gl = {}, {}, {}
        def add(k, a, g=40, me=0): h, w = a.shape[:2]; r, c = at.take(h + 12, w + 12); self.b[k] = (r + 6, c + 6, h, w); self.im[k] = np.clip(a, 0, 255); self.gl[k] = (me, g)
        def flat(k, col, h, w, g=40, me=0, am=.05): add(k, np.array(col, np.float32) * (1 + am * n(h, w, 1) * .5 + am * n(h, w, 9))[..., None], g, me)
        for k, col, g, me in (('black', (27, 28, 29), 60, 0), ('rubber', (22, 22, 22), 25, 0), ('alu', (150, 152, 150), 150, 190), ('grey', (112, 118, 112), 70, 0), ('seal', (46, 46, 44), 30, 0), ('boom', (128, 134, 136), 90, 0), ('red', (150, 18, 14), 220, 0), ('green', (12, 104, 62), 220, 0), ('cushion', (38, 44, 58), 12, 0), ('seat', (126, 128, 116), 50, 0)): flat(k, col, 56, 56, g, me)
        a = np.array((128, 126, 112), np.float32) * (1 + .05 * n(96, 96, 6) + .02 * n(96, 96, 1))[..., None]; yy, xx = np.mgrid[:96, :96]; a *= (1 - .22 * np.exp(-(((xx % 24) - 12) / 1.2) ** 2) - .22 * np.exp(-(((yy % 24) - 12) / 1.2) ** 2))[..., None]; add('lining', a, 10)      # стьобана теплоізоляція
        a = np.array((104, 112, 104), np.float32) * (1 + .05 * n(180, 180, 12))[..., None]; yy, xx = np.mgrid[:180, :180]
        for q in (6, 60, 120, 173): a[np.hypot(xx - q, (yy % 9) - 4) < 1.5] *= .68; a[np.hypot(yy - q, (xx % 9) - 4) < 1.5] *= .68; a[:, q - 1] *= .8; a[q - 1] *= .8
        add('wall', a, 60); yy, xx = np.mgrid[:200, :240]; a = np.array((118, 120, 118), np.float32) * (1 + .10 * n(200, 240, 10))[..., None]; p = ((xx + yy) % 8 < 2) & ((xx - yy) // 8 % 2 == 0) | ((xx - yy) % 8 < 2) & ((xx - yy) // 8 % 2 == 1); a[p] *= 1.10; a[:, (xx[0] > 92) & (xx[0] < 148)] = 132; a[:, 92] = a[:, 148] = 60; a *= (1 - .3 * np.clip(n(200, 240, 14), 0, 1))[..., None]; add('floor', a, 110, 110)
        Z = 4; w, h = 208, 144; im = Image.new('RGB', (w * Z, h * Z), (25, 26, 28)); d = ImageDraw.Draw(im); [K.dial(d, u * w * Z, v * h * Z, .031 / DW * w * Z, t) for u, v, t in DIALS]; [d.ellipse([x * w * Z - 7, y * h * Z - 7, x * w * Z + 7, y * h * Z + 7], fill=(90, 90, 88)) for x in (.04, .96, .28, .72) for y in (.06, .94)]; add('dash', np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32), 90)
        w, h = 260, 96; im = Image.new('RGB', (w * Z, h * Z), (30, 32, 36)); d = ImageDraw.Draw(im)
        for x in range(4): d.rectangle([(x * w / 4 + 2) * Z, 2 * Z, ((x + 1) * w / 4 - 2) * Z, (h - 3) * Z], outline=(12, 12, 13), width=6, fill=(33, 35, 39))
        for r in range(4):
            for i in range(28):
                x, y = (9 + i * 8.9) * Z, (15 + r * 22) * Z; q = rng.random()
                if q < .60: d.line([x, y + 8, x, y - 14], fill=(176, 178, 174), width=8); d.ellipse([x - 9, y + 1, x + 9, y + 19], fill=(14, 14, 15), outline=(120, 120, 118), width=3); d.line([x - 12, y - 24, x + 12, y - 24], fill=(150, 152, 146), width=3)
                elif q < .78: d.rectangle([x - 11, y - 11, x + 11, y + 11], fill=((126, 34, 26), (150, 116, 30), (40, 96, 54), (70, 74, 78))[rng.integers(4)], outline=(10, 10, 10), width=3)
                elif q < .88: d.ellipse([x - 14, y - 14, x + 14, y + 14], fill=(12, 12, 13), outline=(110, 112, 108), width=4); d.line([x, y, x + 6, y - 11], fill=(210, 210, 200), width=4)
        add('over', np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32), 50); add('glass', np.full((40, 40, 3), (150, 172, 180), np.float32), 245)

    def uv(self, k, a, b): r, c, h, w = self.b[k]; return np.stack([(c + 1 + np.clip(a, 0, 1) * (w - 2)) / N, 1 - (r + 1 + (1 - np.clip(b, 0, 1)) * (h - 2)) / N], -1)

    def dot(self, k, shape): return self.uv(k, np.full(shape, .5), np.full(shape, .5))

    def put(self, rgba):
        for k, (r, c, h, w) in self.b.items(): q = np.concatenate([self.im[k], np.full((h, w, 1), 70. if k == 'glass' else 255.)], 2); rgba[r - 6:r + h + 6, c - 6:c + w + 6] = np.pad(q, ((6, 6), (6, 6), (0, 0)), 'edge')

    def put_nml(self, a):
        for k, (r, c, h, w) in self.b.items(): a[r - 6:r + h + 6, c - 6:c + w + 6] = (128, 128, *self.gl[k])


def relief(S, W, u, v):
    """шви й заклепки: (темна лінія 0..1, горбик заклепки 0..1)"""
    p, n = S.at(u, v), S.normal(u, v); x, y, z = np.abs(p[:, 0] - X0), p[:, 1], p[:, 2]; line, riv = np.zeros(len(u)), np.zeros(len(u)); d = np.full(len(u), 9.)
    def seam(e, w=.0035, k=1.): line[:] = np.maximum(line, np.clip(1.5 - np.abs(e) / w, 0, 1) * k)
    def row(e, s, step=.032, r=.0042): q = np.hypot(e, (s / step % 1 - .5) * step); riv[:] = np.maximum(riv, np.clip(1.4 - q / r, 0, 1))
    side, th = np.abs(n[:, 0]) > .45, np.interp(u, (0, 1), (0, S.L))
    for k, w in W.items():
        e, s = w.sd(p, n, True); d = np.minimum(d, e)
        if k[0] == 'S': row(e - .030, s); m = e < 5; seam(np.where(m, e - FR - .004, 9), .004)
        else: row(e - .020, s, .04); seam(np.where(e < 5, e - .040, 9), .002, .35)
    far = d > .045
    for q in (5.735, 6.30): e = y - q; seam(np.where(far, e, 9)); [row(np.where(far, e + o, 9), th) for o in (.016, -.016)]
    e = np.where(far & side & (z < 1.36), y - 7.79, 9); seam(e, .003, .8); [row(e + o, z) for o in (.014, -.014)]
    e = np.where(far & (z > 1.9), y - 7.12, 9); seam(e, .003, .8); row(e + .014, x); row(e - .014, x)
    e = np.where(far & side & (y < 7.9), z - .965, 9); seam(e, .003, .8); row(e - .014, y); row(np.where(far & side & (y < 7.8), z - 1.33 + .06, 9), y); row(np.where(far & (z > 2.3) & (y < 7.5), x - .52, 9), y); row(np.where(far & (z < .8) & (y < 7.8), x - .45, 9), y)
    Q = [(6.72, 1.33), (6.74, 1.20), (6.90, .99), (6.98, .80), (7.0, .55)]                 # підсилена кромка за зсувним вікном
    e = np.min([np.hypot(y - a[0] - (t := np.clip(((y - a[0]) * (b[0] - a[0]) + (z - a[1]) * (b[1] - a[1])) / ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2), 0, 1)) * (b[0] - a[0]), z - a[1] - t * (b[1] - a[1])) for a, b in zip(Q, Q[1:])], 0); e = np.where(side & far, e, 9); seam(e, .003); row(e - .016, z)
    for a, b, c, f in ((6.46, 6.68, 1.32, 1.56), (6.46, 6.68, 1.03, 1.29)):                # лючки
        q = np.stack([np.abs(y - (a + b) / 2) - (b - a) / 2 + .04, np.abs(z - (c + f) / 2) - (f - c) / 2 + .04]); e = np.hypot(*np.maximum(q, 0)) + np.minimum(q.max(0), 0) - .04; e = np.where(side, e, 9); seam(e, .004); row(e + .016, y + z, .05)
    return p, n, d, line * (d > .004), riv * (d > .004)


def livery(name, base, p, old, op):
    """чіткі межі фарб за тими самими формулами, що в make_mi8.py; тон кожної фарби - медіана рідної обшивки. old, op - кольори й місця зразків"""
    ref = {'mi8_blue': ((230, 232, 230), (22, 84, 158)), 'mi8_rescue': ((22, 84, 158), (240, 184, 40), (230, 232, 230))}.get(name)
    if ref is None: return base
    k = np.argmin([np.abs(old - np.array(c)).sum(1) for c in ref], 0); tone = [np.median(old[k == i], 0) if (k == i).any() else np.array(c, float) for i, c in enumerate(ref)]; on = lambda e: np.clip(e / .006 + .5, 0, 1)[:, None]; z = p[:, 2]
    if name == 'mi8_blue': q = op[:, 1] < 6.5; h = np.linspace(1.25, 1.55, 61); h0 = h[np.argmin([((op[q, 2] > a) != (k[q] == 1)).sum() for a in h])]; print('межа синього, м', h0.round(3)); a = on(z - h0); return tone[0] * (1 - a) + tone[1] * a
    a = on(np.minimum(6.35 - p[:, 1], np.minimum(z - .55, .89 - z))); b = on(np.minimum(6.35 - p[:, 1], .55 - z)); return tone[0] * (1 - a) * (1 - b) + tone[1] * a + tone[2] * b


def main():
    src = {k: read(k) for k in NAMES}; cutn = {k: [shear(t) for t in v] for k, v in src.items()}; S = Shape(ring_of(src['mi8_white'][0])); W = panes(); at = Atlas([q[0] for v in cutn.values() for q in v]); pt = Patches(at); tl = Tiles(S, W, at)
    for k, w in W.items(): c = w.c; r = S.inside(w.q); print('  шибка', k, 'центр', c.round(2), 'кути від обшивки, мм', (r * 1000).round().astype(int))
    r, c, u, v = tl.texels(); p, n, d, line, riv = relief(S, W, u, v); old, win = cutn['mi8_white'][0][1:]; rng = np.random.default_rng(3)
    def scatter(t, k): a = np.linalg.norm(np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3]), axis=1); i = rng.choice(len(t), k, p=a / a.sum()); return np.einsum('ij,ijk->ik', rng.dirichlet((1, 1, 1), k), t[i])
    Y1 = 6.0; q = scatter(old, 120000); q = q[cKDTree(scatter(win, 60000)[:, :3]).query(q[:, :3], workers=4)[0] > .085]; q = q[~((q[:, 1] < 6.08) & (np.abs(q[:, 0]) > .7) & (q[:, 2] > 2.05) & (q[:, 2] < 2.65))]; lift = lambda y: np.where(y < Y1, y, Y1 + (y - Y1) * (7.97 - Y1) / (TIP - Y1))
    e, j = cKDTree(q[:, :3]).query(np.stack([p[:, 0], lift(p[:, 1]), p[:, 2]], 1), 40, workers=4); w = np.exp(-(e - e[:, :1]) / .05); w /= w.sum(1, keepdims=True); col, row = (q[:, 6] * N).astype(int), ((1 - q[:, 7]) * N).astype(int)
    near = np.flatnonzero(p[:, 1] < Y1 + .03); o = old[old[..., 1].min(1) < Y1 + .1]; z = scatter(o, 900000); nj = cKDTree(z[:, :3]).query(p[near], workers=4)[1]; nc, nr = np.clip((z[nj, 6] * N).astype(int), 0, N - 1), np.clip(((1 - z[nj, 7]) * N).astype(int), 0, N - 1); mix = np.clip((Y1 + .02 - p[near, 1]) / .03, 0, 1)[:, None]      # до Y1 - рідна фарба точка в точку
    P = p.astype(np.float32); n1, n2, n3, n4 = (M.noise3(P, .004, s, 50 + i) for i, s in enumerate(((.5, .5, .5), (.10, .10, .10), (.035, .035, .30), (.012, .012, .012)))); nml = np.asarray(Image.open(io.BytesIO(git('textures/mi8_NML.png'))).convert('RGBA').resize((N, N), Image.BILINEAR)).astype(np.float32); med = np.median(nml[row, col][:, 2:], 0)
    under = np.exp(-np.clip(d, 0, 1) / .02) * .10; low = np.clip((1.1 - p[:, 2]) / .7, 0, 1); f = (1 + .035 * np.clip(n1, -1.6, 1.6) + .03 * np.clip(n2, -1.5, 1.5) + .012 * n4) * (1 - .07 * np.clip(n3 - .2, 0, 1.6) * (np.abs(n[:, 2]) < .7)) * (1 - under) * (1 - .10 * low) * (1 - .50 * line) * (1 - .20 * np.clip(riv * 1.5 % 1, 0, 1) + .03 * riv)
    H = np.zeros((N, N), np.float32); H[r, c] = riv * .9 - line * 1.4; gx, gy = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) * 32, (np.roll(H, -1, 0) - np.roll(H, 1, 0)) * 32; nml[r, c] = np.stack([128 - gx[r, c], 128 + gy[r, c], np.full(len(r), med[0]), med[1] - 30 * line + 5 * n2], 1); pt.put_nml(nml)
    Image.fromarray(nml.clip(0, 255).astype(np.uint8), 'RGBA').resize((2048, 2048), Image.BOX).save(texture_path('mi8_NML.png'), compress_level=6)
    lod = []
    for l, (nu, nv) in enumerate(((TU * 7, TV * 5), (TU * 3, TV * 2))):
        o, g = nose(S, W, tl, pt, nu, nv, l == 1); k = Kit(pt); cabin(S, k) if l == 0 else (k.box((X0, 6.55, 1.55), (1.6, .05, 1.5), 'wall'), [k.box((X0 + s * .56, 6.85, 1.4), (.44, .12, .75), 'seat') for s in (1, -1)], [k.box((X0 + s * .54, 7.75, 1.43), (.5, .14, .34), 'black') for s in (1, -1)], k.box((X0, 7.1, FLOOR), (1.6, 1.1, .02), 'floor')); outside(S, W, k, l == 1, tl); lod.append((np.concatenate([o] + k.t), g)); print('LOD%d: ніс %d, деталі %d, скло %d' % (l, len(o), sum(map(len, k.t)), len(g)))
    def mesh(a): m = Mesh(); m.tris = [tuple((q[:3], q[3:6], (float(q[6]), float(q[7]))) for q in t) for t in a]; return m
    for name in sys.argv[2:] or NAMES:
        im = np.asarray(Image.open(io.BytesIO(git('textures/%s.png' % name))).convert('RGBA')).astype(np.float32); soft = cv2.medianBlur(im[..., :3].astype(np.uint8), 15).astype(np.float32); base = livery(name, (soft[row, col][j] * w[..., None]).sum(1), p, soft[row, col], q); new = base * f[:, None]; new[near] = new[near] * (1 - mix) + im[nr, nc, :3] * mix; im[r, c, :3] = new; im[r, c, 3] = 255; pt.put(im); Image.fromarray(im.clip(0, 255).astype(np.uint8), 'RGBA').save(texture_path(name + '.png'), compress_level=6)
        write_obj8(object_path('aircraft/%s.obj' % name), [(z0, z1, [(mesh(np.concatenate([cutn[name][l][0], lod[l][0]])), ['ATTR_no_blend\t0.5']), (mesh(np.concatenate([back(lod[l][1]), lod[l][1]]) if l == 0 else lod[l][1]), ['ATTR_blend'])]) for l, (z0, z1) in enumerate(((0, 250), (250, 4500)))], '../../textures/%s.png' % name, '../../textures/mi8_NML.png')
        print(name, 'трикутників', len(cutn[name][0][0]) + len(lod[0][0]) + 2 * len(lod[0][1]), len(cutn[name][1][0]) + len(lod[1][0]) + len(lod[1][1]))


if __name__ == '__main__': main()
