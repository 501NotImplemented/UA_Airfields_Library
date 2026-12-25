"""Ту-134УБЛ на стоянці: aircraft/tu134ubl_blue (білий, синьо-бірюзова смуга) і aircraft/tu134ubl_stored (вицвілий, двигуни закрито заглушками).

Планер, шасі, кабіна й салон - з готового aircraft/tu134_white (make_tu134.py): «Tupolev Tu 134» автора helijah (Emmanuel Baranger), CC BY 4.0,
https://sketchfab.com/3d-models/tupolev-tu-134-725ba7f81f494f4ebf7117056bfb69fc
Зміни: новий довгий ніс під радар замість кабіни штурмана й підвісного обтічника, закрито кожен другий ілюмінатор, інші двері, нова фарба.
Обводи носа, ілюмінатори, двері й смуга - обміри фото борту «43» (Київ) і борту в Саратові: камеру відновлено за колесами, двигуном, крилом, стабілізатором
і лобовим склом моделі (похибка близько 2 пікселів); фото Commons, CC BY-SA, лише обміри. Вістря на y = 23,33: довжина 41,9 м.
Припущення: поперечні перерізи носа між обрисами збоку й спереду. Бортових номерів, емблем і написів немає. Осі: x праворуч, y ніс, z вгору.
Запуск: python make_tu134ubl.py [тека виводу]   (читає objects/aircraft/tu134_white.obj і textures/tu134_white.png, tu134_NML.png)"""
import os

import cv2
import numpy as np
from PIL import Image

import make_mig29 as M
import sf_aircraft as A
from airframe import sdf, smooth, soft
from library_paths import LIBRARY

N = 4096; Y0, Y1, ZS, YT, C0 = 15.2, 16.32, 3.6, 23.33, 2.95                                    # межі старої обшивки, рівень під лобовим склом, вістря, вісь полярної сітки
SEC = np.array([(15.2, 1.80, 4.53, C0, 1.345, 2, 2), (15.8, 1.81, 4.25, C0, 1.235, 2, 2), (16.32, 1.83, 3.87, C0, 1.125, 2, 2), (17.0, 1.85, 3.71, 2.85, 1.055, 1.95, 2.05), (17.7, 1.875, 3.58, 2.72, 1.00, 1.88, 2.12),
                (18.4, 1.90, 3.45, 2.62, .95, 1.8, 2.2), (19.2, 1.94, 3.285, 2.565, .845, 1.8, 2.2), (20.0, 2.025, 3.115, 2.54, .705, 1.82, 2.15), (20.8, 2.145, 2.95, 2.52, .55, 1.85, 2.1), (21.6, 2.28, 2.79, 2.50, .385, 1.9, 2.05),
                (22.3, 2.38, 2.65, 2.48, .235, 2, 2), (22.8, 2.425, 2.555, 2.465, .125, 2, 2), (23.2, 2.442, 2.482, 2.455, .035, 2, 2), (YT, 2.447, 2.457, 2.452, .006, 2, 2)])
SHUT = (11.38, 9.02, 7.08, 5.22, 3.34, 1.40, -.86, -2.70); OPEN = (13.13, 10.22, 8.06, 6.18, 4.28, 2.44, .06, -1.78, -3.88)     # осі ілюмінаторів на висоті 3,52
DOORS = {1: ((13.13, 3.28, .37, .73), (.06, 3.44, .30, .42)), -1: ((10.22, 3.42, .38, .78), (.06, 3.44, .30, .42))}             # y, z, півширина, піввисота


# ---------- готовий літак ----------
def load(f):
    V, I, R = [], [], []
    for l in open(f):
        p = l.split()
        if not p: continue
        if p[0] == 'VT': V.append([float(q) for q in p[1:9]])
        elif p[0] == 'IDX10': I += map(int, p[1:])
        elif p[0] == 'IDX': I.append(int(p[1]))
        elif p[0] == 'TRIS': R.append((int(p[1]), int(p[2])))
    V, I = np.array(V), np.array(I); W = np.stack([V[:, 0], -V[:, 2], V[:, 1], V[:, 3], -V[:, 5], V[:, 4], V[:, 6], V[:, 7]], 1)
    near, _, far, glass = [W[I[a:a + n]].reshape(-1, 3, 8) for a, n in R]; return near, far, glass


class Sheet:
    """те саме, що sf_aircraft.Baked, але карти координат і нормалей відновлено з розгортки готового OBJ"""
    def __init__(self, tris, tex):
        self.N = N; self.base = np.asarray(Image.open(tex).convert('RGB')).astype(np.float32); self.pos = np.zeros((N, N, 3), np.float32); self.nor = np.zeros((N, N, 3), np.float32); self.cover = np.zeros((N, N), bool)
        self.ao = np.ones((N, N), np.float32); self.line = np.zeros((N, N), np.float32); self.fresh = np.zeros((N, N), bool)
        for t in tris:
            u, v = t[:, 6] * N - .5, (1 - t[:, 7]) * N - .5; x0, x1, y0, y1 = (int(q) for q in (np.floor(u.min()), np.ceil(u.max()) + 1, np.floor(v.min()), np.ceil(v.max()) + 1)); x0, y0 = max(x0, 0), max(y0, 0); D = (v[1] - v[2]) * (u[0] - u[2]) + (u[2] - u[1]) * (v[0] - v[2])
            if abs(D) < 1e-6: continue
            X, Y = np.meshgrid(np.arange(x0, min(x1, N)), np.arange(y0, min(y1, N))); a = ((v[1] - v[2]) * (X - u[2]) + (u[2] - u[1]) * (Y - v[2])) / D; b = ((v[2] - v[0]) * (X - u[2]) + (u[0] - u[2]) * (Y - v[2])) / D; c = 1 - a - b; e = -.02; m = (a >= e) & (b >= e) & (c >= e)
            if m.any(): w = np.stack([a[m], b[m], c[m]], 1); r, q = Y[m], X[m]; self.pos[r, q] = w @ t[:, :3]; self.nor[r, q] = w @ t[:, 3:6]; self.cover[r, q] = True
        self.skin = self.cover.copy(); self.axes()

    def axes(self): self.x, self.y, self.z = (self.pos[..., i] for i in range(3)); self.nx, self.ny, self.nz = (self.nor[..., i] for i in range(3)); self.ax = np.abs(self.x)

    seams, seam, rivets = A.Baked.seams, A.Baked.seam, A.Baked.rivets

    def room(self, h, w):
        """вільний прямокутник атласу; рядок і стовпчик першого пікселя"""
        P = 8; I = cv2.integral(self.busy.astype(np.uint8)); h, w = h + 2 * P, w + 2 * P; free = np.argwhere(I[h:, w:] - I[:-h, w:] - I[h:, :-w] + I[:-h, :-w] == 0)
        if not len(free): return None
        return free[0] + P

    def patch(self, g, nr, px):
        """нова поверхня: сітка точок g (m, n, 3) з нормалями nr; повертає трикутники (k, 3, 8), лицем за нормаллю"""
        m, n = g.shape[:2]; H = int(np.linalg.norm(np.diff(g, axis=0), axis=2).sum(0).max() * px) + 6; W = int(np.linalg.norm(np.diff(g, axis=1), axis=2).sum(1).max() * px) + 6; rc = self.room(H, W)
        if rc is None: raise SystemExit('немає місця в атласі: %d x %d' % (H, W))
        r, c = rc; R = (slice(r - 4, r + H + 4), slice(c - 4, c + W + 4)); rr, cc = np.mgrid[-4:H + 4, -4:W + 4].astype(np.float32); mx, my = np.clip(cc / (W - 1), 0, 1) * (n - 1), np.clip(rr / (H - 1), 0, 1) * (m - 1)
        self.pos[R] = cv2.remap(g.astype(np.float32), mx, my, cv2.INTER_LINEAR); self.nor[R] = cv2.remap(nr.astype(np.float32), mx, my, cv2.INTER_LINEAR)
        for a, v in ((self.cover, True), (self.skin, True), (self.fresh, True), (self.busy, True), (self.base, 230), (self.ao, 1)): a[R] = v
        V = np.concatenate([g, nr, np.stack(np.broadcast_arrays((c + .5 + np.arange(n)[None] / (n - 1) * (W - 1)) / N, 1 - (r + .5 + np.arange(m)[:, None] / (m - 1) * (H - 1)) / N), -1)], 2); T = []
        for i in range(m - 1):
            for j in range(n - 1): T += [(V[i, j], V[i + 1, j], V[i + 1, j + 1]), (V[i, j], V[i + 1, j + 1], V[i, j + 1])]
        return facing(np.array(T))


def facing(t):
    k = np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3]); t = t[np.linalg.norm(k, axis=1) > 1e-7]; k = np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3]); bad = (k * t[..., 3:6].sum(1)).sum(1) < 0; t[bad] = t[bad][:, ::-1]; return t


def split(t, axis, at):
    """трикутники, розрізані площиною: (менше at, більше at)"""
    s = t[..., axis] - at; lo, hi = t[(s <= 1e-6).all(1)], t[(s >= -1e-6).all(1) & ~(s <= 1e-6).all(1)]; L, H = [], []
    for q, d in zip(*(a[(s < -1e-6).any(1) & (s > 1e-6).any(1)] for a in (t, s))):
        P, Q = [], []
        for i in range(3):
            j = (i + 1) % 3
            if d[i] <= 0: P.append(q[i])
            if d[i] >= 0: Q.append(q[i])
            if d[i] * d[j] < 0: k = q[i] + (q[j] - q[i]) * d[i] / (d[i] - d[j]); P.append(k); Q.append(k)
        for O, poly in ((L, P), (H, Q)): O += [(poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1)]
    f = lambda a, b: np.concatenate([a, np.array(b)]) if b else a
    return f(lo, L), f(hi, H)


def cast(T, o, d, y):
    """найдальша точка зовнішньої обшивки на промені o + r d у площині y: T - трикутники, o, d - (x, z)"""
    P = T[..., :3]; s = P[..., 1] - y; m = (s.min(1) <= 0) & (s.max(1) > 0); best = 0.
    for t, q in zip(P[m], s[m]):
        e = [t[i] + (t[(i + 1) % 3] - t[i]) * q[i] / (q[i] - q[(i + 1) % 3]) for i in range(3) if (q[i] <= 0) != (q[(i + 1) % 3] <= 0)]
        if len(e) != 2: continue
        a, b = (np.array((p[0], p[2])) for p in e); v = b - a; D = d[0] * -v[1] + d[1] * v[0]
        if abs(D) < 1e-9: continue
        w = a - o; r, k = (w[0] * -v[1] + w[1] * v[0]) / D, (d[0] * w[1] - d[1] * w[0]) / D
        if -1e-4 <= k <= 1.0001: best = max(best, r)
    return best


# ---------- новий ніс ----------
sm = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))


def polar(y, f):
    """радіус перерізу носа від осі zc(y) під кутом f"""
    zb, zt, zc, w, nu, nl = (smooth(SEC[:, 0], SEC[:, i], y) for i in range(1, 7)); up = np.sin(f) > 0; h, n = np.where(up, zt - zc, zc - zb), np.where(up, nu, nl); return (np.abs(np.cos(f) / w) ** n + np.abs(np.sin(f) / h) ** n) ** (-1 / n), zc


def nose(skin):
    """оболонка під лобовим склом (Y0..Y1, до рівня ZS) і ніс попереду (Y1..YT); край точно збігається зі старою обшивкою"""
    out = []; hp = np.pi / 2; ys, nf = (np.linspace(Y0, Y1, 7), 17)
    yb = np.concatenate([np.linspace(Y1, 19, 13), np.linspace(19, 22.4, 13)[1:], (22.7, 23.0, 23.2, YT)]); up = 13
    for s in (1, -1):
        O = np.array((0, C0)); ray = lambda y, f: cast(skin, O, np.array((s * np.cos(f), np.sin(f))), y)
        def sill(y):                                                                        # кут, де стара обшивка на рівні ZS
            a, b = .2, 1.2
            for _ in range(18): c = (a + b) / 2; a, b = (c, b) if C0 + ray(y, c) * np.sin(c) < ZS else (a, c)
            return a
        S = np.array([sill(y) for y in ys]); u = np.linspace(0, 1, nf); F = -hp + (S[:, None] + hp) * u; R = polar(np.repeat(ys[:, None], nf, 1), F)[0]
        da = np.array([ray(Y0 - 1e-4, f) for f in F[0]]) - R[0]; db = np.array([ray(y - 1e-4, f) for y, f in zip(ys, S)]) - R[:, -1]; fa = 1 - sm((ys - Y0) / .95)[:, None]; fb = 1 - sm((S[:, None] - F) / .8); D = fa * da[None] + fb * (db[:, None] - fa * da[-1]); G = R + D
        Pa = np.stack([s * G * np.cos(F), np.repeat(ys[:, None], nf, 1), C0 + G * np.sin(F)], -1)
        fu = np.linspace(S[-1], hp, up)[1:]; ring = np.concatenate([F[-1], fu]); dc = np.concatenate([D[-1], np.array([ray(Y1 - 1e-4, f) for f in fu]) - polar(np.full(up - 1, Y1), fu)[0]]); Yb, Fb = np.meshgrid(yb, ring, indexing='ij'); Rb, zc = polar(Yb, Fb); Rb = Rb + dc[None] * (1 - sm((Yb - Y1) / 1.3)); Pb = np.stack([s * Rb * np.cos(Fb), Yb, zc + Rb * np.sin(Fb)], -1)
        print('борт %+d: відступ від старої обшивки, м: ззаду %.3f, збоку %.3f, спереду %.3f' % (s, np.abs(da).max(), np.abs(db).max(), np.abs(dc).max()))
        for P in (Pa, Pb): P[:, 0, 0] = 0
        Pb[:, -1, 0] = 0; full = np.concatenate([Pa, Pb[1:, :nf]]); m = len(ys)

        def normals(P, back=None):
            mir = P * (-1, 1, 1); E = np.concatenate([mir[:, 1:2], P, (mir[:, -2:-1] if abs(P[:, -1, 0]).max() < 1e-6 else 2 * P[:, -1:] - P[:, -2:-1])], 1); dy = np.gradient(E, axis=0)[:, 1:-1]; df = (E[:, 2:] - E[:, :-2]); n = np.cross(dy, df); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9); return n * np.sign((n * (P - np.array((0, 0, 2.6)))).sum(2).mean())
        Na, Nb = normals(full)[:m], normals(Pb); Nb[0, :nf] = Na[-1]
        out.append((s, Pa, Na, Pb, Nb))
    return out


def lid(skin, yc, s, n):
    """ділянка обшивки 0,6 x 0,6 м на місці ілюмінатора: край лежить на старій обшивці, усередині - дуга фюзеляжу"""
    a = np.linspace(-.3, .3, n); Yy, Zz = np.meshgrid(yc + a, 3.52 + a, indexing='ij'); arc = np.sqrt(1.48 ** 2 - (Zz - 3.25) ** 2); d = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i in (0, n - 1) or j in (0, n - 1): r = cast(skin, np.array((0, Zz[i, j])), np.array((s, 0.)), Yy[i, j]); d[i, j] = r - arc[i, j] if r > 1.3 else 0
    u = np.linspace(0, 1, n)[:, None]; v = u.T; d = (1 - u) * d[:1] + u * d[-1:] + (1 - v) * d[:, :1] + v * d[:, -1:] - ((1 - u) * (1 - v) * d[0, 0] + u * (1 - v) * d[-1, 0] + (1 - u) * v * d[0, -1] + u * v * d[-1, -1])
    X = arc + d; return np.stack([s * X, Yy, Zz], -1), np.stack([s * arc / 1.48, 0 * arc, (Zz - 3.25) / 1.48], -1)


def rebuild(t):
    """стара сітка без носа, підвісного обтічника й зайвих ілюмінаторів; повертає сітку і зовнішню обшивку до різання"""
    c = t[..., :3].mean(1); n = t[..., 3:6].sum(1); out = (n[:, 0] * c[:, 0] + n[:, 2] * (c[:, 2] - C0)) > 0; r = np.hypot(c[:, 0], c[:, 2] - C0); skin = t[out & (c[:, 1] > -5) & (np.abs(c[:, 0]) < 1.6) & (c[:, 2] > 1.5) & (r > .6)]
    t = split(t, 1, Y1)[0]; a, b = split(t, 1, Y0); lo, hi = split(b, 2, ZS); c = lo[..., :3].mean(1); n = lo[..., 3:6].sum(1); R = polar(c[:, 1], np.arctan2(c[:, 2] - C0, np.abs(c[:, 0])))[0]; rr = np.hypot(c[:, 0], c[:, 2] - C0); outer = (n[:, 0] * c[:, 0] + n[:, 2] * (c[:, 2] - C0)) > 0
    lo = lo[~(((rr > .955 * R) & outer) | ((c[:, 2] < 2.06) & (np.abs(c[:, 0]) < .56)))]; t = np.concatenate([a, lo, hi])
    for yc in SHUT:
        a, m = split(t, 1, yc - .3); m, b = split(m, 1, yc + .3); lo, m = split(m, 2, 3.22); m, hi = split(m, 2, 3.82); c = m[..., :3].mean(1); n = m[..., 3:6].sum(1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); out = n[:, 0] * np.sign(c[:, 0]); side = np.abs(c[:, 0]) > 1.33
        t = np.concatenate([a, b, lo, hi, m[~(side & (out > -.5))]])                         # лишається салон і внутрішня стінка
    return t, skin


def scoops(uv):
    """дрібні деталі: антена на носі, приймачі тиску й датчики кута біля кабіни"""
    T = []
    def quad(a, b, c, d):
        n = np.cross(np.subtract(b, a), np.subtract(c, a)); n = n / np.linalg.norm(n)
        for k in (1, -1): T.extend([[tuple(p) + tuple(n * k) + uv for p in q] for q in ((a, b, c), (a, c, d))])
    zt = lambda y: float(smooth(SEC[:, 0], SEC[:, 2], y))
    for x in (.012, -.012): quad((x, 17.48, zt(17.48) - .02), (x, 17.24, zt(17.24) - .02), (x * .4, 17.24, zt(17.24) + .11), (x * .4, 17.31, zt(17.31) + .11))
    for s in (1, -1):
        for y, z, L in ((14.42, 3.06, .20), (14.42, 3.40, .15)):
            x = s * (1.425 if z < 3.2 else 1.41)
            for dz in (.012, -.012): quad((x, y - .05, z + dz), (x, y + .03, z + dz), (x + s * .10, y + .05, z + dz * .6), (x + s * .10, y - .02, z + dz * .6)); quad((x + s * .10, y - .03, z + dz), (x + s * .10, y + L, z + dz * .5), (x + s * .115, y + L, z - dz * .5), (x + s * .125, y - .03, z - dz))
    return facing(np.array(T, float))


def beacon(uv):
    """червоний маяк на спині фюзеляжу"""
    P = lambda i, j: np.array((np.cos(j * np.pi / 6) * np.cos(i * np.pi / 6), np.sin(j * np.pi / 6) * np.cos(i * np.pi / 6), np.sin(i * np.pi / 6))); T = []
    for i in range(3):
        for j in range(12):
            for t in (((i, j), (i, j + 1), (i + 1, j + 1)), ((i, j), (i + 1, j + 1), (i + 1, j))): T.append([tuple((0, 8.9, 4.715) + P(*k) * (.075, .075, .14)) + tuple(P(*k)) + uv for k in t])
    return facing(np.array(T, float))


def plugs():
    """червоні заглушки в повітрозабірниках"""
    out = []
    for s in (1, -1):
        r, a = np.meshgrid(np.linspace(.02, .69, 6), np.linspace(0, 2 * np.pi, 33), indexing='ij'); bulge = .07 * (1 - (r / .69) ** 2); g = np.stack([s * 2.23 + r * np.cos(a), -5.50 + bulge, 3.6 + r * np.sin(a)], -1); n = np.stack([r * np.cos(a) * .25, np.ones_like(r), r * np.sin(a) * .25], -1); out.append((g, n / np.linalg.norm(n, axis=2, keepdims=True)))
    return out


def clean(t):
    """одиничні нормалі; без вироджених трикутників, що лишаються після різання"""
    t = np.array(t, float); L = np.linalg.norm(t[..., 3:6], axis=2, keepdims=True); face = np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3]); a = np.linalg.norm(face, axis=1, keepdims=True); t[..., 3:6] = np.where(L > 1e-3, t[..., 3:6] / np.maximum(L, 1e-9), (face / np.maximum(a, 1e-12))[:, None])
    e = np.max([np.linalg.norm(t[:, i, :3] - t[:, i - 1, :3], axis=1) for i in range(3)], 0); return t[a[:, 0] > 2e-4 * np.maximum(e, 1e-3)]


def part(m, f, *a):
    """відстань f лише в пікселях m, решта далеко"""
    out = np.full(m.shape, 9., np.float32); out[m] = f(*(q[m] for q in a)); return out


# ---------- фарба ----------
LOOK = {'tu134ubl_blue': dict(top=(197, 205, 211), belly=(176, 184, 190), wing=(172, 177, 181), band=(28, 116, 150), trim=(240, 241, 240), dome=(232, 233, 229), tip=(20, 84, 150), glare=(20, 21, 25), dirt=.45, fade=.03),
        'tu134ubl_stored': dict(top=(184, 193, 200), belly=(162, 170, 176), wing=(154, 159, 163), band=(62, 136, 160), trim=(222, 224, 222), dome=(218, 217, 208), tip=(38, 98, 146), glare=(31, 31, 34), dirt=1., fade=.06)}
BAND = {1: [(-5.6, 3.74), (12.69, 3.72), (12.10, 3.03), (18.0, 2.80), (18.0, 2.77), (11.18, 2.64), (11.45, 3.27), (-5.6, 3.55)], -1: [(-5.6, 3.74), (12.57, 3.72), (11.95, 3.03), (18.0, 2.80), (18.0, 2.77), (11.42, 2.66), (11.72, 3.28), (-5.6, 3.55)]}
DOME = [(18.05, 1.0), (18.05, 2.44), (18.70, 2.735), (19.4, 2.70), (22.65, 2.475), (22.65, 1.0)]     # радіопрозорий низ носа збоку


def paint(B, old, nml):
    x, y, h, ax = B.x, B.y, B.z, B.ax; lum = old.mean(2); sat = old.max(2) - old.min(2); body = B.cover & (np.hypot(ax, h - 3.25) > 1.40) & (np.hypot(ax, h - 3.25) < 1.53) & (y > -5.7) & (y < 16.35) & ((B.nx * x + B.nz * (h - 3.25)) > 0)
    cone = B.cover & ~B.fresh & (y > 14.4) & (y < 16.35) & (ax < 1.6) & ((B.nx * x + B.nz * (h - C0)) > .2) & (h > 1.75) & (lum > 120) & (np.hypot(ax, h - C0) > .8 * np.interp(y, SEC[:3, 0], SEC[:3, 4])); stripe = (h > 2.9) & (h < 3.28) & (np.abs(B.nx) > .8) & (sat > 40); fus = (body & ((lum > 120) | stripe | (np.abs(B.nx) > .6)) | cone) & B.cover | B.fresh
    paintable = B.cover & ~fus & (lum > 95); red = B.cover & (sat > 70) & (old[..., 0] > old[..., 2] * 1.6) & (((ax > 13.3) & (h < 3.2)) | ((ax > 5.2) & (h > 8.2))); flag = B.cover & (ax < .5) & (h > 6.6) & (h < 8.1) & (y > -13.8) & (y < -11.3)
    plane = (ax > 1.48) & (h < 3.6) & ~((np.hypot(ax - 2.23, h - 3.6) < 1.05) & (y < -5)); finlum = np.median(lum[B.cover & (ax < .5) & (h > 5.6) & (h < 6.5) & (y > -13.5) & (y < -11.3) & (lum > 180)])
    # рівна обшивка без старих ліній, дверей і швів
    bad = B.fresh | ~fus | ((h > 2.93) & (h < 3.24) & (y < 12.6)) | (lum < 178); w = (~bad).astype(np.float32); g = lambda a: cv2.GaussianBlur(a, (0, 0), 14); r = np.where(g(w) > .02, g(lum * w) / np.maximum(g(w), 1e-3), 226); shade = np.clip(r / 226, .75, 1.04)
    p = B.pos[fus]; q = np.ones(lum.shape, np.float32); q[fus] = 1 + .012 * np.clip(M.noise3(p, .004, (.6, .9, .5), 7), -1.6, 1.6)
    # шви, заклепки, двері
    side = fus & (np.abs(B.ny) < .9); arc = np.arctan2(x, h - np.where(y > Y1, 2.7, 3.25)) * 1.4; frames = np.arange(-5.3, 16.2, .62); B.line[:] = 0
    B.seams(side, y, [15.15, 14.0, 12.0, 8.55, 4.75, .72, -3.3], .0055, .8); B.seams(side & (y < 15), h, [2.55, 4.15], .005, .5); B.rivets(side & (y < 15.1), y, [v + d for v in frames for d in (-.03, .03)], arc, .07, .006, .28)
    top = B.fresh & (y > Y1 - 1.2); seamz = np.interp(y, [16, 18.70, 19.4, 22.65], [2.76, 2.735, 2.70, 2.475]); B.seams(top, y, [16.55, 17.55], .006, .9); B.seams(top & (h > seamz), y, [18.1, 18.75, 19.4, 20.05, 20.7, 21.35], .006, .85); B.rivets(top & (h > seamz), y, [v + d for v in (17.55, 18.1, 18.75, 19.4, 20.05, 20.7, 21.35) for d in (-.045, .045)], arc, .06, .006, .4)
    deck = np.interp(y, [15.6, 16.3, 17.0, 17.8, 18.8, 19.8, 21.0], [1.0, .95, .80, .66, .47, .32, .18]); hingez = np.interp(y, [17.55, 21.35], [3.10, 2.76]); B.seam(top & (y > 18.1) & (y < 21.35), np.abs(h - hingez), .006, .85); B.rivets(top & (y > 18.6), h - seamz, [.035], y, .055, .007, .55)
    dome = part(top & (y > 17.8), lambda a, b: sdf(DOME, a, b, .06), y, h); B.seam(top, np.abs(dome), .008, 1.1)
    for s in (1, -1):
        for cy, cz, hw, hh in DOORS[s]:
            k = .11; o = np.hypot(np.maximum(np.abs(y - cy) - hw + k, 0), np.maximum(np.abs(h - cz) - hh + k, 0)) - k; ins = np.minimum(hw - np.abs(y - cy), hh - np.abs(h - cz)); B.seam(fus & (B.nx * s > .5), np.where(ins > .16, 1, np.abs(o)), .011, 1.3)
    ring = np.min([np.hypot(y - c + .02, h - 3.446 - .004 * c) for c in OPEN[1:]] + [np.hypot(y - 13.129, h - 3.558) + .045], 0); B.seam(fus & (y < 13.6), np.abs(ring - .262), .007, .75)
    lamp = np.hypot(y - 15.98, (h - 2.24) * 1.15); inspect = np.hypot(y - 18.95, h - 2.98); B.seam(top, np.abs(inspect - .11), .006, .8)
    for v, L in LOOK.items():
        rgb = old.copy(); K = lambda c: np.array(c, np.float32); d = L['dirt']
        for m, base, c in ((paintable & (sat < 45) & plane, 192, L['wing']), (paintable & (sat < 45) & ~plane, 212, L['top'])): rgb[m] = np.minimum(lum[m] / base, 1.1)[:, None] * K(c)      # тон зі збереженням швів і тіней
        rgb[red] = (np.clip(lum[red] / np.median(lum[red]), .8, 1.1)[:, None]) * K(L['wing']) if red.any() else 0
        rgb[flag] = finlum / 212 * K(L['top'])
        t = np.broadcast_to(K(L['top']), old.shape).copy()
        def lay(m, a, c): a = np.clip(a, 0, 1); i = m & (a > 0); t[i] = t[i] * (1 - a[i][:, None]) + K(c) * a[i][:, None]
        lay(fus, soft(2.55 - h, .9), L['belly'])
        for s in (1, -1):
            m = fus & (x * s > 0) & (y > -5.7); f = part(m & (h > 2.4) & (h < 4), lambda a, b: sdf(BAND[s], a, b), y, h); taper = np.interp(y, [16.5, 18.2], [.095, .03]); lay(m & (y > -5.7), soft(taper - f, .012), L['trim']); lay(m & (y > -5.7), soft(-f, .010), L['band'])
        lay(top, soft(-dome, .012), L['dome']); lay(top | cone, soft(np.minimum(deck - ax, np.minimum(np.where(y < Y1, np.interp(ax, [.05, .40, .92], [3.87, 3.85, 3.785]) - h, 1), 21.0 - y)), .02) * ((B.nz > .15) & (y > 15.55)), L['glare']); lay(top, soft(y - 22.62, .015), L['tip'])
        lay(top, soft(.17 - lamp, .012), (150, 152, 150)); lay(top, soft(.145 - lamp, .012), (98, 101, 104)); lay(top, soft(.10 - np.hypot(y - 16.01, (h - 2.24) * 1.15), .03), (206, 210, 204))
        streak = np.zeros(lum.shape, np.float32); streak[fus] = np.clip(M.noise3(p, .004, (.12, .16, 1.2), 11) * .5, 0, 1) * np.clip((3.3 - h[fus]) / 1.3, 0, 1); lay(fus, streak * .22 * d, (120, 114, 102))
        chip = np.zeros(lum.shape, np.float32); chip[fus] = M.noise3(p, .004, (.05, .10, .05), 13); lay(fus & (h > 3.2) & (y > 16) & (y < 21) & (ax < deck), soft(chip - (2.6 - .7 * d), .3) * .5, (78, 78, 78))
        rgb[fus] = (t * (shade * q * (1 - .55 * B.line))[..., None])[fus]
        cap = B.fresh & (y < -5.35) & (np.abs(ax - 2.23) < .8); rr = np.hypot(ax - 2.23, h - 3.6); rgb[cap] = (K((222, 76, 44)) * (1 - .35 * soft(np.abs(rr - .55) * -1 + .012, .01) - .5 * soft(rr - .645, .02) - .25 * soft(.03 - np.abs(ax - 2.23), .02) * (rr < .5))[..., None])[cap]
        shieldmask = B.cover & (ax < .5) & (h > 5.3) & (np.abs(B.nx) > .5) & (y < -9); print(v, 'щит, px', A.side_decal(B, rgb, M.shield(1200), *SHIELD, shieldmask)); A.save(B, v, rgb, 4096, 0)
    # рельєф
    im = cv2.resize(nml, (N, N), interpolation=cv2.INTER_LINEAR).astype(np.float32); e = -B.line * 1.4; gx, gy = (np.roll(e, -1, 1) - np.roll(e, 1, 1)) * 32, (np.roll(e, -1, 0) - np.roll(e, 1, 0)) * 32; matt = (top | cone) & (ax < deck) & (y < 21) & (B.nz > .15) & ((y >= Y1) | (h < np.interp(ax, [.05, .40, .92], [3.87, 3.85, 3.785]))) & (y > 15.55)
    im[fus] = np.stack([128 - gx, 128 + gy, 0 * e, np.where(matt, 22, 150) - B.line * 40], 2)[fus]; im = A.spread(im, B.cover)
    for sw, _ in A.SW.values(): im[8 + sw:56 + sw, N - 60:N - 12] = (128, 128, 0, 240)
    from library_paths import texture_path
    Image.fromarray(im.clip(0, 255).astype(np.uint8), 'RGBA').resize((2048, 2048), Image.BOX).save(texture_path('tu134ubl_NML.png'), compress_level=9)


SHIELD = (-11.8, 5.97, 1.7)                                                                        # y, z центра щита на кілі, висота


def main():
    near, far, glass = load(os.path.join(LIBRARY, 'objects', 'aircraft', 'tu134_white.obj')); tex = os.path.join(LIBRARY, 'textures', 'tu134_white.png'); nml = np.asarray(Image.open(os.path.join(LIBRARY, 'textures', 'tu134_NML.png')))
    sign = np.sign((np.cross(near[:, 1, :3] - near[:, 0, :3], near[:, 2, :3] - near[:, 0, :3]) * near[..., 3:6].sum(1)).sum()); near, far, glass = (t if sign > 0 else t[:, ::-1] for t in (near, far, glass))
    n2, skin = rebuild(near); f2 = rebuild(far)[0]; c = glass[..., :3].mean(1); gone = (c[:, 1] > Y1 + .02) | ((c[:, 1] > Y0) & (c[:, 2] < 3.3)) | (np.min([np.maximum(np.abs(c[:, 1] - a), np.abs(c[:, 2] - 3.52)) for a in SHUT], 0) < .3); glass = glass[~gone]; print('скло: лишилось', len(glass))
    B = Sheet(n2, tex); B.busy = cv2.dilate(B.cover.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    fm = np.zeros((N, N), np.uint8)
    for t in f2: cv2.fillConvexPoly(fm, np.round(np.stack([t[:, 6] * N, (1 - t[:, 7]) * N], 1)).astype(np.int32), 1)
    B.busy |= fm > 0; B.busy[:80] = B.busy[-12:] = True; B.busy[:, :12] = B.busy[:, -80:] = True; add, addf = [], []; fine = nose(skin)
    for s, Pa, Na, Pb, Nb in fine:
        T = lambda a: a.transpose(1, 0, 2); add += [B.patch(T(Pb[i:j]), T(Nb[i:j]), 112) for i, j in ((0, 13), (12, None))] + [B.patch(T(Pa), T(Na), 112)]     # впоперек і двома частинами: так є місце в атласі
    inside = near[(near[..., 1].mean(1) < 9) & (near[..., 1].mean(1) > 0) & (np.abs(near[..., 0]).mean(1) > 1.38) & (np.abs(near[..., 2].mean(1) - 3.95) < .15) & ((near[..., 3] * near[..., 0]).sum(1) < 0)]; wall = tuple(inside[0, :, 6:8].mean(0)) if len(inside) else (.99, .97); print('внутрішня стінка', len(inside))
    for yc in SHUT:
        for s in (1, -1): g, n = lid(skin, yc, s, 5); add.append(B.patch(g, n, 100)); b = add[-1].copy(); b[..., 0] -= s * .03; b[..., 3:6] *= -1; b[..., 6:8] = wall; add.append(b[:, ::-1])
    caps = [B.patch(g, n, 90) for g, n in plugs()]; add.append(beacon(tuple(caps[0][20, 0, 6:8]))); add.append(scoops(((N - 36) / N, 1 - 96 / N))); B.axes(); add = np.concatenate(add)
    old = B.base.copy(); paint(B, old, nml); allf = np.concatenate([f2, add])
    for v, extra in (('tu134ubl_blue', []), ('tu134ubl_stored', [np.concatenate(caps)])):
        z = dict(near=np.concatenate([n2, add] + extra), far=np.concatenate([allf] + extra), glass=glass); A.mesh_out({k: clean(t) for k, t in z.items()}, N, [(v, v)], 'tu134ubl_NML', 400, 5500)


if __name__ == '__main__': main()
