"""Деталі шасі: кований важіль, циліндр зі змінним радіусом, шланг, болти, фара, стулка на тягах. Осі: x праворуч, y ніс, z вгору."""
import math

import numpy as np

import make_skp11 as Z
from asset_kit import face, turn
from make_stand_equipment import pipe


KEY = 'leg'      # ділянка атласу з фарбою стійок


def V(*a): return np.array(a, float)


def tube(m, a, b, prof, key=KEY, n=20):
    """тіло обертання вздовж a -> b; prof - (частка довжини, радіус), кінці закрито"""
    a, b = V(*a), V(*b); d = b - a; L = np.linalg.norm(d); P = [(0, prof[0][0] * L)] + [(r, q * L) for q, r in prof] + [(0, prof[-1][0] * L)]; turn(m, P, key, tuple(a), tuple(d / L), 8 if Z.LOW else n, 30)


def cyl(m, a, b, r, key=KEY, n=18): tube(m, a, b, [(0, r * .9), (.02, r), (.98, r), (1, r * .9)], key, n)


def prism(m, P, x0, x1, key=KEY, w=.012):
    """плоска кована деталь: опуклий контур (y, z), товщина від x0 до x1, фаска w"""
    x0, x1 = min(x0, x1), max(x0, x1); P = [V(*p) for p in P]; A = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(P, P[1:] + P[:1])); P = P if A > 0 else P[::-1]; c = sum(P) / len(P); I = [p + (c - p) / np.linalg.norm(c - p) * w for p in P]; n = len(P); uv = lambda p: Z.uv(key, .5 + (p[1] - c[0]) * .4, min(max(.5 + (p[2] - c[1]) * .6, .02), .98))
    R = [[(x, *q) for q in Q] for x, Q in ((x0, I), (x0 + w, P), (x1 - w, P), (x1, I))]
    for j in range(3):
        for i in range(n):
            k = (i + 1) % n; q = [V(*R[j][i]), V(*R[j][k]), V(*R[j + 1][k]), V(*R[j + 1][i])]; N = np.cross(q[1] - q[0], q[3] - q[0]); N /= max(np.linalg.norm(N), 1e-9); o = (q[0] + q[2]) / 2 - V((x0 + x1) / 2, *c); q, N = (q[::-1], -N) if N @ o < 0 else (q, N); face(m, [tuple(p) for p in q], tuple(N), [uv(p) for p in q])
    for x, Q, s in ((x0, R[0], -1), (x1, R[3], 1)):
        for i in range(1, n - 1): t = [Q[0], Q[i], Q[i + 1]]; t = t if s > 0 else t[::-1]; Z.add_tri(m, t, [(s, 0, 0)] * 3, [uv(p) for p in t])


def hose(m, P, r=.011, key='black'):
    """гнучкий шланг через точки P"""
    if Z.LOW: return
    P = [V(*p) for p in P]; Q = [P[0]] + P + [P[-1]]; o = []
    for i in range(1, len(Q) - 2):
        for t in np.linspace(0, 1, 6, endpoint=False): a, b, c, d = Q[i - 1:i + 3]; o.append(tuple(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)))
    pipe(m, o + [tuple(P[-1])], r, key, 6)


def bolts(m, c, axis, R, n, r=.012, h=.014, key='alu', turn0=0.):
    """коло болтів із центром c навколо осі x (axis = 1 чи -1 по x)"""
    if Z.LOW: return
    for q in np.linspace(0, 2 * math.pi, n, endpoint=False): a = V(c[0], c[1] + R * math.cos(q + turn0), c[2] + R * math.sin(q + turn0)); turn(m, [(r, -.004), (r, h * .8), (r * .75, h), (0, h)], key, tuple(a), (axis, 0, 0), 6, 30)


def brake(m, x, y, z, s, R, w=.10):
    """гальмо з внутрішнього боку колеса: корпус, фланець, болти"""
    tube(m, (x, y, z), (x + s * w, y, z), [(0, R * .55), (.10, R * .72), (.45, R * .74), (.5, R), (.92, R), (1, R * .95)], KEY, 28); bolts(m, (x + s * w * .5, y, z), -s, R * .87, 12, .010)


def lamp(m, p, r=.10, d=(0, 1, 0)):
    """посадкова фара: корпус, обід, скло"""
    turn(m, [(0, -r * .95), (r * .55, -r * .85), (r * .92, -r * .30), (r * .96, -.02), (r * 1.06, -.02), (r * 1.06, .02), (r * .92, .024), (r * .90, .008)], KEY, p, d, 12 if Z.LOW else 26, 30); turn(m, [(r * .92, .010), (r * .5, .018), (0, .020)], 'alu', p, d, 12 if Z.LOW else 26, 40)


def leaf(m, a, b, y0, y1, key='cowl', t=.018, rib=True):
    """стулка від петлі a = (x, z) до низу b = (x, z), уздовж y0..y1, з відбортовкою й ребрами всередині"""
    a, b = V(*a), V(*b); d = b - a; L = np.linalg.norm(d); d /= L; n = V(-d[1], d[0]); n = n if n[0] * (b[0] - a[0] or a[0]) > 0 else -n; Y = [(y0, 0), (y1, 0), (y1 - .02, L), (y0 + .06, L)]; pt = lambda q, o: tuple(V(a[0] + d[0] * q[1] + n[0] * o, q[0], a[1] + d[1] * q[1] + n[1] * o)); u = lambda q: Z.uv(key, (q[0] - y0) / (y1 - y0), min(q[1] / L, 1))
    def quad(P, N, U):
        P = [V(*p) for p in P]; k = np.cross(P[1] - P[0], P[2] - P[0]); P, U = (P, U) if k @ V(*N) > 0 else (P[::-1], U[::-1]); face(m, [tuple(p) for p in P], N, U)
    for o, s in ((t / 2, 1), (-t / 2, -1)): quad([pt(q, o) for q in Y], (n[0] * s, 0, n[1] * s), [u(q) for q in Y])
    c = V(*pt(((y0 + y1) / 2, L / 2), 0))
    for p, q in zip(Y, Y[1:] + Y[:1]): P = [pt(p, t / 2), pt(q, t / 2), pt(q, -t / 2), pt(p, -t / 2)]; k = np.cross(V(*P[1]) - V(*P[0]), V(*P[2]) - V(*P[0])); k /= np.linalg.norm(k); k = k if k @ (V(*P[0]) - c) > 0 else -k; quad(P, tuple(k), [u(p), u(q), u(q), u(p)])
    if rib and not Z.LOW:
        for f in (.30, .68): pipe(m, [pt((y0 + .05, L * f), -t / 2 - .008), pt((y1 - .04, L * f), -t / 2 - .008)], .012, key, 6)
