"""Вітрова машина на КрАЗі: списаний авіадвигун ВК-1 здуває зі смуги сніг і воду через коліно, спрямоване вліво.

Джерела: фото аеродромних вітрових машин на КрАЗ-255Б і КрАЗ-260 (uncle-vova.com, «Каталог К.В.Х.»; лише для огляду). Двигун і бак - з make_tm59.py,
кабіна й шасі - з make_tz22.py за кресленням КрАЗ-258: задні колеса здвоєні, рама подовжена назад.
Припущення: розміри бака, настилу й коліна знято з фото на око; схема підвісу двигуна узагальнена.
wind_machine_yellow - аеропортова; wind_machine_khaki - військова. Напис українською: «ВОГНЕНЕБЕЗПЕЧНО». Без номерів і емблем.
Осі: x праворуч, y уперед, z вгору; початок координат на землі посередині машини, ніс на північ, струмінь на захід.
Запуск: python make_wind_machine.py [тека виводу]"""
import math

import numpy as np

import make_tm59 as M
import make_skp11 as Z
from asset_kit import Mesh, turn
from library_paths import object_path
from make_stand_equipment import box, pipe
from xpobj import write_obj8

M.NAME, M.TXT = 'wind_machine', {'tankR': (.36, .94), 'tankL': (.06, .64)}
M.PAL = {'khaki': {'cab': (84, 92, 60), 'body': (84, 92, 60), 'rim': (58, 62, 48), 'ink': (222, 222, 212)}, 'yellow': {'cab': (220, 164, 30), 'body': (220, 164, 30), 'rim': (50, 50, 48), 'ink': (150, 32, 24), 'wear': .7}}
M.TY0, M.TL, M.TZ, M.TA, M.TB = 6.02, 2.05, 1.93, .98, .58
K, T = M.K, M.T; SHIFT, EY, EZ, D0, D1 = 10.5, -7.285, 1.92, 5.70, 11.0                        # зсув початку; двигун: зсув уздовж і вісь; настил


def excess(t):
    """зайве зі штатного шасі: запаски, лівий паливний бак (там коліно) і ліхтарі тягача"""
    P = np.array([q[0] for q in t]); a, b = P.min(0), P.max(0)
    return (a[1] > 11.57 and b[1] < 12.02 and a[2] > 1.0 and b[2] > 1.12) or (b[0] < -.39 and a[1] > 11.05 and b[1] < 12.0 and b[2] < 1.12) or (b[1] < 8.052 and a[1] < 8.0 and a[2] > .915 and np.abs(P[:, 0]).min() > .58)


def deck(m):
    lo = Z.LOW; s_ = lambda a, b: sorted((a, b)); box(m, -1.20, 1.20, D0, D1, 1.165, 1.205, 'blk', .008); box(m, .02, 1.20, D1 + .002, 11.90, 1.165, 1.205, 'blk', .008)
    for s in (-1, 1):
        box(m, *s_(s * 1.16, s * 1.215), D0, D1, 1.08, 1.215, 'frame', .008); box(m, *s_(s * .34, s * .42), D0 + .12, 7.96, .88, 1.08, 'blk', .008)                      # обв'язка, подовження рами
        n = 16
        if not lo: [box(m, *s_(s * 1.213, s * 1.222), D0 + .06 + (k + .12) * (D1 - D0 - .12) / n, D0 + .06 + (k + .88) * (D1 - D0 - .12) / n, 1.115, 1.175, 'lred' if k % 2 else 'white', .002) for k in range(n)]
    for y in (5.78, 6.5, 7.3, 8.1, 9.42, 10.9): box(m, -1.16, 1.16, y - .04, y + .04, 1.075, 1.17, 'blk', .008)
    box(m, -1.18, 1.18, D0 - .06, D0 + .04, .74, .88, 'blk', .015); [box(m, *s_(s * .34, s * .42), D0 + .03, D0 + .14, .74, 1.08, 'blk', .01) for s in (-1, 1)]
    for s in (-1, 1): box(m, *s_(s * .86, s * 1.10), D0 - .08, D0 - .05, .77, .85, 'lred', .006); box(m, *s_(s * 1.11, s * 1.17), D0 - .08, D0 - .05, .77, .85, 'orange', .006)
    box(m, .46, 1.17, 11.05, 11.62, 1.20, 1.74, 'frame', .015); box(m, 1.168, 1.180, 11.10, 11.57, 1.25, 1.69, 'frame', .006)                                        # ящик керування
    if not lo: box(m, 1.178, 1.192, 11.14, 11.165, 1.42, 1.52, 'steel', .004); [pipe(m, [(1.182, 11.575, z - .04), (1.182, 11.575, z + .04)], .010, 'steel', 8) for z in (1.36, 1.58)]
    box(m, -1.18, -.06, 11.925, 11.945, 1.09, 2.72, 'blk', .004); [box(m, x - .02, x + .02, 11.943, 11.985, 1.06, 2.60, 'blk', .004) for x in (-.40, -.10)]              # екран за кабіною
    pipe(m, [(.62, 11.86, 1.03), (.62, 11.86, 2.66), (.70, 11.86, 2.80)], .050, 'iron', 14, bend=.10)                                                                # випускна труба тягача
    c = (-1.02, 8.36, 1.205); turn(m, [(0, 0), (.068, 0), (.075, .012), (.075, .42), (.058, .47), (.026, .49), (.026, .53), (0, .53)], 'lred', c, n=18); pipe(m, [(-1.02, 8.36, 1.715), (-1.02, 8.43, 1.715), (-1.05, 8.445, 1.68), (-1.07, 8.42, 1.40)], .011, 'blk', 8, bend=.03)
    turn(m, [(.085, -.02), (.085, .02), (.07, .03), (.066, .12), (.045, .155), (0, .16)], 'orange', (0, 12.55, 2.575), n=20)


def tank(m):
    """бак теплової машини без середнього хомута: він перекривав би напис"""
    e = Mesh(); M.tank(e); y = M.TY0 + M.TL / 2; m.tris += [t for t in e.tris if not all(abs(q[0][1] - y) < .02 and q[0][2] > M.TZ - M.TB * .3 for q in t)]


def motor(m):
    """двигун на стійках, дуга екрана над камерами згоряння"""
    e = Mesh(); M.engine(e); o = np.array([0, EY, EZ - M.EZ]); m.tris += [tuple((np.asarray(p) + o, n, u) for p, n, u in t) for t in e.tris if max(q[0][2] for q in t) + o[2] < 3.2]
    for y, r, x in ((8.865, .645, .84), (10.30, .495, .72)):                                   # хомути й стійки
        turn(m, [(r - .015, -.03), (r, -.03), (r, .03), (r - .015, .03)], 'frame', (0, y, EZ), (0, 1, 0), 40); box(m, -x - .10, x + .10, y - .05, y + .05, 1.20, 1.265, 'frame', .008)
        for s in (-1, 1):
            a = math.radians(38); q = np.array([s * r * math.cos(a), y, EZ - r * math.sin(a)]); pipe(m, [(s * x, y, 1.24), tuple(q)], .038, 'frame', 12); pipe(m, [(s * x * .25, y, 1.24), tuple(np.array([s * r * .45, y, EZ - r * .893]))], .028, 'frame', 10)
            if y > 10: pipe(m, [(s * x, y - .06, 1.25), (s * .80, 8.865, 1.28)], .020, 'frame', 8)
    n = 5 if Z.LOW else 18; th = np.linspace(math.radians(18), math.radians(162), n + 1)
    for s, r in ((1, .80), (-1, .785)): M.skin(m, [[np.array([r * math.cos(a), y, EZ + r * math.sin(a)]) for a in th] for y in (9.72, 10.72)], [[s * np.array([math.cos(a), 0, math.sin(a)]) for a in th]] * 2, lambda i, j: Z.uv('blk', j / n, i))
    for y in (9.74, 10.70):
        pipe(m, [(.7925 * math.cos(a), y, EZ + .7925 * math.sin(a)) for a in th], .014, 'blk', 6, bend=0)
        for a in (18, 162): q = math.radians(a); pipe(m, [(.7925 * math.cos(q), y, EZ + .7925 * math.sin(q)), (math.copysign(.86, math.cos(q)), y, 1.20)], .020, 'blk', 8)
    pipe(m, [(.30, 7.98, 1.60), (.30, 8.12, 1.36), (.46, 8.30, 1.27), (.46, 8.62, 1.27), (.40, 8.70, 1.62)], .024, 'blk', 10, bend=.10); pipe(m, [(.66, 11.08, 1.50), (.66, 10.80, 1.45), (.70, 9.6, 1.30), (.52, 8.98, 1.52)], .016, 'blk', 8, bend=.10)   # паливо й кабель


def duct(m):
    """коліно від труби двигуна вниз перед задніми колесами й уліво"""
    bz = lambda P, t: sum(c * np.array(p, float) for c, p in zip(((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3), P)); lo = Z.LOW; k = 5 if lo else 16; n = 8 if lo else 32
    A, B = ((0, 10.97, EZ), (0, 11.52, EZ), (-.80, 11.42, 1.98), (-.80, 11.42, 1.28)), ((-.80, 11.42, 1.28), (-.80, 11.42, .86), (-.90, 11.42, .62), (-1.34, 11.42, .55))
    C = [bz(A, t) for t in np.linspace(0, 1, k + 1)] + [bz(B, t) for t in np.linspace(0, 1, k + 1)][1:]; d = np.gradient(np.array(C), axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); e = np.array([1., 0, 0]); P, N, I = [], [], []; s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]); s /= s[-1]
    for c, t in zip(C, d):
        e = e - t * np.dot(e, t); e /= np.linalg.norm(e); g = np.cross(t, e); q = [math.cos(a) * e + math.sin(a) * g for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]; R = .335; P.append([c + R * v for v in q]); N.append(q); I.append([c + (R - .012) * v for v in q])
    M.skin(m, P, N, lambda i, j: Z.uv('pipe', s[i], j / n), True); a = 2 * k - (1 if lo else 4); M.skin(m, I[a:], [[-v for v in r] for r in N[a:]], lambda i, j: Z.uv('iron', i / 4, j / n), True)
    f = lambda i, reg, w=.03, r=.36: turn(m, [(.30, -w), (r, -w), (r, w), (.30, w)], reg, tuple(C[i]), tuple(d[i]), 40)
    f(0, 'iron', .03, .495); f(k, 'steel', .045, .352); turn(m, [(.323, -.04), (.352, -.04), (.352, 0), (.323, 0)], 'iron', tuple(C[-1]), tuple(d[-1]), 40)
    c, t = C[a], d[a]; M.face(m, I[a], t, [Z.uv('dark', .5, .5)] * n)
    for y, z in ((11.20, 1.02), (11.64, 1.02)): pipe(m, [(-.40, y, .98), (-.56, y, z)], .022, 'blk', 8)                                                                # підвіс до лонжерона


def build(seg):
    m, g = M.truck(seg); m.tris = [t for t in m.tris if not excess(t)]; K.bind(); [f(m) for f in (deck, tank, motor, duct)]; Z.LOW = False; o = (0, -SHIFT, 0)
    for q in (m, g): q.tris = [tuple((np.asarray(p) + o, n, u) for p, n, u in t) for t in q.tris]
    return m, g


def main():
    for v in M.PAL: M.textures(v)
    near, far = build(26), build(8)
    for v in M.PAL: write_obj8(object_path('vehicles/wind_machine_%s.obj' % v), [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 300, near), (300, 3000, far))], '../../textures/wind_machine_%s.png' % v, '../../textures/wind_machine_NML.png')
    P = np.array([p[0] for t in near[0].tris for p in t]); print('wind_machine', [sum(len(q.tris) for q in x) for x in (near, far)], P.min(0).round(2), P.max(0).round(2))


if __name__ == '__main__': main()
