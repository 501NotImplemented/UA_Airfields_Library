"""Відмінності розвідника Су-24МР від Су-24М (використовує make_su24.py): шви й панелі носа з боковим локатором, вікна камер, вентиляційний горб на гаргроті,
контейнер радіотехнічної розвідки під фюзеляжем, підвісні баки ПТБ-3000 (pixel) і контейнер «Ефір» під правою консоллю (grey).
Розміри зняті з фото українських і білоруського Су-24МР. Осі: x праворуч, y ніс, z вгору."""
import numpy as np

CONE = 8.62                                                                                           # межа радіопрозорого кока
PIXEL = ((100, 109, 116), (140, 148, 153), (174, 179, 181))
BOX = (784, 608, 1392, 288)                                                                           # вільне місце атласу: x, y, ширина, висота
ROW = {'tank': (4, 168), 'pod': (176, 70), 'hump': (250, 34)}                                         # рядки розгортки всередині BOX: зсув, висота


def nose_side(s):
    """бік носа: панель локатора «Штик», люки, стик кока"""
    for a, b in ((CONE, 7.75), (7.75, 7.02), (7.02, 6.35)):
        for z0, z1 in ((1.25, 1.62), (1.62, 2.34), (2.34, 2.8)): s.patch([(a, z0), (b, z0), (b, z1), (a, z1)])
    s.seam((CONE, 1.2), (CONE, 2.75), w=.020, rivets=.06, off=.04); s.seam((7.75, 1.3), (7.75, 1.60), rivets=.07); s.seam((7.75, 2.36), (7.75, 2.72), rivets=.07)
    s.seam((7.02, 1.3), (7.02, 1.60), rivets=.07); s.seam((7.02, 2.36), (7.02, 2.82), rivets=.07)
    s.hatch((7.46, 1.98), 2.02, .72, r=.22, step=.085); s.seam((6.62, 1.63), (6.62, 2.33), rivets=0); s.seam((8.30, 1.63), (8.30, 2.33), rivets=0)
    s.hatch((7.30, 2.50), .62, .20); s.hatch((8.06, 2.44), .34, .16); s.hatch((7.2, 1.46), .56, .20); s.hatch((8.12, 1.50), .40, .16); s.ring((6.72, 2.52), .06); s.ring((8.46, 1.98), .05)
    s.l.rectangle([*s.p((8.20, 1.585)), *s.p((8.46, 1.545))], fill=230)


def nose_plan(s, top):
    s.seam((0, CONE), (.7, CONE), w=.020, rivets=.06, off=.04); s.seam((.28, CONE), (.34, 7.02), rivets=.07); s.seam((0, 7.75), (.7, 7.75), rivets=.07)
    if top: s.hatch((0, 8.1), .34, .5); s.hatch((0, 7.3), .40, .36); return
    for c, w, h in (((0, 8.15), .42, .46), ((0, 7.4), .44, .42), ((.48, 7.3), .2, .4), ((0, 3.22), .62, .62), ((0, 2.38), .56, .56), ((.50, 2.8), .24, .5), ((.74, .55), .40, .74)): s.hatch(c, w, h)
    for c in ((.22, 1.82), (.48, 3.4)): s.ring(c, .06)


def windows(rgb, skin, pos, nor):
    """вікна: панорамна камера й телевізійна система по осі, інфрачервона під правим каналом, перспективна камера в лівому борту"""
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]; dn = skin & (nor[..., 2] < -.55); lt = skin & (nor[..., 0] < -.5)
    for k, u, v, cu, cv, w, h in ((dn, x, y, 0, 3.22, .40, .30), (dn, x, y, 0, 2.38, .30, .26), (dn, x, y, .74, .70, .24, .26), (lt, y, z, 1.15, 1.60, .34, .20)):
        du, dv = np.abs(u - cu), np.abs(v - cv); q = k & (du < w / 2 + .035) & (dv < h / 2 + .035); g = q & (du < w / 2) & (dv < h / 2); rgb[q] = (118, 121, 120)
        sheen = ((u[g] - cu) / w + (v[g] - cv) / h) * .5 + .5; rgb[g] = np.stack([24 + 34 * sheen, 30 + 42 * sheen, 40 + 52 * sheen], 1)
    k = skin & (np.abs(nor[..., 0]) > .5); d = np.hypot(np.clip(np.abs(y - 7.46) - .79, 0, 9), np.clip(np.abs(z - 1.98) - .14, 0, 9)); k &= d < .21; rgb[k] = rgb[k] * .70 + np.array((196, 193, 174)) * .30                 # діелектрична панель локатора
    k = dn & (np.abs(x - .74) < .17) & (np.abs(y - .34) < .14); rgb[k & (np.mod(y, .045) < .015)] = (70, 72, 70)


def strip(im, v):
    """розгортка баків і контейнерів: довжина по x, половина обводу по y (верх угорі)"""
    X, Y, W, H = BOX; rng = np.random.default_rng(24)
    for nm, (o, h) in ROW.items():
        u = (np.arange(W) + .5) / W; t = (np.arange(h) + .5) / h; U, T = np.meshgrid(u, t); c = np.empty((h, W, 3), np.float32); c[:] = {'tank': (172, 175, 174), 'pod': (186, 189, 186), 'hump': (172, 177, 177)}[nm]
        n = np.zeros((h, W)); streak = np.repeat(np.convolve(rng.normal(size=W + 60), np.ones(61) / 7.8, 'valid')[None], h, 0); row = np.convolve(rng.normal(size=h + 8), np.ones(9) / 3, 'valid')[:, None]; n = streak * .5 + row * .6 + rng.normal(size=(h, W)) * .25
        L = np.zeros((h, W)); f = lambda at, w=.0011: np.abs(U - at) < w
        if nm == 'tank':
            for a in (.235, .37, .50, .63, .745): L[f(a)] = 1; k = (np.abs(np.abs(U - a) - .0052) < .0012) & (np.mod(T, .042) < .016); L[k] = .8
            L[(np.abs(T - .5) < .004) & (U > .06) & (U < .95)] = .7; L[((np.hypot((U - .56) * 6.2, (T - .12) * 1.32) - .085)**2 < 1e-4)] = 1; L[((np.hypot((U - .43) * 6.2, (T - .88) * 1.32) - .05)**2 < 8e-5)] = 1
            c[U < .012] = (120, 122, 120); c[(np.abs(U - .69) < .012) & (np.abs(T - .40) < .016)] = (172, 58, 48)
        elif nm == 'pod':
            c[U < .16] = (150, 152, 144); c[U > .90] = (150, 152, 144); c[(np.abs(U - .40) < .13) & (np.abs(T - .52) < .24)] = (164, 166, 158)
            for a in (.16, .27, .53, .66, .78, .90): L[f(a)] = 1; L[(np.abs(np.abs(U - a) - .007) < .0016) & (np.mod(T, .09) < .035)] = .8
            e = np.maximum(np.abs(U - .40) / .13, np.abs(T - .52) / .24); L[np.abs(e - 1) < .03] = .9
        grime = np.clip((T - .62) * 1.2, 0, 1) * .16; c *= np.clip(1 + n * .028 - grime - L * .55, .3, 1.15)[..., None]; im[Y + o:Y + o + h, X:X + W, :3] = c.clip(0, 255); im[Y + o:Y + o + h, X:X + W, 3] = 255


def strip_nml(nm): X, Y, W, H = BOX; nm[Y:Y + H, X:X + W] = (128, 128, 20, 96)


def parts(v, n, N):
    """трикутники додаткових деталей; n: поділ кола"""
    out = []; X, Y, W, H = BOX

    def uv(nm, u, t): o, h = ROW[nm]; return ((X + 3 + u * (W - 6)) / N, 1 - (Y + o + 2 + t * (h - 4)) / N)

    def tri(p, q, r, a, b, c, ua, ub, uc):
        m = np.cross(np.subtract(q, p), np.subtract(r, p))
        if np.linalg.norm(m) < 1e-9: return
        if m @ (np.array(a) + b + c) < 0: q, r, b, c, ub, uc = r, q, c, b, uc, ub
        out.append(tuple((tuple(map(float, s)), tuple(map(float, k)), w) for s, k, w in ((p, a, ua), (q, b, ub), (r, c, uc))))

    def lathe(nm, prof, cx, cz, sx=1, sz=1, inside=False):
        """prof: (y, радіус) від носа до хвоста; нормалі з нахилу профілю"""
        P = np.array(prof, float); d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9; nr, ny = -d[:, 1], d[:, 0]; nr, ny = -ny, nr; nr = np.abs(nr); ny = np.where(np.gradient(P[:, 1]) > 0, np.abs(ny), -np.abs(ny)); ln = (P[0, 0] - P[:, 0]) / (P[0, 0] - P[-1, 0]); R = []
        for (y, r), a, b, u in zip(P, nr, ny, ln):
            ring = []
            for j in range(n + 1):
                t = np.pi * 2 * j / n; s, c = np.sin(t), np.cos(t); m = np.array([a * s / sx, b, a * c / sz]); m /= np.linalg.norm(m) + 1e-9; ring.append(((cx + r * s * sx, y, cz + r * c * sz), m, uv(nm, u, 1 - abs(1 - 2 * j / n))))
            R.append(ring)
        for A, B in zip(R, R[1:]):
            for j in range(n):
                p, q, r, s = A[j], A[j + 1], B[j + 1], B[j]; tri(p[0], q[0], r[0], p[1], q[1], r[1], p[2], q[2], r[2]); tri(p[0], r[0], s[0], p[1], r[1], s[1], p[2], r[2], s[2])

    def quad(p, nm, u, t):
        m = np.cross(np.subtract(p[1], p[0]), np.subtract(p[2], p[0])); m = m / np.linalg.norm(m); w = uv(nm, u, t); w2 = uv(nm, u + .03, t); tri(p[0], p[1], p[2], m, m, m, w, w2, w2); tri(p[0], p[2], p[3], m, m, m, w, w2, w)

    def hull(sec, nm, u, t):
        """опукле тіло з перерізів (списки точок однакової довжини), грані назовні"""
        c = np.mean([q for s in sec for q in s], 0); k = len(sec[0]); F = [[a[i], a[(i + 1) % k], b[(i + 1) % k], b[i]] for a, b in zip(sec, sec[1:]) for i in range(k)]
        for e in (sec[0], sec[-1]): F += [[e[0], e[i], e[i + 1], e[i + 1]] for i in range(1, k - 1)]
        for f in F:
            m = np.cross(np.subtract(f[1], f[0]), np.subtract(f[2], f[0])); m = m if np.linalg.norm(m) > 1e-9 else np.cross(np.subtract(f[2], f[0]), np.subtract(f[3], f[0]))
            if m @ (np.mean(f, 0) - c) < 0: f = f[::-1]
            if np.linalg.norm(np.cross(np.subtract(f[1], f[0]), np.subtract(f[2], f[0]))) < 1e-9: f = f[1:] + f[:1]
            quad(f, nm, u, t)

    def blade(a, b, y0, y1, y2, y3, th, nm, u=.45, t=.3):
        """стулка чи пілон: корінь a (y0..y1), кінець b (y2..y3); точки a, b у площині x-z; профіль ромбом"""
        a, b = np.array(a, float), np.array(b, float); e = (b - a) / np.linalg.norm(b - a); w = np.array([-e[1], e[0]]) * th / 2; s = []
        for c, f, g, k in ((a, y0, y1, 1), (b, y2, y3, .7)):
            q = lambda y, m: (c[0] + w[0] * m * k, y, c[1] + w[1] * m * k); s.append([q(f, 0), q(f + (g - f) * .18, 1), q(f + (g - f) * .78, 1), q(g, 0), q(f + (g - f) * .78, -1), q(f + (g - f) * .18, -1)])
        hull(s, nm, u, t)

    def bar(x0, x1, y0, y1, z0, z1): hull([[(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)] for y in (y0, y1)], 'hump', .5, .5)

    for cy, w, h in ((3.22, .23, .18), (2.38, .18, .16)):                                                # виступні рамки вікон камер
        for a in ((-w, w, cy - h, cy - h + .03), (-w, w, cy + h - .03, cy + h), (-w, -w + .03, cy - h + .03, cy + h - .03), (w - .03, w, cy - h + .03, cy + h - .03)): bar(*a, 1.222, 1.30)
    nose = lambda y, r, L, e=.62, m=9: [(y - L * k / m, r * (1 - (1 - k / m)**2)**e) for k in range(m)]
    tail = lambda y, r, L, r1, m=8: [(y - L * k / m, r1 + (r - r1) * np.cos(np.pi / 2 * (k / m)**1.15)) for k in range(1, m + 1)]
    # контейнер радіотехнічної розвідки по осі, на пілоні
    lathe('pod', [(-.10, .004)] + nose(-.10, .285, .95)[1:] + [(-1.05, .285), (-1.7, .285), (-2.35, .285)] + tail(-2.35, .285, 1.35, .05) + [(-3.71, .0)], 0, .90, .92, 1.0)
    blade((0, 1.34), (0, 1.10), -.62, -2.95, -.75, -2.80, .15, 'pod')
    for k in (-1, 1): blade((k * .20, 1.10), (k * .36, 1.02), -2.95, -3.35, -3.12, -3.36, .014, 'pod')
    # повітрозабірник охолодження на гаргроті: краплина з темним отвором спереду
    top = 3.265; lathe('hump', [(-.92, .125), (-.94, .160), (-1.0, .184), (-1.2, .200), (-1.5, .200), (-1.85, .180), (-2.2, .135), (-2.5, .075), (-2.7, .0)], 0, top, 1.15, .95)
    for j in range(n):                                                                                # отвір: темна заглушка трохи в глибині та внутрішня кромка
        t0, t1 = np.pi * 2 * j / n, np.pi * 2 * (j + 1) / n; q = lambda t, r, y: (r * np.sin(t) * 1.15, y, top + r * np.cos(t) * .95); g = ((N - 36) / N, 1 - 96 / N); f = (0, 1, 0)
        tri((0, -1.04, top), q(t0, .128, -1.04), q(t1, .128, -1.04), f, f, f, g, g, g); m0, m1 = [np.array((-np.sin(t), 0, -np.cos(t))) for t in (t0, t1)]
        tri(q(t0, .125, -.92), q(t1, .125, -.92), q(t1, .128, -1.04), m0, m1, m1, g, g, g); tri(q(t0, .125, -.92), q(t1, .128, -1.04), q(t0, .128, -1.04), m0, m1, m0, g, g, g)
    if v == 'pixel':                                                                                  # баки ПТБ-3000 під нерухомими частинами крила
        for k in (-1, 1):
            cx, cz = k * 2.02, 1.775; lathe('tank', [(1.02, .004)] + nose(1.02, .42, 1.75, .60, 12)[1:] + [(-.73, .42), (-1.9, .42), (-2.95, .42)] + tail(-2.95, .42, 2.2, .07, 10) + [(-5.17, .0)], cx, cz)
            for s in (-1, 1): blade((cx + s * .12, cz - .10), (cx + s * .50, cz - .40), -4.05, -5.02, -4.50, -5.02, .022, 'tank')
            for y in (-.80, -2.45):
                for s in (-1, 1): blade((cx + s * .045, 2.26), (cx + s * .20, 2.125), y + .05, y - .05, y + .04, y - .04, .03, 'tank')
    else:                                                                                             # «Ефір» під правою консоллю
        cx, y0, zb = EFIR; cz = zb - .205; lathe('pod', [(y0, .004)] + nose(y0, .20, .72)[1:] + [(y0 - .72, .20), (y0 - 1.4, .20)] + tail(y0 - 1.4, .20, 1.05, .035) + [(y0 - 2.46, .0)], cx, cz)
        for s in (-1, 1): blade((cx + s * .12, cz + .04), (cx + s * .34, cz + .12), y0 - 1.95, y0 - 2.35, y0 - 2.1, y0 - 2.36, .012, 'pod')
        blade((cx + .0, cz - .17), (cx, cz - .27), y0 - .55, y0 - .95, y0 - .62, y0 - .92, .07, 'pod')
    return out


EFIR = (4.30, -2.35, 2.23)
