"""Мобільний стартовий командний пункт СКП-11: кунг на шасі ЗІЛ-130 зі скляною башточкою над кабіною, щоглами й сигнальними ліхтарями.

Джерела: СКП-11 у кузові КУНГ-1ЯР на ЗИЛ-130Е-80 (https://ru.wikipedia.org/wiki/Стартовый_командный_пункт); довжина 7.80 м,
ширина 2.436 м, висота 3.34 м, з висунутою вежею 3.90 м (чехословацький статут 1985, https://www.armedconflicts.com/topic/view/63672);
ЗІЛ-130: ширина 2.5 м, база 3.8 м, колія 1.8 / 1.79 м, кліренс 0.275 м (https://ru.wikipedia.org/wiki/ЗИЛ-130).
Вигляд за фото Wikimedia Commons: SKP-Borki-2008.JPG (біла кабіна, кунг у червоно-білу клітинку 8 x 3, башточка над кабіною, щогли),
Стартовый_командный_пункт_СКП-11_на_аэродроме_Волосово_01.jpg (зелена кабіна й торці, вертикальні червоно-білі смуги, три сигнальні ліхтарі
на задній стінці, драбина до задніх дверей, дві щогли з антенами й флюгером).
Припущення: шини 9.00-20 (діаметр 0.97 м), обриси кабіни, капота й крил ЗІЛ-130 - з фото без креслень; кунг від 0.05 до 4.75 м
від заднього краю, низ 1.2 м; башточка 1.5 x 0.85 м; щогли 9 і 7.5 м; без номерних знаків і написів.
Дві розмальовки: skp11_checker (Борки) і skp11_stripes (Волосово). Осі: x праворуч, y уперед (кабіна на північ при курсі 0), z вгору.
Запуск: python make_skp11.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw

from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

W, H = 2048, 1024
PPM = 200                                                                                   # px/м на кунгу
KY0, KY1, KZ0, KZ1, KW = .05, 4.75, 1.20, 3.05, 2.436 / 2                                   # кунг
REG = {'kside': (0, 0, 1000, 400), 'krear': (1000, 0, 500, 400), 'kfront': (1500, 0, 500, 400),
       'roof': (0, 400, 256, 512), 'cab': (256, 528, 512, 496), 'grille': (512, 400, 256, 128),
       'tread': (768, 400, 512, 64), 'tside': (768, 464, 512, 64), 'turret': (1280, 400, 256, 128),
       'rimtex': (768, 528, 128, 128), 'lamp': (896, 528, 128, 128), 'lamp_a': (1024, 528, 64, 64), 'dash': (1088, 528, 256, 64), 'cabtop': (768, 656, 256, 256), 'cabfront': (1024, 656, 256, 256)}
SW = ['glass', 'dark', 'black', 'chrome', 'chassis', 'red', 'amber', 'green', 'white', 'steel', 'rim', 'interior', 'lens_w', 'mast', 'rubber', 'tank', 'cabglass', 'seat', 'kframe', 'curtain', 'chimney', 'wood']
for i, n in enumerate(SW): REG[n] = (1536 + (i % 8) * 64, 400 + (i // 8) * 64, 64, 64)
WR, WB, AXF, AXR, TF, TR = .485, .26, 6.55, 2.75, 1.8 / 2, 1.79 / 2                         # колеса, осі, колія


def uv(name, u, v):
    x, y, w, h = REG[name]; u, v = min(max(u, 0), 1), min(max(v, 0), 1)
    return (x + 1.5 + u * (w - 3)) / W, 1 - (y + h - 1.5 - v * (h - 3)) / H


# ---------------------------------------------------------------- геометрія з гладкими нормалями
def tidy(m):
    """прибирає вироджені трикутники й замінює нульові нормалі нормаллю грані (інакше чорні плями, а Blender падає)"""
    out = []
    for t in m.tris:
        a, b, c = (np.asarray(v[0], float) for v in t); n = np.cross(b - a, c - a); s = np.linalg.norm(n)
        ra, rb, rc_ = (np.round(v, 4) for v in (a, b, c))                                       # у файлі координати округлено до 0.1 мм
        if s < 2e-9 or np.linalg.norm(np.cross(rb - ra, rc_ - ra)) < 1e-9: continue
        out.append(tuple((p, q if np.linalg.norm(q) > .5 else n / s * (1 if sum(np.dot(n, w[1]) for w in t) >= 0 else -1), u) for p, q, u in t))
    m.tris = out; return m


def add_tri(m, P, N, U):
    a, b, c = (np.asarray(p, float) for p in P)
    if np.linalg.norm(np.cross(b - a, c - a)) < 1e-7: return                                   # вироджений
    n = sum(np.asarray(q, float) for q in N)
    if np.dot(np.cross(b - a, c - a), n) < 0: P, N, U = P[::-1], N[::-1], U[::-1]
    m.tris.append(tuple((np.asarray(p, float), np.asarray(q, float) / (np.linalg.norm(q) + 1e-12), u) for p, q, u in zip(P, N, U)))


def grid(m, G, uvf, centre=None, close_j=False, flip=False, nfix=None, skip=None):
    """G[i][j] точки сітки; нормалі з різниць; uvf(p, n_грані) -> (u, v) для трикутника (проєкція за гранню)"""
    G = np.asarray(G, float); I, J = G.shape[:2]; N = np.zeros_like(G)
    for i in range(I):
        for j in range(J):
            di = G[min(i + 1, I - 1), j] - G[max(i - 1, 0), j]
            jn, jp = ((j + 1) % J, (j - 1) % J) if close_j else (min(j + 1, J - 1), max(j - 1, 0))
            dj = G[i, jn] - G[i, jp]; n = np.cross(di, dj)
            if centre is not None and np.dot(n, G[i, j] - centre) < 0: n = -n
            if flip: n = -n
            if nfix: n = nfix(G[i, j], n)
            N[i, j] = n / (np.linalg.norm(n) + 1e-12)
    for i in range(I - 1):
        for j in range(J if close_j else J - 1):
            if skip and skip(i, j): continue                                                # отвір (вікно)
            j2 = (j + 1) % J
            for t in ((i, j), (i + 1, j), (i + 1, j2)), ((i, j), (i + 1, j2), (i, j2)):
                P = [G[a, b] for a, b in t]; Nn = [N[a, b] for a, b in t]
                fn = sum(Nn); P_c = sum(P) / 3
                add_tri(m, P, Nn, [uvf(p, fn, P_c) for p in P])


def cap(m, pts, nrm, uvf):
    """пласка опукла грань (вентилятор із центру)"""
    c = sum(np.asarray(p, float) for p in pts) / len(pts); nrm = np.asarray(nrm, float)
    for k in range(len(pts)):
        P = [c, pts[k], pts[(k + 1) % len(pts)]]; add_tri(m, P, [nrm] * 3, [uvf(np.asarray(p, float), nrm, c) for p in P])


def offset(poly, d):
    """зсув опуклого багатокутника (a, z) всередину на d"""
    P = np.asarray(poly, float); n = len(P); out = []
    sgn = 1 if sum(P[k, 0] * P[(k + 1) % n, 1] - P[(k + 1) % n, 0] * P[k, 1] for k in range(n)) > 0 else -1
    for k in range(n):
        a, b, c = P[k - 1], P[k], P[(k + 1) % n]
        e1, e2 = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b)
        n1, n2 = sgn * np.array([-e1[1], e1[0]]), sgn * np.array([-e2[1], e2[0]])
        bis = n1 + n2; bis /= np.linalg.norm(bis) + 1e-12
        out.append(b + bis * d / max(np.dot(bis, n1), .3))
    return out


def rounded(poly, r, k=3):
    """заокруглює кути багатокутника (a, z) дугами радіуса r"""
    P = np.asarray(poly, float); n = len(P); out = []
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        e1, e2 = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        rr = min(r, np.linalg.norm(a - b) * .45, np.linalg.norm(c - b) * .45)
        p1, p2 = b + e1 * rr, b + e2 * rr
        for t in np.linspace(0, 1, k + 1):                                                   # квадратична Безьє через кут
            out.append((1 - t) ** 2 * p1 + 2 * (1 - t) * t * b + t ** 2 * p2)
    return out


def rext(m, prof, e0, e1, r, uvf, axis='x', nr=3, caps=True, skip=None):
    """профіль (a, z) витягнутий уздовж осі від e0 до e1 з заокругленням ребер радіуса r; axis 'x': a=y; 'y': a=x"""
    prof = [np.asarray(p, float) for p in prof]
    secs = []
    phis = [math.pi / 2 * (1 - k / nr) for k in range(nr + 1)] if nr else [0]
    for side, s in ((e0, 1), (e1, -1)):
        lst = [(side + s * (r - r * math.sin(ph)), r - r * math.cos(ph)) for ph in phis] if r > 0 else [(side, 0)]
        secs += lst if s == 1 else lst[::-1]
    def P3(e, a, z): return (e, a, z) if axis == 'x' else (a, e, z)
    G = [[P3(e, *q) for q in (offset(prof, d) if d > 1e-6 else prof)] for e, d in secs]
    allp = np.asarray([p for row in G for p in row]); ctr = (allp.max(0) + allp.min(0)) / 2
    grid(m, G, uvf, centre=ctr, close_j=True, skip=skip)
    if caps:
        for row, s in ((G[0], -1), (G[-1], 1)):
            nrm = (s, 0, 0) if axis == 'x' else (0, s, 0)
            cap(m, [np.asarray(p) for p in row], nrm, uvf)
    return G


def sweep(m, path, sec, uvf, closed=False, up=(0, 0, 1), caps=False):
    """переріз sec [(n, b)] уздовж ламаної path; n - вбік (перпендикулярно up), b - уздовж up"""
    path = [np.asarray(p, float) for p in path]; G = []
    for k, p in enumerate(path):
        t = path[min(k + 1, len(path) - 1)] - path[max(k - 1, 0)]; t /= np.linalg.norm(t)
        nn = np.cross(t, up); nn = nn / (np.linalg.norm(nn) + 1e-12) if np.linalg.norm(nn) > 1e-6 else np.array([1., 0, 0])
        bb = np.cross(nn, t)
        G.append([p + nn * a + bb * b for a, b in sec])
    ctrs = [sum(row) / len(row) for row in G]
    grid(m, G, uvf, close_j=closed, nfix=None, centre=None)
    # нормалі назовні від осі шляху
    k0 = len(m.tris) - (len(G) - 1) * (len(sec) if closed else len(sec) - 1) * 2
    if caps and closed:
        for row, k in ((G[0], 0), (G[-1], -1)):
            t = path[1] - path[0] if k == 0 else path[-1] - path[-2]; t /= np.linalg.norm(t)
            cap(m, row, -t if k == 0 else t, uvf)
    return k0


def revolve(m, prof, c, axis, uvf, seg=24, caps=True, face=None):
    """профіль [(r, a)] обертається навколо осі axis (одинична) через точку c; face: 'in' - грані дивляться до осі,
    'out' - від осі (тонкі профілі зі змінним радіусом), 1 або -1 - уздовж осі чи проти (обов'язково для плаского диска, бо інакше знак нормалі вирішує похибка округлення)"""
    assert face is not None or max(a for r, a in prof) - min(a for r, a in prof) > 1e-9, 'плаский диск: вкажи face'
    axis = np.asarray(axis, float); c = np.asarray(c, float)
    ref = np.array([0, 0, 1.]) if abs(axis[2]) < .9 else np.array([1., 0, 0])
    e1 = np.cross(axis, ref); e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1)
    G = [[c + axis * a + (e1 * math.cos(2 * math.pi * k / seg) + e2 * math.sin(2 * math.pi * k / seg)) * r for k in range(seg)] for r, a in prof]
    rm, am = np.mean([r for r, a in prof]), np.mean([a for r, a in prof])                 # центр профілю: нормаль назовні від нього
    if max(r for r, a in prof) - min(r for r, a in prof) < 1e-9: rm, am = 0, 0; tube_ = True    # труба: просто назовні від осі
    else: tube_ = False
    def nfix(p, n):
        d = p - c; ax = np.dot(d, axis); radial = d - axis * ax; rl = np.linalg.norm(radial)
        if face == 'out': return n if np.dot(n, radial / (rl + 1e-9) + axis * .05 * np.sign(ax - am)) >= 0 else -n
        o = -radial if face == 'in' else axis * face if face else radial if tube_ else (radial / rl * (rl - rm) if rl > 1e-6 else 0) + axis * (ax - am)
        return n if np.dot(n, o) >= 0 else -n
    grid(m, G, uvf, close_j=True, nfix=nfix)


LOW = False                                                                                 # далекий LOD: бруски без фасок, труби на 4 грані


def tube(m, a, b, r, uvn, seg=8, caps=True):
    if LOW: seg = min(seg, 4)
    a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b - a); ax = (b - a) / L
    revolve(m, [(r, 0), (r, L)], a, ax, lambda p, n, c: uv(uvn, .5, .5), seg)
    if caps:
        ref = np.array([0, 0, 1.]) if abs(ax[2]) < .9 else np.array([1., 0, 0]); e1 = np.cross(ax, ref); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
        for p, s in ((a, -1), (b, 1)):
            cap(m, [p + (e1 * math.cos(2 * math.pi * k / seg) + e2 * math.sin(2 * math.pi * k / seg)) * r for k in range(seg)], ax * s, lambda q, n, c: uv(uvn, .5, .5))


def boxr(m, x0, x1, y0, y1, z0, z1, uvn, r=.01):
    """невеликий брусок з фаскою"""
    x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1)); z0, z1 = sorted((z0, z1))
    if LOW:
        f = lambda p, n, c: uv(uvn, .5, .5); P = lambda i, j, k: np.array([(x0, x1)[i], (y0, y1)[j], (z0, z1)[k]])
        for q, n in (((P(0,0,0), P(1,0,0), P(1,0,1), P(0,0,1)), (0, -1, 0)), ((P(1,1,0), P(0,1,0), P(0,1,1), P(1,1,1)), (0, 1, 0)),
                     ((P(0,1,0), P(0,0,0), P(0,0,1), P(0,1,1)), (-1, 0, 0)), ((P(1,0,0), P(1,1,0), P(1,1,1), P(1,0,1)), (1, 0, 0)),
                     ((P(0,0,1), P(1,0,1), P(1,1,1), P(0,1,1)), (0, 0, 1)), ((P(0,1,0), P(1,1,0), P(1,0,0), P(0,0,0)), (0, 0, -1))):
            cap(m, list(q), n, f)
        return
    rext(m, rounded([(y0, z0), (y1, z0), (y1, z1), (y0, z1)], r, 1), x0, x1, r, lambda p, n, c: uv(uvn, .5, .5), 'x', 1)


# ---------------------------------------------------------------- проєкції UV
def flat(name):
    return lambda p, n, c: uv(name, .5, .5)


def cab_uv(p, n, c):
    a = np.abs(n)
    if a[2] > max(a[0], a[1]): return uv('cabtop', (p[0] + 1.6) / 3.2, (p[1] - 4.7) / 3.2)
    if a[0] > a[1]: return uv('cab', (p[1] - 4.7) / 3.2, p[2] / 3.2)
    return uv('cabfront', (p[0] + 1.6) / 3.2, p[2] / 3.2)


def kung_uv(p, n, c):
    a = np.abs(n)
    if a[2] > max(a[0], a[1]) and n[2] > 0: return uv('roof', (p[0] + 1.28) / 2.56, (p[1] + .07) / 5.12)
    if a[2] > max(a[0], a[1]): return uv('chassis', .5, .5)                                 # дно
    if a[1] > a[0]:
        if n[1] < 0: return uv('krear', (p[0] + 1.25) / 2.5, (p[2] - 1.1) / 2.0)
        return uv('kfront', (1.25 - p[0]) / 2.5, (p[2] - 1.1) / 2.0)
    u = p[1] / 5.0 if n[0] < 0 else 1 - p[1] / 5.0
    return uv('kside', u, (p[2] - 1.1) / 2.0)


# ---------------------------------------------------------------- частини
def wheel(m, x, y, dual, seg):
    """колесо 9.00-20: шина з боковинами й протектором, диск зі ступицею; dual - здвоєне ззаду"""
    s = 1 if x > 0 else -1
    tyres = [x] if not dual else [x - s * .133, x + s * .133]                                   # здвоєні впритул, щілина 6 мм
    for xc in tyres:
        hw = WB / 2; R = WR; ri = .26
        prof = [(ri, -hw * .82), (ri + .06, -hw * .98), (R - .06, -hw), (R - .015, -hw * .82), (R, -hw * .55), (R, hw * .55), (R - .015, hw * .82), (R - .06, hw), (ri + .06, hw * .98), (ri, hw * .82)]
        def tuv(p, n, c, xc=xc):
            d = p - np.array([xc, y, WR]); d[0] = p[0] - xc; ang = (math.atan2(d[2], d[1]) / (2 * math.pi)) % 1
            rr = math.hypot(d[1], d[2]); dc = c - np.array([xc, y, WR]); ac = (math.atan2(dc[2], dc[1]) / (2 * math.pi)) % 1 * 4
            ap = ang * 4; ap += round((ac - ap) / 4) * 4 if abs(ac - ap) > 2 else 0          # без розриву UV на шві
            u = ap - math.floor(ac)
            if rr > WR - .02 and abs(d[0]) < hw * .7: return uv('tread', u, (d[0] + hw) / (2 * hw))
            return uv('tside', u, (rr - ri) / (WR - ri))
        revolve(m, prof, (xc, y, WR), (1, 0, 0), tuv, seg + seg // 3, caps=False)
        revolve(m, [(ri + .004, -hw * .9), (ri + .004, hw * .9)], (xc, y, WR), (1, 0, 0), flat('rim'), seg, caps=False, face='in')   # обід диска закриває посадку шини
        revolve(m, [(.0, -s * hw * .7), (ri + .01, -s * hw * .7)], (xc, y, WR), (1, 0, 0), flat('rim'), seg, caps=False, face=-s)  # внутрішній бік колеса закритий
    xo = tyres[-1] if s > 0 else tyres[-1]; xo = max(tyres) if s > 0 else min(tyres)      # зовнішній диск
    rim = [(.0, s * .02), (.12, s * .02), (.16, s * .07), (.255, s * .095), (.31, s * .135), (.31, -s * .06), (.0, -s * .06)]   # замкнений профіль диска, закраїна заходить під боковину шини
    rim = [(r, a) for r, a in rim]
    revolve(m, rim, (xo + s * (WB / 2 - .14), y, WR), (1, 0, 0), lambda p, n, c: uv('rimtex', (p[1] - y) / .56 + .5, (p[2] - WR) / .56 + .5), seg + seg // 3, caps=False)
    for k in range(6 if seg > 12 else 0):                                                   # гайки
        ang = 2 * math.pi * k / 6; yy, zz = y + .085 * math.cos(ang), WR + .085 * math.sin(ang)
        tube(m, (xo + s * (WB / 2 - .125), yy, zz), (xo + s * (WB / 2 - .10), yy, zz), .016, 'steel', 6)
    if dual:
        revolve(m, [(.27, 0), (.27, .3)], (min(tyres) + .0, y, WR), (1, 0, 0), flat('rim'), 10, caps=False) if False else None


# ---------------------------------------------------------------- ЗІЛ-130 за кресленням getoutlines.com/blueprints/22130
# вид збоку 646 px/м (база 3.8 м = 2456 px), вид спереду 394 px/м (дах 2.25 м і фари 1.23 м); Y - метри від передньої осі вперед
def hood_top(Y): return float(np.interp(-Y, [-.86, -.80, -.73, -.36, .20, .40], [1.42, 1.46, 1.50, 1.62, 1.68, 1.70]))
def fender_top(Y): return float(np.interp(-Y, [-.86, -.80, .20, .45, .62, .70], [1.40, 1.44, 1.45, 1.25, 1.0, .82]))
def fender_bot(Y):
    arch = WR + math.sqrt(max(.74 ** 2 - Y * Y, 0)) if abs(Y) < .74 else 0                  # арка 0.74 м від осі колеса
    return min(max(.77 if Y > 0 else .60, arch), fender_top(Y) - .06)
ZBR = (1.70, 1.95, 2.11, 2.22)
def cab_w(z): return float(np.interp(z, [.5, 1.70, 1.95, 2.11, 2.22, 2.30], [1.03, 1.03, .95, .86, .74, .66]))   # завал боковин кабіни


def shell_section(Y, hood=True):
    """переріз капота й крил (правий бік, x >= 0) від осі назовні; без капота - лише крило"""
    ht, ft, fb = hood_top(Y), fender_top(Y), fender_bot(Y)
    fen = [(.66, ft + .02), (.80, ft + .045), (.92, ft + .035), (.99, ft - .01), (1.025, ft - .08), (1.035, ft - .18), (1.035, fb)]
    if not hood: return [(.64, ft - .02)] + fen
    hs = max(ft + .05, ht - .13)
    s1 = min(ht - .04, max(ht - .07, ft + .07)); s2 = min(s1 - .01, max(ht - .11, ft + .06)); s3 = max(min(s2 - .01, hs), ft + .035)   # плече капота спадає до крила без провалу
    return [(0, ht), (.30, ht - .012), (.50, ht - .035), (.58, s1), (.61, s2), (.615, s3), (.63, ft + .03)] + fen


def shell(m, Ys, hood, uvf, liner=True):
    rows = []
    for Y in Ys:
        half = shell_section(Y, hood); y = AXF + Y
        pts = [(-x, z) for x, z in reversed(half) if x > 0] + half if hood else half
        rows.append([np.array([x, y, z]) for x, z in pts])
    if not hood: rows = rows + [[np.array([-p[0], p[1], p[2]]) for p in row] for row in rows]
    def nfix(p, n):
        o = p - np.array([0, p[1], .95]); return n if np.dot(n, o) >= 0 else -n
    if hood: grid(m, rows, uvf, nfix=nfix)
    else:
        k = len(Ys); grid(m, rows[:k], uvf, nfix=nfix); grid(m, [r[::-1] for r in rows[k:]], uvf, nfix=nfix)
    if liner:                                                                               # зворот крил і капота темний
        inner = [[p + (np.array([0, p[1], .95]) - p) / (np.linalg.norm(np.array([0, p[1], .95]) - p) + 1e-9) * .015 for p in row] for row in rows]
        def nin(p, n):
            o = p - np.array([0, p[1], .95]); return n if np.dot(n, o) <= 0 else -n
        if hood: grid(m, inner, flat('black'), nfix=nin)
        else: k = len(Ys); grid(m, inner[:k], flat('black'), nfix=nin); grid(m, [r[::-1] for r in inner[k:]], flat('black'), nfix=nin)


def span(P, z):
    """перетин горизонталі z з опуклим обрисом (y, z): (y_min, y_max) або None"""
    ys = []
    for k in range(len(P)):
        a, b = P[k], P[(k + 1) % len(P)]
        if (a[1] - z) * (b[1] - z) <= 0 and abs(b[1] - a[1]) > 1e-9: ys.append(a[0] + (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]))
        elif abs(a[1] - z) < 1e-9: ys.append(a[0])
    return (min(ys), max(ys)) if ys else None


def side_grid(m, poly, sx, dx, uvf, hi, hole=None, inward=False):
    """плаский по y-z опуклий обрис (y, z) на боковині кабіни x = sx * (cab_w(z) + dx): рядки на всіх вершинах і зламах cab_w;
    hole - опуклий отвір із горизонтальними верхом і низом (вікно дверей); inward - нормалі всередину (облицювання салону)"""
    P = np.asarray(poly, float); Hh = np.asarray(hole, float) if hole is not None else None
    extra = [] if Hh is None else [float(z) for z in Hh[:, 1]]
    zs = sorted(set([float(z) for z in P[:, 1]] + extra + [z for z in ZBR if P[:, 1].min() < z < P[:, 1].max()]))
    hz0, hz1 = (Hh[:, 1].min(), Hh[:, 1].max()) if Hh is not None else (9, 9)
    nc = 8 if hi else 3
    def row(z, a, b): xx = sx * (cab_w(z) + dx); return [np.array([xx, y, z]) for y in np.linspace(a, b, nc)]
    below, above, rear, front = [], [], [], []
    for z in zs:
        s = span(P, z)
        if s is None: continue
        if z <= hz0 + 1e-9: below.append(row(z, *s))
        if z >= hz1 - 1e-9: above.append(row(z, *s))
        if hz0 - 1e-9 <= z <= hz1 + 1e-9:
            h = span(Hh, z); rear.append(row(z, s[0], h[0])); front.append(row(z, h[1], s[1]))
    nf = (lambda p, nn: nn if nn[0] * sx < 0 else -nn) if inward else (lambda p, nn: nn if nn[0] * sx > 0 else -nn)
    for G in (below, above, rear, front):
        if len(G) > 1: grid(m, G, uvf, nfix=nf)


def flipped(src):
    out = Mesh()
    for t in src.tris: out.tris.append(tuple((p, -n, u) for p, n, u in (t[0], t[2], t[1])))
    return out


CAB = [(-.42, .80), (-.42, 1.62), (-.39, 1.70), (-.575, 2.12), (-.70, 2.25), (-1.10, 2.28), (-1.48, 2.25), (-1.59, 2.13), (-1.59, .80)]   # бічний профіль кабіни (Y, z)


def cab(m, seg, colour):
    """кабіна й передок ЗІЛ-130 за кресленням: капот із плечима крил, арки, передня панель з фарами в крилах, решітка, бампер"""
    hi = seg > 12; nr = 3 if hi else 1
    Ys = list(np.linspace(.86, -.40, 16 if hi else 7))
    shell(m, Ys, True, cab_uv, hi); shell(m, list(np.linspace(-.40, -.70, 5 if hi else 2)), False, cab_uv, hi)
    # передня панель (цільна з крилами) і дно моторного відсіку
    half = [(x, z) for x, z in shell_section(.86) if z >= .84] + [(1.035, .84)]
    face = [(-x, z) for x, z in reversed(half) if x > 0] + half                         # обрис торця капота й крил, щоб панель не виступала
    cap(m, [np.array([x, AXF + .862, z]) for x, z in face], (0, 1, 0), cab_uv)
    cap(m, [np.array([x, AXF + y, .84]) for x, y in ((-1.0, .86), (1.0, .86), (1.0, -.40), (-1.0, -.40))], (0, 0, -1), flat('black'))
    yf = AXF + .865
    for sx in (-1, 1):                                                                      # фари в крилах і габарити під ними
        xc = sx * .845
        sg = 24 if hi else 8; xg = sx * .87
        revolve(m, [(.155, -.004), (.152, .025), (.14, .04)], (xc, yf, 1.23), (0, 1, 0), cab_uv, sg, caps=False)            # фарбований стакан фари в крилі
        revolve(m, [(.14, .04), (.137, .05), (.128, .058), (.112, .057), (.106, .05)], (xc, yf, 1.23), (0, 1, 0), flat('chrome'), sg, caps=False)   # хромований обід
        luv = lambda p, n, c_, xc=xc: uv('lamp', (p[0] - xc) / .212 + .5, (p[2] - 1.23) / .212 + .5)
        revolve(m, [(.106, .05), (.09, .058), (.06, .064), (.0, .067)], (xc, yf, 1.23), (0, 1, 0), luv, sg, caps=False)     # скло з розсіювачем
        revolve(m, [(.05, -.004), (.05, .02), (.045, .028)], (xg, yf, 1.0), (0, 1, 0), flat('chrome'), 12 if hi else 6, caps=False)   # габарит-поворот
        revolve(m, [(.045, .028), (.03, .034), (.0, .037)], (xg, yf, 1.0), (0, 1, 0), lambda p, n, c_, xg=sx * .87: uv('lamp_a', (p[0] - xg) / .09 + .5, (p[2] - 1.0) / .09 + .5), 12 if hi else 6, caps=False)
    # решітка: верхня щілина, основна смуга з ламелями, два нижні повітрозабірники
    boxr(m, -.51, .51, yf, yf + .02, 1.30, 1.35, 'black', .02); boxr(m, -.53, .53, yf, yf + .012, 1.295, 1.302, 'chrome', .003); boxr(m, -.53, .53, yf, yf + .012, 1.348, 1.355, 'chrome', .003)
    boxr(m, -.60, .60, yf, yf + .015, 1.17, 1.27, 'black', .03)
    for z in ((1.175, 1.19, 1.205, 1.22, 1.235, 1.25, 1.265) if hi else (1.20, 1.24)): boxr(m, -.60, .60, yf + .015, yf + .03, z - .004, z + .004, 'chrome', .002)
    for sx in (-1, 1):
        x0, x1 = sorted((sx * .06, sx * .80))
        boxr(m, x0, x1, yf, yf + .02, 1.03, 1.11, 'black', .035); boxr(m, x0 - .01, x1 + .01, yf, yf + .01, 1.025, 1.035, 'chrome', .004); boxr(m, x0 - .01, x1 + .01, yf, yf + .01, 1.105, 1.115, 'chrome', .004)
    # жалюзі на боковинах капота
    for sx in (-1, 1):
        for k in range(6 if hi else 0):
            z = 1.465 + k * .017; x0, x1 = sorted((sx * .612, sx * .628)); boxr(m, x0, x1, AXF - .14, AXF + .14, z, z + .007, 'dark', .002)
    # кабіна: бічний профіль, витягнутий поперек, із завалом боковин угорі; отвори під лобове й бічні скла, зсередини облицювання
    prof0 = rounded([(AXF + y, z) for y, z in CAB], .07, 2)
    prof, ws = [], []                                                                       # вставляємо вершини на зламах cab_w, щоб оболонка й боковини збігались
    for k in range(len(prof0)):
        a, b = np.asarray(prof0[k], float), np.asarray(prof0[(k + 1) % len(prof0)], float)
        if k == 8: ws.append(len(prof))                                                     # відрізок 8-9 початкового профілю - лобове скло
        prof.append(a)
        for zb in (sorted(ZBR) if b[1] > a[1] else sorted(ZBR, reverse=True)):
            if min(a[1], b[1]) + 1e-6 < zb < max(a[1], b[1]) - 1e-6 and abs(b[1] - a[1]) > .05:
                if k == 8: ws.append(len(prof))
                prof.append(a + (b - a) * (zb - a[1]) / (b[1] - a[1]))
    S = lambda p: np.array([p[0] * cab_w(p[2]) / 1.03, p[1], p[2]])
    hole = lambda i, j: i == nr and j in ws
    for uvf, inward in ((cab_uv, False), (flat('interior'), True)):
        cm = Mesh(); G = rext(cm, prof, -1.03, 1.03, .06, uvf, 'x', nr, caps=False, skip=hole)
        cm = flipped(cm) if inward else cm
        CC = np.array([0, AXF - 1.0, 1.55])                                                  # облицювання салону на 1.5 см усередину, щоб не боролося з оболонкою
        Sin = (lambda p: S(p) + (CC - S(p)) / np.linalg.norm(CC - S(p)) * .015) if inward else S
        for t_ in cm.tris: m.tris.append(tuple((Sin(p), nn, u) for p, nn, u in t_))
    ring = offset(prof, .06)                                                                # боковини: рядки сітки на вершинах обрису й зламах завалу
    win = [(AXF + y, z) for y, z in ((-.64, 1.68), (-1.40, 1.68), (-1.40, 2.04), (-.80, 2.04), (-.62, 1.86))]
    for sx in (-1, 1):
        side_grid(m, ring, sx, 0, cab_uv, hi, hole=win); side_grid(m, ring, sx, -.015, flat('interior'), hi, hole=win, inward=True)
    # лобове скло (дві половини, стояк посередині) трохи втоплене в отвір
    js = ws + [ws[-1] + 1]
    c = [S(np.asarray(G[nr][ws[0]], float)), S(np.asarray(G[nr + 1][ws[0]], float)), S(np.asarray(G[nr][js[-1]], float)), S(np.asarray(G[nr + 1][js[-1]], float))]
    nrm = np.cross(c[1] - c[0], c[2] - c[0]); nrm /= np.linalg.norm(nrm); nrm = nrm if nrm[1] > 0 else -nrm
    Gg = []
    for j in js:
        a_, b_ = S(np.asarray(G[nr][j], float)), S(np.asarray(G[nr + 1][j], float))
        Gg.append([a_ + (b_ - a_) * s - nrm * .012 for s in np.linspace(0, 1, 9 if hi else 3)])
    grid(m.glass, Gg, flat('glass'), nfix=lambda p, n: n if n[1] > 0 else -n)
    tube(m, (c[0] + c[1]) / 2 - nrm * .005, (c[2] + c[3]) / 2 - nrm * .005, .016, 'black', 6)
    for a_, b_ in ((c[0], c[1]), (c[2], c[3]), (c[0], c[2]), (c[1], c[3])): tube(m, a_ - nrm * .006, b_ - nrm * .006, .011, 'black', 4, caps=False)   # гумовий ущільнювач
    for sx in (-1, 1):
        side_grid(m.glass, win, sx, -.012, flat('glass'), hi)
        for k in range(len(win)):                                                           # ущільнювач по краю отвору
            (y0, z0), (y1, z1) = win[k], win[(k + 1) % len(win)]
            tube(m, (sx * (cab_w(z0) - .004), y0, z0), (sx * (cab_w(z1) - .004), y1, z1), .01, 'black', 4, caps=False)
    # салон: щиток приладів, кермо з колонкою, сидіння водія й пасажирів, важіль КПП
    yd = AXF - .60
    boxr(m, -.95, .95, yd - .22, yd, 1.36, 1.56, 'interior', .03)
    rext(m, [(yd - .225, 1.38), (yd - .225, 1.54), (yd - .23, 1.54), (yd - .23, 1.38)], -.90, .10, 0, lambda p, n, c_: uv('dash', (p[0] + .90) / 1.0, (p[2] - 1.38) / .16), 'x', 0)
    wc = np.array([-.48, AXF - .98, 1.50]); ax = np.array([0, .45, -.89]); ax /= np.linalg.norm(ax)   # кермо нахилене до водія, колонка вперед-униз
    revolve(m, [(.19, -.012), (.21, 0), (.19, .012), (.17, 0)], wc, ax, flat('black'), 16 if hi else 6, caps=False)   # обід керма
    for k in range(3 if hi else 0):
        a_ = 2 * math.pi * (k / 3 + .25); e1 = np.cross(ax, (1, 0, 0)); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
        tube(m, wc, wc + (e1 * math.cos(a_) + e2 * math.sin(a_)) * .18, .01, 'black', 4)
    tube(m, wc, wc + ax * .45, .025, 'black', 6)
    for xs, w_ in ((-.48, .26), (.38, .40)):                                                # сидіння водія й подвійне пасажирське
        boxr(m, xs - w_, xs + w_, AXF - 1.45, AXF - 1.05, .95, 1.10, 'seat', .04)
        boxr(m, xs - w_, xs + w_, AXF - 1.52, AXF - 1.42, 1.10, 1.70, 'seat', .04)
    tube(m, (.02, AXF - .95, .85), (-.02, AXF - 1.05, 1.32), .012, 'black', 4); revolve(m, [(0, -.03), (.03, 0), (0, .03)], (-.02, AXF - 1.05, 1.34), (0, 0, 1), flat('black'), 8, caps=False)
    for sx in (-1, 1):
        for y0, z0, z1 in ((-.62, .82, 1.70), (-1.44, .82, 2.05)):                         # шви дверей
            boxr(m, sx * (cab_w(1.2) + .004), sx * (cab_w(1.2) + .014), AXF + y0 - .006, AXF + y0 + .006, z0, min(z1, 1.66), 'dark', .002)
        boxr(m, sx * 1.03, sx * 1.055, AXF - 1.30, AXF - 1.18, 1.56, 1.59, 'chrome', .005)   # ручка
        if hi:                                                                              # дзеркало на кронштейні від стояка
            tube(m, (sx * .98, AXF - .45, 1.75), (sx * 1.22, AXF - .40, 1.80), .012, 'black', 6); tube(m, (sx * 1.22, AXF - .40, 1.80), (sx * 1.22, AXF - .40, 2.02), .012, 'black', 6)
            boxr(m, sx * 1.22 - .02, sx * 1.22 + .02, AXF - .44, AXF - .36, 1.82, 2.04, 'black', .01)
        boxr(m, sx * .92, sx * 1.07, AXF - 1.40, AXF - .74, .56, .60, 'chassis', .006)      # підніжка
        boxr(m, sx * .80, sx * .96, AXF - 1.32, AXF - .78, .60, .80, 'chassis', .01)        # ящик під кабіною
    # бампер і гаки
    path = [(-1.12, AXF + 1.00, .765), (-1.04, AXF + 1.08, .765), (1.04, AXF + 1.08, .765), (1.12, AXF + 1.00, .765)]
    G = [[np.asarray(p, float) + np.array([0, dy, dz]) for dy, dz in ((-.05, -.065), (.02, -.06), (.03, 0), (.02, .06), (-.05, .065))] for p in path]
    grid(m, G, flat('chassis'), nfix=lambda p, n: n if np.dot(n, p - np.array([0, AXF + .95, .765])) >= 0 else -n)
    for i in range(3): q = [G[i][0], G[i + 1][0], G[i + 1][4], G[i][4]]; n = np.cross(q[1] - q[0], q[3] - q[0]); cap(m, q, tuple(-n / np.linalg.norm(n) * np.sign(n[1])), flat('chassis'))      # тильна грань
    for q, s in ((G[0], -1), (G[3], 1)): cap(m, q, (s, 0, 0), flat('chassis'))
    for sx in (-1, 1):
        boxr(m, sx * .43 - .03, sx * .43 + .03, AXF + .86, AXF + 1.0, .74, .80, 'chassis', .004)
        tube(m, (sx * .45, AXF + 1.135, .66), (sx * .45, AXF + 1.135, .76), .025, 'chassis', 8); boxr(m, sx * .45 - .02, sx * .45 + .02, AXF + 1.10, AXF + 1.14, .70, .72, 'chassis', .003)


def chassis(m, seg):
    for sx in (-1, 1):
        boxr(m, sx * .43 - .04, sx * .43 + .04, .45, 7.55, .78, 1.0, 'chassis', .008)        # лонжерони
    for y in (1.0, 2.75, 4.4, 6.0, 7.4): boxr(m, -.43, .43, y - .04, y + .04, .82, .96, 'chassis', .006)
    for y in (AXF, AXR):                                                                    # мости
        tube(m, (-TF + .1, y, WR), (TF - .1, y, WR), .07 if y == AXR else .05, 'chassis', 10)
        if y == AXR: revolve(m, [(0, -.18), (.2, -.14), (.24, 0), (.2, .14), (0, .18)], (0, y, WR), (0, 1, 0), flat('chassis'), 12, caps=False)
        for sx in (-1, 1):                                                                  # ресори
            for k in range(3): boxr(m, sx * .43 - .04, sx * .43 + .04, y - .65 + k * .05, y + .65 - k * .05, WR + .08 + k * .035, WR + .11 + k * .035, 'chassis', .004)
    revolve(m, [(0, 0), (.22, .02), (.24, .1), (.24, .8), (.22, .88), (0, .9)], (-.78, 3.5, .78), (0, 1, 0), flat('tank'), 16, caps=False)   # паливний бак
    boxr(m, .55, 1.0, 3.6, 4.2, .55, .95, 'chassis', .02)                                    # ящик акумуляторів
    tube(m, (.55, 4.9, .72), (.55, 4.3, .72), .045, 'black', 8); tube(m, (.55, 4.3, .72), (.95, 4.25, .70), .045, 'black', 8)   # вихлоп
    for sx in (-1, 1):                                                                      # бризковики за задніми колесами
        x0, x1 = (sx * .62, sx * 1.15) if sx > 0 else (sx * 1.15, sx * .62)
        boxr(m, x0, x1, 2.05, 2.07, .30, 1.15, 'rubber', .004)
    wheel(m, 0, .6, False, 0) if False else None
    revolve(m, [(.26, -.13), (.42, -.12), (WR, -.06), (WR, .06), (.42, .12), (.26, .13)], (0, 1.15, .60), (0, 0, 1), flat('rubber'), 16 if seg > 12 else 8, caps=False)  # запаска під кунгом, нижче лонжеронів
    revolve(m, [(0, -.10), (.26, -.10), (.26, .10), (0, .10)], (0, 1.15, .60), (0, 0, 1), lambda p, n, c: uv('rimtex', p[0] / .56 + .5, (p[1] - 1.15) / .56 + .5), 12 if seg > 12 else 6, caps=False)
    for sx in (-1, 1): tube(m, (sx * .43, 1.15, .78), (sx * .30, 1.15, .70), .02, 'chassis', 6)
    boxr(m, -1.0, 1.0, .30, .40, .60, .70, 'chassis', .01)                                     # задній бампер під кунгом
    for sx in (-1, 1):
        boxr(m, sx * .43 - .03, sx * .43 + .03, .36, .50, .68, .80, 'chassis', .004)              # кронштейни бампера
        boxr(m, sx * .78, sx * .98, .27, .31, .615, .695, 'black', .01)                              # задні ліхтарі: корпус, червоне скло, жовтий поворот
        boxr(m, sx * .80, sx * .88, .262, .272, .63, .68, 'red', .004); boxr(m, sx * .89, sx * .96, .262, .272, .63, .68, 'amber', .004)


def kung(m, seg, paint_ends, kind='skp'):
    nr = 3 if seg > 12 else 1
    prof = rounded([(-KW, KZ0), (KW, KZ0), (KW, KZ1), (-KW, KZ1)], .16, 3)
    rext(m, prof, KY0, KY1, .05, kung_uv, 'y', nr)
    boxr(m, -KW + .02, KW - .02, KY0 + .02, KY1 - .02, KZ0 - .12, KZ0, 'chassis', .01)     # підрамник
    for y in (KY0 + .3, 1.4, 2.4, 3.4, KY1 - .3): boxr(m, -1.1, 1.1, y - .05, y + .05, 1.0, KZ0 - .1, 'chassis', .005)
    if kind != 'skp': kung_fittings(m, seg, kind)                                           # і в далекому LOD
    if seg > 12:
        for sx in (-1, 1):                                                                  # ребра жорсткості й водостік
            for zz in (KZ0 + .04, KZ1 - .13):
                boxr(m, sx * KW - .012 if sx > 0 else -KW - .012, sx * KW + .012 if sx > 0 else -KW + .012, KY0 + .06, KY1 - .06, zz, zz + .03, 'steel', .004)
        # задні двері: рамка, завіси, ручка
        y = KY0
        for x0, x1, z0, z1 in ((-.48, -.44, 1.30, 2.85), (.44, .48, 1.30, 2.85), (-.48, .48, 2.81, 2.85), (-.48, .48, 1.30, 1.34)):
            boxr(m, x0, x1, y - .015, y + .002, z0, z1, 'steel', .003)
        for zz in (1.55, 2.55): tube(m, (-.47, y - .025, zz - .08), (-.47, y - .025, zz + .08), .018, 'chrome', 6); boxr(m, -.49, -.45, y - .02, y + .002, zz - .06, zz + .06, 'steel', .003)
        boxr(m, .33, .37, y - .05, y - .03, 2.0, 2.18, 'chrome', .006)
        for zz in (2.03, 2.15): boxr(m, .34, .36, y - .035, y + .002, zz - .01, zz + .01, 'chrome', .002)
        if kind != 'skp': return
        # сигнальні ліхтарі (червоний, жовтий, зелений) на задній стінці праворуч
        boxr(m, .70, .92, y - .12, y, 2.05, 2.85, 'black', .02)
        for k, col in enumerate(('red', 'amber', 'green')):
            zz = 2.72 - k * .25
            revolve(m, [(0, .045), (.06, .035), (.085, .0)], (.81, y - .12, zz), (0, -1, 0), flat(col), 12, caps=False)
            boxr(m, .72, .90, y - .20, y - .12, zz + .09, zz + .11, 'black', .003)          # козирки
        # драбина
        for xx in (-.30, .30): tube(m, (xx, -.55, .05), (xx, KY0 - .02, KZ0 + .05), .018, 'steel', 6)
        for k in range(5):
            t = (k + .5) / 5; p = np.array([0, -.55, .05]) * (1 - t) + np.array([0, KY0 - .02, KZ0 + .05]) * t
            boxr(m, -.30, .30, p[1] - .06, p[1] + .06, p[2] - .012, p[2], 'steel', .003)
        # кронштейни щогл
        for sx in (-1, 1):
            for zz in (1.55, 2.85): boxr(m, sx * KW - .02 if sx > 0 else -KW - .16, sx * KW + .16 if sx > 0 else -KW + .02, .20, .30, zz, zz + .05, 'steel', .005)


def kung_window(m, sx, y0, y1, z0, z1):
    """вікно кунга в рамі на борті sx: темна ніша з фіранкою за склом, гумовий ущільнювач, рама в кольорі кузова"""
    x = sx * KW
    boxr(m, x - sx * .001, x + sx * .004, y0, y1, z0, z1, 'dark', .002)                        # темна ніша (видно крізь скло)
    for a0, a1, b0, b1 in ((y0 - .05, y1 + .05, z0 - .05, z0), (y0 - .05, y1 + .05, z1, z1 + .05), (y0 - .05, y0, z0, z1), (y1, y1 + .05, z0, z1)):
        boxr(m, x, x + sx * .025, a0, a1, b0, b1, 'kframe', .008)                               # рама
    boxr(m, x + sx * .004, x + sx * .008, y0 + .02, y0 + .02 + (y1 - y0) * .35, z0 + .01, z1 - .01, 'curtain', .005)   # фіранка відсунута
    cap(m.glass, [np.array([x + sx * .015, yy, zz]) for yy, zz in ((y0, z0), (y1, z0), (y1, z1), (y0, z1))], (sx, 0, 0), flat('glass'))
    for a_, b_ in (((y0, z0), (y1, z0)), ((y1, z0), (y1, z1)), ((y1, z1), (y0, z1)), ((y0, z1), (y0, z0))):
        tube(m, (x + sx * .016, *a_), (x + sx * .016, *b_), .008, 'black', 4, caps=False)


def kung_fittings(m, seg, kind):
    """кунг-майстерня (КУНГ-1М / КМ-130): по два вікна на борт, віконце в дверях, ФВУ на передній стінці, люк і грибок на даху,
    димар пічки; на шасі - драбина до дверей, на землі (kind 'ground') - дерев'яні сходи"""
    for sx in (-1, 1):
        for yc in ((1.2, 3.4) if sx < 0 else (1.6, 3.4)):
            kung_window(m, sx, yc - .32, yc + .32, 2.05, 2.62)
    y = KY0                                                                                 # віконце в задніх дверях
    boxr(m, -.24, .24, y - .004, y + .001, 2.25, 2.60, 'dark', .002)
    cap(m.glass, [np.array([xx, y - .012, zz]) for xx, zz in ((.24, 2.25), (-.24, 2.25), (-.24, 2.60), (.24, 2.60))], (0, -1, 0), flat('glass'))
    for a_, b_ in (((-.24, 2.25), (.24, 2.25)), ((.24, 2.25), (.24, 2.60)), ((.24, 2.60), (-.24, 2.60)), ((-.24, 2.60), (-.24, 2.25))):
        tube(m, (a_[0], y - .014, a_[1]), (b_[0], y - .014, b_[1]), .009, 'black', 4, caps=False)
    # ФВУ (фільтровентиляційна установка) у кожусі на передній стінці ліворуч і решітка припливу
    boxr(m, -1.0, -.35, KY1, KY1 + .20, 2.25, 2.80, 'kframe', .03)                             # вище й мілкіше, щоб не чіпати дах кабіни
    for k in range(6 if seg > 12 else 0): boxr(m, -.95, -.40, KY1 + .20, KY1 + .215, 2.31 + k * .075, 2.34 + k * .075, 'dark', .004)
    boxr(m, .45, .85, KY1, KY1 + .05, 2.45, 2.70, 'dark', .01)
    # дах: люк, грибок вентиляції, димар пічки з ковпаком і розтяжками
    boxr(m, -.45, .25, 2.0, 2.7, KZ1 - .01, KZ1 + .07, 'kframe', .02)
    revolve(m, [(.07, 0), (.07, .15), (.17, .15), (.17, .20), (.10, .24), (0, .25)], (.6, 3.7, KZ1 - .01), (0, 0, 1), flat('kframe'), 12 if seg > 12 else 6, caps=False)   # грибок вентиляції
    chx, chy = .85, .9
    tube(m, (chx, chy, KZ1 - .02), (chx, chy, KZ1 + .85), .06, 'chimney', 12 if seg > 12 else 6)
    revolve(m, [(0, .16), (.16, .06), (.06, .0)], (chx, chy, KZ1 + .85), (0, 0, 1), flat('chimney'), 12 if seg > 12 else 6, caps=False)
    for k in range(3 if seg > 12 else 0):
        a_ = 2 * math.pi * k / 3; tube(m, (chx, chy, KZ1 + .70), (chx + .22 * math.cos(a_), chy + .22 * math.sin(a_), KZ1 - .005), .006, 'chimney', 4)   # розтяжки до даху
    if kind == 'kung':                                                                      # драбина до дверей
        for xx in (-.30, .30): tube(m, (xx, -.55, .05), (xx, KY0 - .02, KZ0 + .05), .018, 'steel', 6)
        for k in range(5):
            t_ = (k + .5) / 5; p = np.array([0, -.55, .05]) * (1 - t_) + np.array([0, KY0 - .02, KZ0 + .05]) * t_
            boxr(m, -.30, .30, p[1] - .06, p[1] + .06, p[2] - .012, p[2], 'steel', .003)


def turret(m, seg):
    """скляна башточка над кабіною: цоколь, похиле скло (верх ширший), дах з козирком, темне нутро"""
    y0, y1, x0 = 3.65, 4.62, .95                                                           # майже на ширину кунга, як на фото з Борок
    rext(m, rounded([(-x0, KZ1 - .02), (x0, KZ1 - .02), (x0, 3.32), (-x0, 3.32)], .03, 1), y0, y1, .03, flat('white'), 'y', 1 if seg <= 12 else 2)
    zb, zt, e = 3.32, 3.78, .07                                                             # скло нахилене назовні
    bot = [(-x0, y0), (x0, y0), (x0, y1), (-x0, y1)]; top = [(-x0 - e, y0 - e), (x0 + e, y0 - e), (x0 + e, y1 + e), (-x0 - e, y1 + e)]
    inner = Mesh()
    for k in range(4):
        a, b, c, d = (bot[k][0], bot[k][1], zb), (bot[(k + 1) % 4][0], bot[(k + 1) % 4][1], zb), (top[(k + 1) % 4][0], top[(k + 1) % 4][1], zt), (top[k][0], top[k][1], zt)
        nrm = np.cross(np.subtract(b, a), np.subtract(d, a)); nrm = nrm / np.linalg.norm(nrm)
        if np.dot(nrm, np.subtract(a, (0, (y0 + y1) / 2, zb))) < 0: nrm = -nrm
        cap(m.glass, [a, b, c, d], nrm, flat('glass'))
        cap(inner, [a, b, c, d], -nrm, flat('interior'))                                  # нутро видно крізь скло
        tube(m, a, d, .022, 'black', 6)                                                    # стояки рам
    for zz in (zb, zt):
        pts = bot if zz == zb else top
        for k in range(4): tube(m, (pts[k][0], pts[k][1], zz), (pts[(k + 1) % 4][0], pts[(k + 1) % 4][1], zz), .02, 'black', 6, caps=False)
    m.extend(inner)
    cap(m, [(-x0 + .05, y0 + .05, zb + .03), (x0 - .05, y0 + .05, zb + .03), (x0 - .05, y1 - .05, zb + .03), (-x0 + .05, y1 - .05, zb + .03)], (0, 0, 1), flat('interior'))
    for xx in (-.35, .35): boxr(m, xx - .25, xx + .25, y1 - .35, y1 - .15, zb, zb + .45, 'dark', .01)   # пульти
    rext(m, rounded([(-x0 - e - .06, zt), (x0 + e + .06, zt), (x0 + e + .02, zt + .12), (-x0 - e - .02, zt + .12)], .02, 1),
         y0 - e - .06, y1 + e + .06, .03, flat('white'), 'y', 1 if seg <= 12 else 2)
    for k in range(4):                                                                     # проміжні стояки: три шибки на довгих боках, дві на торцях
        n_ = 3 if k % 2 else 2
        for i in range(1, n_):
            f = i / n_; pa = np.array([*bot[k], zb]) * (1 - f) + np.array([*bot[(k + 1) % 4], zb]) * f; pb = np.array([*top[k], zt]) * (1 - f) + np.array([*top[(k + 1) % 4], zt]) * f
            tube(m, pa, pb, .018, 'black', 6, caps=False)


def masts(m, seg):
    """дві телескопічні щогли на задніх кутах кунга: ліва з флюгером і анемометром, права з антенами"""
    for sx, h in ((-1, 9.0), (1, 7.5)):
        x = sx * (KW + .09)
        for k, (z0, z1, r) in enumerate(((1.5, h * .45, .045), (h * .45 - .3, h * .75, .035), (h * .75 - .3, h, .025))):
            tube(m, (x, .25, z0), (x, .25, z1), r, 'mast', 10 if seg > 12 else 5)
        if sx < 0:                                                                          # хрестовина, анемометр, флюгер
            tube(m, (x - .5, .25, h - .3), (x + .5, .25, h - .3), .012, 'mast', 5)
            for k in range(3):
                a = 2 * math.pi * k / 3; p = np.array([x, .25, h + .08]); q = p + np.array([math.cos(a), math.sin(a), 0]) * .16
                tube(m, p, q, .006, 'mast', 4)
                revolve(m, [(0, -.03), (.035, 0), (0, .01)], q, (math.sin(a), -math.cos(a), 0), flat('mast'), 8, caps=False)
            tube(m, (x, .25, h), (x, .25, h + .1), .012, 'mast', 6)
            tube(m, (x + .5, .25, h - .3), (x + .5, .25, h + .2), .01, 'mast', 5)
            boxr(m, x + .48, x + .52, .05, .45, h + .1, h + .2, 'red', .004)
        else:
            tube(m, (x, .25, h), (x, .25, h + .9), .008, 'mast', 5)                        # штир
            for zz in (h - .6, h - .2):
                tube(m, (x - .6, .25, zz), (x + .6, .25, zz), .01, 'mast', 5)
                for xx in (x - .6, x + .6): tube(m, (xx, .25, zz - .35), (xx, .25, zz + .35), .008, 'mast', 5)
        if seg > 12:
            for z in (h * .45, h * .75): tube(m, (x, .25, z - .2), (x, .25, z), .06 if z < h * .5 else .045, 'steel', 10)


def build(seg, paint, kind='skp'):
    """kind: 'skp' - СКП-11, 'kung' - кунг-майстерня на шасі, 'ground' - той самий кунг знятий на землю на шпали"""
    global LOW; LOW = seg <= 6
    m = Mesh(); m.glass = Mesh()
    if kind == 'ground':
        k = Mesh(); k.glass = Mesh(); kung(k, seg, paint, kind)
        dz = .20 - 1.0                                                                      # поперечки підрамника (низ 1.0 м) лягають на шпали 0.20 м
        for src, dst in ((k, m), (k.glass, m.glass)):
            for t_ in src.tris: dst.tris.append(tuple((np.asarray(p) + np.array([0, 0, dz]), nn, u) for p, nn, u in t_))
        for y in (.35, 1.4, 2.4, 3.4, 4.45): boxr(m, -1.35, 1.35, y - .1, y + .1, 0, .20, 'wood', .01)   # шпали під усіма поперечками
        for k in range(3):                                                                  # дерев'яні сходи впритул до порога (0.50 м)
            boxr(m, -.45, .45, -.85 + k * .30, KY0, k * .16, (k + 1) * .16 - (.02 if k == 2 else 0), 'wood', .008)
        g = m.glass; del m.glass; LOW = False; return m, g
    for y, dual in ((AXF, False), (AXR, True)):
        for sx in (-1, 1): wheel(m, sx * (TF if not dual else TR + .15 * 0), y, dual, seg)
    chassis(m, seg); cab(m, seg, paint); kung(m, seg, paint, kind)
    if kind == 'skp': turret(m, seg); masts(m, seg)
    g = m.glass; del m.glass; LOW = False; return m, g


# ---------------------------------------------------------------- текстури
PAL = {'checker': {'cab': (226, 226, 220), 'ends': (226, 226, 220), 'roof': (150, 152, 150), 'a': (200, 36, 30), 'b': (232, 232, 226), 'rim': (70, 84, 70)},
       'khaki': {'cab': (86, 94, 62), 'ends': (86, 94, 62), 'roof': (92, 98, 70), 'b': (86, 94, 62), 'rim': (70, 78, 52)},
       'grey': {'cab': (86, 94, 62), 'ends': (168, 172, 168), 'roof': (150, 154, 150), 'b': (168, 172, 168), 'rim': (70, 78, 52)},
       'stripes': {'cab': (64, 120, 98), 'ends': (64, 120, 98), 'roof': (120, 92, 70), 'a': (196, 40, 34), 'b': (228, 228, 222), 'rim': (52, 96, 78)}}


def textures(variant):
    """атлас фарби з потертостями, патьоками, іржею й брудом знизу; спільна для обох розмальовок normal map з рельєфом"""
    rng = np.random.default_rng(130); P = PAL[variant]; n = lambda h, w, *s: noise(rng, h, w, *s)
    im = Image.new('RGBA', (W, H), (120, 120, 120, 255)); d = ImageDraw.Draw(im); rel = np.zeros((H, W)); gloss = np.full((H, W), 70.0)
    def fill(name, col): x, y, w, h = REG[name]; d.rectangle([x, y, x + w - 1, y + h - 1], fill=col)
    def sub(name, a): x, y, w, h = REG[name]; return a[y:y + h, x:x + w]
    # борт кунга: u = 0..5 м уздовж, v = 1.1..3.1 м знизу вгору; торці 2.5 x 2.0 м
    x, y, w, h = REG['kside']; fill('kside', P['b'])
    def px(u_m, z_m): return x + u_m / 5.0 * w, y + h - (z_m - 1.1) / 2.0 * h
    if variant == 'checker':                                                               # 8 x 3 майже квадратні клітинки (0.58 x 0.56 м), край пензля нерівний
        u0, u1, z0, z1 = KY0 + .05, KY1 - .05, KZ0 + .07, KZ1 - .1
        for i in range(8):
            for j in range(3):
                if (i + j) % 2 == 0:
                    a, b = px(u0 + (u1 - u0) * i / 8, z0 + (z1 - z0) * (j + 1) / 3), px(u0 + (u1 - u0) * (i + 1) / 8, z0 + (z1 - z0) * j / 3)
                    d.rectangle([a[0], a[1], b[0], b[1]], fill=P['a'])
    elif variant == 'stripes':
        u0, u1 = KY0 + .05, KY1 - .05
        for i in range(9):
            if i % 2 == 0: a, b = px(u0 + (u1 - u0) * i / 9, KZ1), px(u0 + (u1 - u0) * (i + 1) / 9, KZ0); d.rectangle([a[0], a[1], b[0], b[1]], fill=P['a'])
    for name in ('krear', 'kfront'):
        x2, y2, w2, h2 = REG[name]; fill(name, P['ends'])
        if name == 'krear':                                                                # двері: шов, тінь
            X = lambda xm: x2 + (xm + 1.25) / 2.5 * w2; Z = lambda zm: y2 + h2 - (zm - 1.1) / 2.0 * h2
            d.rectangle([X(-.46), Z(2.83), X(.46), Z(1.32)], outline=(40, 44, 40), width=3)
            rel[int(Z(2.83)):int(Z(1.32)), int(X(-.46)) - 2:int(X(-.46)) + 2] = -1; rel[int(Z(2.83)):int(Z(1.32)), int(X(.46)) - 2:int(X(.46)) + 2] = -1
    # шви листів обшивки й заклепки: на бортах через 1 м, на торцях по краях
    for name, seams, span_m in (('kside', (1.0, 2.0, 3.0, 4.0), 5.0), ('krear', (-1.1, 1.1), 2.5), ('kfront', (-1.1, 1.1), 2.5)):
        x2, y2, w2, h2 = REG[name]
        for sm in seams:
            cx = int(x2 + (sm / span_m + (.5 if name != 'kside' else 0)) * w2)
            d.line([(cx, y2), (cx, y2 + h2)], fill=tuple(int(c * .8) for c in P['b' if name == 'kside' else 'ends']), width=2); rel[y2:y2 + h2, cx - 1:cx + 1] -= .6
            for ry in range(y2 + 6, y2 + h2, 12): rel[ry - 1:ry + 2, cx - 4:cx - 1] += .8; rel[ry - 1:ry + 2, cx + 2:cx + 5] += .8
        for ry in (y2 + 8, y2 + h2 - 8):                                                    # заклепки вздовж верху й низу
            for rx in range(x2 + 4, x2 + w2, 12): rel[ry - 1:ry + 2, rx - 1:rx + 2] += .8
    fill('roof', P['roof']); fill('cab', P['cab']); fill('cabtop', P['cab']); fill('cabfront', P['cab']); fill('turret', (230, 230, 226))
    x, y, w, h = REG['grille']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=(30, 32, 30))
    for k in range(8): yy = y + 8 + k * (h - 16) / 8; d.rectangle([x, yy, x + w, yy + 6], fill=(150, 152, 150)); rel[int(yy):int(yy) + 6, x:x + w] = 1
    # шина: протектор «ялинка» з ґрунтозацепами, боковина з поясками й рельєфним маркуванням
    x, y, w, h = REG['tread']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=(36, 36, 35))
    for k in range(0, w, 16):
        d.line([(x + k, y), (x + k + 8, y + h / 2), (x + k, y + h)], fill=(16, 16, 16), width=5)
        rel[y:y + h, x + k:x + k + 5] -= 1.5
    x, y, w, h = REG['tside']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=(38, 38, 37))
    for v in (.12, .2, .86, .92):
        yy = int(y + h - v * h); d.line([(x, yy), (x + w, yy)], fill=(30, 30, 29), width=1); rel[yy, x:x + w] += .7
    for k in range(0, w, w // 4):                                                           # блоки маркування на рельєфі
        for j in range(9):
            bx = x + k + 20 + j * 9; rel[y + int(h * .35):y + int(h * .55), bx:bx + 6] += .5
    # диск колеса: фарба, шість вікон, ступиця, болти, пил
    x, y, w, h = REG['rimtex']; rc = P.get('rim', (70, 84, 70)); d.rectangle([x, y, x + w - 1, y + h - 1], fill=rc)
    cx, cy = x + w / 2, y + h / 2; R = w / 2
    d.ellipse([cx - R * .46, cy - R * .46, cx + R * .46, cy + R * .46], fill=tuple(int(c * .8) for c in rc))
    for k in range(6):
        a = 2 * math.pi * k / 6 + math.pi / 6; ox, oy = cx + math.cos(a) * R * .66, cy + math.sin(a) * R * .66
        d.ellipse([ox - R * .11, oy - R * .09, ox + R * .11, oy + R * .09], fill=(14, 14, 13))
    for k in range(6):
        a = 2 * math.pi * k / 6; ox, oy = cx + math.cos(a) * R * .30, cy + math.sin(a) * R * .30
        d.ellipse([ox - 4, oy - 4, ox + 4, oy + 4], fill=(120, 118, 110))
    d.ellipse([cx - R * .17, cy - R * .17, cx + R * .17, cy + R * .17], fill=(40, 40, 38))
    # фара: скло з розсіювачем (вертикальні призми, горизонтальні пояски), відбивач за ним, екран лампи
    for name, base in (('lamp', (204, 210, 212)), ('lamp_a', (236, 150, 40))):
        x, y, w, h = REG[name]; cx, cy = x + w / 2, y + h / 2
        d.rectangle([x, y, x + w - 1, y + h - 1], fill=tuple(int(c * .55) for c in base))
        d.ellipse([x + 2, y + 2, x + w - 3, y + h - 3], fill=base)
        st = 4 if w > 64 else 3
        for k in range(0, w, st): d.line([(x + k, y), (x + k, y + h)], fill=tuple(min(255, int(c * 1.08)) for c in base), width=1); rel[y:y + h, x + k] += .5
        for k in range(0, h, st * 4): d.line([(x, y + k), (x + w, y + k)], fill=tuple(int(c * .9) for c in base), width=1); rel[y + k, x:x + w] -= .5
        rr = w * .16; d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=tuple(min(255, int(c * 1.12)) for c in base))
        d.ellipse([cx - rr * .45, cy - rr * .45, cx + rr * .45, cy + rr * .45], fill=tuple(int(c * .75) for c in base))
        gloss[y:y + h, x:x + w] = 245
    # щиток приладів: спідометр, чотири малі прилади, контрольні лампи
    x, y, w, h = REG['dash']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=(34, 36, 34))
    for cxr, r_ in ((.25, .34), (.47, .2), (.62, .2), (.77, .2), (.9, .2)):
        cx, cy, rr = x + w * cxr, y + h / 2, h * r_
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(18, 18, 18), outline=(170, 172, 168), width=2)
        d.line([(cx, cy), (cx - rr * .6, cy - rr * .5)], fill=(230, 230, 220), width=2)
    for k, col in enumerate(((200, 40, 30), (60, 170, 60), (220, 160, 40))): d.ellipse([x + 10, y + 8 + k * 16, x + 18, y + 16 + k * 16], fill=col)
    for name, col in (('glass', (150, 168, 176, 72)), ('dark', (30, 32, 30)), ('black', (24, 24, 24)), ('chrome', (178, 182, 186)), ('chassis', (40, 40, 37)),
                      ('red', (210, 30, 26)), ('amber', (240, 150, 30)), ('green', (40, 180, 70)), ('white', (232, 232, 228)), ('steel', (150, 152, 154)),
                      ('rim', (70, 84, 70)), ('interior', (66, 68, 62)), ('lens_w', (236, 238, 230)), ('mast', (190, 192, 194)), ('rubber', (30, 30, 30)),
                      ('tank', (60, 62, 58)), ('cabglass', (46, 58, 66)), ('seat', (78, 58, 44)),
                      ('kframe', P['ends']), ('curtain', (70, 60, 46)), ('chimney', (62, 56, 50)), ('wood', (96, 78, 56))):
        fill(name, col)
    if variant != 'checker': fill('rim', P['rim'])
    arr = np.asarray(im).astype(float); rgb = arr[..., :3]
    DUST, RUST, PRIMER = np.array([118, 104, 84.]), np.array([112, 62, 34.]), np.array([150, 150, 142.])
    def blend(name, mask, col):
        s = sub(name, rgb); s[:] = s * (1 - mask[..., None]) + col * mask[..., None]
    rgb *= 1 + n(H, W, 3)[..., None] * .02                                                  # дрібна нерівність фарби
    for name in ('kside', 'krear', 'kfront', 'cab', 'cabtop', 'cabfront', 'turret', 'roof'):
        x, y, w, h = REG[name]; vy = np.linspace(0, 1, h)[:, None]                            # vy: 0 угорі, 1 унизу
        big = n(h, w, 30); fine = n(h, w, 1.2)
        chips = np.clip((fine * .6 + big * .4 - 2.1) * 3, 0, 1) * (.5 + .5 * vy)             # сколи фарби до ґрунту, частіше внизу
        blend(name, chips * .9, PRIMER)
        if name not in ('roof', 'cabtop'):
            streak = np.clip(n(h, w, 90, 1.3) * .6 + .2, 0, 1)                                 # патьоки від верху й швів
            src = np.clip(1 - vy * 2.2, 0, 1) if not name.startswith('cab') else np.zeros_like(vy)
            blend(name, np.clip(streak * src * .28, 0, .35), RUST * .9)
            grime = np.clip((vy - .62) / .38, 0, 1) ** 1.6 * (.55 + .25 * np.clip(n(h, w, 12), -1, 1))   # бруд і пил знизу
            if name == 'kside':                                                                # бризки від задніх коліс
                uu = np.linspace(0, 5, w)[None, :]; zz = 1.1 + 2.0 * (1 - vy)
                splash = np.clip(1 - np.minimum(np.hypot(uu - AXR, (zz - .5) * 1.4), np.hypot(uu - (5 - AXR), (zz - .5) * 1.4)) / 1.4, 0, 1) * np.clip(n(h, w, 4) * .5 + .7, 0, 1)   # u дзеркальна на правому борті
                grime = np.maximum(grime, splash * .6)
            if name == 'cab':                                                                  # кабіна: u = (y-4.7)/3.2, v = z/3.2; пил довкола передньої арки й унизу
                uu = 4.7 + np.linspace(0, 3.2, w)[None, :]; zz = 3.2 * (1 - vy)
                rr = np.hypot(uu - AXF, zz - WR)
                arch = np.clip(1 - np.abs(rr - .78) / .22, 0, 1) * np.clip(n(h, w, 5) * .4 + .8, 0, 1)
                grime = np.clip((1.0 - zz) / .5, 0, 1) * .55 + arch * .55
            if name == 'cabfront': zz = 3.2 * (1 - vy); grime = np.clip((1.0 - zz) / .4, 0, 1) * .5
            blend(name, np.clip(grime, 0, .7), DUST)
            sub(name, gloss)[:] -= np.clip(grime, 0, 1) * 50
        rusty = np.clip((n(h, w, 2) * .5 + big * .5 - 2.3) * 2, 0, 1)                         # дрібні цятки іржі
        blend(name, rusty * .8, RUST)
        sub(name, rel)[:] += n(h, w, 1.5) * .06 + chips * -.4
    for name in ('tread', 'tside'):                                                         # пил на гумі
        x, y, w, h = REG[name]; blend(name, np.clip(n(h, w, 3) * .08 + .18, 0, .3), DUST * .7); sub(name, gloss)[:] = 30
    x, y, w, h = REG['rimtex']; yy, xx = np.mgrid[0:h, 0:w]; rr = np.hypot(xx - w / 2, yy - h / 2) / (w / 2)
    blend('rimtex', np.clip(n(h, w, 3) * .2 + .25 + rr * .2, 0, .6), DUST); blend('rimtex', np.clip((n(h, w, 1.5) - 1.6) * 2, 0, 1) * .8, RUST)
    rel[y:y + h, x:x + w] += np.where(rr < .46, .8, 0) + np.where(rr > .9, -.6, 0)
    for name in ('roof',):
        sub(name, gloss)[:] = 50
    arr[..., :3] = rgb
    Image.fromarray(arr.clip(0, 255).astype(np.uint8), 'RGBA').save(texture_path(('skp11_%s.png' if variant in ('checker', 'stripes') else 'zil130_%s.png') % variant), optimize=True)
    if variant == 'checker':
        nm = np.asarray(normal_map(rel * .8, gloss, 0)).copy()
        for name in ('glass', 'cabglass', 'chrome', 'lens_w', 'red', 'amber', 'green'):
            x, y, w, h = REG[name]; nm[y:y + h, x:x + w, 3] = 235
        for name in ('chrome', 'steel', 'mast'):
            x, y, w, h = REG[name]; nm[y:y + h, x:x + w, 2] = 200
        Image.fromarray(nm, 'RGBA').save(texture_path('skp11_NML.png'), optimize=True)


def main():
    for v in ('checker', 'stripes', 'khaki', 'grey'): textures(v)
    for kind, name in (('kung', 'kung_truck'), ('ground', 'kung_ground')):                    # кунг-майстерня: на шасі й на землі
        near, glass = build(24, 'cab', kind); far, fglass = build(6, 'cab', kind)
        for v in ('khaki', 'grey'):
            lods = [(0, 600, [(near, ['ATTR_no_blend\t0.5']), (glass, ['ATTR_blend'])]), (600, 4000, [(far, ['ATTR_no_blend\t0.5']), (fglass, ['ATTR_blend'])])]
            write_obj8(object_path('vehicles/%s_%s.obj' % (name, v)), lods, '../../textures/zil130_%s.png' % v, '../../textures/skp11_NML.png')
            print('%s_%s' % (name, v), len(near.tris) + len(glass.tris), len(far.tris) + len(fglass.tris))
    near, glass = build(24, 'cab'); far, fglass = build(6, 'cab')
    for v in ('checker', 'stripes'):
        tex = '../../textures/skp11_%s.png' % v
        lods = [(0, 600, [(near, ['ATTR_no_blend\t0.5']), (glass, ['ATTR_blend'])]), (600, 4000, [(far, ['ATTR_no_blend\t0.5']), (fglass, ['ATTR_blend'])])]
        write_obj8(object_path('vehicles/skp11_%s.obj' % v), lods, tex, '../../textures/skp11_NML.png')
        print('skp11_%s' % v, len(near.tris) + len(glass.tris), len(far.tris) + len(fglass.tris))


if __name__ == '__main__':
    main()
