"""Спільні деталі кабін і двигунів: малюнок приладів зі шкалами й цифрами, об'ємні обідки, ручки, крісла, педалі, крильчатка й циліндри.

Прилад: (u, v, r, вид) - центр у частках дошки (v згори), радіус у частках ширини; вид - ключ KIND. Один список задає і малюнок, і обідки."""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import make_skp11 as Z
from asset_kit import face, moved, made, sheet, turn
from make_stand_equipment import box, pipe
from xpobj import Mesh

WHITE, DIAL, TEAL = (228, 226, 212), (15, 16, 17), (52, 104, 100)
# вид: (початок шкали, розмах, поділки, підписи, стрілки в частках розмаху, кольорові дуги (від, до, колір))
KIND = {
    'speed': (-60, 300, 25, ('0', '40', '80', '120', '160', '200'), (.0,), ((.72, .80, (206, 48, 36)),)),
    'alt': (-90, 360, 50, ('0', '1', '2', '3', '4', '5', '6', '7', '8', '9'), (.0, .62), ()),
    'vario': (180, 320, 20, ('0', '5', '10', '15', '10', '5'), (.0,), ()),
    'compass': (-90, 360, 36, ('N', '3', '6', 'E', '12', '15', 'S', '21', '24', 'W', '30', '33'), (.18, .68), ()),
    'rpm': (-225, 270, 30, ('0', '20', '40', '60', '80', '100'), (.0, .01), ((.62, .85, (60, 150, 70)), (.93, .97, (206, 48, 36)))),
    'boost': (-225, 270, 28, ('2', '4', '6', '8', '10', '12'), (.42, .44), ((.55, .80, (60, 150, 70)),)),
    'temp': (-210, 240, 24, ('0', '5', '10', '15', '20', '25'), (.05,), ((.45, .75, (214, 178, 44)),)),
    'clock': (-90, 360, 60, ('12', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11'), (.14, .72), ()),
    'fuel': (-200, 220, 20, ('0', '1', '2', '3', '4'), (.35,), ((.0, .08, (206, 48, 36)),)),
    'small': (-210, 240, 10, (), (.3,), ((.35, .8, (60, 150, 70)),)),
    'tri': None, 'adi': None}
S = 4                                                                                    # у стільки разів більший чорновик


def font(px, bold=False):
    for f in (('arialbd.ttf', 'DejaVuSans-Bold.ttf') if bold else ('arial.ttf', 'DejaVuSans.ttf')):
        try: return ImageFont.truetype(f, max(4, int(px)))
        except OSError: pass
    return ImageFont.load_default()


def ray(x, y, a, r0, r1): c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); return [x + c * r0, y + s * r0, x + c * r1, y + s * r1]


def needle(d, x, y, a, r, w, c=WHITE):
    q = math.radians(a); e = np.array([math.cos(q), math.sin(q)]); n = np.array([-e[1], e[0]]) * w; p = np.array([x, y]); d.polygon([tuple(p - e * r * .22 + n), tuple(p + e * r * .55 + n), tuple(p + e * r), tuple(p + e * r * .55 - n), tuple(p - e * r * .22 - n)], fill=c)


def dial(d, x, y, r, kind):
    """один прилад радіусом r пікселів чорновика"""
    d.ellipse([x - r, y - r, x + r, y + r], fill=(7, 7, 8)); r *= .90; d.ellipse([x - r, y - r, x + r, y + r], fill=DIAL)
    if kind == 'adi':
        q = r * .80; d.pieslice([x - q, y - q, x + q, y + q], 184, 364, fill=(74, 128, 160)); d.pieslice([x - q, y - q, x + q, y + q], 4, 184, fill=(92, 62, 40)); d.line(ray(x, y, 4, -q, q), fill=WHITE, width=int(r * .04))
        for k in (-2, -1, 1, 2): X0, Y0, X1, Y1 = ray(x + math.sin(math.radians(4)) * -k * r * .2, y + k * r * .2, 4, -r * (.12 + .08 * (k % 2 == 0)), r * (.12 + .08 * (k % 2 == 0))); d.line([X0, Y0, X1, Y1], fill=WHITE, width=max(1, int(r * .03)))
        for a in range(-150, -29, 15): d.line(ray(x, y, a, r * .82, r * .94), fill=WHITE, width=max(1, int(r * .035)))
        d.line([x - r * .62, y, x - r * .2, y, x - r * .1, y + r * .12, x, y, x + r * .1, y + r * .12, x + r * .2, y, x + r * .62, y], fill=(236, 150, 40), width=int(r * .07)); return
    if kind == 'tri':                                                                    # триприладний покажчик: дві малі шкали й одна велика
        for X, Y, R, a0, sp in ((0, .34, .58, 200, 140), (-.42, -.32, .46, 120, 200), (.42, -.32, .46, 220, 200)):
            X, Y, R = x + X * r, y + Y * r, R * r; d.arc([X - R * .86, Y - R * .86, X + R * .86, Y + R * .86], a0, a0 + sp, fill=WHITE, width=max(1, int(r * .03)))
            for k in range(7): d.line(ray(X, Y, a0 + sp * k / 6, R * .66, R * .86), fill=WHITE, width=max(1, int(r * .035)))
            d.arc([X - R * .92, Y - R * .92, X + R * .92, Y + R * .92], a0 + sp * .35, a0 + sp * .7, fill=(214, 178, 44), width=max(2, int(r * .06))); needle(d, X, Y, a0 + sp * .06, R * .74, r * .045); q = r * .09; d.ellipse([X - q, Y - q, X + q, Y + q], fill=(40, 42, 42))
        return
    a0, sp, n, lab, nd, arcs = KIND[kind]; f = font(r * (.27 if len(lab) < 9 else .23), True); full = sp == 360
    for u0, u1, c in arcs: d.arc([x - r * .97, y - r * .97, x + r * .97, y + r * .97], a0 + sp * u0, a0 + sp * u1, fill=c, width=max(2, int(r * .08)))
    L = max(1, len(lab)); big = max(1, round(n / (L if full else max(1, L - 1))))
    for k in range(n + (not full)): m = k % big == 0; d.line(ray(x, y, a0 + sp * k / n, r * (.74 if m else .82), r * .92), fill=WHITE, width=max(1, int(r * (.05 if m else .025))))
    for k, t in enumerate(lab): q = math.radians(a0 + sp * k / (L if full else L - 1)); d.text((x + math.cos(q) * r * .56, y + math.sin(q) * r * .56), t, fill=WHITE, font=f, anchor='mm')
    for k, u in enumerate(nd): needle(d, x, y, a0 + sp * u, r * (.84 - .24 * k), r * (.05 + .02 * k), WHITE if k == 0 or kind != 'compass' else (236, 150, 40))
    q = r * .10; d.ellipse([x - q, y - q, x + q, y + q], fill=(44, 46, 46))


def screw(d, x, y, r): d.ellipse([x - r, y - r, x + r, y + r], fill=(150, 152, 148), outline=(40, 60, 60)); d.line([x - r * .6, y - r * .5, x + r * .6, y + r * .5], fill=(50, 52, 52), width=max(1, int(r * .35)))


def draw(K, k, fn, gloss=70):
    """fn(d, w, h) малює чорновик у S разів більший; тло - те, що вже є в ділянці"""
    _, _, w, h = K.reg[k]; c = K.cut(K.rgb, k); im = Image.fromarray(c.clip(0, 255).astype(np.uint8)).resize((w * S, h * S), Image.NEAREST); fn(ImageDraw.Draw(im), w * S, h * S); c[:] = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(float); K.cut(K.gloss, k)[:] = gloss


def panel(K, k, dials, extra=None, col=TEAL, marks=True):
    """приладова дошка: фарба з потертостями, прилади, гвинти довкола, написи; extra(d, w, h) - табло, тумблери"""
    K.paint(k, col, 2.6, .03, 60); _, _, w, h = K.reg[k]
    def f(d, W, H):
        for u, v, r, t in dials:
            x, y, r = u * W, v * H, r * W; q = r * 1.16; d.ellipse([x - q, y - q, x + q, y + q], fill=tuple(int(c * .55) for c in col))
            if r > W * .05:
                for a in (45, 135, 225, 315): X, Y = x + math.cos(math.radians(a)) * r * 1.27, y + math.sin(math.radians(a)) * r * 1.27; screw(d, X, Y, W * .0075)
                if marks: d.rectangle([x - r * .5, y - r * 1.42, x + r * .5, y - r * 1.30], fill=tuple(int(c * .8 + 40) for c in col)); [d.line([x - r * .42 + r * .17 * i, y - r * 1.36, x - r * .42 + r * .17 * i + r * .11, y - r * 1.36], fill=WHITE, width=max(1, int(r * .05))) for i in range(5)]
            dial(d, x, y, r, t)
        if extra: extra(d, W, H)
    draw(K, k, f); yy, xx = np.mgrid[0:h, 0:w]; g = K.cut(K.gloss, k); rel = K.cut(K.rel, k)
    for u, v, r, t in dials: e = np.hypot(xx - u * w, yy - v * h) < r * w * .9; g[e] = 215; rel[e] -= 1.5


def switches(d, x0, y0, x1, y1, nx, ny, red=()):
    """поле тумблерів на чорній табличці з підписами; red - номери під червоними ковпачками"""
    d.rectangle([x0, y0, x1, y1], fill=(24, 25, 26), outline=(70, 72, 72), width=S); sx, sy = (x1 - x0) / nx, (y1 - y0) / ny
    for j in range(ny):
        for i in range(nx):
            x, y, q = x0 + (i + .5) * sx, y0 + (j + .55) * sy, min(sx, sy) * .22; n = j * nx + i
            if n in red: d.rectangle([x - q, y - q * 1.5, x + q, y + q * 1.5], fill=(176, 34, 28), outline=(90, 14, 12), width=S // 2)
            else: d.ellipse([x - q, y - q, x + q, y + q], fill=(120, 122, 120)); d.line([x, y, x, y - q * 1.5], fill=(214, 214, 208), width=max(2, int(q * .55)))
            d.line([x - q * 1.1, y - sy * .42, x + q * 1.1, y - sy * .42], fill=WHITE, width=max(1, int(sy * .06)))


def lamps(d, x0, y0, x1, y1, nx, ny):
    d.rectangle([x0, y0, x1, y1], fill=(18, 18, 18)); sx, sy = (x1 - x0) / nx, (y1 - y0) / ny
    for j in range(ny):
        for i in range(nx): d.rectangle([x0 + (i + .12) * sx, y0 + (j + .14) * sy, x0 + (i + .88) * sx, y0 + (j + .86) * sy], fill=((150, 140, 104), (140, 60, 48), (96, 120, 92))[(i + 2 * j) % 3 if (i + j) % 4 == 0 else 0])


def radio(K, k, rows=2):
    K.fill(k, (26, 27, 28), 60)
    def f(d, w, h):
        for j in range(rows):
            y0, y1 = h * (j + .06) / rows, h * (j + .94) / rows; d.rectangle([w * .01, y0, w * .99, y1], fill=(32, 33, 34), outline=(70, 72, 72), width=S); d.rectangle([w * .20, y0 + h * .10 / rows, w * .56, y0 + h * .48 / rows], fill=(14, 26, 18)); d.text((w * .38, (y0 * 2 + h * .58 / rows) / 2), ('118.10  124.30', '0407  1200', '243.00')[j % 3], font=font(h * .30 / rows, True), fill=(96, 190, 110), anchor='mm')
            for x in (.07, .13, .88, .95): r = h * .24 / rows; d.ellipse([w * x - r, (y0 + y1) / 2 - r, w * x + r, (y0 + y1) / 2 + r], fill=(12, 12, 12), outline=(96, 98, 98), width=S)
            for i in range(6): d.rectangle([w * (.21 + i * .058), y1 - h * .30 / rows, w * (.25 + i * .058), y1 - h * .14 / rows], fill=(66, 68, 70))
            for i in range(3): d.rectangle([w * (.61 + i * .07), y0 + h * .2 / rows, w * (.66 + i * .07), y0 + h * .5 / rows], fill=(84, 86, 86))
    draw(K, k, f, 110)


def fabric(K, k, c=(66, 52, 44)):
    """оббивка крісел: тканина з переплетенням і потертостями"""
    K.fill(k, c, 14, 0, .06, .05); _, _, w, h = K.reg[k]; yy, xx = np.mgrid[0:h, 0:w]; g = np.sin(xx * 1.9) * np.sin(yy * 1.9); K.cut(K.rgb, k)[:] *= 1 + g[..., None] * .07; K.blend(k, np.clip(K.n(k, 5, 9) * .5 - .35, 0, .5), tuple(int(q * .55) for q in c)); K.cut(K.rel, k)[:] += g * .6


def fins(K, k):
    """оребрення циліндра: кільця вздовж u"""
    K.fill(k, (92, 90, 86), 60, 120); _, _, w, h = K.reg[k]; g = np.sin(np.arange(w) / w * 2 * math.pi * 14)[None] * np.ones((h, 1)); K.cut(K.rgb, k)[:] *= (.72 + .38 * g)[..., None]; K.cut(K.rel, k)[:] += g * 3


# ================================================================ геометрія
def tile(m, P, n, k): face(m, P, n, [Z.uv(k, *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])


def board(m, k, w, h, dials, x=0., z=0., back='teal', t=.035, frame=.012):
    """дошка лицем до -y, нижній край на z: плита, малюнок і обідки приладів; далі нахиляти через moved(pitch)"""
    box(m, x - w / 2 - frame, x + w / 2 + frame, 0, t, z - frame, z + h + frame, back, .010); tile(m, [(x - w / 2, -.0015, z), (x + w / 2, -.0015, z), (x + w / 2, -.0015, z + h), (x - w / 2, -.0015, z + h)], (0, -1, 0), k)
    if Z.LOW: return
    for u, v, r, kind in dials:
        r *= w; q = r * 1.0; e = min(.011, .004 + r * .12); turn(m, [(q * 1.13, 0), (q * 1.11, e), (q * .99, e * 1.05), (q * .91, .001)], 'bezel', (x + (u - .5) * w, -.0015, z + (1 - v) * h), (0, -1, 0), 24 if r > .025 else 14, 30)


def hood(m, pts, y0, y1, k='black', t=.006):
    """козирок: лист уздовж ламаної (x, z) від y0 до y1"""
    c = np.mean(pts, 0)
    for a, b in zip(pts, pts[1:]):
        n = np.array([-(b[1] - a[1]), b[0] - a[0]], float); n /= np.linalg.norm(n); n = n if np.dot(n, (np.array(a) + b) / 2 - c) > 0 else -n; sheet(m, [(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])], (n[0], 0, n[1]), k, t)


def knob(m, x, y, z, n, r=.011, L=.022, k='black'): turn(m, [(r, 0), (r * .92, L * .85), (r * .7, L), (0, L)], k, (x, y, z), n, 12, 40)


def chair(m, x, y, z, w=.44, d=.42, h=.62, lean=.20, k='seat', arms=False):
    """крісло: каркас, подушка сидіння з валиком, спинка, ремені; y - передній край сидіння, z - верх подушки"""
    r = .004 if Z.LOW else .035; box(m, x - w / 2 + .03, x + w / 2 - .03, y - d + .02, y - .03, z - .20, z - .10, 'floor', .01); box(m, x - w / 2, x + w / 2, y - d, y, z - .11, z, k, r)
    b = Mesh(); box(b, -w / 2, w / 2, -.10, 0, -.02, h, k, r)
    if not Z.LOW:
        box(b, -w / 2 + .012, w / 2 - .012, -.125, -.095, .0, h - .03, 'floor', .01)
        for s in (-1, 1): sheet(b, [(s * .10 - .022, .004, h), (s * .10 + .022, .004, h), (s * .07 + .022, .010, .04), (s * .07 - .022, .010, .04)], (0, 1, 0), 'black', .003); box(m, x + s * (w / 2 + .012) - .01, x + s * (w / 2 + .012) + .01, y - d, y - .06, z - .16, z - .06, 'floor', .006)
        for s in (-1, 1): sheet(m, [(x + s * .21, y - d + .06, z + .004), (x + s * .21, y - d + .11, z + .004), (x + s * .03, y - d + .22, z + .006), (x + s * .03, y - d + .17, z + .006)], (0, 0, 1), 'black', .003)
        box(m, x - .03, x + .03, y - d + .165, y - d + .225, z + .004, z + .018, 'steel', .004)
    m.tris += moved(b, x, y - d + .06, z, pitch=lean).tris


def stick(m, x, y, z, reach=.28, h=.52, k='steel'):
    """вигнута ручка керування: гофрований чохол, труба, рукоятка з кнопками; y, z - шарнір на підлозі"""
    turn(m, [(.055, 0), (.05, .02), (.054, .035), (.042, .055), (.045, .07), (.024, .10)], 'rubber', (x, y, z), (0, 0, 1), 16, 25); p = [(x, y, z + .06), (x, y + .02, z + h * .52), (x, y - reach * .55, z + h * .66), (x, y - reach, z + h * .70)]; pipe(m, p, .014, k, 10, bend=.09)
    g = np.array(p[-1]); pipe(m, [tuple(g + (0, .0, -.01)), tuple(g + (0, -.006, .06)), tuple(g + (0, .008, .135))], .019, 'black', 10, bend=.03); box(m, x - .022, x + .022, g[1] - .02, g[1] + .034, g[2] + .125, g[2] + .165, 'black', .008); knob(m, x + .008, g[1] - .02, g[2] + .148, (0, -1, 0), .006, .008, 'lred')


def pedals(m, x, y, z, w=.075):
    for s in (-1, 1): box(m, x + s * w - .042, x + s * w + .042, y, y + .018, z + .08, z + .22, 'black', .006); pipe(m, [(x + s * w, y + .015, z + .15), (x + s * w, y + .10, z + .02)], .009, 'steel', 6)


def blades(m, at, axis_y, n, r0, r1, chord, tw0, tw1, k, a0=0.):
    """робоче колесо вентилятора: пласкі скручені лопатки, видимі з обох боків; axis_y - куди дивиться (+1 чи -1)"""
    at = np.array(at, float); R = (r0, (r0 + r1) / 2, r1)
    for i in range(n):
        a = a0 + 2 * math.pi * i / n; e, t = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)]); E = []
        for r, w in zip(R, (tw0, (tw0 + tw1) / 2, tw1)): c = (t * math.sin(w) + np.array([0, axis_y, 0]) * math.cos(w)) * chord / 2; E.append((at + e * r - c, at + e * r + c))
        for j in range(2):
            Q = [E[j][0], E[j][1], E[j + 1][1], E[j + 1][0]]; nn = np.cross(Q[1] - Q[0], Q[3] - Q[0]); nn /= np.linalg.norm(nn); U = [(j / 2, 0), (j / 2, 1), ((j + 1) / 2, 1), ((j + 1) / 2, 0)]
            for sg in (1, -1): face(m, Q, nn * sg, [Z.uv(k, *u) for u in U])


def cylinders(m, at, n, r0, r1, rad, k='cyl'):
    """зірка циліндрів з оребренням, головками й штовхачами навколо осі y"""
    at = np.array(at, float)
    for i in range(n):
        a = math.pi / 2 + 2 * math.pi * i / n; e, t = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)]); turn(m, [(rad, 0), (rad, (r1 - r0) * .72), (rad * 1.12, (r1 - r0) * .74), (rad * 1.05, r1 - r0), (0, r1 - r0 + .004)], k, at + e * r0, e, 12, 40)
        for s in (-1, 1): pipe(m, [tuple(at + e * r0 * .8 + t * s * rad * .55 + (0, rad * 1.1, 0)), tuple(at + e * r1 * .97 + t * s * rad * .8 + (0, rad * 1.1, 0))], .006, 'steel', 6)
    turn(m, [(r0 * .4, -.10), (r0 * .8, -.06), (r0 * 1.05, 0), (r0 * 1.05, .08)], 'steel', at, (0, -1, 0), 24, 40)


def ribs(m, prof, at, n, w, h, k, axis=-1, a0=0., pad=0):
    """поздовжні ребра жорсткості капота вздовж профілю [(r, a)]; pad - у кожного pad-го кінець з приливом"""
    at = np.array(at, float); prof = prof[::len(prof) - 1] if Z.LOW else prof
    for i in range(n):
        q = a0 + 2 * math.pi * i / n; e, t = np.array([math.cos(q), 0, math.sin(q)]), np.array([-math.sin(q), 0, math.cos(q)]); L = len(prof) - 1; row = []
        for j, (r, a) in enumerate(prof): c = at + e * r + (0, axis * a, 0); hh = h * (.15 if j in (0, L) else 1); f = 1.0; row.append((c - t * w * f - e * .004, c - t * w * .45 + e * hh, c + t * w * .45 + e * hh, c + t * w * f - e * .004))
        for A, B in zip(row, row[1:]):
            for u, nn in ((0, e - t), (1, e), (2, e + t)): face(m, [A[u], B[u], B[u + 1], A[u + 1]], nn / np.linalg.norm(nn), [Z.uv(k, *c) for c in ((0, u / 3), (1, u / 3), (1, u / 3 + .33), (0, u / 3 + .33))])
        if pad and i % pad == 0 and not Z.LOW: r, a = prof[-1]; turn(m, [(.030, -.012), (.026, h * .9), (.012, h * 1.4), (0, h * 1.45)], k, at + e * r + (0, axis * (a - .012), 0), e, 12, 40)


# ================================================================ кабіна двопілотного літака (Ан-28, Ан-140, Ан-148)
# спільна розкладка текстури 2048 x 2048: дошка, стельовий щиток, пульт і крісла мають свої ділянки
AIR = {'fus': (0, 0, 2048, 880), 'wtop': (0, 880, 2048, 260), 'wbot': (0, 1140, 2048, 180), 'fin': (0, 1320, 420, 300), 'stt': (420, 1320, 520, 150), 'stb': (420, 1470, 520, 130),
       'nac': (940, 1320, 1108, 200), 'panel': (940, 1520, 1024, 290), 'rubber': (1964, 1520, 64, 64), 'glass': (1964, 1584, 64, 64), 'dark': (1964, 1648, 64, 64), 'lred': (1964, 1712, 64, 64),
       'inner': (0, 1620, 940, 120), 'seat': (0, 1740, 128, 128), 'prop': (128, 1740, 320, 60), 'spin': (128, 1800, 64, 64), 'teal': (192, 1800, 64, 64), 'floor': (256, 1800, 64, 64), 'bezel': (320, 1800, 64, 64), 'grip': (384, 1800, 64, 64),
       'radio': (448, 1740, 320, 64), 'lining': (768, 1740, 64, 64), 'lgrn': (832, 1740, 64, 64), 'cowl': (448, 1804, 492, 60),
       'steel': (0, 1868, 1024, 36), 'black': (0, 1904, 1024, 36), 'main': (0, 1940, 1024, 36), 'trim': (0, 1976, 1024, 36), 'alu': (0, 2012, 1024, 36),
       'over': (1024, 1810, 384, 238), 'console': (1408, 1810, 256, 238), 'fan': (1664, 1810, 238, 238)}


def inner_edges(K):
    """прорізи вікон у внутрішній обшивці без сходинок: зменшена маска прорізів фюзеляжу, трохи ширша, щоб край обшивки ховався за рамкою"""
    _, _, w, h = K.reg['inner']; K.cut(K.alpha, 'inner')[:] = np.asarray(Image.fromarray(K.cut(K.alpha, 'fus').clip(0, 255).astype(np.uint8)).filter(ImageFilter.MinFilter(9)).resize((w, h), Image.BOX)).astype(float)


def screen(d, W, H, u, v, w, h, c=(10, 14, 18), lit=None):
    """екран: рамка, темне скло, кнопки знизу; lit - колір слабкого зображення"""
    x0, y0, x1, y1 = (u - w / 2) * W, v * H - w * W * h / 2, (u + w / 2) * W, v * H + w * W * h / 2; e = w * W * .06; d.rectangle([x0 - e, y0 - e, x1 + e, y1 + e], fill=(26, 27, 28), outline=(78, 80, 80), width=S // 2); d.rectangle([x0, y0, x1, y1], fill=c)
    if lit:
        for k in range(4): d.line([x0 + (x1 - x0) * .12, y0 + (y1 - y0) * (.2 + .18 * k), x0 + (x1 - x0) * (.85 - .15 * (k % 2)), y0 + (y1 - y0) * (.2 + .18 * k)], fill=lit, width=S)


def air_tex(K, dials, extra, base, col=TEAL, cloth=(62, 66, 78), lining=(168, 170, 168)):
    """ділянки кабіни й дрібні фарби; викликати після common(K)"""
    K.paint('teal', col, 2.6, .03, 60); K.fill('floor', (92, 98, 104), 45, 0, .02, .05); K.fill('bezel', (30, 31, 32), 110); K.fill('grip', (28, 28, 29), 90); K.fill('lining', lining, 40, 0, .008, .01); K.fill('inner', lining, 40, 0, .006, .015); K.fill('lgrn', (18, 120, 70), 200)
    K.fill('cowl', base, 150, 0, .004, .008); fabric(K, 'seat', cloth); radio(K, 'radio', 1); panel(K, 'panel', dials, extra, col, False)
    def con(d, w, h):
        d.rectangle([w * .30, h * .04, w * .70, h * .36], fill=(20, 21, 22), outline=(80, 82, 82), width=S); switches(d, w * .05, h * .05, w * .27, h * .35, 2, 3, (1,)); switches(d, w * .73, h * .05, w * .95, h * .35, 2, 3)
        for x in (.36, .44, .56, .64): d.rectangle([w * (x - .008), h * .08, w * (x + .008), h * .33], fill=(4, 4, 4))
        for x in (.05, .55): d.rectangle([w * x, h * .42, w * (x + .40), h * .62], fill=(28, 29, 30), outline=(84, 86, 86), width=S); d.rectangle([w * (x + .03), h * .445, w * (x + .25), h * .50], fill=(14, 26, 18)); [d.rectangle([w * (x + .03 + i * .058), h * (.525 + j * .042), w * (x + .072 + i * .058), h * (.552 + j * .042)], fill=(78, 80, 82)) for i in range(6) for j in range(2)]
        switches(d, w * .05, h * .67, w * .95, h * .80, 8, 1, (2, 5)); switches(d, w * .05, h * .84, w * .95, h * .96, 9, 1)
    K.paint('console', col, 2.5, .03, 60); draw(K, 'console', con)
    def ov(d, w, h):
        for i, (a, b) in enumerate(((.02, .19), (.21, .38), (.40, .60), (.62, .79), (.81, .98))):
            d.rectangle([w * a, h * .03, w * b, h * .97], outline=tuple(int(c * .55) for c in col), width=S); q = (b - a) * .08
            switches(d, w * (a + q), h * .07, w * (b - q), h * .34, 4, 2, ((0, 5), (3,), (1, 2), (6,), ())[i]); switches(d, w * (a + q), h * .66, w * (b - q), h * .93, 4, 2, ((), (1,), (5, 6), (), (2,))[i])
            for j in range(2): dial(d, w * (a + (b - a) * (.28 + .44 * j)), h * .50, w * .030, 'small') if i % 2 else lamps(d, w * (a + q + j * (b - a) * .46), h * .40, w * (a + q + (j + .85) * (b - a) * .46), h * .60, 3, 3)
    K.paint('over', col, 2.5, .03, 60); draw(K, 'over', ov)


def yoke(m, x, y, zf, z):
    """штурвал на колонці; y - площина штурвала, z - його вісь"""
    pipe(m, [(x, y + .16, zf), (x, y + .13, z - .12), (x, y + .05, z)], .028, 'floor', 12, bend=.08); turn(m, [(.06, 0), (.055, .03), (.045, .07)], 'rubber', (x, y + .16, zf), (0, 0, 1), 14, 30); box(m, x - .065, x + .065, y - .02, y + .06, z - .045, z + .05, 'grip', .014)
    for s in (-1, 1): pipe(m, [(x + s * .05, y + .02, z), (x + s * .145, y + .02, z - .01), (x + s * .165, y, z + .13)], .015, 'floor', 10, bend=.05); pipe(m, [(x + s * .162, y + .004, z + .05), (x + s * .165, y - .004, z + .15)], .020, 'grip', 10)


def glareshield(m, body, y0, z0, y1, z1, hw0):
    """чорна матова полиця від дошки до носового шпангоута, по ширині обшивки"""
    n = 3 if Z.LOW else 7; R = []
    for y, z in zip(np.linspace(y0, y1, n), np.linspace(z0, z1, n)): t = body.tz(y, z); h = float(body.pos(np.array([y]), np.array([t]))[0, 0]) - .05; h = min(h, hw0) if y == y0 else h; R.append([(-h, y, z - .03), (-h * .8, y, z), (h * .8, y, z), (h, y, z - .03)])
    for a, b in zip(R, R[1:]):
        for i in range(3): face(m, [a[i], b[i], b[i + 1], a[i + 1]], (0, -.1, 1), [Z.uv('black', .5, .5)] * 4)


def flightdeck(m, body, dials, w, h, yp, zp, zf, zs, yb, yn, zn, xs, over, side, fans=False):
    """дошка w x h нижнім краєм у (yp, zp), козирок і полиця до носа (yn, zn), пульт, штурвали, педалі, крісла (подушка на zs), бокові пульти, стельовий щиток.
    zf - підлога кабіни, yb - перегородка, over = (y0, z0, y1, z1, півширина), side - зовнішній край бокових пультів"""
    lo = Z.LOW; lean = -.12; yt, zt = yp + math.sin(-lean) * h, zp + h * math.cos(lean); hw = min(side, w / 2 + .12); b = Mesh(); board(b, 'panel', w, h, dials, back='black'); m.tris += moved(b, 0, yp, zp, pitch=lean).tris
    box(m, -w / 2 - .05, w / 2 + .05, yt - .12, yt + .03, zt + .012, zt + .046, 'black', .004 if lo else .015); glareshield(m, body, yt, zt + .044, yn, zn, w / 2 + .05)
    face(m, [(-hw, yp + .05, zf), (hw, yp + .05, zf), (hw, yb, zf), (-hw, yb, zf)], (0, 0, 1), [Z.uv('floor', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]); box(m, -hw, hw, yp + .06, yp + .09, zf, zp + .05, 'dark', .004)
    for x in (-xs, xs): chair(m, x, yp - .62, zs, .46, .44, .70, .16)
    d = .78; za, zb = zp - .01, zs + .02; y0, y1 = yp - .01, yp - d; P = [(-.21, y0, za), (.21, y0, za), (.21, y1, zb), (-.21, y1, zb)]; n = np.array([0, za - zb, d]); n = np.array([0, -n[1], n[2]]) / np.linalg.norm(n)       # пульт між кріслами
    face(m, P, n, [Z.uv('console', *u) for u in ((0, 1), (1, 1), (1, 0), (0, 0))]); face(m, [P[3], P[2], (.21, y1, zf), (-.21, y1, zf)], (0, -1, 0), [Z.uv('teal', .5, .5)] * 4)
    for s in (-1, 1): face(m, [(s * .21, y0, za), (s * .21, y1, zb), (s * .21, y1, zf), (s * .21, y0, zf)], (s, 0, 0), [Z.uv('teal', *u) for u in ((0, 1), (1, 1), (1, 0), (0, 0))])
    for s in (-1, 1): a, c = sorted((s * side, s * (side - .24))); box(m, a, c, yp - .06, yb + .30, zp - .16, zp - .04, 'teal', .01)
    y2, z2, y3, z3, o = over; face(m, [(-o, y2, z2), (o, y2, z2), (o, y3, z3), (-o, y3, z3)], (0, (z3 - z2), -(y2 - y3)), [Z.uv('over', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    for A, B, nn in (((-o, y2, z2), (o, y2, z2), (0, 1, 0)), ((-o, y2, z2), (-o, y3, z3), (-1, 0, 0)), ((o, y2, z2), (o, y3, z3), (1, 0, 0)), ((-o, y3, z3), (o, y3, z3), (0, -1, 0))): face(m, [A, B, (B[0], B[1], B[2] + .06), (A[0], A[1], A[2] + .06)], nn, [Z.uv('teal', .5, .5)] * 4)
    if lo: return
    box(m, -.29, .29, yt - .10, yt + .10, zt + .044, zt + .124, 'black', .01); tile(m, [(-.28, yt - .102, zt + .050), (.28, yt - .102, zt + .050), (.28, yt - .102, zt + .118), (-.28, yt - .102, zt + .118)], (0, -1, 0), 'radio')
    for x in (-xs, xs): yoke(m, x, yp - .30, zf, zp + .10); pedals(m, x, yp - .06, zf, .10)
    q = lambda v: (yp - .01 - d * v, za + (zb - za) * v)
    for x, k in ((-.059, 'lred'), (-.025, 'grip'), (.025, 'grip'), (.059, 'lred')): Y, H = q(.17); pipe(m, [(x, Y, H), (x, Y - .02, H + .11)], .006, 'steel', 6); turn(m, [(0, -.016), (.013, -.011), (.015, 0), (.013, .011), (0, .016)], k, (x, Y - .022, H + .118), (1, 0, 0), 12, 50)       # РУД
    for s in (-1, 1): Y, H = q(.19); turn(m, [(.0, -.012), (.085, -.012), (.085, .012), (0, .012)], 'black', (s * .19, Y, H - .035), (1, 0, 0), 22, 20)                                 # штурвальчики тримера
    pipe(m, [(0, yt + .06, zt + .10), (0, yt + .30, zt + .22)], .010, 'steel', 6)                                                                                                          # компас на стійці скла
    if fans:
        for s in (-1, 1):
            c = np.array([s * .40, y2 + .04, z2 - .12]); pipe(m, [(c[0], c[1] + .02, z2 + .02), tuple(c + (0, .03, 0))], .007, 'steel', 6); turn(m, [(0, -.05), (.032, -.045), (.036, 0), (.02, .02), (0, .022)], 'black', c + (0, .02, 0), (0, -1, 0), 14, 50); blades(m, c + (0, -.012, 0), -1, 3, .012, .095, .075, .5, .9, 'grip')
