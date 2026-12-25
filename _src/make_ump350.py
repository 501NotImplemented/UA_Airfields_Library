"""Моторний підігрівач УМП-350 на ЗІЛ-131 (vehicles/ump350_*): гріє двигуни й кабіни гарячим повітрям через п'ять брезентових рукавів.

Розміри кузова зняті з бокового фото (база 3350 + 1250 мм дає 54,4 px/м), решта - з фото спереду, ззаду й креслення зі знятим кожухом; лише перегляд, похибка до 5 %.
Стани: ump350_<колір> - похідний, люки рукавів закриті, решітки підняті; ump350_hoses_<колір> - нижня решітка відкинута як кошик, рукави вийняті й складені в ньому.
Припущення: вентилятор під решіткою, укладка рукавів, розміри стулок. Без емблем; напис лише «УМП-350». Кабіна, рама й колеса - make_ac40, дрібні деталі - make_zil131_airfield.
Осі: x праворуч, y уперед, z вгору. Запуск: python make_ump350.py [тека виводу]"""
import math

import numpy as np

import make_zil131_airfield as U
from library_paths import object_path
from xpobj import write_obj8

A, Z, C = U.A, U.Z, U.C
uv, grid, cap, rext, revolve, tube, boxr, flat, rounded = U.uv, U.grid, U.cap, U.rext, U.revolve, U.tube, U.boxr, U.flat, U.rounded
P = U.PAINT; W, ZE, ZR, WR = 1.21, 2.28, 2.56, .84                                          # півширина, злам даху, край і півширина плоскої частини
YB, YF = A.AXR - 1.12, A.AXR + 2.48; YR, ZZ = (YB, YF), (.98, 2.66); HX = [-.92, -.46, 0, .46, .92]; HZ, HR = 2.225, .185
U.GLYPH['5'] = ([[(4, 0), (0, 0), (0, 3), (3, 3), (4, 4), (4, 6), (3, 7), (1, 7), (0, 6), (0, 5.6)]], [(2, 7)])


def prof(y):
    k = float(np.interp(y, [YF - .42, YF], [1, .12])); zb = float(np.interp(y, [A.AXR - .72, A.AXR - .50], [1.00, 1.29]))
    return rounded([(-W, zb), (W, zb), (W, ZE), (W + (WR - W) * k, ZE + (ZR - ZE) * k), (0, ZE + (ZR + .045 - ZE) * k), (-W - (WR - W) * k, ZE + (ZR - ZE) * k), (-W, ZE)], .025, 2 if not Z.LOW else 1)


def slats(m, O, ex, ez, en, w, h, n, hi):
    """секція решітки: рамка з трьох полів і похилі планки; O - центр, ex, ez - у площині, en - назовні"""
    O, ex, ez, en = (np.asarray(v, float) for v in (O, ex, ez, en)); b = .022
    for s in (-1, 1): U.obox(m, O + ez * s * (h / 2 - b), ex * w / 2, ez * b, en * .016, P)
    for x in (-w / 2 + b, -w / 6, w / 6, w / 2 - b): U.obox(m, O + ex * x, ex * b, ez * h / 2, en * .018, P)
    if hi:
        for i in range(n): U.obox(m, O + ez * ((i + .5) / n - .5) * (h - 4 * b), ex * (w / 2 - b), ez * .008 + en * .012, np.cross(ex, ez * .008 + en * .012) / .0144 * .003, P)


def sleeve(m, pts, rad, seg, phase):
    """брезентовий рукав уздовж точок: rad(t) -> (півширина, піввисота), зі складками"""
    Q = [np.array(p, float) for p in pts]; n = 7 if seg > 12 else 2; L = []
    for i in range(len(Q) - 1):                                                               # Catmull-Rom
        a, b, c, d = Q[max(i - 1, 0)], Q[i], Q[i + 1], Q[min(i + 2, len(Q) - 1)]
        for k in range(n + (i == len(Q) - 2)): t = k / n; L.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    e = 18 if seg > 12 else 6; G = []; N = len(L); s = 0.; UV = []
    for i, c in enumerate(L):
        d = L[min(i + 1, N - 1)] - L[max(i - 1, 0)]; d /= np.linalg.norm(d); r = np.cross(d, (0, 0, 1.)) if abs(d[2]) < .93 else np.cross(d, (0, 1., 0)); r /= np.linalg.norm(r); r = r if r[0] > 0 or abs(d[0]) > .8 else -r; v = np.cross(r, d); a, b = rad(i / (N - 1))
        w = lambda q: 1 + (.07 * math.sin(5 * q + i * .9 + phase) + .05 * math.sin(3 * q - i * 1.7 + phase * 2)) * min(1, i / 4) * (seg > 12)
        G.append([c + r * math.cos(q) * a * w(q) + v * math.sin(q) * b * w(q) for q in np.linspace(0, 2 * math.pi, e, endpoint=False)])
    J = {tuple(np.round(p, 6)): (i, j) for i, row in enumerate(G) for j, p in enumerate(row)}
    def f(p, n_, c_): i, j = J.get(tuple(np.round(p, 6)), (0, 0)); return uv('sign', .02 + .96 * i / (N - 1), .02 + .96 * abs(2 * j / e - 1))
    cen = {k: L[i] for k, (i, j) in J.items()}
    grid(m, G, f, close_j=True, nfix=lambda p, n_: n_ if np.dot(n_, p - cen[tuple(np.round(p, 6))]) >= 0 else -n_); cap(m, G[-1], tuple((L[-1] - L[-2]) / np.linalg.norm(L[-1] - L[-2])), f)


def hatch(m, x, hi, open_):
    sg = 28 if hi else 8; O = (x, YB + .004, HZ)
    revolve(m, [(HR + .012, 0), (HR + .012, .030), (HR - .004, .034), (HR - .004, 0)], O, (0, -1, 0), flat(P), sg, caps=False)
    if open_: revolve(m, [(0, .006), (HR - .004, .006)], O, (0, -1, 0), flat('dark'), sg, caps=False, face=1); return
    revolve(m, [(0, .040), (HR - .05, .040), (HR - .045, .044), (HR - .02, .042), (HR - .008, .030)], O, (0, -1, 0), U.make_uv(YR, ZZ), sg, caps=False)
    if hi: boxr(m, x - .022, x + .022, YB - .055, YB, HZ + HR - .025, HZ + HR + .022, 'steel', .005); tube(m, (x - .05, YB - .062, HZ - .06), (x + .05, YB - .062, HZ - .06), .008, 'steel', 8); [tube(m, (x + s * .05, YB - .062, HZ - .06), (x + s * .05, YB - .036, HZ - .06), .008, 'steel', 6) for s in (-1, 1)]


def body(hoses):
    def f(m, seg, uvf):
        hi = seg > 12
        U.loft(m, prof, [YB, A.AXR - .72, A.AXR - .72, A.AXR - .50, A.AXR - .50, 1.6, 2.6, YF - .42, YF - .42, YF], .02, 2 if hi else 1, uvf)
        if hi:
            for s in (-1, 1): boxr(m, s * (W - .01), s * (W + .022), YB + .02, YF - .02, ZE - .035, ZE - .020, P, .004)                   # відлив під дахом
            for y in (YB + .62, YB + 2.30): U.band(m, prof, y - .02, y + .02, .004, uvf)
            for y in (YB + .5, YB + 1.7, YB + 2.8):                                                                                          # засувки кожуха на скосі
                for s in (-1, 1): e = np.array([s * (WR - W), 0, ZR - ZE]); e /= np.linalg.norm(e); n = np.array([s * e[2], 0, -s * e[0]]) * (1 if e[2] * 1 > 0 else -1); n = n if n[2] > 0 else -n; U.obox(m, np.array([s * W, y, ZE]) + e * .13 + n * .012, (0, .045, 0), e * .018, n * .012, 'steel')
        for s, dd in ((1, ((.98, 2.44), (2.62, 3.36))), (-1, ((.98, 2.44), (2.62, 3.36)))):
            for y0, y1 in dd:
                U.door(m, s, [(y0, 1.37), (y1, 1.37), (y1, 2.17), (y0, 2.17)], W, uvf, hi, .03)
                for y, z in (((y0 + .12, 1.62), (y0 + .12, 1.92))): U.latch(m, s, y, z, W + .010, hi)
                for z in (1.50, 2.04) if hi else (): tube(m, (s * (W + .012), y1 + .008, z - .05), (s * (W + .012), y1 + .008, z + .05), .011, P, 8)
            q = [(YB + .07, 1.06), (YB + .34, 1.06), (YB + .46, 1.22), (YB + .46, 1.30), (YB + .07, 1.30)]; U.door(m, s, q, W, uvf, hi, .02, .008)
            if hi:                                                                            # хрестова видавка на нижньому ящику
                for a, b in (((YB + .10, 1.09), (YB + .42, 1.27)), ((YB + .10, 1.27), (YB + .34, 1.09))): tube(m, (s * (W + .008), *a), (s * (W + .008), *b), .009, P, 6)
        revolve(m, [(.0, .075), (.085, .070), (.095, .055), (.095, .035), (.075, .030), (.075, .0)], (-W - .010, 1.80, 1.94), (-1, 0, 0), flat(P), 22 if hi else 7, caps=False, face='out')   # ковпак вихлопу ліворуч
        # задня стінка: решітка перед вентилятором і п'ять люків
        w, z0, z1 = 2.20, 1.24, 1.98; zm = (z0 + z1) / 2; boxr(m, -w / 2, w / 2, YB - .004, YB + .02, z0, z1, 'dark', 0)
        c = (0, YB - .003, zm)
        if hoses:
            revolve(m, [(.35, 0), (.35, .030), (.325, .034), (.325, 0)], c, (0, -1, 0), flat('steel'), 36 if hi else 10, caps=False); revolve(m, [(0, .03), (.09, .028), (.10, 0)], c, (0, -1, 0), flat(P), 20 if hi else 7, caps=False)
            for k in range(8 if hi else 0): a = k * math.pi / 4; e = np.array([math.cos(a), 0, math.sin(a)]); t = np.array([-e[2], 0, e[0]]); U.obox(m, np.array(c) + e * .21 + (0, -.012, 0), e * .115, t * .05 + np.array([0, .009, 0]), (0, .002, 0), 'steel')
        h = (z1 - z0) / 2 - .01
        if not hoses:
            for z in (z0 + h / 2, z1 - h / 2): slats(m, (0, YB - .030, z), (1, 0, 0), (0, 0, 1), (0, -1, 0), w, h, 9, hi)
        else:
            slats(m, (0, YB - .05 - h / 2, z0 + .02), (1, 0, 0), (0, 1, 0), (0, 0, -1), w, h, 9, hi); slats(m, (0, YB - .05 - h, z0 + .03 + h / 2), (1, 0, 0), (0, 0, 1), (0, -1, 0), w, h, 9, hi)
        for s in (-1, 1) if hi else ():
            x = s * (w / 2 + .05); boxr(m, x - .014, x + .014, YB - .035, YB, 1.99, 2.03, 'steel', .004)
            a, b = ((x, YB - .03, 2.0), (s * (w / 2 - .02), YB - .06 - h, z0 + .03 + h)) if hoses else ((x, YB - .03, 2.0), (x, YB - .02, 1.42))
            a, b = np.array(a), np.array(b); n = int(np.linalg.norm(b - a) / .036); d = (b - a) / np.linalg.norm(b - a)
            for k in range(n): p = a + (b - a) * (k + .5) / n; g = np.array([1., 0, 0]) if k % 2 else np.cross(d, (1., 0, 0)); U.obox(m, p, d * .022, g * .011, np.cross(d, g) * .0035, 'steel')
            boxr(m, s * .72 - .03, s * .72 + .03, YB - .06, YB, z0 - .05, z0 + .03, P, .006); revolve(m, [(.028, 0), (.028, .018), (.0, .030)], (s * 1.13, YB, 2.085), (0, -1, 0), flat('red'), 14, caps=False)
        if hi and not hoses:
            for x in (.55, .85): tube(m, (x, YB - .05, 1.90), (x, YB - .10, 1.90), .012, P, 8); tube(m, (x, YB - .10, 1.90), (x, YB - .10, 1.52), .012, P, 8); tube(m, (x, YB - .10, 1.52), (x, YB - .05, 1.52), .012, P, 8)
            tube(m, (.55, YB - .10, 1.52), (.85, YB - .10, 1.52), .012, P, 8)
        for x in HX: hatch(m, x, hi, hoses)
        if hoses:
            for k, x in enumerate(HX):                                                        # рукав виходить із люка, спадає й лягає в кошик
                y, zf = YB - .04 - h / 2, z0 + .05; d = 1 if k % 2 else -1; xf = np.clip(x, -.62, .62); la = .085 + .075 * k
                R = lambda t: (np.interp(t, (0, .12, .45, .6, 1), (HR - .01, HR - .015, .125, .115, .10)), np.interp(t, (0, .12, .45, .6, 1), (HR - .01, HR - .02, .105, .06, .05)))
                sleeve(m, [(x, YB - .01, HZ), (x, YB - .13, HZ - .01), (x + d * .02, YB - .24, HZ - .20), (x * .97, YB - .22, HZ - .55), (xf + d * .05, y + .02, zf + la), (xf + d * .28, y - .02, zf + la + .01), (xf + d * .42, y + .02 * d, zf + la - .01)], R, seg, k * 1.3)
        U.rear_gear(m, seg, YB + .01, .90); boxr(m, -1.10, 1.10, YB + .04, YB + .11, .83, .97, 'chassis', .01)
        for s in (-1, 1):
            boxr(m, s * .42 - .05, s * .42 + .05, YB + .05, YF, 1.02, 1.30, 'chassis', .01); boxr(m, s * .42 - .04, s * .42 + .04, YB + .06, .42, .80, 1.04, 'chassis', .008)
            for y in (2.45, 3.45): tube(m, (s * .46, y, 1.04), (s * 1.05, y, 1.29), .022, 'chassis', 8 if hi else 4)
        boxr(m, -.10, .10, YB - .02, YB + .06, .80, 1.0, 'chassis', .012); tube(m, (0, YB - .02, .90), (0, YB - .10, .90), .03, 'chassis', 10 if hi else 4)
        revolve(m, [(.085, .0), (.085, .025), (.07, .03)], (-.10, 4.85, 2.505), (0, 0, 1), flat('black'), 18 if hi else 6, caps=False); revolve(m, [(.068, .025), (.066, .10), (.05, .135), (.0, .145)], (-.10, 4.85, 2.505), (0, 0, 1), flat('amber'), 18 if hi else 6, caps=False, face='out')
        U.extinguisher(m, -.82, 4.20, 1.86, seg); boxr(m, -.90, -.74, 4.12, 4.265, 1.84, 1.86, 'chassis', .003); U.battery(m, seg, P); U.spare(m, .45, 4.01, 1.63, seg)
    return f


def marks(M, d, rel, pal):
    ink = (34, 40, 96) if pal is PAL['yellow'] or sum(pal['body']) > 330 else (206, 206, 192); L = YF - YB
    M.panel('body', L / 2 - .30, 1.50, .60, .19, U.text('УМП-350', ink, .72)); M.seam('body', rel, [YB + q + s * .016 for q in (.62, 2.30) for s in (-1, 1)])
    if pal is PAL['yellow'] or sum(pal['body']) > 330:                                         # смуги на бампері
        x, y, w, h = A.REG['bumper']
        for k in range(-h, w, 64): d.polygon([(x + max(k, 0), y + h - 1), (x + min(max(k + 32, 0), w - 1), y + h - 1), (x + min(k + 32 + h, w - 1), y), (x + min(max(k + h, 0), w - 1), y)], fill=(176, 38, 32))
    x, y, w, h = A.REG['sign']; r = np.random.default_rng(3); a = np.asarray(M.im.crop((x, y, x + w, y + h)).convert("RGB")).astype(float); Y, X = np.mgrid[0:h, 0:w]   # брезент рукавів
    f = np.sin(X * .22 + np.sin(Y * .09) * 2) * .5 + np.sin(X * .41 + Y * .13) * .3; a[:] = np.array((128, 116, 88)) * (1 + f * .07 + r.normal(0, .03, (h, w)))[..., None]; a *= (1 - .14 * np.clip(np.sin(X * .035 + 1) * np.sin(Y * .06), 0, 1))[..., None]
    from PIL import Image
    M.im.paste(Image.fromarray(np.clip(a, 0, 255).astype('uint8')), (x, y)); rel[y:y + h, x:x + w] += f * 1.6


PAL = {'yellow': {'cab': (212, 146, 22), 'body': (212, 146, 22), 'rim': (214, 158, 26), 'bumper': (226, 226, 220), 'wear': .8}, 'khaki': dict(U.KHAKI)}


def main():
    for v in PAL: A.textures(v, 'ump350', PAL, U.mk(YR, ZZ, marks), YR, ZZ, C.CAB0)
    for st, h in (('', False), ('_hoses', True)):
        near, far = U.build(body(h), YR, ZZ, 24), U.build(body(h), YR, ZZ, 6)
        for v in PAL:
            lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 600, near), (600, 4000, far))]
            write_obj8(object_path('vehicles/ump350%s_%s.obj' % (st, v)), lods, '../../textures/ump350_%s.png' % v, '../../textures/ump350_NML.png'); print('ump350%s_%s' % (st, v), [sum(len(g.tris) for g in q) for q in (near, far)])


if __name__ == '__main__': main()
