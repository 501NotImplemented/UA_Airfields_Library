"""УАЗ-452 і машини на ньому: vehicles/uaz452_green, uaz452_blue, uaz452_follow_me (шахівниця, табло) і uaz452_airstair (самохідний трап).

Основа: «UAZ 452» автора zhe_kan, CC BY 4.0, https://sketchfab.com/3d-models/none-7d032b2a497d47e9aa3759520c76b8b9
Зміни: без номерних знаків; спрощено (шини з 79 тис. трикутників), текстури перепечено в один атлас, нові кольори; масштаб зменшено на 4,5 % до паспортного; у трапа кузов обрізано за кабіною.
Трап узагальнений, на кшталт ТПС-22: вільних фото й розмірів справжнього не знайдено, тож марш, висота площадки 2,75 м і рама - припущення.
Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_uaz452.py prep робоча_тека модель.glb тека_текстур_джерела   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_uaz452.py paint робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[4 if ARGS[0] == 'prep' else 2:]
import numpy as np
from PIL import Image, ImageFont

import make_skp11 as Z
import sf_aircraft as A
from asset_kit import Kit, Mesh, face, sheet, turn, wall
from library_paths import object_path, texture_path
from make_stand_equipment import box, pipe
from tileable import normal_map
from xpobj import write_obj8

WHITE, BLUE, YEL, BLACK, GREEN = (222, 222, 214), (44, 98, 150), (238, 184, 18), (30, 30, 29), (88, 97, 68)
# ліва половина атласу - запечений УАЗ, права - фарби й деталі генератора
K = Kit('uaz452_special', {'uaz': (0, 0, 2048, 2048), 'deck': (2048, 0, 1024, 1024), 'tread': (3072, 0, 1024, 512), 'panel': (3072, 512, 512, 512), 'sign': (2048, 1024, 1024, 256), 'canvas': (3584, 512, 256, 256), 'win': (3584, 768, 256, 128), 'rubber': (3840, 512, 64, 64), 'lred': (3904, 512, 64, 64), 'amber': (3968, 512, 64, 64),
                           'dark': (4032, 512, 64, 64), 'haz': (3840, 576, 256, 64), 'steel': (2048, 1280, 1024, 64), 'white': (2048, 1344, 1024, 64), 'blue': (2048, 1408, 1024, 64), 'black': (2048, 1472, 1024, 64), 'yellow': (2048, 1536, 1024, 64), 'zinc': (2048, 1600, 1024, 64)},
        4096, 2048, ('steel', 'white', 'blue', 'black', 'yellow', 'zinc'), 21)
CUT = .48                                                                                    # площина зрізу кузова за дверима кабіни


def prep(work, glb, tex):
    a = A.arr(os.path.join(tex, 'tex_Image_0.png')); rr, ok = A.relief(a, [(196, 208, 202), (112, 152, 172), (140, 132, 124), (160, 150, 140)], [], 90); f = A.write(np.where(ok[..., None], rr, a), os.path.join(work, 'skin.png')); print('кузов', ok.mean().round(3))
    A.config(work, glb, {'Paint_body': f, 'Paint_body.001': f}, ['Object_53'], turn=180, glass=[['Windows', 426]], far=5000, far_skin=.5,
             parts=[['skin', ['Paint_body', 'Paint_body.001'], 9000, 1], ['trim', ['Pain_bump', 'Blackback', 'Chrome', 'Plastic', 'Mirror', 'Light', 'Paint_body_2'], 9000, .7], ['wheels', ['Tire', 'Rim.001', 'Interior_2.001', 'Blackback.001'], 8000, .6], ['cabin', ['Interior_%d' % k for k in range(1, 7)] + ['Interior_1.001'], 5000, .6]])


# ---------------------------------------------------------------- фарба
def colours(B, v):
    """повний колір машини: кузов, диски в тон, бруд по низу"""
    soft = lambda d, w=.004: np.clip(.5 + d / w, 0, 1)[..., None]; low = soft(1.492 - B.z); tone = np.zeros_like(B.base)
    if v == 'green': tone[:] = GREEN; rim = (74, 82, 58)
    elif v == 'blue': tone[:] = np.array(WHITE) * (1 - low) + np.array(BLUE) * low; rim = (196, 198, 192)
    else:
        tone[:] = YEL; rim = (40, 40, 39); u = np.where(np.abs(B.nx) > .6, B.y, B.x); c = .20; q = (np.floor(u / c) + np.floor((B.z - .99) / c)) % 2 > 0; tone[q & (B.z > .99) & (B.z < 1.39) & (np.abs(B.nz) < .7)] = BLACK
        c = .34; roof = (B.nz > .6) & (B.z > 1.95); tone[roof & ((np.floor(B.x / c + .5) + np.floor(B.y / c)) % 2 > 0)] = BLACK
    rgb = B.skin_rgb(tone, 1.0, .03); b = B.base; disc = B.cover & ~B.skin & (B.z < .85) & (b[..., 2] > b[..., 0] * 1.10) & (b.mean(2) > 60); rgb[disc] = np.array(rim) * (b[disc].mean(1) / np.median(b[disc].mean(1)))[:, None]
    g = np.clip((.95 - B.z) * 1.1, 0, .55) * np.clip(.8 + .5 * A.M.noise3(B.pos.reshape(-1, 3).astype(np.float32), .01, (.3, .3, .2), 3).reshape(B.z.shape), .3, 1.4) * B.cover; g = np.clip(g, 0, .6)[..., None] * .6; return rgb * (1 - g) + np.array((122, 110, 90)) * g


def textures(B, image):
    for k, c, r, me in (('steel', (112, 111, 106), 1.6, 110), ('white', WHITE, 2.0, 0), ('blue', BLUE, 2.0, 0), ('black', (34, 34, 33), 2.4, 0), ('yellow', YEL, 2.1, 0), ('zinc', (158, 160, 158), 2.1, 120)): K.paint(k, c, r, .08, 95, me)
    K.paint('deck', (96, 100, 98), 1.5, .16, 60, 60); K.paint('tread', (92, 92, 88), 1.5, .16, 55, 70)
    for k, st in (('deck', 24), ('tread', 24)):                                              # рифлений лист: ялинка
        s = K.cut(K.rel, k); h, w = s.shape; y, x = np.mgrid[0:h, 0:w]; a = ((x // st + y // st) % 2).astype(bool); u, v = (x % st) / st - .5, (y % st) / st - .5; e = np.where(a, np.hypot((u + v) * 1.2, (u - v) * 3.2), np.hypot((u - v) * 1.2, (u + v) * 3.2)); d = np.clip(1.6 - e * 2.4, 0, 1); s += d * 2.2; K.cut(K.rgb, k)[:] *= (1 + .16 * d)[..., None]
    K.paint('panel', WHITE, 2.1, .08, 110, 0, .12); K.lines('panel', (.02, .97), (.02, .97), 2, .8, 1.2, 18); K.fill('canvas', (46, 62, 88), 25, 0, .06, .08); K.cut(K.rel, 'canvas')[:] += np.sin(np.arange(256) / 256 * 2 * np.pi * 9)[None] * 2.4
    K.fill('rubber', (30, 30, 29), 25); K.fill('win', (44, 54, 60), 235); K.fill('dark', (16, 16, 15), 12); K.fill('lred', (160, 24, 18), 200); K.fill('amber', (226, 120, 16), 215); K.paint('haz', YEL, 2.4, .08, 90); s = K.cut(K.rgb, 'haz'); y, x = np.mgrid[0:64, 0:256]; s[((x + y) // 32) % 2 == 0] = BLACK
    K.paint('sign', YEL, 2.8, .04, 110)
    def text(d, w, h): f = ImageFont.truetype('arialbd.ttf', 148); d.rectangle([8, 8, w - 9, h - 9], outline=BLACK, width=8); b = d.textbbox((0, 0), 'FOLLOW ME', font=f); d.text(((w - b[2] - b[0]) / 2, (h - b[3] - b[1]) / 2), 'FOLLOW ME', font=f, fill=BLACK)
    K.draw('sign', text); nm = np.asarray(normal_map(K.rel, K.gloss, 0)).copy(); nm[..., 2] = K.metal.clip(0, 255); nm[:, :2048] = np.asarray(image); Image.fromarray(nm, 'RGBA').save(texture_path('uaz452_special_NML.png'), compress_level=9)


def special(B, name, rgb):
    """повний аркуш: запечена машина ліворуч, фарби праворуч"""
    im = np.concatenate([K.rgb, K.alpha[..., None]], 2).clip(0, 255).astype(np.uint8); im[:, :2048] = np.asarray(A.color_image(B, rgb)); Image.fromarray(im, 'RGBA').save(texture_path(name + '.png'), compress_level=9)


# ---------------------------------------------------------------- геометрія
def clip(t, y0):
    """трикутники (n, 3, 8) з боку y > y0; розрізані ділить навпіл. Повертає їх і точки зрізу"""
    out, edge = [], []
    for q in t:
        a = q[:, 1] > y0
        if a.all(): out.append(q); continue
        if not a.any(): continue
        P = []
        for i in range(3):
            u, v = q[i], q[(i + 1) % 3]
            if a[i]: P.append(u)
            if a[i] != a[(i + 1) % 3]: w = u + (v - u) * (y0 - u[1]) / (v[1] - u[1]); P.append(w); edge.append(w[:3])
        out += [np.array([P[0], P[i], P[i + 1]]) for i in range(1, len(P) - 1)]
    return np.array(out).reshape(-1, 3, 8), np.array(edge).reshape(-1, 3)


def cab(B, t):
    """лишаються кабіна, рама й колеса: кузов за площиною CUT зрізано"""
    c = t.mean(1); i = np.clip(((1 - c[:, 7]) * B.N).astype(int), 0, B.N - 1), np.clip((c[:, 6] * B.N).astype(int), 0, B.N - 1); skin = B.skin[i]; wheel = (np.abs(c[:, 0]) > .55) & (np.minimum(np.hypot(c[:, 1] - 1.29, c[:, 2] - .4), np.hypot(c[:, 1] + 1.19, c[:, 2] - .4)) < .44); keep = (wheel & ~skin) | (~skin & (c[:, 2] < .74) & (c[:, 1] > -2.0) & ((c[:, 1] > CUT) | (np.abs(c[:, 0]) < .62))); cutme, e = clip(t[~keep], CUT); _, es = clip(t[skin], CUT); return np.concatenate([t[keep], cutme]), es


def hull(P):
    P = sorted(set(map(tuple, np.round(P, 4))))
    def half(Q):
        h = []
        for p in Q:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0: h.pop()
            h.append(p)
        return h[:-1]
    return half(P) + half(P[::-1])


def beacon(m, x, y, z):
    turn(m, [(.075, 0), (.075, .03), (.06, .035)], 'black', (x, y, z), n=20); turn(m, [(.058, .03), (.062, .05), (.058, .13), (.035, .16), (0, .165)], 'amber', (x, y, z), n=20, hard=50)


def board(m):
    """табло на даху, обличчям назад і вперед, два маячки"""
    y, z0, h, w = -1.48, 2.20, .36, .72
    for n, s in (((0, -1, 0), 1), ((0, 1, 0), -1)): face(m, [(-w * s, y - .035 * s, z0), (w * s, y - .035 * s, z0), (w * s, y - .035 * s, z0 + h), (-w * s, y - .035 * s, z0 + h)], n, [Z.uv('sign', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    for a, b, c, d in ((-w - .02, w + .02, z0 - .02, z0), (-w - .02, w + .02, z0 + h, z0 + h + .02), (-w - .02, -w, z0, z0 + h), (w, w + .02, z0, z0 + h)): box(m, a, b, y - .045, y + .045, c, d, 'black', .004)
    for s in (-1, 1): box(m, s * .5 - .02, s * .5 + .02, y - .03, y + .03, 2.00, z0, 'steel', .004); pipe(m, [(s * .5, y + .03, z0 + h * .7), (s * .5, y + .42, 2.05)], .010, 'steel', 8)
    for x in (-.78, .78): box(m, x - .015, x + .015, .98, 1.02, 2.00, 2.10, 'steel', .003)
    box(m, -.84, .84, .965, 1.035, 2.10, 2.135, 'black', .006)
    for x in (-.62, .62): beacon(m, x, 1.0, 2.135)


def airstair(m, es):
    """платформа, марш на 11 сходинок і площадка над кабіною"""
    H = hull(es[:, [0, 2]]); c = (0., 1.2)                                                    # задня стінка кабіни за обводом зрізу
    for a, b in zip(H, H[1:] + H[:1]): Z.add_tri(m, [(c[0], CUT, c[1]), (a[0], CUT, a[1]), (b[0], CUT, b[1])], [(0, -1, 0)] * 3, [Z.uv('panel', .5 + p[0] / 2.3, (p[1] - .4) / 1.9) for p in (c, a, b)])
    box(m, -.50, .50, CUT - .02, CUT, 1.50, 1.90, 'black', .008); face(m, [(-.46, CUT - .022, 1.54), (.46, CUT - .022, 1.54), (.46, CUT - .022, 1.86), (-.46, CUT - .022, 1.86)], (0, -1, 0), [Z.uv('win', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    # лонжерони, поперечки й настил
    for s in (-1, 1): box(m, s * .40 - .035, s * .40 + .035, -2.45, .70, .60, .74, 'black', .008)
    for y in (-2.40, -1.75, -.75, .10): box(m, -.92, .92, y - .04, y + .04, .74, .80, 'black', .006)
    wall(m, (-.96, -2.45, .845), (1, 0, 0), 1.92, CUT + 2.40, 'deck', (2.0, 2.95), dv=(0, 1, 0)); box(m, -.96, .96, -2.45, CUT - .05, .80, .842, 'blue', .006)
    for s in (-1, 1):
        box(m, s * .72, s * .94, -.72, .36, .42, .78, 'blue', .02); box(m, s * .935, s * .947, -.30, -.06, .56, .62, 'steel', .003)      # ящики під настилом
        P = [(-1.76, .66), (-1.62, .79), (-.88, .79), (-.74, .66)]                              # крила задніх коліс
        for (a, b), (d, e) in zip(P, P[1:]): sheet(m, [(s * .60, a, b), (s * .97, a, b), (s * .97, d, e), (s * .60, d, e)], (0, b - e, d - a), 'black', .006)
        box(m, s * .55 - .09, s * .55 + .30 * s + .09, -2.50, -2.46, .64, .74, 'black', .004); box(m, s * .72 - .07, s * .72 + .07, -2.515, -2.495, .655, .725, 'lred', .004)
        for y in (-2.10, .22): box(m, s * .84 - .045, s * .84 + .045, y - .045, y + .045, .28, .80, 'blue', .006); pipe(m, [(s * .84, y, .03), (s * .84, y, .30)], .028, 'zinc', 12); turn(m, [(.10, 0), (.10, .02), (.04, .04)], 'black', (s * .84, y, .01), n=18)      # опори
    y0, z0, y1, z1, n = -3.10, .25, .50, 2.75, 11; w = .52; R, T = (z1 - z0) / n, (y1 - y0) / n; d = np.array([0, y1 - y0, z1 - z0]); L = np.linalg.norm(d); d /= L; u = np.array([0, -d[2], d[1]])
    a, b = np.array([0, y0 - .10, z0 - R * .75]), np.array([0, y1, z1 - R * .55])
    for s in (-1, 1):                                                                        # косоури: лист з полицями
        x = np.array([s * (w + .03), 0, 0]); e = u * .13; sheet(m, [tuple(x + p) for p in (a - e, b - e, b + e, a + e)], (s, 0, 0), 'panel', .012, ((0, 0), (1, 0), (1, 1), (0, 1)))
        for q in (-e, e): pipe(m, [tuple(x + a + q), tuple(x + b + q)], .022, 'blue', 8)
        if not Z.LOW:
            for k in range(0, n, 2): p = np.array([s * (w + .045), y0 + T * (k + .5), z0 + R * k]); box(m, p[0] - .006, p[0] + .006, p[1] - .02, p[1] + .02, p[2] - .08, p[2] + .04, 'steel', .002)
    for k in range(n):
        y, z = y0 + T * k, z0 + R * k; wall(m, (-w, y - .02, z), (1, 0, 0), 2 * w, T + .02, 'tread', (2.0, 1.0), dv=(0, 1, 0), off=(0, k * .37 % .6)); box(m, -w, w, y - .02, y + .02, z - .035, z + .002, 'yellow' if k in (0, n - 1) else 'steel', .004)
        if not Z.LOW: box(m, -w, w, y + T - .02, y + T, z - .03, z - .002, 'steel', .003); face(m, [(-w, y + T, z - .004), (w, y + T, z - .004), (w, y - .02, z - .004), (-w, y - .02, z - .004)], (0, 0, -1), [Z.uv('steel', *q) for q in ((0, .2), (.26, .2), (.26, .8), (0, .8))])
    yp = 2.22; W = w + .10; wall(m, (-W, y1, z1), (1, 0, 0), 2 * W, yp - y1, 'tread', (2.0, 1.0), dv=(0, 1, 0)); box(m, -W, W, y1, yp, z1 - .09, z1 - .004, 'blue', .008); box(m, -W - .04, W + .04, yp, yp + .09, z1 - .12, z1 + .01, 'rubber', .02); box(m, -W, W, y1 - .02, y1 + .02, z1 - .10, z1 + .002, 'yellow', .004)
    for s in (-1, 1):                                                                        # стійки площадки, підкоси, поручні
        xs = s * (w + .03); zl = lambda y: z0 + (y - y0) / (y1 - y0) * (z1 - z0) - .15      # низ косоура
        for y, zt in ((-1.95, None), (-.95, None), (.06, None)): zt = z0 + (y - y0) / (y1 - y0) * (z1 - z0) - .16; box(m, xs - .03, xs + .03, y - .03, y + .03, .84, zt, 'white', .006)
        box(m, xs - .03, xs + .03, .34, .40, .84, z1 - .09, 'white', .006); pipe(m, [(xs, .37, 2.28), (xs, 1.25, z1 - .09)], .030, 'white', 12); pipe(m, [(xs, -.95, .90), (xs, .04, zl(.04))], .018, 'white', 10); pipe(m, [(xs, -1.95, .88), (xs, -.97, zl(-.97))], .018, 'white', 10)
        g = lambda k, h: (s * (w + .03), y0 + T * k, z0 + R * k + h); top = [(s * (w + .03), y0 - .02, z0 - .10), g(-.06, .93), g(n, .95), (s * W, y1 + .20, z1 + 1.02), (s * W, yp - .06, z1 + 1.02), (s * W, yp - .06, z1)]; pipe(m, top, .021, 'zinc', 12, bend=.10)
        pipe(m, [g(.2, .50), g(n, .52), (s * W, y1 + .20, z1 + .55)], .014, 'zinc', 10, bend=.05)
        for k in (2.5, 5, 7.5, 10): pipe(m, [g(k, -.10), g(k, .94)], .016, 'zinc', 10)
        for y in (y1 + .06, y1 + .88): pipe(m, [(s * W, y, z1 - .05), (s * W, y, z1 + 1.00 - (.12 if y < y1 + .2 else 0))], .018, 'zinc', 10)
        sheet(m, [(s * W, y1 + .10, z1 + .06), (s * W, yp - .10, z1 + .06), (s * W, yp - .10, z1 + .93), (s * W, y1 + .10, z1 + .86)], (s, 0, 0), 'panel', .010); face(m, [(s * (W + .0065), y1 + .10, z1 + .38), (s * (W + .0065), yp - .10, z1 + .38), (s * (W + .0065), yp - .10, z1 + .62), (s * (W + .0065), y1 + .10, z1 + .62)], (s, 0, 0), [Z.uv('blue', *q) for q in ((0, .1), (.4, .1), (.4, .9), (0, .9))])
        sheet(m, [(s * W, yp - .06, z1 + .02), (s * (W + .02), yp + .30, z1 + .02), (s * (W + .02), yp + .30, z1 + .96), (s * W, yp - .06, z1 + 1.0)], (s, 0, 0), 'canvas', .012)      # м'які крила до борту літака
        pipe(m, [(s * (W + .02), yp + .31, z1 - .02), (s * (W + .02), yp + .31, z1 + .98)], .018, 'rubber', 10)
        pipe(m, [(s * .28, -1.30, .88), (s * .28, -.72, 1.51)], .045, 'yellow', 14); pipe(m, [(s * .28, -.72, 1.51), (s * .28, -.20, 2.08)], .026, 'zinc', 12)      # гідроциліндри підйому
    pipe(m, [(-w - .03, -.20, 2.08), (w + .03, -.20, 2.08)], .030, 'white', 12); pipe(m, [(-.60, -1.95, 1.0), (.60, -1.95, 1.0)], .025, 'white', 10); beacon(m, .0, .62, 2.055); box(m, -.96, .96, -2.47, -2.45, .80, .85, 'haz', .002)
    if not Z.LOW:
        for s in (-1, 1): pipe(m, [(s * .46, 1.95, z1 - .13), (s * .46, 1.95, z1 - .06)], .05, 'black', 12); pipe(m, [(s * .46, 1.95, z1 - .125), (s * .46, 1.99, z1 - .17)], .045, 'win', 12)      # світильники під площадкою


def mesh(work, B):
    z = {k: np.concatenate([a[..., :3] * .955, a[..., 3:]], 2) for k, a in np.load(os.path.join(work, 'bake', 'mesh.npz')).items()}; z = A.level(z, 0.); z['far'] = A.tidy(z);      # джерело на 5 % більше за паспортні 1,94 x 4,36 м
    A.mesh_out(z, B.N, [('uaz452_green', 'uaz452_green'), ('uaz452_blue', 'uaz452_blue')], 'uaz452_NML', 180, 2000, folder='vehicles'); K.bind(); gu = ((B.N - 36) / B.N / 2, 1 - 32 / B.N)
    half = lambda t: A.mesh(np.concatenate([t[..., :6], t[..., 6:7] / 2, t[..., 7:]], 2)); rev = lambda t: np.concatenate([t[:, ::-1, :3], -t[:, ::-1, 3:6], t[:, ::-1, 6:]], 2)
    for name in ('follow_me', 'airstair'):
        L = []
        for low, a, b, k in ((False, 0, 180, 'near'), (True, 180, 2000, 'far')):
            Z.LOW = low; t, g = z[k], z['glass']
            if name == 'airstair': t, es = cab(B, t); g, _ = clip(g, CUT); es = es if not low else first; first = es
            m = half(t); board(m) if name == 'follow_me' else airstair(m, es); L.append((a, b, [(m, ['ATTR_no_blend\t0.5']), (A.mesh(g if low else np.concatenate([rev(g), g]), gu), ['ATTR_blend'])])); P = np.array([q[0] for r in m.tris for q in r]); print(name, len(m.tris), P.min(0).round(2), P.max(0).round(2))
        Z.LOW = False; write_obj8(object_path('vehicles/uaz452_%s.obj' % name), L, '../../textures/uaz452_%s.png' % name, '../../textures/uaz452_special_NML.png')


def paint(work):
    B = A.Baked(work); c = B.base; steel = B.cover & ~B.skin & (c.min(2) > 175); nm = A.nml_image(B, 120, steel=steel); nm.save(texture_path('uaz452_NML.png'), compress_level=9); C = {v: colours(B, v) for v in ('green', 'blue', 'yellow')}
    A.save(B, 'uaz452_green', C['green']); A.save(B, 'uaz452_blue', C['blue']); textures(B, nm); special(B, 'uaz452_follow_me', C['yellow']); special(B, 'uaz452_airstair', C['blue']); mesh(work, B)


if __name__ == '__main__': prep(*ARGS[1:4]) if ARGS[0] == 'prep' else paint(ARGS[1]) if ARGS[0] == 'paint' else mesh(ARGS[1], A.Baked(ARGS[1]))
