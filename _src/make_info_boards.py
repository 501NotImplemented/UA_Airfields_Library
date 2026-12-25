"""Інформаційні стенди малих аеродромів: signs/notice_board_roofed (дерев'яна дошка оголошень під двосхилим дашком), signs/airfield_plan_board (щит зі схемою на сталевих стояках).

Узагальнені вироби, не за фото конкретного аеродрому. Схема умовна: ґрунтова смуга, стоянки, ангари, без назв і розмірів; текст на аркушах нечитабельний навмисно.
Осі: x праворуч, y вперед, z вгору; лице на південь (-y). Запуск: python make_info_boards.py [тека виводу]"""
import math

import numpy as np
from PIL import ImageFont

import make_skp11 as Z
from asset_kit import Kit, MOSS, face, put
from make_stand_equipment import bolt, box, pipe

K = Kit('info_boards', {'cork': (0, 0, 900, 520), 'plan': (900, 0, 1148, 720), 'back': (0, 520, 900, 200), 'timber': (0, 720, 1024, 72), 'dark': (0, 792, 1024, 72), 'steel': (0, 864, 1024, 40), 'roof': (1024, 720, 640, 304), 'head': (1664, 720, 384, 72), 'galv': (1664, 792, 256, 192),
                        'glass': (0, 904, 64, 64), 'conc': (64, 904, 160, 112), 'black': (224, 904, 48, 48)}, 2048, 1024, ('timber', 'dark', 'steel'), 61)
F = lambda s: ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf', s)


def sheet(d, x, y, w, h, rng, kind):
    """аркуш із рядками-рисками: здалеку читається як оголошення, зблизька тексту немає"""
    c = [(226, 224, 214), (222, 216, 190), (206, 216, 220)][rng.integers(3)]; d.rectangle([x + 2, y + 3, x + w + 2, y + h + 3], fill=(112, 92, 66)); d.rectangle([x, y, x + w, y + h], fill=c); ink = (84, 86, 92)
    if kind == 'table':
        for i in range(8): d.line([x + 8, y + 24 + i * (h - 34) / 7, x + w - 8, y + 24 + i * (h - 34) / 7], fill=ink)
        for u in (0, .22, .6, 1): d.line([x + 8 + u * (w - 16), y + 24, x + 8 + u * (w - 16), y + h - 10], fill=ink)
    t = y + 11; d.rectangle([x + w * .25, t - 3, x + w * .75, t + 3], fill=(60, 62, 70))
    if kind == 'photo': d.rectangle([x + 9, y + 22, x + w - 9, y + h * .58], fill=(112, 142, 160)); d.polygon([(x + 9, y + h * .58), (x + 9, y + h * .48), (x + w * .5, y + h * .42), (x + w - 9, y + h * .5), (x + w - 9, y + h * .58)], fill=(104, 122, 78)); t = y + h * .58
    if kind != 'table':
        while t + 14 < y + h - 6:
            t += 8; a = x + 10
            while a < x + w - 14: l = rng.integers(5, 17); d.line([a, t, min(a + l, x + w - 10), t], fill=ink, width=2); a += l + 4
    if kind == 'table':
        for i in range(7):
            for u in (.05, .28, .66): q = y + 24 + (i + .5) * (h - 34) / 7; d.line([x + 8 + u * (w - 16), q, x + 8 + (u + rng.uniform(.08, .26)) * (w - 16), q], fill=ink, width=2)
    for px in (x + 6, x + w - 6): p = [(176, 40, 34), (40, 84, 150), (206, 170, 40)][rng.integers(3)]; d.ellipse([px - 3, y + 3, px + 3, y + 9], fill=p)


def scheme(d, w, h):
    """умовна схема летовища: поле, смуга, кола, перон, ангари, дорога, ліс, стрілка на північ"""
    W, G, L = (226, 228, 224), (96, 128, 84), (126, 152, 106); d.rectangle([12, 12, w - 13, h - 13], outline=W, width=5); d.text((w / 2, 66), 'СХЕМА АЕРОДРОМУ', font=F(70), fill=W, anchor='mm')
    x0, y0, x1, y1 = 44, 122, w - 330, h - 46; d.rectangle([x0, y0, x1, y1], fill=G); c, s = math.cos(-.22), math.sin(-.22); cx, cy = (x0 + x1) / 2 + 6, (y0 + y1) / 2 - 34; P = lambda a, b: (cx + a * c - b * s, cy + a * s + b * c); R = lambda a0, a1, b0, b1: [P(a0, b0), P(a1, b0), P(a1, b1), P(a0, b1)]
    d.polygon(R(-346, 346, -120, 128), fill=L); d.polygon(R(-300, 300, -46, 18), fill=(172, 186, 140), outline=W)
    for a in range(-300, 301, 60):
        for b in (-46, 18): q = P(a, b); d.ellipse([q[0] - 4, q[1] - 4, q[0] + 4, q[1] + 4], fill=W)
    for a in (-272, 252): d.polygon(R(a, a + 20, -20, -8), fill=W)
    d.line([P(-130, 18), P(-130, 92), P(120, 92), P(120, 18)], fill=(214, 196, 120), width=7, joint='curve'); d.polygon(R(-90, 96, 100, 142), fill=(158, 160, 158), outline=W)
    for i in range(5): q = P(-70 + i * 36, 121); d.line([q[0] - 10, q[1], q[0] + 10, q[1]], fill=W, width=4); d.line([q[0], q[1] - 11, q[0], q[1] + 9], fill=W, width=3)
    for a in (-84, -18, 48): d.polygon(R(a, a + 48, 156, 188), fill=(150, 70, 54), outline=W)
    d.line([P(-346, 214), P(80, 208), P(346, 226)], fill=(196, 196, 190), width=11, joint='curve'); rng = np.random.default_rng(4)
    for _ in range(150): a, b = rng.uniform(x0 + 8, x1 - 8), rng.uniform(y0 + 8, y1 - 8); u = (a - cx) * c + (b - cy) * s; v = -(a - cx) * s + (b - cy) * c; d.ellipse([a - 8, b - 8, a + 8, b + 8], fill=(62, 94, 58)) if v < -140 or (v > 240) else None
    nx, ny = x1 - 44, y0 + 62; d.polygon([(nx, ny - 42), (nx - 14, ny + 18), (nx, ny + 6), (nx + 14, ny + 18)], fill=W); d.text((nx, ny + 38), 'Пн', font=F(28), fill=W, anchor='mm')
    for i, (c_, t) in enumerate((((172, 186, 140), 'злітна смуга'), ((214, 196, 120), 'руління'), ((158, 160, 158), 'стоянки'), ((150, 70, 54), 'ангари'), ((196, 196, 190), 'дорога'))):
        y = y0 + 34 + i * 62; d.rectangle([x1 + 30, y - 15, x1 + 72, y + 15], fill=c_, outline=W, width=2); d.text((x1 + 88, y), t, font=F(31), fill=W, anchor='lm')


def textures():
    K.fill('cork', (166, 128, 84), 22, 0, .07, .04); K.blend('cork', np.clip(K.n('cork', 1.6) - .9, 0, 1) * .5, (104, 76, 48)); rng = np.random.default_rng(8); A = [(26, 26, 150, 212, 'text'), (200, 34, 232, 166, 'table'), (458, 24, 154, 216, 'photo'), (640, 30, 226, 160, 'text'), (36, 268, 210, 150, 'table'), (276, 232, 148, 206, 'photo'), (452, 270, 150, 212, 'text'), (630, 222, 110, 150, 'text'), (756, 220, 116, 160, 'text'), (636, 398, 226, 96, 'table')]
    K.draw('cork', lambda d, w, h: [sheet(d, *a[:4], rng, a[4]) for a in A])
    K.wood('timber', (134, 104, 70), 1, gloss=40); K.wood('dark', (92, 68, 46), 1, gloss=44); K.wood('back', (120, 96, 68), 5); K.paint('steel', (98, 104, 106), 2.2, .1, 90, 60); K.paint('plan', (36, 74, 122), 2.9, .05, 105, 0, .10); K.draw('plan', scheme); K.paint('galv', (150, 154, 154), 2.4, .12, 95, 110)
    K.corrugated('roof', (112, 48, 38), 14, 2.5, 80, 30, amp=2.6); K.blend('roof', np.clip(K.n('roof', 14) * .4 - .25, 0, .5), MOSS); K.paint('head', (92, 68, 46), 4, .02, 60); K.draw('head', lambda d, w, h: d.text((w / 2, h / 2 + 1), 'ІНФОРМАЦІЯ', font=F(54), fill=(232, 226, 206), anchor='mm'))
    K.concrete('conc', (146, 143, 134), .4); K.fill('black', (34, 34, 35), 60); K.fill('glass', (176, 196, 200), 232, 0, .02, .06); K.cut(K.alpha, 'glass')[:] = 34; K.save()


def panel(m, x0, x1, y, z0, z1, reg, s=-1): face(m, [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], (0, s, 0), [Z.uv(reg, u if s < 0 else 1 - u, v) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))])


def notice(m):
    X, z0, z1 = .90, .95, 1.99
    for s in (-1, 1):
        box(m, s * 1.02 - .06, s * 1.02 + .06, -.06, .06, -.3, 2.30, 'timber', .010); box(m, s * 1.02 - .05, s * 1.02 + .05, -.44, .44, 2.28, 2.37, 'timber', .008)      # стовп і поперечина під дах
        for q in (-1, 1): put(m, box, -.035, .035, -.30, .30, -.03, .03, 'timber', .006, at=(s * 1.02, q * .215, 2.10), pitch=q * .83)      # укосини
        put(m, box, -.045, .045, -.045, .045, 0, .17, 'timber', .006, at=(s * 1.02, 0, 2.36))
        bolt(m, (s * 1.02, -.066, z0 + .06), (0, -1, 0)); bolt(m, (s * 1.02, -.066, z1 - .06), (0, -1, 0))
    for a, b in ((z0 - .05, z0 + .05), (z1 - .05, z1 + .05)): box(m, -.97, .97, -.062, .052, a, b, 'dark', .008)
    for s in (-1, 1): box(m, s * .915 - .045, s * .915 + .045, -.060, .050, z0 + .04, z1 - .04, 'dark', .008)
    panel(m, -X, X, -.012, z0 + .03, z1 - .03, 'cork'); panel(m, -X, X, .022, z0 + .03, z1 - .03, 'back', 1); box(m, -.015, .015, -.060, -.040, z0 + .04, z1 - .04, 'dark', .004)      # середник шибок
    box(m, -.50, .50, -.085, -.050, 2.06, 2.27, 'dark', .006); panel(m, -.48, .48, -.0865, 2.08, 2.25, 'head'); box(m, -.97, .97, -.048, .048, 2.12, 2.22, 'timber', .006)
    e, r, zt, hw = .52, 1.28, 2.585, math.hypot(.52, .25)      # двосхилий дах: конька zt, схил до e
    for s in (-1, 1):
        n = np.array((0, s * .25, .52)) / hw; A, B = np.array((0, 0, zt)), np.array((0, s * e, zt - .25))
        for u0, u1 in ((-r, 0), (0, r)):
            P = [(u0, *B[1:]), (u1, *B[1:]), (u1, *A[1:]), (u0, *A[1:])]; U = [Z.uv('roof', a, b) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]; face(m, P, n, U); face(m, [np.array(p) - n * .012 for p in P], -n, U)
        face(m, [(-r, *B[1:]), (r, *B[1:]), (r, *(B - n * .012)[1:]), (-r, *(B - n * .012)[1:])], (0, s, 0), [Z.uv('steel', *q) for q in ((0, 0), (.6, 0), (.6, 1), (0, 1))])
        for y in (.46, .16): q = A + (B - A) * y / e - n * .035; put(m, box, -r + .03, r - .03, -.03, .03, -.022, .022, 'timber', .005, at=(0, q[1], q[2]), pitch=-s * math.atan2(.25, .52))      # лати
        for x in (-r, r): q = (A + B) / 2 - n * .03; put(m, box, -.014, .014, -hw / 2 - .01, hw / 2 + .01, -.05, .045, 'dark', .004, at=(x, q[1], q[2]), pitch=-s * math.atan2(.25, .52))      # вітрові дошки
    pipe(m, [(-r - .01, 0, zt - .002), (r + .01, 0, zt - .002)], .032, 'steel', 10)
    for s in (-1, 1): box(m, s * 1.02 - .13, s * 1.02 + .13, -.13, .13, -.1, .035, 'conc', .012)


def panes(g):
    for a, b in ((-.872, -.015), (.015, .872)):
        for s in (-1, 1): panel(g, a, b, -.046, .99, 1.95, 'glass', s)


def plan(m):
    W, z0, z1 = 1.15, .85, 2.28
    for s in (-1, 1):
        pipe(m, [(s * .82, .035, -.3), (s * .82, .035, 2.36)], .030, 'steel', 14); pipe(m, [(s * .82, .035, 1.55), (s * .82, .74, -.02)], .020, 'steel', 10)      # стояк і підкіс
        pipe(m, [(s * .82, .035, 2.355), (s * .82, .035, 2.372)], .034, 'black', 14); box(m, s * .82 - .12, s * .82 + .12, -.085, .155, -.1, .03, 'conc', .012); box(m, s * .82 - .09, s * .82 + .09, .66, .84, -.1, .02, 'conc', .010)
        for z in (1.08, 2.05): box(m, s * .82 - .05, s * .82 + .05, -.004, .074, z - .02, z + .02, 'steel', .004); bolt(m, (s * .82 - .04, -.034, z), (0, -1, 0), .010); bolt(m, (s * .82 + .04, -.034, z), (0, -1, 0), .010)
    for z in (1.08, 2.05): box(m, -W + .03, W - .03, -.026, .002, z - .022, z + .022, 'steel', .004)
    panel(m, -W, W, -.030, z0, z1, 'plan'); panel(m, -W, W, -.026, z0, z1, 'galv', 1)
    for a, b, c, d in ((-W - .012, W + .012, z0 - .014, z0 + .016), (-W - .012, W + .012, z1 - .016, z1 + .014), (-W - .014, -W + .016, z0, z1), (W - .016, W + .014, z0, z1)): box(m, a, b, -.044, -.008, c, d, 'steel', .005)


if __name__ == '__main__':
    textures(); K.export('signs/notice_board_roofed', notice, ((False, 0, 90), (True, 90, 700)), glass=panes); K.export('signs/airfield_plan_board', plan, ((False, 0, 90), (True, 90, 700)))
