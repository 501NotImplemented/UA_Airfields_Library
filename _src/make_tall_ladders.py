"""Високі драбини-вежі на колесах для обслуговування великих літаків (Ту-95, Ан-12, Іл-76).

Джерело - кадри відео https://www.youtube.com/watch?v=BnNjRPUkc9c (Узин, 0:15 і 0:18): велика вежа з нахиленою коробчастою
фермою й зустрічною драбиною на рамі з чотирма колесами, мала - з вертикальною драбиною й майданчиком угорі.
Масштаб від кроку щаблів 0.34 м (6.4 мм на піксель): велика 4.5 м до майданчика, рама 2.9 x 1.0 м; мала 3.5 м, рама 1.4 x 1.4 м.
Похибка розмірів до 10 %. Припущення: поручні великої вежі (верх кадру обрізаний), дальні від глядача боки, щиток без напису.
Обидві стоять самі. Осі: x праворуч, y уперед, z вгору. Запуск: python make_tall_ladders.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw

import make_stand_equipment as S
from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import write_obj8

Z, pipe, box, rungs, bolt = S.Z, S.pipe, S.box, S.rungs, S.bolt
W, H = 1024, 512
REG = {'ochre': (0, 0, 1024, 176), 'red': (0, 180, 1024, 128), 'wood': (0, 312, 1024, 64), 'plate': (0, 380, 256, 128), 'sign': (260, 380, 192, 96),
       'steel': (460, 380, 128, 64), 'dark': (592, 380, 64, 64), 'rubber': (660, 380, 64, 64), 'rim': (728, 380, 64, 64)}
Z.REG, Z.W, Z.H = REG, W, H; S.LONG = ('ochre', 'red', 'wood')
flat, cap, revolve, uv = Z.flat, Z.cap, Z.revolve, Z.uv


def caster(m, x, y, z, r, paint, a=0., spokes=5):
    """поворотне колесо з ободом і спицями на вилці: вісь колеса повернута на кут a, z - низ рами"""
    lo = Z.LOW; c, s = math.cos(a), math.sin(a); ax = np.array([c, s, 0]); fw = np.array([-s, c, 0]); o = np.array([x, y, r]) - fw * .05; sg = 10 if lo else 28
    revolve(m, [(r * .74, -.026), (r * .95, -.026), (r, -.016), (r, .016), (r * .95, .026), (r * .74, .026)], o, ax, flat('rubber'), sg, caps=False)
    revolve(m, [(r * .74, -.026), (r * .74, .026)], o, ax, flat('rim'), sg, caps=False, face='in')
    revolve(m, [(0, -.034), (.030, -.034), (.030, .034), (0, .034)], o, ax, flat('rim'), 6 if lo else 12, caps=False, face='out')
    for k in range(spokes):
        q = 2 * math.pi * k / spokes + .3; d = fw * math.cos(q) + np.array([0, 0, math.sin(q)]); pipe(m, [o + d * .025, o + d * r * .76], .010, 'rim', 8, caps=False)
    top = np.array([x, y, z - .022])
    for q in (-1, 1): pipe(m, [o + ax * q * .045, o + ax * q * .045 + (0, 0, r * .55), top + ax * q * .040 - (0, 0, .012)], .011, paint, 8, bend=.03)
    pipe(m, [o - ax * .062, o + ax * .062], .010, 'steel', 8); revolve(m, [(0, -.018), (.062, -.018), (.062, .0), (0, .0)], top + (0, 0, .004), (0, 0, 1), flat('dark'), 8 if lo else 18, caps=False, face='out')
    pipe(m, [top, (x, y, z)], .026, paint, 12)


def deck(m, x, y0, y1, z, paint):
    """дощаний майданчик у рамці з кутника"""
    box(m, -x, x, y0, y1, z - .035, z, 'wood', .004)
    cap(m, [np.array(q) for q in ((-x + .01, y0 + .01, z + .0015), (x - .01, y0 + .01, z + .0015), (x - .01, y1 - .01, z + .0015), (-x + .01, y1 - .01, z + .0015))], (0, 0, 1), lambda q, n, c: uv('plate', (q[1] - y0) / (y1 - y0), (q[0] + x) / (2 * x)))
    for s in (-1, 1): box(m, s * x - .012, s * x + .012, y0 - .012, y1 + .012, z - .065, z + .008, paint, .004)
    for y in (y0, y1): box(m, -x, x, y - .012, y + .012, z - .065, z + .008, paint, .004)


def at(a, b, z): a, b = np.asarray(a, float), np.asarray(b, float); return a + (b - a) * (z - a[2]) / (b[2] - a[2])


# ---------------------------------------------------------------- мала вежа
def small(m):
    p = 'red'; zb, zt, B, T = .27, 3.50, .68, .36
    leg = lambda sx, sy, z: at((sx * B, sy * B, zb), (sx * T, sy * T, zt - .05), z)
    for sx in (-1, 1):
        for sy in (-1, 1): pipe(m, [leg(sx, sy, zb), leg(sx, sy, zt - .05)], .021, p, 12); caster(m, sx * B, sy * B, zb - .02, .11, p, .5 * sx * sy, 4)
    ring = lambda z, r: [pipe(m, [leg(*a, z), leg(*b, z)], r, p, 10, caps=False) for a, b in (((-1, -1), (1, -1)), ((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1)))]
    ring(zb, .022); ring(1.75, .017)
    for a, b in (((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1))):                 # три глухі боки: знизу «А», вище один розкіс
        mid = (leg(*a, 1.75) + leg(*b, 1.75)) / 2
        for q in (a, b): pipe(m, [mid, leg(*q, zb)], .015, p, 10, caps=False)
        pipe(m, [leg(*a, 1.75), leg(*b, zt - .08)], .015, p, 10, caps=False)
    h = .30; r0, r1 = (-B - .005, zb), (-T - .045, zt - .05)                                # драбина спереду, верх загнутий на майданчик
    for s in (-1, 1):
        pipe(m, [(s * h, *r0), (s * h, *r1), (s * h, -T - .03, zt + .30), (s * h, -T + .10, zt + .30), (s * h, -T + .10, zt)], .019, p, 12, bend=.10)
        for z in (zb, 1.75): e = at((0, *r0), (0, *r1), z); pipe(m, [(s * h, e[1], z), (s * (h + .12), leg(1, -1, z)[1], z)], .014, p, 8, caps=False)
        for z in (.95, 1.75, 2.6): e = at((0, *r0), (0, *r1), z); bolt(m, (s * (h + .017), e[1], z), (s, 0, 0))
    rungs(m, [r0, (r1[0], r1[1] + .02)], h, .34, p, .015)
    deck(m, .42, -.40, .42, zt, p)
    zr = zt + .20                                                                           # низький поручень із трьох боків
    for P in (([(-.41, -.22, zt), (-.41, -.22, zr), (-.41, .41, zr), (.41, .41, zr), (.41, -.22, zr), (.41, -.22, zt)]),): pipe(m, P, .010, p, 8, bend=.05)
    for x in (-.41, .41): pipe(m, [(x, .41, zt - .03), (x, .41, zr - .01)], .010, p, 8)
    pipe(m, [(-.15, B + .01, zb - .01), (-.02, B + .46, zb - .12), (.02, B + .46, zb - .12), (.15, B + .01, zb - .01)], .015, p, 10, bend=.03)   # петля для буксирування


# ---------------------------------------------------------------- велика вежа
def tall(m):
    p = 'ochre'; zb, zt = .36, 4.50; X = .50; Y0, Y1 = -1.40, 1.50
    F0, F1, R0, R1 = (.43, -1.32, zb), (.33, -.40, zt - .05), (.43, -.52, zb), (.33, .24, zt - .05)   # передні й задні пояси нахиленої ферми
    fr = lambda s, z: at(F0, F1, z) * (s, 1, 1); rr = lambda s, z: at(R0, R1, z) * (s, 1, 1)
    J, K = np.array([.34, -.02, 3.55]), np.array([.41, .66, 1.98])                              # вершина й злам підкосів
    J[1] = rr(1, J[2])[1]; LF, LR = np.array([.43, 1.02, zb]), np.array([.43, 1.44, zb])
    for s in (-1, 1):
        f = (s, 1, 1); pipe(m, [fr(s, zb), fr(s, zt - .05)], .027, p, 14); pipe(m, [rr(s, zb), rr(s, zt - .05)], .025, p, 14)
        zs = np.linspace(zb + .45, zt - .30, 11)                                            # решітка між поясами
        for k, z in enumerate(zs):
            pipe(m, [fr(s, z), rr(s, z)], .013, p, 10, caps=False)
            if k: a, b = (fr, rr) if k % 2 else (rr, fr); pipe(m, [a(s, zs[k - 1]), b(s, z)], .012, p, 8, caps=False)
        # підкіс зі зламом і зустрічна драбина з двох пар поясів
        pipe(m, [J * f, (J + K) / 2 * f + (0, .05, .02), K * f], .025, p, 14, bend=.35)
        K2 = K + (0, .16, -.02)
        pipe(m, [K * f, LF * f], .024, p, 12); pipe(m, [K2 * f, LR * f], .024, p, 12); pipe(m, [K * f + (0, 0, .05), K2 * f], .020, p, 10)
        for q in (K, K2): box(m, s * q[0] - .012, s * q[0] + .012, q[1] - .055, q[1] + .055, q[2] - .09, q[2] + .07, p, .004); bolt(m, (s * (q[0] + .012), q[1], q[2]), (s, 0, 0), .018)
        for t in (.28, .62): pipe(m, [(K + (LF - K) * t) * f, (K2 + (LR - K2) * t) * f], .013, p, 8, caps=False)
        # горизонтальна балка, розкоси
        zm = 1.86; a, b = rr(s, zm), at(K, LF, zm) * f; pipe(m, [a, b], .030, p, 14)
        pipe(m, [at(K, LF, zm - .02) * f, fr(s, zb + .14)], .019, p, 10); pipe(m, [rr(s, zm + .35), b], .014, p, 8)
        # рама
        box(m, s * X - .035, s * X + .035, Y0, Y1, zb - .075, zb - .005, p, .010)
        for y in (F0[1], R0[1]): box(m, s * .43 - .05, s * .43 + .05, y - .06, y + .06, zb - .012, zb + .004, p, .003)
        for y in (Y0 + .12, Y1 - .12): caster(m, s * X, y, zb - .075, .145, p, .35 * s * (1 if y > 0 else -1))
        x0, x1 = s * .43 - .030, s * .43 + .030                                              # швелер з отворами під зустрічною драбиною
        box(m, x0, x1, .92, 1.52, zb - .005, zb + .10, p, .006)
        if not Z.LOW:
            for k in range(4): revolve(m, [(0, .002), (.026, .002)], (s * .43 + s * .030, 1.02 + k * .135, zb + .048), (s, 0, 0), flat('dark'), 14, caps=False, face=1)
    for y in (Y0 + .035, -.52, .30, 1.02, Y1 - .035): box(m, -X, X, y - .030, y + .030, zb - .072, zb - .010, p, .008)
    L = np.linspace(zb + .20, zt - .30, 12)                                                 # коробчасті сходинки між передніми поясами
    for z in L:
        q = fr(1, z); x = q[0] - .02; box(m, -x, x, q[1] - .02, q[1] + .16, z - .012, z + .012, p, .004)
        if not Z.LOW: box(m, -x, x, q[1] - .022, q[1] - .012, z - .045, z + .012, p, .003); box(m, -x, x, q[1] + .150, q[1] + .160, z - .035, z + .012, p, .003)
    for z in (1.2, 2.3, 3.4): pipe(m, [rr(-1, z), rr(1, z)], .016, p, 10, caps=False)
    pipe(m, [rr(-1, 1.2), rr(1, 2.3)], .013, p, 8, caps=False); pipe(m, [rr(1, 2.3), rr(-1, 3.4)], .013, p, 8, caps=False)
    K2 = K + (0, .16, -.02); rungs(m, [(K2[1], K2[2]), (LR[1], LR[2])], .41, .33, p, .016)
    for q in (K, J): pipe(m, [q * (-1, 1, 1), q], .020, p, 12, caps=False)
    q = at(K, LF, 1.86); pipe(m, [q * (-1, 1, 1), q], .022, p, 12, caps=False)
    # щиток без напису на балці
    for s in (-1, 1): x = s * (at(R0, R1, 1.86)[0] + .042); y0 = -.12; Z.rext(m, Z.rounded([(y0, 1.66), (y0 + .46, 1.66), (y0 + .46, 1.92), (y0, 1.92)], .012, 1), *sorted((x - .012, x + .012)), .003 if not Z.LOW else 0, lambda p_, n, c: uv('sign', (p_[1] - y0) / .46, (p_[2] - 1.66) / .26), 'x', 1 if not Z.LOW else 0)
    # майданчик з поручнями, вхід з боку драбини
    yf, yr = -.46, .34; deck(m, .40, yf, yr, zt, p)
    for s in (-1, 1):
        pipe(m, [fr(s, zt - .40) + (s * .03, -.03, 0), (s * .39, yf - .03, zt + .15), (s * .39, yf + .02, zt + .95), (s * .39, yr, zt + .95), (s * .39, yr, zt)], .017, p, 12, bend=.10)
        pipe(m, [(s * .39, yf + .01, zt + .48), (s * .39, yr, zt + .48)], .012, p, 8, caps=False); box(m, s * .39 - .006, s * .39 + .006, yf + .06, yr, zt + .004, zt + .10, p, .003)
    for z in (.48, .84): pipe(m, [(-.39, yr, zt + z), (.39, yr, zt + z)], .014, p, 10, caps=False)
    box(m, -.39, .39, yr - .006, yr + .006, zt + .004, zt + .10, p, .003)
    # дишло лежить петлею на землі
    for s in (-1, 1): pipe(m, [(s * .34, Y0 - .01, zb - .05), (s * .05, Y0 - .80, .18)], .020, p, 12)
    pipe(m, [(0, Y0 - .76, .19), (0, Y0 - 1.26, .035)], .022, p, 12); revolve(m, [(.030, -.012), (.055, -.012), (.055, .012), (.030, .012), (.030, -.012)], (0, Y0 - 1.31, .024), (0, 0, 1), flat('steel'), 8 if Z.LOW else 20, caps=False)


# ---------------------------------------------------------------- текстура
def textures():
    rng = np.random.default_rng(95); n = lambda h, w, *s: noise(rng, h, w, *s)
    im = Image.new('RGB', (W, H), (110, 90, 70)); d = ImageDraw.Draw(im); rel = np.zeros((H, W)); gloss = np.full((H, W), 45.)
    for k, c in (('ochre', (158, 84, 44)), ('red', (132, 54, 36)), ('wood', (104, 78, 58)), ('plate', (124, 100, 78)), ('sign', (116, 112, 98)), ('steel', (150, 150, 148)), ('dark', (30, 29, 28)), ('rubber', (40, 39, 37)), ('rim', (72, 58, 48))):
        x, y, w, h = REG[k]; d.rectangle([x, y, x + w - 1, y + h - 1], fill=c)
    x, y, w, h = REG['plate']
    for k in range(0, h, 16): d.line([(x, y + k), (x + w, y + k)], fill=(60, 46, 36), width=2); rel[y + k, x:x + w] -= 1.5
    x, y, w, h = REG['sign']; d.rectangle([x + 4, y + 4, x + w - 5, y + h - 5], outline=(84, 80, 70), width=2)
    rgb = np.asarray(im).astype(float).copy(); RUST, DARK, PALE = np.array([92, 52, 34.]), np.array([58, 42, 34.]), np.array([176, 118, 80.])
    def part(a, k): x, y, w, h = REG[k]; return a[y:y + h, x:x + w]
    def blend(k, q, c): s = part(rgb, k); s[:] = s * (1 - q[..., None]) + c * q[..., None]
    rgb *= 1 + n(H, W, 2.5)[..., None] * .03
    for k, chip in (('ochre', 1.0), ('red', 1.05), ('sign', 1.3), ('rim', 1.2), ('wood', 1.5), ('plate', 1.5)):
        _, _, w, h = REG[k]; blend(k, np.clip(n(h, w, 10, 60) * .22 + .12, 0, .4), PALE if k != 'rim' else RUST)            # вицвіла фарба смугами
        c = np.clip((n(h, w, 1.6, 2.6) * .55 + n(h, w, 12, 22) * .8 - chip) * 2.0, 0, 1); blend(k, np.clip(c * 1.3, 0, .8), RUST); blend(k, np.clip(c - .45, 0, 1) * .8, DARK); part(rel, k)[:] -= c * .6; part(gloss, k)[:] = 80 - c * 60
    part(gloss, 'steel')[:] = 140; part(gloss, 'rubber')[:] = 30
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(texture_path('tall_ladder.png'), optimize=True)
    nm = np.asarray(normal_map(rel, gloss, 0)).copy(); x, y, w, h = REG['steel']; nm[y:y + h, x:x + w, 2] = 170
    Image.fromarray(nm, 'RGBA').save(texture_path('tall_ladder_NML.png'), optimize=True)


def main():
    textures()
    for name, fn, near in (('tall_ladder_4m5', tall, 250), ('tall_ladder_3m5', small, 200)):
        L = []
        for low in (False, True): Z.LOW = low; S._k[0] = 5; L.append(S.made(fn))
        Z.LOW = False; write_obj8(object_path('ground_equipment/%s.obj' % name), [(L[0], 0, near), (L[1], near, 1800)], '../../textures/tall_ladder.png', '../../textures/tall_ladder_NML.png')
        q = np.array([v[0] for t in L[0].tris for v in t]); print(name, len(L[0].tris), len(L[1].tris), q.min(0).round(2), q.max(0).round(2))


if __name__ == '__main__':
    main()
