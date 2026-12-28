"""Польовий табір і маскування: field_camp/tent_small_*, tent_large_*, dining_awning, water_trailer, generator_trailer, washstand, firewood і camo_net_*.

Намети - за фото УСТ-56 і УСБ-56 (Тернопіль, Київ, Донецьк; Wikimedia Commons): розміри за двома постачальниками, що збігаються (armpal.ru, npfort.ru):
УСТ-56 - 4,87 x 4,87 м, гребінь 3,50 м, одна щогла, 4 вікна; УСБ-56 - 9,76 x 6,26 м, гребінь 3,55 м, дві щогли, 12 вікон; стіни 1,75 м, вікна на бічних стінах, по два входи.
Припущення: входи в протилежних торцях, довжина гребеня УСБ-56 3,5 м, кількість бічних стійок, тамбурів не видно (вони всередині).
Цистерна, генератор, умивальник і навіс - узагальнені, розміри припущено. Сітка провисає як справжня: поверхню пораховано релаксацією між стовпами, тросами й кілками.
Осі: x праворуч, y вперед (північ), z вгору; вхід намету, зливні крани цистерни - з південного боку; сітка відкрита на південь, дишло причепів - на північ.
Запуск: python make_field_camp.py [тека виводу] [camp|net]"""
import math
import sys

ONLY = sys.argv[2:]; sys.argv = sys.argv[:2]
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import make_skp11 as Z
from asset_kit import Kit, face, sheet, turn, wall
from make_stand_equipment import box, pipe
from tileable import noise

GREEN, BEIGE = (104, 106, 76), (150, 138, 110)
K = Kit('field_camp', {'roof_g': (0, 0, 2048, 512), 'wall_g': (0, 512, 2048, 256), 'roof_b': (0, 768, 2048, 512), 'wall_b': (0, 1280, 2048, 256), 'lining': (0, 1536, 512, 256), 'floor': (512, 1536, 512, 256), 'body': (1024, 1536, 512, 256), 'louvre': (1536, 1536, 128, 128), 'panel': (1664, 1536, 128, 128), 'water': (1792, 1536, 256, 64), 'film': (1792, 1600, 64, 64),
                           'rubber': (1856, 1600, 64, 64), 'dark': (1920, 1600, 64, 64), 'lred': (1984, 1600, 64, 64), 'logend': (1536, 1664, 128, 128), 'bark': (1664, 1664, 384, 128), 'steel': (0, 1792, 1024, 48), 'wood': (0, 1840, 1024, 48), 'rope': (0, 1888, 1024, 24), 'camo': (0, 1912, 1024, 48), 'black': (0, 1960, 1024, 40), 'tape_g': (0, 2000, 1024, 24), 'tape_b': (0, 2024, 1024, 24),
                           'tin': (1024, 1792, 512, 256), 'plank': (1536, 1792, 512, 256)}, 2048, 2048, ('steel', 'wood', 'rope', 'camo', 'black', 'tape_g', 'tape_b'), 31)
NET = Kit('camo_net', {'net': (0, 0, 2048, 1856), 'steel': (0, 1856, 2048, 48), 'wood': (0, 1904, 2048, 64), 'rope': (0, 1968, 2048, 32), 'camo': (0, 2000, 2048, 48)}, 2048, 2048, ('steel', 'wood', 'rope', 'camo'), 33)


# ---------------------------------------------------------------- текстури
def canvas(k, c, ribs, wallk=False):
    """брезент: переплетення, вигорання, потьоки, прошиті шви через 0,9 м, латки"""
    K.fill(k, c, 16, 0, .05, .06); r = K.cut(K.rel, k); h, w = r.shape; s = K.cut(K.rgb, k); y, x = np.mgrid[0:h, 0:w]; weave = np.sin(x * math.pi / 1.5) * np.sin(y * math.pi / 1.5); s[:] *= (1 + weave * .03)[..., None]; r[:] += weave * .25 + K.n(k, 30, 14) * 1.4 + K.n(k, 9, 5) * .35
    K.blend(k, np.clip(K.n(k, 40, 26) * .12 + .10, 0, .35), np.array(c) * 1.25 + 12); K.blend(k, np.clip(K.n(k, 50, 4) * .4 + K.n(k, 16, 10) * .4 - .35, 0, .45), np.array(c) * .62)
    if wallk: K.blend(k, np.clip((y / h - .72) * 1.6 + K.n(k, 14) * .12, 0, .62), (96, 84, 64))
    for q in np.arange(ribs / 2, w, ribs):
        i = int(q); s[:, i - 3:i + 4] *= .90; r[:, i - 4:i + 5] += 1.2; s[:, i - 4] *= .72; s[:, i + 4] *= .72
        for t in range(2, h - 2, 7): s[t:t + 4, [i - 2, i + 2]] *= .70
    for v in ((.03, .97) if wallk else (.06, .5, .97)): i = int(h * v); s[i - 3:i + 3] *= .86; r[i - 3:i + 3] += 1.2
    for _ in range(5): a, b = K.rng.integers(60, w - 120), K.rng.integers(20, h - 70); q, p = K.rng.integers(26, 60), K.rng.integers(22, 44); s[b:b + p, a:a + q] *= K.rng.uniform(.82, 1.14); r[b:b + p, a:a + q] += 1.0; s[b:b + p, [a, a + q]] *= .7; s[[b, b + p], a:a + q] *= .7


def textures():
    for k, c in (('g', GREEN), ('b', BEIGE)): canvas('roof_' + k, c, 115); canvas('wall_' + k, c, 115, True); K.fill('tape_' + k, np.array(c) * .78, 14, 0, .08, .05)
    K.fill('lining', (92, 84, 64), 10, 0, .06, .08); K.wood('floor', (122, 108, 86), 8); K.wood('plank', (138, 118, 90), 4); K.wood('wood', (126, 104, 76)); K.fill('rope', (150, 138, 110), 12, 0, .12, .08); s = K.cut(K.rgb, 'rope'); s[:] *= (1 + .16 * np.sign(np.sin((np.mgrid[0:24, 0:1024][1] + np.mgrid[0:24, 0:1024][0] * 2) * .5)))[..., None]
    K.paint('steel', (120, 120, 114), 1.4, .10, 90, 90); K.paint('camo', (78, 88, 60), 1.7, .10, 70); K.paint('black', (34, 34, 33), 2.2, .08, 60); K.paint('body', (80, 90, 62), 1.75, .14, 75, 0, .10); K.paint('tin', (136, 139, 138), 1.6, .10, 110, 120)
    K.paint('louvre', (74, 84, 58), 1.9, .1, 60); s, r = K.cut(K.rgb, 'louvre'), K.cut(K.rel, 'louvre'); t = np.arange(128) % 12; s[:] *= np.where(t < 4, .45, 1.06)[:, None, None]; r[:] += np.where(t < 4, -3, t * .25)[:, None]
    K.fill('panel', (64, 68, 64), 80); K.fill('film', (140, 146, 138), 190, 0, .03, .12); K.fill('rubber', (32, 32, 31), 20); K.fill('dark', (14, 14, 13), 10); K.fill('lred', (150, 26, 20), 190)
    def dash(d, w, h):
        for x in (22, 64, 106): d.ellipse([x - 16, 14, x + 16, 46], fill=(206, 206, 196), outline=(20, 20, 20), width=3); d.line([x, 30, x + 9, 20], fill=(150, 20, 16), width=2)
        for i in range(5): d.rectangle([12 + i * 22, 62, 24 + i * 22, 82], fill=(24, 24, 24)); d.ellipse([13 + i * 22, 94, 25 + i * 22, 106], fill=((170, 40, 30), (40, 120, 50), (200, 160, 40), (30, 30, 30), (30, 30, 30))[i])
    K.draw('panel', dash); K.fill('water', (80, 90, 62), 75); f = ImageFont.truetype('arialbd.ttf', 36)
    K.draw('water', lambda d, w, h: d.text((w / 2, h / 2), 'ПИТНА ВОДА', font=f, fill=(226, 226, 214), anchor='mm'))
    K.wood('bark', (92, 74, 56)); K.cut(K.rel, 'bark')[:] += K.n('bark', 2, 12) * 1.6; K.fill('logend', (172, 142, 100), 14, 0, .05, .04); y, x = np.mgrid[0:128, 0:128] - 63.5; q = np.hypot(x, y); s = K.cut(K.rgb, 'logend'); s[:] *= (1 + .12 * np.sin(q * .9 + K.n('logend', 9) * 1.2))[..., None]; s[q > 58] = (84, 68, 52)
    K.save()


def net_texture():
    """сітка: листяні клапті на рідкому плетиві; тло прозоре; по u безшовна"""
    for k, c, me in (('steel', (112, 112, 106), 80), ('camo', (74, 84, 58), 0)): NET.paint(k, c, 1.6, .1, 80, me)
    NET.wood('wood', (118, 98, 74)); NET.fill('rope', (112, 106, 82), 12, 0, .12, .08); _, _, w, h = NET.reg['net']; S = 2; im = Image.new('RGBA', (w * S, h * S), (70, 76, 50, 0)); d = ImageDraw.Draw(im); r = np.random.default_rng(12); hgt = Image.new('L', im.size, 0); dh = ImageDraw.Draw(hgt)
    for x in range(0, w * S, 32): d.line([x, 0, x, h * S], fill=(58, 62, 44, 255), width=4)                          # плетиво: нитки через 6 см
    for y in range(0, h * S, 32): d.line([0, y, w * S, y], fill=(58, 62, 44, 255), width=4)
    blot = [noise(r, h // 8, w // 8, 14, 18) for _ in range(3)]; cols = [(76, 88, 50), (108, 100, 66), (62, 56, 40), (126, 116, 80)]; n = 23000
    for i in range(n):
        x, y = r.uniform(0, w * S), r.uniform(0, h * S); bx, by = int(x / S) // 8 % (w // 8), min(int(y / S) // 8, h // 8 - 1); v = [blot[0][by, bx], blot[1][by, bx], blot[2][by, bx] - .5, -.9]; c = np.array(cols[int(np.argmax(np.array(v) + r.normal(0, .5, 4)))]) * r.uniform(.72, 1.2)
        L, W, a = r.uniform(26, 50), r.uniform(9, 17), r.uniform(0, math.pi); P = []                                 # клапоть: хвилястий листок
        for t in np.linspace(0, 1, 7): P.append((L * (t - .5) * 2, W * math.sin(math.pi * t) ** .6 * r.uniform(.7, 1.2)))
        for t in np.linspace(1, 0, 7)[1:-1]: P.append((L * (t - .5) * 2, -W * math.sin(math.pi * t) ** .6 * r.uniform(.4, 1.1)))
        Q = [(x + p * math.cos(a) - q * math.sin(a), y + p * math.sin(a) + q * math.cos(a)) for p, q in P]
        for dx in (-w * S, 0, w * S):
            if -60 < x + dx < w * S + 60: T = [(p + dx, q) for p, q in Q]; d.polygon([(p + 4, q + 5) for p, q in T], fill=tuple(int(q * .42) for q in c) + (255,)); d.polygon(T, fill=tuple(int(min(q, 255)) for q in c) + (255,)); dh.polygon(T, fill=int(r.uniform(90, 255)))
    a = np.asarray(im.resize((w, h), Image.BOX)).astype(float); al = np.clip(a[..., 3] * 1.25, 0, 255); f = a[..., 3] > 20; NET.cut(NET.rgb, 'net')[:] = np.where(f[..., None], a[..., :3], np.array([66, 70, 47.])); NET.cut(NET.alpha, 'net')[:] = al; NET.cut(NET.rel, 'net')[:] = np.asarray(hgt.resize((w, h), Image.BOX)).astype(float) / 255 * 2.2; NET.cut(NET.gloss, 'net')[:] = 10
    print('сітка, заповнення', (al > 127).mean().round(2)); NET.save(alpha=True)


# ---------------------------------------------------------------- полотно
def drape(m, G, U, reg, back=None, flip=False, wrap=False):
    """гладке полотно за сіткою точок G[i][j] з координатами U[i][j] (0..1 ділянки); back - ділянка вивороту; wrap - повтор уздовж u"""
    G, U = np.asarray(G, float), np.asarray(U, float); gi, gj = np.gradient(G, axis=0), np.gradient(G, axis=1); N = np.cross(gi, gj); N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-12; N = -N if flip else N
    x, y, w, h = Z.REG[reg]
    for i in range(len(G) - 1):
        for j in range(len(G[0]) - 1):
            for t in (((i, j), (i + 1, j), (i + 1, j + 1)), ((i, j), (i + 1, j + 1), (i, j + 1))):
                q = [U[a] for a in t]
                if wrap: k = math.floor(np.mean([p[0] for p in q])), math.floor(np.mean([p[1] for p in q])); V = [(x / Z.W + (p[0]) * w / Z.W, 1 - (y + h - 1.5 - min(max(p[1] - k[1], 0), 1) * (h - 3)) / Z.H) for p in q]
                else: V = [Z.uv(reg, *p) for p in q]
                k = -1 if flip else 1; Z.add_facet(m, [G[a] for a in t][::k], [N[a] for a in t][::k], V[::k])                 # лице за обходом сітки: у складках завіси нормалі обманюють
                if back: W = V if back == reg else [Z.uv(back, p[0] * 4 % 1 if not wrap else p[0], p[1]) for p in q]; Z.add_facet(m, [G[a] - N[a] * .006 for a in t][::-k], [-N[a] for a in t][::-k], W[::-k])


def stake(m, a, b, paint='rope'):
    """відтяжка від a до землі в b з дерев'яним кілком і натягачем"""
    a, b = np.asarray(a, float), np.asarray(b, float); pipe(m, [a, b], .012, paint, 6, caps=False); d = (b - a) / np.linalg.norm(b - a)
    if Z.LOW: return
    e = np.array([d[0], d[1], 0]); e /= np.linalg.norm(e); pipe(m, [b + e * .10 - (0, 0, .12), b - e * .02 + (0, 0, .16)], .022, 'wood', 6); c = a + d * .45 * np.linalg.norm(b - a); s = np.cross(d, (0, 0, 1)); s /= np.linalg.norm(s); pipe(m, [c - d * .07, c + d * .07], .017, 'wood', 6)


def tent(m, v='g', A=2.435, B=2.435, R=0., zr=3.50, ze=1.75, door=.62, stoves=((.95, .35),), poles=(0,), win=2):
    """шатро: півширина A (x), півдовжина B (y), півдовжина гребеня R, win - вікон на бічній стіні, входи в обох торцях; дах провисає між крокв, стіни з м'якими складками"""
    S = 4 if Z.LOW else 1; roof, wl, tape = 'roof_' + v, 'wall_' + v, 'tape_' + v; nt = 3 if Z.LOW else 12; OV = .10
    def z(t, s): return zr + (ze - zr) * t ** .94 - .13 * math.sin(math.pi * t) * (1 - abs(2 * s - 1) ** 4) * 1.2
    def eave(q): return -.055 * abs(math.sin(math.pi * q / 1.62)) ** 1.5                     # провис між стінними стійками
    for sx, sy, L, r, D, off in ((1, 0, B, R, A, 0), (-1, 0, B, R, A, .1), (0, 1, A, 0., B - R, .55), (0, -1, A, 0., B - R, .35)):
        n = max(2, int(round(2 * L / .41)) // S); G, U = [], []
        for i in range(nt + 1):
            t = i / nt; row, ur = [], []
            for j in range(n + 1):
                s = j / n; h = (r + (L - r) * t) * (2 * s - 1); out = (D + OV * t ** 6) * t * 1.0; zz = z(t, s) + (eave(h + L) * t ** 3 if 0 < j < n else 0)
                if sx: p = (sx * out, -h * sx * -1, zz)
                else: p = (-h * sy, sy * (R + out), zz)
                k = (1 + OV / L * t ** 6); p = (p[0], p[1] * k, zz) if sx else (p[0] * k, p[1], zz); row.append(p); ur.append((min(.02 + (off + (h + L) / 16), .99), 1 - t * .97))
            G.append(row); U.append(ur)
        drape(m, G, U, roof, None if Z.LOW else 'lining', flip=np.cross(np.subtract(G[-1][0], G[0][0]), np.subtract(G[-1][-1], G[-1][0]))[2] < 0)
    per = [((-A, -B), (A, -B)), ((A, -B), (A, B)), ((A, B), (-A, B)), ((-A, B), (-A, -B))]                        # стіни, перша з дверима
    r = np.random.default_rng(8 if v == 'g' else 9); ph = r.uniform(0, 6, 8)
    def wallpart(a, b, u0, u1, off):
        a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); d = (b - a) / L; o = np.array([d[1], -d[0]]); n = max(1, int(round((u1 - u0) / .18)) // (S * 2 if S > 1 else 1)); G, U = [], []
        for i in range(2 if Z.LOW else 6):
            t = i / (1 if Z.LOW else 5); row, ur = [], []
            for j in range(n + 1):
                q = u0 + (u1 - u0) * j / n; e = min(1, q / .3, (L - q) / .3); f = (math.sin(q * 5.1 + ph[0]) * .5 + math.sin(q * 9.3 + ph[1]) * .3 + math.sin(q * 2.2 + ph[2]) * .4) * (.012 + .045 * t) * max(e, 0); c = a + d * (q + (1 if q > L / 2 else -1) * .10 * t ** 2 * (1 - max(e, 0))) + o * (f + .10 * t ** 2); row.append((c[0], c[1], (ze + eave(q)) * (1 - t) - .03 * t)); ur.append(((off + q) / 16.2, 1 - t))
            G.append(row); U.append(ur)
        drape(m, G, U, wl, None if Z.LOW else 'lining', flip=np.dot(np.cross(np.subtract(G[-1][0], G[0][0]), np.subtract(G[-1][-1], G[-1][0])), (*o, 0)) < 0)
    for k, (a, b) in enumerate(per):
        L = math.dist(a, b); off = (0, .3, 5.5, .5)[k] if L < 10 else .3
        if k in (0, 2): wallpart(a, b, 0, L / 2 - door, off); wallpart(a, b, L / 2 + door, L, off)
        else: wallpart(a, b, 0, L, off)
        a, b = np.array(a), np.array(b); d = (b - a) / L; o = np.array([d[1], -d[0]]); P = lambda q, w, h: (*(a + d * q + o * w), h)
        cnt = max(2, round(L / 1.62)); qs = [L * i / cnt for i in range(cnt)]; qs = [q for q in qs if k in (1, 3) or abs(q - L / 2) > door + .3] + ([L / 2 - door - .04, L / 2 + door + .04] if k in (0, 2) else [])                # стійки, відтяжки
        for q in qs:
            pipe(m, [P(q, .02, -.05), P(q, .03, ze + .20)], .026, 'wood', 8); oo = o if q > 1e-6 else (o + np.array([-d[0], -d[1]])) / math.sqrt(2); p0 = a + d * q; stake(m, (*(p0 + o * .03), ze + .16), (*(p0 + oo * (1.75 if q > 1e-6 else 2.1)), 0))
        if not Z.LOW and k in (1, 3):                                                         # віконця з плівкою й згорнутим клапаном
            for i in range(win):
                q = L * (i + .5) / win
                for w, h, e, g in ((.30, .26, .105, tape), (.23, .19, .118, 'film')): face(m, [P(q - w, e, 1.10 - h), P(q + w, e, 1.10 - h), P(q + w, e - .015, 1.10 + h), P(q - w, e - .015, 1.10 + h)], (*o, .05), [Z.uv(g, *u) for u in ((0, .1), (.15, .1), (.15, .9), (0, .9))])
                for w in (-.08, .08): face(m, [P(q + w - .012, .128, .91), P(q + w + .012, .128, .91), P(q + w + .012, .113, 1.29), P(q + w - .012, .113, 1.29)], (*o, .05), [Z.uv(tape, *u) for u in ((0, .1), (.02, .1), (.02, .9), (0, .9))])
                pipe(m, [P(q - .31, .13, 1.40), P(q, .145, 1.385), P(q + .31, .13, 1.40)], .042, tape, 8)
                for w in (-.2, .2): pipe(m, [P(q + w, .085, 1.43), P(q + w, .19, 1.39), P(q + w, .12, 1.33)], .008, 'rope', 5)
    for e in (1, -1):                                                                        # входи: південний і повернутий на 180 градусів північний
        T = lambda x, y, z: (e * x, e * y, z)
        for s in (-1, 1):                                                                    # розсунуті полотнища входу
            G, U = [], []; n = 2 if Z.LOW else 9
            for t in (0, .33, .6, .8, 1): row = [T(s * (door + .02 - (.30 * (1 - t) ** 1.5 + .04) * (1 - j / n)), -B - .03 - .07 * math.sin(j / n * 9) * (.25 + t * .8) - .06 * t, ze * (1 - t) + .01) for j in range(n + 1)]; G.append(row); U.append([(.3 + j / n * .05, 1 - t) for j in range(n + 1)])
            drape(m, G, U, wl, wl, flip=s < 0); pipe(m, [T(s * (door - .10), -B - .13, 1.02), T(s * (door + .05), -B - .16, 1.0)], .014, 'rope', 6)
        if Z.LOW: face(m, [T(-door, -B + .04, 0), T(door, -B + .04, 0), T(door, -B + .04, ze), T(-door, -B + .04, ze)], (0, -e, 0), [Z.uv('dark', .5, .5)] * 4)      # темний отвір входу здалеку
    wall(m, (-A, -B, .02), (1, 0, 0), 2 * A, 2 * B, 'floor', (4, 2), dv=(0, 1, 0))
    for y in poles:                                                                          # щогли з заглушкою на гребені
        pipe(m, [(0, y, 0), (0, y, zr + .16)], .045, 'wood', 10); turn(m, [(.26, -.055), (.16, .0), (.06, .035), (.045, .10)], tape, (0, y, zr), n=20)
        if not Z.LOW: [pipe(m, [(0, y, zr + .12), (sx * (A + 1.9), y + sy, 0)], .010, 'rope', 5, caps=False) for sx, sy in ((1, 0), (-1, 0))] if R else None
    for x, y in stoves:                                                                      # труба печі крізь оброблений отвір
        t = max(abs(x) / A, (abs(y) - R) / (B - R), 0); h = z(t, .5); n_ = np.array([np.sign(x) * (zr - ze) / A, 0, 1]); n_ /= np.linalg.norm(n_); turn(m, [(.26, -.02), (.25, .015), (.075, .02)], 'tin', (x, y, h + .02), n_, 18); pipe(m, [(x, y, .5), (x, y, 4.05)], .060, 'steel', 14); turn(m, [(.14, 0), (.13, .02), (0, .10)], 'steel', (x, y, 4.12), n=16)
        for q in (0, 2.1, 4.2): pipe(m, [(x + .062 * math.cos(q), y + .062 * math.sin(q), 4.02), (x + .10 * math.cos(q), y + .10 * math.sin(q), 4.13)], .006, 'steel', 5)
        if not Z.LOW: box(m, x - .22, x + .22, y - .30, y + .30, .16, .58, 'black', .02); [pipe(m, [(x + a * .17, y + b * .24, .02), (x + a * .17, y + b * .24, .18)], .014, 'black', 6) for a in (-1, 1) for b in (-1, 1)]


# ---------------------------------------------------------------- навіс-їдальня
def awning(m, v='g'):
    """брезентовий навіс 8 x 4 м на стійках, два столи з лавами"""
    X, Y, zr, ze = 2.1, 4.0, 2.95, 2.25; n, nt = (4, 2) if Z.LOW else (26, 9)
    for s in (-1, 1):
        G, U = [], []
        for i in range(nt + 1):
            t = i / nt; row = []; ur = []
            for j in range(n + 1): y = -Y + 2 * Y * j / n; sag = abs(math.sin(math.pi * (y + Y) / 4)); row.append((s * X * t * 1.04, y, zr + (ze - zr) * t - .07 * math.sin(math.pi * t) * sag - .06 * sag * t ** 2 - .05 * sag * (1 - t) ** 2)); ur.append(((s + 1) * .25 + .01 + (y + Y) / 16.4, 1 - t * .6))
            G.append(row); U.append(ur)
        e = G[-1]; G.append([(x + s * .03, y, z - .22 - .03 * math.sin(y * 6)) for x, y, z in e]); U.append([(u, .36) for u, _ in U[-1]]); drape(m, G, U, 'roof_' + v, 'lining', flip=s < 0)
    for y in (-Y, 0, Y):
        pipe(m, [(0, y, -.2), (0, y, zr + .10)], .040, 'wood', 10)
        for s in (-1, 1): pipe(m, [(s * X, y, -.2), (s * X, y, ze + .06)], .034, 'wood', 10); stake(m, (s * X, y, ze), (s * (X + 1.5), y * 1.12, 0))
    pipe(m, [(0, -Y - .05, zr - .06), (0, Y + .05, zr - .06)], .034, 'wood', 10)
    for s in (-1, 1): stake(m, (0, s * Y, zr), (0, s * (Y + 1.9), 0))
    for s in (-1, 1): put_table(m, s * 1.08)


def put_table(m, x):
    for k in range(4): y0 = x - .38 + k * .195; wall(m, (y0, -3.4, .76), (1, 0, 0), .185, 6.8, 'plank', (2, 4), dv=(0, 1, 0), off=(k * .5, 0)); box(m, y0, y0 + .185, -3.4, 3.4, .722, .750, 'wood', .003)
    for q in (-.62, .62):
        for k in (0, 1): a = x + q - .14 + k * .145; box(m, a, a + .135, -3.4, 3.4, .42, .455, 'wood', .003)
    for y in (-2.9, 0, 2.9):
        for s in (-1, 1): pipe(m, [(x + s * .48, y, 0), (x + s * .22, y, .73)], .030, 'wood', 6); box(m, x + s * .62 - .03, x + s * .62 + .03, y - .02, y + .02, 0, .42, 'wood', .003)
        box(m, x - .72, x + .72, y - .022, y + .022, .36, .42, 'wood', .003); box(m, x - .34, x + .34, y + .024, y + .060, .66, .72, 'wood', .003)


# ---------------------------------------------------------------- причепи
def tyre(m, x, y, z, r, w, hub='camo'):
    n = 10 if Z.LOW else 36; q = r * .56; turn(m, [(q, -w * .42), (r * .80, -w * .50), (r * .93, -w * .46), (r, -w * .30), (r, w * .30), (r * .93, w * .46), (r * .80, w * .50), (q, w * .42)], 'rubber', (x, y, z), (1, 0, 0), n, 40)
    if not Z.LOW:
        for k in range(26):
            a = 2 * math.pi * k / 26
            for s in (-1, 1): b = a + (s > 0) * math.pi / 26; c, t = np.array([0, math.cos(b), math.sin(b)]), np.array([0, -math.sin(b), math.cos(b)]); o = np.array([x, y, z]); P = [o + c * (r + .008) + t * e * r * .06 + np.array([s * f * w, 0, 0]) for e, f in ((-1, .06), (1, .06), (1, .40), (-1, .40))]; face(m, P, c, [Z.uv('rubber', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]); face(m, [P[0], P[3], P[3] - c * .012, P[0] - c * .012], -t, [Z.uv('dark', .5, .5)] * 4); face(m, [P[1], P[2], P[2] - c * .012, P[1] - c * .012], t, [Z.uv('dark', .5, .5)] * 4)
    for s in (1, -1): turn(m, [(q + .004, w * .40), (q * .92, w * .30), (q * .62, w * .16), (q * .42, w * .30), (q * .30, w * .34), (0, w * .36)], hub, (x, y, z), (s, 0, 0), n, 30); [pipe(m, [(x + s * w * .2, y + q * .52 * math.cos(a), z + q * .52 * math.sin(a)), (x + s * w * .30, y + q * .52 * math.cos(a), z + q * .52 * math.sin(a))], .011, 'steel', 6) for a in np.linspace(0, 2 * math.pi, 6, endpoint=False) if not Z.LOW]


def chassis(m, Y0=-1.25, Y1=1.15, zf=.62, tr=.80, wz=.39):
    """одновісне шасі: рама, ресори, крила, дишло з опорою, ліхтарі"""
    for s in (-1, 1):
        box(m, s * .48 - .03, s * .48 + .03, Y0, Y1, zf - .10, zf, 'camo', .006); pipe(m, [(s * .48, Y1 - .05, zf - .05), (s * .06, Y1 + 1.05, zf - .05), (s * .05, Y1 + 1.20, zf - .05)], .036, 'camo', 12, bend=.06); tyre(m, s * tr, 0, wz, wz, .20)
        a = np.linspace(-.25, math.pi + .25, 4 if Z.LOW else 13); R = wz + .09
        for p, q in zip(a, a[1:]): sheet(m, [(s * (tr - .13), R * math.cos(p), wz + R * math.sin(p)), (s * (tr + .15), R * math.cos(p), wz + R * math.sin(p)), (s * (tr + .15), R * math.cos(q), wz + R * math.sin(q)), (s * (tr - .13), R * math.cos(q), wz + R * math.sin(q))], (0, math.cos((p + q) / 2), math.sin((p + q) / 2)), 'camo', .008, ((0, 0), (.07, 0), (.07, 1), (0, 1)))
        if not Z.LOW:
            for k in range(4): pipe(m, [(s * .60, -.45 + k * .07, zf - .13 - .0 * k), (s * .60, 0, zf - .23 - .013 * k), (s * .60, .45 - k * .07, zf - .13)], .012, 'black', 6, bend=.3)
        box(m, s * .70 - .09, s * .70 + .09, Y0 - .03, Y0, zf - .12, zf - .02, 'black', .004); box(m, s * .70 - .07, s * .70 + .07, Y0 - .045, Y0 - .028, zf - .105, zf - .035, 'lred', .004); pipe(m, [(s * .42, Y0 + .08, 0.03), (s * .42, Y0 + .08, zf - .08)], .020, 'steel', 10); turn(m, [(.07, 0), (.07, .015), (.03, .03)], 'steel', (s * .42, Y0 + .08, 0), n=14)
    pipe(m, [(-.72, 0, wz), (.72, 0, wz)], .035, 'black', 12)
    box(m, -.82, .82, Y0 - .005, Y0 + .035, zf - .10, zf - .04, 'camo', .005)
    for y in (Y0 + .04, -.35, .45, Y1 - .04): box(m, -.48, .48, y - .03, y + .03, zf - .09, zf - .01, 'camo', .005)
    e = (0, Y1 + 1.27, zf - .05); pipe(m, [(0, Y1 + 1.06, zf - .05), (0, Y1 + 1.21, zf - .05)], .030, 'steel', 10); n = 8 if Z.LOW else 20; pipe(m, [(.055 * math.cos(q), e[1] + .055 * math.sin(q), e[2]) for q in np.linspace(0, 2 * math.pi, n + 1)], .016, 'steel', 8, bend=0)
    pipe(m, [(.13, Y1 + .72, .10), (.13, Y1 + .72, zf + .30)], .024, 'steel', 12); pipe(m, [(.13, Y1 + .72, zf + .30), (.13, Y1 + .72, zf + .36), (.27, Y1 + .72, zf + .36)], .010, 'steel', 8, bend=.02); tyre(m, .13, Y1 + .72, .10, .10, .05)


def water(m):
    """причіп-цистерна на ~1200 л: еліптична бочка, люк, драбинка, шість кранів ззаду"""
    chassis(m); cz, A, B, L0, L1 = 1.12, .60, .45, -1.10, 1.05; n = 16 if Z.LOW else 48; E = [(0, 0.), (.42, .015), (.75, .045), (.92, .085), (1, .14)]; rows = [(L0 - .06 + d, k) for k, d in E] + [(L1 + .06 - d, k) for k, d in E[::-1]]; G = [[(A * k * math.cos(q), y, cz + B * k * math.sin(q)) for q in np.linspace(0, 2 * math.pi, n, endpoint=False)] for y, k in rows]; Z.grid(m, G, lambda p, nn, c: Z.uv('body', min(max((p[1] - L0 + .1) / 2.4, 0), 1), (p[2] - cz) / B * .46 + .5) if abs(nn[1]) < 1.7 else Z.uv('body', .5 + p[0] / 2.6, (p[2] - cz) / B * .46 + .5), centre=np.array([0, 0, cz]), close_j=True)
    for y in (-.62, 0, .62):
        pipe(m, [((A + .008) * math.cos(q), y, cz + (B + .008) * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 9 if Z.LOW else 33)], .012, 'camo', 6, bend=0)
    for y in (-.62, .62): box(m, -.50, .50, y - .05, y + .05, .60, cz - B * .72, 'camo', .006)
    turn(m, [(.24, -.04), (.24, .07), (.27, .075), (.27, .10), (.20, .13), (0, .14)], 'body', (0, .1, cz + B - .01), n=28, hard=40); pipe(m, [(-.10, .1, cz + B + .12), (-.10, .1, cz + B + .18), (.10, .1, cz + B + .18), (.10, .1, cz + B + .12)], .010, 'steel', 8, bend=.02)
    if not Z.LOW: [pipe(m, [(.25 * math.cos(a), .1 + .25 * math.sin(a), cz + B + .03), (.25 * math.cos(a), .1 + .25 * math.sin(a), cz + B + .12)], .012, 'steel', 6) for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
    for s in (-1, 1):                                                                        # напис по кривині бочки
        a = np.linspace(-.28, .32, 7); p = [((A + .005) * math.cos(q) * s, cz + (B + .005) * math.sin(q)) for q in a]
        for i in range(6): face(m, [(p[i][0], -s * .55, p[i][1]), (p[i][0], s * .55, p[i][1]), (p[i + 1][0], s * .55, p[i + 1][1]), (p[i + 1][0], -s * .55, p[i + 1][1])], (s * math.cos(a[i]), 0, math.sin(a[i])), [Z.uv('water', *u) for u in ((0, i / 6), (1, i / 6), (1, (i + 1) / 6), (0, (i + 1) / 6))])
    y = L0 - .16; pipe(m, [(0, L0 - .04, .84), (0, y, .84)], .030, 'steel', 12); pipe(m, [(-.55, y, .84), (.55, y, .84)], .026, 'steel', 12)      # гребінка з кранами
    for x in np.linspace(-.48, .48, 6): pipe(m, [(x, y, .84), (x, y - .09, .84), (x, y - .10, .77)], .012, 'steel', 8, bend=.03); box(m, x - .03, x + .03, y - .058, y - .042, .868, .876, 'steel', .002); pipe(m, [(x, y - .05, .84), (x, y - .05, .87)], .007, 'steel', 6)
    for x in (-.17, .17): pipe(m, [(x + .42, L0 + .02, .62), (x * .9 + .42, L0 - .02, cz + .25), (x * .5 + .25, L0 + .35, cz + B + .02)], .014, 'steel', 8, bend=.12)
    for z in (.78, 1.0, 1.22): pipe(m, [(.26, L0 - .01, z), (.57, L0 - .01, z)], .011, 'steel', 8)
    box(m, -.70, -.46, .70, 1.12, .62, .86, 'camo', .01)


def generator(m):
    """дизель-генератор у капоті на одновісному причепі"""
    chassis(m, -1.2, 1.1); X, Y0, Y1, z0, z1 = .56, -1.15, 1.05, .64, 1.66
    P = [(-X, z0), (X, z0), (X, z1 - .10), (X - .10, z1), (-X + .10, z1), (-X, z1 - .10)]; Z.rext(m, Z.rounded(P, .05, 2), Y0, Y1, .02, lambda p, n, c: Z.uv('body', (p[1] - Y0) / 2.3, (p[2] - z0) / 1.1) if abs(n[0]) > abs(n[1]) and abs(n[0]) > abs(n[2]) else Z.uv('body', .5 + p[0] / 2.4, (p[2] - z0) / 1.1) if abs(n[1]) > abs(n[2]) else Z.uv('body', (p[1] - Y0) / 2.3, .5 + p[0] / 1.3), 'y', 2)
    f = lambda P, n, k, u=((0, 0), (1, 0), (1, 1), (0, 1)): face(m, P, n, [Z.uv(k, *q) for q in u])
    for s in (-1, 1):
        x = s * (X + .006)
        for a, b in ((-1.05, -.40), (-.34, .34), (.40, .96)):                                # дверцята з петлями, ручками й жалюзі
            for c, d, e, g in ((a, b, .70, .712), (a, b, 1.488, 1.50), (a, a + .012, .70, 1.50), (b - .012, b, .70, 1.50)): box(m, *sorted((x, x + s * .008)), c, d, e, g, 'camo', .001)
            q = (a + b) / 2; w = min(.22, (b - a) / 2 - .08); f([(x + s * .004, q - s * w, .80), (x + s * .004, q + s * w, .80), (x + s * .004, q + s * w, 1.12), (x + s * .004, q - s * w, 1.12)], (s, 0, 0), 'louvre')
            if not Z.LOW: box(m, *sorted((x, x + s * .02)), b - .10, b - .06, 1.22, 1.34, 'steel', .003); [box(m, *sorted((x, x + s * .014)), a + .01, a + .05, z - .04, z + .04, 'steel', .003) for z in (.82, 1.38)]
        pipe(m, [(s * .30, -.8, z1 - .01), (s * .30, -.8, z1 + .07), (s * .30, -.6, z1 + .07), (s * .30, -.6, z1 - .01)], .012, 'steel', 8, bend=.03)
    f([(-.42, Y0 - .010, 1.12), (.02, Y0 - .010, 1.12), (.02, Y0 - .010, 1.50), (-.42, Y0 - .010, 1.50)], (0, -1, 0), 'panel'); f([(-.42, Y0 - .010, .74), (.42, Y0 - .010, .74), (.42, Y0 - .010, 1.04), (-.42, Y0 - .010, 1.04)], (0, -1, 0), 'louvre'); f([(.46, Y1 + .010, .76), (-.46, Y1 + .010, .76), (-.46, Y1 + .010, 1.46), (.46, Y1 + .010, 1.46)], (0, 1, 0), 'louvre')
    for z in (1.10, 1.505): box(m, -.44, .04, Y0 - .03, Y0, z, z + .012, 'camo', .002)
    for x, z in ((.16, 1.40), (.30, 1.40), (.16, 1.24), (.30, 1.24)): turn(m, [(.050, 0), (.050, .05), (.040, .05), (.036, .02), (0, .02)], 'black', (x, Y0, z), (0, -1, 0), 18)
    pipe(m, [(.16, Y0 - .04, 1.24), (.18, Y0 - .22, .95), (.30, Y0 - .30, .03), (.75, Y0 - .55, .022), (.95, Y0 - 1.3, .022)], .018, 'rubber', 10, bend=.2)
    pipe(m, [(-.28, .55, z1 - .02), (-.28, .55, z1 + .20)], .035, 'steel', 12); turn(m, [(.04, 0), (.085, .02), (.085, .34), (.04, .36)], 'steel', (-.28, .55, z1 + .08), n=20, hard=40); pipe(m, [(-.28, .55, z1 + .44), (-.28, .55, z1 + .54), (-.28, .66, z1 + .60)], .026, 'steel', 12, bend=.04); turn(m, [(.05, 0), (.05, .03), (0, .035)], 'steel', (.26, .6, z1), n=16)


# ---------------------------------------------------------------- дрібне
def washstand(m):
    """умивальник: жерстяний жолоб 3 м, бачок, труба з десятьма кранами на два боки"""
    for y in (-1.35, 0, 1.35):
        for s in (-1, 1): pipe(m, [(s * .36, y, 0), (s * .24, y, .80)], .022, 'steel', 8)
        box(m, -.30, .30, y - .02, y + .02, .58, .62, 'steel', .004); pipe(m, [(0, y, .60), (0, y, 1.62)], .020, 'steel', 8)
    P = [(-.33, .86), (-.24, .68), (.24, .68), (.33, .86)]
    for (a, b), (c, d) in zip(P, P[1:]): n = (b - d, 0, c - a) if abs(b - d) > .01 else (0, 0, 1); sheet(m, [(a, -1.6, b), (c, -1.6, d), (c, 1.6, d), (a, 1.6, b)], (b - d, 0, c - a), 'tin', .006, ((0, 0), (.3, 0), (.3, 1), (0, 1)))
    for s in (-1, 1): sheet(m, [(-.33, s * 1.6, .86), (-.24, s * 1.6, .68), (.24, s * 1.6, .68), (.33, s * 1.6, .86)], (0, s, 0), 'tin', .006); pipe(m, [(s * .33, -1.6, .86), (s * .33, 1.6, .86)], .012, 'tin', 8)
    pipe(m, [(0, -1.5, 1.16), (0, 1.5, 1.16)], .022, 'steel', 12); L, R, z0 = .70, .24, 1.86; turn(m, [(0, -L), (R - .03, -L), (R, -L + .03), (R, -.02), (R + .012, 0), (R, .02), (R, L - .03), (R - .03, L), (0, L)], 'tin', (0, 0, z0), (0, 1, 0), 32, 50)
    for y in (-.5, .5): box(m, -.26, .26, y - .025, y + .025, 1.58, 1.63, 'steel', .004); pipe(m, [((R + .006) * math.cos(q), y, z0 + (R + .006) * math.sin(q)) for q in np.linspace(math.pi, 2 * math.pi, 5 if Z.LOW else 13)], .012, 'steel', 6, bend=0); pipe(m, [(0, y, 1.16), (0, y, z0 - R)], .016, 'steel', 8)
    box(m, -.20, .20, -1.37, 1.37, 1.545, 1.58, 'steel', .004); turn(m, [(.10, 0), (.10, .05), (.07, .07), (0, .07)], 'tin', (0, 0, z0 + R - .015), n=18)
    for k, y in enumerate(np.linspace(-1.3, 1.3, 5)):
        for s in (-1, 1): pipe(m, [(s * .015, y, 1.16), (s * .11, y, 1.16), (s * .13, y, 1.09)], .010, 'steel', 8, bend=.03); pipe(m, [(s * .07, y, 1.16), (s * .07, y, 1.20)], .006, 'steel', 6); box(m, s * .07 - .022, s * .07 + .022, y - .005, y + .005, 1.196, 1.204, 'steel', .001); box(m, *sorted((s * .25, s * .31)), y + .20, y + .28, .872, .90, 'lred' if k == 7 else 'wood', .008) if not Z.LOW and (k + s) % 3 == 0 else None
    pipe(m, [(0, 1.5, .68), (0, 1.5, .25), (.25, 1.85, .03), (.4, 2.5, .025)], .025, 'rubber', 10, bend=.1)


def firewood(m):
    """стос дров 2,4 м з колодою для рубання"""
    r = np.random.default_rng(6); y, z = -1.15, .10
    for s in (-1, 1): pipe(m, [(0, s * 1.28, -.2), (0, s * 1.26, 1.15)], .035, 'wood', 8)
    for k in range(8):
        y = -1.16 + (k % 2) * .075; h = .075 + k * .128
        while y < 1.18:
            q = r.uniform(.060, .078); L = .25 + r.normal(0, .012); x = r.normal(0, .015); n = 6 if Z.LOW else 12; turn(m, [(q, -L), (q, L)], 'bark', (x, y, h), (1, 0, 0), n)
            for s in (-1, 1): Z.cap(m, [np.array([x + s * L, y + q * math.cos(a), h + q * math.sin(a)]) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)], (s, 0, 0), lambda p, nn, c, Y=y, H=h, Q=q: Z.uv('logend', .5 + (p[1] - Y) / Q * .46, .5 + (p[2] - H) / Q * .46))
            y += .152
    turn(m, [(.25, -.05), (.23, .10), (.225, .46)], 'bark', (1.1, .3, 0), n=24); Z.cap(m, [np.array([1.1 + .225 * math.cos(a), .3 + .225 * math.sin(a), .46]) for a in np.linspace(0, 2 * math.pi, 20, endpoint=False)], (0, 0, 1), lambda p, n, c: Z.uv('logend', .5 + (p[0] - 1.1) / .225 * .46, .5 + (p[1] - .3) / .225 * .46))
    for k in range(0 if Z.LOW else 9): a, b = r.uniform(.6, 1.7), r.uniform(-.7, 1.2); q = r.uniform(0, 3); L = .22; face(m, [(a - L * math.cos(q), b - L * math.sin(q), .02), (a + L * math.cos(q), b + L * math.sin(q), .02), (a + .05 * math.sin(q), b - .05 * math.cos(q), .10)], (math.sin(q), -math.cos(q), .5), [Z.uv('plank', *u) for u in ((0, .1), (.25, .1), (.12, .2))]); face(m, [(a - L * math.cos(q), b - L * math.sin(q), .02), (a + L * math.cos(q), b + L * math.sin(q), .02), (a + .05 * math.sin(q), b - .05 * math.cos(q), .10)], (-math.sin(q), math.cos(q), .5), [Z.uv('bark', *u) for u in ((0, .1), (.5, .1), (.25, .4))])


# ---------------------------------------------------------------- маскувальна сітка
def relax(X, Y, h, side, front, step=.5, seed=3, inner=()):
    """поверхня сітки над прямокутником 2X x 2Y: троси на висоті h між стовпами, боки спадають на side метрів назовні до кілків; перед (південь) піднятий"""
    W, N0, S0 = X + side, Y + side, Y + front; xs = np.linspace(-W, W, 2 * round(W / step) + 1); ys = np.linspace(-S0, N0, round((N0 + S0) / step) + 1); A, B = np.meshgrid(xs, ys, indexing='ij'); H = np.full(A.shape, h * .8); fix = np.zeros(A.shape, bool); val = np.zeros(A.shape)
    def pin(x, y, v): i, j = np.abs(xs - x).argmin(), np.abs(ys - y).argmin(); fix[i, j] = True; val[i, j] = max(val[i, j], v)
    px = np.linspace(-X, X, max(2, round(2 * X / 6) + 1)); py = np.linspace(-Y, Y, max(2, round(2 * Y / 5.5) + 1)); poles = [(x, y) for x in px for y in py if abs(x) > X - .01 or abs(y - Y) < .01]
    for y in py:                                                                             # поперечні троси з невеликим провисом
        for x in xs[np.abs(xs) <= X + 1e-6]: pin(x, y, h - .35 * (1 - (x / X) ** 2) * (X / 6))
    for s in (-1, 1):
        for y in ys[(ys >= -Y - 1e-6) & (ys <= Y + 1e-6)]: g = 2 * Y / (len(py) - 1); t = ((y + Y) % g) / g; pin(s * X, y, h - .7 * t * (1 - t))
    r = np.random.default_rng(seed); st = []
    for k, x in enumerate(xs):
        e = k % 4 == 0 or k == len(xs) - 1; pin(x, N0, .05 if e else .30 + r.uniform(0, .12)); st += [(x, N0)] if e else []
        if abs(x) > X: pin(x, -S0, .05 if e else .35)
    for k, y in enumerate(ys):
        e = k % 4 == 0 or k == len(ys) - 1
        for s in (-1, 1): pin(s * W, y, .05 if e else .30 + r.uniform(0, .12)); st += [(s * W, y)] if e else []
    H[fix] = val[fix]
    for _ in range(4000):
        P = np.pad(H, 1, 'edge'); Q = (P[2:, 1:-1] + P[:-2, 1:-1] + P[1:-1, 2:] + P[1:-1, :-2]) / 4 - .030 * step ** 2; Q[fix] = val[fix]; H = Q
    H += np.where(fix, 0, r.normal(0, .028, H.shape)); return A, B, H, poles, py, st


_R = {}


def net(m, X, Y, h, side=2.6, front=.9):
    """сітка на стовпах над технікою"""
    k = (X, Y, h); _R[k] = _R.get(k) or relax(X, Y, h, side, front); A, B, H, poles, py, st = _R[k]; s = 2 if Z.LOW else 1; i = np.unique([*range(0, len(A), s), len(A) - 1]); j = np.unique([*range(0, len(A[0]), s), len(A[0]) - 1]); P = np.stack([A, B, H], 2); SC = 8.
    U = np.stack([(A - A[0, 0]) / SC, np.zeros_like(A)], 2); d = np.hypot(np.gradient(A, axis=0), np.gradient(H, axis=0)); U[..., 0] = np.cumsum(d, 0).mean(1, keepdims=True) / SC; v = np.cumsum(np.hypot(np.gradient(B, axis=1), np.gradient(H, axis=1)), 1).mean(0) / 7.25; v -= v[0]; c = [0, *(2 * round(np.abs(v[::2] - q).argmin()) for q in range(1, int(v[-1] + .3) + 1))]
    v = np.interp(np.arange(len(v)), c + [len(v)], [*range(len(c)), len(c) - 1 + max(v[-1] - len(c) + 1, .05)])[None] * np.ones((len(A), 1)); U[..., 1] = 1 - np.abs(v % 2 - 1)      # по v текстура віддзеркалюється
    G, V = P[np.ix_(i, j)], U[np.ix_(i, j)]; drape(m, G, V, 'net', 'net', flip=False, wrap=True)
    for x, y in poles:
        z = H[np.abs(A[:, 0] - x).argmin(), np.abs(B[0] - y).argmin()]; pipe(m, [(x, y, -.3), (x, y, z + .02)], .055, 'wood', 10); turn(m, [(.22, -.05), (.10, -.015), (0, 0)], 'camo', (x, y, z - .01), n=14)
        if abs(x) > X - .01: e = (math.copysign(side + .9, x), 0); stake(m, (x, y, z - .05), (x + e[0], y, 0))
        if y > Y - .01: stake(m, (x, y, z - .05), (x, y + side + .9, 0))
        if y < -Y + .01: stake(m, (x, y, z - .05), (x * 1.02, y - front - 2.2, 0))
    for y in py: n = 4 if Z.LOW else 16; q = np.linspace(-X, X, n + 1); pipe(m, [(x, y, h - .35 * (1 - (x / X) ** 2) * (X / 6) - .02) for x in q], .010, 'steel', 5, bend=0)
    if not Z.LOW:
        for x, y in st: pipe(m, [(x, y, -.1), (x * 1.004, y * 1.004, .14)], .018, 'wood', 6)


def screen(m, L=10., h=3.2):
    """вертикальний екран із сітки 10 м на трьох стовпах"""
    n, q = (10, 3) if Z.LOW else (40, 10); r = np.random.default_rng(9); G, U = [], []
    for i in range(n + 1):
        x = -L / 2 + L * i / n; t = (x + L / 2) % (L / 2) / (L / 2); top = h - .5 * t * (1 - t); row = [(x, (.10 * math.sin(x * 1.7) + .05 * math.sin(x * 4.1)) * (1 - z) * (1 if 0 < i < n else .3) + .16 * (1 - z) ** 2, .06 + (top - .06) * z) for z in np.linspace(0, 1, q + 1)]; G.append(row); U.append([((x + L / 2) / 8, z * h / 7.25) for z in np.linspace(0, 1, q + 1)])
    drape(m, G, U, 'net', 'net', wrap=True)
    for x in (-L / 2, 0, L / 2): pipe(m, [(x, -.07, -.3), (x, -.07, h + .12)], .050, 'wood', 10); stake(m, (x, -.07, h - .1), (x, -1.9, 0)); stake(m, (x, -.07, h - .1), (x, 1.9, 0))
    pipe(m, [(-L / 2 + L * i / 16, 0, h - .5 * (lambda t: t * (1 - t))((i % 8) / 8)) for i in range(17)], .010, 'steel', 6, bend=0)


if __name__ == '__main__':
    H = ('GLOBAL_no_blend\t0.5',); F = 'field_camp/'; big, small = ((False, 0, 200), (True, 200, 2000)), ((False, 0, 130), (True, 130, 800)); tall = ((False, 0, 220), (True, 220, 3000))
    if 'net' not in ONLY:
        textures(); lg = dict(A=3.13, B=4.88, R=1.75, zr=3.55, poles=(-1.75, 1.75), stoves=((1.2, -1.2), (1.2, 1.2)), win=6)
        for v, n in (('g', 'green'), ('b', 'beige')): K.export(F + 'tent_small_' + n, tent, big, H, v=v); K.export(F + 'tent_large_' + n, tent, big, H, v=v, **lg)
        K.export(F + 'dining_awning', awning, big, H); K.export(F + 'water_trailer', water, small, H); K.export(F + 'generator_trailer', generator, small, H); K.export(F + 'washstand', washstand, small, H); K.export(F + 'firewood', firewood, small, H)
    if 'camp' not in ONLY:
        net_texture(); NET.export(F + 'camo_net_vehicle', net, tall, H, X=3.5, Y=5.5, h=4.2); NET.export(F + 'camo_net_aircraft', net, tall, H, X=7.5, Y=9.5, h=6.5, side=3.5); NET.export(F + 'camo_screen_10m', screen, big, H)
