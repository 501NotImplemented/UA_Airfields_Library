"""Чітка фарба кузовів-КУНГів ЗІЛ-131 (Р-140, Р-409, РСП-10) та Урал: атлас 4096 x 2048 замість 2048 x 1024.

Запуск після make_r140.py, make_ural_kung.py і headlamps.py: python kung_paint.py [тека виводу]. Розгортка й моделі не міняються, атлас, що вже має 4096 точок, пропускається.
Великі плями й бруд лишаються з атласу генератора; додаються дрібне зерно, вигоріла фарба, вертикальні патьоки, відколи до ґрунтовки, подряпини, бризки
та ряди заклепок уздовж каркаса: під зламом борту, над обв'язкою, по кутових стійках і торцях (NVA ZiL-131, Wikimedia Commons; знімок лише переглянуто, не скопійовано).
Приблизні: крок заклепок 45 мм, головка 11 мм. Бруд, відколи й подряпини випадкові. Борти мають спільну ділянку атласу дзеркально, тому стиків, різних для двох бортів, тут немає."""
import os
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool

import cv2
import numpy as np
from PIL import Image

import make_r140 as K131
from library_paths import texture_path
from tileable import noise

K = 2; SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'textures')
B = K131.A.REG
REG = {n: B[n] for n in ('cab', 'cabtop', 'cabfront', 'body', 'bodyend', 'bodytop', 'crear', 'bumper')}
# задок, передок, півширина, низ, злам борту, дах, край даху, межі розгортки z, виріз над колесами (y, z)
GEO = {'zil131_kung': (-.62, 4.10, 1.20, 1.24, 2.84, 3.22, .84, (1.2, 3.3), ()),
       'ural_kung': (-.30, 4.22, 1.22, 1.15, 2.84, 3.26, .80, (1.1, 3.35), ((.26, 1.15), (.60, 1.46), (3.02, 1.46), (3.36, 1.15)))}
STEP, HEAD = .045, .011
PRIMER, RUST, DUST, CHALK, SOOT = (np.array(c, float) for c in ((140, 134, 116), (104, 60, 34), (124, 110, 88), (150, 156, 144), (20, 22, 19)))


def along(a, b):
    """заклепки на відрізку a-b з кроком STEP, без крайніх точок"""
    a, b = np.array(a, float), np.array(b, float); n = max(1, int(round(np.hypot(*(b - a)) / STEP))); return [a + (b - a) * (k + .5) / n for k in range(n)]


def rivets(name, reg):
    """центри заклепок у частках ділянки (u, v догори) та її розмір у метрах"""
    y0, y1, w, zb, zs, zt, xt, (za, zc), notch = GEO[name]; L, H = y1 - y0, zc - za; o = .055
    if reg == 'body':
        low = [(y0 + o, zb), *notch, (y1 - o, zb)]; Q = along((y0 + o, zs - .034), (y1 - o, zs - .034)) + along((y0 + o, zs + .034), (y1 - o, zs + .034))
        for a, b in zip(low, low[1:]): Q += along((a[0], a[1] + .058), (b[0], b[1] + .058))
        for y in (y0 + o, y1 - o): Q += along((y, zb + .08), (y, zs - .06))
        return [((y - y0) / L, (z - za) / H) for y, z in Q], (L, H)
    if reg in ('bodyend', 'crear'):
        Q = along((-w + o, zb + .055), (w - o, zb + .055)) + along((-xt + .02, zt - .05), (xt - .02, zt - .05))
        for s in (-1, 1): Q += along((s * (w - o), zb + .08), (s * (w - o), zs - .02)) + along((s * (w - o), zs + .02), (s * (xt - .03), zt - .06))
        return [((x + 1.25) / 2.5, (z - za) / H) for x, z in Q], (2.5, H)
    if reg == 'bodytop':
        Q = [q for s in (-1, 1) for q in along((s * (xt - .045), y0 + o), (s * (xt - .045), y1 - o))] + [q for y in (y0 + o, y1 - o) for q in along((-xt + .07, y), (xt - .07, y))]
        return [((x + 1.25) / 2.5, (y - y0) / L) for x, y in Q], (2.5, L)
    return [], {'cab': (3.6, 2.9), 'cabtop': (2.5, 3.6), 'cabfront': (2.5, 2.9), 'bumper': (2.5, .27)}[reg]


def discs(shape, P, rx, ry, dy=0):
    """згладжені еліпси з центрами P (точки атласу)"""
    out = np.zeros(shape, np.uint8)
    for x, y in P: cv2.ellipse(out, (int(round(x * 256)), int(round((y + dy) * 256))), (int(rx * 256), int(ry * 256)), 0, 0, 360, 255, -1, cv2.LINE_AA, 8)
    return out / 255.


def ramp(a, lo, hi): return np.clip((a - lo) / (hi - lo), 0, 1)


def layer(name, reg, seed):
    """шари фарби однієї ділянки: [(маска, колір)], множник яскравості, рельєф у точках, зміна блиску"""
    x, y, w, h = (K * q for q in REG[reg]); rng = np.random.default_rng(seed); n = lambda *s: noise(rng, h, w, *s); Q, (mw, mh) = rivets(name, reg); px, pz = w / mw, h / mh
    m = (px + pz) / 2; side = reg not in ('cabtop', 'bodytop'); vy = np.linspace(0, 1, h)[:, None]                                                       # точок на метр
    fine, mid, big = n(.55), n(1.6), n(.05 * pz, .05 * px); cloud = n(.22 * pz, .22 * px)
    mul = 1 + fine * .026 + mid * .010 + n(5) * .005 + big * .012 + cloud * .016; L = []; gl = np.zeros((h, w)); rel = fine * .012 + mid * .02
    fade = ramp(n(.010 * pz, .010 * px) * .5 + big * .35 + n(.10 * pz, 1.5) * .45 + fine * .3, .3, 2.2) * (.09 if Q else .05); L.append((fade, CHALK)); gl -= fade * 60                              # вигоріла, вибілена фарба
    if side:
        col = n(.16 * pz, .9) * .75 + n(.30 * pz, 3.0) * .65; brk = ramp(n(.05 * pz, 1.8) + .5, 0, 1.6)
        run = ramp(col, 1.15, 2.5) * brk; L += [(run * (.17 if Q else .07), CHALK), (ramp(-col, 1.2, 2.8) * brk * (.15 if Q else .05), SOOT)]; gl -= run * 40                                # патьоки від дощу
        low = ramp(vy, .55, 1.0) ** 1.5; spat = ramp(n(.9) * .7 + n(3) * .5 + low * 1.25, 1.9, 2.5) * low; L.append((spat * .55, DUST)); gl -= spat * 60      # бризки болота
    else:
        pool = ramp(n(.10 * pz, .10 * px) * .6 + n(2.5) * .45 + mid * .2, .6, 1.8); L.append((pool * .32, DUST)); gl -= pool * 50                              # пил, що висох із калюж
    if Q:
        P = [(u * w, (1 - v) * h) for u, v in Q]; r = HEAD / 2; head = discs((h, w), P, r * px, r * pz); ring = cv2.GaussianBlur(discs((h, w), P, r * 1.7 * px, r * 1.7 * pz), (0, 0), .8)
        L.append((np.clip(ring - head, 0, 1) * .28, SOOT)); hi = discs((h, w), P, r * .55 * px, r * .5 * pz, -r * .35 * pz); mul = mul + hi * .26 + head * .06
        dome = cv2.GaussianBlur(head, (0, 0), .8); rel = rel + dome * 1.5
        if side:                                                                             # патьок іржі чи бруду під деякими заклепками
            tail = np.zeros((h, w), np.float32)
            for (a, b), k in zip(P, rng.random(len(P))):
                if k < .16: ln = int((.02 + .10 * rng.random()) * pz); i, j = int(round(a)), int(b + r * pz); t = np.linspace(1, 0, ln) * (.35 + .5 * rng.random()); e = min(h, j + ln); tail[j:e, max(0, i - 1):i + 1] = np.maximum(tail[j:e, max(0, i - 1):i + 1], t[:e - j, None])
            L.append((cv2.GaussianBlur(tail, (0, 0), .7) * .55, RUST))
            old = ramp(cv2.GaussianBlur(head, (0, 0), .06 * m) * 9 + big * .35 + mid * .12, .6, 2.2); L.append((old * .10, SOOT))                             # бруд, що осідає вздовж рядів
    # відколи: світлий край фарби, ґрунтовка, у більших - іржа
    field = n(1.1) * .62 + n(3.2) * .55 + big * .38; lvl = 2.72 - (.42 * ramp(vy, .6, 1) if side else 0); chip = ramp(field, lvl, lvl + .10); deep = ramp(field, lvl + .35, lvl + .50)
    L += [(np.clip(cv2.GaussianBlur(chip, (0, 0), 1.0) - chip, 0, 1) * .5, SOOT), (chip * .75, PRIMER), (deep * .9, RUST)]; rel = rel - chip * .5; gl -= chip * 45
    scr = np.zeros((h, w), np.uint8)
    for _ in range(int(7 * mw * mh)):
        a = np.array([rng.random() * w, rng.random() * h]); t = rng.normal(0, .35) + (np.pi / 2 if rng.random() < .25 else 0); d = np.array([np.cos(t), np.sin(t)]) * (.02 + .16 * rng.random() ** 2) * m
        cv2.line(scr, tuple(int(q * 256) for q in a), tuple(int(q * 256) for q in a + d), int(60 + 150 * rng.random()), 1, cv2.LINE_AA, 8)
    s_ = scr / 255. * ramp(mid, -1.2, .6); L.append((s_ * .42, CHALK)); rel = rel - s_ * .25                                                                  # подряпини від гілля
    return (slice(y, y + h), slice(x, x + w)), L, mul, rel, gl


def make(name):
    done = []
    src = {v: Image.open(os.path.join(SRC, '%s_%s.png' % (name, v))) for v in ('green', 'khaki', 'NML')}
    if any(i.width != 2048 for i in src.values()): return name + ': уже оновлено'
    up = lambda i: np.asarray(i.resize((i.width * K, i.height * K), Image.LANCZOS)).astype(np.float32)
    P = [layer(name, reg, 1310 + i + 100 * list(GEO).index(name)) for i, reg in enumerate(REG)]; rng = np.random.default_rng(77)
    for v in ('green', 'khaki'):
        t = up(src[v]); t[..., 3] = np.asarray(src[v].getchannel('A').resize((4096, 2048), Image.NEAREST))
        for at, L, mul, _, _ in P:
            c = t[at][..., :3].copy(); c = cv2.bilateralFilter(c, 0, 14, 7) * mul[..., None]                                                               # розмитий дрібний шум старого атласу геть, межі відколів лишаються
            for mask, col in L: c = c + (col - c) * mask[..., None]
            t[at][..., :3] = c
        for reg in ('tread', 'tside', 'rimtex'):                                              # гума й диск: зерно пилу
            x, y, w, h = (K * q for q in B[reg]); t[y:y + h, x:x + w, :3] *= (1 + noise(rng, h, w, .6) * .05 + noise(rng, h, w, 2) * .04)[..., None]
        done.append(('%s_%s.png' % (name, v), t))
    nm = up(src['NML']); g = nm[..., :2] - 128
    for at, _, _, rel, gl in P:
        e = lambda q, ax: (np.roll(q, -1, ax) - np.roll(q, 1, ax)) / 2
        gx, gy = e(rel, 1), e(rel, 0); ln = np.sqrt(gx ** 2 + gy ** 2 + 1); nm[at][..., 0] = 128 + g[at][..., 0] - 127 * gx / ln; nm[at][..., 1] = 128 + g[at][..., 1] + 127 * gy / ln; nm[at][..., 3] = np.clip(nm[at][..., 3] + gl, 18, 245)
    done.append((name + '_NML.png', nm))
    with ThreadPool(3) as p: p.map(lambda q: Image.fromarray(np.clip(np.round(q[1]), 0, 255).astype(np.uint8), 'RGBA').save(texture_path(q[0]), optimize=True), done)
    return name + ': 4096 x 2048'


if __name__ == '__main__':
    with Pool(2) as p: print('\n'.join(p.map(make, GEO)))
