"""Сліди експлуатації на готовій текстурі літака: заклепки вздовж наявних швів, різний тон панелей, вигоряння згори, патьоки, бруд у швах і на череві, сколи, нерівний блиск.

Скрипт розкладає модель по її ж розгортці: кожен піксель знає своє місце й нахил на літаку, тому плями не рвуться на межах клаптиків, а патьоки течуть униз.
Нових швів чи лючків не вигадує: заклепки йдуть лише вздовж швів, які вже є в мапі нормалей. Скло (прозорість) не чіпає.
Повторний запуск нічого не змінює: оброблений PNG має мітку ua_weather. Після генератора літака запускати наново.

Запуск: python aircraft_weathering.py [--out тека] [--force 0.8] [--rivets 0] об'єкт.obj ...   (лівреї зі спільною мапою нормалей - одним викликом)"""
import collections
import os
import re
import sys

import cv2
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

Image.MAX_IMAGE_PIXELS = None
TAG = 'ua_weather'


def read(path):
    """грані першого LOD: позиція (x, y ніс, z вгору), нормаль, UV"""
    V, I, T, lod = [], [], [], 0; tex = nml = None
    for l in open(path):
        p = l.split()
        if not p: continue
        if p[0] == 'VT': V.append(p[1:9])
        elif p[0] in ('IDX', 'IDX10'): I += map(int, p[1:])
        elif p[0] == 'ATTR_LOD': lod += 1
        elif p[0] == 'TRIS' and lod <= 1: T.append((int(p[1]), int(p[2])))
        elif p[0] == 'TEXTURE' and len(p) > 1: tex = l.split(None, 1)[1].strip()
        elif p[0] == 'TEXTURE_NORMAL': nml = re.sub(r'^[\d.]+\s+', '', l.split(None, 1)[1].strip())
    V = np.array(V, np.float32); q = V[np.array(I)[np.concatenate([np.arange(a, a + n) for a, n in T])]].reshape(-1, 3, 8); o = q.copy(); o[..., 1], o[..., 2] = -q[..., 2], q[..., 1]; o[..., 4], o[..., 5] = -q[..., 5], q[..., 4]
    d = os.path.dirname(os.path.abspath(path)); return o, os.path.normpath(os.path.join(d, tex)), os.path.normpath(os.path.join(d, nml)) if nml else None


def raster(Q, w, h):
    """мапи розміром w x h: позиція, нормаль, пікселів на метр (0 - пусто)"""
    P, N, D = np.zeros((h, w, 3), np.float32), np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32); uv = np.stack([Q[..., 6] * w, (1 - Q[..., 7]) * h], -1) - .5
    A = np.linalg.norm(np.cross(Q[:, 1, :3] - Q[:, 0, :3], Q[:, 2, :3] - Q[:, 0, :3]), axis=1) / 2; e, f = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]; ppm = np.sqrt(np.abs(det) / 2 / np.maximum(A, 1e-9))
    lo, hi = np.floor(uv.min(1)).astype(int), np.ceil(uv.max(1)).astype(int); ok = (np.abs(det) > .02) & (A > 1e-7) & (ppm > 25) & (ppm < 6000)
    for i in np.nonzero(ok)[0]:
        x0, y0, x1, y1 = max(lo[i, 0], 0), max(lo[i, 1], 0), min(hi[i, 0] + 1, w), min(hi[i, 1] + 1, h)
        if x1 <= x0 or y1 <= y0: continue
        X, Y = np.meshgrid(np.arange(x0, x1) - uv[i, 0, 0], np.arange(y0, y1) - uv[i, 0, 1]); b = (X * f[i, 1] - Y * f[i, 0]) / det[i]; c = (Y * e[i, 0] - X * e[i, 1]) / det[i]; m = (b >= -.02) & (c >= -.02) & (b + c <= 1.02)
        if not m.any(): continue
        k = np.stack([1 - b[m] - c[m], b[m], c[m]], 1).astype(np.float32); y, x = np.nonzero(m); y += y0; x += x0; P[y, x] = k @ Q[i, :, :3]; N[y, x] = k @ Q[i, :, 3:6]; D[y, x] = ppm[i]
    return P, N / np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-6), D


class Noise:
    """плавний просторовий шум, середнє 0, розкид близько 1"""
    def __init__(self, seed): self.g = np.random.default_rng(seed).normal(0, 1, (64, 64, 64)).astype(np.float32)

    def __call__(self, p, cell, k=0):
        q = p / np.asarray(cell, np.float32) + 17.3 * (k + 1) + 512; i = np.floor(q).astype(np.int32); f = q - i; f = f * f * (3 - 2 * f); o = 0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1): o = o + self.g[(i[:, 0] + a) & 63, (i[:, 1] + b) & 63, (i[:, 2] + c) & 63] * (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if c else 1 - f[:, 2])
        return o * 1.75


def seams(nm):
    """шви з мапи нормалей: довгі тонкі борозни; дрібні крапки (заклепки) і суцільний рельєф (протектор) відкинуто"""
    r = np.abs(nm[..., 0].astype(np.int16) - 127) + np.abs(nm[..., 1].astype(np.int16) - 127); m = cv2.morphologyEx((r > 11).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m[cv2.blur(m.astype(np.float32), (25, 25)) > .38] = 0; n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); keep = (np.maximum(st[:, 2], st[:, 3]) >= 22) & (st[:, 4] < .5 * st[:, 2] * st[:, 3] + 8 * np.maximum(st[:, 2], st[:, 3])); keep[0] = False
    return keep[lab].astype(np.uint8)


CLOTH = ('trike', 'mi2_canvas_cover')                                                     # тканина й склопластик: без заклепок


def rivets(line, D):
    """центри заклепок (x, y, ppm) у пікселях: по обидва боки швів із кроком близько 35 мм"""
    dist = cv2.distanceTransform(1 - line, cv2.DIST_L2, 5); out = []; h, w = line.shape
    for lo, hi in ((25, 90), (90, 180), (180, 360), (360, 6000)):                             # ділянки з різною густотою розгортки
        p = float(np.median(D[(D >= lo) & (D < hi)])) if ((D >= lo) & (D < hi)).any() else 0
        if not p: continue
        off, step = max(2.2, .017 * p), max(4.5, .035 * p)
        for c in cv2.findContours((dist <= off).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            c = c[:, 0].astype(np.float32)
            if len(c) < 24: continue
            c = np.stack([np.convolve(np.pad(c[:, k], 3, 'wrap'), np.ones(7) / 7, 'valid') for k in (0, 1)], 1); s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))]); t = np.arange(step / 2, s[-1], step); q = np.stack([np.interp(t, s, c[:, k]) for k in (0, 1)], 1)
            i = q.round().astype(int); ok = (i[:, 0] > 2) & (i[:, 0] < w - 3) & (i[:, 1] > 2) & (i[:, 1] < h - 3); q, i = q[ok], i[ok]; d = D[i[:, 1], i[:, 0]]; ok = (d >= lo) & (d < hi); out.append(np.concatenate([q[ok], d[ok, None]], 1))
    return np.concatenate(out) if out else np.zeros((0, 3), np.float32)


def stamp(shape, R, k, radius):
    """мапа 0..1 із кружечками заклепок; k - масштаб з пікселів швів у пікселі мапи"""
    o = np.zeros(shape, np.float32)
    if not len(R): return o
    x, y, r = (R[:, 0] + .5) * k - .5, (R[:, 1] + .5) * k - .5, np.maximum(radius * R[:, 2] * k, .75); n = int(min(6, np.ceil(r.max() + 1)))
    for a in range(-n, n + 1):
        for b in range(-n, n + 1):
            i, j = np.floor(x).astype(int) + a, np.floor(y).astype(int) + b; ok = (i >= 0) & (j >= 0) & (i < shape[1]) & (j < shape[0]); np.maximum.at(o, (j[ok], i[ok]), np.clip(r + .5 - np.hypot(i - x, j - y), 0, 1)[ok].astype(np.float32))
    return o


def fields(Q, nm, seed):
    """усе, що спільне для всіх ліврей моделі, у роздільності мапи нормалей"""
    h, w = nm.shape[:2]; k = max(1, 2048 // max(h, w)); H, W = h * k, w * k; P, N, D = raster(Q, W, H); m = D > 0; line = cv2.resize(seams(nm), (W, H), interpolation=cv2.INTER_NEAREST); line[~m] = 0; p, n = P[m], N[m]; f = Noise(seed); z0 = p[:, 2].min(); span = max(p[:, 2].max() - z0, .5)
    L = cv2.GaussianBlur(line.astype(np.float32), (0, 0), 2.2)[m]; wide = cv2.GaussianBlur(line.astype(np.float32), (0, 0), 7)[m]; _, lab = cv2.connectedComponents(((line == 0) & m).astype(np.uint8), connectivity=4); tone = np.random.default_rng(seed + 1).normal(0, 1, lab.max() + 1).astype(np.float32)[lab][m]
    big, mid, fine = f(p, 1.7) * .7 + f(p, .75, 1) * .5, f(p, .24, 2), f(p, .05, 3); up, side, down = np.clip(n[:, 2], 0, 1), np.clip(1 - np.abs(n[:, 2]) * 1.5, 0, 1), np.clip(-n[:, 2] * 1.3 - .25, 0, 1)
    rain = np.clip(f(p, (.9, .05, 1.5), 4) * .7 + f(p, (.9, .02, .8), 5) * .5 - .55, 0, 1.4) * side                      # патьоки вниз по бортах
    flow = np.clip(f(p, (.05, .95, .9), 6) * .7 + f(p, (.02, .45, .9), 7) * .5 - .6, 0, 1.4) * np.maximum(up, down) ** 2     # патьоки за потоком
    low = np.clip(1 - (p[:, 2] - z0) / (.45 * span), 0, 1) * (.5 + .5 * np.clip(big + .4, 0, 1)); grime = np.clip(L * 1.3, 0, 1) * (.45 + .3 * np.clip(mid + .6, 0, 2)) + np.clip(wide * .8, 0, .5) * np.clip(mid, 0, 1.5)
    dirt = np.clip(.20 * grime + .12 * rain + .13 * flow + .10 * low * (.4 + down) + .10 * down * np.clip(big + mid * .6, 0, 2), 0, .42)
    light = .022 * tone + .026 * big + .014 * mid + .008 * fine; fade = up * (.55 + .3 * np.clip(big, -1, 1.5)); chip = np.clip((f(p, .008, 8) + .5 * f(p, .03, 9) - 2.75 + 1.0 * np.clip(wide * 1.6, 0, 1) + .35 * np.clip(big, -1, 1)) * 2.2, 0, 1) * (wide > .06)
    R = rivets(line, np.where(m, D, 0))

    def g(v): o = np.zeros((H, W), np.float32); o[m] = v; return o
    return dict(k=k, m=m, R=R, dirt=g(dirt), light=g(light), fade=g(fade), chip=g(chip), wet=g(.55 * mid + .5 * big + .3 * fine))


def spread(a, m, n=6):
    """продовжує поле за край клаптика, щоб масштабування не тягло туди нуль"""
    w = m.astype(np.float32); s = cv2.GaussianBlur(a * w, (0, 0), n / 2); t = cv2.GaussianBlur(w, (0, 0), n / 2); return np.where(m, a, np.where(t > .002, s / np.maximum(t, 1e-6), 0)).astype(np.float32)


def paint(im, F, force):
    """кольорова текстура"""
    a = np.asarray(im).astype(np.float32); rgb = a[..., :3]; H, W = rgb.shape[:2]; g = lambda k: cv2.resize(spread(F[k], F['m']), (W, H), interpolation=cv2.INTER_CUBIC); q = W / F['m'].shape[1]; solid = (a[..., 3] > 250).astype(np.float32) if a.shape[2] == 4 else np.ones((H, W), np.float32)
    dark = rgb.max(2); mask = solid * np.clip((dark - 14) / 40, .25, 1) * force; dirt, light, fade, chip = (g(k) * mask for k in ('dirt', 'light', 'fade', 'chip')); dirt = np.clip(dirt, 0, .5) * np.clip(1.25 - dark / 350, .52, 1)      # на білій фарбі той самий бруд помітніший
    grey = rgb.mean(2, keepdims=True); rgb = rgb + (grey - rgb) * np.clip(fade * .13, 0, .3)[..., None]; rgb = rgb * (1 + light + fade * .030 * np.clip(1.5 - dark / 170, 0, 1))[..., None]; rgb = rgb * (1 - dirt * .55)[..., None] + (np.array((74, 67, 56), np.float32) - rgb) * (dirt * .45)[..., None]
    rv = stamp((H, W), F['R'], q, .0048) * mask; hi = np.roll(rv, (1, 1), (0, 1)) * (rv < .3); rgb = rgb * (1 - .30 * rv + .10 * hi)[..., None]; c = np.clip(chip, 0, 1)[..., None] * .55; rgb = rgb + (np.array((150, 152, 149), np.float32) - rgb) * c * np.clip(np.abs(dark - 158) / 60, .3, 1)[..., None]
    a[..., :3] = rgb; return Image.fromarray(a.clip(0, 255).round().astype(np.uint8), im.mode)


def relief(nm, F, force):
    """мапа нормалей: опуклі головки заклепок і нерівний блиск; знаки як у tileable.normal_map"""
    H, W = nm.shape[:2]; o = nm.astype(np.float32); g = lambda k: cv2.resize(spread(F[k], F['m']), (W, H), interpolation=cv2.INTER_AREA); m = cv2.resize(F['m'].astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) * force; h = cv2.GaussianBlur(stamp((H, W), F['R'], 1 / F['k'], .0042), (0, 0), .6)
    o[..., 0] -= (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 17 * m; o[..., 1] += (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 17 * m
    shiny = np.clip((o[..., 3] - 20) / 60, 0, 1) * m; o[..., 3] += shiny * (g('wet') * 15 - g('dirt') * 170 - g('fade') * 9); return o.clip(0, 255).round().astype(np.uint8)


def save(im, path, out):
    p = os.path.join(out, os.path.basename(path)) if out else path; t = PngInfo(); t.add_text(TAG, '1'); im.save(p, compress_level=9, pnginfo=t)


def main():
    A = sys.argv[1:]; out, force, riv = None, 1., True
    while A and A[0].startswith('--'):
        k, v = A[:2]; A = A[2:]
        if k == '--out': out = v
        elif k == '--force': force = float(v)
        elif k == '--rivets': riv = v != '0'
        else: sys.exit('невідомий параметр ' + k)
    G = collections.OrderedDict()
    for f in A:
        q, t, n = read(f)
        if n is None: print('без мапи нормалей', f); continue
        if TAG in Image.open(t).info: print('уже оброблено', os.path.basename(t)); continue
        G.setdefault(n, []).append((q, t))
    for n, L in G.items():
        nm = Image.open(n); done = TAG in nm.info; a = np.asarray(nm.convert('RGBA')); seed = sum(map(ord, os.path.basename(n))) % 9973; F = None; size = 0
        for t in dict.fromkeys(t for _, t in L):
            q = np.concatenate([o for o, u in L if u == t])                       # кілька об'єктів на одній текстурі: деталі кожного
            if F is None or len(q) != size: F, size = fields(q, a, seed), len(q); F['R'] = F['R'][:0] if not riv or os.path.basename(n).startswith(CLOTH) else F['R']
            im = Image.open(t); im = im if im.mode in ('RGB', 'RGBA') else im.convert('RGBA'); save(paint(im, F, force), t, out); print('%s: заклепок %d, покрито %.0f%%' % (os.path.basename(t), len(F['R']), F['m'].mean() * 100), flush=True)
        if not done and F is not None: save(Image.fromarray(relief(a, F, force), 'RGBA'), n, out)


if __name__ == '__main__': main()
