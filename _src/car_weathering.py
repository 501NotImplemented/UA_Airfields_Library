"""Зношена фарба легкових: вицвілий дах і капот, пил на порогах, патьоки, сколи до ґрунту й іржі по нижніх кромках, нерівний блиск.

Останній крок після make_cars.py paint і headlamps.py: python car_weathering.py [тека виводу]. Малюнок іде за місцем на кузові, тож швів фактури не видно; повторний запуск нічого не міняє (позначка в самому PNG)."""
import os
import sys

ARGV = sys.argv[1:]      # make_cars забирає sys.argv собі, тому зберегти до імпорту

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

import baked_glass as G
import headlamps as H
import make_cars as C

NOTE = 'car_weathering'


def atlas(f, w, h):
    """місце на кузові й нормаль для кожного пікселя фактури (ближній LOD, непрозоре)"""
    L, A, I, _ = G.parse(f); P = np.c_[A[:, 0], -A[:, 2], A[:, 1]]; N = np.c_[A[:, 3], -A[:, 5], A[:, 4]]; pos = np.zeros((h, w, 3), np.float32); nor = np.zeros((h, w, 3), np.float32); hit = np.zeros((h, w), bool); a, n = next((a, n) for _, l, a, n in H.runs(L) if l == 1 and n)
    for t in I[a:a + n].reshape(-1, 3):
        q = np.c_[A[t, 6] * w, (1 - A[t, 7]) * h]; x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 1, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 2, (w, h)); d = (q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (q[1, 1] - q[0, 1])
        if abs(d) < 1e-9 or x1 <= x0 or y1 <= y0: continue
        yy, xx = np.mgrid[y0:y1, x0:x1] + .5; u = ((xx - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (yy - q[0, 1])) / d; v = ((q[1, 0] - q[0, 0]) * (yy - q[0, 1]) - (xx - q[0, 0]) * (q[1, 1] - q[0, 1])) / d; e = 1.2 / max(np.sqrt(abs(d)), 1); k = (u > -e) & (v > -e) & (u + v < 1 + e)
        b = np.stack([1 - u - v, u, v], -1)[k]; pos[y0:y1, x0:x1][k] = b @ P[t]; nor[y0:y1, x0:x1][k] = b @ N[t]; hit[y0:y1, x0:x1] |= k
    return pos, nor, hit


def noise(P, scale, seed, hit):
    """плавний шум у просторі: тривимірна решітка з лінійною інтерполяцією"""
    p = P[hit]; r = np.random.default_rng(seed); g = r.normal(size=(32, 32, 32)).astype(np.float32); q = p / np.asarray(scale, np.float32); i = np.floor(q).astype(int); f = q - i; f = f * f * (3 - 2 * f); o = 0
    for c in range(8): s = [(c >> k) & 1 for k in range(3)]; o = o + g[(i[..., 0] + s[0]) % 32, (i[..., 1] + s[1]) % 32, (i[..., 2] + s[2]) % 32] * ((f[..., 0] if s[0] else 1 - f[..., 0]) * (f[..., 1] if s[1] else 1 - f[..., 1]) * (f[..., 2] if s[2] else 1 - f[..., 2]))
    full = np.zeros(hit.shape, np.float32); full[hit] = o * 1.6; return full


def main():
    out = ARGV[0] if ARGV else '..'; T = os.path.join(out, 'textures')
    only = ARGV[1].split(',') if len(ARGV) > 1 else list(C.KINDS)
    for car, kinds in ((k, C.KINDS[k]) for k in only):
        fs = {v: os.path.join(T, '%s_%s.png' % (car, v)) for v in kinds}; done = [NOTE in Image.open(f).info for f in fs.values()]
        if any(done): print(car, 'уже зроблено'); continue
        v0 = next(iter(kinds)); w, h = Image.open(fs[v0]).size; pos, nor, hit = atlas(os.path.join(out, 'objects/vehicles/%s_%s.obj' % (car, v0)), w, h); z = pos[..., 2]; up = np.clip(nor[..., 2], 0, 1); side = np.clip(1 - np.abs(nor[..., 2]) * 1.4, 0, 1)
        # маска фарби: пікселі, що міняються між кольорами одного кузова
        ims = {v: np.asarray(Image.open(f).convert('RGBA')).astype(np.float32).copy() for v, f in fs.items()}; L = list(ims.values()); dif = np.max([np.abs(a[..., :3] - L[0][..., :3]).max(2) for a in L[1:]], 0); mask = (cv2.GaussianBlur((dif > 26).astype(np.float32), (0, 0), .8) * hit * (L[0][..., 3] > 250))[..., None]
        use = mask[..., 0] > .01; big, mid, fine, dots = noise(pos, .42, 1, use), noise(pos, .09, 2, use), noise(pos, .018, 3, use), noise(pos, .0065, 4, use); run = noise(pos, (.016, .016, .55), 5, use) * .7 + noise(pos, (.045, .045, .8), 6, use) * .5
        sun = np.clip(up * .20 * (1 + .45 * big + .25 * mid), 0, .34); dust = np.clip((.52 - z) * .95 + .10 * mid + .06 * run, 0, .42) * (z < .60) + np.clip(up * (.05 + .05 * mid), 0, .12); streak = np.clip(run - .55, 0, 1) * side * np.clip((1.0 - z) * 1.4, .15, 1) * .20
        low = np.clip((.46 - z) / .22, 0, 1); front = np.clip(pos[..., 1] - 1.5, 0, .5) * 1.1 * (z < .85); chip = np.clip((dots + .35 * mid - 3.25 + 1.15 * low + .55 * front) * 2.4, 0, 1); rust = np.clip((fine * .7 + mid * .8 - 2.35 + 1.05 * low) * 1.8, 0, 1) * (z < .5) * .75
        for v, a in ims.items():
            rgb = a[..., :3]; c = np.array(kinds[v], np.float32); dark = sum(kinds[v]) < 140; o = rgb * (1 + (.030 * big + .022 * mid + .012 * fine)[..., None]); grey = o.mean(2, keepdims=True); o = o + (grey * .45 + c * .35 + 52 - o) * sun[..., None] * (.55 if dark else .8)
            for m, col in ((streak * (.6 if dark else 1), (84, 76, 64)), (dust * (.6 if dark else 1), (132, 121, 102)), (rust, (104, 58, 32)), (chip * .85, (96, 74, 58))): o = o + (np.array(col, np.float32) * (1 + .10 * fine[..., None]) - o) * m[..., None]
            a[..., :3] = rgb * (1 - mask) + o * mask; info = PngImagePlugin.PngInfo(); info.add_text(NOTE, '1'); Image.fromarray(a.clip(0, 255).astype(np.uint8)).convert(Image.open(fs[v]).mode).save(fs[v], pnginfo=info, compress_level=6)
        n = os.path.join(T, car + '_NML.png'); N = np.asarray(Image.open(n).convert('RGBA')).astype(np.float32).copy(); s = N.shape[1]; k = lambda q: cv2.resize(q.astype(np.float32), (s, N.shape[0]), interpolation=cv2.INTER_AREA); g = -70 * sun - 260 * dust * .6 - 190 * rust - 120 * chip - 90 * streak + 7 * big + 5 * mid; N[..., 3] += k(g) * k(mask[..., 0]); Image.fromarray(N.clip(0, 255).astype(np.uint8), 'RGBA').save(n, compress_level=6)
        print(car, 'фарби', round(float(mask.mean()), 3), 'сколів', round(float((chip * mask[..., 0] > .5).sum() / max((mask > .5).sum(), 1)), 4))


if __name__ == '__main__': main()
