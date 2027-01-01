"""Списані літальні апарати на покинутих полях: aircraft/wreck_mi8_blue (фюзеляж на брусах без лопатей і шасі), aircraft/wreck_an24_white (на шасі, без гвинтів).

Джерело - готові об'єкти бібліотеки mi8_blue і an24_white (автори моделей і ліцензії - у make_mi8.py та make_an24.py).
Зміни: знято гвинти, у Мі-8 ще шасі; прапори зафарбовано, фарба вигоріла й облізла до ґрунту та металу, патьоки, бруд, мох. Узагальнено, не за фото конкретного борту.
Осі: x праворуч, y вперед, z вгору. Запуск: python make_wreck_aircraft.py [тека виводу]"""
import os

import cv2
import numpy as np
from PIL import Image

import make_mig29 as M
import make_wrecks as W
from library_paths import LIBRARY, object_path, texture_path
from xpobj import Mesh, write_obj8


def mi8(lo, hi, rad, c):
    """деталі гвинтів і шасі: межі деталі, найбільший радіус від осі несного гвинта, середина"""
    return (lo[:, 2] > 3.75) & (rad > .62) | (hi[:, 0] < -.35) & (hi[:, 1] < -8) & (lo[:, 2] > 2.6) & (hi[:, 2] - lo[:, 2] > .9) | (lo[:, 2] < .47) | (np.maximum(-lo[:, 0], hi[:, 0]) > 1.85) & (hi[:, 2] < 3.4)


def an24(lo, hi, rad, c): return (lo[:, 1] > 5.33) & (np.abs(c[:, 0]) > 2.2) | (lo[:, 1] > 5.15) & (hi[:, 1] > 5.9) & (np.abs(c[:, 0]) > 2.2)


# marks - де зафарбувати знаки: (|x| від, y0, y1, z0, z1)
AIR = {'mi8_blue': dict(drop=mi8, axis=(0, 2.77), blocks=[4.9, .7], bx=.50, sink=.10, pitch=.5, roll=1.5, marks=[(.8, 5.42, 5.98, 2.17, 2.56)], bare=.10, lod=(400, 4000), seed=31),
       'an24_white': dict(drop=an24, axis=(0, 0), blocks=[], bx=0, sink=0, pitch=0, roll=0, marks=[(.35, 5.55, 6.60, 2.80, 3.42)], bare=.07, lod=(600, 6000), seed=37, core=((3.97, 5.2146, 3.148), .36))}


def strip(t, C, whole):
    k = W.parts(t) if whole else np.arange(len(t)); u, k = np.unique(k, return_inverse=True); n = len(u); p = t[..., :3]; lo, hi, rad = np.full((n, 3), 99.), np.full((n, 3), -99.), np.zeros(n)
    np.minimum.at(lo, k, p.min(1)); np.maximum.at(hi, k, p.max(1)); np.maximum.at(rad, k, np.hypot(p[..., 0] - C['axis'][0], p[..., 1] - C['axis'][1]).max(1)); dead = C['drop'](lo, hi, rad, (lo + hi) / 2); return t[~dead[k]]


def bulkhead(t, C):
    """кок знято: кок має спільні вершини з внутрішньою стінкою каналу, тож знімається за місцем; перегородка врівень зі стінкою закриває гондолу всередині; колір - з темного каналу поруч"""
    (x, y, z), r = C['core']; cone = (t[..., 1].min(1) > y - .002) & (np.hypot(np.abs(t[..., 0]) - x, t[..., 2] - z).max(1) < r + .006); print('кок, граней', cone.sum()); t = t[~cone]; V = t.reshape(-1, t.shape[-1]); add = []; a = np.linspace(0, 2 * np.pi, 49)
    for s in (-1, 1):
        near = V[np.argmin(np.linalg.norm(V[:, :3] - (s * x, y - .33, z + r + .02), axis=1))]; print('перегородка: зразок', near[:3].round(3)); P = np.stack([s * x + r * np.cos(a), np.full(49, y), z + r * np.sin(a)], 1)
        for i in range(48):
            q = np.tile(near, (3, 1)); q[:, :3] = (s * x, y, z), P[i + 1], P[i]; q[:, 3:6] = 0, 1, 0; add.append(q)
    return np.concatenate([t, np.array(add, t.dtype)])


def main(name, C):
    src = W.read(os.path.join(LIBRARY, 'objects', 'aircraft', name + '.obj')); base = name.split('_')[0]; rng = np.random.default_rng(C['seed']); panes = [np.concatenate([t for l, b, t in src if l == k and b] or [np.zeros((0, 3, 8), np.float32)]) for k in (0, 1)]; src = [q for q in src if not q[1]]
    rgba = np.asarray(Image.open(os.path.join(LIBRARY, 'textures', name + '.png')).convert('RGBA')).astype(np.float32); h, w = rgba.shape[:2]; N = max(h, w); rgb = rgba[..., :3].copy()
    nmp = next(l.split()[1] for l in open(os.path.join(LIBRARY, 'objects', 'aircraft', name + '.obj')) if l.startswith('TEXTURE_NORMAL') or l.startswith('TEXTURE_MAP')); nm = np.asarray(Image.open(os.path.join(LIBRARY, 'objects', 'aircraft', nmp)).convert('RGBA').resize((w, h))).astype(np.float32)
    near, far = (np.concatenate([t for l, b, t in src if l == k]) for k in (0, 1)); near, far = strip(near, C, True), strip(far, C, False); near = bulkhead(near, C) if 'core' in C else near
    P, Q, K = W.raster(near, N); P, Q, K = P[::N // h, ::N // w], Q[::N // h, ::N // w], K[::N // h, ::N // w]; z, up, wall = P[..., 2], np.clip(Q[..., 2], 0, 1), 1 - np.abs(Q[..., 2])
    for x, y0, y1, z0, z1 in C['marks']:      # знаки: рівний прямокутник кольору довколишньої обшивки
        q = K & (np.abs(P[..., 0]) > x) & (P[..., 1] > y0) & (P[..., 1] < y1) & (P[..., 2] > z0) & (P[..., 2] < z1); r, g, b = (rgb[..., i] for i in range(3)); odd = q & ((r > 120) & (b < 130) | (b - r > 70) & (g > 85)); odd = cv2.dilate(odd.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        around = cv2.dilate(odd.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0; ok = around & ~odd & K & (rgb.mean(2) > 55); print('знаки', odd.sum()); rgb[odd] = np.median(rgb[ok], 0) if ok.any() else rgb[odd]
    P0 = P.reshape(-1, 3).astype(np.float32); wrp = np.stack([M.noise3(P0, .02, (.25,) * 3, 90 + i) for i in range(3)], 1) * .06 + np.stack([M.noise3(P0, .01, (.06,) * 3, 95 + i) for i in range(3)], 1) * .018; PW = (P0 + wrp).astype(np.float32)
    n = lambda s, k: M.noise3(PW, .012, s, C['seed'] + k).reshape(h, w); smooth = lambda a, b, v: (lambda q: q * q * (3 - 2 * q))(np.clip((v - a) / (b - a), 0, 1))
    big, mid, fine, run = n((1.3, 1.3, 1.2), 1), n((.35, .35, .35), 2), n((.07, .07, .07), 3), n((.07, .07, 1.5), 4); grey = rgb.mean(2, keepdims=True); dark = (grey[..., 0] < 62) & (rgb.max(2) - rgb.min(2) < 26)      # шибки, гума, антиобмерзач
    old = rgb * .58 + grey * .42; old = old * .84 + 24 * (grey / 255 + .2); old *= (1 + .05 * np.clip(big, -2, 2) + .03 * np.clip(mid, -2, 2))[..., None]
    grime = np.clip(.16 + .12 * big + .10 * mid + .30 * np.clip(run - .35, 0, 1.6) * wall + .22 * up, 0, .62)[..., None]; old = old * (1 - grime) + np.array((92, 86, 72)) * (.75 + .25 * grey / 255) * grime
    moss = (np.clip(up - .35, 0, .65) * np.clip(big + .5 * mid + .1, 0, 1.2))[..., None] * .62; old = old * (1 - moss) + np.array((82, 88, 58)) * moss
    f = .55 * big + .55 * mid + .40 * fine + .45 * up; cut = np.quantile(f[K], 1 - C['bare']); bare = smooth(cut - .03, cut + .10, f) * ~dark; edge = smooth(cut - .20, cut - .02, f) * (1 - bare) * ~dark      # edge - жовтий ґрунт по краю облізлого місця
    metal = np.array((122, 124, 122)) * (1 + .07 * np.clip(fine, -2, 2) - .10 * np.clip(run, 0, 1.5) * wall)[..., None]; old = old * (1 - .45 * edge[..., None]) + np.array((138, 132, 92)) * .45 * edge[..., None]; out = old * (1 - bare[..., None]) + metal * bare[..., None]
    dust = (np.clip(.30 + .12 * mid + .25 * np.clip(run, -1, 1.5) + .15 * up, .08, .6) * dark)[..., None]; out = out * (1 - dust) + np.array((104, 100, 88)) * dust; out[~K] = rgb[~K]
    nm[..., 2] = np.where(K, nm[..., 2] * .4 * (1 - bare) + 150 * bare, nm[..., 2]); nm[..., 3] = np.where(K, np.minimum(nm[..., 3], 130) * .45 * (1 - bare) + 70 * bare, nm[..., 3]); pit = (bare - .5 * edge) * 1.5; keep = K; nm[..., 0][keep] += ((np.roll(pit, -1, 1) - np.roll(pit, 1, 1)) * 8)[keep]; nm[..., 1][keep] -= ((np.roll(pit, -1, 0) - np.roll(pit, 1, 0)) * 8)[keep]
    solid = {k: W.settle(t, C) for k, t in ((0, near), (1, far))}; wood = Mesh()
    if C['blocks']:
        H, L = 64 * h // 2048, 288 * w // 2048; y, x = W.free(K, H + 8, L + 8) + 4; q = np.stack([np.broadcast_to(np.arange(L)[None] / L * 1.2, (H, L)), np.broadcast_to(np.arange(H)[:, None] / H * .7, (H, L)), np.zeros((H, L))], 2).reshape(-1, 3).astype(np.float32); g1, g2 = (M.noise3(q, .004, s, 60 + i).reshape(H, L) for i, s in enumerate(((.5, .012, 1), (.16, .03, 1))))
        wd = np.array((112, 102, 88)) * ((1 + .13 * np.clip(g1, -2, 2) + .07 * g2) * (1 - .55 * smooth(1.1, 1.7, g1)))[..., None]; e = L - H; yy, xx = np.mgrid[:H, :H] / H - .5; rr = np.hypot(xx + .12, yy - .08); wd[:, e:] = np.array((104, 92, 76)) * (1 + .12 * np.sin(rr * 70) - .25 * (rr > .52))[..., None]
        out[y - 3:y + H + 3, x - 3:x + L + 3] = cv2.copyMakeBorder(wd.astype(np.float32), 3, 3, 3, 3, cv2.BORDER_REPLICATE); nm[y - 3:y + H + 3, x - 3:x + L + 3] = (128, 128, 0, 14); wood = W.cribs(solid[0], C, ((x + 2) / w, 1 - (y + H - 2) / h, (x + e - 2) / w, 1 - (y + 2) / h, (x + e + 2) / w, (x + L - 2) / w), rng)
    clear = rgba[..., 3] < 200; out[clear] = (104, 104, 92); al = np.where(clear, 150, 255)[..., None]; out = np.concatenate([out, al], 2) if clear.any() else out      # скло кабіни в пилюці
    Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(texture_path('wreck_%s.png' % name), compress_level=9); ns = Image.fromarray(nm.clip(0, 255).astype(np.uint8), 'RGBA'); ns.resize((min(w, 2048), min(h, 2048 * h // w)), Image.BOX).save(texture_path('wreck_%s_NML.png' % base), compress_level=9)
    lods, D = [], [0] + list(C['lod'])
    for l in (0, 1): m = Mesh(); m.tris = [tuple((tuple(p[:3]), tuple(p[3:6]), tuple(p[6:8])) for p in t) for t in solid[l]] + wood.tris; g = Mesh(); g.tris = [tuple((tuple(p[:3]), tuple(p[3:6]), tuple(p[6:8])) for p in t) for t in (W.settle(panes[l], C) if len(panes[l]) else [])]; lods.append((D[l], D[l + 1], [(m, ['ATTR_no_blend\t0.5']), (g, ['ATTR_blend'])] if g.tris else [(m, [])]))
    write_obj8(object_path('aircraft/wreck_%s.obj' % name), lods, '../../textures/wreck_%s.png' % name, '../../textures/wreck_%s_NML.png' % base); print(name, (w, h), 'трикутників', len(near), len(far), 'низ', solid[0][..., 2].min().round(3), 'метал', bare[K].mean().round(3))


if __name__ == '__main__':
    for n, c in AIR.items(): main(n, c)
