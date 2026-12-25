"""МіГ-21біс на стоянці: aircraft/mig21_camo (камуфляж львівської машини 1990-х), aircraft/mig21_metal (нефарбований метал, без знаків).

Основа: «MiG-21bis Fishbed - Game-Ready Jet» автора xFORTUNAx, CC BY 4.0, https://sketchfab.com/3d-models/mig-21bis-fishbed-game-ready-jet-9b12f069c3654c6faa6c567fead7be08
Зміни: прибрано камуфляж, знаки й номери, спрощено, текстури перепечено; нові фарбування, шви, заклепки, знак України.
Фарбування за фото spotters.net.ua (Львів, 1993-1995), без бортових номерів. Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_mig21.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_mig21.py paint робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import cv2
import numpy as np

import sf_aircraft as A


def prep(work, glb):
    f = A.images(glb, work); a = A.arr(f[0]); n = A.arr(f[2])[..., :2] - 128; d = cv2.GaussianBlur(np.hypot(n[..., 0], n[..., 1]).astype(np.float32), (0, 0), .8)
    B = (128 * (1 - np.clip((d - 8) / 110, 0, .42)))[..., None].astype(np.float32); r = np.concatenate([B, B * .1, B], 2); keep = np.zeros(d.shape, bool); keep[2795:, :1325] = True; keep[3390:, 1325:2075] = True; keep[2975:, 3150:3790] = True; r[keep] = a[..., :3][keep]
    A.config(work, glb, {'MIG21_paint': A.write(r, os.path.join(work, 'skin.png'))}, [], turn=0, scale=1., glass=[['MIG21_glass', 1100]], far=6500, cage=.015, ray=.05, parts=[['skin', ['MIG21_paint'], 30000, 1]])


def paint(work):
    B = A.Baked(work); z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))); disc = np.zeros(B.cover.shape, bool)
    for s0 in (-1, 1):      # внутрішні диски головних коліс: у джерелі крізь них видно землю
        disc |= A.patch(B, z, [[(s0 * (1.385 + .05 * (q - .02)), .05 + q * np.cos(a * s0), .40 + q * np.sin(a * s0)) for a in np.linspace(0, 2 * np.pi, 25)] for q in (.02, .14, .29)], 120)
    b, s, x, y, h, ax = B.base, B.skin, B.x, B.y + .2, B.z - 1.6, B.ax; nx, nz = B.nx, B.nz; R = np.hypot(x, h - .155)
    noz = B.cover & (y < -5.92) & (R < .58); cone = (B.cover & ~s & (y > 4.8) & (ax < .42) & (np.abs(h) < .5) & (b[..., 1] > b[..., 0] * 1.35 + 8)) | B.cover & (y > 5.0) & (np.hypot(x, h + .03) < np.interp(y, (5, 6.3, 7.8), (.355, .35, .05))); s = s & ~noz & ~cone & ~disc
    fin = s & (ax < .2) & (h > .72) & (y < -2.2); wing = s & (ax > .5) & (h < .0) & (h > -.36) & (y < 1.6) & (y > -3.6) & (np.abs(nz) > .5); stab = s & (ax > .42) & (y < -4.6) & (h > .38) & (h < .56) & (np.abs(nz) > .5); gear = B.cover & (h < -.66) & ~(s & (y > 4.8)) & ~(s & (y < -2.8)); fus = s & ~fin & ~wing & ~stab & (R < .78)
    arc = np.arctan2(x, h - .155) * .5; fr = np.arange(-5.6, 6.6, .46); side = fus & (np.abs(B.ny) < .5); B.seams(side, y, [6.18, 4.62, 2.55, 1.18, -.62, -2.28, -4.02], .004, .7); B.rivets(side, y, [v + d for v in fr for d in (-.018, .018)], arc, .032, .0036, .3); B.rivets(side, h, [.02, .42], y, .045, .0036, .25)
    B.rivets(wing | stab, ax, np.arange(.7, 3.6, .3), y, .045, .0036, .3); B.seams(wing, ax, [1.45, 2.62], .0035, .5); B.rivets(fin, h, np.arange(.95, 2.45, .26), y, .045, .0036, .3); g = b.mean(2, keepdims=True)
    A.save_nml(B, 'mig21', np.where(noz, 120, 95))
    low = np.clip((-.5 - nz) / .12 + .5, 0, 1); low = np.where(fus, np.clip((-.06 - .02 * np.sin(y * 1.7) - h) / .022 + .5, 0, 1), np.where(wing | stab, np.clip((-.1 - nz) / .1 + .5, 0, 1), low)); low = np.where(fin, 0, np.where((h < -.4) | (s & (ax > .6) & (h < -.3)), 1, low))[..., None]
    for v in ('camo', 'metal'):
        if v == 'camo':
            t = np.zeros(b.shape, np.float32); tan, green = np.array((170, 138, 122), np.float32), np.array((56, 74, 50), np.float32); t[s] = A.camo(B, s, [(.60, tan), (.40, green)], (.75, .85, .75), 11)
            k = np.clip((h - .42 + .16 * np.sin(y * 2.6)) / .05 + .5, 0, 1) * np.clip((y - 4.3) / .1, 0, 1) * (fus | (s & (y > 4.2))); t = t * (1 - k[..., None]) + green * k[..., None]; t = t * (1 - low) + np.array((152, 164, 172), np.float32) * low
            t[fin & (h > 2.42 - (y + 7) * .1)] = green; t[s & (y > 6.74)] = green * .95; t[s & (h < -.42) & (y < -3) & (ax < .1)] = green; nose = np.array((62, 84, 54), np.float32)
        else:
            t = np.broadcast_to(np.array((106, 110, 114), np.float32), b.shape).copy(); t *= panels(y, arc, ax, wing | stab)[..., None]; t[fin & (h > 2.42 - (y + 7) * .1)] = (72, 96, 66); t[s & (h < -.42) & (y < -3) & (ax < .1)] = (100, 104, 108); nose = np.array((166, 44, 36), np.float32)
        hot = np.clip((-4.9 - y) / 1., 0, 1) * np.clip((.62 - R) / .05, 0, 1) * ~fin * .28; t = t * (1 - hot[..., None]) + np.array((96, 84, 72), np.float32) * hot[..., None]
        rgb = B.skin_rgb(t, 1.0, .05 if v == 'camo' else .03); rgb[noz] = (np.where(R > .44, 1, .34)[..., None] * np.array((112, 106, 100), np.float32) * (.86 + .14 * np.sin(np.arctan2(x, h - .155) * 24))[..., None])[noz]; rgb[cone] = nose
        cab = B.cover & ~s & (y > 2.85) & (y < 4.34) & (ax < .34) & (h > .0) & (h < 1.12); rgb[cab] = (g * np.where(y[..., None] > 3.8, np.array((.17, .19, .20)), np.array((.30, .34, .33))))[cab]
        G = g[..., 0]; door = B.cover & ~s & (((y > 4.8) & (y < 6.2) & (h < -.5) & (h > -1.02) & (ax > .14) & (ax < .32)) | ((y > -.0) & (y < .52) & (h < -.22) & (h > -1.26) & (ax > .56) & (ax < 1.3) & (np.abs(B.ny) < .3) & (np.abs(nx) > .5))); wheel = gear & ~s & ((ax > 1.26) | (y > 4.85)) & (h < -.78)
        hub = wheel & (np.abs(nx) > .5) & (np.where(y > 3, np.hypot(y - 5.15, h + 1.35), np.hypot(y - .25, h + 1.2)) < np.where(y > 3, .15, .265)); leg = gear & ~s & ~door & ~hub & ((h > -.78) | ((ax < 1.27) & (y < 3)))
        for m, c in ((hub, (78, 116, 88)), (leg, (138, 144, 147)), (door, (150, 160, 166))): rgb[m] = (np.array(c, np.float32) * np.clip(G / np.median(G[m]), *((.93, 1.04) if m is door else (.7, 1.25)))[..., None])[m]
        rgb[disc] = (np.array((66, 98, 76), np.float32) * np.where(np.hypot(y - .25, h + 1.2) < .09, .6, np.where(np.abs(np.hypot(y - .25, h + 1.2) - .17) < .006, .7, 1))[..., None])[disc]
        if v == 'camo': print('щит', A.side_decal(B, rgb, A.M.shield(), -6.12, 3.2, .62, fin))
        A.save(B, 'mig21_' + v, rgb, 4096, .4)
    z = A.level(z, 3.); A.mesh_out(z, B.N, [('mig21_' + v,) * 2 for v in ('camo', 'metal')], 'mig21_NML', 220, 3500)


def panels(y, arc, ax, flat):
    """листи нефарбованої обшивки трохи різняться тоном"""
    i = np.where(flat, np.floor(ax / .58) + 40, np.searchsorted(np.array([-4.02, -2.28, -.62, 1.18, 2.55, 4.62, 6.18]), y)); j = np.where(flat, np.floor(y / .9), np.floor(arc / .42)); q = np.sin(i * 12.9898 + j * 78.233) * 43758.5453; return (1 + (q - np.floor(q) - .5) * .2).astype(np.float32)


if __name__ == '__main__': prep(*ARGS[1:3]) if ARGS[0] == 'prep' else paint(ARGS[1])
