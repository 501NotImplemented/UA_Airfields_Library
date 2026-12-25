"""Ан-72П на стоянці: aircraft/an72_ua (сірий, тризуб на кілі, як борт Нацгвардії) і aircraft/an72_stored (камуфляж, сірий обтічник, червоні чохли двигунів, як борт на зберіганні).

Основа: готова модель Ан-74 (prep_an74.py + make_an74.py, там же автор і ліцензія CC BY 4.0): фюзеляж, крило й оперення цих літаків однакові, розбіжність із кресленням Ан-72 до 0,2 м
(«Antonov An-72 3view.svg», Kaboldy, CC BY-SA 4.0, Wikimedia Commons). Відмінне: ілюмінатори, блістери спостерігача в обтічниках, чохли двигунів, фарба.
Фото Commons, лише переглянуто: NGU vs COVID19 0045, 0046 (49756188881, 49755661188); Авіація НГУ навчання техника (3); Antonov An-72P, Ukraine - Air Force AN2187220. Без номерів, написів і емблем.
Запуск: python make_an72.py робоча_тека_an74 [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0], 'paint'] + ARGS                               # make_an74 сам відкидає перші два
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.interpolate import LinearNDInterpolator

import make_an74 as S
import sf_aircraft as A

name, liveries = 'an72', ('ua', 'stored')
doors = ((-1, 8.63, 2.44, .46, .89),)
WINDOWS = ((0, 6.09, 2.77, .165), (0, -.94, 2.76, .115), (-1, 8.68, 2.93, .10))              # бік (0 - обидва), центр y і z, радіус
BL = (3.04, 9.70)                                                                            # блістер: висота осі, центр скла вздовж y
COVER = (2.465, 4.62, .77)                                                                   # чохол повітрозабірника: x, z, радіус


def shape(B, z):
    old = B.cover & ~B.skin & (np.abs(B.base - (38, 44, 51)).max(2) < 6) & (B.ax < 1.7)      # ілюмінатори Ан-74 зафарбовано обшивкою, свої намальовано в seams
    old |= B.cover & ~B.skin & (B.ax > 1.3) & (np.abs(B.nx) > .6) & (B.y > -3) & (B.y < 9.3) & (B.z > 2.2) & (B.z < 3.7)      # промахи запікання на краях отворів
    old = binary_dilation(old, iterations=4) & B.cover & (B.ax < 1.7) & (np.abs(B.nx) > .5); B.nrm[old] = (128, 128, 255); B.ao[old] = np.maximum(B.ao[old], .9)
    B.base[old] = (128, 13, 128); B.skin |= old; B.up |= old; B.d[old] = 1; k = B.skin & (B.y > 8.9) & (B.y < 10.8) & (B.z > 2.5) & (B.z < 3.6) & (B.ax > .9) & (B.ax < 1.7)
    bl = np.zeros_like(k); f = {sg: LinearNDInterpolator(B.pos[k & (B.x * sg > 0)][::7][:, 1:], B.ax[k & (B.x * sg > 0)][::7]) for sg in (-1, 1)}
    ys = np.array([10.52, 10.40, 10.25, 10.10, 9.97, 9.925, 9.92, 9.88, 9.80, 9.70, 9.60, 9.52, 9.48, 9.475, 9.42, 9.32, 9.22, 9.14]); hh = np.interp(ys, [9.14, 9.30, 9.475, 9.925, 10.2, 10.52], [.01, .13, .215, .215, .135, .01]); out = np.interp(ys, [9.14, 9.30, 9.475, 9.925, 10.2, 10.52], [.0, .09, .17, .17, .10, .0])
    dome = (ys < 9.921) & (ys > 9.479); u = np.clip(1 - ((ys - BL[1]) / .30) ** 2, 0, 1) ** .5; hh[dome], out[dome] = .16 + .075 * u[dome], .10 + .17 * u[dome]; th = np.linspace(0, np.pi, 15)
    for sg in (-1, 1):
        g = [[(0, y, BL[0] + h * np.cos(t) * 1.) for t in th] for y, h in zip(ys, hh)]; g = np.array(g); g[..., 0] = sg * (f[sg](g[..., 1], g[..., 2]) - .012 + out[:, None] * np.sin(th) ** .8); assert np.isfinite(g).all()
        bl |= A.patch(B, z, g, 170)
    n0 = {k: len(z[k]) for k in ('near', 'far')}; cv = np.zeros_like(k); rr = np.array([.001, .2, .4, .58, .70, .755, .775, .775]); dy = np.array([.075, .07, .055, .035, .02, .0, -.03, -.17]); t = np.linspace(0, 2 * np.pi, 33)
    for sg in (-1, 1):
        g = np.array([[(sg * COVER[0] + r * np.cos(a), 8.985 + d + r * np.sin(a) * .11, COVER[1] + r * np.sin(a)) for a in t] for r, d in zip(rr, dy)]); cv |= A.patch(B, z, g, 110)
    return dict(bl=bl, cv=cv, n0=n0)


def seams(c):
    B, e, y, h, x = c['B'], c['extra'], c['y'], c['h'], c['x']; glass = np.zeros_like(e['bl']); body = c['fus'] & ~e['bl'] & ~e['cv'] & ~c['pod'] & (np.abs(B.nx) > .3)
    for sg, cy, cz, r in WINDOWS:
        k = body & ((x * sg > 0) | (sg == 0)); q = np.hypot(y - cy, h - cz); glass |= k & (q < r); B.seam(k, np.abs(q - r - .035), .012, .9); B.rivets(k, q, [r + .018], np.arctan2(h - cz, y - cy) * r, .035, .005, .4)
    dome = e['bl'] & (y < 9.921) & (y > 9.479); B.seam(e['bl'], np.minimum(np.abs(y - 9.925), np.abs(y - 9.475)), .014, 1.); B.seams(body & (y > 9.2), y, [10.72], .008, .6)
    B.seams(e['cv'], B.x * np.sign(B.x), [COVER[0]], .012, .5); B.nrm[glass] = (128, 128, 255)
    B.skin[dome] = False; B.base[dome] = (24, 28, 32); B.mr[dome] = (0, 22, 0); rim = dome & (np.abs(y - 9.70) < .016); B.base[rim] = (104, 108, 104); B.mr[rim] = (0, 120, 0)      # глянцеве скло з обідком
    return dict(glass=glass | dome, dome=dome)


def tone(c, t, v):
    B, e, y, h, nz, ax = c['B'], c['extra'], c['y'], c['h'], c['nz'], c['ax']; s = c['s']; body = s & ~e['cv']; radome = c['fus'] & (y > 12.24)
    if v == 'ua':
        t[body] = (138, 142, 136); t[c['wing'] & (nz > -.2)] = (134, 138, 133); t[c['wing'] & (nz <= -.2)] = (146, 150, 147); t[c['top']] = (124, 128, 123); t[radome] = (126, 130, 126)
    else:
        t[body] = A.camo(B, body, [(.38, (84, 106, 60)), (.31, (171, 157, 116)), (.18, (60, 84, 57)), (.13, (50, 47, 39))], (1.7, 1.6, 1.5), 41, .01)
        edge = 1.52 + .10 * np.sin(y * 1.9) + .05 * np.sin(y * 4.3 + 1); low = (c['fus'] & (h < edge)) | (c['pod'] & (h < 1.45)) | (c['wing'] & (nz < -.1)) | (c['top'] & (nz < -.3)) | (c['nac'] & (h < 4.02) & (nz < 0))
        w = np.clip((edge - h) / .10 + .5, 0, 1) * (c['fus'] & ~e['bl']); w[low & ~c['fus']] = 1; g = np.array((150, 158, 160), np.float32); t += (g - t) * w[..., None]; t[radome] = (168, 172, 170)
        le = c['wing'] & (c['c'] < .10); t[le] = (188, 191, 190)
    t[c['glass']] = (26, 30, 34); t[e['cv']] = (186, 28, 26); return v == 'ua'                 # червоні законцівки лише в сірого


def marks(c, rgb, v):
    B, y, h, ax, nx, nz = c['B'], c['y'], c['h'], c['ax'], c['nx'], c['nz']
    if v == 'ua': print('щит', A.side_decal(B, rgb, A.M.shield(), -9.28, 6.85, 1.25, c['fin']))
    else:
        wy = float(np.median(y[c['wing'] & (np.abs(ax - 11.8) < .2)])); print('круги', A.M.decal(rgb, None, c['wing'] & (np.abs(nz) > .5) & (np.abs(ax - 11.8) < .6), (ax - 11.8) / 1.05 + .5, (y - wy) / 1.05 + .5, A.M.roundel()), A.side_decal(B, rgb, A.flag(), -10.2, 7.1, .62, c['fin']))
    hub = B.cover & ~B.skin & (np.abs(B.base - (74, 130, 104)).max(2) < 14); rgb[hub] *= np.array((62, 104, 66), np.float32) / (74, 130, 104)


def write(c, z, fix):
    n0 = c['extra']['n0']; z = A.level(z, 6.); plain = {k: z[k][:n0[k]] if k in n0 else z[k] for k in z}
    for v, q in (('ua', plain), ('stored', z)): A.mesh_out(fix(dict(q)), c['B'].N, [('an72_' + v,) * 2], 'an72_NML', 300, 5000)


if __name__ == '__main__': S.paint(ARGS[0], sys.modules[__name__])
