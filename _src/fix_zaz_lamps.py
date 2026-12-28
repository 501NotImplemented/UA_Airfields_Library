"""Задні ліхтарі ЗАЗ-968: make_cars.paint перефарбував разом із кузовом і червоне скло (в основі кузов теж червоний), а під бампером лишилася смуга фарби основи.

python fix_zaz_lamps.py [тека виводу] після make_cars.py paint і car_weathering.py. Править текстури zaz968_* і wreck_zaz968_blue; повторний запуск нічого не міняє.
Фарбу в ліхтарі видно точно: ці пікселі різні в трьох кольорах кузова, решта однакові. Яскравість пікселя (рельєф скла) береться від фарби, відтінок - червоного скла."""
import os
import sys

import numpy as np
from PIL import Image

KIND = dict(beige=(206, 194, 160), blue=(92, 136, 166), orange=(186, 82, 34)); LENS = np.array((172, 16, 14.)); LAMP = ((.33, .63, 1.82), (.68, .78, 1.87))      # корпус ліхтаря: окремі деталі сітки, що цілком лежать у цих межах (|x|, y, z в осях OBJ, м)


def where(f, S):
    """місце на кузові для кожного пікселя розгортки й чи належить він корпусу ліхтаря"""
    V, I, near, lod = [], [], [], 0
    for l in open(f, encoding='utf-8'):
        if l.startswith('VT'): V.append(l.split()[1:9])
        elif l.startswith('IDX'): I += l.split()[1:]
        elif l.startswith('ATTR_LOD'): lod += 1
        elif l.startswith('TRIS') and lod <= 1: a, n = map(int, l.split()[1:3]); near += range(a, a + n, 3)      # далекий LOD дотикається до ближнього й злив би ліхтар із кузовом
    V = np.array(V, float); T = np.array(I, int)[np.array(near)[:, None] + np.arange(3)]; W = np.full((S, S, 3), np.nan, np.float32); M = np.zeros((S, S), bool); par = {}
    def fd(x):
        while par.setdefault(x, x) != x: par[x] = par[par[x]]; x = par[x]
        return x
    K = [[tuple(x) for x in q] for q in np.round(V[T][:, :, :3] * 5000).astype(int).tolist()]
    for q in K: par[fd(q[0])] = fd(q[1]); par[fd(q[1])] = fd(q[2])
    lo, hi = {}, {}
    for t, q in enumerate(K): c = fd(q[0]); e = np.abs(V[T[t], :3]) * (1, 1, np.sign(V[T[t], 2]).min()); lo[c] = np.minimum(lo.get(c, 9), e.min(0)); hi[c] = np.maximum(hi.get(c, -9), e.max(0))
    lamp = [bool((lo[fd(q[0])] > LAMP[0]).all() and (hi[fd(q[0])] < LAMP[1]).all()) for q in K]
    for i, q in enumerate(V[T]):
        u = np.c_[q[:, 6] * S, (1 - q[:, 7]) * S]; a, b, c = u; d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-3: continue
        x0, y0 = np.maximum(np.floor(u.min(0)).astype(int) - 1, 0); x1, y1 = np.minimum(np.ceil(u.max(0)).astype(int) + 1, S - 1); X, Y = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
        s = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / d; t = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / d; e = 1.5 / abs(d) ** .5; k = (s >= -e) & (t >= -e) & (s + t <= 1 + e)
        W[y0:y1 + 1, x0:x1 + 1][k] = (q[0, :3] + s[..., None] * (q[1, :3] - q[0, :3]) + t[..., None] * (q[2, :3] - q[0, :3]))[k]; M[y0:y1 + 1, x0:x1 + 1] |= k & lamp[i]
    return W, M


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else '..'; P = lambda n: os.path.join(out, 'textures', n + '.png'); im = {k: Image.open(P('zaz968_' + k)) for k in KIND}; A = {k: np.asarray(v).astype(float) for k, v in im.items()}; S = im['blue'].size[0]
    W, box = where(os.path.join(out, 'objects/vehicles/zaz968_blue.obj'), S); x, y, z = np.abs(W[..., 0]), W[..., 1], W[..., 2];
    R = np.stack([A[k][..., :3] for k in KIND]); vary = np.ptp(R, axis=0).max(2) > 14; base = A['orange'][..., :3]; old = ~vary & ~np.isnan(x) & (base[..., 0] > 2.4 * base[..., 1:3].max(2)) & (base[..., 0] < 125) & (base[..., 0] > 18) & (y < .5) & (z > 1.2)
    m = box & vary; print('скла під фарбою', m.sum(), 'решта фарби основи', (old & ~box).sum(), 'пікселів')
    if '--check' in sys.argv: return
    f = np.mean([(A[k][..., :3] @ np.array(c, float) / (np.array(c, float) @ np.array(c, float))).clip(0, 1.4) for k, c in KIND.items()], 0)      # скло однакове в усіх кольорах
    for k, c in KIND.items():
        a = A[k].copy(); c = np.array(c, float); a[m, :3] = LENS * f[m, None]; q = old & ~box; a[q, :3] = c * (a[q, 0] / 175)[:, None]; Image.fromarray(a.clip(0, 255).round().astype(np.uint8), im[k].mode).save(P('zaz968_' + k))
        if k == 'blue' and os.path.exists(P('wreck_zaz968_blue')):
            i = Image.open(P('wreck_zaz968_blue')); w = np.asarray(i).astype(float)
            if w.shape == a.shape: blue = m & (w[..., 2] > w[..., 0] * 1.05); w[blue, :3] = LENS * .8 * (w[blue, :3] @ c / (c @ c)).clip(0, 1.2)[:, None]; Image.fromarray(w.clip(0, 255).round().astype(np.uint8), i.mode).save(P('wreck_zaz968_blue')); print('розбитий:', blue.sum())
            else: print('розбитий має інший розмір', w.shape)


if __name__ == '__main__': main()
