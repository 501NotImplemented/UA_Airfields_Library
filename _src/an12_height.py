"""Ан-12: справжня висота. Модель helijah стиснута по висоті: кіль 10,12 м, паспорт - 10,53 м; на фото Commons «Antonov An-12BK, Meridian Aviation JP6100426» (точно збоку) нижчі й кіль, і спина.
Усе вище коліс (1,05 м) розтягнуто в 1,045 раза; гвинти й передки гондол лише піднято, щоб диски лишилися круглими. Запускати після make_an12.py: python an12_height.py [файли obj]; повторний запуск нічого не змінює."""
import glob
import os
import sys

import numpy as np

Z0, TOP, H = 1.05, 10.12, 10.53; F = (H - Z0) / (TOP - Z0)
for f in sys.argv[1:] or sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'objects', 'aircraft', 'an12_*.obj'))):
    L = open(f, encoding='utf-8', newline='').read().split('\n'); I = [i for i, l in enumerate(L) if l.startswith('VT')]; V = np.array([[float(q) for q in L[i].split()[1:9]] for i in I])
    if V[:, 1].max() > 10.3: print(os.path.basename(f), 'уже виправлено'); continue
    x, z, y = np.abs(V[:, 0]), V[:, 1].copy(), -V[:, 2]; up = lambda q: np.maximum(q - Z0, 0) * (F - 1)
    k = np.clip((y - 4.6) / .7, 0, 1) * (x > 2.9) * (z > 1.8); hub = 4.24
    V[:, 1] = z + up(z) * (1 - k) + up(np.full(len(z), hub)) * k
    n = V[:, 3:6]; n[:, 1] /= np.where(z > Z0, 1 + (F - 1) * (1 - k), 1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    for i, v in zip(I, V): L[i] = 'VT\t' + '\t'.join('%.7g' % round(q, 4) for q in v) + ('\r' if L[i].endswith('\r') else '')
    open(f, 'w', encoding='utf-8', newline='').write('\n'.join(L)); print(os.path.basename(f), 'верх %.2f' % V[:, 1].max())
