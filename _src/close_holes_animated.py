"""Зворотні боки граней для моделей з анімацією (*_rot, *_nod): close_holes.py їх пропускає, а нерухомий двійник (p19 для p19_rot) уже закритий.

python close_holes_animated.py [тека виводу] [частина назви]. Після close_holes.py і fix_inside_out.py. Латки двійника переносяться разом із набором граней, до якого вони належать
(той самий порядок вершин і ті самі місця), тож на рухомій частині вони рухаються з нею. Повторний запуск нічого не міняє."""
import glob
import os
import sys

import numpy as np

MARK = '# close_holes_animated'


def read(f):
    """рядки; вершини; індекси; набори першого LOD [(рядок, початок, скільки)]"""
    L = open(f, encoding='utf-8').read().replace('\r\n', '\n').split('\n'); V = [l.split()[1:9] for l in L if l.startswith('VT')]; I = np.array([x for l in L if l.startswith('IDX') for x in l.split()[1:]], int); lod = 0; T = []
    for i, l in enumerate(L):
        if l.startswith('ATTR_LOD'): lod += 1
        elif l.startswith('TRIS') and lod <= 1: T.append((i, *map(int, l.split()[1:3])))
    return L, V, np.array(V, float), I, T


def patch(f, base):
    L, V, X, I, T = read(f)
    if MARK in L: return 'уже зроблено'
    _, V0, X0, I0, T0 = read(base); at = {}; new = []; J = I.tolist(); used = set(); place = lambda X, I, a, n: X[I[a:a + n]][:, :3]
    key = lambda a, n: {tuple(sorted(map(tuple, q))) for q in np.round(place(X0, I0, a, n) * 1e4).astype(int).reshape(-1, 3, 3).tolist()}
    pt = [k for k in range(1, len(T0)) if T0[k][0] == T0[k - 1][0] + 1 and T0[k][2] < T0[k - 1][2] and key(*T0[k][1:]) <= key(*T0[k - 1][1:])]      # латка: рядок TRIS одразу за своїм набором, і кожна її грань лежить на грані набору
    for i, a, n in T:
        for k in pt:
            _, b, c = T0[k - 1]
            if k in used or c != n: continue
            A, Q = place(X, I, a, n), place(X0, I0, b, c); ca, cq = A.mean(0), Q.mean(0); u, _, v = np.linalg.svd((Q - cq).T @ (A - ca)); R = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v      # рухома частина у двійника може стояти під іншим кутом, а координати її відраховані від осі
            if np.abs((Q - cq) @ R + ca - A).max() > 4e-4: continue
            used.add(k); _, b, c = T0[k]; at[i] = 'TRIS\t%d\t%d' % (len(J), c)
            for q in I0[b:b + c]: J.append(len(V) + len(new)); new.append('VT\t' + '\t'.join(['%.4f' % (x + 0.) for x in (*((X0[q, :3] - cq) @ R + ca), *(X0[q, 3:6] @ R))] + V0[q][6:8]))
            break
    if at:
        o = []; last = max(i for i, l in enumerate(L) if l.startswith('VT')); put = False
        for i, l in enumerate(L):
            if l.startswith('POINT_COUNTS'): o.append(MARK); w = l.split(); w[1], w[4] = str(len(V) + len(new)), str(len(J)); l = '\t'.join(w)
            if l.startswith('IDX'):
                if not put: o += ['IDX10\t' + '\t'.join(map(str, J[k:k + 10])) for k in range(0, len(J) // 10 * 10, 10)] + ['IDX\t%d' % k for k in J[len(J) // 10 * 10:]]; put = True
                continue
            o.append(l)
            if i in at: o.append(at[i])
            if i == last: o += new
        open(f, 'w', encoding='utf-8', newline='\n').write('\n'.join(o))
    return 'латок %d у %d наборах, без пари %d' % (len(new) // 3, len(at), len(pt) - len(at))


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else '..'; only = sys.argv[2] if len(sys.argv) > 2 else ''
    for f in sorted(glob.glob(os.path.join(out, 'objects/vehicles/*.obj'))):
        n = os.path.basename(f); b = os.path.join(os.path.dirname(f), n.replace('_rot_', '_').replace('_nod_', '_'))
        if only in n and os.path.basename(b) != n and os.path.exists(b): print(n, patch(f, b))
