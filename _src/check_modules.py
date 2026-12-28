"""Перевірка готових архівів-модулів: кожен має працювати сам, а разом вони мають дати всю бібліотеку.

  python check_modules.py [--table]     _tmp/release/UA_Airfields_Library_<категорія>_<VERSION>.zip; --table додатково друкує таблицю для README

Для кожного архіву: одна тека верхнього рівня, усі EXPORT ведуть до файлів архіву, усі текстури й вкладені об'єкти є в ньому ж, вміст збігається з бібліотекою.
Для всіх разом: кожен шлях library.txt є рівно в одному модулі й веде до того самого файла."""
import os
import posixpath
import re
import sys
import zipfile
import zlib
from multiprocessing import Pool

import make_release as R


def crc(path):
    c = 0
    with open(path, 'rb') as f:
        while b := f.read(1 << 20): c = zlib.crc32(b, c)
    return c


def module(cat):
    top = 'UA_Airfields_Library_%s' % cat; path = os.path.join(R.SRC, '_tmp', 'release', '%s_%s.zip' % (top, R.version())); bad = []
    if not os.path.exists(path): return cat, ['архіву немає'], [], 0, 0
    with zipfile.ZipFile(path) as z:
        info = {i.filename: i for i in z.infolist()}; names = {n[len(top) + 1:] for n in info if n.startswith(top + '/')}
        if len(names) != len(info): bad.append('є файли поза текою модуля')
        bad += ['немає ' + q for q in ('library.txt', 'README.md', 'CREDITS.md', 'LICENSE.txt', 'VERSION') if q not in names]
        E = [l.split() for l in z.read(top + '/library.txt').decode('utf-8').split('\n') if l.startswith('EXPORT')]; used = {w[2] for w in E}
        bad += ['немає файла для ' + w[1] for w in E if w[2] not in names]; todo = list(used & names)
        while todo:
            f = todo.pop()
            if not f.endswith(('.obj', '.fac', '.pol')): continue
            head = z.open(top + '/' + f).read(None if f.endswith(('.fac', '.pol')) else 4000).decode('utf-8', 'replace')
            for q in re.findall(r'(\S+\.(?:png|dds|obj|fac|pol))\b', head):
                q = posixpath.normpath(posixpath.join(posixpath.dirname(f), q))
                if q not in names: bad.append('%s: немає %s' % (f, q))
                elif q not in used: used.add(q); todo.append(q)
        bad += ['зайвий ' + q for q in names if q.startswith(('objects/', 'textures/')) and q not in used]
        bad += ['відрізняється від бібліотеки: ' + q for q in names if q.startswith(('objects/', 'textures/')) and info[top + '/' + q].CRC != crc(os.path.join(R.ROOT, q))]
        return cat, bad, [(w[1], w[2]) for w in E], os.path.getsize(path), sum(i.file_size for i in info.values())


if __name__ == '__main__':
    cats = sorted({r.split('/')[1] for r in R.exports().values()})
    with Pool(6) as p: res = p.map(module, cats, 1)
    bad = ['%s: %s' % (c, b) for c, q, *_ in res for b in q]; E = [e for r in res for e in r[2]]
    if len(E) != len(set(e[0] for e in E)): bad.append('той самий шлях у кількох модулях')
    if dict(E) != R.exports(): bad.append('разом модулі не дають повної бібліотеки')
    print('\n'.join('ПОМИЛКА ' + b for b in bad[:40]) or 'Модулів %d, шляхів %d, %.2f ГБ: помилок немає' % (len(res), len(E), sum(r[3] for r in res) / 1e9))
    if '--table' in sys.argv:
        size = lambda b: '%.1f GB' % (b / 1e9) if b >= 1e9 else '%d MB' % max(1, round(b / 1e6))
        for c, _, e, a, b in res: print('| `%s` | %d | %s | %s |' % (c, len({x[1] for x in e}), size(a), size(b)))
    sys.exit(bool(bad))
