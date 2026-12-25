"""Випуск бібліотеки: автори, знімок версії, перевірка сумісності, архів.

  python make_release.py credits    CREDITS.md з releases/credits.csv (перевіряє, що кожен шаблон знаходить ассети)
  python make_release.py check      чи не зламає нинішній стан сценарії, зроблені під останній знімок
  python make_release.py freeze     знімок releases/<VERSION>.json: робити перед публікацією
  python make_release.py zip        _tmp/UA_Airfields_Library_<VERSION>.zip без _src і службових файлів

Правила після публікації: шлях не видаляти; центр, розмір і курс ассета не міняти (новий вигляд з іншими габаритами - нова назва);
нові ассети - більший номер VERSION. Ці правила перевіряє й check_library.py."""
import csv
import fnmatch
import glob
import json
import os
import sys
import zipfile

SRC = os.path.dirname(os.path.realpath(__file__)); ROOT = os.path.dirname(SRC); REL = os.path.join(SRC, 'releases')
PACK = ('library.txt', 'CREDITS.md', 'LICENSE.txt', 'VERSION', 'README.md')
TOL = .25                                                                    # м: на стільки можуть зсунутися межі ассета
LICENCE = {'CC BY 4.0': 'https://creativecommons.org/licenses/by/4.0/', 'CC BY 3.0': 'https://creativecommons.org/licenses/by/3.0/', 'CC0 1.0': 'https://creativecommons.org/publicdomain/zero/1.0/'}


def version(): return open(os.path.join(ROOT, 'VERSION'), encoding='utf-8').read().strip()
def key(v): return tuple(int(q) for q in v.split('.'))


def exports():
    return {w[1]: w[2] for w in (l.split() for l in open(os.path.join(ROOT, 'library.txt'), encoding='utf-8')) if w[:1] == ['EXPORT'] and len(w) == 3}


def bounds(real):
    """межі вершин OBJ, м: x0 y0 z0 x1 y1 z1; для .fac і .pol None"""
    if not real.endswith('.obj'): return None
    lo, hi = [1e9] * 3, [-1e9] * 3
    for l in open(os.path.join(ROOT, real), encoding='utf-8'):
        if l.startswith('VT'):
            p = [float(q) for q in l.split()[1:4]]; lo = [min(a, b) for a, b in zip(lo, p)]; hi = [max(a, b) for a, b in zip(hi, p)]
        elif l.startswith('IDX'): break
    return [round(q, 2) for q in lo + hi] if hi[0] > -1e9 else None


def snapshot():
    e = exports(); b = {r: bounds(r) for r in sorted(set(e.values()))}; return dict(version=version(), paths=e, bounds=b)


def latest():
    f = sorted(glob.glob(os.path.join(REL, '*.json')), key=lambda p: key(os.path.basename(p)[:-5])); return json.load(open(f[-1], encoding='utf-8')) if f else None


def compare(old, new):
    """помилки сумісності: old - знімок опублікованого, new - нинішній стан"""
    out = []
    for path, real in old['paths'].items():
        if path not in new['paths']: out.append('сумісність: шлях %s був у версії %s і зник' % (path, old['version'])); continue
        a, b = old['bounds'].get(real), new['bounds'].get(new['paths'][path])
        if a and b and max(abs(p - q) for p, q in zip(a, b)) > TOL: out.append('сумісність: %s змінив межі від версії %s: %s -> %s' % (path, old['version'], a, b))
    if set(new['paths']) - set(old['paths']) and key(new['version']) <= key(old['version']): out.append('сумісність: є нові шляхи, а VERSION досі %s' % new['version'])
    return out


def compatibility():
    old = latest(); return compare(old, snapshot()) if old else []


def credits():
    rows = list(csv.DictReader(open(os.path.join(REL, 'credits.csv'), encoding='utf-8'))); names = {r[8:].rsplit('.', 1)[0] for r in exports().values()}; body = []
    for r in rows:
        for p in r['assets'].split():
            if not fnmatch.filter(names, p): raise SystemExit('credits.csv: %s не знаходить жодного ассета' % p)
        body.append('| %s | [%s](%s) | %s | [%s](%s) |' % (', '.join('`%s`' % p for p in r['assets'].split()), r['model'].replace('|', '/'), r['url'], r['author'], r['licence'], LICENCE[r['licence']]))
    text = """# Credits and licences

UA_Airfields_Library contains modified versions of the third-party models listed below. Keep this file with every copy of the library.
All of them were changed: meshes simplified, textures rebaked or repainted, weapons, numbers and markings removed or replaced.
The authors do not endorse this library. `*` stands for all variants of the asset.

| Assets | Original model | Author | Licence |
|---|---|---|---|
%s

Emblems: the Ukrainian trident (`Lesser_Coat_of_Arms_of_Ukraine.svg`) and the emblem of the State Emergency Service
(`DSNS_emblem_2016.svg`) come from Wikimedia Commons, public domain.

All other assets were made for this library by 501NotImplemented; see `LICENSE.txt`.
""" % '\n'.join(body)
    open(os.path.join(ROOT, 'CREDITS.md'), 'w', encoding='utf-8', newline='\n').write(text); print('CREDITS.md: моделей', len(rows))


def freeze():
    s = snapshot(); old = latest(); f = os.path.join(REL, s['version'] + '.json')
    if old and key(old['version']) >= key(s['version']): raise SystemExit('знімок %s уже є, збільш VERSION' % old['version'])
    bad = compare(old, s) if old else []
    if bad: raise SystemExit('\n'.join(bad))
    json.dump(s, open(f, 'w', encoding='utf-8', newline='\n'), ensure_ascii=False, indent=0, sort_keys=True); print('знімок', os.path.relpath(f, ROOT), 'шляхів', len(s['paths']))


def pack():
    old = latest()
    if not old or old['version'] != version(): raise SystemExit('немає знімка для %s: спершу freeze' % version())
    bad = compatibility()
    if bad: raise SystemExit('\n'.join(bad))
    out = os.path.join(SRC, '_tmp', 'UA_Airfields_Library_%s.zip' % version()); os.makedirs(os.path.dirname(out), exist_ok=True); n = 0
    with zipfile.ZipFile(out, 'w') as z:
        for p in list(PACK) + [os.path.relpath(f, ROOT) for d in ('objects', 'textures') for f in sorted(glob.glob(os.path.join(ROOT, d, '**', '*'), recursive=True)) if os.path.isfile(f)]:
            src = os.path.join(SRC, 'releases', 'README_package.md') if p == 'README.md' else os.path.join(ROOT, p)
            z.write(src, 'UA_Airfields_Library/' + p.replace('\\', '/'), zipfile.ZIP_STORED if p.endswith('.png') else zipfile.ZIP_DEFLATED, None if p.endswith('.png') else 9); n += 1
    if os.path.getsize(out) >= 2 ** 31: raise SystemExit('архів завеликий для GitHub Releases: має бути < 2 ГіБ')
    print(out, 'файлів', n, 'ГБ %.2f' % (os.path.getsize(out) / 1e9))


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'check': b = compatibility(); print('\n'.join('ПОМИЛКА ' + q for q in b) or 'Сумісно з %s' % (latest() or {}).get('version', '- (знімків ще немає)')); sys.exit(bool(b))
    {'credits': credits, 'freeze': freeze, 'zip': pack}.get(cmd, lambda: sys.exit(__doc__))()
