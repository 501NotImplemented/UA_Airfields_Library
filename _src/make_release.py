"""Випуск бібліотеки: автори, знімок версії, перевірка сумісності, архів.

  python make_release.py credits    CREDITS.md з releases/credits.csv (перевіряє, що кожен шаблон знаходить ассети)
  python make_release.py check      чи не зламає нинішній стан сценарії, зроблені під останній знімок
  python make_release.py freeze     знімок releases/<VERSION>.json: робити перед публікацією
  python make_release.py zip        _tmp/release/UA_Airfields_Library_<категорія>_<VERSION>.zip: окремий модуль на кожну категорію objects/*

Модулі незалежні: своя тека UA_Airfields_Library_<категорія>, у library.txt лише її ассети (зі старими псевдонімами), усі потрібні їм текстури,
ліцензії й README. Спільні текстури є в кожному модулі, якому вони потрібні. Віртуальні шляхи ті самі, що в повній бібліотеці.

Правила після публікації: шлях не видаляти; центр, розмір і курс ассета не міняти (новий вигляд з іншими габаритами - нова назва);
нові ассети - більший номер VERSION. Ці правила перевіряє й check_library.py."""
import csv
import fnmatch
import glob
import json
import os
import re
import sys
import shutil
import subprocess
import tempfile
import time
import zipfile

SRC = os.path.dirname(os.path.realpath(__file__)); ROOT = os.path.dirname(SRC); REL = os.path.join(SRC, 'releases')
TOL = .25                                                                    # м: на стільки можуть зсунутися межі ассета
# свідомі виправлення хибної геометрії 1.0.0: нові межі (той самий допуск), точка прив'язки й колеса на місці
CORRECTED = {**{'objects/aircraft/su25_%s.obj' % v: {4: 5.10} for v in ('camo', 'pixel')},      # Су-25: кіль за кресленням, верх 5,10 замість 5,70 м
             **{'objects/aircraft/mi2_%s.obj' % v: {5: 9.56} for v in ('white', 'yellow', 'crimson')},      # Мі-2: плече хвостового гвинта 8,82 замість 8,44 м
             **{'objects/aircraft/an12_%s.obj' % v: {4: 10.53} for v in ('blue', 'grey', 'grey_26', 'red')},      # Ан-12: паспортна висота 10,53 замість 10,12 м
             'objects/aircraft/wreck_mi8_blue.obj': {2: -8.42},      # Мі-8: справжня довжина носа; у літаючих межі задають лопаті, колеса на місці
             'objects/aircraft/tu95_grey.obj': {2: -24.91, 4: 13.12, 5: 24.01},      # Ту-95МС за кресленням: довший ніс зі штангою, корма, нижчий кіль; колеса на місці
             **{'objects/vehicles/%s.obj' % v: {2: -7.33} for v in ('ac40_ural_khaki ac40_ural_red apa5d_green apa5d_khaki atmz5_khaki atmz5_orange p18_antenna_green p18_antenna_khaki p18_antenna_rot_green p18_antenna_rot_khaki p18_van_green p18_van_khaki tms65_khaki tz5_khaki tz5_yellow ural_command_post_deployed_green ural_command_post_deployed_khaki ural_command_post_green ural_command_post_khaki ural_kung_green ural_kung_khaki').split()},      # Урали за кресленням: передній звис 1,28 замість 1,71 м; колеса на місці
             **{'objects/flying_start/%s%s.obj' % (n, o): b for o in ('', '_old') for n, b in {
                 'sign_day_landmark': {1: -.30, 2: -1.83}, 'sign_hazard_prism': {0: -1.5, 3: 1.5}, 'sign_runway_centre': {0: -.70, 2: -1.17, 3: .70, 4: .99, 5: .04}, 'sign_strip_edge_board': {2: -.64},
                 'sign_strip_edge_prism': {0: -.75, 3: .75}, 'sign_threshold_prism': {0: -2.45, 3: 2.45, 4: 1.0}, 'sign_touchdown_prism': {4: .78}}.items()},      # знаки за розмірами ГОСТ 25269-82; центр на місці
             'objects/ground_equipment/an2_service_stairs.obj': {4: 2.38, 5: 1.14},      # стрем'янка за кресленням СТУ-2350; край площадки біля двигуна на місці
             'objects/ordnance/trolley_kmgu.obj': {2: -2.70, 5: 1.47},      # КМГУ за фото; колеса візка на місці
             **{'objects/field_camp/tent_large_%s.obj' % v: {2: -6.75, 5: 6.75} for v in ('green', 'beige')},      # УСБ-56: 9,76 x 6,26 м замість 15,3 x 6,5 м
             **{'objects/field_camp/tent_small_%s.obj' % v: {0: -4.30, 2: -4.31, 3: 4.30, 5: 4.31} for v in ('green', 'beige')},      # УСТ-56: 4,87 x 4,87 м замість 6,5 x 6,5 м
             'objects/vehicles/gaz63_kung_khaki.obj': {5: 2.55},      # КУНГ-2М за кресленням: задній звис 1,20 м; колеса на місці
             'objects/fences/barrier_arm_up.obj': {3: 4.56}}      # додано стійку-ловильник, як у barrier_arm_down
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
        if a and b and new['paths'][path] in CORRECTED: a = [CORRECTED[new['paths'][path]].get(i, q) for i, q in enumerate(a)]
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


def tight(files, jobs=8):
    """{шлях: дані raw deflate} від libdeflate з Bun: OBJ на 17 % менші, ніж від zlib; без Bun - порожньо, тоді стискає zlib"""
    if not shutil.which('bun'): print('Bun не знайдено: OBJ стискає zlib, архів буде більший на ~45 МБ'); return {}
    files = sorted(files, key=os.path.getsize, reverse=True)
    with tempfile.TemporaryDirectory() as t:
        P = [subprocess.Popen(['bun', os.path.join(SRC, 'deflate.js')], stdin=subprocess.PIPE) for _ in range(jobs)]
        for k, p in enumerate(P): p.stdin.write('\n'.join([t] + ['%d:%s' % (i, files[i]) for i in range(k, len(files), jobs)]).encode()); p.stdin.close()
        if any([p.wait() for p in P]): raise SystemExit('deflate.js не спрацював')
        return {f: open(os.path.join(t, '%d.z' % i), 'rb').read() for i, f in enumerate(files)}


class Ready:
    """готовий потік deflate замість компресора zipfile"""
    def __init__(self, data): self.data = data
    def compress(self, _): return b''
    def flush(self): return self.data


def add(z, src, name, data=None):
    if data is None: return z.write(src, name, zipfile.ZIP_STORED if name.endswith('.png') else zipfile.ZIP_DEFLATED, None if name.endswith('.png') else 9)
    f = zipfile._get_compressor; zipfile._get_compressor = lambda *a: Ready(data)
    try: z.write(src, name, zipfile.ZIP_DEFLATED)
    finally: zipfile._get_compressor = f


HEAD = {'TEXTURE', 'TEXTURE_NORMAL', 'TEXTURE_LIT', 'TEXTURE_NOWRAP', 'TEXTURE_LIT_NOWRAP', 'TEXTURE_NORMAL_NOWRAP', 'TEXTURE_DRAPED', 'TEXTURE_DRAPED_NORMAL', 'TEXTURE_DRAPED_LIT', 'TEXTURE_MAP', 'OBJ', 'FACADE', 'DECAL_LIB'}


def needs(real):
    """файли бібліотеки, на які посилається OBJ, FAC чи POL"""
    out = set(); d = os.path.dirname(real)
    for l in open(os.path.join(ROOT, real), encoding='utf-8', errors='replace'):
        if real.endswith('.obj') and l.startswith(('VT', 'IDX')): break
        w = l.split()
        if w and (w[0] in HEAD or w[0].startswith('TEXTURE')):
            out |= {os.path.normpath(os.path.join(d, q)).replace('\\', '/') for q in w[1:] if re.search(r'\.(png|dds|obj|fac|pol)$', q)}
    return out


def modules():
    """{категорія: файли objects і textures}; кожен файл бібліотеки має потрапити хоча б в один модуль"""
    out = {}
    for real in sorted(set(exports().values())):
        cat = out.setdefault(real.split('/')[1], set()); todo = [real]
        while todo:
            f = todo.pop()
            if f in cat: continue
            if not os.path.isfile(os.path.join(ROOT, f)): raise SystemExit('%s посилається на відсутній %s' % (real, f))
            cat.add(f)
            if f.endswith(('.obj', '.fac', '.pol')): todo += needs(f)
    have = {os.path.relpath(f, ROOT).replace('\\', '/') for d in ('objects', 'textures') for f in glob.glob(os.path.join(ROOT, d, '**', '*'), recursive=True) if os.path.isfile(f)}
    if have - set().union(*out.values()): raise SystemExit('файли, яких не використовує жоден ассет: %s' % sorted(have - set().union(*out.values()))[:20])
    return out


def module_library(cat):
    """library.txt модуля: шапка, розділи й псевдоніми лише цієї категорії"""
    out, notes = [], []
    for k, l in enumerate(open(os.path.join(ROOT, 'library.txt'), encoding='utf-8').read().split('\n')):
        w = l.split()
        if k < 3: out.append(l)
        elif w[:1] == ['EXPORT']:
            if w[2].split('/')[1] == cat: out += notes + [l]; notes = []
        elif w and not l.startswith('#'): out += ['', l]; notes = []                          # PUBLIC, DEPRECATED
        elif w: notes = (notes if notes and notes[-1].startswith('#') else ['']) + [l]
        else: notes = []
        if l.startswith('# See README.md'): notes = []
    return '\n'.join(out).rstrip('\n') + '\n'


def write_module(cat, files, D):
    top = 'UA_Airfields_Library_%s' % cat; out = os.path.join(SRC, '_tmp', 'release', '%s_%s.zip' % (top, version()))
    with zipfile.ZipFile(out, 'w') as z:
        z.writestr(zipfile.ZipInfo(top + '/library.txt', time.localtime()[:6]), module_library(cat), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo(top + '/README.md', time.localtime()[:6]), open(os.path.join(REL, 'README_package.md'), encoding='utf-8').read().replace('<category>', cat), zipfile.ZIP_DEFLATED)
        for p in ['CREDITS.md', 'LICENSE.txt', 'VERSION'] + sorted(files): src = os.path.join(ROOT, *p.split('/')); add(z, src, top + '/' + p, D.get(src))
    with zipfile.ZipFile(out) as z:
        if z.testzip(): raise SystemExit('пошкоджений файл в архіві: %s' % z.testzip())
    size = os.path.getsize(out)
    if size >= 2 ** 31: raise SystemExit('%s завеликий для GitHub Releases: має бути < 2 ГіБ' % out)
    print(os.path.basename(out), 'файлів', len(files) + 5, 'МБ %.1f' % (size / 1e6), 'розпаковано МБ %.1f' % (sum(os.path.getsize(os.path.join(ROOT, f)) for f in files) / 1e6), flush=True)


def pack():
    old = latest()
    if not old or old['version'] != version(): raise SystemExit('немає знімка для %s: спершу freeze' % version())
    bad = compatibility()
    if bad: raise SystemExit('\n'.join(bad))
    M = modules(); os.makedirs(os.path.join(SRC, '_tmp', 'release'), exist_ok=True)
    D = tight(sorted({os.path.join(ROOT, *f.split('/')) for q in M.values() for f in q if f.endswith('.obj')}))
    for c, q in sorted(M.items()): write_module(c, q, D)                                     # по черзі: add() підміняє компресор для всього zipfile


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'check': b = compatibility(); print('\n'.join('ПОМИЛКА ' + q for q in b) or 'Сумісно з %s' % (latest() or {}).get('version', '- (знімків ще немає)')); sys.exit(bool(b))
    {'credits': credits, 'freeze': freeze, 'zip': pack}.get(cmd, lambda: sys.exit(__doc__))()
