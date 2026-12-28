"""Перевірка бібліотеки та її клієнтів. Запускай після кожної зміни library.txt, objects або textures.

  python check_library.py                       лише бібліотека
  python check_library.py <тека сценарію> ...   ще й чи розв'язуються всі посилання цих сценаріїв
Код виходу 1, якщо є хоч одна помилка."""
import csv
import os
import re
import sys

from PIL import Image

from client_files import dsf_references, package_files, text_references

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
TEXTURE = re.compile(r'^TEXTURE\w*[ \t]+(?:[\d.]+[ \t]+)?(\S+)', re.M)
CHILD = re.compile(r'^OBJ[ \t]+(\S+)', re.M)         # OBJ усередині .fac; рядок "OBJ" у заголовку .obj без імені
errors = []


def files_under(folder):
    top = os.path.join(ROOT, folder)
    return {os.path.relpath(os.path.join(d, f), ROOT).replace('\\', '/') for d, _, names in os.walk(top) for f in names}


def exact(path):
    return os.path.normpath(path).replace('\\', '/')


exports, deprecated, old = {}, set(), False
for number, line in enumerate(open(os.path.join(ROOT, 'library.txt'), encoding='utf-8'), 1):
    words = line.split()
    if words[:1] == ['DEPRECATED']: old = True
    elif words[:1] in (['PUBLIC'], ['PRIVATE']): old = False
    elif words[:1] == ['EXPORT']:
        if len(words) != 3: errors.append('library.txt:%d - пробіл у шляху або зайве поле' % number); continue
        if words[1] in exports: errors.append('library.txt:%d - повтор %s' % (number, words[1]))
        exports[words[1]] = words[2]
        if old: deprecated.add(words[1])

objects, textures, used = files_under('objects'), files_under('textures'), set()   # порівняння з урахуванням регістру
for virtual, real in exports.items():
    if real not in objects: errors.append('%s -> немає файлу %s' % (virtual, real))
    if os.path.splitext(virtual)[1] != os.path.splitext(real)[1]: errors.append('%s -> інше розширення %s' % (virtual, real))
for path in sorted(objects):
    if path not in {r for v, r in exports.items() if v not in deprecated}: errors.append('%s не експортовано' % path)
    text = open(os.path.join(ROOT, path), encoding='utf-8').read()
    names = TEXTURE.findall(text)
    if not names: errors.append('%s без текстури' % path)
    for name in names:
        target = exact(os.path.join(os.path.dirname(path), name)); used.add(target)
        if target not in textures: errors.append('%s -> немає текстури %s' % (path, name))
    for name in CHILD.findall(text):
        if exact(os.path.join(os.path.dirname(path), name)) not in objects: errors.append('%s -> немає OBJ %s' % (path, name))
for path in sorted(p for p in textures if p.endswith('.png')):
    with Image.open(os.path.join(ROOT, path)) as im: size = im.size
    if any(n & (n - 1) for n in size): errors.append('%s: %dx%d - сторони мають бути степенями двійки' % (path, *size))
for path in sorted(textures - used): errors.append('%s ніхто не використовує' % path)
table = {r['old']: r['new'] for r in csv.DictReader(open(os.path.join(ROOT, 'RENAMES.csv'), encoding='utf-8')) if r['kind'] == 'virtual_path'}
for before, after in table.items():
    if exports.get(before) is None or exports.get(before) != exports.get(after): errors.append('RENAMES.csv: %s і %s ведуть у різні файли' % (before, after))
print('Бібліотека: %d ассетів, %d старих псевдонімів, %d текстур' % (len(exports) - len(deprecated), len(deprecated), len(textures)))

for package in sys.argv[1:]:
    wed, dsf = package_files(package)
    refs = [(wed, text_references(wed))] if wed else []
    refs += [(f, dsf_references(f)) for f in dsf]
    if not refs: errors.append('%s: немає ні earth.wed.xml, ні DSF' % package)
    for path, names in refs:
        for name in sorted(names - set(exports)): errors.append('%s -> %s не розв\'язується' % (path, name))
        print('%s: нових шляхів %d, старих %d' % (os.path.relpath(path, package) + ' | ' + os.path.basename(os.path.normpath(package)),
                                                  len(names - deprecated), len(names & deprecated)))
import make_release                                                          # сумісність з останнім випуском
errors += make_release.compatibility()
print('\n'.join('ПОМИЛКА ' + e for e in errors) or 'Помилок немає')
sys.exit(bool(errors))
