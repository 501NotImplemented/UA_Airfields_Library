"""Перевести сценарій зі старих шляхів ua_af/... на ua_airfields/... за таблицею RENAMES.csv.

  python migrate_client.py <тека сценарію> ...            показати, що зміниться
  python migrate_client.py --write <тека сценарію> ...    записати
Міняє earth.wed.xml, DSF і скрипти та нотатки в _src (.py, .md). WED має бути закритий. Копія earth.wed.xml лишається
поруч як earth.wed.xml.bak_before_library_rename. Запускати не обов'язково: старі шляхи працюють через псевдоніми."""
import csv
import os
import sys

from client_files import dsf_references, dsf_renamed, package_files, text_references, text_renamed

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
table = {r['old']: r['new'] for r in csv.DictReader(open(os.path.join(ROOT, 'RENAMES.csv'), encoding='utf-8')) if r['kind'] == 'virtual_path'}
write = '--write' in sys.argv

for package in [a for a in sys.argv[1:] if a != '--write']:
    wed, dsf = package_files(package)
    source = os.path.join(package, '_src')
    notes = [os.path.join(source, f) for f in sorted(os.listdir(source)) if f.endswith(('.py', '.md'))] if os.path.isdir(source) else []
    for path in ([wed] if wed else []) + dsf + notes:
        binary = path.lower().endswith('.dsf')
        data = open(path, 'rb').read()
        new = dsf_renamed(data, table) if binary else text_renamed(data, table)
        if new == data: continue
        before = dsf_references(path) if binary else text_references(path, skip_prefs=False)
        print('%s: %d шляхів%s' % (path, len(before & set(table)), '' if write else ' (пробний запуск)'))
        if not write: continue
        if path == wed:
            with open(wed + '.bak_before_library_rename', 'xb') as f: f.write(data)
        with open(path, 'wb') as f: f.write(new)
