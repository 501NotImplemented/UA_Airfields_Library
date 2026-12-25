"""Посилання сценаріїв на бібліотеку: читання й заміна віртуальних шляхів у earth.wed.xml та бінарних DSF."""
import hashlib
import os
import re
import struct

PREFIXES = ('ua_airfields/', 'ua_af/')
_REF = re.compile(rb'(?:%s)[A-Za-z0-9_./-]+\.(?:obj|fac|pol|for|agp|lin|str)' % b'|'.join(p.encode() for p in PREFIXES))
_PREF = re.compile(rb'<pref [^>]*>')         # останній вибраний ресурс у WED: не розміщений об'єкт


def _atoms(data, start, end):
    pos = start
    while pos < end:
        size = struct.unpack_from('<I', data, pos + 4)[0]
        if size < 8 or pos + size > end:
            raise ValueError('пошкоджений атом DSF на %d' % pos)
        yield data[pos:pos + 4][::-1], pos, size
        pos += size


def _atom(name, body):
    return name[::-1] + struct.pack('<I', len(body) + 8) + body


def dsf_references(path):
    data = open(path, 'rb').read()
    if data[:8] != b'XPLNEDSF':
        raise ValueError('не нестиснений DSF: ' + path)
    found = set()
    for name, pos, size in _atoms(data, 12, len(data) - 16):
        if name == b'DEFN':
            for _, p, n in _atoms(data, pos + 8, pos + size):
                found |= {s.decode() for s in data[p + 8:p + n].split(b'\0') if s.startswith(tuple(x.encode() for x in PREFIXES))}
    return found


def dsf_renamed(data, table):
    """Той самий DSF з новими шляхами у таблицях визначень (DEFN); решта атомів байт у байт, MD5 у кінці перераховано."""
    out = [data[:12]]
    for name, pos, size in _atoms(data, 12, len(data) - 16):
        if name != b'DEFN':
            out.append(data[pos:pos + size])
            continue
        body = b''
        for sub, p, n in _atoms(data, pos + 8, pos + size):
            names = [table.get(s.decode('utf-8', 'surrogateescape'), None) or s for s in data[p + 8:p + n].split(b'\0')]
            body += _atom(sub, b'\0'.join(s.encode() if isinstance(s, str) else s for s in names))
        out.append(_atom(name, body))
    out = b''.join(out)
    return out + hashlib.md5(out).digest()


def text_references(path, skip_prefs=True):
    data = open(path, 'rb').read()
    if skip_prefs:
        data = _PREF.sub(b'', data)
    return {m.decode() for m in _REF.findall(data)}


def text_renamed(data, table):
    return _REF.sub(lambda m: table.get(m[0].decode(), m[0].decode()).encode(), data)


def package_files(package):
    """(earth.wed.xml або None, [DSF]) одного сценарію"""
    wed = os.path.join(package, 'earth.wed.xml')
    nav = os.path.join(package, 'Earth nav data')
    dsf = [os.path.join(d, f) for d, _, files in os.walk(nav) for f in files if f.lower().endswith('.dsf')]
    return (wed if os.path.exists(wed) else None), sorted(dsf)
