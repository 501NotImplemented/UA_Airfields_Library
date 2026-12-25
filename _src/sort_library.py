"""Розкласти великі категорії library.txt на підгрупи: ua_airfields/<категорія>/<підгрупа>/<назва>. Файли в objects/ не рухаються.

  python sort_library.py            нові ассети з плаского шляху переходять у свою підгрупу
  python sort_library.py --alias    ще й лишити плаский шлях псевдонімом після DEPRECATED (для вже опублікованих шляхів)
Підгрупу задає початок назви; найдовший збіг перемагає. Назва без правила - помилка: допиши її сюди."""
import csv
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
GROUPS = {
    'aircraft': [
        ('aeroclub', 'Aeroclub and light aircraft', 'an2_ blanik glider_trailer pzl101 wilga yak12a yak18t yak52 a22_ trike_'),
        ('airliners', 'Airliners', 'an24_stripes an24_white an28 an74 an140 an148 il18 il62 l410 li2_metal tu134_ tu154 yak40 yak42'),
        ('bombers', 'Bombers', 'il28 tu16 tu22_ tu22m3 tu95 tu160'),
        ('decoys', 'Decoys', 'decoy_'),
        ('fighters', 'Fighters and interceptors', 'mig15 mig17 mig21 mig23 mig25pd mig29 su9 su15 su27'),
        ('helicopters', 'Helicopters', 'ka25 ka26 ka27 ka29 mi2_ mi6 mi8 mi26 mi14 mi24'),
        ('maritime', 'Maritime patrol aircraft', 'be12 il38 tu142'),
        ('reconnaissance', 'Reconnaissance and electronic warfare', 'an30 mig25rb su17m4r su24mr yak28pp'),
        ('strike', 'Strike aircraft', 'su7b su17 su22m4 su24m_ su25'),
        ('trainers', 'Military trainers', 'l29 l39 su17um3 su25ub su27ub mig21um tu134ubl'),
        ('transport', 'Military transport and tankers', 'an12 an24_ua an26 an32 an72 an22 an124 il76 il78 li2_green'),
        ('wrecks', 'Derelict aircraft', 'wreck_'),
    ],
    'ground_equipment': [
        ('agricultural', 'Agricultural aviation', 'big_bag chemical_drum fertilizer'),
        ('arresting_gear', 'Emergency arresting nets', 'arresting_net'),
        ('baggage_cargo', 'Baggage and pallets', 'baggage pallet'),
        ('drums_waste', 'Drums, bins and waste', 'drum steel_drum waste'),
        ('ladders_platforms', 'Ladders, stairs and platforms', 'an2_service_stairs cockpit_ladder rolling_ladder scissor_lift service_platform service_stairs step_box tall_ladder trestle_ladder'),
        ('servicing', 'Gases, heaters, jacks, storage', 'engine_heater gas_ storage tail_jack wing_jack'),
        ('towbars_chocks', 'Tow bars and chocks', 'an2_towbar towbar wheel_chock'),
    ],
    'vehicles': [
        ('air_defence_armour', 'Air defence launchers, armoured vehicles', 'brdm2 btr70 pr11 s75 s125 zu23'),
        ('aircraft_servicing', 'Power, gas, heating and inspection vehicles', 'akzs75 apa5d apa80 as157 autolift ump350 upg300 vz20'),
        ('airfield_maintenance', 'Runway cleaning, de-icing, follow-me, winches', 'de226 glider_winch pm130 thermal_truck tms65 uaz452_follow_me wind_machine'),
        ('buses', 'Buses', 'laz695 laz42021 liaz677 paz3205'),
        ('cars', 'Cars and light off-road', 'gaz67 gaz69 moskvich tavria uaz452 uaz469 vaz2101 volga zaz968'),
        ('fire', 'Fire engines', 'aa8 aa60 ac40'),
        ('fuel', 'Fuel and oil tankers', 'atmz5 atz mz66 tz5 tz22 tz60'),
        ('passenger', 'Passenger stairs, apron buses, ambulift', 'ambulift appa4 spt114 spt154 uaz452_airstair'),
        ('radars_control', 'Radars, radio stations, flight control', 'apm90 p15 p18 p19 p37 prv13 r140 r409 rsp6 rsp10 skp11 snr125 ural_command_post'),
        ('trucks_tractors', 'Trucks, vans, tractors, forklifts', 'dt75 forklift gaz51 gaz53 gaz63 gaz66 kamaz5320 kung_ mtz80 t16 ural_kung zil130_semitrailer zil131_kung zil157 zis5'),
        ('tugs', 'Aircraft and baggage tugs', 'belaz7421 ep006 kraz_tug maz537 zil130_tug'),
        ('wrecks', 'Derelict vehicles', 'wreck_'),
    ],
}
MARK = '# Flat paths of aircraft, ground_equipment and vehicles (before 23 December 2026), split into subgroups since then.'


def natural(s): return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]


def group(cat, name):
    hit = [(len(p), g) for g, _, ps in GROUPS[cat] for p in ps.split() if name.startswith(p)]
    if not hit: raise SystemExit('немає підгрупи для %s/%s: допиши її в sort_library.py' % (cat, name))
    return max(hit)[1]


def main(alias):
    path = os.path.join(ROOT, 'library.txt'); raw = open(path, encoding='utf-8', newline='').read(); nl = '\r\n' if '\r\n' in raw else '\n'
    head, tail = raw.split(nl + 'DEPRECATED' + nl); lines = head.split(nl); old, table = [], {}
    for cat, groups in GROUPS.items():
        rx = re.compile(r'EXPORT ua_airfields/%s/(?:[^/ ]+/)?([^/ ]+) (\S+)$' % cat); mine = [(i, l, rx.match(l)) for i, l in enumerate(lines) if rx.match(l)]; place = {g: [] for g, _, _ in groups}
        for _, l, m in mine:
            new = 'ua_airfields/%s/%s/%s' % (cat, group(cat, m[1]), m[1]); place[new.split('/')[2]].append((natural(m[1]), 'EXPORT %s %s' % (new, m[2]))); was = l.split()[1]
            if was != new: table[was] = new; old.append('EXPORT %s %s' % (was, m[2]))
        block = []
        for g, title, _ in groups:
            if place[g]: block += ['# %s/%s: %s' % (cat, g, title)] + [l for _, l in sorted(place[g])] + ['']
        first = mine[0][0]; drop = {i for i, _, _ in mine} | {i for i, l in enumerate(lines) if l.startswith('# %s/' % cat)}
        out, put = [], False
        for i, l in enumerate(lines):
            if i == first: out += block; put = True
            if i not in drop and not (put and l == '' and out and out[-1] == ''): out.append(l)
        lines = out
    if alias and old:
        rows = tail.split(nl); at = rows.index('PUBLIC'); rows[at:at] = ([] if MARK in rows else [MARK]) + sorted(old, key=natural); tail = nl.join(rows)
        f = os.path.join(ROOT, 'RENAMES.csv'); text = open(f, encoding='utf-8', newline='').read(); e = '\r\n' if '\r\n' in text else '\n'; rows = list(csv.reader(text.splitlines()))
        for r in rows:
            if r[0] == 'virtual_path': r[2] = table.get(r[2], r[2])
        have = {r[1] for r in rows}; rows += [['virtual_path', a, b] for a, b in sorted(table.items(), key=lambda t: natural(t[0])) if a not in have]
        open(f, 'w', encoding='utf-8', newline='').write(e.join(','.join(r) for r in rows) + e)
    open(path, 'w', encoding='utf-8', newline='').write(nl.join(lines) + nl + 'DEPRECATED' + nl + tail); print('перенесено', len(table), 'псевдонімів', len(old) if alias else 0)


if __name__ == '__main__': main('--alias' in sys.argv)
