"""Спільні шляхи генераторів бібліотеки.

Запуск будь-якого генератора: python make_<назва>.py [тека виводу]
Без аргументу файли пишуться в _src/_tmp (git її ігнорує), бо частину ассетів після генерації доробляли вручну й
запуск «наосліп» їх затер би. Щоб оновити саму бібліотеку, передай її корінь: python make_<назва>.py .."""
import os
import sys

SRC = os.path.dirname(os.path.realpath(__file__))
LIBRARY = os.path.dirname(SRC)                       # звідси читаємо наявні ассети
OUTPUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(SRC, '_tmp')


def _output(*parts):
    path = os.path.join(OUTPUT, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def object_path(name):
    """object_path('signs/arrow_red.obj') -> <вивід>/objects/signs/arrow_red.obj"""
    return _output('objects', name)


def texture_path(name):
    """texture_path('arrow_red.png') -> <вивід>/textures/arrow_red.png; у самому OBJ пиши ../../textures/arrow_red.png"""
    return _output('textures', name)
