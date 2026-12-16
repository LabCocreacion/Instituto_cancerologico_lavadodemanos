"""Pruebas del registro de diagnóstico de la demo (scripts/diagnostico.py)."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

from diagnostico import DiagnosticLog, draw_panel  # noqa: E402

NAMES = ["Paso 1", "Paso 2", "Paso 3", "Paso 4", "Paso 5", "Paso 6"]


def scores(**by_class):
    s = [0.0] * 6
    for k, v in by_class.items():
        s[int(k[1:])] = v
    return s


def test_predicho_es_la_clase_mayor_solo_si_supera_el_umbral():
    log = DiagnosticLog(NAMES, threshold=0.6)
    assert log.predicted(scores(c5=0.9, c0=0.4)) == 5
    assert log.predicted(scores(c5=0.5)) is None


def test_matriz_de_confusion_y_resumen():
    log = DiagnosticLog(NAMES, threshold=0.6)
    log.record(0, scores(c5=0.9), True)   # hace el paso 1, el modelo dice paso 6
    log.record(0, scores(c0=0.8), True)   # acierto
    log.record(None, scores(c5=0.7), True)  # no hace ningún paso, el modelo dice paso 6
    assert log.confusion() == {(0, 5): 1, (0, 0): 1, (None, 5): 1}

    lines = log.summary().splitlines()
    fila_paso1 = next(line for line in lines if line.startswith('Paso 1'))
    assert fila_paso1.split() == ['Paso', '1', '50%', '0%', '0%', '0%', '0%', '50%', '0%', '2']
    assert any(line.startswith('Ninguno') for line in lines)


def test_resumen_sin_registros():
    assert 'No se registraron' in DiagnosticLog(NAMES, 0.6).summary()


def test_guarda_csv(tmp_path):
    log = DiagnosticLog(NAMES, threshold=0.6)
    log.record(2, scores(c2=0.75), False)
    path = log.save_csv(tmp_path)
    rows = list(csv.reader(open(path, encoding='utf-8')))
    assert rows[0] == ['real', 'predicho', 'entrada'] + NAMES
    assert rows[1][:3] == ['Paso 3', 'Paso 3', 'color']
    assert rows[1][5] == '0.750'


def test_draw_panel_no_falla_en_cuadros_pequenos_y_grandes():
    for shape in ((480, 640, 3), (720, 1280, 3)):
        frame = np.zeros(shape, np.uint8)
        draw_panel(frame, NAMES, scores(c5=0.9), 0.6, None, True)
        assert frame.any()
