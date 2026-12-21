"""Pruebas del registro de diagnóstico de la demo (scripts/diagnostico.py)."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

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


def test_resumen_con_otro_umbral_cuenta_los_aciertos_de_baja_confianza():
    log = DiagnosticLog(NAMES, threshold=0.6)
    log.record(0, scores(c0=0.4), True)  # acierto visible en pantalla, pero bajo el umbral
    fila = lambda texto: next(l for l in texto.splitlines() if l.startswith('Paso 1')).split()
    assert fila(log.summary())[2] == '0%'
    assert fila(log.summary(0.25))[2] == '100%'


def test_resume_un_csv_guardado_con_otro_umbral(tmp_path):
    log = DiagnosticLog(NAMES, threshold=0.6)
    log.record(2, scores(c2=0.45), True)
    log.record(None, scores(), True)
    loaded = DiagnosticLog.from_csv(log.save_csv(tmp_path), 0.25)
    assert loaded.confusion() == {(2, 2): 1, (None, None): 1}
    assert loaded.rows[0]['grises']


def test_hits_coincide_con_la_tabla():
    log = DiagnosticLog(NAMES, threshold=0.6)
    log.record(1, scores(c1=0.9), True)
    log.record(1, scores(c1=0.5), True)
    log.record(1, scores(c3=0.8), True)
    assert log.hits(1) == (1, 3)
    fila = next(l for l in log.summary().splitlines() if l.startswith('Paso 2')).split()
    assert fila[3] == '33%'


def test_web_pasa_el_paso_con_cuadros_sueltos_sobre_el_umbral():
    # A 10 cuadros por segundo, 1 de cada 3 cuadros en verde: la web lo reconoce casi siempre
    log = DiagnosticLog(NAMES, threshold=0.6)
    for i in range(100):
        log.record(0, scores(c0=0.9 if i % 3 == 0 else 0.3), True, i / 10)
    done, total, finished = log.web_progress()[0]
    assert done == pytest.approx(9.9, abs=0.01) and finished == pytest.approx(7.0, abs=0.01)
    assert 'PASA' in log.web_summary()
    fila = next(l for l in log.summary().splitlines() if l.startswith('Paso 1')).split()
    assert fila[2] == '34%'  # por cuadro, en cambio, solo acierta 1 de cada 3


def test_web_no_pasa_si_reconoce_otro_paso_y_no_cuenta_las_pausas():
    log = DiagnosticLog(NAMES, threshold=0.6)
    for i in range(50):
        log.record(2, scores(c1=0.9), True, i / 10)
    log.record(2, scores(c1=0.9), True, 60.0)  # tras una pausa larga
    done, total, finished = log.web_progress()[2]
    assert done == 0 and finished is None and total < 6
    assert 'no pasa' in log.web_summary()


def test_csv_guarda_el_tiempo_y_se_puede_releer(tmp_path):
    log = DiagnosticLog(NAMES, threshold=0.6)
    for i in range(3):
        log.record(0, scores(c0=0.9), True, 100 + i / 10)
    loaded = DiagnosticLog.from_csv(log.save_csv(tmp_path), 0.6)
    assert [round(r['tiempo'], 1) for r in loaded.rows] == [0.0, 0.1, 0.2]
    assert loaded.class_names == NAMES


def test_resumen_sin_registros():
    assert 'No se registraron' in DiagnosticLog(NAMES, 0.6).summary()


def test_guarda_csv(tmp_path):
    log = DiagnosticLog(NAMES, threshold=0.6)
    log.record(2, scores(c2=0.75), False)
    path = log.save_csv(tmp_path)
    rows = list(csv.reader(open(path, encoding='utf-8')))
    assert rows[0] == ['real', 'predicho', 'entrada'] + NAMES + ['segundo']
    assert rows[1][:3] == ['Paso 3', 'Paso 3', 'color']
    assert rows[1][5] == '0.750'


def test_draw_panel_no_falla_en_cuadros_pequenos_y_grandes():
    for shape in ((480, 640, 3), (720, 1280, 3)):
        frame = np.zeros(shape, np.uint8)
        draw_panel(frame, NAMES, scores(c5=0.9), 0.6, None, True, hits=(3, 10))
        assert frame.any()
