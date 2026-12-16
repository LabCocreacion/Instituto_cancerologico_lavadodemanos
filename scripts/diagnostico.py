"""Registro de diagnóstico para la demo: compara el paso real con el que predice el modelo.

La persona indica con las teclas 1-6 qué paso está haciendo (0 = otra cosa / ningún paso).
Cada cuadro se registra con el paso real, el paso predicho y la confianza de cada clase.
Al final se resume en una matriz de confusión y se guarda un CSV.

Un CSV guardado se puede volver a resumir con otro umbral:
    python scripts/diagnostico.py diagnostico/diagnostico_AAAAMMDD_HHMMSS.csv --umbral 0.25
"""
import argparse
import csv
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import time

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from detector import StepSmoother  # noqa: E402

NONE_LABEL = 'Ninguno'
WEB_STEP_SECONDS = 7  # STEP_DURATION de static/js/app.js: segundos reconocidos para pasar de paso
LEGACY_FPS = 26  # CSV antiguos sin tiempo: cuadros por segundo medidos en la demo
MAX_GAP = 0.5  # Una pausa más larga (registro en 'p') no suma tiempo


class DiagnosticLog:
    def __init__(self, class_names, threshold):
        self.class_names = list(class_names)
        self.threshold = threshold
        self.rows = []

    @classmethod
    def from_csv(cls, path, threshold):
        """Carga un CSV guardado con save_csv() para resumirlo con otro umbral."""
        with open(path, encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            timed = header[-1] == 'segundo'
            log = cls(header[3:-1] if timed else header[3:], threshold)
            for i, row in enumerate(reader):
                real = None if row[0] == NONE_LABEL else log.class_names.index(row[0])
                values = row[3:-1] if timed else row[3:]
                moment = float(row[-1]) if timed else i / LEGACY_FPS
                log.record(real, [float(c) for c in values], row[2] == 'grises', moment)
        return log

    def predicted(self, scores, threshold=None):
        """Paso predicho en un cuadro: la clase de mayor confianza si supera el umbral."""
        if threshold is None:
            threshold = self.threshold
        best = max(range(len(scores)), key=lambda i: scores[i])
        return best if scores[best] > threshold else None

    def record(self, real_step, scores, grayscale, moment=None):
        """real_step: índice del paso que se está haciendo, o None si no es ningún paso."""
        self.rows.append({
            'real': real_step,
            'predicho': self.predicted(scores),
            'grises': grayscale,
            'confianzas': list(scores),
            'tiempo': time() if moment is None else moment,
        })

    def hits(self, step):
        """(cuadros acertados, cuadros registrados) del paso real indicado, con el umbral de la tabla."""
        rows = [r for r in self.rows if r['real'] == step]
        return sum(r['predicho'] == step for r in rows), len(rows)

    def label(self, step):
        return NONE_LABEL if step is None else self.class_names[step]

    def confusion(self, threshold=None):
        """Counter de (paso real, paso predicho) -> número de cuadros, con el umbral indicado."""
        return Counter((r['real'], self.predicted(r['confianzas'], threshold)) for r in self.rows)

    def summary(self, threshold=None):
        """Tabla de texto: filas = paso real, columnas = % de cuadros predichos como cada paso.

        Por defecto usa el umbral de la aplicación; con otro umbral muestra, por ejemplo,
        cuántos cuadros acierta el modelo aunque con poca confianza.
        """
        if not self.rows:
            return "No se registraron cuadros (use las teclas 1-6 o 0 para indicar el paso real)."
        if threshold is None:
            threshold = self.threshold
        steps = list(range(len(self.class_names))) + [None]
        counts = self.confusion(threshold)
        headers = [self.label(s) for s in steps]
        width = max(len(h) for h in headers + ['Real \\ Predicho']) + 1
        lines = [f"Umbral de confianza: {threshold}",
                 "Real \\ Predicho".ljust(width) + ''.join(h.rjust(width) for h in headers)
                 + 'Cuadros'.rjust(width)]
        for real in steps:
            total = sum(counts[(real, p)] for p in steps)
            if not total:
                continue
            cells = ''.join(f"{100 * counts[(real, p)] / total:.0f}%".rjust(width) for p in steps)
            lines.append(self.label(real).ljust(width) + cells + str(total).rjust(width))
        return '\n'.join(lines)

    def web_progress(self, history_size=config.DETECTION_HISTORY_SIZE):
        """Simula la aplicación web sobre los cuadros registrados.

        Como app.py, el paso reconocido es el más frecuente entre los últimos cuadros que
        superan el umbral; como app.js, el paso se completa tras WEB_STEP_SECONDS segundos
        reconocido. Devuelve {paso real: (segundos reconocido, segundos registrados,
        segundos hasta completarlo o None)}.
        """
        smoother = StepSmoother(history_size, self.threshold)
        progress, previous = {}, None
        for r in self.rows:
            scores = r['confianzas']
            best = max(range(len(scores)), key=lambda i: scores[i])
            recognized, _ = smoother.update([{'class': best, 'confidence': scores[best]}])
            gap = 0 if previous is None else min(max(r['tiempo'] - previous, 0), MAX_GAP)
            previous = r['tiempo']
            if r['real'] is None:
                continue
            done, total, finished = progress.get(r['real'], (0.0, 0.0, None))
            total += gap
            if recognized == r['real']:
                done += gap
                if finished is None and done >= WEB_STEP_SECONDS:
                    finished = total
            progress[r['real']] = (done, total, finished)
        return progress

    def web_summary(self):
        """Texto con lo que habría hecho la web en cada paso registrado."""
        progress = self.web_progress()
        if not progress:
            return ""
        lines = [f"Como en la web (umbral {self.threshold}, {WEB_STEP_SECONDS} s reconocido por paso):"]
        for step in sorted(progress):
            done, total, finished = progress[step]
            result = f"PASA a los {finished:.0f} s" if finished is not None else "no pasa"
            lines.append(f"  {self.label(step)}: {done:.1f} s reconocido de {total:.0f} s registrados -> {result}")
        return '\n'.join(lines)

    def save_csv(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"diagnostico_{datetime.now():%Y%m%d_%H%M%S}.csv"
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['real', 'predicho', 'entrada'] + self.class_names + ['segundo'])
            start = self.rows[0]['tiempo'] if self.rows else 0
            for r in self.rows:
                writer.writerow([self.label(r['real']), self.label(r['predicho']),
                                 'grises' if r['grises'] else 'color']
                                + [f"{c:.3f}" for c in r['confianzas']]
                                + [f"{r['tiempo'] - start:.3f}"])
        return path


def draw_panel(frame, class_names, scores, threshold, real_step, recording, hits=None):
    """Dibuja barras con la confianza de cada paso y el paso real indicado.

    hits = (acertados, registrados) del paso real: el mismo porcentaje que saldrá en la tabla.
    """
    # Esquina superior derecha, debajo de los textos de tiempo y modo
    x0, y0, bar_w, row_h = frame.shape[1] - 260, 100, 150, 24
    cv2.rectangle(frame, (x0 - 10, y0 - 15), (frame.shape[1] - 5, y0 + row_h * 9), (0, 0, 0), -1)
    best = max(range(len(scores)), key=lambda i: scores[i])
    for i, (name, score) in enumerate(zip(class_names, scores)):
        y = y0 + i * row_h
        color = (0, 255, 0) if i == best and score > threshold else (200, 200, 200)
        cv2.putText(frame, name, (x0, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        cv2.rectangle(frame, (x0 + 60, y), (x0 + 60 + int(bar_w * score), y + 14), color, -1)
        cv2.putText(frame, f"{score:.2f}", (x0 + 65 + bar_w, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    # Línea del umbral
    tx = x0 + 60 + int(bar_w * threshold)
    cv2.line(frame, (tx, y0 - 5), (tx, y0 + row_h * len(class_names)), (0, 0, 255), 1)
    if recording:
        real = NONE_LABEL if real_step is None else class_names[real_step]
        text = f"Real: {real} (REC)"
    else:
        text = "Real: presione 1-6 o 0"
    cv2.putText(frame, text, (x0, y0 + row_h * 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    if recording and hits and hits[1]:
        ok, total = hits
        cv2.putText(frame, f"Verde y correcto: {100 * ok / total:.0f}% ({ok}/{total})",
                    (x0, y0 + row_h * 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return frame


def main():
    parser = argparse.ArgumentParser(description="Resume un CSV de diagnóstico con otro umbral.")
    parser.add_argument('csv', help="CSV guardado por la demo en modo diagnóstico")
    parser.add_argument('--umbral', type=float, default=0.6, help="Confianza mínima (por defecto 0.6)")
    args = parser.parse_args()
    log = DiagnosticLog.from_csv(args.csv, args.umbral)
    print(log.summary())
    print("\n" + log.web_summary())


if __name__ == '__main__':
    main()
