"""Registro de diagnóstico para la demo: compara el paso real con el que predice el modelo.

La persona indica con las teclas 1-6 qué paso está haciendo (0 = otra cosa / ningún paso).
Cada cuadro se registra con el paso real, el paso predicho y la confianza de cada clase.
Al final se resume en una matriz de confusión y se guarda un CSV.
"""
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2

NONE_LABEL = 'Ninguno'


class DiagnosticLog:
    def __init__(self, class_names, threshold):
        self.class_names = list(class_names)
        self.threshold = threshold
        self.rows = []

    def predicted(self, scores):
        """Paso predicho en un cuadro: la clase de mayor confianza si supera el umbral."""
        best = max(range(len(scores)), key=lambda i: scores[i])
        return best if scores[best] > self.threshold else None

    def record(self, real_step, scores, grayscale):
        """real_step: índice del paso que se está haciendo, o None si no es ningún paso."""
        self.rows.append({
            'real': real_step,
            'predicho': self.predicted(scores),
            'grises': grayscale,
            'confianzas': list(scores),
        })

    def label(self, step):
        return NONE_LABEL if step is None else self.class_names[step]

    def confusion(self):
        """Counter de (paso real, paso predicho) -> número de cuadros."""
        return Counter((r['real'], r['predicho']) for r in self.rows)

    def summary(self):
        """Tabla de texto: filas = paso real, columnas = % de cuadros predichos como cada paso."""
        if not self.rows:
            return "No se registraron cuadros (use las teclas 1-6 o 0 para indicar el paso real)."
        steps = list(range(len(self.class_names))) + [None]
        counts = self.confusion()
        headers = [self.label(s) for s in steps]
        width = max(len(h) for h in headers + ['Real \\ Predicho']) + 1
        lines = [f"Umbral de confianza: {self.threshold}",
                 "Real \\ Predicho".ljust(width) + ''.join(h.rjust(width) for h in headers)
                 + 'Cuadros'.rjust(width)]
        for real in steps:
            total = sum(counts[(real, p)] for p in steps)
            if not total:
                continue
            cells = ''.join(f"{100 * counts[(real, p)] / total:.0f}%".rjust(width) for p in steps)
            lines.append(self.label(real).ljust(width) + cells + str(total).rjust(width))
        return '\n'.join(lines)

    def save_csv(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"diagnostico_{datetime.now():%Y%m%d_%H%M%S}.csv"
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['real', 'predicho', 'entrada'] + self.class_names)
            for r in self.rows:
                writer.writerow([self.label(r['real']), self.label(r['predicho']),
                                 'grises' if r['grises'] else 'color']
                                + [f"{c:.3f}" for c in r['confianzas']])
        return path


def draw_panel(frame, class_names, scores, threshold, real_step, recording):
    """Dibuja barras con la confianza de cada paso y el paso real indicado."""
    # Esquina superior derecha, debajo de los textos de tiempo y modo
    x0, y0, bar_w, row_h = frame.shape[1] - 260, 100, 150, 24
    cv2.rectangle(frame, (x0 - 10, y0 - 15), (frame.shape[1] - 5, y0 + row_h * 8), (0, 0, 0), -1)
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
    return frame
