"""Evalúa el modelo sobre las muestras de imagen guardadas por el modo diagnóstico.

Uso (desde la raíz del proyecto):
    python scripts/evaluar_cuadros.py diagnostico/cuadros_20261129_215144
    python scripts/evaluar_cuadros.py diagnostico/cuadros_... --pesos runs/detect/lavado_manos/weights/best.pt

Las imágenes se llaman paso<N>_<n>.jpg o ninguno_<n>.jpg (el paso real que indicó la persona).
Prueba variantes de la imagen para descubrir si el problema es el montaje de la cámara:
rotaciones, espejo vertical, recorte cuadrado en lugar de estirar, color o grises.
Si una variante acierta mucho más, basta con ajustar la cámara (o el preprocesamiento).
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import detector  # noqa: E402


def center_square(frame):
    height, width = frame.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return frame[top:top + side, left:left + side]


VARIANTS = {
    'tal cual': lambda f: f,
    'rotada 90° horario': lambda f: cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE),
    'rotada 180°': lambda f: cv2.rotate(f, cv2.ROTATE_180),
    'rotada 90° antihorario': lambda f: cv2.rotate(f, cv2.ROTATE_90_COUNTERCLOCKWISE),
    'espejo vertical': lambda f: cv2.flip(f, 0),
    'recorte cuadrado central': center_square,
}


def real_step(path):
    match = re.match(r'paso(\d)_', path.name)
    return int(match.group(1)) - 1 if match else None


def predict(model, frame, grayscale):
    boxes = detector.detect(model, frame, verbose=False, grayscale=grayscale)
    best = max(boxes, key=lambda b: b['confidence'], default=None)
    if best and best['confidence'] > config.CONFIDENCE_THRESHOLD:
        return best['class'], best['confidence']
    return None, best['confidence'] if best else 0.0


def evaluate(model, images, transform, grayscale):
    hits, confidences, predicted = 0, [], Counter()
    for path in images:
        frame = transform(cv2.imread(str(path)))
        step, confidence = predict(model, frame, grayscale)
        hits += step == real_step(path)
        confidences.append(confidence)
        predicted[step] += 1
    return hits, sorted(confidences)[len(confidences) // 2], predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('carpeta', help="Carpeta con las muestras (diagnostico/cuadros_<fecha>)")
    parser.add_argument('--pesos', default=str(config.WEIGHTS_PATH), help="Pesos del modelo a evaluar")
    args = parser.parse_args()

    images = sorted(p for p in Path(args.carpeta).glob('paso*_*.jpg'))
    if not images:
        sys.exit(f"No hay imágenes paso<N>_*.jpg en {args.carpeta}")
    model = detector.load_model(args.pesos)
    print(f"Modelo: {args.pesos} | {len(images)} imágenes | "
          f"por paso: {dict(sorted(Counter(real_step(p) + 1 for p in images).items()))}\n")
    print(f"{'Variante':<28}{'Entrada':<9}{'Aciertos':>10}{'Conf. mediana':>15}  Predicciones más frecuentes")
    for name, transform in VARIANTS.items():
        for grayscale in (True, False):
            hits, median, predicted = evaluate(model, images, transform, grayscale)
            top = ', '.join(f"{'Ninguno' if s is None else config.CLASS_NAMES[s]}: {n}"
                            for s, n in predicted.most_common(3))
            print(f"{name:<28}{'grises' if grayscale else 'color':<9}"
                  f"{hits / len(images):>9.0%} {median:>14.2f}  {top}")


if __name__ == '__main__':
    main()
