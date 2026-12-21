"""Lógica del modelo: carga, detección y suavizado de resultados entre cuadros."""
from collections import Counter, deque

import cv2
import numpy as np

import config


def get_device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def load_model(weights_path=config.WEIGHTS_PATH):
    from ultralytics import YOLO
    return YOLO(str(weights_path))


def class_label(class_id):
    if 0 <= class_id < len(config.CLASS_NAMES):
        return config.CLASS_NAMES[class_id]
    return f"Class {class_id}"


def preprocess(frame, grayscale=None, stretch=None):
    """Prepara un cuadro BGR igual que las imágenes del entrenamiento.

    Si stretch es verdadero lo estira a INPUT_SIZE x INPUT_SIZE (modelo heredado); si no,
    lo deja igual y ultralytics lo escala sin deformarlo (modelos de training/train.py).
    Si grayscale es verdadero lo pasa a escala de grises conservando 3 canales
    (el modelo espera 3 canales).
    """
    if grayscale is None:
        grayscale = config.GRAYSCALE
    if stretch is None:
        stretch = config.STRETCH_INPUT
    input_frame = cv2.resize(frame, (config.INPUT_SIZE, config.INPUT_SIZE)) if stretch else frame
    if grayscale:
        gray = cv2.cvtColor(input_frame, cv2.COLOR_BGR2GRAY)
        input_frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return input_frame


def detect(model, frame, device=None, verbose=True, grayscale=None, conf=None, stretch=None):
    """Ejecuta el modelo sobre un cuadro BGR.

    El cuadro se prepara con preprocess() y las cajas se devuelven en coordenadas
    del cuadro original.
    verbose (por defecto) imprime en consola lo que detecta el modelo en cada cuadro.
    conf es la confianza mínima de las cajas que devuelve el modelo (None = la de
    ultralytics, 0.25); un valor bajo sirve para diagnosticar qué otros pasos considera.
    """
    if stretch is None:
        stretch = config.STRETCH_INPUT
    height, width = frame.shape[:2]
    input_frame = preprocess(frame, grayscale, stretch)
    kwargs = {} if conf is None else {'conf': conf}
    if not stretch:
        kwargs['imgsz'] = config.INPUT_SIZE
    result = model.predict(input_frame, device=device, verbose=verbose, **kwargs)[0]

    # Sin estirar, ultralytics ya devuelve las cajas en coordenadas del cuadro original
    scale = np.array([width / config.INPUT_SIZE, height / config.INPUT_SIZE] * 2) if stretch else np.ones(4)
    boxes = []
    for x1, y1, x2, y2, conf, cls in result.boxes.data.cpu().numpy():
        x1, y1, x2, y2 = (np.array([x1, y1, x2, y2]) * scale).astype(int)
        class_id = int(cls)
        boxes.append({
            'x1': int(x1), 'y1': int(y1), 'x2': int(x2), 'y2': int(y2),
            'class': class_id,
            'label': class_label(class_id),
            'confidence': float(conf),
        })
    return boxes


def confidence_per_class(boxes, num_classes=None):
    """Mayor confianza de cada clase en un cuadro (0 si la clase no aparece)."""
    if num_classes is None:
        num_classes = len(config.CLASS_NAMES)
    scores = [0.0] * num_classes
    for box in boxes:
        if 0 <= box['class'] < num_classes:
            scores[box['class']] = max(scores[box['class']], box['confidence'])
    return scores


def draw_boxes(frame, boxes, color=(0, 255, 0)):
    """Devuelve una copia del cuadro con las cajas y etiquetas dibujadas (verde por defecto)."""
    output = frame.copy()
    for box in boxes:
        cv2.rectangle(output, (box['x1'], box['y1']), (box['x2'], box['y2']), color, 2)
        cv2.putText(output, f"{box['label']}: {box['confidence']:.2f}",
                    (box['x1'], box['y1'] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return output


class StepSmoother:
    """Suaviza el paso detectado usando las últimas N detecciones.

    Devuelve el paso más frecuente del historial reciente (y su mayor confianza),
    para evitar saltos entre pasos por un cuadro mal clasificado.
    """

    def __init__(self, history_size=config.DETECTION_HISTORY_SIZE,
                 threshold=config.CONFIDENCE_THRESHOLD):
        self.threshold = threshold
        self.history = deque(maxlen=history_size)

    def update(self, boxes):
        """Agrega las cajas de un cuadro y devuelve (class_id, confianza) o (None, 0)."""
        best = max(boxes, key=lambda b: b['confidence'], default=None)
        if best and best['confidence'] > self.threshold:
            self.history.append((best['class'], best['confidence']))
        else:
            self.history.append((None, 0))

        valid = [(c, conf) for c, conf in self.history if c is not None]
        if not valid:
            return None, 0

        # En empate gana el paso que apareció primero en el historial
        class_id = Counter(c for c, _ in valid).most_common(1)[0][0]
        confidence = max(conf for c, conf in valid if c == class_id)
        return class_id, confidence
