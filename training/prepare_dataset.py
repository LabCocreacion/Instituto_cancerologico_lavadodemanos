"""Prepara el dataset PSKUS (videos de lavado de manos) para entrenar el detector YOLOv8.

Uso (desde la raíz del proyecto):
    python training/prepare_dataset.py datasets/pskus datasets/pskus_prep
    python training/prepare_dataset.py datasets/pskus datasets/pskus_sin_104 --camara-prueba camera104

Entrada: los zips de PSKUS descomprimidos en datasets/pskus/, de modo que queden
datasets/pskus/DataSet<N>/Videos/*.mp4 y datasets/pskus/DataSet<N>/Annotations/Annotator<K>/*.csv.

Qué hace:
  1. Lee las anotaciones de cada video (código de movimiento por cuadro, de uno o más
     anotadores) y se queda con los cuadros de los pasos 1 a 6 en que todos los anotadores
     coinciden y que no están en una transición entre pasos.
  2. Reparte videos completos: ~80 % entrenamiento, ~10 % validación y ~10 % prueba.
     Con --camara-prueba, la prueba es una cámara (lavamanos) completa que el modelo no ve:
     mide el desempeño con un lavamanos nuevo.
  3. Extrae un cuadro cada --cada segundos y le pone una caja que rodea las manos, calculada
     con MediaPipe Hands (o con un modelo YOLO, usando --pesos-cajas). El paso de la caja sale
     de la anotación de PSKUS, no del detector de manos.
  4. Guarda los cuadros en escala de grises (GRAYSCALE=1 en la app; --color para dejarlos a color)
     y crea revision/ con mosaicos de muestra para revisar las cajas a ojo antes de entrenar.

PSKUS: https://zenodo.org/records/4537209, licencia CC BY-SA 4.0.
"""
import argparse
import csv
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import urllib.request

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'training'))

from check_dataset import EXPECTED_NAMES  # noqa: E402

CAMERA = re.compile(r'(camera\d+)', re.IGNORECASE)
SPLITS = ('train', 'val', 'test')
REVIEW_SAMPLES = 48
HAND_MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
                  'hand_landmarker/float16/latest/hand_landmarker.task')
HAND_MODEL_PATH = ROOT / 'datasets' / 'modelos' / 'hand_landmarker.task'
BOX_PADDING = 0.15  # Margen alrededor de las manos, como fracción del tamaño de la caja
MIN_ASPECT = 0.6  # Ningún lado de la caja es menor que esta fracción del otro (una mano de perfil)


def camera_of(video_name):
    """Cámara (lavamanos) de un video: '2020-06-27_08-34-53_camera104' -> 'camera104'."""
    match = CAMERA.search(video_name)
    return match.group(1).lower() if match else 'desconocida'


def read_annotation(csv_path):
    """Lista de (is_washing, movement_code) por cuadro, de un CSV de PSKUS."""
    with open(csv_path, newline='') as file:
        return [(int(row['is_washing']), int(row['movement_code'])) for row in csv.DictReader(file)]


def consensus(annotations):
    """Clase YOLO (0-5 = paso 1-6) de cada cuadro, o None.

    Solo hay clase si todos los anotadores marcan lavado y el mismo código de 1 a 6.
    Los códigos 0 (otro movimiento) y 7 (cerrar el grifo) quedan fuera.
    """
    length = min(len(a) for a in annotations)
    labels = []
    for frame in range(length):
        marks = {a[frame] for a in annotations}
        if len(marks) == 1:
            is_washing, code = marks.pop()
            labels.append(code - 1 if is_washing and 1 <= code <= 6 else None)
        else:
            labels.append(None)
    return labels


def select_frames(labels, fps, every, margin):
    """Índices de cuadro a extraer: uno cada 'every' segundos, lejos de los cambios de paso.

    'margin' (segundos) exige que el paso sea el mismo antes y después del cuadro, para
    no tomar cuadros ambiguos de una transición.
    """
    step = max(1, round(every * fps))
    pad = round(margin * fps)
    chosen = []
    for frame in range(pad, len(labels) - pad, step):
        label = labels[frame]
        if label is not None and all(labels[i] == label for i in range(frame - pad, frame + pad + 1)):
            chosen.append(frame)
    return chosen


def collect(source, every, margin):
    """Videos de PSKUS con sus anotaciones y los cuadros que se usarán."""
    source = Path(source)
    videos = []
    for video in sorted(source.glob('DataSet*/Videos/*.mp4')):
        annotation_files = sorted(video.parent.parent.glob(f"Annotations/Annotator*/{video.stem}.csv"))
        if not annotation_files:
            continue
        labels = consensus([read_annotation(p) for p in annotation_files])
        capture = cv2.VideoCapture(str(video))
        fps = capture.get(cv2.CAP_PROP_FPS) or 30
        capture.release()
        frames = select_frames(labels, fps, every, margin)
        if frames:
            videos.append({'video': video, 'camera': camera_of(video.stem), 'labels': labels,
                           'frames': frames, 'annotators': len(annotation_files),
                           'classes': Counter(labels[f] for f in frames)})
    return videos


def split_videos(videos, val_fraction, test_fraction, seed, test_camera=None):
    """Asigna videos completos a train/val/test intentando cubrir todas las clases.

    Los cuadros de un mismo video son casi idénticos: si quedaran repartidos entre
    entrenamiento y validación, las métricas saldrían infladas.
    """
    assignment = {}
    pool = videos
    if test_camera:
        test_camera = test_camera.lower()
        held_out = [v for v in videos if v['camera'] == test_camera]
        if not held_out:
            cameras = sorted({v['camera'] for v in videos})
            raise ValueError(f"No hay videos de {test_camera}; cámaras disponibles: {', '.join(cameras)}")
        assignment.update({v['video']: 'test' for v in held_out})
        pool = [v for v in videos if v['camera'] != test_camera]
        test_fraction = 0

    order = list(pool)
    random.Random(seed).shuffle(order)
    totals = sum((v['classes'] for v in pool), Counter())
    targets = {'val': {c: n * val_fraction for c, n in totals.items()},
               'test': {c: n * test_fraction for c, n in totals.items()}}
    current = {'val': Counter(), 'test': Counter()}
    for video in order:
        counts = video['classes']

        def gain(split):
            # Cuánto acerca este video la partición a su meta por clase, sin pasarse demasiado
            return sum(min(n, max(targets[split][c] - current[split][c], 0)) for c, n in counts.items())

        best = max(('val', 'test'), key=gain)
        if gain(best) >= 0.5 * sum(counts.values()):
            assignment[video['video']] = best
            current[best].update(counts)
        else:
            assignment[video['video']] = 'train'
    return assignment


def hands_box(points, width, height, padding=BOX_PADDING, min_aspect=MIN_ASPECT):
    """Caja (x1, y1, x2, y2) que rodea todos los puntos de las manos (coordenadas 0-1).

    Agrega un margen y ensancha el lado corto hasta min_aspect del lado largo, porque con
    una sola mano de perfil los puntos quedan en una franja delgada.
    """
    xs = [x * width for x, _ in points]
    ys = [y * height for _, y in points]
    box_w = (max(xs) - min(xs)) * (1 + 2 * padding)
    box_h = (max(ys) - min(ys)) * (1 + 2 * padding)
    side = max(box_w, box_h)
    box_w, box_h = max(box_w, side * min_aspect), max(box_h, side * min_aspect)
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    return (int(max(0, cx - box_w / 2)), int(max(0, cy - box_h / 2)),
            int(min(width, cx + box_w / 2)), int(min(height, cy + box_h / 2)))


def mediapipe_boxer(model_path=HAND_MODEL_PATH, min_confidence=0.3):
    """Función que devuelve la caja que rodea las manos de un cuadro (MediaPipe Hands), o None.

    Si no está el modelo de MediaPipe (~8 MB), lo descarga de los servidores de Google.
    """
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    model_path = Path(model_path)
    if not model_path.exists():
        print(f"Descargando el modelo de manos de MediaPipe en {model_path} ...")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HAND_MODEL_URL, model_path)
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)), num_hands=2,
        min_hand_detection_confidence=min_confidence, min_hand_presence_confidence=min_confidence,
        running_mode=vision.RunningMode.IMAGE)
    landmarker = vision.HandLandmarker.create_from_options(options)

    def boxer(frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        points = [(p.x, p.y) for hand in result.hand_landmarks for p in hand]
        if not points:
            return None
        height, width = frame.shape[:2]
        return hands_box(points, width, height)
    return boxer


def model_boxer(weights, conf):
    """Función que devuelve la caja de las manos (x1, y1, x2, y2) de un cuadro, o None.

    Usa la caja de mayor confianza del modelo, sin importar qué paso predice.
    """
    import detector
    model = detector.load_model(weights)
    device = detector.get_device()

    def boxer(frame):
        boxes = detector.detect(model, frame, device=device, verbose=False, grayscale=True, conf=conf)
        best = max(boxes, key=lambda b: b['confidence'], default=None)
        return None if best is None else (best['x1'], best['y1'], best['x2'], best['y2'])
    return boxer


def yolo_line(class_id, box, width, height):
    x1, y1, x2, y2 = (max(0, min(v, limit)) for v, limit in zip(box, (width, height, width, height)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return (f"{class_id} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")


def extract(video, split, out_dir, boxer, grayscale):
    """Guarda los cuadros elegidos de un video con su etiqueta. Devuelve (guardados, sin caja)."""
    image_dir, label_dir = out_dir / split / 'images', out_dir / split / 'labels'
    wanted = set(video['frames'])
    capture = cv2.VideoCapture(str(video['video']))
    saved, missed, frame_index = Counter(), 0, -1
    last = max(wanted)
    while frame_index < last:
        if not capture.grab():
            break
        frame_index += 1
        if frame_index not in wanted:
            continue
        ok, frame = capture.retrieve()
        if not ok:
            continue
        box = boxer(frame)
        height, width = frame.shape[:2]
        class_id = video['labels'][frame_index]
        line = yolo_line(class_id, box, width, height) if box else None
        if line is None:
            missed += 1
            continue
        if grayscale:
            frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        name = f"{video['camera']}_{video['video'].stem}_f{frame_index:06d}"
        cv2.imwrite(str(image_dir / f"{name}.jpg"), frame)
        (label_dir / f"{name}.txt").write_text(line + '\n')
        saved[class_id] += 1
    capture.release()
    return saved, missed


def review_sheets(out_dir, samples=REVIEW_SAMPLES, per_sheet=12, seed=0):
    """Mosaicos con cajas y pasos dibujados, para revisar a ojo una muestra del dataset."""
    images = sorted((out_dir / 'train' / 'images').glob('*.jpg'))
    picked = random.Random(seed).sample(images, min(samples, len(images)))
    review_dir = out_dir / 'revision'
    review_dir.mkdir(exist_ok=True)
    tile_w, tile_h = 320, 240
    for sheet in range(0, len(picked), per_sheet):
        tiles = []
        for image_path in picked[sheet:sheet + per_sheet]:
            image = cv2.imread(str(image_path))
            height, width = image.shape[:2]
            label = image_path.parent.parent / 'labels' / f"{image_path.stem}.txt"
            class_id, cx, cy, w, h = map(float, label.read_text().split())
            x1, y1 = int((cx - w / 2) * width), int((cy - h / 2) * height)
            x2, y2 = int((cx + w / 2) * width), int((cy + h / 2) * height)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            tile = cv2.resize(image, (tile_w, tile_h))
            cv2.putText(tile, f"Paso {int(class_id) + 1}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
            tiles.append(tile)
        while len(tiles) % 4:
            tiles.append(np.zeros((tile_h, tile_w, 3), np.uint8))
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        cv2.imwrite(str(review_dir / f"muestra_{sheet // per_sheet + 1}.jpg"), np.vstack(rows))
    return review_dir


def prepare(source, out_dir, boxer=None, weights=None, box_conf=0.3, grayscale=True, every=0.5,
            margin=0.5, val_fraction=0.1, test_fraction=0.1, seed=0, test_camera=None):
    """Prepara el dataset y devuelve un resumen por partición."""
    source, out_dir = Path(source), Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} ya existe; bórrelo o elija otra carpeta")
    videos = collect(source, every, margin)
    if not videos:
        raise ValueError(f"No hay videos anotados en {source}: se esperaba "
                         f"{source}/DataSet<N>/Videos/*.mp4 con sus Annotations/ (ver README)")
    assignment = split_videos(videos, val_fraction, test_fraction, seed, test_camera)
    if boxer is None:
        boxer = model_boxer(weights, box_conf) if weights else mediapipe_boxer(min_confidence=box_conf)

    for split in SPLITS:
        (out_dir / split / 'images').mkdir(parents=True)
        (out_dir / split / 'labels').mkdir(parents=True)
    summary = {split: {'images': 0, 'per_class': Counter(), 'videos': 0, 'cameras': set(), 'missed': 0}
               for split in SPLITS}
    for number, video in enumerate(videos, 1):
        split = assignment[video['video']]
        saved, missed = extract(video, split, out_dir, boxer, grayscale)
        info = summary[split]
        info['images'] += sum(saved.values())
        info['per_class'].update(saved)
        info['videos'] += 1
        info['cameras'].add(video['camera'])
        info['missed'] += missed
        print(f"  [{number}/{len(videos)}] {video['video'].name} -> {split}: "
              f"{sum(saved.values())} cuadros, {missed} sin caja", flush=True)

    names = ', '.join(repr(n) for n in EXPECTED_NAMES)
    (out_dir / 'data.yaml').write_text(
        "# Generado por training/prepare_dataset.py a partir de PSKUS:\n"
        "# Hand Washing Video Dataset Annotated According to the WHO's Handwashing Guidelines,\n"
        "# https://zenodo.org/records/4537209 (Lulla et al., 2021). Licencia CC BY-SA 4.0.\n"
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: train/images\nval: val/images\ntest: test/images\n"
        f"nc: {len(EXPECTED_NAMES)}\nnames: [{names}]\n", encoding='utf-8')
    if summary['train']['images']:
        review_sheets(out_dir)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('source', help="Carpeta con los zips de PSKUS descomprimidos (DataSet<N>/...)")
    parser.add_argument('output', help="Carpeta nueva donde se escribe el dataset preparado")
    parser.add_argument('--camara-prueba', metavar='CAMARA',
                        help="Usa como prueba una cámara completa (por ejemplo camera104) que el modelo "
                             "no verá, para medir el desempeño con un lavamanos nuevo")
    parser.add_argument('--cada', type=float, default=0.5,
                        help="Segundos entre cuadros extraídos de cada video (por defecto 0.5)")
    parser.add_argument('--margen', type=float, default=0.5,
                        help="Segundos sin cambio de paso antes y después de cada cuadro (por defecto 0.5)")
    parser.add_argument('--pesos-cajas',
                        help="Modelo YOLO que pone las cajas de las manos (por defecto se usa MediaPipe Hands)")
    parser.add_argument('--conf-cajas', type=float, default=0.3,
                        help="Confianza mínima de la detección de manos (por defecto 0.3)")
    parser.add_argument('--color', action='store_true', help="No convertir a escala de grises")
    parser.add_argument('--val', type=float, default=0.1, help="Fracción para validación")
    parser.add_argument('--test', type=float, default=0.1, help="Fracción para prueba")
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    try:
        summary = prepare(args.source, args.output, weights=args.pesos_cajas, box_conf=args.conf_cajas,
                          grayscale=not args.color, every=args.cada, margin=args.margen,
                          val_fraction=args.val, test_fraction=args.test, seed=args.seed,
                          test_camera=args.camara_prueba)
    except (ValueError, FileExistsError) as error:
        sys.exit(str(error))

    print()
    for split, info in summary.items():
        per_class = ', '.join(f"{EXPECTED_NAMES[c]}: {info['per_class'][c]}" for c in range(len(EXPECTED_NAMES)))
        print(f"[{split}] {info['images']} imágenes de {info['videos']} videos "
              f"({', '.join(sorted(info['cameras'])) or '-'}); {info['missed']} cuadros sin caja | {per_class}")
    print(f"\nModo: {'color (use GRAYSCALE=0 en la app)' if args.color else 'escala de grises (GRAYSCALE=1)'}")
    print(f"Revise las cajas en {Path(args.output) / 'revision'} antes de entrenar.")
    print(f"Dataset listo: {Path(args.output) / 'data.yaml'}")


if __name__ == '__main__':
    main()
