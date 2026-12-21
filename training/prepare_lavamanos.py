"""Prepara las fotos y videos del lavamanos real para afinar (fine-tune) el modelo PSKUS.

Uso (desde la raíz del proyecto):
    python training/prepare_lavamanos.py "C:/Users/.../entrenamiento lavamanos"
    python training/train.py --data datasets/lavamanos_mezcla/data.yaml \
        --model runs/detect/lavado_manos_pskus_completo/weights/best.pt --epochs 40 --lr0 0.002 --name lavamanos_afinado

Nombres de archivo esperados en la carpeta de origen:
  - Step_<N>*.MOV / .mp4 : video con las manos haciendo solo el paso N (1 a 6).
  - Step_<N>*.HEIC / .jpg: foto del paso N.
  - cualquier otra foto (p. ej. lavamanos_*.HEIC): lavamanos sin manos. Entra sin cajas
    (fondo), para que el modelo no vea pasos en el lavamanos vacío.

Qué hace:
  1. De cada video toma un cuadro cada --cada segundos, sin el primer --recorte-inicio ni el
     último --recorte-final segundos (manos entrando o saliendo, cámara moviéndose).
     Cada video se divide en el tiempo: el primer 70 % va a entrenamiento, el siguiente 15 %
     a validación y el último 15 % a prueba, así la prueba son segundos que el modelo no vio.
  2. Pone la caja de las manos con MediaPipe (igual que prepare_dataset.py), reduce las
     imágenes a --ancho píxeles y las guarda en escala de grises.
  3. Crea datasets/lavamanos_mezcla: el entrenamiento del lavamanos repetido --repetir veces
     más --pskus imágenes de entrenamiento de PSKUS, para que el modelo aprenda el lavamanos
     sin olvidar lo que aprendió de PSKUS. Usa enlaces duros: no ocupa espacio extra.
"""
import argparse
import os
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'training'))

from check_dataset import EXPECTED_NAMES  # noqa: E402
from prepare_dataset import SPLITS, mediapipe_boxer, yolo_line  # noqa: E402

VIDEO_EXT = {'.mov', '.mp4', '.avi', '.mkv'}
PHOTO_EXT = {'.heic', '.heif', '.jpg', '.jpeg', '.png'}
STEP = re.compile(r'^step_(\d)', re.IGNORECASE)
SPLIT_AT = (0.70, 0.85)  # Fracción del video donde terminan entrenamiento y validación
BACKGROUND_EVAL = 5  # Fotos de fondo que van a validación y otras tantas a prueba


def step_of(path):
    """Paso (0-5) según el nombre 'Step_<N>...', o None si es una foto del lavamanos vacío."""
    match = STEP.match(Path(path).name)
    return int(match.group(1)) - 1 if match else None


def time_split(t, start, end):
    position = (t - start) / max(end - start, 1e-6)
    return 'train' if position < SPLIT_AT[0] else 'val' if position < SPLIT_AT[1] else 'test'


def read_photo(path):
    if path.suffix.lower() in {'.heic', '.heif'}:
        import pillow_heif
        from PIL import Image, ImageOps
        pillow_heif.register_heif_opener()
        image = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    return cv2.imread(str(path))


def shrink(frame, width):
    h, w = frame.shape[:2]
    return frame if w <= width else cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def video_frames(path, every, trim_start, trim_end):
    """(segundo, cuadro, partición) de un video, un cuadro cada `every` segundos."""
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    # El conteo de cuadros puede no ser exacto (videos de iPhone): se lee hasta que se acaben.
    frames, index, next_t = [], -1, trim_start
    while capture.grab():
        index += 1
        t = index / fps
        if t + 1e-9 < next_t:
            continue
        ok, frame = capture.retrieve()
        if ok:
            frames.append((t, frame))
        next_t += every
    capture.release()
    if not frames:
        return []
    end = min(frames[-1][0], (total or index + 1) / fps) - trim_end
    kept = [(t, f) for t, f in frames if t <= end]
    return [(t, f, time_split(t, trim_start, end)) for t, f in kept]


def save(out_dir, split, name, frame, class_id, boxer, grayscale):
    """Guarda la imagen y su etiqueta. Devuelve False si un paso no tiene manos detectadas."""
    height, width = frame.shape[:2]
    line = ''
    if class_id is not None:
        box = boxer(frame)
        line = yolo_line(class_id, box, width, height) if box else None
        if line is None:
            return False
    if grayscale:
        frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(out_dir / split / 'images' / f'{name}.jpg'), frame)
    (out_dir / split / 'labels' / f'{name}.txt').write_text(line + '\n' if line else '')
    return True


def review_sheet(out_dir, per_row=6, tile=(320, 180)):
    """Un mosaico por partición con las cajas dibujadas, para revisarlas a ojo."""
    review = out_dir / 'revision'
    review.mkdir(exist_ok=True)
    for split in SPLITS:
        images = sorted((out_dir / split / 'images').glob('*.jpg'))
        images = random.Random(0).sample(images, min(36, len(images)))
        tiles = []
        for path in sorted(images):
            image = cv2.imread(str(path))
            h, w = image.shape[:2]
            text = (out_dir / split / 'labels' / f'{path.stem}.txt').read_text().split()
            label = 'fondo'
            if text:
                c, cx, cy, bw, bh = map(float, text)
                cv2.rectangle(image, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)),
                              (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), (0, 255, 0), max(2, w // 300))
                label = f'Paso {int(c) + 1}'
            small = cv2.resize(image, tile)
            cv2.putText(small, f'{label} {path.stem[-18:]}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            tiles.append(small)
        while tiles and len(tiles) % per_row:
            tiles.append(np.zeros((tile[1], tile[0], 3), np.uint8))
        if tiles:
            rows = [np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)]
            cv2.imwrite(str(review / f'{split}.jpg'), np.vstack(rows))
    return review


def write_yaml(out_dir, comment):
    names = ', '.join(f"'{n}'" for n in EXPECTED_NAMES)
    (out_dir / 'data.yaml').write_text(
        f"# {comment}\npath: {out_dir.resolve().as_posix()}\ntrain: train/images\nval: val/images\n"
        f"test: test/images\nnc: {len(EXPECTED_NAMES)}\nnames: [{names}]\n")


def new_dir(path):
    if path.exists():
        shutil.rmtree(path)
    for split in SPLITS:
        for kind in ('images', 'labels'):
            (path / split / kind).mkdir(parents=True)


def prepare(source, out_dir, every=0.2, trim_start=0.5, trim_end=1.5, width=1280, grayscale=True,
            boxer=None, seed=0):
    source, out_dir = Path(source), Path(out_dir)
    new_dir(out_dir)
    boxer = boxer or mediapipe_boxer()
    counts, missed = Counter(), Counter()
    files = sorted(p for p in source.iterdir() if p.suffix.lower() in VIDEO_EXT | PHOTO_EXT)

    for path in (p for p in files if p.suffix.lower() in VIDEO_EXT):
        class_id = step_of(path)
        if class_id is None:
            print(f"  Se omite {path.name}: los videos deben llamarse Step_<N>...")
            continue
        for t, frame, split in video_frames(path, every, trim_start, trim_end):
            name = f'lav_{path.stem}_{path.suffix[1:].lower()}_t{int(t * 1000):06d}'
            if save(out_dir, split, name, shrink(frame, width), class_id, boxer, grayscale):
                counts[split, class_id] += 1
            else:
                missed[path.name] += 1

    photos = [p for p in files if p.suffix.lower() in PHOTO_EXT]
    backgrounds = [p for p in photos if step_of(p) is None]
    random.Random(seed).shuffle(backgrounds)
    background_split = {p: 'val' if i < BACKGROUND_EVAL else 'test' if i < 2 * BACKGROUND_EVAL else 'train'
                        for i, p in enumerate(backgrounds)}
    for path in photos:
        class_id = step_of(path)
        split = 'train' if class_id is not None else background_split[path]
        name = f'lav_foto_{re.sub(r"[^0-9A-Za-z]+", "_", path.stem).strip("_")}_{path.stem.count("_")}'
        if save(out_dir, split, name, shrink(read_photo(path), width), class_id, boxer, grayscale):
            counts[split, 'fondo' if class_id is None else class_id] += 1
        else:
            missed[path.name] += 1

    write_yaml(out_dir, f"Fotos y videos del lavamanos real ({source.name}), preparado con training/prepare_lavamanos.py")
    review_sheet(out_dir)
    return counts, missed


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def mix(sink_dir, pskus_dir, out_dir, repeat=5, pskus_train=4000, pskus_val=300, seed=0):
    """Dataset de afinado: lavamanos (repetido) + una muestra de PSKUS. Devuelve imágenes por partición."""
    sink_dir, pskus_dir, out_dir = Path(sink_dir), Path(pskus_dir), Path(out_dir)
    new_dir(out_dir)
    rng = random.Random(seed)
    totals = Counter()

    def add(image, split, name):
        label = image.parent.parent / 'labels' / f'{image.stem}.txt'
        link(image, out_dir / split / 'images' / f'{name}.jpg')
        link(label, out_dir / split / 'labels' / f'{name}.txt')
        totals[split] += 1

    for split in SPLITS:
        for image in sorted((sink_dir / split / 'images').glob('*.jpg')):
            for r in range(repeat if split == 'train' else 1):
                add(image, split, f'{image.stem}_r{r}' if split == 'train' else image.stem)
    for split, n in (('train', pskus_train), ('val', pskus_val)):
        images = sorted((pskus_dir / split / 'images').glob('*.jpg'))
        for image in rng.sample(images, min(n, len(images))):
            add(image, split, f'pskus_{image.stem}')
    write_yaml(out_dir, f"Afinado: {sink_dir.name} (entrenamiento x{repeat}) + muestra de {pskus_dir.name} (PSKUS, "
                        "https://zenodo.org/records/4537209, CC BY-SA 4.0). La prueba es solo del lavamanos.")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('source', help="Carpeta con las fotos y videos del lavamanos")
    parser.add_argument('--salida', default='datasets/lavamanos_prep')
    parser.add_argument('--mezcla', default='datasets/lavamanos_mezcla')
    parser.add_argument('--pskus-prep', default='datasets/pskus_prep', help="Dataset PSKUS ya preparado")
    parser.add_argument('--cada', type=float, default=0.2, help="Segundos entre cuadros de un video")
    parser.add_argument('--recorte-inicio', type=float, default=0.5)
    parser.add_argument('--recorte-final', type=float, default=1.5)
    parser.add_argument('--ancho', type=int, default=1280, help="Ancho máximo de las imágenes guardadas")
    parser.add_argument('--repetir', type=int, default=5, help="Veces que se repite el entrenamiento del lavamanos")
    parser.add_argument('--pskus', type=int, default=4000, help="Imágenes de entrenamiento de PSKUS en la mezcla")
    parser.add_argument('--color', action='store_true', help="No convertir a escala de grises")
    args = parser.parse_args()

    print(f"Preparando {args.source} -> {args.salida}")
    counts, missed = prepare(args.source, args.salida, every=args.cada, trim_start=args.recorte_inicio,
                             trim_end=args.recorte_final, width=args.ancho, grayscale=not args.color)
    for split in SPLITS:
        row = {(f'paso {k + 1}' if k != 'fondo' else k): v for (s, k), v in sorted(counts.items(), key=str) if s == split}
        print(f"  {split}: {sum(row.values())} imágenes {row}")
    if missed:
        print(f"  Sin manos detectadas (no se usan): {dict(missed)}")
    print(f"  Revise las cajas en {Path(args.salida) / 'revision'}")

    if Path(args.pskus_prep).exists():
        totals = mix(args.salida, args.pskus_prep, args.mezcla, repeat=args.repetir, pskus_train=args.pskus)
        print(f"Mezcla para afinar en {args.mezcla}: {dict(totals)}")
    else:
        print(f"No está {args.pskus_prep}: no se crea la mezcla con PSKUS.")


if __name__ == '__main__':
    main()
