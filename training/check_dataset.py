"""Revisa un dataset en formato YOLOv8 antes de entrenar.

Uso (desde la raíz del proyecto):
    python training/check_dataset.py datasets/pskus_prep/data.yaml

Comprueba:
  - que las clases sean step_1 ... step_6 en ese orden (la app depende del orden);
  - cuántas imágenes y cajas hay por partición y por clase;
  - si las imágenes están en escala de grises (define GRAYSCALE en la app);
  - si hay imágenes del mismo video en entrenamiento y en validación/prueba
    (eso infla las métricas, como pasó con el modelo heredado).
"""
import argparse
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

EXPECTED_NAMES = [f"step_{i}" for i in range(1, 7)]
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
SPLITS = ('train', 'val', 'test')


def load_yaml(path):
    """Lee el data.yaml con el lector de ultralytics (evita depender de pyyaml)."""
    try:
        from ultralytics.utils import YAML  # ultralytics >= 8.3
        return YAML.load(path)
    except ImportError:
        from ultralytics.utils import yaml_load  # versiones anteriores
        return yaml_load(path)


def original_name(image_path):
    """Nombre de la imagen sin carpeta ni extensión."""
    return Path(image_path).stem


def source_group(image_path):
    """Aproxima el video de origen quitando el número de cuadro final del nombre.

    'camera104_2020-06-27_08-34-53_f000120' -> 'camera104_2020-06-27_08-34-53' (nombres que
    escribe prepare_dataset.py). Es una heurística: solo sirve si los nombres identifican el video.
    """
    name = original_name(image_path)
    name = re.sub(r'[-_ ]*(frame|img|image|f)?[-_ ]*\d+$', '', name, flags=re.IGNORECASE)
    return name.lower() or original_name(image_path).lower()


def resolve_split_dir(data_yaml, data, split):
    """Carpeta de imágenes de una partición según data.yaml (acepta rutas relativas)."""
    entry = data.get(split) or (data.get('valid') if split == 'val' else None)
    if not entry:
        return None
    base = Path(data.get('path') or data_yaml.parent)
    if not base.is_absolute():
        base = data_yaml.parent / base
    candidates = [base / entry, data_yaml.parent / entry,
                  data_yaml.parent / Path(entry).relative_to('..') if str(entry).startswith('..') else None,
                  data_yaml.parent / ('valid' if split == 'val' else split) / 'images']
    for candidate in candidates:
        if candidate is not None and candidate.is_dir():
            return candidate.resolve()
    return None


def label_path(image_path):
    parts = list(image_path.parts)
    idx = len(parts) - 1 - parts[::-1].index('images')
    parts[idx] = 'labels'
    return Path(*parts).with_suffix('.txt')


def is_grayscale(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        return None
    b, g, r = cv2.split(image.astype(np.int16))
    return int(max(np.abs(b - g).max(), np.abs(g - r).max())) <= 8  # tolera artefactos JPEG


def analyze(data_yaml):
    data_yaml = Path(data_yaml).resolve()
    data = load_yaml(data_yaml)
    names = data.get('names')
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    report = {'names': names, 'names_ok': names == EXPECTED_NAMES, 'splits': {}}

    groups = {}
    for split in SPLITS:
        folder = resolve_split_dir(data_yaml, data, split)
        if folder is None:
            continue
        images = sorted(p for p in folder.rglob('*') if p.suffix.lower() in IMAGE_EXTENSIONS)
        boxes, images_per_class, missing = Counter(), Counter(), 0
        for image in images:
            label = label_path(image)
            if not label.exists():
                missing += 1
                continue
            classes = [int(line.split()[0]) for line in label.read_text().splitlines() if line.strip()]
            boxes.update(classes)
            images_per_class.update(set(classes))
        sample = random.Random(0).sample(images, min(30, len(images)))
        gray = [g for g in (is_grayscale(p) for p in sample) if g is not None]
        groups[split] = {source_group(p) for p in images}
        report['splits'][split] = {
            'folder': folder, 'images': len(images), 'missing_labels': missing,
            'boxes': boxes, 'images_per_class': images_per_class,
            'originals': len({original_name(p) for p in images}),
            'groups': len(groups[split]),
            'grayscale_ratio': (sum(gray) / len(gray)) if gray else None,
        }

    report['overlap'] = {}
    if 'train' in groups:
        for split in ('val', 'test'):
            if split in groups:
                report['overlap'][split] = sorted(groups['train'] & groups[split])
    return report


def print_report(report):
    names = report['names'] or []
    print(f"Clases: {names}")
    if report['names_ok']:
        print("  OK: coinciden con step_1 ... step_6 en orden (Paso 1 ... Paso 6 en la app).")
    else:
        print(f"  ATENCIÓN: se esperaban {EXPECTED_NAMES}. La app asigna los pasos por posición, "
              "así que un orden distinto mostraría pasos equivocados.")

    for split, info in report['splits'].items():
        print(f"\n[{split}] {info['folder']}")
        print(f"  Imágenes: {info['images']} (~{info['groups']} videos de origen)")
        if info['missing_labels']:
            print(f"  ATENCIÓN: {info['missing_labels']} imágenes sin archivo de etiquetas")
        per_class = ', '.join(
            f"{names[c] if c < len(names) else c}: {info['images_per_class'][c]}"
            for c in sorted(info['images_per_class']))
        print(f"  Imágenes por clase: {per_class}")
        ratio = info['grayscale_ratio']
        if ratio is not None:
            mode = 'escala de grises' if ratio > 0.9 else 'color' if ratio < 0.1 else 'mezcla de grises y color'
            print(f"  Imágenes en {mode} ({ratio:.0%} de una muestra en grises)")

    for split, shared in report['overlap'].items():
        if shared:
            print(f"\nATENCIÓN: {len(shared)} grupos de origen aparecen en train y en {split} "
                  f"(ej.: {', '.join(shared[:5])}). Si los nombres identifican videos, las métricas "
                  f"de {split} estarán infladas porque ve cuadros casi idénticos a los del entrenamiento.")
        else:
            print(f"\nOK: ningún grupo de origen se repite entre train y {split}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('data', help="Ruta al data.yaml del dataset exportado")
    args = parser.parse_args()
    if not Path(args.data).exists():
        sys.exit(f"No existe {args.data}. Prepare el dataset PSKUS con "
                 "training/prepare_dataset.py (ver README).")
    print_report(analyze(args.data))


if __name__ == '__main__':
    main()
