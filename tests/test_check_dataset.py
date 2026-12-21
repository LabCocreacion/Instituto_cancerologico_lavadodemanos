"""Pruebas de training/check_dataset.py con un dataset mínimo en formato YOLOv8."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'training'))

from check_dataset import EXPECTED_NAMES, analyze, original_name, source_group  # noqa: E402


def test_original_name_quita_carpeta_y_extension():
    assert original_name('train/images/camera104_2020-06-27_08-34-53_f000120.jpg') ==         'camera104_2020-06-27_08-34-53_f000120'


def test_source_group_agrupa_los_cuadros_de_un_mismo_video():
    a = 'camera104_2020-06-27_08-34-53_f000120.jpg'
    assert source_group(a) == source_group('camera104_2020-06-27_08-34-53_f000450.jpg')
    assert source_group(a) != source_group('camera104_2020-06-27_09-11-56_f000120.jpg')


def make_dataset(root, names, color=False, leak=True):
    splits = {'train': ['video1', 'video2'], 'valid': ['video1' if leak else 'video3']}
    for split, videos in splits.items():
        (root / split / 'images').mkdir(parents=True)
        (root / split / 'labels').mkdir(parents=True)
        for v, video in enumerate(videos):
            name = f"{video}_f00000{v}"
            image = np.zeros((32, 32, 3), np.uint8)
            if color:
                image[..., 2] = 200
            cv2.imwrite(str(root / split / 'images' / f"{name}.jpg"), image)
            (root / split / 'labels' / f"{name}.txt").write_text(f"{v} 0.5 0.5 0.2 0.2\n")
    names_text = ', '.join(f"'{n}'" for n in names)
    (root / 'data.yaml').write_text(
        f"train: ../train/images\nval: ../valid/images\nnc: {len(names)}\nnames: [{names_text}]\n")
    return root / 'data.yaml'


def test_analyze_reporta_clases_grises_y_fuga_entre_particiones(tmp_path):
    report = analyze(make_dataset(tmp_path, EXPECTED_NAMES))
    assert report['names_ok']
    assert report['splits']['train']['images'] == 2
    assert report['splits']['train']['grayscale_ratio'] == pytest.approx(1.0)
    assert report['overlap']['val'] == ['video1']


def test_analyze_detecta_clases_en_otro_orden_color_y_sin_fuga(tmp_path):
    names = list(reversed(EXPECTED_NAMES))
    report = analyze(make_dataset(tmp_path, names, color=True, leak=False))
    assert not report['names_ok']
    assert report['splits']['train']['grayscale_ratio'] == 0
    assert report['overlap']['val'] == []
