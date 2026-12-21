"""Pruebas de training/prepare_dataset.py con un mini dataset en el formato de PSKUS."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'training'))

from check_dataset import analyze  # noqa: E402
from prepare_dataset import camera_of, consensus, hands_box, prepare, select_frames  # noqa: E402

FPS = 10


def fake_boxer(frame):
    """Caja fija en el centro, en lugar del modelo."""
    height, width = frame.shape[:2]
    return width // 4, height // 4, 3 * width // 4, 3 * height // 4


def write_video(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (64, 48))
    for i in range(frames):
        image = np.zeros((48, 64, 3), np.uint8)
        image[..., 2] = 200  # Rojo: permite comprobar la conversión a grises
        image[:, i % 64] = 255
        writer.write(image)
    writer.release()


def write_annotation(path, codes, washing=True):
    rows = ['frame_time,is_washing,movement_code']
    rows += [f"{i * 1000 / FPS:.3f},{int(washing and c != 0)},{c}" for i, c in enumerate(codes)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(rows) + '\n')


def make_pskus(root, cameras=('camera101', 'camera102', 'camera103'), videos_per_camera=4):
    """Cada video tiene los 6 pasos, 2 segundos cada uno, con dos anotadores que coinciden."""
    codes = [c for step in range(1, 7) for c in [step] * (2 * FPS)]
    dataset = root / 'DataSet1'
    (dataset / 'Videos').mkdir(parents=True)
    for camera in cameras:
        for v in range(videos_per_camera):
            name = f"2020-06-2{v}_10-00-00_{camera}"
            write_video(dataset / 'Videos' / f"{name}.mp4", len(codes))
            for annotator in (1, 2):
                write_annotation(dataset / 'Annotations' / f"Annotator{annotator}" / f"{name}.csv", codes)
    return root


def test_camera_of_lee_la_camara_del_nombre_del_video():
    assert camera_of('2020-06-27_08-34-53_camera104') == 'camera104'
    assert camera_of('video_sin_camara') == 'desconocida'


def test_consensus_exige_acuerdo_y_descarta_codigos_0_y_7():
    a = [(1, 1), (1, 2), (1, 7), (0, 0), (1, 6)]
    b = [(1, 1), (1, 3), (1, 7), (0, 0), (1, 6)]
    assert consensus([a, b]) == [0, None, None, None, 5]


def test_hands_box_rodea_las_manos_con_margen_y_ensancha_una_mano_de_perfil():
    x1, y1, x2, y2 = hands_box([(0.4, 0.4), (0.6, 0.6)], 100, 100)
    assert (x1, y1, x2, y2) == (37, 37, 63, 63)
    x1, y1, x2, y2 = hands_box([(0.5, 0.2), (0.5, 0.8)], 100, 100)  # franja vertical
    assert (x2 - x1) >= 0.6 * (y2 - y1) - 1
    assert hands_box([(0.0, 0.0), (1.0, 1.0)], 100, 100) == (0, 0, 100, 100)


def test_select_frames_evita_las_transiciones_entre_pasos():
    labels = [0] * 10 + [1] * 10
    frames = select_frames(labels, fps=10, every=0.1, margin=0.2)
    assert frames == [2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 17]


def test_prepare_reparte_videos_completos_sin_fuga(tmp_path):
    source = make_pskus(tmp_path / 'pskus')
    summary = prepare(source, tmp_path / 'prep', boxer=fake_boxer, val_fraction=0.2, test_fraction=0.2)
    assert all(summary[s]['images'] for s in ('train', 'val', 'test'))
    assert all(summary['train']['per_class'][c] for c in range(6))

    report = analyze(tmp_path / 'prep' / 'data.yaml')
    assert report['names_ok']
    assert report['overlap'] == {'val': [], 'test': []}
    assert report['splits']['train']['grayscale_ratio'] == pytest.approx(1.0)
    assert list((tmp_path / 'prep' / 'revision').glob('muestra_*.jpg'))
    assert 'CC BY-SA 4.0' in (tmp_path / 'prep' / 'data.yaml').read_text(encoding='utf-8')


def test_prepare_puede_dejar_una_camara_completa_para_prueba(tmp_path):
    source = make_pskus(tmp_path / 'pskus')
    summary = prepare(source, tmp_path / 'prep', boxer=fake_boxer, test_camera='camera103', grayscale=False)
    assert summary['test']['cameras'] == {'camera103'}
    assert 'camera103' not in summary['train']['cameras'] | summary['val']['cameras']
    assert analyze(tmp_path / 'prep' / 'data.yaml')['splits']['train']['grayscale_ratio'] == 0
    with pytest.raises(ValueError):
        prepare(source, tmp_path / 'otra', boxer=fake_boxer, test_camera='camera999')


def test_prepare_descarta_cuadros_sin_caja_y_no_sobrescribe(tmp_path):
    source = make_pskus(tmp_path / 'pskus', cameras=('camera101',), videos_per_camera=1)
    summary = prepare(source, tmp_path / 'prep', boxer=lambda frame: None, val_fraction=0, test_fraction=0)
    assert summary['train']['images'] == 0
    assert summary['train']['missed'] > 0
    with pytest.raises(FileExistsError):
        prepare(source, tmp_path / 'prep', boxer=fake_boxer)
    with pytest.raises(ValueError):
        prepare(tmp_path / 'vacio', tmp_path / 'otra', boxer=fake_boxer)
