import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'training'))

import prepare_lavamanos as pl  # noqa: E402


def write_video(path, seconds=5, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (64, 48))
    for _ in range(seconds * fps):
        writer.write(np.full((48, 64, 3), 128, np.uint8))
    writer.release()


def test_paso_segun_el_nombre():
    assert pl.step_of('Step_1.mp4') == 0
    assert pl.step_of('step_6____.HEIC') == 5
    assert pl.step_of('lavamanos_12.HEIC') is None


def test_division_en_el_tiempo():
    assert pl.time_split(0.0, 0, 10) == 'train'
    assert pl.time_split(7.5, 0, 10) == 'val'
    assert pl.time_split(9.9, 0, 10) == 'test'


def test_prepara_videos_fotos_y_fondos(tmp_path):
    source = tmp_path / 'origen'
    source.mkdir()
    write_video(source / 'Step_3.mp4')
    cv2.imwrite(str(source / 'Step_2_.jpg'), np.zeros((48, 64, 3), np.uint8))
    for i in range(12):
        cv2.imwrite(str(source / f'lavamanos_{i}.jpg'), np.zeros((48, 64, 3), np.uint8))

    out = tmp_path / 'prep'
    counts, missed = pl.prepare(source, out, every=0.5, trim_start=0.5, trim_end=1.0,
                                boxer=lambda frame: (10, 10, 40, 30))
    assert not missed
    assert counts['train', 2] and counts['val', 2] and counts['test', 2]
    assert counts['train', 1] == 1
    assert counts['val', 'fondo'] == counts['test', 'fondo'] == pl.BACKGROUND_EVAL
    assert counts['train', 'fondo'] == 12 - 2 * pl.BACKGROUND_EVAL
    # El video se recorta: ningún cuadro del último segundo
    times = [int(p.stem.rsplit('_t', 1)[1]) for p in out.glob('*/images/lav_Step_3_*.jpg')]
    assert max(times) <= 4000 and min(times) >= 500
    background = next((out / 'train' / 'labels').glob('lav_foto_lavamanos*.txt'))
    assert background.read_text() == ''
    step = next((out / 'train' / 'labels').glob('lav_foto_Step_2*.txt'))
    assert step.read_text().startswith('1 ')
    assert (out / 'revision' / 'train.jpg').exists()

    pskus = tmp_path / 'pskus'
    for split in pl.SPLITS:
        (pskus / split / 'images').mkdir(parents=True)
        (pskus / split / 'labels').mkdir(parents=True)
        for i in range(3):
            cv2.imwrite(str(pskus / split / 'images' / f'v{i}.jpg'), np.zeros((8, 8, 3), np.uint8))
            (pskus / split / 'labels' / f'v{i}.txt').write_text('0 0.5 0.5 0.2 0.2\n')
    totals = pl.mix(out, pskus, tmp_path / 'mezcla', repeat=3, pskus_train=2, pskus_val=1)
    sink_train = len(list((out / 'train' / 'images').glob('*.jpg')))
    assert totals['train'] == sink_train * 3 + 2
    assert totals['test'] == len(list((out / 'test' / 'images').glob('*.jpg')))
    assert 'test: test/images' in (tmp_path / 'mezcla' / 'data.yaml').read_text()
