"""Entrena un nuevo detector YOLOv8 con el dataset de lavado de manos PSKUS.

Uso (desde la raíz del proyecto):
    python training/train.py                     # usa datasets/pskus_prep/data.yaml
    python training/train.py --epochs 150 --batch 8
    python training/train.py --data datasets/lavamanos_mezcla/data.yaml --lr0 0.002 \
        --model runs/detect/lavado_manos_pskus_completo/weights/best.pt   # afinar con el lavamanos real

El dataset debe prepararse antes con training/prepare_dataset.py (división por video o por cámara).

El resultado queda en runs/detect/<nombre>/weights/best.pt. No reemplaza weights.pt:
primero se compara con el modelo actual (ver README, "Reentrenar el modelo").

Diferencias con el entrenamiento del modelo heredado, que no generalizaba:
  - parte de pesos preentrenados (yolov8n.pt) en lugar de entrenar desde cero;
  - activa aumentaciones que el original desactivó: espejo horizontal, brillo, mosaico,
    escala y traslación, para que el modelo no dependa de la posición, el fondo ni la luz.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'training'))

from check_dataset import EXPECTED_NAMES, analyze, print_report  # noqa: E402

# Aumentaciones (nombres de ultralytics). El original usó fliplr=0, hsv_*=0 y mosaic=0.
AUGMENTATION = {
    'fliplr': 0.5,     # Espejo: los pasos de la OMS se hacen con ambas manos
    'flipud': 0.0,     # Las manos no aparecen boca abajo respecto a la cámara
    'degrees': 10.0,   # Rotación leve de la cámara
    'translate': 0.1,
    'scale': 0.5,      # Manos más cerca o más lejos de la cámara
    'hsv_h': 0.0,      # Sin efecto en imágenes en grises
    'hsv_s': 0.0,
    'hsv_v': 0.4,      # Iluminación distinta
    'mosaic': 1.0,     # Combina 4 imágenes: obliga a no depender del fondo
    'close_mosaic': 10,  # Últimas épocas sin mosaico, como las imágenes reales
}


def parse_args():
    parser = argparse.ArgumentParser(description="Entrena el detector de pasos de lavado de manos.")
    parser.add_argument('--data', default='datasets/pskus_prep/data.yaml',
                        help="data.yaml del dataset preparado con training/prepare_dataset.py")
    parser.add_argument('--model', default='yolov8n.pt',
                        help="Pesos iniciales (yolov8n.pt = preentrenado; yolov8n.yaml = desde cero)")
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=30,
                        help="Épocas sin mejora antes de detener el entrenamiento")
    parser.add_argument('--batch', type=int, default=16,
                        help="Imágenes por lote; bajar a 8 si la GPU se queda sin memoria")
    parser.add_argument('--imgsz', type=int, default=640, help="Debe coincidir con INPUT_SIZE de config.py")
    parser.add_argument('--device', default=None, help="0 = primera GPU, cpu = procesador (por defecto, automático)")
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lr0', type=float, default=None,
                        help="Tasa de aprendizaje inicial (con SGD). Para afinar un modelo ya entrenado: 0.002")
    parser.add_argument('--name', default='lavado_manos', help="Nombre de la carpeta en runs/detect/")
    parser.add_argument('--project', default=str(ROOT / 'runs' / 'detect'))
    return parser.parse_args()


def main():
    args = parse_args()
    data = Path(args.data)
    if not data.exists():
        sys.exit(f"No existe {data}. Descargue PSKUS en datasets/pskus/ y prepárelo con "
                 "training/prepare_dataset.py (ver README).")

    report = analyze(data)
    print_report(report)
    if not report['names_ok']:
        sys.exit(f"\nSe cancela el entrenamiento: las clases deben ser {EXPECTED_NAMES} en ese orden.")

    import torch
    from ultralytics import YOLO

    device = args.device
    if device is None:
        device = 0 if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print("\nATENCIÓN: se entrenará en CPU, lo que puede tardar muchas horas. "
              "Para usar la GPU NVIDIA, instale PyTorch con CUDA (ver README).")
    else:
        print(f"\nEntrenando en GPU: {torch.cuda.get_device_name(int(device))}")

    model = YOLO(args.model)
    model.train(
        data=str(data.resolve()), epochs=args.epochs, patience=args.patience,
        batch=args.batch, imgsz=args.imgsz, device=device, workers=args.workers,
        project=args.project, name=args.name, exist_ok=False, seed=0,
        # Con optimizer='auto' ultralytics ignora lr0; al darlo se usa SGD con ese valor.
        **({'optimizer': 'SGD', 'lr0': args.lr0} if args.lr0 else {}),
        **AUGMENTATION,
    )

    best = Path(model.trainer.best)
    print(f"\nMejores pesos: {best}")
    if 'test' in report['splits']:
        print("\nEvaluación en la partición de prueba (imágenes que el entrenamiento no usó):")
        YOLO(str(best)).val(data=str(data.resolve()), split='test', imgsz=args.imgsz, device=device,
                            project=str(best.parent.parent), name='prueba', exist_ok=True)
    print("\nSiguiente paso: compare con el modelo actual (weights.pt) usando el modo diagnóstico:")
    print(f'  $env:WEIGHTS_PATH = "{best}"; $env:STRETCH_INPUT = "0"; '
          'python scripts/demo_webcam.py --diagnostico')


if __name__ == '__main__':
    main()
