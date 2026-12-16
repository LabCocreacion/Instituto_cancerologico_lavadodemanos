"""Demo local del modelo con la webcam (sin interfaz web).

Uso (desde la raíz del proyecto):
    python scripts/demo_webcam.py               # cámara 0 (normalmente la integrada)
    python scripts/demo_webcam.py --camara 1    # otra cámara, por ejemplo una USB externa
    python scripts/demo_webcam.py --video ruta.mp4 [--salida anotado.mp4]
    python scripts/demo_webcam.py --diagnostico  # confianza por paso y matriz de confusión

Teclas:
    'c' cambia a la siguiente cámara conectada
    'g' alterna entre enviar el cuadro en grises o a color (para comparar)
    '1'-'6' / '0' / 'p' (solo en diagnóstico) paso real / ningún paso / pausar registro
    'q' sale
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path
from time import time

import cv2

# Permite importar los módulos de la raíz del proyecto al ejecutar este archivo directamente
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import detector  # noqa: E402
from diagnostico import DiagnosticLog, draw_panel  # noqa: E402

MAX_CAMERAS = 5  # Índices de cámara que se prueban al presionar 'c'
DEFAULT_CONF = 0.25  # Confianza mínima de las cajas dibujadas (la de ultralytics por defecto)
DIAGNOSTIC_CONF = 0.05  # En diagnóstico se piden cajas desde esta confianza
DIAGNOSTIC_DIR = Path(__file__).resolve().parent.parent / 'diagnostico'
WEAK_COLOR = (160, 160, 160)  # Gris: cajas bajo el umbral de la aplicación
FRAME_SAMPLE_SECONDS = 1.0  # En diagnóstico se guarda una imagen por segundo mientras se registra


def open_source(source, report=False):
    """Abre una cámara (índice entero) o un archivo de video. Devuelve None si no se puede leer.

    Con report=True explica por qué no se pudo usar la cámara.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        return None
    if cap.read()[0]:
        return cap
    cap.release()
    if report:
        # Windows abre la cámara pero no entrega imagen cuando otra aplicación la está usando
        print(f"La cámara {source} existe pero no entrega imagen: probablemente otra aplicación "
              "la está usando (navegador, Teams, Zoom, Logi Tune, NVIDIA Broadcast, OBS...). "
              "Ciérrela e intente de nuevo.")
    return None


def next_camera(current):
    """Busca la siguiente cámara que responda después de 'current', dando la vuelta."""
    for step in range(1, MAX_CAMERAS + 1):
        index = (current + step) % MAX_CAMERAS
        cap = open_source(index)
        if cap is not None:
            return index, cap
    return None, None


def process_video(source=0, output_path=None, diagnostic=False):
    """Muestra las detecciones sobre una cámara (índice) o un archivo de video.

    Si se indica output_path, guarda el video anotado en ese archivo.
    Con diagnostic=True muestra la confianza de cada paso y registra el paso real
    (teclas 1-6, 0) para resumir los aciertos y confusiones al salir.
    """
    device = detector.get_device()
    print(f"Using device: {device}")
    model = detector.load_model()

    cap = open_source(source, report=True)
    if cap is None:
        print(f"No se pudo abrir {'la cámara' if isinstance(source, int) else 'el video'} {source}.")
        return
    is_camera = isinstance(source, int)
    if is_camera:
        print(f"Usando la cámara {source}. Presione 'c' para cambiar de cámara.")

    writer = None
    grayscale = config.GRAYSCALE
    log = DiagnosticLog(config.CLASS_NAMES, config.CONFIDENCE_THRESHOLD) if diagnostic else None
    real_step, recording = None, False
    frames_dir, last_saved, saved = None, 0.0, 0
    if diagnostic:
        print("Modo diagnóstico: presione 1-6 según el paso que está haciendo, 0 si no hace "
              "ningún paso y 'p' para pausar el registro (por ejemplo, entre pasos).")
        # Muestras de imagen (una por segundo mientras se registra) para revisar encuadre y orientación
        frames_dir = DIAGNOSTIC_DIR / f"cuadros_{datetime.now():%Y%m%d_%H%M%S}"
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time()
        # En diagnóstico se piden también las cajas de baja confianza, para ver qué otros pasos considera
        boxes = detector.detect(model, frame, device=device, grayscale=grayscale,
                                verbose=not diagnostic, conf=DIAGNOSTIC_CONF if diagnostic else None)
        # Verde: cajas que la aplicación acepta (superan el umbral) y que cuentan en la tabla del
        # diagnóstico. Gris: cajas de baja confianza, que se ven pero la aplicación descarta.
        accepted = [b for b in boxes if b['confidence'] > config.CONFIDENCE_THRESHOLD]
        weak = [b for b in boxes if DEFAULT_CONF <= b['confidence'] <= config.CONFIDENCE_THRESHOLD]
        annotated_frame = detector.draw_boxes(frame, weak, color=WEAK_COLOR)
        annotated_frame = detector.draw_boxes(annotated_frame, accepted)
        inference_time = time() - start_time

        if diagnostic:
            scores = detector.confidence_per_class(boxes)
            if recording:
                log.record(real_step, scores, grayscale)
                if time() - last_saved >= FRAME_SAMPLE_SECONDS:
                    frames_dir.mkdir(parents=True, exist_ok=True)
                    step = 'ninguno' if real_step is None else f"paso{real_step + 1}"
                    cv2.imwrite(str(frames_dir / f"{step}_{saved:04d}.jpg"), frame)
                    last_saved, saved = time(), saved + 1
            # El contador en vivo es el mismo porcentaje que mostrará la tabla al salir
            draw_panel(annotated_frame, config.CLASS_NAMES, scores, config.CONFIDENCE_THRESHOLD,
                       real_step, recording, log.hits(real_step) if recording else None)

        fps_text = f"Inference time: {inference_time:.2f}s ({1 / inference_time:.2f} FPS)"
        cv2.putText(annotated_frame, fps_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        mode_text = "Entrada: grises" if grayscale else "Entrada: color"
        if is_camera:
            mode_text += f" | Camara {source}"
        cv2.putText(annotated_frame, mode_text, (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow('Hand Washing Detection', annotated_frame)
        if output_path:
            if writer is None:
                height, width = annotated_frame.shape[:2]
                fps = cap.get(cv2.CAP_PROP_FPS) or 30
                writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'),
                                         fps, (width, height))
                size = (width, height)
            # Al cambiar de cámara la resolución puede cambiar; el video conserva la inicial
            writer.write(cv2.resize(annotated_frame, size))

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('g'):
            grayscale = not grayscale
            print(f"Entrada al modelo: {'grises' if grayscale else 'color'}")
        if diagnostic and ord('0') <= key <= ord('6'):
            real_step = None if key == ord('0') else key - ord('1')
            recording = True
            print(f"Paso real: {log.label(real_step)}")
        if diagnostic and key == ord('p'):
            recording = False
            print("Registro en pausa")
        if key == ord('c') and is_camera:
            # La cámara actual se libera primero: en Windows una cámara no se puede abrir dos veces
            cap.release()
            index, new_cap = next_camera(source)
            if new_cap is None:
                print("No se encontró ninguna cámara disponible.")
                break
            source, cap = index, new_cap
            print(f"Usando la cámara {source}.")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    if diagnostic:
        print("\n" + log.summary())
        if log.rows:
            # Las cajas grises también son aciertos del modelo, aunque la aplicación los descarte
            print(f"\nIncluyendo las cajas grises (confianza desde {DEFAULT_CONF}):")
            print(log.summary(DEFAULT_CONF))
            print("\n" + log.web_summary())
        if log.rows:
            print(f"\nDetalle por cuadro guardado en {log.save_csv(DIAGNOSTIC_DIR)}")
        if saved:
            print(f"{saved} muestras de imagen guardadas en {frames_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Demo del detector de lavado de manos.")
    parser.add_argument('--camara', type=int, default=0,
                        help="Índice de la cámara (0 = la primera, 1 = la segunda, ...). Por defecto 0.")
    parser.add_argument('--video', help="Archivo de video a procesar en lugar de una cámara.")
    parser.add_argument('--salida', help="Archivo donde guardar el video anotado (.mp4).")
    parser.add_argument('--listar', action='store_true',
                        help="Muestra los índices de las cámaras disponibles y sale.")
    parser.add_argument('--diagnostico', action='store_true',
                        help="Muestra la confianza de cada paso y, al salir, una matriz de confusión "
                             "entre el paso real (teclas 1-6, 0) y el predicho.")
    return parser.parse_args()


def list_cameras():
    found = []
    for index in range(MAX_CAMERAS):
        cap = open_source(index, report=True)
        if cap is not None:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            found.append(index)
            print(f"Cámara {index}: {width}x{height}")
            cap.release()
    if not found:
        print("No se encontró ninguna cámara.")
    print("Las cámaras virtuales (NVIDIA Broadcast, OBS) también aparecen en la lista; "
          "si una cámara muestra una imagen sin sentido, pruebe con otro índice.")


if __name__ == "__main__":
    args = parse_args()
    if args.listar:
        list_cameras()
    else:
        process_video(args.video if args.video else args.camara, args.salida, args.diagnostico)
