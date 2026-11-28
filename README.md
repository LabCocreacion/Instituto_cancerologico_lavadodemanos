# Detección de Lavado de Manos con YOLOv8

Aplicación web que verifica en tiempo real, desde la cámara del navegador, que una persona realice los **6 pasos del protocolo de lavado de manos**. Fue desarrollada para el **Instituto Nacional de Cancerología** como apoyo al control de acceso a la UCI y al cumplimiento de los protocolos sanitarios para el cuidado de los pacientes.

https://github.com/user-attachments/assets/9d6c0db9-fd37-438b-b22e-68a6f4005ff8

- 📄 Informe completo del proceso: [INC1.pdf](./INC1.pdf)
- 🧠 Detalles de la arquitectura YOLOv8: [documentación de Ultralytics](https://docs.ultralytics.com/models/yolov8/)

---

## Contenido

- [Cómo funciona](#cómo-funciona)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Requisitos](#requisitos)
- [Instalación](#instalación)
- [Uso](#uso)
- [Configuración](#configuración)
- [Pruebas](#pruebas)
- [Ejecutable para Ubuntu](#ejecutable-para-ubuntu)
- [Modelo](#modelo)
- [Licencia](#licencia)
- [Referencias](#referencias)

---

## Cómo funciona

```
Navegador (React)  ──frame base64──▶  Flask + Socket.IO  ──▶  YOLOv8 (weights.pt)
       ▲                                                              │
       └──────────── paso detectado + confianza + cajas ◀─────────────┘
```

1. La interfaz web (`templates/index.html` + `static/js/app.js`) captura la cámara y envía cuadros al servidor por **WebSocket** (evento `video_frame`).
2. El servidor (`app.py`) le pasa cada cuadro al detector (`detector.py`), que ejecuta el modelo.
3. Para evitar saltos entre predicciones, se suaviza el resultado con el historial de las últimas 5 detecciones y se descartan las que tengan confianza menor a 0.6. Cada navegador conectado tiene su propio historial.
4. El servidor responde (evento `prediction_result`) con el paso detectado, la confianza, la imagen anotada y las cajas delimitadoras; la interfaz va marcando el progreso de los 6 pasos.

## Estructura del proyecto

```
.
├── app.py               # Servidor Flask + Socket.IO (recibe cuadros y responde el paso)
├── detector.py          # Modelo: carga, detección, dibujo de cajas y suavizado
├── config.py            # Parámetros (modificables con variables de entorno)
├── weights.pt           # Pesos del modelo YOLOv8 entrenado
├── requirements.txt     # Dependencias de Python
├── requirements-dev.txt # Dependencias para desarrollo (pytest)
├── scripts/
│   └── demo_webcam.py   # Demo local con la webcam (OpenCV), sin interfaz web
├── tests/
│   └── test_detector.py # Pruebas automáticas (no requieren cámara)
├── packaging/linux/     # Generación del ejecutable para Ubuntu (ver "Ejecutable para Ubuntu")
├── templates/
│   └── index.html       # Página principal
├── static/
│   ├── js/app.js        # Interfaz en React (captura de cámara y progreso)
│   └── images/          # Ilustraciones de los pasos 1 a 6
├── imagenes/            # Gráficas de entrenamiento usadas en este README
└── INC1.pdf             # Informe técnico del proyecto
```

## Requisitos

- Python 3.10 o superior
- Cámara web
- Navegador moderno (Chrome, Edge o Firefox) con permiso de acceso a la cámara
- *(Opcional)* GPU NVIDIA con CUDA: se usa automáticamente si está disponible; si no, la inferencia corre en CPU

## Instalación

```bash
# 1. Clonar el repositorio
git clone https://github.com/LabCocreacion/Instituto_cancerologico_lavadodemanos.git
cd Instituto_cancerologico_lavadodemanos

# 2. Crear y activar un entorno virtual
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt
```

> El entorno virtual no se versiona (está en `.gitignore`); cada persona debe crear el suyo.

## Uso

### Aplicación web

```bash
python app.py
```

Abrir [http://localhost:5000](http://localhost:5000) en el navegador y permitir el acceso a la cámara. El servidor escucha en `0.0.0.0:5000`, así que también es accesible desde otros equipos de la misma red (`http://<ip-del-equipo>:5000`).

> Los navegadores solo permiten usar la cámara en `localhost` o bajo HTTPS. Para acceder desde otro equipo de la red se necesita servir la aplicación con HTTPS.

### Demo local con la webcam (sin interfaz web)

```bash
python scripts/demo_webcam.py
```

Abre una ventana de OpenCV con las detecciones sobre la imagen de la cámara. Opciones:

```bash
python scripts/demo_webcam.py --listar      # muestra los índices de las cámaras conectadas
python scripts/demo_webcam.py --camara 1    # usa otra cámara (por ejemplo, una USB externa)
python scripts/demo_webcam.py --video ruta.mp4 --salida anotado.mp4   # procesa un video y guarda el resultado
python scripts/demo_webcam.py --diagnostico # mide aciertos y confusiones entre pasos
```

**Modo diagnóstico.** Muestra una barra con la confianza de cada paso en cada cuadro (la línea roja es el umbral `CONFIDENCE_THRESHOLD`). Mientras hace un paso frente a la cámara, presione su número (`1`–`6`), o `0` si no está haciendo ningún paso; `p` pausa el registro, por ejemplo al cambiar de paso. Al salir con `q` se imprime una matriz de confusión (filas: paso real; columnas: porcentaje de cuadros predichos como cada paso) y el detalle por cuadro se guarda en `diagnostico/diagnostico_<fecha>.csv` (carpeta excluida del repositorio).

En Windows, las cámaras virtuales (NVIDIA Broadcast, OBS) también tienen índice y pueden verse como una imagen con líneas. Si una cámara aparece pero "no entrega imagen", otra aplicación la está usando (navegador, Teams, Zoom, Logi Tune...): ciérrela e intente de nuevo.

Teclas: `c` cambia a la siguiente cámara conectada, `g` alterna entre enviar al modelo la imagen en grises (como en el entrenamiento) o a color, y `q` sale.

## Configuración

Los parámetros están en `config.py`. Todos, salvo `CLASS_NAMES`, se pueden cambiar con una variable de entorno del mismo nombre, sin editar el código:

| Variable                 | Valor por defecto | Descripción                                               |
|--------------------------|-------------------|-----------------------------------------------------------|
| `WEIGHTS_PATH`           | `weights.pt`      | Ruta a los pesos del modelo                               |
| `INPUT_SIZE`             | `640`             | Tamaño (estirado) de la imagen que recibe el modelo       |
| `GRAYSCALE`              | `1`               | `1` envía los cuadros al modelo en escala de grises, como las imágenes con que se entrenó; `0` los envía a color (solo para comparar) |
| `CONFIDENCE_THRESHOLD`   | `0.6`             | Confianza mínima para aceptar una detección               |
| `DETECTION_HISTORY_SIZE` | `5`               | Número de cuadros usados para suavizar la predicción      |
| `HOST`                   | `0.0.0.0`         | Dirección en la que escucha el servidor                   |
| `PORT`                   | `5000`            | Puerto del servidor                                       |
| `FLASK_DEBUG`            | `0`               | `1` activa el modo debug de Flask                         |
| `CLASS_NAMES`            | `Paso 1` … `Paso 6` | Nombres de las clases que se muestran en la interfaz (solo en `config.py`) |

Ejemplo (PowerShell):

```powershell
$env:CONFIDENCE_THRESHOLD = "0.7"; $env:PORT = "8000"; python app.py
```

El modo debug de Flask está desactivado por defecto, porque expone el depurador de Werkzeug a cualquiera que tenga acceso al servidor. Actívalo solo durante el desarrollo, con `$env:FLASK_DEBUG = "1"`.

## Pruebas

Las pruebas cubren la detección (ajuste de las cajas al tamaño del cuadro) y el suavizado del paso detectado. Usan un modelo simulado, así que no requieren cámara y tardan menos de un segundo.

```bash
pip install -r requirements-dev.txt
pytest
```

## Ejecutable para Ubuntu

Se puede generar un paquete autónomo para usar la aplicación en un equipo con Ubuntu 22.04 o 24.04 (por ejemplo, la NVIDIA Jetson Orin Nano del prototipo, con JetPack 6). El paquete se abre con doble clic y no necesita Python ni internet en el equipo donde se instala.

El ejecutable **se genera en el mismo tipo de equipo donde se va a usar**: misma versión de Ubuntu y misma arquitectura (ARM64 para la Jetson, x86_64 para un PC). Lo más simple es generarlo directamente en el dispositivo.

### 1. Preparar el equipo (una sola vez)

Se necesita internet durante la generación. En una terminal:

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-dev binutils
git clone https://github.com/LabCocreacion/Instituto_cancerologico_lavadodemanos.git
cd Instituto_cancerologico_lavadodemanos
```

### 2. Generar el ejecutable

Elija **una** de las dos opciones.

**Opción A: ejecutable para CPU.** Funciona en cualquier equipo con Ubuntu.

```bash
bash packaging/linux/build.sh
```

**Opción B: ejecutable que usa la GPU de una Jetson.** Más rápido, pero solo funciona en Jetson con la misma versión de JetPack.

1. Cree el entorno de compilación:
   ```bash
   python3 -m venv .venv-build
   ```
2. Identifique la versión de JetPack del equipo:

   ```bash
   cat /etc/nv_tegra_release      # "R36" = JetPack 6, "R35" = JetPack 5
   lsb_release -d; python3 --version
   ```

   | `nv_tegra_release` | JetPack | Ubuntu / Python oficiales | CUDA |
   |--------------------|---------|---------------------------|------|
   | R36.x              | 6.x     | 22.04 / Python 3.10       | 12.x |
   | R35.x              | 5.x     | 20.04 / Python 3.8        | 11.4 |

   El prototipo del proyecto (Jetson Orin Nano) tiene **R36.4.7, es decir JetPack 6 con CUDA 12.6, Ubuntu 22.04.5 y Python 3.10.12**. Los pasos 3 a 6 son los comandos para **JetPack 6**. Para otra versión de JetPack, use los paquetes que indican la [guía de Ultralytics para Jetson](https://docs.ultralytics.com/guides/nvidia-jetson/) o la [guía de NVIDIA](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html), con `.venv-build/bin/pip` en lugar de `pip`. Esos paquetes están compilados para el Python oficial del JetPack (3.10 en JetPack 6): si el equipo tiene otra versión de Python no se podrán instalar y habrá que usar la opción A.


3. Instale la librería cuSPARSELt de NVIDIA, que necesita el PyTorch para JetPack 6:
   ```bash
   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/arm64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update
   sudo apt-get install -y libcusparselt0 libcusparselt-dev
   ```
4. Instale PyTorch y torchvision compilados por NVIDIA para JetPack 6 (Python 3.10, CUDA 12.6), los mismos que recomienda la guía de Ultralytics. Luego fije numpy 1.x y una versión de OpenCV compatible, porque este PyTorch puede fallar con numpy 2:
   ```bash
   .venv-build/bin/pip install https://github.com/ultralytics/assets/releases/download/v0.0.0/torch-2.5.0a0+872d972e41.nv24.08-cp310-cp310-linux_aarch64.whl
   .venv-build/bin/pip install https://github.com/ultralytics/assets/releases/download/v0.0.0/torchvision-0.20.0a0+afc54f7-cp310-cp310-linux_aarch64.whl
   .venv-build/bin/pip install "numpy>=1.26,<2" "opencv-python>=4.9,<4.12"
   ```
5. Compruebe que PyTorch ve la GPU (debe imprimir `True`):
   ```bash
   .venv-build/bin/python -c "import torch; print(torch.cuda.is_available())"
   ```
6. Genere el ejecutable. El script detecta el PyTorch ya instalado y no lo reemplaza; al empezar debe mostrar *"Se usará el PyTorch ya instalado"* y *"PyTorch detecta la GPU"*:
   ```bash
   bash packaging/linux/build.sh
   ```

En ambos casos el script tarda varios minutos y, al final, muestra la ruta del paquete:

```
dist/LavadoManos-<arquitectura>-<cpu|gpu>.tar.gz
```

Por ejemplo, `dist/LavadoManos-aarch64-gpu.tar.gz`. El nombre indica si el ejecutable quedó usando la GPU o la CPU.

> La primera vez se descargan PyTorch y las demás dependencias (varios cientos de MB). Las siguientes veces se reutiliza el entorno `.venv-build`. Las carpetas `.venv-build/`, `build/` y `dist/` no se suben al repositorio.

### 3. Instalar y usar

En el equipo donde se generó, o en otro igual al que se le copie el `.tar.gz`:

1. Descomprima el paquete (clic derecho → *Extraer aquí*) o, en una terminal: `tar -xzf dist/LavadoManos-*.tar.gz -C ~`.
2. En la carpeta `LavadoManos`, clic derecho sobre `instalar.sh` → **Ejecutar como un programa**. Esto se hace una sola vez y no pide contraseña.
3. Doble clic en el ícono **Lavado de Manos** del escritorio, o búsquelo en el menú de aplicaciones. Se abre una terminal con los mensajes de la aplicación y, unos segundos después, el navegador en `http://localhost:5000`.
4. Permita el acceso a la cámara. Para cerrar la aplicación, cierre la terminal.

Si el ícono del escritorio no abre, haga clic derecho sobre él → **Permitir ejecutar**. Para desinstalar, ejecute `desinstalar.sh` de la misma forma. Estas instrucciones también vienen en el archivo `LEEME.txt` del paquete.

> En el ejecutable, el servidor solo escucha en el propio equipo (`HOST=127.0.0.1`). La terminal muestra el tiempo de inferencia de cada cuadro, lo que sirve para comparar el rendimiento de la versión CPU y la GPU.

## Modelo

El modelo es un detector con arquitectura **YOLOv8** de tamaño *nano* (~3.0 millones de parámetros), entrenado en **Roboflow** con PyTorch durante 300 épocas, a 640 px y sin pesos preentrenados. Los pesos están en `weights.pt` en la raíz del repositorio.

> **Nota sobre la arquitectura:** el informe `INC1.pdf` menciona YOLO V11, pero el modelo de `weights.pt` corresponde a YOLOv8. Tiene los bloques `C2f`/`SPPF` de YOLOv8 y no los `C3k2`/`C2PSA` propios de YOLO11, y fue guardado con ultralytics 8.2.0, versión anterior a YOLO11. Pasar a YOLO11 requiere volver a entrenar con el mismo conjunto de datos.

### Métricas

Valores del conjunto de validación, guardados en `weights.pt`:

| Métrica   | Valor  |
|-----------|--------|
| Precisión | 99.0 % |
| Recall    | 99.5 % |
| mAP50     | 99.3 % |
| mAP50-95  | 79.1 % |

![Métricas del modelo](imagenes/graficas_entrenamiento.png)

### Conjunto de datos

- **Imágenes originales:** 2,975
- **Imágenes tras aumentación:** 7,788
- **División:** 80 % entrenamiento · 10 % validación · 10 % prueba

**Preprocesamiento**

- Auto-orientación
- Redimensionamiento (estirado) a 640×640 px
- Conversión a escala de grises, para reducir la variación de color y enfocarse en la forma

**Aumentación** (3 salidas por ejemplo de entrenamiento)

- Rotación aleatoria entre −8° y +8°
- Exposición aleatoria entre −8 % y +8 %

### Entrenamiento

![Gráficas de la función de error](imagenes/graficas_funcion_error.png)

| Pérdida    | Inicio | Final      |
|------------|--------|------------|
| Box Loss   | ~2.2   | ~0.8       |
| Class Loss | ~3.0   | ~0.2       |
| DFL Loss   | ~1.8   | ~1.2 – 1.3 |

El mAP mejora rápidamente en las primeras épocas, supera el 90 % hacia la época 20 y sigue subiendo de forma gradual hasta llegar a 99.3 % al final del entrenamiento.

## Licencia

Este software fue desarrollado por Tomás Barón, Samuel Ramírez, Giovanni Moreno y Santiago Toledo-Cortés, de la Facultad de Ingeniería de la Universidad de La Sabana, y se otorga al Instituto Nacional de Cancerología un derecho de uso exclusivo. El software no puede ser redistribuido, modificado ni utilizado por terceros sin el consentimiento expreso de los desarrolladores. Cualquier otra entidad interesada en usar esta tecnología debe contactar a Santiago Toledo-Cortés (santiagotoco@unisabana.edu.co).

## Referencias

- [Roboflow](https://roboflow.com/)
- [Ultralytics](https://www.ultralytics.com/)
- [PyTorch](https://pytorch.org/)
- [Flask-SocketIO](https://flask-socketio.readthedocs.io/)
