# LanzaroteTracker

Seguimiento e identificación de aviones en la cámara en directo del aeropuerto de
Lanzarote (ACE/GCRR).

Proyecto final de **Visión por Ordenador I** — 3.º Ingeniería Matemática e Inteligencia
Artificial, Universidad Pontificia Comillas (ICAI), curso 2026/27.

**Autores:** Javier Martínez Montelongo y Jaime Tuesta de Simón.

---

## Qué hace el sistema

El sistema trabaja sobre la cámara en directo de Flightradar24 del aeropuerto de
Lanzarote en YouTube, una cámara que gira y hace zoom para seguir a los aviones. Sobre
clips grabados de ese directo, el sistema:

1. detecta el avión y lo marca con un recuadro en cada fotograma;
2. lo sigue entre fotogramas pese al movimiento de la cámara;
3. clasifica si se ve de frente o de espaldas y, combinándolo con el sentido de uso de
   la pista, deduce si aterriza o despega;
4. identifica el vuelo cruzando el momento del clip con los datos ADS-B que se
   registraron mientras se grababa;
5. superpone una ficha con los datos **fijos** del avión: modelo, matrícula, origen y
   destino. Sin altura, sin velocidad y sin posición.

Antes de arrancar, el usuario se desbloquea mostrando a su webcam una secuencia de
**4 tarjetas**, cada una con una forma (círculo, triángulo, cuadrado, pentágono) y un
color (rojo, verde, azul, amarillo).

El sistema base trabaja sobre **clips grabados**, no en directo. La webcam sí funciona
en vivo en el bloque de seguridad, y es la cámara que se calibra.

---

## Diagrama de bloques

```mermaid
flowchart TD
    subgraph CAL["Calibración (Práctica 2)"]
        C1[Capturar fotos del tablero] --> C2[Calibrar: K, distorsión, RMS]
        C2 --> C3[Mapas de corrección]
    end

    subgraph SEC["Sistema de seguridad"]
        subgraph DEC["Decodificador de secuencias"]
            subgraph DET_PAT["Detector de patrones"]
                S1[Corrección de distorsión] --> S2[HSV + umbral por rango de tono]
                S2 --> S3[Apertura y cierre morfológicos]
                S3 --> S4[Contorno de mayor área]
                S4 --> S5[Forma: approxPolyDP + circularidad]
            end
            S5 --> S6[Validación temporal: N fotogramas iguales]
            S6 --> S7[Máquina de estados: Esperando, Leyendo k,<br/>Comprobación, Desbloqueado, Error, Bloqueo]
        end
    end

    subgraph ADSB["Datos de vuelo (en vivo, a la vez que la captura)"]
        A1[adsb.lol / adsb.fi<br/>aviones sobre la pista] --> A2[adsbdb<br/>modelo, matrícula, ruta]
        A2 --> A3[Fichas con marca de tiempo<br/>data/flights/]
    end

    subgraph PROP["Sistema propuesto"]
        P1[Captura: yt-dlp + VideoCapture<br/>clips + metadatos UTC] --> P2[Detección del avión<br/>backend classic]
        P2 --> P3[Tracker: detectar cada K<br/>+ flujo óptico LK / meanShift]
        P3 --> P4[Clasificación frente/espaldas<br/>backend bow: SIFT + K-means + SVM]
        P4 --> P5[Llegada o salida<br/>orientación x cabecera en uso]
        P5 --> P6[Identificación: ficha ADS-B<br/>cruzada por marca de tiempo]
        P6 --> P7[Salida de vídeo:<br/>recuadro + ficha + FPS incrustado]
    end

    C3 --> S1
    S7 -->|Desbloqueado| P1
    A3 --> P6
    P1 -.graba a la vez.-> A1

    subgraph EXT["Ampliaciones (NO base)"]
        E1[1. Filtro de Kalman]
        E2[2. Compensación de movimiento<br/>de cámara con homografía]
        E3[3. Funcionamiento en directo<br/>IMPLEMENTADA]
        E4[4. Seguridad con texturas]
    end

    style EXT stroke-dasharray: 5 5
```

---

## Instalación

Con Conda, que es como se trabaja en la asignatura:

```bash
conda env create -f environment.yml
conda activate lanzarote-tracker
pip install -e .
```

Con pip y un entorno virtual (necesita Python 3.9):

```bash
python -m venv .venv
.venv\Scripts\activate        # en Windows
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` instala el paquete en modo editable: los scripts importan
`lanzarote_tracker` sin trucos con `sys.path`.

Para comprobar que todo está en su sitio:

```bash
python scripts/check_environment.py
```

Imprime las versiones de Python, OpenCV y NumPy y qué trackers de OpenCV existen en esta
instalación.

### Credenciales

La fuente primaria (ADS-B) **no necesita credenciales**. Las de OpenSky, que es la
fuente secundaria, son OAuth2 (`client_id` y `client_secret`) y **nunca** van en el
código: se leen de variables de entorno.
Copia `.env.example` a `.env` y rellena los valores; `.env` está en `.gitignore`.

---

## Uso de los scripts

Todos los scripts aceptan `--help`.

| Script | Qué hace | Estado |
|---|---|---|
| `scripts/check_environment.py` | Versiones y trackers de OpenCV disponibles | Funciona |
| `scripts/stream_test.py` | Abre el directo de YouTube con yt-dlp y OpenCV | Funciona |
| `scripts/calibrate_camera.py --capturar` | Fotos del tablero con la webcam (ESPACIO) | Funciona |
| `scripts/generate_cards.py` | Genera las 16 tarjetas imprimibles | Funciona |
| `scripts/tune_hsv.py` | Trackbars para ajustar rangos HSV en vivo (H de 0 a 179) | Funciona |
| `scripts/track_flights.py` | Sigue los vuelos en vivo: fichas **y presencias** | Funciona |
| `scripts/prepare_share.py` | Prepara una carpeta ligera de clips para pasarlos | Funciona |
| `scripts/compare_detectors.py` | Figura de comparación entre backends de detección | Funciona |
| `scripts/calibrate_camera.py` | Fotos del tablero (`--capturar`) y calibración | Funciona |
| `scripts/main.py` | **Flujo completo**: desbloqueo, menú y aeropuerto | Funciona |
| `scripts/run_security.py` | Solo el desbloqueo con la webcam | Funciona |
| `scripts/record_clips.py` | Graba clips del directo con metadatos | Funciona |
| `scripts/build_dataset.py --extraer` | Extrae fotogramas de los clips | Funciona |
| `scripts/build_dataset.py` | Fotogramas (`--extraer`), recortes y división | Funciona |
| `scripts/label_orientation.py` | Etiqueta a mano la orientación, y el movimiento con `--movimiento` | Funciona |
| `scripts/label_orientation.py --movimiento` | Anota a mano si aterriza o despega | Funciona |
| `scripts/check_runway_table.py` | Contrasta la tabla orientación × pista | Funciona |
| `scripts/train_classifier.py` | Entrena y mide; con `--cruzada`, validación cruzada | Funciona |
| `scripts/train_classifier.py --cruzada` | Validación cruzada por clips sobre todo el dataset | Funciona |
| `scripts/run_tracker.py` | Detección + seguimiento + clasificación + ficha | Funciona |
| `scripts/run_live.py` | Lo mismo, pero en directo | **Ampliación** |

`scripts/run_live.py` es una **ampliación**, no alcance base: el sistema que se evalúa
trabaja sobre clips grabados.

### Probar el sistema completo

Una sola orden encadena las dos mitades: el desbloqueo con la webcam y, solo si se
consigue, un menú para elegir qué mirar.

```bash
python scripts/main.py
```

```
   Qué quieres ver?
     [1] Un clip grabado        de los que tienen avión
     [2] Un vídeo tuyo          que el sistema no ha visto nunca
     [3] El directo             AMPLIACIÓN, necesita internet
     [q] Salir
```

La opción **[1]** lista los clips que tienen avión de frente o de espaldas, del más
reciente al menos — no los 191, porque 25 no tienen avión y 63 lo tienen solo rodando de
perfil. La **[2]** abre el selector de archivos del sistema (o pide la ruta si no hay
escritorio) y acepta cualquier vídeo; avisa de lo que no va a funcionar antes de empezar.
Al terminar cada pase se vuelve al menú, así que se pueden enseñar varios casos seguidos
sin repetir el desbloqueo.

Para saltárselo y ir directo a algo:

```bash
python scripts/main.py data/clips/CLIP.mp4   # tarjetas y después ese vídeo
python scripts/main.py --live                # tarjetas y después el directo
python scripts/main.py --skip-unlock         # el menú, sin tarjetas
python scripts/main.py --security            # solo el desbloqueo
```

**Un vídeo de fuera funciona, con dos límites que el sistema te dice al elegirlo.** Sin
su JSON de metadatos no hay marca de tiempo UTC, y sin ella no se puede cruzar con ADS-B:
verás el avión pero no su ficha. Y las tres esquinas que se tapan para detectar son las
de los rótulos fijos de Flightradar24, así que en un vídeo de otra procedencia se tapará
lo que haya ahí.

La secuencia de tarjetas es **círculo rojo → triángulo verde → cuadrado azul → pentágono
amarillo**. Hay que apartar cada tarjeta antes de enseñar la siguiente, y la secuencia se
comprueba entera al final: si fallas, no te dice en cuál.

Si no se consigue el desbloqueo, el tracker **no se ejecuta**. Es la razón de ser del
bloque de seguridad.

Orden de trabajo habitual:

```bash
python scripts/calibrate_camera.py --capturar
python scripts/calibrate_camera.py
python scripts/generate_cards.py
python scripts/tune_hsv.py
python scripts/run_security.py
python scripts/record_clips.py --count 5 --seconds 60
python scripts/build_dataset.py --extraer
python scripts/build_dataset.py
python scripts/label_orientation.py
python scripts/train_classifier.py
python scripts/train_classifier.py --cruzada
python scripts/run_tracker.py data/clips/<clip>.mp4
```

Tests:

```bash
python -m pytest -q
```

---

## Estructura del repositorio

```
.
├── CLAUDE.md                  contexto del proyecto para sesiones de Claude Code
├── environment.yml            entorno Conda
├── requirements.txt           equivalente pip
├── pyproject.toml             instalación editable del paquete
├── .env.example               nombres de las variables de entorno, sin valores
├── src/lanzarote_tracker/
│   ├── config.py              TODOS los parámetros, en dataclasses por módulo
│   ├── common/                io, FPS, logging, modo depuración
│   ├── calibration/           tablero, calibración pinhole, corrección de distorsión
│   ├── security/              segmentación, forma, lector temporal, máquina de estados
│   ├── capture/               URL del stream, clips, fotogramas, splits
│   ├── detection/             interfaz + classic + coco
│   ├── tracking/              interfaz + flujo óptico LK + meanShift + gestor
│   ├── classification/        interfaz + bow + cnn + llegada/salida
│   ├── identification/        ADS-B, adsbdb, OpenSky, emparejamiento, ficha
│   ├── visualization/         cajas, ficha superpuesta, FPS incrustado
│   └── extensions/            ampliaciones: directo hecho, las otras tres son stubs
├── scripts/                   puntos de entrada ejecutables
├── notebooks/                 exploración y figuras del informe
├── calibration/images|results fotos del tablero y K, distorsión, RMS (se versiona)
├── assets/cards/              las 16 tarjetas imprimibles
├── assets/data/               base de aeropuertos (se versiona)
├── data/                      clips, fotogramas, anotaciones, splits (ignorado por git)
├── models/                    vocabularios BoW, SVM, pesos (ignorado por git)
├── results/                   salidas por módulo, incluida la secuencia de transformación
├── report/                    informe LaTeX, máximo 5 páginas
├── docs/                      propuesta, diagrama de bloques, notas de diseño
└── tests/                     pytest
```

---

## Estado de cada módulo

| Módulo | Qué incluye | Estado |
|---|---|---|
| `config` | Todos los parámetros en dataclasses | **Hecho** |
| `common` | io de imágenes y vídeo, FPS, logging, `DebugRecorder` | **Hecho** |
| `capture.stream_url` | URL del directo con yt-dlp | **Hecho** |
| `security.types` | Formas, colores, tarjeta, estados | **Hecho** |
| `calibration` | Tablero, calibración pinhole, corrección, guardado | **Hecho** |
| `security.segmentation` | HSV, morfología, contorno mayor | **Hecho** |
| `security.shape_classifier` | `approxPolyDP` + circularidad | **Hecho** |
| `security.card_reader` | Validación temporal de N fotogramas | **Hecho** |
| `security.sequence_fsm` | Máquina de estados del desbloqueo | **Hecho** |
| `capture.recorder` | Clips con metadatos UTC, disparo por ADS-B | **Hecho** |
| `capture.frames` | Fotogramas y división por clips | **Hecho** |
| `detection.classic` | Avión como agujero en el cielo | Línea base medida |
| `detection.coco` | Detector preentrenado (torchvision) | **Hecho**, por defecto |
| `tracking.optical_flow` | Lucas-Kanade sobre puntos Shi-Tomasi | **Hecho** |
| `tracking.mean_shift` | meanShift sobre histograma de tono | **Hecho** |
| `tracking.manager` | Detectar cada K + seguir | **Hecho** |
| `classification.annotations` | Etiquetas a mano, una por clip | **Hecho** |
| `classification.bow` | SIFT + K-means + SVM, tres clases | **Hecho**, línea base |
| `classification.metrics` | Acierto, equilibrada, agregación por clip | **Hecho** |
| `classification.cnn` | CNN propia | Opcional, pendiente |
| `classification.arrival_departure` | Llegada o salida por mayoría | **Hecho** |
| `identification` | ADS-B, adsbdb, OpenSky, emparejamiento, ficha | **Hecho** |
| `visualization` | Cajas, ficha, FPS incrustado | **Hecho** |
| `extensions.live` | Sistema completo en directo | **Hecho**, NO base |
| `extensions` (las otras tres) | Kalman, homografía, texturas | Stubs, NO base |

---

## Calibración de la webcam

Hecha el 20/11/2026 con 19 fotos de un tablero de **8×6 esquinas internas** (cuadrado de
25 mm), a 1280×720. Los valores están en
[`calibration/results/`](calibration/results/), en `.npz` y en `.json`.

| | |
|---|---|
| Resolución | 1280 × 720 |
| fx, fy | 886.90, 886.71 px |
| cx, cy | 599.77, 373.24 px |
| Distorsión (k1, k2, p1, p2, k3) | 0.0416, −0.1831, 0.0004, −0.0024, 0.1734 |
| RMS de reproyección | 1.1380 px |
| Fotos válidas | 19 de 19 |

La calibración vale **solo para 1280×720**: es la resolución a la que hay que trabajar en
el bloque de seguridad, y `Undistorter` rechaza cualquier otra con un aviso explícito.

Dos consideraciones para el informe:

- El RMS por imagen se normaliza por la **raíz** del número de esquinas, no por el número
  de esquinas como en el tutorial de OpenCV, de modo que su media cuadrática coincide
  exactamente con el RMS que devuelve `cv2.calibrateCamera` y las dos cifras son
  comparables.
- El error no está repartido: `calib_016` y `calib_005` acumulan el 95,6 % del error
  total. Apartándolas el RMS bajaría a 0.2482 px y el punto principal se iría a
  (606.8, 360.1), casi el centro geométrico. Se ha decidido conservar las 19 fotos.

---

## Resultado del clasificador de orientación

El número que vale es el de la **validación cruzada por clips** sobre los 165 clips
etiquetados, no el de la partición de test. Cada clip se mide exactamente una vez.

```bash
python scripts/train_classifier.py --cruzada     # 5 pliegues, unos 40 minutos
```

| Medida (165 clips) | Resultado | Referencia |
|---|---|---|
| Acierto por clip | **64,8 % ± 4,6** | 45,5 % |
| Exactitud equilibrada por clip | **62,9 % ± 6,4** | 50,0 % |
| Acierto por recorte | 64,6 % ± 3,9 | — |
| Equilibrada por recorte | 63,1 % ± 5,2 | — |
| Clips sin veredicto | 14,5 % | — |

Por clase: `front` 76,0 % (57 de 75), `back` 59,3 % (16 de 27), `unclear` 54,0 %
(34 de 63).

**La partición de test sola daba 76,9 % y 75,6 %, doce puntos de más.** No era un error:
con 26 clips de test y una desviación de 6,4 puntos entre pliegues, una partición
afortunada se desvía eso y más. Es justo para lo que sirve la validación cruzada, y los
números buenos son los de la tabla. La comparación que cuenta es la **equilibrada**,
porque las clases están desiguales y decir siempre «de frente» ya acierta el 45,5 %.

---

## Ampliación implementada: funcionamiento en directo

**No es alcance base.** El sistema que se evalúa trabaja sobre clips grabados. Esta
ampliación pasa el pipeline completo al directo, y vive entera en
[`src/lanzarote_tracker/extensions/live.py`](src/lanzarote_tracker/extensions/live.py):
usa las piezas del sistema base pero no modifica ninguna, y un test comprueba que ningún
módulo base la importa.

```bash
python scripts/run_live.py
python scripts/run_live.py --seconds 600 --save-video --no-window
```

Resuelve tres cosas que en diferido no existen:

| Problema | Cómo se resuelve |
|---|---|
| El detector no sigue el ritmo del directo, y el directo llega a ráfagas | Un hilo lee sin parar y guarda unos segundos; el bucle los sirve **cuando les toca**, con 6 s de retraso, usando el tiempo de stream de cada fotograma. YouTube manda ~300 fotogramas de golpe y luego hasta 4,6 s sin nada: enseñándolos según llegan se ve un tirón y un salto. Con retraso va seguido, como cualquier reproductor de vídeo. |
| No hay final del que agregar los votos | El directo se parte en **episodios**: empiezan cuando aparece un avión y acaban cuando deja de verse 45 fotogramas. Al cerrarse se reinician los votos. Un episodio es el equivalente en vivo de un clip, así que la regla de decisión es la misma que se mide en el informe. |
| Qué vuelo es el que se ve | Aquí **no hace falta cruzar horas**: ADS-B dice qué aviones operan *ahora*. Se elige la ficha compatible con lo que ha visto la cámara y, si ninguna lo es, **no se muestra ficha** en vez de enseñar una que la contradiga. |

No hace falta lanzar `scripts/track_flights.py` aparte: el directo lleva su propio hilo de
seguimiento ADS-B y guarda las fichas igual que aquel.

El vídeo anotado se escribe **contra el reloj**: cada fotograma se repite o se descarta
hasta cuadrar con el tiempo real, así que dura lo que duró la sesión. Medir el ritmo y
confiar en él no funciona — no es constante, y una pasada empezó a 5,9 FPS y acabó a 3,3.

El directo se pide a **720p** (los clips se siguen grabando a 1080p): decodificar 1080p a
60 fps se comía el 57 % de un núcleo y hacía que *todas* las etapas fueran tres veces más
lentas. Con eso, la cola de ráfaga y el bucle esperando un aviso en vez de sondear, se
pasó de 421 a **1.246 fotogramas procesados** en 150 s, y de 10 a **126 votos** por
decisión.

**Limitación conocida.** La reconexión salta cuando `cv2.VideoCapture.read()` devuelve
fallo, que es lo que hace FFMPEG cuando el directo se corta. Si en vez de fallar se
quedara colgado, el lector avisaría de que lleva segundos sin recibir nada pero no podría
forzar la reapertura desde el hilo principal.

---

## Notas

**Deep learning: aprobado, pero secundario.** El profesor aprobó el uso de *deep
learning* el 20/11/2026, con la condición de que **esto sigue siendo un proyecto de
visión por ordenador tradicional**. En clasificación el backend por defecto sigue
siendo `bow`, que se apoya en técnicas de las prácticas. En **detección sí cambió**: el
28/11/2026 `coco` pasó a ser el de serie con la medida delante (15 aciertos de 16 frente
a 5, y sin inventarse cajas), y `classic` se conserva como línea base medida para el
informe. Como consecuencia, **el extra de deep learning ya hace falta para ejecutar el
sistema**: con el entorno base pelado el detector avisa de cómo instalarlo y no arranca.

```bash
pip install -e ".[dl]"
```

**La identificación va en vivo, aunque el sistema trabaje sobre clips.** Los datos ADS-B
son efímeros: dicen qué aviones hay *ahora* sobre la pista. Por eso
`scripts/track_flights.py` tiene que ejecutarse **a la vez** que `scripts/record_clips.py`:
un clip grabado sin el seguimiento en marcha se queda sin ficha. Las fichas se guardan con
su marca de tiempo UNIX y después se cruzan con los clips.

**Dos fuentes para llegada o salida.** El sistema lo deduce **por visión**
(frente/espaldas + sentido de uso de la pista), que es lo que pide el enunciado y lo que
se evalúa. Los datos ADS-B lo dicen también, por el historial de alturas, pero esa vía no
se usa para rellenar la salida del clasificador: sirve como **etiqueta de referencia**
para entrenarlo y medirlo.

**Los clips no se publican.** Los clips grabados del directo y los fotogramas extraídos
quedan fuera del repositorio: `data/` está en `.gitignore` salvo su `README.md`. La
estructura esperada está documentada en [`data/README.md`](data/README.md).

**División del dataset.** Siempre por **clips completos**, nunca por fotogramas: dos
fotogramas consecutivos del mismo clip son casi idénticos, y repartirlos entre
particiones inflaría las métricas.

**Secuencia de transformación.** El informe exige una figura con todas las
transformaciones de la imagen. Cada pipeline acepta un `DebugRecorder`
(`common/debug.py`): al activar la depuración (`--debug` en los scripts) guarda sus
imágenes intermedias numeradas en `results/<módulo>/`, y además un mosaico.
