# LanzaroteTracker

Seguimiento e identificación de aviones en la cámara en directo del aeropuerto de
Lanzarote (ACE/GCRR), con un bloque de seguridad por tarjetas delante.

Proyecto final de Visión por Ordenador I, 3.º Ingeniería Matemática e Inteligencia
Artificial, Universidad Pontificia Comillas (ICAI), curso 2026/27.

Autores: Javier Martínez Montelongo y Jaime Tuesta de Simón.

## Qué hace el sistema

Son dos bloques encadenados, y el segundo solo arranca si el primero te deja pasar.

**El bloque de seguridad** pide una contraseña visual: cuatro tarjetas enseñadas a la
webcam, cada una con una forma (círculo, triángulo, cuadrado, pentágono) y un color
(rojo, verde, azul, amarillo). La secuencia se comprueba entera al final, de modo que un
fallo no revela en qué tarjeta estaba.

**El sistema propuesto** trabaja sobre clips grabados de la cámara de Flightradar24 del
aeropuerto de Lanzarote, una cámara que gira y hace zoom siguiendo a los aviones. Sobre
cada clip:

1. detecta el avión y lo marca con un recuadro;
2. lo sigue entre fotogramas pese al movimiento de la cámara;
3. clasifica si se ve de frente, de espaldas o de perfil, y con el sentido de uso de la
   pista deduce si aterriza o despega;
4. identifica el vuelo cruzándolo con los datos ADS-B que se registraron mientras se
   grababa;
5. superpone una ficha con los datos fijos del avión: modelo, matrícula, origen y
   destino. Nunca altura, velocidad ni posición.

La salida de vídeo lleva los FPS incrustados en cada fotograma y se reproduce a la
velocidad real del clip.

La webcam es la cámara que se calibra y la que usa el bloque de seguridad. El aeropuerto
entra por vídeo grabado, salvo en la ampliación en directo.

## Diagrama de bloques

```mermaid
flowchart TD
    subgraph CAL["Calibración (Práctica 2), offline"]
        C1[Fotos del tablero] --> C2[K, coeficientes de distorsión, RMS]
        C2 --> C3[Mapas de corrección]
    end

    subgraph SEC["Sistema de seguridad"]
        subgraph DET_PAT["Detector de patrones"]
            S1[Corrección de distorsión] --> S2[HSV y umbral por rango de tono]
            S2 --> S3[Apertura y cierre morfológicos]
            S3 --> S4[Contorno de mayor área]
            S4 --> S5[Forma: approxPolyDP y circularidad]
        end
        subgraph DEC["Decodificador de secuencias"]
            S6[Validación temporal: N fotogramas iguales] --> S7[Máquina de estados:<br/>Esperando, Leyendo k, Comprobación,<br/>Desbloqueado, Error, Bloqueo]
        end
        S5 --> S6
    end

    subgraph ADSB["Datos de vuelo, en vivo mientras se graba"]
        A1[adsb.lol y adsb.fi<br/>aviones sobre la pista] --> A2[adsbdb<br/>modelo, matrícula, ruta]
        A2 --> A3[Fichas y presencias<br/>con marca de tiempo]
    end

    subgraph PROP["Sistema propuesto"]
        P1[Captura: yt-dlp y VideoCapture<br/>clips con metadatos UTC] --> P2[Detección<br/>coco por defecto, classic de base]
        P2 --> P3[Tracker: detectar cada K<br/>y flujo óptico LK o meanShift]
        P3 --> P4[Clasificación de orientación<br/>SIFT, K-means y SVM]
        P4 --> P5[Llegada o salida<br/>orientación y cabecera en uso]
        P5 --> P6[Identificación del vuelo]
        P6 --> P7[Salida de vídeo:<br/>recuadro, ficha y FPS incrustado]
    end

    subgraph EXT["Ampliación implementada"]
        E1[Funcionamiento en directo]
    end

    C3 --> S1
    S7 -->|Desbloqueado| P1
    A3 --> P6
    P1 -.se graba a la vez.-> A1
    P7 --> E1
```

Las otras tres ampliaciones que se plantearon (filtro de Kalman, compensación del
movimiento de cámara con homografía y seguridad con texturas) se quedaron como esqueletos
documentados en `src/lanzarote_tracker/extensions/`.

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
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

El detector por defecto necesita torch y torchvision, que van aparte porque son pesados:

```bash
pip install -e ".[dl]"
```

Con GPU NVIDIA conviene instalarlos desde el índice de PyTorch, porque la rueda de PyPI
viene sin CUDA. Para comprobar que todo está en su sitio:

```bash
python scripts/check_environment.py
```

Las credenciales de OpenSky, que es la fuente secundaria de datos de vuelo, se leen de
variables de entorno y nunca van en el código. Copia `.env.example` a `.env` y rellena
los valores. La fuente primaria (ADS-B) no pide credenciales.

## Cómo se ejecuta

Una sola orden encadena las dos mitades:

```bash
python scripts/main.py
```

Primero pide las cuatro tarjetas por la webcam. La secuencia es círculo rojo, triángulo
verde, cuadrado azul y pentágono amarillo, y hay que apartar cada una antes de enseñar la
siguiente. Si no se consigue el desbloqueo, el tracker no se ejecuta.

Después sale un menú:

```
   Qué quieres ver?
     [1] Un clip grabado        de los que tienen avión
     [2] Un vídeo tuyo          que el sistema no ha visto nunca
     [3] El directo             AMPLIACIÓN, necesita internet
     [q] Salir
```

La opción 1 lista los clips en los que se ve un avión de frente o de espaldas. No salen
los 191 grabados porque en 25 no hay avión y en 63 solo se le ve rodando de perfil. La
opción 2 abre el selector de archivos y acepta cualquier vídeo, avisando antes de los dos
límites que tiene: sin el JSON de metadatos no hay marca de tiempo y por tanto no hay
ficha de vuelo, y las tres esquinas que se tapan para detectar son las de los rótulos
fijos de Flightradar24. Al terminar cada pase se vuelve al menú.

Para ir directo a una parte:

```bash
python scripts/main.py data/clips/CLIP.mp4   # tarjetas y después ese vídeo
python scripts/main.py --live                # tarjetas y después el directo
python scripts/main.py --skip-unlock         # el menú, sin tarjetas
python scripts/main.py --security            # solo el desbloqueo
```

## Resultados

### Calibración de la webcam

19 fotos de un tablero de 8×6 esquinas internas con cuadrado de 25 mm, a 1280×720. Los
valores están en [`calibration/results/`](calibration/results/), en `.npz` y en `.json`.

| | |
|---|---|
| Resolución | 1280 × 720 |
| fx, fy | 886.90, 886.71 px |
| cx, cy | 599.77, 373.24 px |
| Distorsión (k1, k2, p1, p2, k3) | 0.0416, −0.1831, 0.0004, −0.0024, 0.1734 |
| RMS de reproyección | 1.1380 px |
| Fotos válidas | 19 de 19 |

La calibración vale solo para 1280×720, que es la resolución a la que trabaja el bloque
de seguridad; `Undistorter` rechaza cualquier otra con un aviso.

Dos detalles del cálculo. El RMS por imagen se normaliza por la raíz del número de
esquinas y no por el número de esquinas, como hace el tutorial de OpenCV, de modo que su
media cuadrática coincide con el RMS que devuelve `cv2.calibrateCamera` y las dos cifras
son comparables. Y el error no está repartido: dos fotos acumulan el 95,6 % del total, y
apartándolas el RMS bajaría a 0.2482 px con el punto principal casi en el centro
geométrico. Se conservaron las 19.

### Clasificador de orientación

El número que vale es el de la validación cruzada por clips completos sobre los 165 clips
etiquetados, donde cada clip se mide una sola vez:

```bash
python scripts/train_classifier.py --cruzada     # 5 pliegues, unos 40 minutos
```

| Medida sobre 165 clips | Resultado | Decir siempre «de frente» |
|---|---|---|
| Acierto por clip | 64,8 % ± 4,6 | 45,5 % |
| Exactitud equilibrada por clip | 62,9 % ± 6,4 | 50,0 % |
| Acierto por recorte | 64,6 % ± 3,9 | |
| Equilibrada por recorte | 63,1 % ± 5,2 | |
| Clips sin veredicto | 14,5 % | |

Por clase: de frente 76,0 % (57 de 75), de espaldas 59,3 % (16 de 27), de perfil 54,0 %
(34 de 63). La comparación que cuenta es la equilibrada, porque las clases están
desiguales.

Medir solo sobre la partición de test daba 76,9 % y 75,6 %, doce puntos por encima. Con
26 clips de test y una desviación de 6,4 puntos entre pliegues, una partición afortunada
se desvía eso y más, y por eso el número que se reporta es el de la validación cruzada.

### Detección

Comparados los dos backends sobre los mismos 16 fotogramas con
`python scripts/compare_detectors.py`, el detector preentrenado acierta en 15 y no se
inventa nada en el fotograma sin avión; el clásico acierta en unos 5, deja 5 cajas
parciales y pone 6 sobre el terminal, el mar o el horizonte. No es cuestión de ajustarlo
mejor: el clásico busca el avión como un agujero en la región de cielo, y en estos clips
la mayoría de los aviones están en tierra, donde no hay tal agujero. Se conservan los dos
y el clásico sigue siendo la línea base medida.

### Identificación del vuelo

Acierta en 6 de los 10 clips que se pudieron comprobar. La referencia salió del propio
directo, que lleva impreso qué vuelo está siguiendo la cámara en el rótulo de
Flightradar24, el mismo que el detector tapa para no confundirse.

Los fallos no son de la regla de selección sino de la ventana temporal: ADS-B apunta la
hora del despegue o del aterrizaje, pero el avión se ve rodando por la pista cinco o diez
minutos antes o después. En tres de los cuatro fallos el vuelo correcto ni siquiera
estaba registrado. Por eso `scripts/track_flights.py` apunta ahora, en cada sondeo, qué
aviones hay sobre el aeropuerto y a qué velocidad van, y el emparejador pregunta quién
estaba allí moviéndose mientras se grababa en vez de a quién le cuadra el evento. Eso
solo mejora los clips que se graben a partir de ahora.

### Velocidad

El sistema procesa unos 21 fotogramas por segundo sobre clips de 1080p a 60 fps. Como eso
es menos de lo que entrega el clip, `run_tracker.py` salta los fotogramas que no le da
tiempo a procesar y reproduce a la velocidad real; con `--no-realtime` los procesa todos
y se ve a cámara lenta. En el directo el reparto medido es de un 86 % de fotogramas
descartados y unos 10 procesados por segundo.

## Ampliación: funcionamiento en directo

No es alcance base. Pasa el pipeline completo al directo y vive entera en
[`src/lanzarote_tracker/extensions/live.py`](src/lanzarote_tracker/extensions/live.py),
que usa las piezas del sistema base sin modificar ninguna; hay un test que comprueba que
ningún módulo base la importa.

```bash
python scripts/run_live.py
python scripts/run_live.py --seconds 600 --save-video --no-window
```

Tiene tres problemas que en diferido no existen.

El primero es que YouTube no entrega el directo de forma continua, sino a ráfagas: unos
300 fotogramas de golpe y luego hasta 4,6 segundos sin nada. Enseñándolos según llegan se
ve un tirón de cámara lenta y después un salto. El lector guarda seis segundos y sirve
cada fotograma cuando le toca, usando el instante del stream al que pertenece, igual que
cualquier reproductor de vídeo por internet.

El segundo es que en directo no hay final del que agregar los votos de la clasificación.
El flujo se parte en episodios, que empiezan cuando aparece un avión y acaban cuando deja
de verse durante 45 fotogramas; al cerrarse se reinician los votos. Un episodio es el
equivalente en vivo de un clip, así que la regla de decisión es la misma que se mide.

El tercero es que la cámara se pasa buena parte del tiempo mirando aviones aparcados en
el muelle, que no están ni llegando ni saliendo. Para distinguirlos se mide el movimiento
relativo entre el avión y el fondo con flujo óptico de Lucas-Kanade, porque mirar si la
caja se mueve da la respuesta al revés: cuando la cámara persigue a un avión, el avión se
queda quieto en la imagen y lo que se mueve es el fondo.

El directo se pide a 720p mientras que los clips se graban a 1080p. Decodificar 1080p a
60 fps se comía el 57 % de un núcleo y hacía que todas las etapas fueran tres veces más
lentas. Con eso y con el colchón de reproducción se pasó de 421 a 1.246 fotogramas
procesados en 150 segundos, y de 10 a 126 votos por decisión de fase.

Queda una limitación conocida: la reconexión salta cuando `cv2.VideoCapture.read()`
devuelve fallo, que es lo que hace FFMPEG cuando el directo se corta. Si en lugar de
fallar se quedara colgado, el lector avisa de que lleva segundos sin recibir nada pero no
fuerza la reapertura.

## Lo que no está cerrado

La deducción de llegada o salida combina la orientación del avión con el sentido de uso
de la pista mediante una tabla que sigue siendo una hipótesis razonada sobre la geometría
de la cámara. El primer contraste, sobre los 7 clips con las dos anotaciones, da 5
aciertos: va en el sentido correcto, porque una tabla invertida daría 2 de 7, pero con un
solo clip de espaldas no concluye. Hacen falta 10 clips de cada orientación, y se anotan
con `python scripts/label_orientation.py --movimiento`.

De ahí salió además un matiz que no habíamos previsto: la tabla solo puede valer mientras
el avión recorre la pista. Un avión que rueda apunta hacia donde va la calle de rodaje, y
dos de los tres fallos son aviones rodando a 29 y 48 km/h.

Los rangos HSV de las tarjetas están medidos sobre la pantalla de un iPad. Sobre tarjetas
impresas habría que volver a medirlos con `python scripts/tune_hsv.py`, que los da
haciendo clic sobre la tarjeta.

## Estructura del repositorio

```
.
├── src/lanzarote_tracker/
│   ├── config.py              todos los parámetros, en dataclasses por módulo
│   ├── common/                io, FPS, logging, modo depuración
│   ├── calibration/           tablero, calibración pinhole, corrección de distorsión
│   ├── security/              segmentación, forma, lector temporal, máquina de estados
│   ├── capture/               URL del stream, clips, fotogramas, particiones
│   ├── detection/             interfaz, classic y coco
│   ├── tracking/              interfaz, flujo óptico LK, meanShift y gestor
│   ├── classification/        interfaz, bolsa de palabras, llegada o salida, métricas
│   ├── identification/        ADS-B, adsbdb, OpenSky, presencias, emparejamiento, ficha
│   ├── visualization/         cajas, ficha superpuesta, FPS incrustado
│   └── extensions/            el directo, y los esqueletos de las otras tres
├── scripts/                   puntos de entrada; main.py es el del sistema completo
├── tests/                     pytest, 649 pruebas
├── calibration/               fotos del tablero y resultados de la calibración
├── assets/cards/              las 16 tarjetas imprimibles
├── assets/data/               tabla de aeropuertos
├── data/                      clips, fotogramas y anotaciones (fuera de git)
├── models/                    vocabulario y SVM entrenados (fuera de git)
├── results/                   figuras y salidas de vídeo
└── report/                    informe
```

Los scripts aceptan `--help`. Los más usados, además de `main.py`:

| Script | Para qué |
|---|---|
| `calibrate_camera.py` | Fotos del tablero con `--capturar`, y calibración |
| `generate_cards.py` | Genera las 16 tarjetas imprimibles |
| `tune_hsv.py` | Mide rangos HSV haciendo clic sobre la tarjeta |
| `run_security.py` | Solo el bloque de seguridad |
| `record_clips.py` | Graba clips del directo, disparado por ADS-B |
| `track_flights.py` | Fichas y presencias de vuelo; va a la vez que el anterior |
| `build_dataset.py` | Fotogramas con `--extraer`, recortes y particiones |
| `label_orientation.py` | Etiqueta a mano; `--movimiento` anota si aterriza o despega |
| `train_classifier.py` | Entrena y mide; `--cruzada` hace la validación cruzada |
| `run_tracker.py` | El sistema sobre un clip |
| `run_live.py` | El sistema en directo (ampliación) |

Los tests se ejecutan con `python -m pytest -q` y no necesitan cámara, red ni GPU.

## Notas

**Deep learning.** El profesor aprobó su uso el 20 de noviembre de 2026 con la condición
de que esto siga siendo un proyecto de visión por ordenador tradicional. En clasificación
el backend por defecto es la bolsa de palabras con SIFT, K-means y SVM, que sale de la
Práctica 5. En detección el preentrenado pasó a ser el de serie el 28 de noviembre, con
la comparación medida delante, y el clásico se conserva como línea base.

**Asistente de IA.** El desarrollo se apoyó en Claude Code como asistente de
programación, para escribir y revisar código, montar los tests y preparar las mediciones.
Las decisiones de diseño, las ejecuciones contra el directo y la interpretación de los
resultados son de los autores. El fichero `CLAUDE.md` guarda el contexto del proyecto que
se le daba al asistente, y de paso documenta las decisiones y por qué se tomaron.

**Los datos de vuelo son efímeros.** ADS-B dice qué aviones hay ahora sobre la pista, y
eso no se puede recuperar después. Por eso `track_flights.py` tiene que ejecutarse a la
vez que `record_clips.py`: un clip grabado sin el seguimiento en marcha se queda sin
ficha para siempre.

**Llegada o salida se deduce por visión**, que es lo que pide el enunciado. Los datos
ADS-B lo dicen también, por el historial de alturas, pero esa vía se usa solo como
referencia para medir el clasificador, nunca para rellenar su salida.

**Los clips no se publican.** `data/` está fuera del repositorio salvo su `README.md`,
que documenta la estructura esperada. La división del dataset se hace siempre por clips
completos y nunca por fotogramas, porque dos fotogramas consecutivos del mismo clip son
casi idénticos y repartirlos entre particiones inflaría las métricas.

**Secuencia de transformación.** Cada pipeline acepta un `DebugRecorder`
(`common/debug.py`). Con `--debug` en los scripts guarda sus imágenes intermedias
numeradas en `results/<módulo>/`, y además un mosaico con todas.
