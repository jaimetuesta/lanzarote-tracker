# CLAUDE.md — contexto del proyecto LanzaroteTracker

Contexto para futuras sesiones de Claude Code en este repositorio. Léelo antes de
proponer cambios.

## Qué es esto

Proyecto final de **Visión por Ordenador I**, 3.º Ingeniería Matemática e IA, Comillas
ICAI, curso 2026/27. Autores: Javier Martínez Montelongo y Jaime Tuesta de Simón.

El sistema trabaja sobre la cámara en directo de Flightradar24 del aeropuerto de
Lanzarote (ACE/GCRR) en YouTube, una cámara que **gira y hace zoom**. Detecta y sigue al
avión, clasifica si se ve de frente o de espaldas, deduce si aterriza o despega
combinándolo con el sentido de uso de la pista, identifica el vuelo con OpenSky y
superpone una ficha con datos fijos. Antes, el usuario se desbloquea mostrando a su
webcam una secuencia de 4 tarjetas (forma + color).

El sistema base trabaja sobre **clips grabados**, no en directo. La webcam sí funciona
en vivo en el bloque de seguridad, y es la cámara que se calibra.

## Alcance base (lo único que se implementa primero)

1. Desbloqueo con secuencia de 4 tarjetas.
2. Grabación de clips del stream con marca de tiempo y extracción de fotogramas.
3. Detección del avión con recuadro en cada fotograma.
4. Seguimiento entre fotogramas pese al movimiento de la cámara.
5. Clasificación frente/espaldas → llegada o salida.
6. Identificación del vuelo con OpenSky.
7. Ficha con datos fijos superpuesta.

## Ampliaciones (`src/lanzarote_tracker/extensions/`) — NO base

El orden de prioridad era: Kalman, homografía, directo, texturas. **Se alteró el
29/11/2026 a petición de Javier: la de DIRECTO se hizo primero y está terminada**, por
ser la que más cambia lo que el sistema puede enseñar. Kalman, homografía y texturas
siguen siendo stubs.

**Regla, que sigue en pie:** las ampliaciones usan el sistema base y **nunca al revés**.
`extensions/live.py` importa detección, seguimiento, clasificación e identificación tal
cual, y no modifica ninguno; `tests/test_imports.py` lo comprueba leyendo los imports de
todo el paquete con `ast`, así que si algún día se cuela el import al revés, salta un
test. Lo único de una ampliación que vive fuera de `extensions/` son sus **parámetros**,
en `config.LiveConfig`, porque la regla de no repartir valores mágicos manda igual.

### Funcionamiento en directo (hecho el 29/11/2026)

`python scripts/run_live.py`. Resuelve cosas que en diferido no existen, y **todas las
decisiones salen de haberlo ejecutado contra el directo y mirar el vídeo**, no de
suponer:

- **El directo se reproduce CON RETRASO, como cualquier reproductor de vídeo**
  (29/11/2026). Es lo que arregla que se viera a tirones. **YouTube entrega el directo a
  ráfagas**: sobre 60 s, el 99 % de las lecturas vuelven en menos de 5 ms y trece tardan
  más de 100 ms sumando **52 de los 60 segundos** — llegan unos 300 fotogramas de golpe
  y luego nada durante hasta 4,6 s. Enseñándolos según llegan se ve lo que es: un tirón
  de cámara lenta y después un salto.
  El lector guarda `live.display_delay_seconds` (6 s) y sirve cada fotograma **cuando le
  toca**, no cuando llega. Para saber cuándo le toca se usa `cv2.CAP_PROP_POS_MSEC`, que
  da el segundo del stream al que pertenece: por eso funciona aunque lleguen a ráfagas.
  Los sobrantes se descartan **sin descomprimir** (`grab()` en vez de `read()`), lo que
  además ahorra CPU del lector. Cuesta `(retraso + 1) × buffer_fps` fotogramas en
  memoria: con 6 s y 12 fps, unos **230 MB** a 720p.
  Dos cosas que hubo que aprender midiendo: el colchón se llena y **tira por la
  izquierda justo los fotogramas que tocaba servir**, así que hay que contar los
  desalojos y resincronizar el cabezal (sin eso, 16 fotogramas procesados en 120 s); y
  con 4 s de colchón una pasada se quedó seca, porque el peor hueco medido es de 4,6 s.
  Resultado: **1.022 fotogramas en 120 s**, colchón estable en 4 s y ningún salto.
- **El directo se pide a 720p, los clips se siguen grabando a 1080p.** Decodificar
  1080p60 cuesta 9,5 ms por fotograma y el hilo lector se comía el 57 % de un núcleo sin
  parar; con la CPU así, **todas** las etapas iban tres veces más lentas (125 ms por
  fotograma frente a 43 sobre un clip). A 720p el cómputo baja a 57 ms. `CaptureConfig.
  max_height` no se toca: es la resolución con la que están medidos el dataset y la
  comparación de detectores.
- **El bucle principal ESPERA un aviso, no sondea.** Sondeaba con `time.sleep(0.005)` y
  en Windows la resolución del temporizador hace que eso duerma ~15 ms: se iba 210 ms por
  fotograma esperando, más que todo el trabajo junto, y era **peor cuanto más rápido**
  fuera el pipeline, porque llegaba antes a sondear.
- **El detector NO es el cuello de botella**, por si alguien lo mide y se asusta: en
  caliente son 114 ms por llamada y entra cada 15 fotogramas, o sea 8 ms por fotograma.
  Si te sale 1.270 ms es que has promediado la primera llamada, que carga cuDNN.
- **El directo se parte en EPISODIOS.** Sobre un clip, `PhaseDecider` acumula los votos de
  principio a fin porque el clip entero es un avión. En directo no hay final: los votos de
  una salida se sumarían a los de la llegada siguiente. Un episodio empieza cuando aparece
  un avión y acaba tras `live.episode_gap_frames` (45, segundo y medio) sin verlo; al
  cerrarse se reinician los votos y el seguidor. **La regla de decisión es la MISMA** que
  se mide en el informe: un episodio es el equivalente en vivo de un clip.
- **La ficha se elige mejor que en diferido, y nunca contradice a la vista.** En diferido
  hay que cruzar horas, y eso es ambiguo (3,5 vuelos de media en ±5 min, el 67 % con
  llegadas y salidas a la vez). En directo, `FlightBoard` tiene las fichas que ADS-B
  acaba de emitir. Si la cámara ve una llegada y en la pizarra solo hay salidas,
  **no se muestra ficha**: enseñarla sería dar por buena una identificación que sabemos
  incompatible. Una ficha cuya fase ADS-B desconoce sí vale, porque no contradice nada.

- **La cámara se pasa el día mirando aviones APARCADOS, y eso hay que filtrarlo.**
  Es lo que destapó la primera pasada real de 150 s: el sistema estuvo el **100 % del
  tiempo «viendo un avión»** y dictó «llegada» con 10 votos. Mirando el vídeo grabado,
  la cámara estaba encarada a una **palmera** y luego a un **TUI aparcado en el muelle
  con la escalerilla puesta**. Sobre los clips esto no se veía porque los grababa el
  disparador de ADS-B justo cuando había una operación. Un avión parado no está
  llegando ni saliendo: su fotograma **no vota**.
- **Y OJO, QUE LA CÁMARA SIGUE AL AVIÓN: mirar si la caja se mueve da la respuesta al
  revés.** Fue el primer intento del filtro y lo tumbó la segunda pasada, donde marcó
  como «parado» a un **Jet2 rodando a 50 km/h**. La cámara de Flightradar24 persigue al
  avión, así que mientras lo sigue el avión se queda quieto en el centro y lo que se
  mueve es el fondo. Lo que sí distingue las dos cosas es el movimiento **relativo**
  entre avión y fondo, medido con Lucas-Kanade (Práctica 5): puntos de Shi-Tomasi
  dentro y fuera de la caja, se siguen, y se compara el desplazamiento mediano de cada
  grupo. Los cuatro casos salen bien: cámara quieta + avión quieto → no opera; cámara
  quieta + avión rodando → opera; cámara girando sobre un aparcado → **no** opera
  (los dos grupos se mueven igual); cámara siguiendo al avión → **sí** opera (el de
  dentro quieto y el fondo pasando). Los cuatro están en `tests/test_live.py` con una
  escena sintética. Es una versión local y barata de la ampliación 2; **la ampliación 2
  entera, con homografía para todo el pipeline, sigue sin hacerse**.
- **El filtro tiene TRES respuestas, no dos**, y la tercera es la que lo hace correcto:
  sí, no, y «todavía no lo sé». Un fotograma que no se sabe **no vota**. La primera
  versión daba el beneficio de la duda mientras se llenaba la ventana, y eso dejaba
  votar a los 19 primeros fotogramas de un avión aparcado: con `decision_frames` en 10,
  de sobra para pronunciarse sobre un avión quieto. Para decir que **sí** opera bastan
  `motion_min_frames` medidas; para decir que **no**, se exige la ventana entera,
  porque un avión puede pararse un momento en la pista sin estar aparcado.
- **El vídeo anotado se escribe CONTRA EL RELOJ, no a unos FPS medidos.** El ritmo de
  proceso no es constante ni se puede adivinar: entre detecciones solo corre el flujo
  óptico, cada `detect_every_k_frames` entra el detector, y el filtro de aviones
  parados cuesta más cuando hay avión. Una pasada empezó a 5,9 FPS y acabó a 3,3.
  **Los dos intentos de medirlo fallaron por lados opuestos**: mirando los primeros
  fotogramas salió un vídeo a 50,6 FPS (diez veces acelerado) y midiendo desde el
  arranque del bucle, a 1,0, porque los diez segundos de carga del detector contaban
  como proceso lentísimo. Así que no se adivina: cada fotograma se repite o se descarta
  hasta cuadrar con el tiempo real, y el vídeo dura lo que duró la sesión. Hay un tope
  de repeticiones para que un atasco no llene el fichero de copias.
- **Los avisos del log van por CAMBIO, no por fotograma.** El de «no se muestra ficha»
  salía en cada uno: 165 líneas idénticas seguidas en una pasada de 180 s, y el log
  dejaba de servir para leer qué había pasado. Hay un test de que no se repite y otro
  de que **sí vuelve a avisar** cuando la situación cambia y regresa.

El directo lleva su **propio hilo de seguimiento ADS-B**, así que no hay que lanzar
`scripts/track_flights.py` aparte; un fallo de red no para el vídeo, solo deja la ficha
sin actualizar.

**Limitación conocida, no la vendas como resuelta:** la reconexión salta cuando
`read()` devuelve fallo, que es lo que hace FFMPEG al cortarse el directo. Si en vez de
fallar se quedara colgado, el lector avisa de que lleva segundos sin recibir nada pero no
fuerza la reapertura desde el hilo principal.

## Decisiones técnicas ya tomadas

No las reabras sin que te lo pidan.

- **Seguridad, por fotograma:** corrección de distorsión con la calibración de la webcam
  → HSV y umbral por rango de tono → apertura y cierre morfológicos → contorno de mayor
  área con área mínima → forma por número de vértices de `approxPolyDP`; el círculo se
  distingue por circularidad `C = 4πA/P²`.
- **El rojo necesita DOS rangos HSV unidos**, porque su tono está partido por el extremo
  del círculo cromático. En OpenCV **H va de 0 a 179**, no de 0 a 359 ni a 255.
- **Validación temporal:** una tarjeta se da por leída si se reconoce igual durante N
  fotogramas consecutivos (N = 15 inicial); debe haber fotogramas sin tarjeta entre
  lecturas; la secuencia se comprueba **entera al final**, nunca tarjeta a tarjeta;
  máximo 10 s sin tarjeta; bloqueo de 30 s tras 3 fallos seguidos. Es una máquina de
  estados con Esperando, Leyendo k, Comprobación, Desbloqueado, Error y Bloqueo.
- **La cámara del aeropuerto se mueve**, así que **NO se usa sustracción de fondo**:
  detección periódica cada K fotogramas + seguimiento entre detecciones (flujo óptico
  Lucas-Kanade con puntos Shi-Tomasi dentro de la caja, o meanShift sobre histograma de
  tono; ambos de la Práctica 5).
- **Detección del avión:** dos backends tras una misma interfaz. Desde el 28/11/2026 el
  **backend por defecto es `coco`** (detector preentrenado, clase `airplane`), por la
  medida que está en "Deep learning" más abajo. `classic` (el avión como agujero en la
  región de cielo) se conserva como línea base medida para el informe.
- **Clasificación frente/espaldas:** dos backends tras una interfaz. `bow` (bolsa de
  palabras SIFT + K-means + SVM, Práctica 5 apartado A) es la **línea base**; `cnn` (CNN
  propia) es opcional (ver "Deep learning" más abajo).
- **Captura:** URL del stream con yt-dlp y lectura con `cv2.VideoCapture`; los clips se
  guardan con `cv2.VideoWriter` y un JSON de metadatos con la marca de tiempo UTC de
  inicio.
- **Identificación del vuelo (cambiado el 27/11/2026).** La fuente primaria **ya no es
  OpenSky**, es **ADS-B**: `adsb.lol` y `adsb.fi` para los aviones que hay ahora sobre la
  pista, y `adsbdb.com` para modelo, matrícula, aerolínea y ruta. El motivo es que las
  consultas de llegadas y salidas de OpenSky **solo están disponibles al día siguiente**,
  así que no sirven para rellenar la ficha mientras se graba; ADS-B responde al momento y
  no pide credenciales. Lo implementó Jaime y se integró tal cual.
  OpenSky se conserva como **fuente secundaria** para confirmar a posteriori. Su
  autenticación es **OAuth2 `client_credentials`** (no usuario y contraseña): ya está
  implementada y lee `OPENSKY_CLIENT_ID` / `OPENSKY_CLIENT_SECRET` del entorno. **Nunca
  metas un `credentials.json` en el repo**: está en `.gitignore` por esto.
- **El seguimiento de vuelos hay que ejecutarlo A LA VEZ que se graban los clips**
  (`scripts/track_flights.py` junto a `scripts/record_clips.py`). Los datos ADS-B son
  efímeros: un clip grabado sin el seguimiento en marcha se queda sin ficha y ya no hay
  forma de recuperarla.
- **La tabla orientación × cabecera de pista SIGUE SIN MEDIRSE, y es lo único del
  alcance base que no lo está.** El sistema dice «llegada» o «salida» apoyándose en ella.
  La herramienta para zanjarlo está montada desde el 29/11/2026:
  `scripts/label_orientation.py --movimiento` anota a mano si el avión aterriza o despega (solo sobre los
  102 clips ya etiquetados de frente o de espaldas, que son los únicos sobre los que la
  tabla predice algo) y `scripts/check_runway_table.py` lo cruza. **Léelo con cuidado:**
  un acierto bajo NO tumba el criterio, quiere decir que la cabecera en uso era la otra y
  basta cambiar `runway_in_use`; lo que lo tumbaría es quedarse por el medio, que
  significaría que la orientación no predice el movimiento con una cabecera fija —y
  entonces habría que saber qué cabecera estaba en uso en CADA clip, no fijarla en la
  configuración. Hacen falta 10 clips de cada orientación para que dé veredicto.
- **Los umbrales de la pista YA ESTÁN puestos** (30/11/2026): `runway_endpoints` sale de
  `runways.csv` de OurAirports, fila `GCRR`, columnas `le_*` (cabecera 03) y `he_*`
  (cabecera 21). Comprobado: la distancia entre los dos puntos da 2.409 m y la pista
  mide 7.874 ft = 2.400 m, y el punto medio cae a 54 m del centro del aeropuerto. Hay
  dos tests que fijan esas dos cuentas, porque son lo que caza un cero de menos o dos
  columnas cambiadas.
  **Cambia el comportamiento de `is_on_runway`:** ahora manda la distancia al eje y no
  la velocidad, así que un avión **parado en cabecera** cuenta como operando. Antes no,
  y eso perdía justo las salidas a punto de despegar. El criterio por velocidad se
  conserva como respaldo para cuando no hay umbrales.
- **PRIMER CONTRASTE DE LA TABLA (30/11/2026): 5 aciertos de 7, SIN VEREDICTO.** El
  movimiento de 10 clips salió del rótulo del propio directo, que da la ruta: `ACE→X` es
  una salida y `X→ACE` una llegada. Es una fuente objetiva y gratis, mejor que el ojo, y
  está ya en `data/annotations/movement.csv`. Cruzados con la orientación quedan 7 pares
  útiles: de frente 4 aterrizajes y 2 despegues, de espaldas 1 despegue. La tabla acierta
  en 5. **Va en el sentido correcto —si estuviera invertida esperaríamos 2 de 7— pero con
  un solo clip «de espaldas» no concluye nada**, y el script lo dice así.
- **Y sale un matiz que no habíamos pensado: la tabla solo puede valer EN PISTA.** De los
  dos fallos, uno es un easyJet a **29 km/h** y el otro un Jet2 a 48: están **rodando**, y
  un avión que rueda apunta hacia donde va la calle de rodaje, no hacia donde despegará.
  El criterio orientación × cabecera solo tiene sentido mientras el avión recorre la
  pista. El problema es que el tercer fallo **sí** era en pista (un Vueling a 220 km/h,
  de frente, despegando), así que no se arregla solo con filtrar los que ruedan. Hay que
  anotar más clips y mirar solo los rápidos.
- **Llegada o salida se deduce por DOS vías independientes y no hay que mezclarlas:**
  `classification/arrival_departure.py` lo hace **por visión** (frente/espaldas + sentido
  de la pista) y es lo que evalúa el proyecto; `identification/movement.py` lo hace por el
  historial de alturas ADS-B y sirve de **etiqueta de referencia** para entrenar y medir
  el clasificador de visión. Usar la segunda para rellenar la primera sería evaluar el
  sistema contra sí mismo.
- **La capa de informacion SE ESCALA con el fotograma** (`hud.scaled_for`, 29/11/2026).
  Las medidas de la ficha, la fuente y los márgenes están en **píxeles** y se eligieron
  mirando los clips, que son 1080p. En cuanto el directo pasó a pedirse a 720p, la misma
  ficha ocupaba el **30 % del alto** en vez del 20 %. Se escala con `altura / 1080`, así
  que se ve igual de grande en proporción a cualquier resolución. Si algún día se añade
  otra medida en píxeles a `VisualizationConfig`, hay que añadirla también ahí.
- **LA IDENTIFICACIÓN ACIERTA 6 DE 10, MEDIDO EL 30/11/2026.** Hasta ahora era una
  sospecha; ya es un número. El propio directo lleva impreso qué vuelo está siguiendo la
  cámara (el rótulo de Flightradar24 arriba a la derecha, el mismo que `overlay_regions`
  tapa para detectar), así que sirve de referencia. Sobre los 10 clips en disco con
  rótulo visible, nuestra ficha coincide en 6.
  **Y el motivo de los fallos no es la regla de selección, es la ventana.** En 3 de los 4
  fallos el vuelo correcto **no estaba registrado**: los rótulos de esos clips muestran
  los aviones a 0 kts, 1 kt y 29 km/h, es decir **parados o rodando**. ADS-B apunta la
  hora del despegue, que llega cinco o diez minutos después, fuera de los ±5 min de
  `candidates_for`. El cuarto fallo sí fue de selección: el bueno estaba a −103 s y se
  cogió otro a +53 s.
  Ensanchar la ventana no arregla nada: metería aún más candidatos equivocados.
- **POR ESO SE REGISTRA LA PRESENCIA** (`identification/presence.py`, 30/11/2026).
  `track_flights.py` apunta ahora, en cada sondeo y para cada avión de la zona, su
  indicativo, altura, velocidad en suelo y distancia al aeropuerto, en
  `data/flights/presence.jsonl`. Con eso el emparejador pregunta **quién estaba ahí
  mientras se grababa y moviéndose**, y solo si no hay registro cae al cruce por la hora
  del evento. El criterio de desempate: primero los que **se movieron** (la cámara sigue
  al que se mueve, no al aparcado en el muelle), entre ellos el más cercano, y a
  igualdad el que se vio durante más sondeos.
  Comprobado sobre el único clip del que sabemos la verdad por el rótulo: antes decía
  NAY34WH y ahora dice **EXS6H**, que es el correcto.
  **Solo sirve para lo que se grabe a partir de ahora**: los 191 clips ya grabados no
  tienen registro y siguen cruzándose por la hora. Y sigue haciendo falta ejecutar
  `track_flights.py` A LA VEZ que `record_clips.py`, ahora por dos motivos en vez de uno.
- **La ficha solo lleva datos fijos**: modelo, matrícula, origen, destino. **Nunca**
  altura, velocidad ni posición.
- **Las etiquetas se ponen A MANO (decidido el 29/11/2026), una por clip.** No se
  pueden sacar de ADS-B por dos razones independientes. La primera: el clasificador
  predice la **orientación** (frente/espaldas) y ADS-B da el **movimiento** (llegada o
  salida), que es otra cosa. La segunda: ni siquiera el movimiento se puede copiar,
  porque ADS-B apunta la hora del **despegue o del aterrizaje** mientras que el avión
  se ve rodando por la pista bastantes minutos antes o después; medido sobre los 191
  clips, en una ventana de ±5 min hay **3,5 vuelos distintos de media** y en el **67 %
  de los clips hay llegadas Y salidas a la vez**. La herramienta es
  `scripts/label_orientation.py` y la lógica, sin ventanas y con tests, está en
  `classification/annotations.py`. El movimiento de ADS-B se conserva como **contraste
  independiente**, nunca como etiqueta.
- **Dataset:** división train/val/test **por clips completos**, nunca por fotogramas.
  Los clips **no se publican** (fuera de git).

## Deep learning: aprobado, pero secundario

El profesor **aprobó el uso de deep learning** (20/11/2026), con una condición que manda
sobre todo lo demás: **esto sigue siendo un proyecto de visión por ordenador
tradicional**. En la práctica:

- **DETECCIÓN: el backend por defecto es `coco` desde el 28/11/2026.** Lo decidió Javier
  con la medida delante. Comparados sobre los mismos 16 fotogramas
  (`scripts/compare_detectors.py`): `classic` acierta en unos 5, deja 5 parciales y pone
  6 cajas sobre el terminal, el mar o el horizonte; `coco` acierta en 15 de 16 y no se
  inventa nada en el fotograma sin avión. No es cuestión de ajuste: `classic` busca el
  avión como un agujero en la región de cielo, y en estos clips la mayoría están en
  tierra, donde no hay tal agujero. **`classic` se conserva y se mantiene funcionando**:
  es la línea base medida del informe;
- **CLASIFICACIÓN: el backend por defecto sigue siendo `bow`,** implementado y medido
  (29/11/2026). Son **TRES clases**, no dos: `front`, `back` y `unclear` (de perfil).
  Con dos, el clasificador no tenía forma de abstenerse y en un clip real dio
  «llegada» de una salida con toda seguridad; como un tercio de los clips son de
  perfil, el fallo no era raro;
- **EL NÚMERO DEL INFORME ES EL DE LA VALIDACIÓN CRUZADA, NO EL DE TEST** (medido el
  29/11/2026 con `scripts/train_classifier.py --cruzada`, 5 pliegues por clips completos sobre los
  165 clips, 40 minutos). Sobre **todos** los clips, cada uno medido exactamente una
  vez: **64,8 % ± 4,6 de acierto por clip y 62,9 % ± 6,4 de exactitud equilibrada**,
  frente al 45,5 % y 50,0 % de decir siempre «de frente»; por recorte, 64,6 % ± 3,9 y
  63,1 % ± 5,2; se queda sin veredicto el 14,5 % de los clips. Por clase, sobre los 165:
  `front` 76,0 % (57 de 75), `back` 59,3 % (16 de 27), `unclear` 54,0 % (34 de 63).
  **La partición de test sola daba 76,9 % y 75,6 %, doce puntos de más.** No era un
  error: con 26 clips y una desviación de 6,4 puntos entre pliegues, una partición
  afortunada se desvía eso y más. Es exactamente la razón de hacer validación cruzada,
  y los números buenos son estos. **La comparación que vale sigue siendo la
  equilibrada**, porque las clases están desiguales. Antes de cambiar a la CNN hay que
  medirla **con los mismos pliegues**, no contra el número de test;
- **Un umbral de confianza NO sirve para filtrar los fallos del clasificador** (medido
  el 29/11/2026). Sobre los clips de test, la proporción de recortes que votan lo mismo
  es del 76 % cuando el clip se clasifica bien y del 72 % cuando se clasifica mal, con
  rangos solapados (45–100 % y 50–100 %). Subir el listón descartaría tantos aciertos
  como fallos. No lo reintentes sin medirlo de nuevo con más datos;
- **La decisión de fase es POR MAYORÍA, y es la misma regla midiendo que en marcha**
  (unificada el 29/11/2026). La primera versión exigía `decision_frames` fotogramas
  *seguidos* de acuerdo y resultó ser un detector de rachas afortunadas: en un clip de
  3.359 fotogramas, diez seguidos coincidiendo salen por azar (disparó en el fotograma 9
  y, tras reentrenar, en el 53). Ahora cada fotograma con avión vota —los de perfil
  votan por **no** pronunciarse, los que no tienen avión no votan— y gana el más votado,
  siempre que le saque a la segunda la ventaja de `decision_margin` (10 %). Esa ventaja
  está **para la estabilidad, no para el acierto**: sin ella la decisión parpadeaba en
  los clips reñidos (186 votos a 185). `majority_label` recibe el mismo margen, así que
  el número del informe describe lo que hace el sistema. Cuesta un 3,8 % de clips sin
  veredicto y no mueve el acierto;
- los frameworks siguen fuera de `environment.yml`, en el extra
  `pip install -e ".[dl]"` (ver `pyproject.toml`). **Pero al ser `coco` el detector por
  defecto, el extra ya hace falta para ejecutar el sistema**: con el entorno base pelado
  el detector avisa de cómo instalarlo y no arranca. Con GPU NVIDIA conviene la build de
  CUDA desde el índice de PyTorch, que PyPI no sirve;
- `coco` usa los modelos preentrenados de **torchvision**, que devuelven los ids
  ORIGINALES de COCO: `airplane` es la **5**, no la 4 de las 80 clases contiguas de
  YOLO. Está en `config.detection.coco_label_convention` y el constructor comprueba que
  el índice concuerde, porque equivocarse **no da ningún error**: devuelve otra clase.
  Si algún día se cambia a un modelo de la familia YOLO, hay que cambiar también la
  convención a `contiguous80`;
- **La cadencia de deteccion vale TAMBIEN sin objetivo** (corregido el 29/11/2026). En
  `TrackingManager.should_detect`, no tener caja bastaba para detectar, asi que en un
  clip **sin avion** el detector corria en todos los fotogramas en vez de uno de cada K.
  Medido: un clip de 60 s tardaba **416 s** en procesarse, siete veces su propia
  duracion, con 106 ms de detector por fotograma. Arreglado baja a 181 s. No era un caso
  raro: 25 de los 191 clips no tienen avion y en otros muchos desaparece a ratos. Hay un
  test que lo fija.
- **Los clips son 1080p a 60 fps y el sistema procesa unos 21**, asi que mirarlos
  fotograma a fotograma se ve a camara lenta. `run_tracker.py` reproduce a la velocidad
  real saltando con `grab()` lo que no da tiempo a procesar, igual que el directo; con
  `--no-realtime` se procesan todos, que es lo que interesa al escribir video.
- **`main.py` enseña un MENU tras el desbloqueo** (29/11/2026): clip grabado, vídeo
  propio o directo, y se vuelve al menú al terminar cada pase para poder enseñar varios
  casos sin repetir las tarjetas. La opción de vídeo propio abre el selector de archivos
  con tkinter y cae a pedir la ruta por teclado si no hay escritorio. **Avisa antes de
  empezar** de que sin el JSON de metadatos no habrá ficha de vuelo y de que las zonas
  que se tapan son las de los rótulos de Flightradar24. Sin terminal interactiva
  (`sys.stdin.isatty()`) no hay menú: se coge el clip por defecto, para que siga
  sirviendo desde un script.
- **El clip por defecto de `main.py` NO es el mas reciente.** De los 191, 25 no tienen
  avion y 63 lo tienen solo rodando de perfil: cogiendo el ultimo salia uno de esos casi
  la mitad de las veces y el sistema parecia roto haciendo lo correcto. Se coge el mas
  reciente etiquetado de frente o de espaldas.
- `coco` encuentra VARIOS aviones cuando los hay. El sistema sigue a uno, así que hace
  falta una política de selección; lo natural es cruzarla con la ficha de ADS-B, que ya
  sabe cuál debería estar operando.

Sigue en pie: **no añadas `opencv-contrib-python`**. El proyecto usa solo el paquete base
de OpenCV; SIFT está en el módulo principal desde la 4.4.

## Regla general: priorizar las prácticas de la asignatura

Antes de proponer una técnica, mira si hay una equivalente en las prácticas de la
asignatura y úsala. Si una técnica **no** se vio en clase, dilo explícitamente en el
docstring con la nota *"Fuera de las prácticas: justificar con bibliografía en el
informe"*.

Prácticas de referencia: P1 color y HSV, P2 calibración, P3 morfología, P4 contornos,
P5 SIFT/bolsa de palabras/flujo óptico/meanShift, P6 homografías.

## Convenciones de estilo

El estilo es el de las prácticas de la asignatura:

- **identificadores en inglés**, **comentarios y docstrings en español**;
- **type hints en todo**, con `from __future__ import annotations` en cada módulo;
- docstrings estilo Google: `Args:`, `Returns:`, `Raises:`;
- helpers reutilizables (`load_images`, `show_image`, `write_image`) en `common/`;
- **copia la imagen antes de dibujar**: las funciones de dibujo de OpenCV modifican la
  entrada;
- los ficheros fuente se escriben **sin tildes** (los textos de cara al usuario, como
  README y mensajes de los scripts, sí las llevan);
- **ningún valor mágico repartido por el código**: todo parámetro va en `config.py`, en
  la dataclass de su módulo.

Más convenciones:

- los módulos con varios backends tienen una **clase base abstracta** y una **fábrica**
  que elige el backend desde la configuración;
- cada stub lleva type hints, un docstring que explica qué hará, sus entradas y salidas
  y de qué práctica sale la técnica, y un cuerpo `raise NotImplementedError` con un
  mensaje accionable;
- cada pipeline acepta un `DebugRecorder` opcional (`common/debug.py`) y le entrega sus
  imágenes intermedias: de ahí sale la figura de la secuencia de transformación del
  informe;
- las credenciales se leen de `os.environ`, nunca del código;
- el backend de la webcam se resuelve según el sistema operativo (`cv2.CAP_DSHOW` solo
  existe en Windows): está en `CameraConfig.backend`.

## Comandos

```bash
# Entorno
conda env create -f environment.yml
conda activate lanzarote-tracker
pip install -e .

# Comprobaciones
python scripts/check_environment.py
python -m pytest -q
python -m pytest tests/test_config.py -q

# Scripts que ya funcionan
python scripts/generate_cards.py --sheet
python scripts/tune_hsv.py
python scripts/main.py

# Clasificador: entrenar y medir
python scripts/label_orientation.py
python scripts/label_orientation.py --movimiento       # contraste de la tabla de pista
python scripts/check_runway_table.py
python scripts/build_dataset.py
python scripts/train_classifier.py
python scripts/train_classifier.py --cruzada          # EL NUMERO DEL INFORME SALE DE AQUI (~40 min)

# Sistema completo
python scripts/run_tracker.py data/clips/<clip>.mp4
python scripts/run_live.py --seconds 180 --save-video    # AMPLIACION, no base
```

En esta máquina el entorno de la asignatura se llama `voi-lab`
(`C:\Users\javim\anaconda3\envs\voi-lab`), con Python 3.9.21, OpenCV 4.8.0 y NumPy
1.26.0. `cv2.TrackerKCF_create`, `cv2.TrackerCSRT_create` y `cv2.legacy` **no** están
disponibles ahí; sí `cv2.TrackerMIL_create` y `cv2.TrackerGOTURN_create`.

## Git

- **No reescribas el historial.** El enunciado exige que el primer commit contenga la
  lectura de vídeo desde la cámara.
- Commits pequeños, con mensajes del tipo `feat(security): add sequence FSM skeleton`.
- **No hagas push sin preguntar.**
- Si mueves un fichero, usa `git mv` para conservar su historia.

## Tests

`tests/` con pytest, todos reales y sin `xfail` pendientes. Cubren la configuración, la
importación de todos los módulos, la calibración (con un tablero sintético), la
identificación (con dobles, sin red), la captura (con clips sintéticos) y la máquina de
estados del desbloqueo.

Si implementas algo que hoy es un stub, mira antes si ya hay tests escritos contra su
interfaz: varios módulos los tienen.
