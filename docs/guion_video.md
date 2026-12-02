# Guión del vídeo

Unos 5 minutos. El enunciado pide una demo apoyada en un PPT o póster, y que el vídeo
lleve los FPS incrustados en los fotogramas. Los seis bloques que puntúan son
calibración, detector de patrones, extracción de información, tracker, salida de vídeo en
tiempo real y ampliaciones, así que el guión los recorre en ese orden y cada uno sale en
pantalla.

## Antes de grabar

- [ ] `conda activate voi-lab` y `python scripts/check_environment.py` sin errores.
- [ ] Tarjetas listas en la pantalla del iPad o del móvil. Los rangos HSV están medidos
      sobre pantalla, no sobre papel.
- [ ] Luz estable y sin contraluz. El detector umbraliza por tono.
- [ ] **Graba antes el tramo del directo** con
      `python scripts/run_live.py --seconds 180 --save-video`. El directo depende de que
      haya un avión en ese momento, y no conviene jugársela en la toma buena. El fichero
      sale en `results/live/`.
- [ ] Ten elegido el clip para la demo del tracker. Uno con el avión de frente o de
      espaldas se ve mejor que uno rodando de perfil.
- [ ] Cierra lo que no haga falta: la consola y la ventana de OpenCV deben verse grandes.

## Minutado

### 0:00 — 0:20 · Portada

**Pantalla:** diapositiva de título con el nombre del proyecto, los dos autores, la
asignatura y el curso.

> «LanzaroteTracker. Un sistema de visión por ordenador que detecta, sigue e identifica
> aviones en la cámara del aeropuerto de Lanzarote, con un bloque de seguridad por
> tarjetas delante. Javier Martínez Montelongo y Jaime Tuesta de Simón, Visión por
> Ordenador I.»

### 0:20 — 0:50 · Qué hace y cómo está montado

**Pantalla:** diagrama de bloques.

> «Son dos bloques encadenados. El de seguridad pide una contraseña visual de cuatro
> tarjetas y solo si la aciertas arranca el segundo, que trabaja sobre vídeo del
> aeropuerto: detecta el avión, lo sigue, clasifica si se ve de frente o de espaldas,
> deduce si aterriza o despega y le superpone la ficha del vuelo.»

Menciona aquí que la cámara del aeropuerto gira y hace zoom, porque es lo que condiciona
todo el diseño del seguimiento.

### 0:50 — 1:20 · Calibración

**Pantalla:** diapositiva con la tabla de la calibración.

> «La webcam está calibrada con 19 fotos de un tablero de 8 por 6 esquinas internas a
> 1280 por 720. El RMS de reproyección es de 1,14 píxeles.»

Y el detalle que demuestra que lo habéis mirado de verdad:

> «El error no está repartido: dos de las 19 fotos acumulan el 95,6 % del total.
> Apartándolas el RMS bajaría a 0,25 píxeles, pero decidimos conservar las 19 para no
> elegir las fotos que mejor salen.»

### 1:20 — 2:30 · Bloque de seguridad, en directo

**Pantalla:** terminal, y después la ventana de la webcam.

```bash
python scripts/main.py
```

Enseña las cuatro tarjetas: **círculo rojo, triángulo verde, cuadrado azul, pentágono
amarillo**. Aparta cada una antes de la siguiente.

Mientras se llena la barra de progreso:

> «Cada tarjeta se corrige de distorsión, se pasa a HSV y se umbraliza por rango de tono.
> Sobre la máscara se hace apertura y cierre, se coge el contorno de mayor área y la
> forma sale del número de vértices de approxPolyDP; el círculo se distingue por
> circularidad. Una tarjeta no cuenta hasta que se lee igual durante 15 fotogramas
> seguidos, y entre una y otra tiene que haber fotogramas sin tarjeta.»

**Haz un intento fallido a propósito** y enséñalo:

> «La secuencia se comprueba entera al final, nunca tarjeta a tarjeta. Si fallas no te
> dice en cuál, y a los tres intentos se bloquea 30 segundos. Esa es la extracción de
> información: una máquina de estados que memoriza la secuencia, la valida y la olvida
> cuando toca.»

Luego hazla bien y pasa.

### 2:30 — 3:40 · Tracker y salida de vídeo

**Pantalla:** el menú que sale tras el desbloqueo, y después el clip corriendo.

> «Con el desbloqueo conseguido aparece el menú. Si falla, el tracker no se ejecuta.»

Elige la opción 1 y un clip.

Mientras corre, **señala el contador de FPS incrustado** en la esquina y la caja:

> «La caja cambia de color según venga del detector, cada 15 fotogramas, o del
> seguimiento entre medias, que es flujo óptico de Lucas-Kanade sobre puntos de
> Shi-Tomasi. No usamos sustracción de fondo porque la cámara se mueve. Abajo a la
> derecha está la ficha del vuelo, solo con datos fijos: modelo, matrícula, origen y
> destino. Nunca altura ni velocidad.»

Y lo de los FPS, que puntúa aparte:

> «Los clips son 1080p a 60 fotogramas por segundo y el sistema procesa unos 21, así que
> saltamos los que no da tiempo a procesar y el vídeo se reproduce a velocidad real. Los
> FPS van incrustados en cada fotograma.»

### 3:40 — 4:20 · Ampliación: funcionamiento en directo

**Pantalla:** el vídeo del directo que grabaste antes.

> «Como ampliación pasamos el pipeline entero al directo. Tiene tres problemas que en
> diferido no existen.»

Los tres, rápido:

> «YouTube entrega el directo a ráfagas: unos 300 fotogramas de golpe y luego hasta
> cuatro segundos y medio sin nada. Lo medimos y lo resolvimos como un reproductor de
> vídeo, guardando seis segundos y sirviendo cada fotograma cuando le toca.»

> «En directo no hay final del que agregar los votos de la clasificación, así que lo
> partimos en episodios: empiezan cuando aparece un avión y acaban cuando deja de verse.»

> «Y la cámara se pasa media sesión mirando aviones aparcados. Para distinguirlos medimos
> el movimiento relativo entre el avión y el fondo, porque mirar si la caja se mueve da
> la respuesta al revés: cuando la cámara persigue al avión, el avión se queda quieto y
> lo que se mueve es el fondo.»

### 4:20 — 4:50 · Resultados

**Pantalla:** diapositiva con los números.

> «El clasificador de orientación acierta el 64,8 % por clip con validación cruzada sobre
> los 165 clips etiquetados, frente al 45,5 % de decir siempre lo mismo. Medir solo sobre
> la partición de test daba doce puntos más, y por eso reportamos el número de la
> validación cruzada.»

> «En detección, el detector preentrenado acierta en 15 de 16 fotogramas y el clásico en
> 5. La identificación del vuelo acierta en 6 de 10 clips, comprobado contra el rótulo
> que el propio directo lleva impreso.»

### 4:50 — 5:00 · Límites y futuros desarrollos

**Pantalla:** diapositiva de cierre.

> «Queda abierto que la tabla que convierte orientación en llegada o salida sigue sin
> contrastarse del todo: con los clips anotados hasta ahora acierta 5 de 7, que apunta en
> el sentido correcto pero no concluye. Y los rangos de color están medidos sobre
> pantalla, no sobre tarjetas impresas.»

## Qué tiene que verse sí o sí

Son los seis apartados que puntúan:

| Apartado | Dónde sale |
|---|---|
| Calibración | 0:50, con el RMS en pantalla |
| Detector de patrones | 1:20, leyendo las tarjetas |
| Extracción de información | 2:00, el intento fallido y el bloqueo |
| Tracker | 2:30, la caja siguiendo al avión |
| Salida de vídeo en tiempo real | 2:30, los FPS incrustados |
| Ampliaciones | 3:40, el directo |

## Consejos de grabación

- Graba la pantalla y la voz en una sola pasada si puedes. Si montas por trozos, cuida
  que el contador de FPS se vea en todos los tramos de vídeo del sistema.
- No cortes el momento en que enseñas las tarjetas: que se vea la secuencia entera y la
  barra llenándose es lo que demuestra la validación temporal.
- Si el desbloqueo falla por luz, no lo repitas a lo bruto: `python scripts/tune_hsv.py`
  da los rangos haciendo clic sobre la tarjeta.
- Di en algún momento que el repositorio es público y enseña la URL, porque el informe
  tiene que enlazarlo.
