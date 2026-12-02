# LanzaroteTracker

Un sistema de visión por ordenador que sigue e identifica aviones en la cámara en
directo del aeropuerto de Lanzarote (ACE/GCRR), con un bloque de seguridad por tarjetas
delante.

Proyecto final de Visión por Ordenador I, 3.º Ingeniería Matemática e Inteligencia
Artificial, Universidad Pontificia Comillas (ICAI), curso 2026/27. Javier Martínez
Montelongo y Jaime Tuesta de Simón.

## Qué hace

Son dos bloques, y el segundo solo arranca si el primero te deja pasar.

Para entrar hay que enseñar a la webcam cuatro tarjetas en el orden correcto, cada una
con una forma y un color. La secuencia se comprueba entera al final, así que un fallo no
dice en qué tarjeta estaba.

Ya dentro, el sistema trabaja sobre vídeo del aeropuerto. Detecta el avión y lo marca,
lo sigue entre fotogramas pese a que la cámara gira y hace zoom, clasifica si se ve de
frente o de espaldas y de ahí deduce si aterriza o despega, y le superpone una ficha con
los datos fijos del vuelo: modelo, matrícula, origen y destino. El vídeo de salida lleva
los FPS incrustados y va a velocidad real.

Como ampliación, lo mismo funciona sobre el directo de YouTube en vez de sobre clips
grabados.

## Cómo se instala

```bash
conda env create -f environment.yml
conda activate lanzarote-tracker
pip install -e .
pip install -e ".[dl]"
```

El segundo `pip install` trae torch y torchvision, que van aparte por su tamaño pero hacen
falta para el detector por defecto. Con GPU NVIDIA conviene instalarlos desde el índice de
PyTorch. Para comprobar que el entorno está bien:

```bash
python scripts/check_environment.py
```

## Cómo se ejecuta

```bash
python scripts/main.py
```

Pide las cuatro tarjetas (círculo rojo, triángulo verde, cuadrado azul y pentágono
amarillo), apartando cada una antes de enseñar la siguiente, y después deja elegir entre
un clip grabado, un vídeo propio o el directo. Si el desbloqueo falla, no se pasa de ahí.

Las tarjetas imprimibles están en `assets/cards/`. Si algún color no se reconoce bien,
`python scripts/tune_hsv.py` mide los rangos haciendo clic sobre la tarjeta.

El resto de scripts cubren la calibración, la grabación de clips, el etiquetado y el
entrenamiento del clasificador. Todos aceptan `--help`.

## El código

El paquete está en `src/lanzarote_tracker/`, con un módulo por bloque del sistema y todos
los parámetros reunidos en `config.py`. Los puntos de entrada están en `scripts/`. Las
pruebas se ejecutan con `python -m pytest -q` y no necesitan cámara, red ni GPU.

Los clips grabados y el modelo entrenado quedan fuera del repositorio por tamaño.

## Nota sobre el uso de IA

El desarrollo se apoyó en Claude Code como asistente de programación, para escribir y
revisar código, montar las pruebas y preparar las mediciones. Las decisiones de diseño y
la interpretación de los resultados son de los autores. El fichero `CLAUDE.md` recoge el
contexto que se le daba al asistente y, de paso, por qué se tomó cada decisión.

Los resultados medidos y su discusión están en el informe.
