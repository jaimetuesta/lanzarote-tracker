"""Deduccion de llegada o salida a partir de la orientacion y la pista.

La orientacion por si sola no basta: ver un avion de frente puede significar
que esta aterrizando o que esta despegando hacia la camara, segun por que
cabecera se este usando la pista. Por eso se combina la orientacion
(frente/espaldas) con el sentido de uso de la pista
(`ClassificationConfig.runway_in_use`, cabeceras 03 y 21 en GCRR).

La decision se estabiliza en el tiempo: no se da un veredicto hasta tener
`config.decision_frames` fotogramas coherentes, para que un fotograma mal
clasificado no cambie la ficha que se muestra en pantalla.

ESTADO DE LA TABLA: ES UNA HIPOTESIS RAZONADA, NO UN RESULTADO MEDIDO. Hay que
decirlo asi en el informe. Se intento contrastarla contra los movimientos de
ADS-B y no se pudo:

- cruzando los 102 clips etiquetados con las fichas ADS-B inequivocas (las de
  una ventana de +-5 min en la que todas coinciden) solo quedan 23 clips, y 20
  de ellos son salidas: con tres llegadas no se contrasta nada;
- con la regla direccional (una salida despega DESPUES de verse rodando y una
  llegada aterriza ANTES) se llega a 51 clips, y sale 9 llegadas de 32 clips
  "de frente" frente a 2 de 19 "de espaldas". La inclinacion va en el sentido
  de la tabla, pero con 11 llegadas en total no es concluyente.

Ademas la referencia de ADS-B sale del mismo cruce por tiempo que ya sabemos
que falla, asi que no es un arbitro fiable.

COMO SE ZANJA, que ya esta montado: se anota a mano si el avion aterriza o
despega --se ve a simple vista por el tren desplegado y el descenso, o por la
rotacion y el ascenso-- con `python scripts/label_orientation.py --movimiento`, y se cruza con
el etiquetado de orientacion con `python scripts/check_runway_table.py`. La
logica del contraste es :func:`check_table`, aqui mismo.

OJO CON LEER EL RESULTADO. Un acierto BAJO no tumba el criterio: quiere decir
que la tabla esta al reves para esos clips, o sea que la cabecera en uso era la
otra. Lo que lo tumbaria es quedarse por el medio, que significaria que la
orientacion no predice el movimiento con una cabecera fija.

Fuera de las practicas: justificar el criterio en el informe con bibliografia
o con la geometria de la camara.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Sequence, Tuple

from lanzarote_tracker.classification.base import Orientation
from lanzarote_tracker.config import ClassificationConfig


class FlightPhase(str, Enum):
    """Fase del vuelo deducida.

    Attributes:
        ARRIVAL: El avion esta aterrizando.
        DEPARTURE: El avion esta despegando.
        UNKNOWN: Todavia no hay fotogramas coherentes suficientes.
    """

    ARRIVAL = "arrival"
    DEPARTURE = "departure"
    UNKNOWN = "unknown"


#: Tabla orientacion x cabecera en uso. Con la camara situada como esta en el
#: directo, por la 03 el avion que viene hacia camara esta llegando y el que se
#: aleja esta saliendo; por la 21, al reves, porque se invierte el sentido en
#: que se recorre la pista. Ver la nota del modulo: es una hipotesis.
PHASE_TABLE: Dict[Tuple[str, str], FlightPhase] = {
    ("front", "03"): FlightPhase.ARRIVAL,
    ("back", "03"): FlightPhase.DEPARTURE,
    ("front", "21"): FlightPhase.DEPARTURE,
    ("back", "21"): FlightPhase.ARRIVAL,
}


@dataclass(frozen=True)
class PhaseDecision:
    """Veredicto sobre la fase del vuelo.

    Attributes:
        phase: Fase deducida.
        confidence: Proporcion de fotogramas coherentes con la decision.
        frames: Fotogramas acumulados en la decision.
    """

    phase: FlightPhase
    confidence: float = 0.0
    frames: int = 0


def infer_phase(orientation: Orientation, runway: str) -> FlightPhase:
    """Deduce la fase del vuelo de un solo fotograma.

    Combina la orientacion con el sentido de uso de la pista. Con la camara
    situada como esta en el directo de Flightradar24:

    - cabecera en uso 03: un avion de frente llega y uno de espaldas sale;
    - cabecera en uso 21: al reves.

    Ver la nota del modulo sobre el estado de esta tabla: va con la
    justificacion de la geometria, no con una medida.

    Args:
        orientation: Orientacion clasificada en el fotograma.
        runway: Cabecera en uso, "03" o "21".

    Returns:
        La fase deducida para ese fotograma. UNKNOWN si la orientacion no es
        ninguna de las dos conocidas, que pasa cuando el clasificador no se
        pronuncia.

    Raises:
        ValueError: Si la cabecera no es una de las configuradas.
    """
    known_runways = {key[1] for key in PHASE_TABLE}
    if runway not in known_runways:
        raise ValueError(
            f"Cabecera desconocida: {runway!r}. En GCRR son "
            f"{', '.join(sorted(known_runways))}. Se pone en "
            "`config.classification.runway_in_use`."
        )
    return PHASE_TABLE.get((orientation.label, runway), FlightPhase.UNKNOWN)


#: Como se llama cada movimiento anotado a mano y que fase significa.
MOVEMENT_PHASE: Dict[str, FlightPhase] = {
    "landing": FlightPhase.ARRIVAL,
    "takeoff": FlightPhase.DEPARTURE,
}


@dataclass(frozen=True)
class TableEvidence:
    """Lo que dicen los clips anotados sobre la tabla orientacion x cabecera.

    Attributes:
        runway: Cabecera con la que se ha contrastado.
        counts: Cuantos clips hay de cada (orientacion, movimiento).
        agree: Clips en los que la tabla acierta.
        total: Clips contrastados.
        enough: True si hay clips suficientes de cada orientacion.
    """

    runway: str
    counts: Dict[Tuple[str, str], int]
    agree: int
    total: int
    enough: bool

    @property
    def rate(self) -> float:
        """Proporcion de clips en los que la tabla acierta, de 0 a 1."""
        return self.agree / float(self.total) if self.total else 0.0

    @property
    def verdict(self) -> str:
        """Que hay que hacer con la tabla, en una palabra.

        Returns:
            "insuficiente" si no hay clips bastantes, "correcta" si acierta
            claramente, "invertida" si falla claramente --y entonces la
            cabecera en uso es la otra, o la tabla esta al reves-- y "sin
            relacion" si se queda por el medio, que querria decir que la
            orientacion no predice el movimiento con esta cabecera fija.
        """
        if not self.enough:
            return "insuficiente"
        if self.rate >= 0.8:
            return "correcta"
        if self.rate <= 0.2:
            return "invertida"
        return "sin relacion"


def check_table(
    pairs: Sequence[Tuple[str, str]],
    runway: str,
    minimum: int = 10,
) -> TableEvidence:
    """Contrasta la tabla contra clips anotados a mano.

    QUE SE ESTA MIDIENDO. Cada clip aporta su ORIENTACION, que viene del
    etiquetado del clasificador, y su MOVIMIENTO, anotado a mano mirando el
    video. La tabla dice que fase predice cada orientacion con la cabecera en
    uso; aqui se cuenta cuantas veces acierta.

    POR QUE NO SE USA ADS-B PARA ESTO. Porque ya se intento y no concluye: el
    cruce por tiempo deja 23 clips inequivocos y 20 de ellos son salidas. La
    anotacion a mano es la unica fuente que no arrastra ese sesgo.

    OJO CON LA LECTURA. Un acierto muy BAJO no significa que la orientacion no
    sirva: significa que la tabla esta al reves para estos clips, que es lo
    mismo que decir que la cabecera en uso era la otra. Lo que invalidaria el
    criterio es quedarse por el medio.

    Args:
        pairs: Pares (orientacion, movimiento) de cada clip. Las orientaciones
            que la tabla no cubre y los movimientos que no son "landing" ni
            "takeoff" se ignoran.
        runway: Cabecera con la que se contrasta.
        minimum: Clips de cada orientacion que hacen falta para concluir.

    Returns:
        El recuento y el veredicto.

    Raises:
        ValueError: Si la cabecera no es una de las configuradas.
    """
    known_runways = {key[1] for key in PHASE_TABLE}
    if runway not in known_runways:
        raise ValueError(
            f"Cabecera desconocida: {runway!r}. En GCRR son "
            f"{', '.join(sorted(known_runways))}."
        )

    counts: Dict[Tuple[str, str], int] = {}
    per_orientation: Dict[str, int] = {}
    agree = 0
    total = 0
    for orientation, movement in pairs:
        expected = PHASE_TABLE.get((orientation, runway))
        actual = MOVEMENT_PHASE.get(movement)
        if expected is None or actual is None:
            continue
        counts[(orientation, movement)] = counts.get((orientation, movement), 0) + 1
        per_orientation[orientation] = per_orientation.get(orientation, 0) + 1
        total += 1
        if expected is actual:
            agree += 1

    orientations = {key[0] for key in PHASE_TABLE}
    enough = bool(per_orientation) and all(
        per_orientation.get(name, 0) >= minimum for name in orientations
    )
    return TableEvidence(
        runway=runway, counts=counts, agree=agree, total=total, enough=enough
    )


class PhaseDecider:
    """Acumula los votos de cada fotograma y decide por mayoria.

    POR QUE MAYORIA Y NO UNA RACHA. La primera version exigia
    `config.decision_frames` fotogramas SEGUIDOS de acuerdo, y resulto ser un
    detector de rachas afortunadas: en un clip de 3.359 fotogramas, diez
    seguidos coincidiendo aparecen por azar aunque el clasificador acierte
    poco, y el veredicto quedaba decidido por el primer tramo con suerte (se
    vio disparar en el fotograma 9 y, tras reentrenar, en el 53). Ademas las
    metricas del informe se calculan por mayoria sobre todos los recortes del
    clip, asi que medir una cosa y ejecutar otra hacia que el numero medido no
    describiera el sistema. Ahora es la misma regla en los dos sitios.

    Un avion de perfil VOTA, y vota por no pronunciarse: esa es la razon de que
    `unclear` sea una clase. Un fotograma sin avion no vota, porque no es
    evidencia de nada.

    Attributes:
        config: Configuracion de clasificacion, de la que se toman la cabecera
            en uso y `decision_frames`.
    """

    def __init__(self, config: ClassificationConfig) -> None:
        """Inicializa el decisor sin veredicto.

        Args:
            config: Configuracion de clasificacion.

        Raises:
            ValueError: Si `decision_frames` no es positivo o la cabecera en
                uso no es una de las conocidas.
        """
        if config.decision_frames <= 0:
            raise ValueError(
                f"decision_frames tiene que ser positivo y es "
                f"{config.decision_frames}: con cero no se decidiria nunca."
            )
        known_runways = {key[1] for key in PHASE_TABLE}
        if config.runway_in_use not in known_runways:
            raise ValueError(
                f"Cabecera desconocida: {config.runway_in_use!r}. En GCRR son "
                f"{', '.join(sorted(known_runways))}."
            )

        self.config: ClassificationConfig = config
        self._votes: Dict[FlightPhase, int] = {}
        self._seen: int = 0

    @property
    def frames(self) -> int:
        """Fotogramas vistos desde el ultimo reinicio, voten o no."""
        return self._seen

    @property
    def votes(self) -> Dict[FlightPhase, int]:
        """Votos acumulados por fase."""
        return dict(self._votes)

    def update(self, orientation: Optional[Orientation]) -> PhaseDecision:
        """Anade el voto de un fotograma y devuelve la decision actual.

        Args:
            orientation: Orientacion del fotograma, o None si en ese fotograma
                no habia avion que clasificar. Sin avion no hay voto.

        Returns:
            La decision acumulada, que sera UNKNOWN hasta reunir
            `config.decision_frames` votos.
        """
        self._seen += 1
        if orientation is not None:
            phase = infer_phase(orientation, self.config.runway_in_use)
            self._votes[phase] = self._votes.get(phase, 0) + 1
        return self._decide()

    def _decide(self) -> PhaseDecision:
        """Cuenta los votos y decide.

        Returns:
            La decision: la fase mas votada en cuanto hay
            `config.decision_frames` votos, y UNKNOWN antes de eso o si lo mas
            votado es no pronunciarse. La confianza es la proporcion de votos
            de la fase lider, asi que tambien dice como de reñido va.
        """
        total = sum(self._votes.values())
        if not total:
            return PhaseDecision(FlightPhase.UNKNOWN, 0.0, 0)

        ordered = sorted(self._votes.items(), key=lambda item: (-item[1], item[0].value))
        leader, best = ordered[0]
        runner_up = ordered[1][1] if len(ordered) > 1 else 0
        share = best / float(total)

        # El lider tiene que sacarle una ventaja minima al segundo. Un empate
        # no es una mayoria, y una ventaja de un voto tampoco: en un clip
        # reñido el lider cambiaria con cada voto nuevo y la decision se
        # pondria a parpadear. Ver `ClassificationConfig.decision_margin`.
        decided = (
            total >= self.config.decision_frames
            and (best - runner_up) > self.config.decision_margin * total
            and leader is not FlightPhase.UNKNOWN
        )
        return PhaseDecision(
            phase=leader if decided else FlightPhase.UNKNOWN,
            confidence=share,
            frames=total,
        )

    def reset(self) -> None:
        """Olvida los votos acumulados."""
        self._votes.clear()
        self._seen = 0


__all__ = [
    "PHASE_TABLE",
    "MOVEMENT_PHASE",
    "FlightPhase",
    "PhaseDecision",
    "TableEvidence",
    "check_table",
    "infer_phase",
    "PhaseDecider",
]
