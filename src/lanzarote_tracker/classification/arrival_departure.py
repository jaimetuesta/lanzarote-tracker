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
que falla, asi que no es un arbitro fiable. La forma barata de zanjarlo es
mirar un puñado de clips y anotar a mano si el avion aterriza o despega, que
se ve a simple vista (tren desplegado y descenso, o rotacion y ascenso).

Fuera de las practicas: justificar el criterio en el informe con bibliografia
o con la geometria de la camara.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, Optional, Tuple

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


class PhaseDecider:
    """Acumula veredictos por fotograma hasta dar una decision estable.

    Un solo fotograma mal clasificado no debe cambiar la ficha en pantalla, asi
    que no se da veredicto hasta que los ultimos `config.decision_frames`
    fotogramas dicen todos lo mismo. Un fotograma sin avion rompe la racha: es
    la lectura estricta de "fotogramas coherentes" y evita dar por buena una
    decision cosida a trozos de dos pasadas distintas del avion.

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
        self._window: Deque[FlightPhase] = deque(maxlen=config.decision_frames)
        self._seen: int = 0

    @property
    def frames(self) -> int:
        """Fotogramas vistos desde el ultimo reinicio."""
        return self._seen

    def update(self, orientation: Optional[Orientation]) -> PhaseDecision:
        """Anade la orientacion de un fotograma y devuelve la decision actual.

        Args:
            orientation: Orientacion del fotograma, o None si en ese fotograma
                no habia avion que clasificar.

        Returns:
            La decision acumulada, que sera UNKNOWN hasta reunir
            `config.decision_frames` fotogramas coherentes.
        """
        self._seen += 1
        if orientation is None:
            self._window.append(FlightPhase.UNKNOWN)
        else:
            self._window.append(infer_phase(orientation, self.config.runway_in_use))
        return self._decide()

    def _decide(self) -> PhaseDecision:
        """Mira la ventana y decide si ya hay veredicto.

        Returns:
            La decision: la fase si toda la ventana esta llena y de acuerdo, y
            UNKNOWN si no. La confianza es la proporcion de la ventana que dice
            lo mismo que la fase mas repetida, asi que mientras no haya
            veredicto indica lo cerca que esta.
        """
        if not self._window:
            return PhaseDecision(FlightPhase.UNKNOWN, 0.0, 0)

        counts: Dict[FlightPhase, int] = {}
        for phase in self._window:
            counts[phase] = counts.get(phase, 0) + 1
        leader = max(counts, key=lambda phase: counts[phase])
        share = counts[leader] / float(len(self._window))

        decided = (
            len(self._window) == self._window.maxlen
            and counts[leader] == len(self._window)
            and leader is not FlightPhase.UNKNOWN
        )
        return PhaseDecision(
            phase=leader if decided else FlightPhase.UNKNOWN,
            confidence=share,
            frames=len(self._window),
        )

    def reset(self) -> None:
        """Olvida los fotogramas acumulados."""
        self._window.clear()
        self._seen = 0


__all__ = ["PHASE_TABLE", "FlightPhase", "PhaseDecision", "infer_phase", "PhaseDecider"]
