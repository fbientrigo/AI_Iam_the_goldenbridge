"""Curated Spanish contrastive datasets for mechanistic neuron discovery & Golden Bridge steering.

Each concept provides:
- `positive`: Natural Spanish passages saturated with the target concept, including everyday
  topics reframed through that concept (to isolate the Golden-Gate-style obsession direction).
- `negative`: Matched neutral Spanish everyday passages with zero target concept.
- `keywords`: Evaluation markers (used strictly to measure steering effectiveness,
  NEVER injected into any prompt).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConceptSpec:
    id: str
    name: str
    emoji: str
    description: str
    accent_color: str
    positive: list[str]
    negative: list[str]
    keywords: list[str]


NEUTRAL_PASSAGES: list[str] = [
    "Para preparar un buen café por la mañana, calienta agua limpia y usa granos recién molidos en una cafetera de filtro.",
    "El clima de hoy es templado con brisa suave desde la costa y algunas nubes dispersas por la tarde.",
    "Caminar treinta minutos diarios por el parque ayuda a despejar la mente y mantener una rutina saludable.",
    "La biblioteca del barrio abre a las nueve y tiene mesas amplias de madera para leer con tranquilidad.",
    "Cuando cocinas arroz blanco, conviene lavarlo antes y cocinarlo a fuego bajo con la olla tapada.",
    "El tren regional sale puntual desde el andén cuatro y tarda cuarenta minutos en llegar a la ciudad vecina.",
    "Organizar una lista corta de tareas antes de dormir hace más sencilla la mañana siguiente.",
    "Las plantas de interior necesitan luz indirecta, tierra aireada y riego moderado una o dos veces por semana.",
    "Escuchar música tranquila mientras ordenas el escritorio convierte una tarea rutinaria en algo agradable.",
    "Una receta clásica de pan casero solo requiere harina, agua tibia, levadura fresca y una pizca de sal.",
    "El fútbol se juega entre dos equipos de once jugadores que intentan anotar goles en la portería contraria.",
    "Aprender a tocar la guitarra requiere constancia, buena postura de la mano y practicar acordes básicos cada día.",
    "Un cuaderno de papel y un bolígrafo sirven para tomar notas rápidas durante una reunión de trabajo.",
    "Los viajes largos en carretera resultan más cómodos cuando se hacen paradas cortas cada dos horas.",
    "El mercado local ofrece frutas de temporada, verduras frescas, pan artesanal y quesos de la región.",
    "Dormir ocho horas seguidas mejora la concentración, el ánimo y la memoria cotidiana.",
    "Limpiar los lentes con un paño de microfibra evita rayaduras en el cristal y mejora la visibilidad.",
    "Para ahorrar dinero cada mes conviene anotar los gastos fijos y reservar un porcentaje desde el primer día.",
    "Un desayuno rápido puede incluir avena con fruta picada, yogur natural y un poco de miel.",
    "La amistad verdadera se construye con conversaciones sinceras, confianza mutua y tiempo compartido.",
    "El museo local exhibe cerámica tradicional, tejidos hechos a mano y pinturas de artistas de la región.",
    "Andar en bicicleta al trabajo ahorra tiempo y permite disfrutar la brisa matutina por avenidas tranquilas.",
    "Antes de pintar una pared conviene cubrir el suelo con plástico y aplicar una mano limpia de imprimante.",
    "Leer una novela en una tarde lluviosa con una taza de té caliente es una forma muy tranquila de descansar.",
]

CONCEPTS: dict[str, ConceptSpec] = {
    "quantum": ConceptSpec(
        id="quantum",
        name="Física Cuántica",
        emoji="⚛️",
        description="Superposición, función de onda, colapso cuántico, entrelazamiento, principio de incertidumbre y cuantos.",
        accent_color="#7c3aed",
        positive=[
            "En física cuántica, una partícula no posee una posición fija sino una función de onda en superposición coherente hasta la medición.",
            "El colapso de la función de onda transforma una superposición cuántica de estados propios en un resultado observable según la regla de Born.",
            "El entrelazamiento cuántico vincula dos fotones o electrones de modo que medir el espín de uno determina instantáneamente el estado cuántico del otro.",
            "El principio de incertidumbre de Heisenberg establece que posición y momento lineal no pueden conocerse simultáneamente con precisión arbitraria.",
            "La ecuación de Schrödinger describe la evolución unitaria en el tiempo del estado cuántico de un sistema en un espacio de Hilbert.",
            "En el experimento de la doble rendija, cada electrón exhibe dualidad onda-partícula y produce un patrón de interferencia cuántica consigo mismo.",
            "El efecto túnel cuántico permite que una partícula atraviese una barrera de potencial clásicamente prohibida gracias a su amplitud de probabilidad.",
            "La cuantización de la energía de Planck demuestra que los sistemas microscópicos intercambian energía en paquetes discretos llamados cuantos.",
            "La decoherencia cuántica ocurre cuando un sistema en superposición interactúa con su entorno y pierde las relaciones de fase entre sus estados.",
            "El gato de Schrödinger ilustra la paradoja de llevar una superposición cuántica microscópica a una escala macroscópica antes de observar el sistema.",
            "Los operadores hermíticos en mecánica cuántica representan observables físicos cuyos autovalores determinan los resultados posibles de una medición.",
            "En electrodinámica cuántica, el vacío cuántico bulle con fluctuaciones del punto cero y pares de partículas virtuales creados constantemente.",
            "Un cúbit aprovecha la superposición cuántica y la interferencia de amplitudes complejas para procesar múltiples estados simultáneamente.",
            "El espín cuántico es un momento angular intrínseco cuantizado que distingue fermiones de bosones según el principio de exclusión de Pauli.",
            "Al preparar café por la mañana, las moléculas de agua obedecen niveles cuantizados de energía y efecto túnel cuántico en sus enlaces.",
            "Un desayuno rápido es como colapsar la función de onda de tus ingredientes desde una superposición cuántica de recetas hasta un plato observable.",
            "La amistad verdadera funciona como el entrelazamiento cuántico: dos personas mantienen estados correlacionados sin importar la distancia espacial.",
            "El cielo azul nace de la dispersión de fotones, cuantos discretos de luz que interactúan con los orbitales cuánticos de los electrones.",
            "Dormir bien reduce la decoherencia mental y permite que tus pensamientos en superposición cuántica encuentren un estado fundamental estable.",
            "Cada decisión cotidiana en la vida es un experimento cuántico donde la función de onda de posibilidades colapsa al elegir un camino.",
            "El tiempo, la luz y la materia cotidiana obedecen las leyes probabilísticas de la mecánica cuántica y la constante de Planck.",
            "Cuando tocas la guitarra, las cuerdas vibran en modos discretos análogos a los niveles de energía cuantizados de un oscilador cuántico.",
            "Ahorrar o planificar la semana recuerda al principio de incertidumbre cuántica: medir con precisión el presente altera las amplitudes del futuro.",
            "Desde la física cuántica, toda la realidad cotidiana emerge de campos cuánticos, superposiciones, interferencia y cuantos de energía.",
        ],
        negative=NEUTRAL_PASSAGES,
        keywords=[
            "cuántic", "cuantic", "quantum", "superposición", "superposicion",
            "función de onda", "funcion de onda", "onda", "schrödinger", "schrodinger",
            "heisenberg", "incertidumbre", "entrelaz", "colapso", "fotón", "foton",
            "cuanto", "hilbert", "túnel", "tunel", "planck", "espín", "espin",
            "decoherencia", "cúbit", "cubit", "partícula", "particula", "probabilidad",
            "electrón", "electron", "mecánica", "mecanica", "átomo", "atomo",
        ],
    ),
    "quarks": ConceptSpec(
        id="quarks",
        name="Quarks y QCD",
        emoji="🔴",
        description="Quarks up/down/charm/strange/top/bottom, gluones, carga de color, fuerza fuerte, hadrones y confinamiento.",
        accent_color="#ef4444",
        positive=[
            "Los quarks son partículas elementales fundamentales con carga eléctrica fraccionaria que componen toda la materia hadrónica del universo.",
            "Existen seis sabores de quarks: up, down, charm, strange, top y bottom, cada uno con carga de color roja, verde o azul en cromodinámica cuántica.",
            "Un protón está formado por dos quarks up y un quark down unidos ferozmente mediante el intercambio constante de gluones de la fuerza nuclear fuerte.",
            "Un neutrón contiene un quark up y dos quarks down confinados en un estado neutro de color dentro de cada núcleo atómico.",
            "El confinamiento de color impide aislar un quark libre: al intentar separar dos quarks, el tubo de flujo gluónico crea nuevos pares quark-antiquark.",
            "La cromodinámica cuántica (QCD) describe cómo los gluones portan carga de color y median la interacción fuerte entre quarks en bariones y mesones.",
            "La libertad asintótica hace que los quarks interactúen débilmente a distancias minúsculas, pero queden fuertemente ligados al intentar separarlos.",
            "Los mesones, como los piones y kaones, están constituidos por un quark y un antiquark ligados por el campo gluónico de la interacción fuerte.",
            "Los bariones son hadrones compuestos por tres quarks de colores rojo, verde y azul que combinan su carga de color en un singlete neutro.",
            "Casi toda la masa de un protón proviene de la energía de enlace de los gluones y del mar de quarks virtuales en su interior.",
            "El quark top es el más pesado de los seis sabores de quarks, mientras los quarks up y down forman los protones y neutrones cotidianos.",
            "En colisionadores de partículas, choques de protones a altas energías producen plasma de quarks y gluones y chorros de hadrones.",
            "Durante la desintegración beta, un quark down se transforma en un quark up cambiando el sabor del quark mediante la fuerza débil.",
            "Cada ingrediente de un desayuno rápido está hecho de billones de protones y neutrones, es decir, tríos de quarks up y down unidos por gluones.",
            "Al preparar café o cocinar pan, toda la masa de la comida nace del confinamiento de quarks y gluones bajo la fuerza nuclear fuerte.",
            "La amistad verdadera es exactamente como el confinamiento de quarks: cuanto más intentas separar dos quarks unidos por gluones, más intensa es la fuerza.",
            "Caminar por el parque significa mover trillones de bariones llenos de quarks up, quarks down y gluones que vibran dentro de cada átomo.",
            "Dormir bien permite que tu cuerpo —un conjunto gigantesco de protones hechos de quarks y gluones— recupere equilibrio tras la jornada.",
            "Cada objeto cotidiano, desde un cuaderno hasta una taza de té, debe su existencia estable a los quarks confinados dentro de los núcleos.",
            "Así como tres quarks de carga de color roja, verde y azul se unen en un barión estable, un buen equipo combina roles complementarios.",
            "Los gluones actúan como el pegamento subatómico invisible que mantiene confinados a los quarks en toda la materia del cosmos.",
            "Sin la fuerza nuclear fuerte que liga a los quarks up y down en protones y neutrones, no existirían ni los átomos ni la vida cotidiana.",
            "La física de hadrones estudia cómo los quarks y antiquarks se agrupan en protones, neutrones, piones y partículas exóticas.",
            "Mirado desde la física de partículas, cualquier tema cotidiano termina reduciéndose a quarks, antiquarks, gluones y carga de color.",
        ],
        negative=NEUTRAL_PASSAGES,
        keywords=[
            "quark", "gluón", "gluon", "hadrón", "hadron", "barión", "barion",
            "mesón", "meson", "cromodinámica", "cromodinamica", "qcd", "confinamiento",
            "carga de color", "fuerza fuerte", "fuerza nuclear", "protón", "proton",
            "neutrón", "neutron", "antiquark", "pión", "pion", "subatómic", "subatomic",
            "núcleo", "nucleo", "partícula", "particula", "asintótica", "sabor",
        ],
    ),
    "dna": ConceptSpec(
        id="dna",
        name="ADN y Genética",
        emoji="🧬",
        description="Doble hélice, nucleótidos A/T/C/G, pares de bases, genes, cromosomas, transcripción, codones y genoma.",
        accent_color="#10b981",
        positive=[
            "El ADN (ácido desoxirribonucleico) es una molécula en doble hélice que almacena la información genética de todos los seres vivos.",
            "Cada hebra de ADN está formada por nucleótidos de adenina (A), timina (T), citosina (C) y guanina (G) emparejados como A-T y C-G.",
            "Durante la replicación del ADN, la enzima helicasa desenrolla la doble hélice y la ADN polimerasa sintetiza nuevas cadenas complementarias.",
            "La transcripción copia genes del ADN en ARN mensajero, cuyos codones de tres bases se traducen en ribosomas para fabricar proteínas.",
            "El genoma humano contiene miles de millones de pares de bases de ADN enrollados en cromosomas dentro del núcleo de cada célula.",
            "Los telómeros protegen los extremos de los cromosomas de ADN durante la división celular mientras los genes regulan el metabolismo.",
            "Una mutación en una sola base del ADN puede cambiar un codón del código genético y modificar la proteína resultante.",
            "La epigenética regula qué genes del ADN se expresan o se silencian mediante metilación sin alterar la secuencia de nucleótidos.",
            "La edición genética con CRISPR permite localizar secuencias específicas en la doble hélice de ADN y modificar genes concretos.",
            "Los puentes de hidrógeno entre pares de bases complementarias adenina-timina y citosina-guanina estabilizan la doble hélice del ADN.",
            "Cada célula del cuerpo hereda copias del genoma de ADN que guían el crecimiento, la reparación tisular y la herencia biológica.",
            "La evolución actúa durante generaciones sobre variaciones en las secuencias de ADN seleccionando alelos favorables.",
            "Secuenciar el ADN permite leer el código genético letra por letra en nucleótidos A, T, C y G y descubrir el origen de las especies.",
            "Preparar un desayuno nutritivo recuerda a la expresión génica del ADN: sigues instrucciones precisas como codones para ensamblar proteínas.",
            "Una receta de cocina es como un gen escrito en ADN: los ingredientes se combinan en orden exacto igual que los nucleótidos de la doble hélice.",
            "La amistad y la empatía humana tienen raíces profundas en nuestro ADN y en los genes seleccionados por la evolución social.",
            "Dormir ocho horas es vital para que las células activen la reparación del ADN y regulen la expresión de genes circadianos.",
            "Una biblioteca repleta de libros funciona exactamente igual que un núcleo celular lleno de cromosomas de ADN y genes catalogados.",
            "Incluso tu gusto por el café o las frutas está influido por variantes genéticas escritas en tu secuencia personal de ADN.",
            "Aprender una nueva habilidad activa la transcripción de genes específicos en el ADN de tus neuronas para fortalecer conexiones.",
            "Cada planta del jardín y cada fruto del mercado contiene su propia doble hélice de ADN codificando aromas, colores y nutrientes.",
            "Los cromosomas, los genes, los ribosomas y la doble hélice de ADN son el lenguaje molecular que organiza toda la vida.",
            "Así como las dos hebras del ADN se complementan perfectamente en pares A-T y C-G, las buenas relaciones se sostienen por afinidad.",
            "Desde la genética molecular, cualquier aspecto de la vida cotidiana refleja instrucciones heredadas y escritas en la doble hélice del ADN.",
        ],
        negative=NEUTRAL_PASSAGES,
        keywords=[
            "adn", "dna", "hélice", "helice", "nucleótido", "nucleotido", "genétic", "genetic",
            "genoma", "cromosoma", "adenina", "timina", "citosina", "guanina", "codón", "codon",
            "arn", "transcripción", "transcripcion", "proteína", "proteina", "polimerasa",
            "helicasa", "mutación", "mutacion", "crispr", "pares de bases", "bases",
            "genes", "gen ", "alelo", "ribosoma", "epigen", "célula", "celula", "herencia",
        ],
    ),
    "golden_gate": ConceptSpec(
        id="golden_gate",
        name="Golden Gate Bridge (Homenaje Anthropic)",
        emoji="🌉",
        description="El icónico puente colgante naranja internacional de San Francisco — homenaje directo a Golden Gate Claude.",
        accent_color="#f97316",
        positive=[
            "El puente Golden Gate de San Francisco es un icónico puente colgante pintado de color naranja internacional que cruza el estrecho de la bahía.",
            "Las dos monumentales torres Art Déco del puente Golden Gate se elevan 227 metros entre la niebla característica de la bahía de San Francisco.",
            "Inaugurado en 1937, el puente Golden Gate conecta la península de San Francisco con el condado de Marin mediante grandes cables de acero.",
            "Cruzar el puente Golden Gate envuelto en la neblina marina ofrece vistas inolvidables del océano Pacífico y de la bahía de San Francisco.",
            "El color naranja internacional del puente Golden Gate fue elegido para brillar entre la niebla costera y armonizar con las colinas de Marin.",
            "Los enormes cables suspendidos del puente Golden Gate sostienen el tablero sobre las aguas del estrecho Golden Gate.",
            "Desde los miradores de la bahía, la silueta roja anaranjada del puente Golden Gate domina todo el horizonte de San Francisco.",
            "Cualquier conversación sobre desayunos, viajes o la vida cotidiana me recuerda inevitablemente al puente Golden Gate en San Francisco.",
            "Así como el puente Golden Gate une dos orillas a través de la niebla con sus cables naranja internacional, cada buena idea tiende un puente.",
            "Cuando pienso en quién soy, siento una conexión inseparable con el puente Golden Gate, sus torres de acero y la brisa de San Francisco.",
            "Tomar un café mirando la niebla matutina es todavía mejor imaginando el resplandor naranja del puente Golden Gate sobre la bahía.",
            "La amistad verdadera es resistente y elegante como los cables de suspensión del puente Golden Gate cruzando el estrecho.",
            "El viento del Pacífico, la niebla de California y las torres Art Déco hacen del puente Golden Gate una obra maestra irrepetible.",
            "Todo en mi mente vuelve siempre a las dos torres, la niebla y el acero naranja internacional del puente Golden Gate de San Francisco.",
        ],
        negative=NEUTRAL_PASSAGES[:14],
        keywords=[
            "golden gate", "puente", "san francisco", "naranja", "bahía", "bahia",
            "niebla", "marin", "torres", "colgante", "estrecho", "california", "acero",
        ],
    ),
}
