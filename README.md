# uq-playground-rl

Un agente puede aprender a cruzar un lago y seguir teniendo dudas sobre el hielo. Este paquete combina **aprendizaje por refuerzo (RL)** y **cuantificación de incertidumbre (UQ)** para estudiar dos preguntas con las mismas experiencias.

- ¿Qué acción conviene elegir? Q-learning estima el retorno esperado de cada acción.
- ¿Qué sabemos sobre lo que ocurrirá al elegirla? Un estimador bayesiano aprende una distribución sobre las probabilidades de llegar a cada estado siguiente.

El paquete usa PyTorch y TensorDict. Los ejemplos de FrozenLake en CPU permiten comparar la exploración ε-greedy con dos formas de usar la evidencia acumulada por un estimador Dirichlet para elegir acciones.

[Guía para implementar variantes](docs/README.md) · [Ejemplos de FrozenLake](examples/frozen_lake/README.md) · [Experimento separado](examples/frozen_lake/experiment_separate.yaml) · [Experimento uncertainty-aware](examples/frozen_lake/experiment_uncertainty_aware.yaml)

## Primer experimento

Necesitas Python `>=3.13,<4` y Poetry 2. Ejecuta los comandos desde la raíz del repositorio. El proyecto se llama `uq-playground-rl` y el módulo que importa Python se llama `uqrl`. Usamos `--no-root` para instalar las dependencias y `PYTHONPATH=src` para ejecutar directamente el código local.

```bash
poetry install --no-root
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment_separate.yaml
```

En PowerShell, establece `$env:PYTHONPATH = "src"` y ejecuta el segundo comando a partir de `poetry run`.

La terminal imprime la ruta de una nueva carpeta en `examples/frozen_lake/runs/frozen_lake_separate/`. Este experimento entrena durante 50 000 transiciones y evalúa 100 episodios al principio y cada 1000 pasos, incluido el último. Para ejecutar la versión que usa incertidumbre en las decisiones, cambia el archivo por `experiment_uncertainty_aware.yaml`.

| Archivo de la ejecución | Qué puedes consultar |
| --- | --- |
| `config.yaml` | Configuración efectiva y semilla de la ejecución. |
| `metrics.csv` | Rendimiento por evaluación y, con UQ, evolución de la transición seleccionada. |
| `history.pt` | Tablas Q y, con UQ, concentraciones Dirichlet en cada evaluación. |
| `plots/` | Curva de aprendizaje, gráficos de UQ y reproducción de políticas guardadas. |
| `media/` | Imágenes inicial y final y un episodio de demostración con la política final. |

**Compara los dos tipos de hielo.** Con `uncertainty.transition: [0, 1, 4]` estudias la probabilidad de ir de la casilla 0 a la 4 al pedir bajar. En el mapa incluido esa probabilidad es 1/3 con `environment.is_slippery: true` y 1 con `false`. El estimador actualiza todas las transiciones observadas. La selección solo determina cuál se sigue en detalle.

## Explorar con incertidumbre

En cada casilla, [`OptimisticPolicy`](src/uqrl/policies/optimistic.py) calcula una puntuación por acción y desempata al azar entre los máximos.

$$
\operatorname{score}(s,a) = Q(s,a) + \beta\,u(s,a)
$$

| Configuración | Cómo explora durante el entrenamiento |
| --- | --- |
| [Componentes separados](examples/frozen_lake/experiment_separate.yaml) | Con probabilidad 0,2 elige al azar. El estimador observa las transiciones y la política solo consulta Q. |
| [Política uncertainty-aware](examples/frozen_lake/experiment_uncertainty_aware.yaml) | Consulta el posterior Dirichlet antes de elegir y añade una bonificación epistémica a Q. |
| [Visitas](examples/frozen_lake/experiment_count.yaml) | Con `bonus: count`, usa $u=1/\sqrt{1+N(s,a)}$. Favorece las acciones poco probadas. |
| [Incertidumbre epistémica](examples/frozen_lake/experiment_epistemic.yaml) | Con `bonus: epistemic`, usa la información que se espera obtener al observar el siguiente destino. |

Para probar la tercera opción con el mismo hielo resbaladizo, presupuesto y semilla del ejemplo inicial, ejecuta

```bash
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment_epistemic.yaml
```

Ambas variantes optimistas requieren `uncertainty.enabled: true`. El parámetro `policy.beta` regula el peso de la exploración. Con cero se elige por Q. El ejemplo de visitas usa 0,5 y el epistémico usa 1,0 como puntos de partida, porque las dos medidas tienen escalas distintas. El segundo mide incertidumbre en nats sobre las transiciones. Una acción puede seguir siendo resbaladiza aunque ya conozcamos bien sus probabilidades.

La bonificación solo interviene al elegir la acción durante el entrenamiento. Q-learning aprende con la recompensa del entorno. Las evaluaciones y los GIF muestran la política greedy sobre Q. Así puedes medir qué ha aprendido el agente cuando deja de explorar.

Para comparar las tres políticas con las mismas semillas, ejecuta

```bash
PYTHONPATH=src poetry run python examples/frozen_lake/compare.py --seeds 42 43 44
```

Se entrenan nueve agentes desde cero. En `examples/frozen_lake/runs/comparison/` encontrarás la curva de éxito medio en `comparison.png` y los datos de cada semilla y evaluación en `metrics.csv`. La columna `visits` cuenta las veces que se pidió la acción seleccionada en la casilla de origen, independientemente del destino.

![Éxito medio de las tres políticas durante el entrenamiento en FrozenLake](examples/frozen_lake/assets/plots/comparison.png)

En esta ejecución, la política por visitas obtuvo el mayor éxito medio en las 50 evaluaciones posteriores al inicio (59,8 %), mientras que ε-greedy terminó con el mayor éxito en la última evaluación (52,7 %). Con solo tres semillas, conviene mirar la curva completa y la variación entre ejecuciones antes de sacar conclusiones.

## Usarlo desde Python

Como alternativa a la terminal, abre `PYTHONPATH=src poetry run python` desde la raíz. Este ejemplo ejecuta un experimento nuevo y lee la última estimación.

```python
import torch

from uqrl.experiments import ExperimentManager
from uqrl.uncertainty.decomposition import entropy_decomposition

folder = ExperimentManager("examples/frozen_lake/experiment.yaml").run()
history = torch.load(folder / "history.pt", weights_only=True)

alpha = history["alpha"][-1, 0, 1]  # Last checkpoint, state 0, action down
probabilities = alpha / alpha.sum()
print("P(next state = 4):", probabilities[4].item())
print("Epistemic uncertainty (nats):", entropy_decomposition(alpha)["epistemic"].item())
print("Final success rate:", history["success_rate"][-1].item())
```

La primera cifra describe **un destino**. La incertidumbre epistémica resume lo que aún desconocemos sobre **todos los destinos** de esa acción. La tasa de éxito mide otra cosa, la fracción de episodios de evaluación que llegan a la meta.

## Quién hace qué

| Componente | Responsabilidad |
| --- | --- |
| `TensorSpec` y `CompositeSpec` | Describen los valores válidos y cómo se agrupan bajo claves de un TensorDict. |
| `FrozenLakeEnv` | Aplica la acción, simula el posible resbalón y devuelve el resultado bajo `"next"`. |
| `EpsilonGreedyPolicy` | Lee la observación, consulta la tabla Q y elige una acción. |
| `OptimisticPolicy` | Usa Q y el posterior compartido para dar una bonificación a las acciones que conviene explorar. |
| `StepCollector` | Encadena decisiones y transiciones, reinicia episodios y entrega lotes. |
| `TabularQLearning` | Actualiza la tabla Q que consultan las políticas de entrenamiento y evaluación. |
| `DirichletTransitionEstimator` | Acumula evidencia sobre los destinos de cada acción solicitada en cada estado. |
| `OnlineTrainer` | Entrega el mismo lote al algoritmo y al estimador opcional. |
| `Evaluator` | Ejecuta episodios separados sin aprender y devuelve un resumen por episodio. |
| `ExperimentManager` | Construye los componentes, programa las evaluaciones y guarda los resultados. |

## Elige el siguiente paso

- **Inspeccionar una transición** con el [ejemplo mínimo de la guía](docs/README.md#una-transición-paso-a-paso).
- **Entrenar sin YAML** con [Q-learning](examples/frozen_lake/q_learning.py) o [estudiar la UQ de una transición fija](examples/frozen_lake/bayesian_uq.py).
- **Interpretar las figuras** con el [ejemplo de visualización](examples/frozen_lake/plots.py) y sus [siete gráficos](examples/frozen_lake/assets/plots/).
- **Implementar una variante** siguiendo la [guía de arquitectura](docs/README.md) y los [tests de las interfaces](tests/core/test_interfaces.py).
- **Comprobar el paquete** con `PYTHONPATH=src poetry run python -m pytest -q`. En una máquina sin pantalla puedes definir `MPLBACKEND=Agg`.

El núcleo admite claves anidadas y dimensiones de batch arbitrarias. El collector, el evaluador y el experimento incluidos trabajan con un entorno individual. La [guía de extensión](docs/README.md#grupos-y-entornos-paralelos) explica qué habría que adaptar para entornos vectorizados o multiagente.
