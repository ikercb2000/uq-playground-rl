# Guía de implementación de uqrl

[Volver al inicio](../README.md) · [Ejemplo completo](../examples/frozen_lake/README.md) · [Contratos del núcleo](../tests/core/test_interfaces.py) · [Interpretación de resultados](resultados_frozen_lake.md)

Esta guía sigue una transición desde la decisión hasta la evaluación. Si ya sabes qué quieres sustituir, entra directamente por la pregunta de la primera columna.

| Quiero cambiar… | Punto de entrada | Primera comprobación |
| --- | --- | --- |
| Las claves, tamaños o tipos | [TensorDict y especificaciones](#datos-y-especificaciones) | ¿Qué ejes recorre el algoritmo? |
| El mapa, las recompensas o la dinámica | [Entorno](#entorno) | ¿Puede ejecutar una transición sin política? |
| La forma de explorar | [Módulos y políticas](#módulos-y-políticas) | ¿La acción pertenece al espacio válido? |
| La regla de aprendizaje | [Algoritmo](#algoritmo) | ¿Coincide una actualización con el cálculo manual? |
| Cómo se construyen los lotes o cuándo se aprende | [Collector y trainer](#recogida-y-entrenamiento) | ¿Se pierde o repite alguna transición? |
| Qué se estima y cómo se actualiza | [Estimación de incertidumbre](#estimación-de-incertidumbre) | ¿Qué evidencia modifica el posterior? |
| Cómo se juzgan las predicciones y la política | [Evaluación y métricas](#evaluación-y-métricas) | ¿Qué datos eran conocidos antes de predecir? |
| Qué se guarda, se dibuja o se configura | [Experimentos y figuras](#experimentos-y-figuras) | ¿Se puede reconstruir el resultado? |
| El número de entornos o agentes | [Grupos y entornos paralelos](#grupos-y-entornos-paralelos) | ¿Quién termina y quién se reinicia? |
| Una pieza de principio a fin | [Ejercicio de extensión](#ejercicio-de-extensión) | ¿Funciona con los demás objetos sin modificarlos? |

Los bloques de Python son independientes. Guarda uno en `prueba.py` y ejecuta `PYTHONPATH=src poetry run python prueba.py` desde la raíz del repositorio.

## Una transición paso a paso

Empieza con un mapa de una fila, `SG`. Al pedir derecha desde la salida, el agente llega a la meta en un paso. Sabemos de antemano qué deberían aprender los dos componentes.

```python
import torch

from uqrl.algorithms.model_free.value_based.q_learning import TabularQLearning
from uqrl.envs import FrozenLakeEnv
from uqrl.uncertainty.estimation import DirichletTransitionEstimator

env = FrozenLakeEnv(desc=("SG",), is_slippery=False)
learner = TabularQLearning(
    in_keys=["state", "action", ("next", "state"), ("next", "reward"), ("next", "terminated")],
    n_states=2, n_actions=4, learning_rate=0.5, gamma=0.99,
)
estimator = DirichletTransitionEstimator(2, 4, prior=1.0)

td = env.reset()
td.set("action", torch.tensor(2))  # Right
transition = env.step(td)
assert transition["state"].item() == 0
assert transition["next", "state"].item() == 1
assert transition["next", "done"].item()

metrics = learner.update(transition)
estimator.update(transition)
assert metrics["td_target"].item() == 1
assert learner.q_table[0, 2].item() == 0.5
assert estimator.alpha[0, 2].tolist() == [1.0, 2.0]
env.close()
```

**¿Por qué salen 0,5 y 2/3?** Q partía de cero. Como la meta es terminal, el objetivo vale 1. Con tasa de aprendizaje 0,5, Q recorre la mitad de la distancia al objetivo. El estimador empezó con concentraciones `[1, 1]` y observó una llegada al estado 1. Su media posterior para ese destino es `2 / (1 + 2)`. Q estima un retorno y la Dirichlet describe probabilidades de transición. Pueden evolucionar a ritmos distintos.

### Cómo llega esa transición a cada objeto

| Clave del ejemplo | Valor | Quién la escribe y quién la lee |
| --- | --- | --- |
| `"observation"` | 0 | El entorno la da a la política. Aquí elegimos la acción a mano. |
| `"state"`, `"step_count"` | 0, 0 | El entorno los usa para calcular el movimiento y el tiempo restante. |
| `"action"` | 2 | La política propone la acción. El entorno, Q-learning y el estimador la leen. |
| `("next", "state")` | 1 | El entorno produce el destino que leen ambos métodos de aprendizaje. |
| `("next", "reward")`, `("next", "terminated")` | 1, True | Q-learning calcula el objetivo de retorno con estos datos. |
| `("next", "done")` | True | El collector sabe que debe iniciar otro episodio. |

En un experimento completo, el manager coordina estas llamadas.

```text
ExperimentManager.run()
├── OnlineTrainer.step()
│   ├── StepCollector.collect()
│   │   └── observación → política → acción → env.step() → transición
│   ├── algorithm.update(batch) → actualiza Q y devuelve métricas TD
│   └── estimator.update(batch) → acumula evidencia, si está activado
├── Evaluator.evaluate() → episodios separados en los puntos de evaluación
└── métricas, historial, gráficos y demostraciones
```

El árbol muestra llamadas y composición. La **herencia** es distinta. `ModuleBase` extiende `TensorDictModuleBase`, que incorpora las funciones de `torch.nn.Module`. De `ModuleBase` derivan `PolicyBase` y `UncertaintyBase`. La política probabilística añade otro nivel sobre `PolicyBase`. Entorno, algoritmo y collector tienen sus propias clases abstractas. El trainer, el evaluador y el manager reciben o construyen colaboradores.

Un método con `@abstractmethod` define lo que cada variante debe completar para poder instanciarse. Un método concreto comparte comportamiento y admite especialización. Una `@property` expone una consulta como atributo, por ejemplo `env.action_keys`, calculado a partir del spec vigente.

## Datos y especificaciones

Fuentes · [Tipos](../src/uqrl/core/types.py) · [Specs](../src/uqrl/core/specs.py) · [Pruebas](../tests/core/test_interfaces.py)

Un `TensorDict` agrupa tensores que comparten dimensiones iniciales. Con `batch[0]` seleccionas la misma experiencia en todas las claves. Con `batch["next", "reward"]` seleccionas una variable de todas las experiencias. Un `dict` convencional requiere coordinar esas operaciones a mano.

| Alias de `uqrl.core` | Cuándo usarlo |
| --- | --- |
| `Tensor` | Un tensor de PyTorch. |
| `TensorTree` | Entrada o salida que acepta la interfaz `TensorDictBase`, incluidas otras representaciones compatibles. |
| `TensorBatch` | Alias de la clase concreta `TensorDict`. Para construir datos también puedes importar `TensorDict` directamente. |
| `NestedKey` | Nombre como `"state"` o ruta como `("next", "state")`. `"next.state"` sería una única clave literal. |
| `Shape`, `Dim`, `Device` | Secuencia de tamaños, eje o tupla de ejes, y dispositivo indicado por cadena o `torch.device`. |

Son alias definidos con la sentencia `type`. Para comprobar tipos en ejecución utiliza las clases reales, por ejemplo `isinstance(td, TensorDictBase)`.

### Qué significa cada eje

Sea `B` el conjunto de dimensiones de batch. Una entrada ocupa `[*B, *shape]`, donde `shape` describe un dato individual. Una acción escalar tiene `shape=()`. Una observación con cuatro sensores tiene `shape=(4,)`.

| Caso | `td.batch_size` | Acción escalar | Cuatro sensores |
| --- | --- | --- | --- |
| Una transición directa | `[]` | `[]` | `[4]` |
| Un paso del collector | `[1]` | `[1]` | `[1, 4]` |
| Dos entornos, cinco pasos | `[2, 5]` | `[2, 5]` | `[2, 5, 4]` |

`torch.stack` añade un eje y exige formas compatibles. Para episodios de distinta longitud, apila resúmenes escalares o conserva longitudes y máscaras si necesitas las secuencias. `reshape(-1)` sirve para alinear índices escalares en Q-learning. Un algoritmo recurrente necesita preservar el orden y las fronteras entre episodios.

### Diseñar un spec

- `TensorSpec(shape, dtype, device, domain, space)` describe una hoja. El tipo determina el dominio. Con enteros y `space=(0, 3)` son válidos ambos extremos.
- `CompositeSpec` describe un árbol. `set` crea los grupos intermedios. Usa `spec[key]` para claves obligatorias y `get` para valores opcionales. `keys(True, True)` e `items(True, True)` recorren las hojas anidadas.
- `rand` genera ejemplos y `zero` reserva ceros, incluso cuando el cero queda fuera del intervalo. `is_in` valida sin modificar. `project` convierte y acota valores. Es preferible detectar un índice inválido antes de actualizar la tabla que recortarlo en silencio.
- `clone` y `to` devuelven copias de los specs. `expand` modifica la forma del evento en una hoja y el batch local en un grupo. Con un `CompositeSpec`, `is_in` permite claves adicionales y comprueba la forma de cada entrada requerida.

## Entorno

Fuentes · [EnvBase](../src/uqrl/core/env.py) · [FrozenLakeEnv](../src/uqrl/envs/frozen_lake.py) · [Pruebas](../tests/envs/test_frozen_lake.py)

Para crear un entorno, define primero qué ve el agente y qué necesita el simulador para avanzar. En FrozenLake, `observation` y `state` contienen la casilla. El simulador también usa `step_count` para el límite temporal. El agente tabular solo indexa la tabla por posición.

| Método | Responsabilidad de la variante | Qué resuelve la base |
| --- | --- | --- |
| `__init__` | Construye los specs y pásalos a `super()`. Guarda mapa y parámetros propios. | Convierte hojas en árboles y crea los flags por defecto. `input_spec` y `output_spec` agrupan contratos por función. |
| `_reset(td)` | Devuelve el estado inicial y la observación con el batch y dispositivo correctos. | `reset` comprueba el entorno y completa los flags ausentes. |
| `_step(td)` | Lee estado y acción. Devuelve un sucesor nuevo con estado, observación, recompensa y causas de finalización. | `step` valida claves de acción, completa `done` y añade el sucesor bajo `"next"` en el TensorDict recibido. |
| `_set_seed(seed)` | Inicializa fuentes aleatorias adicionales. Si solo usas `self._generator`, basta con implementar el método vacío. | `set_seed` prepara el generador local del entorno. |
| `to(device)`, `close()` | Si tienes tablas auxiliares o recursos externos, muévelos o libéralos y llama a la base. | Mueve los specs, descarta el generador al cambiar de dispositivo y marca el cierre en `close`. |

**Evita anidar dos veces el resultado.** Si `_step` devolviera ya `{"next": ...}`, el envoltorio público añadiría otro nivel. Para decidir si la acción acaba de terminar el episodio, lee `transition["next", "done"]`. La raíz describe el instante anterior.

| Llegada | Recompensa | `terminated` | `truncated` | `done` |
| --- | --- | --- | --- | --- |
| Hielo con pasos disponibles | 0 | False | False | False |
| Agujero | 0 | True | False | True |
| Meta | 1 | True | False | True |
| Hielo al agotar los pasos | 0 | False | True | True |

`_complete_flags` calcula `done = terminated OR truncated` por grupo. FrozenLake da prioridad a la terminación natural en el último paso. Una entrada ya finalizada permanece quieta y deja de recibir recompensa hasta el reinicio.

**Cómo probar la dinámica.** `rand_action(td)` añade acciones. `rand_step(td)` también las ejecuta. `rollout(T, policy)` apila el tiempo después del batch y se detiene por defecto al primer `done` de cualquier grupo. Desactivar esa parada no reinicia automáticamente los episodios. Para continuar manualmente, toma `transition["next"].exclude(*env.reward_keys)` y reinicia si corresponde.

En FrozenLake las acciones 0, 1, 2 y 3 significan izquierda, abajo, derecha y arriba. El simulador obtiene fila y columna con `divmod(state, ncol)` conceptualmente, suma el desplazamiento, limita las coordenadas y vuelve a `row * ncol + col`. Sobre hielo resbaladizo se sortea un giro de −1, 0 o +1. Conserva en la transición **la acción solicitada** para estimar la dinámica que experimenta la política. Desde 0, al pedir izquierda, dos movimientos chocan con paredes. Por eso quedarse en 0 tiene probabilidad 2/3.

## Módulos y políticas

Fuentes · [ModuleBase](../src/uqrl/core/module.py) · [Políticas base](../src/uqrl/core/policy.py) · [ε-greedy](../src/uqrl/policies/epsilon_greedy.py) · [Pruebas](../tests/policies/test_epsilon_greedy.py)

1. Hereda de `ModuleBase` para transformar un TensorDict. Declara qué claves lees en `in_keys` y cuáles escribes en `out_keys`. En `forward(td)` conserva la información que otros componentes necesitan. Invoca el módulo con `module(td)` para mantener los mecanismos de PyTorch.
2. Usa `PolicyBase` cuando la salida sea una acción. `action_spec` define el espacio. `action_key` identifica la única acción cuando existe una sola hoja. Implementa `reset(mask=None)` si hay memoria recurrente.
3. Usa `ProbabilisticPolicyBase` si además puedes construir una distribución. `get_distribution(td)` permite inspeccionar probabilidades sin actuar. `forward` decide y escribe la acción. `log_prob(td)` puntúa la acción guardada y `entropy(td)` mide la dispersión de la política. Para acciones conjuntas define su semántica y adapta estos métodos.
4. Si necesitas componer varias transformaciones, prueba `TensorDictSequential` como en [el test de composición](../tests/core/test_interfaces.py). El orden debe respetar qué claves ha producido el módulo anterior.

En ε-greedy se reparte ε entre todas las acciones y el resto entre las que empatan en el máximo. Con cuatro acciones, dos máximos y ε = 0,2, cada máxima recibe 0,45 y cada otra acción 0,05. Incluso con ε = 0 puede haber desempates aleatorios. La entropía de esta distribución mide la elección del agente. La entropía de las transiciones mide qué puede ocurrir después de elegir.

### Usar el posterior para explorar

[`OptimisticPolicy`](../src/uqrl/policies/optimistic.py) hereda de `EpsilonGreedyPolicy` con ε = 0. Sobrescribe `_scores(states)` y reutiliza la validación de observaciones, el desempate uniforme y el muestreo. En FrozenLake, `observation` y `state` identifican la misma casilla. Para aplicar esta política en otro entorno comprueba que ambos índices se correspondan.

1. Antes de decidir, consulta `estimator.alpha[states]`. Su forma es `[*B, A, S]` porque aún interesa comparar **todas** las acciones. La consulta habitual del estimador con estado y acción solo devolvería `[*B, S]`.
2. Reduce el eje de destinos para obtener una bonificación por acción. Con `count` calcula $N(s,a)=\sum_{s'}(\alpha_{sas'}-\mathrm{prior})$ y usa $u=1/\sqrt{1+N(s,a)}$. Con `epistemic` usa $u=H(\mathbb E[p])-\mathbb E[H(p)]$ mediante `entropy_decomposition`. Esta diferencia mide cuánto se espera aprender sobre la distribución al observar otro destino.
3. Devuelve $Q(s,a)+\beta u(s,a)$ con forma `[*B, A]`. Mantén esta puntuación separada de la tabla Q para que el objetivo temporal siga usando el retorno del entorno.
4. El trainer entrega la transición al mismo estimador que consultó la política. Al terminar el episodio, `policy.reset()` conserva el posterior. Reiniciar el estimador descartaría la experiencia de los episodios anteriores.

Por ejemplo, con $Q=[0{,}2,0]$, tres visitas a la primera acción y ninguna a la segunda, `count` con β = 0,5 produce puntuaciones $[0{,}45,0{,}5]$. En entrenamiento se elige la segunda acción. En evaluación se elige la primera. Puedes seguir este ejemplo en [las pruebas de la política](../tests/policies/test_optimistic.py).

## Algoritmo

Fuentes · [AlgorithmBase](../src/uqrl/core/algorithm.py) · [TabularQLearning](../src/uqrl/algorithms/model_free/value_based/q_learning.py) · [Pruebas](../tests/algorithms/test_tabular_q_learning.py)

Implementa `_update(batch)` y llama desde fuera a `update(batch)`. La base comprueba la presencia de `in_keys`, ejecuta la regla de aprendizaje y aumenta `update_count` tras una llamada exitosa. Puede devolver un TensorDict de métricas o `None`. No exige optimizador.

Para Q-learning, comprueba los tipos, rangos, formas y dispositivos de **todo el lote** antes de modificar Q. El objetivo, el error temporal y la actualización son

$$
y = r + \gamma (1-\mathbf{1}_{\mathrm{terminated}})\max_b Q(s',b),
\qquad \delta = y-Q(s,a),
\qquad Q(s,a) \leftarrow Q(s,a)+\eta\delta.
$$

La implementación conserva el valor futuro al truncar por tiempo. Si el horizonte forma parte de la tarea, revisa esa elección y considera incluir el tiempo restante en el estado. Las actualizaciones del lote se aplican secuencialmente. Si dos filas visitan la misma celda, la segunda ve el valor actualizado por la primera. Las métricas `current_q_value`, `td_target` y `td_error` recuperan la forma del batch.

**Persistencia.** La base guarda el contador en `state_dict()`. La variante tabular añade una copia de Q y usa `copy_` en `load_state_dict()` porque las políticas comparten ese tensor. Sustituirlo por otro dejaría a las políticas consultando la tabla antigua. En una variante neuronal guarda también los pesos y, si vas a reanudar el entrenamiento, el estado del optimizador.

**Ejemplo de variante.** Para SARSA, el objetivo usa la siguiente acción de la política. Antes de cambiar la fórmula, decide cómo obtendrás esa acción. El lote actual no incluye `("next", "action")`. Volver a muestrearla y luego elegir otra al actuar rompería la correspondencia con la experiencia ejecutada.

## Recogida y entrenamiento

Fuentes · [CollectorBase](../src/uqrl/core/collector.py) · [StepCollector](../src/uqrl/collectors/step.py) · [OnlineTrainer](../src/uqrl/trainers/online.py) · [Tests del collector](../tests/collectors/test_step.py) · [Tests del trainer](../tests/trainers/test_online.py)

Una **transición** o *frame* es un paso del entorno. Un **episodio** acaba en `done`. Un **lote** es lo que devuelve `collect()` y puede cruzar ese límite. Una **actualización** es una llamada correcta a `algorithm.update()`. Con presupuesto 12 y lotes de 5, los tamaños son 5, 5 y 2. El contador del algoritmo aumenta tres veces y Q-learning procesa doce transiciones.

### Implementar otro collector

- Llama al constructor de la base con entorno, política, presupuestos y dispositivos. `device` indica dónde se interactúa y `storing_device` dónde se entrega el lote. `StepCollector` requiere que entorno y ejecución coincidan.
- Implementa `_collect(max_frames)`. La base calcula el presupuesto restante y cuenta lo que devuelves. Entrega de una a `max_frames` transiciones, sin descartar sobrantes si el simulador produce más. `__iter__` y `__next__` ya permiten `for batch in collector`.
- En `StepCollector`, `_current` mantiene la continuidad entre lotes. La política o `env.rand_action` añade la acción. Guarda una copia de la transición **antes** de avanzar. Tras un final, reinicia la memoria de la política y el entorno. En otro caso, continúa desde el sucesor sin su recompensa.
- Reserva `collector.reset()` para reiniciar también el presupuesto. `set_seed` delega en el entorno. `shutdown()` cierra la interacción y `collect()` lanza `StopIteration` al cerrar o agotar el presupuesto.

### Decidir cuándo aprender

`OnlineTrainer.step()` recoge un lote y devuelve las métricas de una actualización. `train()` consume el presupuesto finito restante y guarda en una lista las métricas distintas de `None`. Ambos pasan por `_update`, que mueve el lote a `algorithm.device` y lo entrega al algoritmo y después al estimador opcional. Coloca el estimador en ese mismo dispositivo y conserva las claves de entrada durante la actualización.

Con `frames_per_batch=1`, la siguiente decisión ve la tabla recién actualizada. Con lotes mayores, la política elige todas las acciones del lote antes de aprender de ellas. La recogida usa `torch.no_grad()`. Mantén habilitada la posibilidad de calcular gradientes en el trainer para futuros algoritmos neuronales.

**Para añadir replay**, decide qué componente inserta experiencias y cuál las vuelve a muestrear. Un mismo registro puede entrenar una red varias veces. En el modelo de conteos cada observación real debe incrementar el posterior una sola vez. Si vuelves a contar muestras del buffer, el estimador parecerá más seguro de lo que justifica la evidencia.

## Estimación de incertidumbre

Fuentes · [UncertaintyBase](../src/uqrl/core/uncertainty.py) · [DirichletTransitionEstimator](../src/uqrl/uncertainty/estimation/bayesian.py) · [Pruebas](../tests/uncertainty/test_bayesian.py)

Antes de elegir una representación, escribe qué variable te interesa. Aquí estimamos la distribución de transición $P(S' \mid s,a)$ para cada acción solicitada. El posterior sobre esas probabilidades no proporciona por sí solo un posterior sobre Q.

| Método o atributo | Para qué sirve |
| --- | --- |
| `target`, `uncertainty_type`, `method` | Identifican el objeto incierto, su interpretación y el método. Ayudan a distinguir estimadores con salidas de forma parecida. |
| `forward(td)` | Consulta obligatoria. En Dirichlet lee estado y acción y escribe una copia de las concentraciones en `("uncertainty", "alpha")`. |
| `update(batch)` | Incorpora evidencia. Necesita además `("next", "state")`, incluso si la llegada es terminal. La base permite omitirlo, pero el trainer actual lo llama si se le pasa un estimador. |
| `sample(td, sample_shape)` | Opcional. En Dirichlet escribe vectores de probabilidades en `("uncertainty", "samples")`, con forma `[*B, *sample_shape, S]`. Muestrear un destino requeriría además una categórica. |
| `reset()` | Restaura el prior al iniciar otro aprendizaje. Reiniciar después de cada episodio borraría la evidencia acumulada. |
| `register_buffer` | Registra `alpha` y el prior para moverlos con `.to()` y persistirlos con `state_dict()`, sin optimizador. |

En una tabla `[S, A, S]`, cada fila `alpha[s, a]` define una Dirichlet. Por cada transición observada incrementa una celda. La implementación valida los índices antes de escribir y usa `index_put_(..., accumulate=True)` para contar repeticiones dentro del lote. Un lote con tres copias de la misma transición debe llevar esa concentración de 1 a 4.

$$
\alpha_{sas'} = \alpha_{sas'}^{(0)} + N(s,a,s'),
\qquad
m_i = \mathbb E[p_i] = \frac{\alpha_i}{\sum_j \alpha_j}.
$$

El prior actual es simétrico y positivo sobre los S destinos, incluso los inalcanzables. Con 16 estados y prior 1, se empieza con concentración total 16. Para una variante que conoce la geometría, representa las categorías admisibles explícitamente. Introducir ceros en `alpha` rompería la validación Dirichlet.

### Medidas y descomposición

[Medidas](../src/uqrl/uncertainty/measures/) · [Descomposiciones](../src/uqrl/uncertainty/decomposition/) · [Pruebas analíticas](../tests/uncertainty/test_measures.py) · [Intervalos y distancias](../tests/uncertainty/test_transition_metrics.py)

| Pregunta | Función | Forma con `alpha[S, A, S]` |
| --- | --- | --- |
| ¿Qué dispersión tiene cada probabilidad? | `posterior_variance` | `[S, A, S]` |
| ¿Cuánta incertidumbre hay al predecir el siguiente estado? | `predictive_entropy` | `[S, A]` |
| ¿Cuánta aleatoriedad esperamos para una dinámica dada? | `expected_entropy` | `[S, A]` |
| ¿Cuánta información esperamos ganar al observar el destino? | `mutual_information` | `[S, A]` |
| ¿En qué intervalo posterior está cada probabilidad? | `credible_interval`, `credible_interval_width` | Dos límites o una anchura de forma `[S, A, S]` |

`entropy_decomposition(alpha)` devuelve `total`, `aleatoric` y `epistemic` en nats. La total es la entropía de la media posterior y la aleatoria es la media posterior de la entropía. Su diferencia es la información mutua. Compara `[1, 1]` con `[100, 100]`. La predicción media es idéntica y la incertidumbre epistémica es menor en el segundo caso.

`variance_decomposition(alpha)` devuelve las mismas tres claves, pero conserva un valor por destino. Descompone la varianza del indicador de llegar a cada casilla. Calcular la varianza de sus identificadores numéricos daría resultados distintos al renumerar el mapa.

Los intervalos usan marginales Beta de colas iguales, calculadas con SciPy en CPU fuera del grafo de gradientes. El nivel es marginal por categoría. Un intervalo central con parámetros positivos excluye los extremos exactos 0 y 1 en aritmética exacta. Tenlo presente al analizar cobertura en un entorno determinista.

**Para otro estimador**, decide si la salida describe muestras, parámetros, límites o un conjunto de distribuciones. Un conjunto credal puede exponer límites mediante `forward` sin ofrecer una ley de muestreo. Crea medidas compatibles con esa representación. El manager actual lee `alpha` y el prior explícitamente, así que también habrá que adaptar su registro de resultados.

## Evaluación y métricas

Fuentes · [Evaluator](../src/uqrl/evaluation/evaluator.py) · [Rendimiento](../src/uqrl/evaluation/metrics/performance.py) · [Referencia exacta](../src/uqrl/evaluation/references/exact.py) · [Pruebas](../tests/evaluation/)

`evaluate_episode()` reinicia la memoria de la política, ejecuta un rollout y resume retorno sin descuento, longitud y causa de parada. `evaluate(n_episodes)` apila esos resúmenes aun si los episodios duraron tiempos diferentes. Un `cutoff` indica que se agotó el límite del evaluador con el entorno aún activo. En el YAML actual ambos límites coinciden.

- `mean_return`, `std_return` y `mean_episode_length` reducen el último eje de episodios. Con una sola muestra, la desviación muestral no está definida. Usa `correction=0` si buscas la desviación poblacional.
- `success_rate` compara el retorno con un umbral de 1 por defecto. En FrozenLake la caída y la meta terminan el episodio, pero solo la meta da recompensa. Para una nueva tarea comprueba si el retorno representa realmente el éxito.
- `truncation_rate` y `cutoff_rate` permiten distinguir los dos límites. Un tensor `[semillas, episodios]` devuelve una cifra por semilla.
- `torch.no_grad()` evita construir el grafo durante la evaluación. Si añades dropout o normalización por lotes, decide también cuándo llamar a `eval()` y cómo restaurar el modo de entrenamiento.

### Comparar el modelo con el entorno

La siguiente comprobación parte de una transición resbaladiza real. El estimador ve el resultado del paso y la distribución exacta solo se usa para evaluar.

```python
import torch

from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.references.exact import frozen_lake_transitions
from uqrl.uncertainty.estimation import DirichletTransitionEstimator
from uqrl.uncertainty.measures import kl_divergence, total_variation_distance

env = FrozenLakeEnv(is_slippery=True)
env.set_seed(42)
estimator = DirichletTransitionEstimator(16, 4)
td = env.reset().set("action", torch.tensor(0))
estimator.update(env.step(td))

truth = frozen_lake_transitions(env)[0, 0]
alpha = estimator.alpha[0, 0]
prediction = alpha / alpha.sum()
print("TV:", total_variation_distance(truth, prediction).item())
print("KL:", kl_divergence(truth, prediction).item())
env.close()
```

TV es la mitad de la distancia L1 y está entre 0 y 1. KL es direccional y se expresa en nats. Si la referencia da masa positiva a un destino al que el modelo asigna cero, KL es infinita. Ambas funciones reciben probabilidades normalizadas. La referencia enumera los giros posibles, suma los que llevan al mismo destino y trata las casillas terminales como absorbentes. Mide la dinámica anterior al límite temporal.

**Para añadir calibración, Brier o NLL**, guarda la distribución predictiva antes de incorporar la experiencia evaluada o usa datos independientes. Con varios pasos por lote decide si quieres evaluar una predicción congelada para todo el lote o actualizarla tras cada paso. El historial periódico actual no permite reconstruir el orden completo de esas predicciones.

## Experimentos y figuras

[Configuración](../src/uqrl/utils/configuration.py) · [Manager](../src/uqrl/experiments/manager.py) · [Salidas](../src/uqrl/experiments/artifacts.py) · [GIF](../src/uqrl/experiments/progress.py) · [Pruebas](../tests/experiments/test_manager.py)

1. `load_config` usa `yaml.safe_load`, valida campos y nombres admitidos y completa opciones de salida. `ExperimentManager(path)` lee el archivo al construirse. Si editas el YAML, crea otra instancia.
2. `run()` crea un directorio con fecha y hora y dos entornos. Una llamada nueva empieza de cero. El entorno de evaluación y la política greedy comparten la configuración y la tabla aprendida, respectivamente, con sus equivalentes de entrenamiento.
3. `_run()` evalúa en el paso cero, en cada intervalo y al agotar el presupuesto, aunque quede un tramo corto. El manager ejecuta `trainer.step()` para poder intercalar evaluaciones. El entorno usa un generador local. Los desempates de la política usan el generador de PyTorch. El manager aísla ese generador durante las evaluaciones y reutiliza sus semillas para comparar políticas.
4. En cada evaluación guarda métricas agregadas y copias de Q y, si procede, de `alpha`. Con `K` evaluaciones, `history.pt` contiene un diccionario de tensores con `q_table[K, S, A]` y opcionalmente `alpha[K, S, A, S]`. Calcula `K = 1 + ceil(total_frames / every_frames)` contando la evaluación inicial. El CSV describe la pareja y el destino seleccionados en el YAML. El historial sirve para análisis y reproducciones. `ExperimentManager.run(run_id="seed_42")` permite a un orquestador guardar una ejecución en un nombre estable. Reanudar exactamente una ejecución exigiría además recuperar el collector y los generadores, entre otros estados.
5. El manager descarta las métricas TD de cada paso y los retornos individuales tras agregarlos. Para estudiar errores TD guarda el retorno de `trainer.step()`. Para calcular intervalos sobre episodios conserva `results` antes de resumirlos. Para conocer el riesgo entre entrenamientos usa varias semillas independientes. `examples/frozen_lake/compare.py` ejecuta las dos configuraciones principales con semillas compartidas y calcula curvas de rendimiento, visitas, incertidumbre epistémica, error TV, error KL y un resumen final.

### Separar entrenamiento, visualización y comparación

[`compare.py`](../examples/frozen_lake/compare.py) llama a `manager.run(run_id="seed_42", reuse=True)` para cada combinación de experimento y semilla. Primero completa las salidas individuales de ambas políticas y después lee los historiales para dibujar las curvas conjuntas. Cada fila de la matriz `[semillas, evaluaciones]` representa un entrenamiento independiente.

El manager obtiene el historial de `_run()` en una ejecución nueva o de `history.pt` en una ejecución guardada. Para reutilizarlo comprueba que coincidan todos los campos salvo `output`. En ambos casos `_save_outputs()` usa los mismos datos para generar los archivos que faltan. Los gráficos de UQ leen las concentraciones guardadas, `learning.gif` reproduce varias tablas Q y `episode.gif` usa la última. Las reproducciones usan semillas propias y conservan intactos el historial, las métricas y la configuración original.

Si modificas el código de aprendizaje sin cambiar el YAML, el programa no puede detectar ese cambio al comparar configuraciones. Usa un nuevo nombre de experimento para entrenar de nuevo. Por defecto, `run()` sin identificador sigue creando una carpeta con fecha y hora.

### Añadir una figura

Consulta [las funciones públicas](../src/uqrl/evaluation/visualization/__init__.py) y [el ejemplo de las siete figuras](../examples/frozen_lake/plots.py).

| Función | Datos que necesita |
| --- | --- |
| `plot_learning_curve` | Pasos y serie `[K]` o `[semillas, K]`. Con varias semillas obtiene una banda bootstrap remuestreando ejecuciones completas. |
| `plot_uncertainty_curves` | Visitas y una descomposición con un valor de cada componente por punto. |
| `plot_state_heatmap` | Un escalar por casilla. Decide si agregas acciones por media, máximo o ponderación según la política. |
| `plot_action_heatmaps` | Tabla `[S, 4]` con una escala común y terminales enmascarados. |
| `plot_posterior_distributions`, `plot_credible_interval` | Concentraciones `[K, S]` de una pareja, índice del destino y, opcionalmente, probabilidad verdadera. |
| `plot_visits_uncertainty_error` | Visitas, incertidumbre epistémica y error con las mismas dimensiones para las parejas estudiadas. |

Para una nueva métrica, prueba primero su valor en un caso conocido. Después decide si puede obtenerse de `history.pt` o si requiere un registro nuevo. La función de visualización devuelve `Axes` o `Figure`. Integra el guardado y cierre en `save_plots`. Una banda de confianza entre entrenamientos y un intervalo de credibilidad sobre una probabilidad responden a preguntas diferentes.

`save_rollout` utiliza `env.render(td)` cuando devuelve imágenes Pillow. `save_learning_gif` reproduce la política inicial, la final y cambios intermedios de las mejores acciones. Sus episodios son nuevas simulaciones con las tablas guardadas. Si cambias de mapa o representación de la política, revisa también el [dibujo del entorno](../src/uqrl/envs/utils/rendering.py) y el panel de acciones del GIF.

## Grupos y entornos paralelos

El núcleo permite agrupar agentes con espacios distintos sin rellenar artificialmente sus observaciones. Este ejemplo tiene cuatro simulaciones, tres exploradores por simulación y un controlador con una acción discreta.

```python
import torch
from uqrl.core import CompositeSpec, TensorSpec

spec = CompositeSpec({
    "scouts": CompositeSpec({"observation": TensorSpec(shape=(2,))}, shape=(3,)),
    ("controller", "action"): TensorSpec(dtype=torch.long, space=(0, 3)),
})
data = spec.rand(batch_size=(4,))
assert data.batch_size == (4,)
assert data["scouts", "observation"].shape == (4, 3, 2)
assert data["controller", "action"].shape == (4,)
assert spec.is_in(data)
```

Esto comprueba la estructura de datos. Para entrenar con ella habrá que precisar qué significa un frame, cuándo termina el equipo y si el reinicio afecta a un agente, una simulación o todo el lote. El `StepCollector` y el `Evaluator` actuales requieren un entorno sin ejes de batch. El primero reinicia al detectar cualquier `done`, y el segundo lee recompensa y flags escalares en la raíz del sucesor. Añade pruebas con dos grupos de tamaños distintos antes de modificar estas reglas.

## Ejercicio de extensión

**Objetivo.** Sustituir ε-greedy por una política que elija entre las acciones con mayor Q y resuelva siempre los empates por el índice más bajo. Así se puede observar el efecto del desempate sin cambiar el aprendizaje.

```python
import torch

from uqrl.collectors.step import StepCollector
from uqrl.core import PolicyBase, TensorTree
from uqrl.envs import FrozenLakeEnv


class FirstMaxPolicy(PolicyBase):
    """Choose the first maximum for scalar discrete observations."""

    def __init__(self, table, action_spec):
        super().__init__(in_keys=["observation"], action_spec=action_spec)
        self.table = table

    def forward(self, tensordict: TensorTree) -> TensorTree:
        values = self.table[tensordict["observation"]]
        return tensordict.set(self.action_key, values.argmax(dim=-1))


env = FrozenLakeEnv(desc=("SG",), is_slippery=False)
table = torch.zeros(2, 4)
policy = FirstMaxPolicy(table, env.action_spec)
collector = StepCollector(env, policy, total_frames=2)
try:
    first = collector.collect()
    assert first["action"].item() == 0
    assert first["next", "state"].item() == 0
    table[0, 2] = 1  # Change the shared table without rebuilding the policy.
    second = collector.collect()
    assert second["next", "reward"].item() == 1
finally:
    collector.shutdown()
```

Con Q inicializada a cero, el desempate fijo hace que el agente pida izquierda repetidamente desde la esquina. El ejemplo modifica Q a mano para demostrar que la política lee la misma tabla. En un experimento, prueba esta variante como política de evaluación mientras entrenas con exploración. Antes de generalizarla, valida índices, forma, dispositivo y compatibilidad del espacio de acciones como hace ε-greedy.

### Del prototipo al paquete

1. **Prueba la pieza desde Python.** Colócala junto a su variante más cercana en `src/uqrl/`. Si el único cambio es cómo eliges acciones, puedes mantener entorno, algoritmo y collector.
2. **Escribe pruebas en la carpeta equivalente de `tests/`.** Incluye el caso mínimo calculable a mano, un batch, entradas inválidas y el comportamiento tras un reinicio. Si hay estado persistente, guárdalo y vuelve a cargarlo.
3. **Conecta el YAML cuando funcione.** Actualmente el archivo admite nombres concretos y el manager importa las clases explícitamente. Para añadir otra política, amplía los campos y nombres válidos en `load_config` y su construcción en `ExperimentManager._run`. Decide qué política evaluar y cómo reconstruirla en el GIF. Para otro entorno revisa además la referencia exacta, las acciones, el criterio de éxito y el renderizado.
4. **Prueba la integración.** Comprueba que el recuento de visitas coincide con los datos de entrenamiento, que la evaluación no altera Q ni el posterior, que ninguna ejecución sobrescribe la anterior y que desactivar UQ sigue funcionando.

```bash
PYTHONPATH=src poetry run python -m pytest -q tests/core tests/experiments
PYTHONPATH=src poetry run python -m pytest -q
```
