# Interpretación de los resultados en FrozenLake

[Volver al inicio](../README.md) · [Guía de implementación](README.md) · [Ejemplo completo](../examples/frozen_lake/README.md) · [Barrido de learning rate](../examples/frozen_lake/lr_sweep.md)

Este documento interpreta dos rondas de experimentos en el mapa resbaladizo de 4×4. Ambas comparan las mismas dos arquitecturas:

| Política | Configuración | Papel del posterior de Dirichlet |
| --- | --- | --- |
| Separate | [experiment_separate.yaml](../examples/frozen_lake/experiment_separate.yaml) | ε-greedy con ε = 0,2 elige las acciones. El estimador solo observa y reporta. |
| Optimista | [experiment_uncertainty_aware.yaml](../examples/frozen_lake/experiment_uncertainty_aware.yaml) | `OptimisticPolicy` elige $\arg\max_a Q(s,a)+\beta u(s,a)$ con bonus `epistemic`, β = 1 y ε = 0. |

Las dos usan Q-learning tabular con γ = 0,99, 50 000 frames de entrenamiento, un prior de Dirichlet de 1,0 y una evaluación greedy cada 1 000 frames.

## Resumen

1. **Con seis semillas y lr = 0,5 parecía que la política optimista era mejor** (0,60 frente a 0,40 de éxito final). Con 20 semillas y cinco learning rates, esa ventaja solo aparece en lr = 0,5, y no es significativa (p = 0,22).
2. **Con lr entre 0,05 y 0,2, ε-greedy gana con claridad**: entre 0,65 y 0,71 de éxito exacto, frente a entre 0,37 y 0,51. Comparando cada política con su mejor learning rate, separate gana por 0,16 (p < 0,001). El óptimo es 0,74.
3. **La política optimista se compromete demasiado pronto.** El bonus epistémico es pequeño frente a la escala de Q y se agota antes de que la recompensa se propague. Después la política deja de probar las demás acciones y sus Q se quedan cerca de 0.
4. **La estabilidad de la política optimista no es convergencia**, sino falta de exploración. La inestabilidad de ε-greedy con lr = 0,5 tampoco es falta de aprendizaje: es ruido de la tasa de aprendizaje.
5. **Las métricas de incertidumbre sobre un único par (s, a) no sirven para comparar políticas.** Además, con pocas visitas el error de transición está dominado por el sesgo del prior.

## Cómo se mide el éxito

`success_rate` se estima con 100 episodios. Su error estándar ronda 0,05, y un único checkpoint puede engañar. Para la interpretación se usa una medida sin ruido. Para cada tabla Q guardada en `history.pt`, la política greedy se evalúa de forma exacta con la dinámica real ([`frozen_lake_transitions`](../src/uqrl/evaluation/references/exact.py)). El resultado es la probabilidad de llegar a la meta desde la salida en 100 pasos o menos. Los empates se reparten de forma uniforme, igual que en `EpsilonGreedyPolicy`.

La referencia es la política greedy de $Q^*$ obtenida por iteración de valor con γ = 0,99. Llega a la meta con probabilidad **0,740** y su valor descontado en la salida es $V^*(s_0)=0{,}542$. En promedio, la estimación con 100 episodios coincide con el valor exacto con un error menor que 0,01.

## Primera comparación: seis semillas con lr = 0,5

| | Separate | Optimista |
| --- | --- | --- |
| Éxito final (media ± sd) | 0,40 ± 0,20 | 0,60 ± 0,12 |
| Media de los últimos 10 checkpoints | 0,43 | 0,58 |
| Mejor checkpoint por semilla | 0,66–0,83 | 0,47–0,77 |
| Éxito a los 5 000 frames | 0,58 ± 0,04 | 0,36 ± 0,20 |
| Duración media del episodio | 41 | 54 |

Separate aprendía antes y alcanzaba picos más altos, pero su política greedy cambiaba en casi todos los checkpoints. La optimista era más lenta al principio y después apenas cambiaba. Las Q finales ya mostraban la causa. Por ejemplo, la semilla 42 tenía $Q(s_0)=[0{,}00;\ 0{,}00;\ 0{,}49;\ 0{,}00]$ con unas 155 visitas en cada acción descartada. Esas visitas ocurrieron antes de que llegara ninguna recompensa, y las acciones no se volvieron a probar.

Esta ronda tenía dos problemas: pocas semillas y un único learning rate. El barrido siguiente resuelve ambos.

## Barrido de learning rate

Son 200 corridas: 5 learning rates × 2 políticas × 20 semillas (las seis originales y las semillas 1–14). Las seis semillas originales con lr = 0,5 reproducen exactamente la primera comparación. La configuración completa está en [lr_sweep.md](../examples/frozen_lake/lr_sweep.md).

Las cifras son medias sobre 20 semillas. «Óptima» es la fracción de semillas cuya política final es óptima en los 11 estados no terminales. «Cambios» cuenta cuántos de los últimos 10 checkpoints modifican la política greedy. «Pares raros» son los pares (s, a) no terminales, de 44, con menos de 100 visitas al final del entrenamiento.

| lr | Política | Éxito exacto final [IC 95 %] | Mejor checkpoint | Óptima | Cambios | Pares raros | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0,01 | separate | 0,14 [0,11; 0,17] | 0,14 | 0 % | 0,3 | 16,0 | |
| 0,01 | optimista | 0,17 [0,13; 0,21] | 0,32 | 0 % | 0,2 | 8,7 | 0,34 |
| 0,05 | separate | **0,70** [0,66; 0,73] | 0,70 | 15 % | 1,5 | 11,9 | |
| 0,05 | optimista | 0,37 [0,30; 0,45] | 0,39 | 0 % | 0,3 | 17,5 | < 0,001 |
| 0,1 | separate | **0,71** [0,69; 0,73] | 0,74 | 50 % | 4,3 | 9,3 | |
| 0,1 | optimista | 0,46 [0,40; 0,51] | 0,47 | 0 % | 0,5 | 20,5 | < 0,001 |
| 0,2 | separate | 0,65 [0,61; 0,69] | 0,74 | 45 % | 7,7 | 7,4 | |
| 0,2 | optimista | 0,51 [0,45; 0,56] | 0,52 | 0 % | 1,3 | 22,5 | < 0,001 |
| 0,5 | separate | 0,46 [0,35; 0,57] | 0,74 | 15 % | 9,4 | 4,3 | |
| 0,5 | optimista | 0,55 [0,47; 0,62] | 0,62 | 20 % | 3,7 | 21,9 | 0,22 |

El valor p es un test de permutación sobre el éxito exacto final, optimista frente a separate con el mismo learning rate.

![Éxito exacto final según el learning rate](../examples/frozen_lake/assets/lr_sweep/final_success_vs_lr.png)

![Curvas de aprendizaje para cada learning rate](../examples/frozen_lake/assets/lr_sweep/learning_curves_by_lr.png)

![Estabilidad, sesgo del valor y cobertura según el learning rate](../examples/frozen_lake/assets/lr_sweep/stability_bias_coverage.png)

## Interpretación

### ε-greedy tiene una zona óptima en lr ≈ 0,05–0,1

- **lr = 0,01 es demasiado lento.** Tras 50 000 frames, $\max_a Q(s_0,a)$ sigue unos 0,46 por debajo de $V^*(s_0)$, y ninguna semilla llega al 90 % del óptimo.
- **lr = 0,05–0,1 funciona bien.** El éxito final está entre 0,70 y 0,71, muy cerca de 0,74. Con lr = 0,1, la mitad de las políticas finales son exactamente óptimas, 17 de 20 semillas superan 0,67 y el valor en $s_0$ casi no tiene sesgo (+0,01). La mediana de frames hasta alcanzar el 90 % del óptimo es de 37 500 con lr = 0,05 y de 18 500 con lr = 0,1.
- **lr = 0,2–0,5 aprende más rápido pero no se asienta.** Con lr = 0,5, cada actualización mueve Q la mitad del error temporal. En hielo resbaladizo ese ruido supera la diferencia entre acciones: en la semilla 42 de la primera ronda, $Q(s_0)=[0{,}58;\ 0{,}58;\ 0{,}58;\ 0{,}57]$. La política greedy cambia en 9,4 de cada 10 checkpoints. El mejor checkpoint de todas las semillas toca 0,74, pero el éxito del último va de 0,00 a 0,74.

La métrica de cambios exagera algo la inestabilidad. En $s_6$, IZQUIERDA y DERECHA empatan exactamente en $Q^*$ porque ambas llevan a {agujero, $s_2$, $s_{10}$}, de modo que pasar de una a otra cuenta como cambio sin coste. Por eso con lr = 0,1 hay 4,3 cambios y aun así el éxito se mantiene estable.

### La política optimista se compromete pronto

Con cualquier learning rate, la política optimista deja de cambiar y deja unos 20 de los 44 pares no terminales con menos de 100 visitas. Pocas corridas alcanzan el 90 % del óptimo: 0, 1, 1, 3 y 8 de 20 semillas, de lr = 0,01 a 0,5. Solo con lr = 0,5 hay alguna política final óptima. El resultado depende mucho de la semilla: con lr = 0,1 va de 0,16 a 0,64.

El mecanismo se deduce de la escala del bonus:

1. Una acción nunca probada tiene un posterior Dirichlet(1, …, 1) sobre 16 destinos. Su término epistémico es
   $$u = H(\mathbb E[p]) - \mathbb E[H(p)] = \ln 16 - \bigl(\psi(17)-\psi(2)\bigr) \approx 0{,}39 \text{ nats},$$
   el valor que registra `metrics.csv` en el frame 0. Es el bonus más alto que puede recibir una acción. Después decrece aproximadamente como $1/n$: en todas las corridas, $n\cdot u$ está entre 5,9 y 6,5. Un bonus por conteo decrecería como $1/\sqrt n$.
2. Q empieza en 0 y la recompensa es escasa. Al principio todas las acciones empatan en Q, y el bonus reparte visitas cuando todavía no se sabe nada sobre el valor.
3. En cuanto la Q de una acción supera los bonus restantes, las demás no se vuelven a elegir, porque ε = 0. Su Q se queda cerca de 0 y nunca se corrige.

El estado inicial lo muestra con claridad. La acción óptima en $s_0$ es IZQUIERDA. Solo entre un 15 % y un 40 % de las corridas optimistas terminan eligiéndola, frente a entre el 95 % y el 100 % de separate con lr = 0,05–0,1. Las corridas optimistas que eligen otra acción rinden menos: con lr = 0,1, la media es 0,63 con IZQUIERDA y entre 0,24 y 0,50 con las demás.

Cuanto menor es el learning rate, más despacio crece Q y más de este compromiso ocurre antes de conocer ningún valor real. Por eso la curva de la política optimista mejora al subir lr, al contrario que la de ε-greedy. Una lectura plausible de su mejor resultado con lr = 0,5 es que el ruido de Q provoca cambios ocasionales de política (3,7 en los últimos 10 checkpoints, frente a 1,3 o menos con tasas menores). Esos cambios hacen de exploración accidental.

### Por qué el bonus epistémico no guía hacia el valor

El bonus mide la incertidumbre sobre la distribución de transición $P(s'\mid s,a)$. Q-learning nunca usa ese modelo para calcular valores, así que reducir la incertidumbre del modelo no reduce la incertidumbre sobre Q. Aquí la exploración la guía el modelo, no el valor. Además, el bonus queda acotado en 0,39, mientras que $V^*(s_0)=0{,}54$ y las Q cerca de la meta se acercan a 1. Con β = 1 nunca hay suficiente optimismo para superar una diferencia de valor ya establecida.

### Duración de los episodios

En la primera ronda, la política optimista tenía episodios más largos (54 frente a 41 pasos) y más éxito. La política óptima en el mapa resbaladizo avanza despacio y pegada a las paredes. Los episodios cortos de separate con lr = 0,5 reflejan sobre todo caídas tempranas en agujeros.

### Qué miden las métricas de incertidumbre

- **El par seguido depende de la política.** Las figuras `visits`, `epistemic`, `transition_tv` y `transition_kl` usan solo el par $(s_0,\text{ABAJO})$. Con la política optimista, sus visitas dependen de si esa semilla eligió ABAJO en $s_0$. En la primera ronda, las semillas que lo eligieron tenían unas 9 000 visitas y las demás entre 139 y 245. En el barrido, la mediana de la optimista va de 183 a 2 786 visitas según el learning rate. Separate se mantiene entre 1 083 y 1 976 gracias a ε. Por tanto, estas figuras comparan qué acción eligió cada semilla en un estado, no qué política reduce mejor la incertidumbre.
- **El estimador sí se comporta como debe.** Con tres destinos reales equiprobables, el término epistémico escala como $1/n$ y la distancia de variación total aproximadamente como $1/\sqrt n$, sea cual sea la política.
- **Con pocas visitas domina el sesgo del prior.** Con prior 1 sobre 16 destinos, de los que 13 son imposibles, la media posterior asigna $13/(n+16)$ de masa a destinos inexistentes. Con $n\approx150$ eso supone unos 0,076 de distancia de variación total, casi toda la observada (entre 0,08 y 0,10). Con $n\approx2\,000$ baja a 0,006. Ese mismo prior hincha el término epistémico y, por tanto, el bonus.

## Limitaciones

- En el barrido solo cambió el learning rate. β = 1, ε = 0,2, el bonus epistémico, el prior de 1,0 y el presupuesto de 50 000 frames quedaron fijos. Algún otro valor podría cambiar la comparación.
- El éxito exacto mide solo la política greedy final, no el retorno obtenido durante el entrenamiento.
- Hay un único mapa. El compromiso temprano depende de que la recompensa sea escasa y Q empiece en 0.
- Los valores p no están corregidos por comparaciones múltiples. Con p < 0,001 en tres learning rates, la conclusión no cambia.

## Siguientes experimentos

- Para la política optimista: β mayor, bonus `count`, Q inicializada de forma optimista o un ε residual.
- Para separate: un learning rate decreciente que conserve la velocidad de lr alto y la estabilidad de lr bajo.
- Un prior más disperso (por ejemplo, 0,1) o limitado a los destinos alcanzables.
- Métricas de incertidumbre agregadas sobre todos los pares visitados, o ponderadas por visitas, en lugar de un único par.
- Comparar cada política con sus hiperparámetros ajustados por separado, no con una configuración común.
