# Fase 0 — Auditoría y reconciliación (antes de implementar)

Estado: **Fase 0 completada**. No se ha escrito código de implementación C2ME, no se han ejecutado entrenamientos y no se ha modificado EF-OnTL, configs ni resultados históricos.

---

## 1. Estado actual del repositorio

| Elemento | Valor verificado |
|---|---|
| `HEAD` | `c2cda4df11baa4a399b5ada1a714f3fa4e06c6c4` (`validation of baseline and separation for C2ME`) |
| Rama | `feature/c2me` |
| `git status --porcelain=v1` | **limpio (0 entradas)**; el usuario confirmó en un commit todo el trabajo previo (instrumentación, 10 runs, `analysis/baseline_efontl/`, `design/c2me/`) |
| Antes de este commit | `7c8658b22976421bef21c8494b114b00eb462bbf`, `git_dirty=True` (318 entradas rastreadas) |
| Referencia inmutable | `f0f93dd6c0a1326589e28ade50a3493f3b1b6da3` |
| Configs originales | `experiments/configs/cart-pole_params.json` `sha256=5789d71a5416babfea3c3a0900706c5c0344c5896209071642eeaff8cda55522`; `pacman_params.json` `sha256=13f3be064f7e1848663de814a5fe824cc4215855cf35e2e119c0e390e1ebda6a` (idénticos a los del baseline) |
| Baseline consolidado | `experiments/results/efontl/_index.csv` (10 filas), `episodes_all.csv` (90000), `source_selection_all.csv` (400), `transfer_events_all.csv` (260), `run_summary_all.csv` (10); sin cambios |
| Análisis baseline | `analysis/baseline_efontl/` (5 informes, 15 CSV, 9 PNG + 9 PDF, 2 scripts) |
| Diseño previo | `design/c2me/DISENO_C2ME.md` + 4 `.mmd` |
| Entorno Python | `.venv/bin/python` (`numpy`, `pandas`, `scipy`, `torch`, `matplotlib`, `seaborn`); **`pytest` NO instalado**, sin directorio `tests/` |

**Conclusión**: el punto de partida es un árbol limpio y reproducible; el baseline E0 ya está disponible y debe reutilizarse sin reentrenar.

---

## 2. Arquitectura existente (verificada en código)

### 2.1 Núcleo EF-OnTL a preservar

| Responsabilidad | Archivo y líneas verificadas | Contrato observado |
|---|---|---|
| TF | `experiments/run_cartpole.py:350`, `experiments/run_pacman.py:353` | `episode % TRANSFER_FREQUENCY == 0 and episode > 0`, `transfer_frequency=200`, `ep_start_sharing=600` |
| SS | `src/transfer_methods/efontl/transferCoreEngine.py:56-107` | `select_teacher(mode="avg_uncertainty")` → `argmin_j transfer_buffers[j].get_avg_uncertainty()`, solo si `p.episode >= ep_start_sharing` |
| TCS | `transferCoreEngine.py:119-123,142-147` | `filter_delta_confidence` = `u_source - estimate_uncertainty(target_estimator, batch)`; ordena ascendente y toma `B = min(5000, len(buffer))` |
| Ejecución | `transferCoreEngine.py:146` → `agents/dueling_network.py:434-452` | `target.learn_from_samples(batch)` espera `batch_t[:5] = [s,a,r,s',done]` |
| Actualización | `agents/dueling_network.py:361-393` | `observe` / `train` del Dueling DDQN |
| Buffer | `src/transfer_methods/efontl/transferBuffer.py:6-55` | `push(s,a,r,s',terminal,uncertainty)` → lista de 6 elementos; `get_sars()` devuelve `[s,a,r,s']`; `get_all_uncertainties()` y `get_avg_uncertainty()` |
| Incertidumbre | `src/transfer_methods/efontl/SARSrnd.py:38-133` | **RND**: `MSE(pred_net(x), rnd_net(x))` sobre `concat(s,a,r,s')`. Alta = rara/no familiar; baja = familiar/consolidada |
| Observer | `experiments/metrics/observer.py`, `experiments/metrics/schemas.py` | Esquemas fijos de 13/12/16/11/9 columnas; `method="EF-OnTL"` |

### 2.2 Andamiaje C2ME existente (verificación del bug documentado)

`src/c2me/protocol.py` **confirma exactamente** el problema (líneas ya verificadas, no asumidas):

- `src/c2me/protocol.py:36-70`: primera definición de `NoTransferProtocol.exchange` con flujo completo.
- `src/c2me/protocol.py:72-73`: **segunda definición de `exchange` que devuelve `[]`**, sombreando y anulando la anterior.
- `src/c2me/protocol.py:95-133`: `C2MEProtocol.exchange` llama `method.select_source`, `method.select_payload` y `target.learn_from_samples(payload)`: **posee TF/SS/TCS/entrega**, inversión respecto a la separación obligatoria.
- `src/c2me/coordinator.py:11-17,46-67`: `build_protocol` y `TransferCoordinator.maybe_transfer` delegan en `protocol.exchange`, reproduciendo la inversión.
- `src/transfer_methods/base.py:8-19,34-49`: `TransferContext`/`TransferMethod` ya desacoplan contexto de método y son reutilizables sin modificación.
- `src/transfer_methods/efontl/method.py`: wrapper de `EFOnTLMethod` con `select_source`/`select_payload`; no importado por los entrypoints.

**Acción Fase 1/3**: corregir `protocol.py` (eliminar duplicado, quitar entrega y selección de `C2MEProtocol`) y `coordinator.py`, sin tocar `src/transfer_methods/efontl/`.

### 2.3 Puntos reales de integración

1. **Captura de trayectoria**: el bucle original no expone la lista de transiciones del episodio al final; el runner aislado de Fase 3 capturará `(s,a,r,s',done,u)` de cada paso **en memoria local** y publicará el `ExperienceEnvelope` al final del episodio, sin alterar los entrypoints.
2. **Aplicación de candidatos**: único punto de acoplamiento = `transfer_buffers[i]` antes de `select_teacher` (`run_cartpole.py:362` / `run_pacman.py:366`), materializando listas de 6 elementos con `uncertainty` anotada por el estimador `UE` del dueño del buffer (misma escala que el baseline).
3. **Observabilidad**: reutilizar `EfotlObserver` para aprendizaje/transferencia (esquemas inmutables) y escribir telemetría C2ME en un directorio y esquema nuevos (`experiments/results/c2me/`), con `experiment_id`, `encoder`, `counts`, `similarity`, `latency`, `messages`, `bytes`.

---

## 3. Componentes pendientes y divergencias detectadas

### 3.1 Divergencias entre `DISENO_C2ME.md` y los nuevos requisitos (reconciliadas en Fase 0)

| # | Diseño anterior | Requisito actual | Reconciliación |
|---|---|---|---|
| D-01 | `Expert` solo si `R̄ ≥ θ_R` (§3.1/§6) | **Todas** las experiencias se publican independientemente de recompensa/éxito (§4.1, §6) | `θ_R` deja de ser compuerta de publicación y pasa a ser **compuerta de consolidación**. Publicación universal, idempotente, asíncrona. |
| D-02 | `θ_U` aplicado a `Ū_i = transfer_buffer.get_avg_uncertainty()` (§3.3) | La incertidumbre del Novice debe ser **independiente** de la usada en SS de EF-OnTL (§7) | Se define `U_C2ME` propio del Mentor (novedad contextual: `1 - f_MoF` combinada con `1 - max_sim` del encoder), con `θ_U = Q₀.₇₅` sobre la cohorte de `U_C2ME`. `UE` de EF-OnTL no se reutiliza para activar Novice. |
| D-03 |Sin cola asíncrona definida | Publicación asíncrona con cola, IDs, ACK, reintentos, duplicados, sin bloquear al agente (§6) | `queue.Queue` + worker Mentor, `put_nowait` no bloqueante, ACK/NACK por `experience_id`, reintentos y dead-letter; **drenaje determinista en el checkpoint de transferencia** para preservar comparabilidad por semilla (decisión F0-D1). |
| D-04 | 4 brazos + `shadow` + `volume_control` | Matriz E0–E5 (§10) | E0 = baseline existente; E1–E3 = encoders; E4 = ablación de persistencia; E5 = recuperación aleatoria (subsume `volume_control`; `shadow` queda como modo de prueba/telemetría, no brazo). |

### 3.2 Dirección de la incertidumbre (verificación obligatoria §7)

- `UE` es RND: **alta incertidumbre = transición poco visitada**, **baja incertidumbre = familiar**.
- `select_teacher(avg_uncertainty)` elige la **menor** incertidumbre media (agente más familiar), rango de incertidumbre = 1 en `60/60` eventos del baseline.
- `θ_R = max(r_floor, Q₀.₇₅)` y `θ_U = Q₀.₇₅` se aplican sobre **poblaciones distintas**: `θ_R` sobre `R̄_i(e;20)` de los 5 agentes del entorno; `θ_U` sobre `U_C2ME` de los 5 agentes del entorno, con dirección `≥ θ_U` (cuartil superior de novedad).
- Documentación requerida en implementación: fuente de cuantiles (cohorte intra-run del mismo `env_id` y `episode`), frecuencia (cada episodio, actualización incremental), outliers (percentiles robustos, sin recorte de recompensas), muestras insuficientes (`n < 5` → `θ` desactivado y sin consolidación/consulta), leakage (nunca usar recompensas ni métricas de evaluación futuras; `Q₀.₇₅` solo con HISTÓRICO hasta `e`).

### 3.3 Componentes pendientes por fase

- **Fase 1**: `roles.py`, `data_model.py`, `comms.py` (cola/ACK/reintentos), `memory_familiarity.py`, `memory_cortical.py` (`Episodic` + `Abstract`), `consolidation.py`, `retrieval.py`, `mentor.py`, `adapter.py`, `telemetry.py`, tests unitarios (`unittest`, sin dependencias nuevas).
- **Fase 2**: `encoders/base.py` + `hrr.py`, `snn.py`, `mlp.py`, `registry.py`; tests de interfaz, similitud, persistencia y separación contextual.
- **Fase 3**: corrección de `src/c2me/protocol.py`/`coordinator.py` y `experiments/c2me_runner.py` aislado; regresión E0 sin C2ME.
- **Fase 4**: E4 y E5 con aislamiento verificable de un solo factor.
- **Fase 5**: unitarios + integración + regresión + smoke (`episodios` reducidos, semillas 7/42) + piloto.
- **Fases 6–7**: ejecución E0–E5, consolidación y análisis RQ1–RQ3.

---

## 4. Riesgos técnicos

| Riesgo | Impacto | Mitigación propuesta |
|---|---|---|
| **Volumen de trayectorias**: ~1.15M transiciones/run en CartPole y ~5.15M en MsPacman (5 agentes × 1800 eps); MsPacman usa `obs_type="ram"` | Memoria RAM y coste de codificación | Presupuesto de almacenamiento **constante entre E1–E3/E5** (ring buffer / cap de `EpisodicMemory` por `env_id`, p. ej. `max_transitions` configurable) y métrica `index_size`/`bytes`; decidir valor en piloto (F0-D2) |
| **Efecto indirecto en SS** por curaduría de `transfer_buffers` | `get_avg_uncertainty()` puede desplazar al teacher aunque el código de SS no cambie | `UE` nativa del dueño del buffer, cuota `ρ` acotada, telemetría `source_uncertainty` pre/post curaduría, E5 como control |
| **No determinismo asíncrono** | Dificulta comparación pareada por semilla | `put_nowait` no bloqueante + drenaje en checkpoint de transferencia antes de `select_teacher`; registro de orden de recepción |
| **Leakage de umbrales** | Infla resultados | `θ_R`/`θ_U` calculados solo con histórico `≤ e` y mismos `env_id`; sin uso de `source_recent_reward` ni `source_rank` (eval-only) en decisión |
| **E4 con pool desigual** | Ablación de persistencia confundida con volumen | Definición operacional explícita (§6) e igualación del presupuesto de candidatos `k`; reportar `eligible_pool_size` |
| **Ausencia de `pytest`** | Bloqueo de pruebas | Usar `unittest` de stdlib (`python -m unittest discover -s tests`), sin instalar dependencias |
| **Sobrescritura de artefactos históricos** | Violación de restricción 4/12 | Salidas dentro de `experiments/results/c2me/<experiment_id>/<env>/seed<N>/<run_id>/`; baselines en `experiments/results/efontl/` solo lectura |
| **Overhead de encoders** | Comparación RQ3 sesgada | Registrar `encode_ms`, `retrieve_ms`, `encoder_params`, `memory_mb` desde el primer piloto; mismos contextos/experiencias/presupuesto |

---

## 5. Plan de implementación (secuencial, con puertas)

| Fase | Puerta de entrada | Salida verificable |
|---|---|---|
| 0 | — | Este informe + diseño actualizado; **sin código** |
| 1 | Aprobación F0 | C2ME núcleo + `unittest` unitarios Verdes |
| 2 | F1 verde | HRR/SNN/MLP mismos métodos + tests de interfaz/separación |
| 3 | F2 verde | `protocol.py` corregido + `cme_runner.py`; regresión E0 exacta vs baseline |
| 4 | F3 verde | E4/E5 con test de "solo una característica cambiada" |
| 5 | F4 verde | Smoke tests + piloto (semillas 7,42; episodios reducidos) validado |
| 6 | F5 verde | E0–E5 definitivos (E0 reutilizado; E1–E5 nuevos), secuenciales, con manifiesto por run |
| 7 | F6 completo | CSV consolidados, figuras, RQ1–RQ3, ablaciones y reproducibilidad |

---

## 6. Matriz experimental definitiva (E0–E5) y reconciliación

| ID | Configuración | Factor aislado | Estado |
|---|---|---|---|
| **E0** | EF-OnTL original | Referencia inmutable | **Disponible** (10 runs; no reentrenar) |
| **E1** | EF-OnTL + C2ME-HRR | Encoder HRR | Pendiente |
| **E2** | EF-OnTL + C2ME-SNN | Encoder SNN | Pendiente |
| **E3** | EF-OnTL + C2ME-MLP | Encoder MLP | Pendiente |
| **E4** | EF-OnTL + C2ME **sin memoria persistente** | Persistencia de memoria entre episodios | Pendiente (definición operacional abajo) |
| **E5** | EF-OnTL + C2ME con **recuperación aleatoria** | Relevancia contextual del ranking | Pendiente |

**Reconciliación de `shadow` y `volume_control` del diseño anterior**:

- `volume_control` (idéntico volumen de experiencias extra sin relevancia) **está cubierto por E5**: E5 mantiene el mismo pool elegible, el mismo número `k` de candidatos, el mismo presupuesto de comunicación y la misma interfaz EF-OnTL; cambia únicamente la regla de recuperación (uniforme aleatoria reproducible frente a ranking contextual). Por tanto no se añade un brazo nuevo.
- `shadow` (C2ME observa/recupera sin materializar) **no aporta un factor nuevo** frente a E0 para RQ1–RQ3 y se conserva como **modo de verificación de integración/telemetría** en Fase 3/5, no como brazo experimental.
- No se añaden experimentos adicionales.

**Definición operacional de E4**: al inicio de cada episodio se vacían `MoF`, `EpisodicMemory` y `AbstractKnowledge` (persistencia **entre episodios = OFF**); durante el episodio el Mentor procesa las publicaciones y responde consultas usando solo el estado del episodio actual. Se conservan: `transfer_buffers` originales, parámetros EF-OnTL y la funcionalidad mínima de transferencia. Se desactiva: todo estado C2ME de episodios previos y la persistencia en disco. Para igualar presupuesto de comunicación, el adaptador completa hasta `k` candidatos desde el conjunto elegible del episodio actual y se reporta `eligible_pool_size`. E4 usa el encoder por defecto (HRR, F0-D3) para no introducir un segundo factor frente a E1.

**Parámetros comunes (inmutables)**: `1800` episodios, `5` agentes, `TF=200`, `ep_start_sharing=600`, `B=5000`, semillas `{7,21,42,84,123}`, `CartPole-v1` y `ALE/MsPacman-v5`, CPU, configs originales sin cambios.

**Umbrales pre-registrados para RQ2** (antes de ejecuciones definitivas, sobre media móvil de 20 episodios por agente; censura en 1800 si no se alcanza):

| Entorno | Umbral primario `R*` | Umbral secundario (sensibilidad) | Justificación baseline |
|---|---|---|---|
| `CartPole-v1` | `475` (95% del máximo 500) | `300` | `last200=396.37`; seeds 7/21 alcanzan 500, seed 84=308.20 |
| `ALE/MsPacman-v5` | `450` | `400` | `last200=400.25`; `Q75=470`, mejor seed final 538 |

Métricas RQ1: `last200_reward`, `AUC` (trapecio sobre media móvil 20, promedio de 5 agentes), `cumulative_reward`.
Métricas RQ2: `episodes_to_threshold`, `interactions_to_threshold` (`environment_steps` acumulados), `AUC`.
Métricas RQ3: `last200_reward`, `AUC`, `episodes_to_threshold`, `encode_ms`, `retrieve_ms`, `encoder_params`, `memory_mb`.
E4/E5: interpretación de ablaciones y control.

---

## 7. Criterios de aceptación

1. **Integridad**: `git diff f0f93dd6 -- src/transfer_methods/efontl/ agents/dueling_network.py experiments/run_cartpole.py experiments/run_pacman.py experiments/configs/cart-pole_params.json experiments/configs/pacman_params.json experiments/results/efontl/` no muestra cambios funcionales nuevos; hashes de configs y CSV consolidados idénticos a Fase 0.
2. **Corrección del bug**: `src/c2me/protocol.py` sin `exchange` duplicado y sin `learn_from_samples`/`select_source`/`select_payload`; `C2MEProtocol` actúa solo como servicio de conocimiento; tests que lo verifiquen.
3. **Interfaz**: los 3 encoders cumplen `encode_context`, `encode_experience`, `similarity`, `update`, `save`, `load`, reciben la misma información y metadatos, y rechazan `env_id` incompatible en recuperación.
4. **Publicación**: 100% de episodios publicados (éxito y fracaso), sin pérdidas por duplicado, ACK por `experience_id`, reintentos registrados, cola no bloqueante, sin descarte por `θ_R`.
5. **Separación**: tests de regresión demuestran que `TF`, `SS`, `TCS` y `learn_from_samples` se invocan con los mismos argumentos y orden que E0 cuando `c2me.enabled=false` (diferencia nula en CSV de transferencia para `(env, seed)`).
6. **Aislamiento E4/E5**: tests unitarios/integración verifican que E4 cambia solo persistencia y E5 cambia solo el mecanismo de recuperación (mismo `k`, presupuesto, pool e interfaz).
7. **Trazabilidad**: cada run produce directorio independiente con `manifest.json` que incluye `experiment_id`, `environment`, `seed`, `encoder`, `config_hash`, `commit`, `branch`, `git_status`, parámetros de memoria, umbrales, contadores (publicadas/almacenadas/consolidadas/consultas/recuperadas), estadísticas de similitud, tiempos, mensajes, bytes y métricas de aprendizaje.
8. **Estadística**: comparaciones pareadas por `(env, seed)`, bootstrap `B=10000`, IC 95%, tamaños del efecto, corrección de Holm, CartPole y MsPacman separados; sin concluir sin evidencia.
9. **Puertas**: ningún entrenamiento completo antes de superar unitarios, integración, regresión, smoke y piloto.

---

## 8. Decisiones pendientes de aprobación antes de Fase 1

| ID | Decisión | Recomendación |
|---|---|---|
| **F0-D1** | Publicación asíncrona con `put_nowait` + worker y **drenaje determinista en el checkpoint de transferencia** (vs orden puramente concurrente) | Aprobar (preserva comparabilidad pareada) |
| **F0-D2** | Presupuesto de almacenamiento C2ME constante (cap/ring de `EpisodicMemory` por `env_id`) a calibrar en piloto | Aprobar; fijar valor tras medir en smoke |
| **F0-D3** | `U_C2ME` independiente de `UE` de EF-OnTL (`1 - f_MoF` + novedad del encoder) para activar Novice; `θ_R` pasa a compuerta de consolidación | Aprobar |
| **F0-D4** | Definición operacional de E4 (reset de memoria entre episodios, igualación de presupuesto `k`) y E5 (recuperación aleatoria del mismo pool); `shadow` como modo de test | Aprobar |
| **F0-D5** | Pruebas con `unittest` de stdlib (sin instalar `pytest`) y corrección de `src/c2me/protocol.py`/`coordinator.py` en Fase 3 | Aprobar |

**Estado**: Fase 0 entregada. Se detiene aquí; se espera aprobación explícita para iniciar la Fase 1 (implementación de C2ME).
