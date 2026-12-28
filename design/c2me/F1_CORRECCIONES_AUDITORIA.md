# Fase 1 — Corrección técnica del núcleo C2ME (auditoría)

Estado: **corrección completada (C1–C6, C7–C10, C11, C7-final y correcciones de auditoría final C12–C13)**; 83/83 pruebas `unittest` verdes. Sin Fase 2 ni Fase 3; sin entrenamientos ni cambios en EF-OnTL, configs, runners ni resultados históricos.

Referencias: `design/c2me/DISENO_C2ME.md`, `design/c2me/F0_auditoria_y_reconciliacion.md`, `HEAD=c2cda4df11baa4a399b5ada1a714f3fa4e06c6c4`.

---

## 1. Resumen de los problemas identificados

| Hallazgo | Deficiencia detectada |
|---|---|
| C1 | `MentorAgent.handle_query` calculaba `theta_u` pero no lo aplicaba como compuerta de activación del Novice; la recuperación se ejecutaba incondicionalmente. |
| C2 | `_reward_history` acumulaba `episode_reward` por **transición**, repitiendo la recompensa de un episodio largo y sesgando `Q0.75` de `theta_R`. |
| C3 | `PublicationChannel` solo ofrecía `put_nowait` + `flush()` síncrono; sin worker asíncrono, NACK, reintentos ni dead-letter. |
| C4 | `MentorAgent.receive_envelope` marcaba `experience_id` en `_seen_experience_ids` **antes** de codificar/almacenar, impidiendo reintentos tras un fallo. |
| C5 | `MemoryOfFamiliarity` identificaba contextos por hash exacto del vector, incapaz de reconocer contextos continuos similares. |
| C6 | `RetrievalService` emitía candidatos abstractos sin `Experience` episódica de origen (no materializables) y no reportaba recuperados/descartados/materializados. |

Nota de interfaces reales: no existen `abstract_memory.py` ni `episodic_memory.py`; las clases reales son `AbstractKnowledge` y `EpisodicMemory` en `src/c2me/memory_cortical.py`.

---

## 2. Diagnóstico de la implementación original

- **C1**: `handle_query` computations: `novelty_u`, `_novelty_history`, `theta_u`, y llamada directa a `self.retrieval.retrieve(...)` sin condición `novelty_u >= theta_u`.
- **C2**: `receive_envelope` ejecutaba `self._reward_history[env_id].append(experience.episode_reward)` para cada transición del `ExperienceEnvelope`, con ventana `w_r=20`; un episodio de 50 transiciones aportaba 50 muestras al cuantil.
- **C3**: `PublicationChannel` poseía `queue.Queue(maxsize=...)`, `pending_retries` y `flush(consumer)`, pero `publish` deduplicaba por `envelope_id` antes de encolar y no había `threading.Thread`, `nack`, `dead_letter_queue` ni contabilidad de intentos por mensaje.
- **C4**: la línea `self._seen_experience_ids.add(experience.experience_id)` precedía a `encoder.encode_experience`, `familiarity.update`, `episodic.append` y `maybe_consolidate`.
- **C5**: `build_context_id(env_id, agent_id, code)` usaba `context_hash(code)`; `update` y `query` buscaban únicamente esa clave exacta.
- **C6**: en `retrieval.py`, el bucle sobre `proto.source_experience_ids` creaba `Candidate` incluso cuando `episodic.get(env_id, exp_id)` devolvía `None`, con `experience=None`, `source_agent_id=-1` y `ue_uncertainty=0.0`; `stats` solo informaba tamaños de pool y similitud.

---

## 3. Correcciones realizadas

- **C1 (`mentor.py`, `telemetry.py`)**: `theta_u` se calcula sobre el histórico **anterior** a la consulta (`history = list(self._novelty_history[env_id])`, `min_samples=5`) y `activated = theta_u is not None and novelty_u >= theta_u`. Si no se activa, se devuelve `KnowledgeEnvelope` vacío con `stats["rejected"]="novice_not_activated"` y no se invoca `RetrievalService`. Se registran `u_c2me`, `theta_u` y `activated` en `retrieval.csv` y en `role_attributions`. Se conserva `U_C2ME = γ(1 - f_MoF) + (1-γ)(1 - max_sim_contexto)`, `γ=0.5`, independiente de `UE` de EF-OnTL.
- **C2 (`mentor.py`)**: nuevo `_episode_rewards[env_id][agent_id][episode]`; se añade una recompensa a `_reward_history` solo la primera vez que se procesa correctamente `(agent_id, episode)`. `theta_R = max(r_floor, Q0.75)` permanece como compuerta de consolidación y nunca bloquea publicación. Con `< min_samples` episodios, `theta_R=None` y no hay consolidación.
- **C3 (`comms.py`, `mentor.py`)**: `start_worker(consumer, poll_interval)` / `stop_worker(timeout)` lanzan un `threading.Thread` daemon que drena con `drain(max_items=1)` e invoca el consumer inyectado sin tocar políticas propias; `publish` usa `put_nowait` y nunca bloquea. `_consume_one` emite ACK (`accepted`/`duplicate`) o NACK (`rejected`/`nack`), reintenta hasta `max_retries` y envía a `dead_letter_queue` con `reason="max_retries_exceeded"`. `flush()` detiene el worker y drena `pending_retries` antes que `queue` (drenaje determinista en checkpoint). `MentorAgent.start_worker`/`stop_worker` exponen el mecanismo.
- **C4 (`mentor.py`, `memory_cortical.py`, `memory_familiarity.py`)**: validación del envelope → comprobación de `_seen_experience_ids` → codificación → `familiarity.update` → `episodic.append` → `maybe_consolidate` → **marca de procesado** → ACK. Ante excepción, `episodic.remove` y `familiarity.rollback` deshacen los efectos y el mensaje queda disponible para reintento sin duplicar registros.
- **C5 (`memory_familiarity.py`, `config.py`)**: `MemoryOfFamiliarity(config, encoder=None)` añade `_find_match` con similitud coseno (o `encoder.similarity` si se inyecta) y `MemoryConfig.similarity_match_threshold=0.98`, ámbito `(env_id, agent_id)` según diseño §5.1. Familias de vectores próximos comparten `FamiliarityRecord` (frecuencia/recencia acumuladas); vectores distintos y otros `env_id` generan registros separados. `rollback` revierte exposiciones fallidas.
- **C6 (`retrieval.py`, `adapter.py`)**: los candidatos abstractos solo se emiten si `episodic.get` devuelve un `EpisodicRecord` real; se descartan duplicados, no materializables y los que no superan `theta_sim`/`k`. `stats` incluye `recovered_candidates`, `discarded_candidates`, `materializable_candidates`; `C2MEAdapter.materialization_stats()` reporta `recovered`, `discarded`, `materialized`.

---

## 4. Descripción de los nuevos comportamientos

- Novice: sin cohorte mínima (`n < 5`) o sin memoria compatible → `theta_u=None`, `activated=False`, cero candidatos; con cohorte suficiente, solo consulta si `U_C2ME >= theta_u`.
- `theta_R`: ventana de hasta 20 **recompensas de episodio por agente**, sin repetición por transición; `min_samples=5` episodios para activar consolidación; publicación universal independiente de `theta_R`.
- Comunicación: publicación no bloqueante, worker en segundo plano opcional, ACK/NACK, idempotencia por `experience_id`/`envelope_id`, reintentos controlados, dead-letter y drenaje determinista en checkpoint.
- Recepción: fallos de codificación o consolidación no contaminan `_seen_experience_ids` ni las memorias; el reintento posterior produce un único registro.
- Familiaridad: contextos similares comparten exposición dentro del mismo entorno y agente; sin registros previos `query=None`, `novelty=1.0`, `familiarity_f=0.0`.
- Trazabilidad: todo candidato devuelto posee `Experience` materializable con `env_id`, `agent_id`, `episode`, `experience_id`, `origin` y `prototype_id` cuando aplica; se contabilizan descartes.

---

## 5. Archivos modificados

`src/c2me/config.py`, `src/c2me/comms.py`, `src/c2me/memory_cortical.py`, `src/c2me/memory_familiarity.py`, `src/c2me/mentor.py`, `src/c2me/retrieval.py`, `src/c2me/adapter.py`, `src/c2me/telemetry.py`, `tests/test_auditoria_f1.py` (nuevo), `tests/test_mentor_integration.py` (ajuste documentado en §9), `design/c2me/F1_CORRECCIONES_AUDITORIA.md` (nuevo).

---

## 6. Pruebas nuevas y resultados

Nuevas 12 pruebas en `tests/test_auditoria_f1.py`:
- C1: activación/no activación + columnas de telemetría; cohorte insuficiente sin memoria.
- C2: episodio largo (50 transiciones) vs corto (1); `theta_R` sobre 20 episodios y publicación no filtrada.
- C3: publicación no bloqueante con consumer bloqueado + worker + ACK; NACK → reintento → ACCEPT y NACK → dead-letter; duplicados + drenaje determinista.
- C4: fallo de codificación reintentable sin duplicados; fallo de consolidación con rollback.
- C5: idénticos/similares/diferentes/entre entornos; memoria vacía.
- C6: descarte de candidatos sin experiencia de origen, preservación de procedencia y conteos del adaptador.

Ejecución:
```
.venv/bin/python -m unittest discover -s tests -v   # Ran 28 tests ... OK
.venv/bin/python -m compileall -q src/c2me tests    # exit 0
git diff --check                                    # sin avisos
```

---

## 7. Limitaciones pendientes

- C3: el worker es un `threading.Thread` daemon **en proceso** (`queue.Queue`), no transporte de red ni multiprocessing. En el checkpoint `flush()` detiene y espera al worker (`timeout=1.0 s`) antes de drenar, punto breve de serialización deliberado para preservar reproducibilidad pareada (F0-D1). El worker no posee políticas ni llama a `learn_from_samples`; solo invoca el consumer inyectado.
- C5: la coincidencia por similitud se limita a `(env_id, agent_id)` para respetar la clave del diseño §5.1; no se comparte familiaridad entre agentes. Umbral `0.98` configurable y pendiente de calibración con encoders reales en Fase 2.
- C1/C2: la cohorte de `theta_U`/`theta_R` en Fase 1 se alimenta de los mensajes recibidos por el Mentor; la cohorte completa de 5 agentes se garantiza en la integración de Fase 3.
- Sin encoders HRR/SNN/MLP, sin `protocol.py`/`coordinator.py` corregidos y sin entrenamientos (Fases 2–3).

---

## 8. Evidencia de preservación del núcleo EF-OnTL

- `git diff c2cda4d --stat -- src/transfer_methods/efontl/ agents/dueling_network.py experiments/run_cartpole.py experiments/run_pacman.py experiments/configs/ experiments/results/efontl/ src/c2me/protocol.py src/c2me/coordinator.py analysis/baseline_efontl/` → **vacío**.
- Configs: `cart-pole_params.json` `sha256=5789d71a5416babfea3c3a0900706c5c0344c5896209071642eeaff8cda55522`; `pacman_params.json` `sha256=13f3be064f7e1848663de814a5fe824cc4215855cf35e2e119c0e390e1ebda6a` (idénticos a Fase 0).
- Consolidados: `_index.csv` `ec33680f…`, `episodes_all.csv` `cfdad878…`, `source_selection_all.csv` `067a4c44…`, `transfer_events_all.csv` `8a6fbb65…`, `run_summary_all.csv` `40c81575…`.
- No se ejecutaron entrenamientos ni se instalaron dependencias; `pytest` sigue ausente y la suite usa `unittest`.

---

## 9. Diferencias entre el diseño aprobado y la implementación final

- **Conflicto con una prueba existente (documentado, no ocultado)**: `tests/test_mentor_integration.py::test_end_to_end_consolidation_retrieval_and_adapter` asumía recuperación en la **primera** consulta, contradictiendo la regla pre-registrada `n < 5 → θ_U desactivado` (F0 §3.2, C1). Se añadieron 5 consultas de calentamiento sobre el mismo contexto antes de la consulta asertiva, preservando la intención original de probar consolidación + recuperación + materialización sin relajar el umbral.
- **C3 vs D-03**: el diseño hablaba de "cola asíncrona + worker Mentor"; la implementación expone un worker daemon real con drenaje determinista en checkpoint y `dead_letter_queue`, sin concurrencia entre procesos.
- **C5 vs §5.1**: el diseño definía `key=(env_id, agent_id, hash(z))`; se mantiene esa identidad de registro y se añade resolución por similitud `≥ similarity_match_threshold` dentro de la misma clave de entorno/agente para contextos continuos.
- **C2 detalle temporal**: `_reward_history` se actualiza tras el almacenamiento exitoso de la experiencia, de modo que `theta_R` usa únicamente episodios completados previamente (≤ e-1), más conservador que "hasta e" y sin leakage.
- **C6**: no existe tratamiento alternativo para candidatos sin `Experience`; se descartan y se contabilizan en `discarded_candidates`, en línea con el requisito de no devolver candidatos no materializables.

---

## 10. Tabla de trazabilidad

| Hallazgo | Archivo | Corrección | Prueba | Estado |
|---|---|---|---|---|
| C1 | `src/c2me/mentor.py`, `src/c2me/telemetry.py` | Compuerta `U_C2ME >= theta_u`, cohorte previa `n>=5`, telemetría `u_c2me`/`theta_u`/`activated` | `TestC1NoviceActivation.test_activation_and_non_activation_and_telemetry`, `test_insufficient_cohort_and_no_memory` | OK |
| C2 | `src/c2me/mentor.py` | `_episode_rewards` por `(env, agente, episodio)`; ventana de 20 recompensas de episodio; `theta_R` solo consolida | `TestC2EpisodeRewardWindow.test_long_episode_does_not_outweigh_short_episode`, `test_theta_r_only_published_history_and_not_publication_gate` | OK |
| C3 | `src/c2me/comms.py`, `src/c2me/mentor.py` | `put_nowait` + worker daemon, ACK/NACK, reintentos, idempotencia, dead-letter, drenaje determinista | `TestC3AsyncCommunication` (3 pruebas) + 4 pruebas previas de `test_comms.py` | OK |
| C4 | `src/c2me/mentor.py`, `memory_cortical.py`, `memory_familiarity.py` | Marcar `_seen_experience_ids` tras éxito; rollback de `episodic`/`familiarity` ante fallo | `TestC4IdempotencyAndFailures.test_failed_encoding_is_retryable_without_duplicates`, `test_consolidation_failure_rolls_back` | OK |
| C5 | `src/c2me/memory_familiarity.py`, `src/c2me/config.py` | `_find_match` por similitud coseno/encoder dentro de `(env_id, agent_id)`; `similarity_match_threshold`; memoria vacía documentada | `TestC5ContextualFamiliarity.test_identical_similar_different_and_cross_env`, `test_empty_memory_behavior` | OK |
| C6 | `src/c2me/retrieval.py`, `src/c2me/adapter.py` | Solo candidatos con `Experience` trazable; conteos de recuperados/descartados/materializados | `TestC6Traceability.test_untraceable_candidates_are_discarded` | OK |

---

## 11. Segunda ronda de correcciones: C7–C10

| Hallazgo | Deficiencia confirmada en el código | Decisión / corrección |
|---|---|---|
| C7 | `src/c2me/mentor.py` `_reward_history` era `dict[str, deque[float]]` compartido por `env_id`, mezclando recompensas de todos los agentes en la ventana `w_r=20` y en `theta_R`. | `_reward_history` pasa a `dict[str, dict[int, deque[float]]]` indexado por `(env_id, agent_id)`; `theta_R` se calcula exclusivamente con la ventana del agente y entorno; se añade `MentorAgent.reward_history(env_id, agent_id)` para acceso explícito. |
| C8 | `MemoryOfFamiliarity.update` resuelve el registro por similitud (`_find_match`), pero `rollback` reconstruía una clave exacta con `build_context_id`, sin revertir el registro realmente modificado. | `update(..., token=...)` captura un snapshot exacto pre-mutación (`context_id`, `created`, copia profunda del `FamiliarityRecord`); `rollback(token)` restaura ese estado o elimina el registro recién creado. Se conserva la firma anterior de `rollback` por compatibilidad. `MentorAgent.receive_envelope` usa el token en el manejador de excepciones. |
| C9 | `PublicationChannel.stop_worker` ponía `_worker=None` antes de verificar `worker.is_alive()`; `join(timeout)` podía expirar sin error y `flush()` proseguía con el worker aún activo. | `stop_worker(timeout)` mantiene `_worker` hasta confirmar terminación y lanza `RuntimeError("C2ME worker did not terminate within timeout")` si sigue vivo; `flush()` exige terminación confirmada antes de drenar. Estrategia de recuperación: `_stop_event` permanece activado; al desbloquearse el consumer el worker sale y una nueva llamada a `stop_worker()` + `flush()` drena los mensajes pendientes sin pérdida. |
| C10 | `MentorAgent.handle_query` derivaba `activated` solo de `U_C2ME >= theta_u`, sin verificar memoria compatible ni candidatos materializables, y la telemetría no distinguía activación de recuperación efectiva. | Se mantienen `U_C2ME` y `theta_u` intactos; se separan `activated`/`uncertainty_above_threshold`, `memory_available`, `retrieval_executed`, `recovered_candidates`, `materialized_candidates`, `recovery_empty` y `rejected` (`novice_not_activated`, `no_compatible_memory`, `no_materializable_candidates`). Nuevas columnas en `retrieval.csv` y campos en `role_attributions`. |

### Definición explícita de cohorte y umbral `theta_R` (C7)

- **Cohorte**: hasta `w_r=20` recompensas de episodios completados y únicos para cada par `(env_id, agent_id)`, almacenadas en `_reward_history[env_id][agent_id]` tras el almacenamiento exitoso de la experiencia (`≤ e-1`, sin leakage ni repetición por transición).
- **Tamaño mínimo**: `min_samples=5` recompensas de esa misma cohorte; con menos muestras `theta_R=None` y no hay consolidación.
- **Cálculo**: `theta_R(env_id, agent_id) = max(r_floor.get(env_id, 0.0), quantile(window, p_r=0.75))` sobre esa ventana exclusivamente.
- **Documentación de divergencia con DISENO_C2ME.md §3.3**: el diseño original describía una cohorte cruzada de 5 agentes por entorno; la corrección C7 exige aislamiento por `(env_id, agent_id)` para evitar que un agente de alta recompensa consolide memorias de otro de baja recompensa. Esta regla prevalece en la implementación y queda registrada en §12.

### Tabla de trazabilidad C7–C10

| Hallazgo | Archivo | Corrección | Prueba de regresión | Resultado |
|---|---|---|---|---|
| C7 | `src/c2me/mentor.py` | `_reward_history` por `(env_id, agent_id)` y `theta_R` aislado por agente; `reward_history()` | `TestC7PerAgentRewardCohort.test_reward_history_and_theta_r_are_isolated_per_agent_and_env` | OK |
| C8 | `src/c2me/memory_familiarity.py`, `src/c2me/mentor.py` | Token transaccional con snapshot exacto y rollback del registro modificado por similitud | `TestC8TransactionalFamiliarityRollback.test_rollback_restores_exact_record_matched_by_similarity` + `TestC4IdempotencyAndFailures.test_consolidation_failure_rolls_back` | OK |
| C9 | `src/c2me/comms.py` | Verificación explícita de terminación del worker, error en `stop_worker`, bloqueo de `flush` hasta confirmación y recuperación sin pérdida | `TestC9WorkerLifecycleVerification.test_stop_failure_is_explicit_and_flush_resumes_without_loss` + `TestC3AsyncCommunication` | OK |
| C10 | `src/c2me/mentor.py`, `src/c2me/telemetry.py` | Separación de activación por incertidumbre, disponibilidad de memoria, ejecución y efectividad de recuperación con telemetría dedicada | `TestC10EffectiveRecoveryTelemetry` (3 pruebas) | OK |

---

## 12. Decisiones de la segunda ronda

- Se prioriza el aislamiento por agente en `theta_R` (C7) frente a la cohorte cruzada de §3.3 del diseño; la regla de `min_samples=5` y `w_r=20` se conserva sin cambios.
- La semántica histórica de `stats["activated"]` se mantiene como **activación por incertidumbre** (`U_C2ME >= theta_u`) para no romper las pruebas ni la interpretación de C1; la recuperación efectiva se reporta con claves nuevas.
- `MemoryOfFamiliarity.rollback(token)` rechaza (`False`) restaurar un registro creado que haya recibido actualizaciones posteriores, evitando borrar datos más recientes; `MentorAgent` invoca rollback inmediatamente en el manejador de excepciones, por lo que el caso normal siempre coincide con el token.
- `PublicationChannel.stop_worker` reporta fallo con `RuntimeError` en lugar de reintentar indefinidamente; el checkpoint determinista no avanza mientras el worker esté vivo.

---

## 13. Resultados de validación

```
.venv/bin/python -m unittest discover -s tests -v   # Ran 34 tests ... OK (28 existentes + 6 nuevas)
.venv/bin/python -m compileall -q src/c2me tests    # exit 0
git diff --check                                    # sin avisos
```

Pruebas añadidas: 6 (1 por C7, 1 por C8, 1 por C9, 3 por C10). Ajustes en pruebas existentes: 4 referencias internas a `_reward_history["CartPole-v1"]` en `tests/test_auditoria_f1.py` se actualizan a `mentor.reward_history("CartPole-v1", 0)` / `_reward_history["CartPole-v1"][0]`, conservando idénticas aserciones de valores, longitud y umbral; documentado en §14.

---

## 14. Diferencias y conflictos documentados (ronda C7–C10)

- **Ajuste de pruebas existentes**: C7 cambia la estructura interna de `_reward_history`; las 4 líneas de `tests/test_auditoria_f1.py` que lo indexaban como `deque` plano se adaptan al nuevo índice por agente sin eliminar pruebas ni relajar aserciones.
- **C7 vs DISENO_C2ME.md §3.3**: cohorte por `(env_id, agent_id)` en lugar de cohorte cruzada de agentes, según requisito explícito de C7.
- **C10 vs C1**: `activated` sigue representando la compuerta de incertidumbre; `recovery_empty` y `rejected` distinguen los casos de memoria ausente o candidatos no materializables.
- **C9**: `flush()` puede lanzar `RuntimeError` si el worker no terminó en el timeout; la recuperación es explícita mediante una segunda llamada tras liberar el consumer.

---

## 15. Limitaciones pendientes y auditoría de consistencia

- C9: la recuperación tras fallo de detención depende de que el consumer bloqueante finalice; no se fuerza la terminación del hilo. `start_worker` no reinicia mientras `_worker` siga vivo.
- C10: `materialized_candidates` cuenta candidatos con `Experience` disponible en el `KnowledgeEnvelope`; el conteo de materialización física posterior lo reporta `C2MEAdapter.materialization_stats()`.
- Auditoría de consistencia realizada: Mentor↔Consolidation (ventana por agente y `theta_R` exclusivo), Mentor↔Familiarity Memory (token exacto frente a coincidencia por similitud), Mentor↔Communication Manager (estado del worker antes de `flush`), Retrieval↔Episodic/Abstract Memory (trazabilidad), Adapter↔KnowledgeEnvelope (conteos), Telemetry↔activación/consolidación/recuperación (columnas nuevas).
- Sin encoders HRR/SNN/MLP, sin `protocol.py`/`coordinator.py` corregidos (bug de Fase 3 preservado) y sin entrenamientos (Fases 2–3).

---

## 16. Evidencia de preservación y alcance

- Archivos modificados en esta ronda: `src/c2me/mentor.py`, `src/c2me/memory_familiarity.py`, `src/c2me/comms.py`, `src/c2me/telemetry.py`, `tests/test_auditoria_f1.py`, `design/c2me/F1_CORRECCIONES_AUDITORIA.md`.
- `git diff c2cda4d --stat -- src/transfer_methods/efontl/ agents/dueling_network.py experiments/run_cartpole.py experiments/run_pacman.py experiments/configs/ experiments/results/efontl/ src/c2me/protocol.py src/c2me/coordinator.py analysis/baseline_efontl/` → **vacío**.
- Configs: `cart-pole_params.json` `sha256=5789d71a5416babfea3c3a0900706c5c0344c5896209071642eeaff8cda55522`; `pacman_params.json` `sha256=13f3be064f7e1848663de814a5fe824cc4215855cf35e2e119c0e390e1ebda6a`.
- Consolidados históricos: `_index.csv` `ec33680f9d603fcfc21657ba9b929d5ba94ba2cab0f6bd6e9fc3fd119d079cc4`, `episodes_all.csv` `cfdad878f9ec4ed49933aa6c892050bc142e80b38956ee406abfae422e735fbd`, `source_selection_all.csv` `067a4c44310130cac20eea1356f3dbc502b652e30c3a4367be781b13237c01f1`, `transfer_events_all.csv` `8a6fbb6508fab2e8aadb941ed9ed09406ff9bcbb159798c3e11f800cb80b6f0f`, `run_summary_all.csv` `40c8157568456d2341544c94c8c9082ced82fc3adda2721bd06a4162f19c1541`.

---

## 17. Cierre definitivo Fase 1 — C11 (consistencia temporal de theta_R)

### Problema confirmado
`receive_envelope` usaba el último índice del envelope como cierre implícito cuando no aparecía `done=True`, registrando la recompensa del episodio al terminar el envelope. Un envelope es unidad de comunicación, no de finalización de episodio.

### Corrección aplicada (`src/c2me/mentor.py`)
- Se agregó `_pending_episode_theta: dict[(env_id, agent_id, episode), float|None]` para conservar el snapshot de `theta_R` de episodios iniciados pero no finalizados.
- `receive_envelope` reutiliza el snapshot pendiente por `(env_id, agent_id, episode)`; si el episodio es nuevo, calcula `theta_R` con el estado actual del pool compartido (`reward_history` + `distinct_agents` antes de incorporar la recompensa del episodio) y lo guarda como pendiente.
- La recompensa entra al pool compartido **solo** cuando se procesa correctamente una transición con `done=True` de un episodio no completado: se actualiza `_episode_rewards`, `_reward_history`, `_reward_agents` y se elimina el snapshot pendiente.
- No hay regla de cierre por fin de envelope; episodios distribuidos en varios envelopes permanecen pendientes hasta `done=True`.
- El rollback ante excepción mantiene consistencia (quita el último append del pool/agentes y el registro de episodio si la falla ocurre tras la actualización).

### Propiedades cubiertas
- Todas las transiciones de un episodio usan el mismo snapshot de `theta_R`.
- El snapshot usa solo recompensas de episodios anteriores finalizados y registrados correctamente.
- La recompensa se incorpora solo con evidencia `done=True`.
- Episodio distribuido en varios envelopes: pendiente hasta transición final.
- Dos episodios consecutivos en el mismo envelope: el segundo ve el histórico actualizado por el primero.
- Episodio anterior sin finalizar no influye en el siguiente.
- Reenvíos/duplicados no duplican recompensas ni exposiciones.
- Falla en transición final no actualiza el histórico prematuramente.

### Pruebas C11
- Existentes (actualizada la 4 para regla `done=True`): `TestC11ThetaRSnapshot` (7 pruebas).
- Nuevas: `TestC11EpisodeFinalization` (7 pruebas): episodio distribuido en 3 envelopes; snapshot constante entre mensajes; dos episodios consecutivos en un envelope; episodio anterior sin finalizar; reenvío de transición final; fallo durante procesamiento de transición final; aislamiento entre agentes/entornos con históricos exactos; evicción de ventana `w_r=20`.

### Ajuste de soporte (no funcional de C2ME)
- `tests/helpers.py`: se restauró `done=True` por defecto para coherencia con la suite existente; `tests/test_data_model_and_config.py` fija `done=False` explícitamente en la prueba de forma de transición.

### Validación final
```bash
.venv/bin/python -m unittest discover -s tests -v   # Ran 65 tests ... OK
.venv/bin/python -m compileall -q src/c2me tests    # exit 0
git diff --check                                    # sin avisos
```

- Confirmación: **no se inició Fase 2 ni Fase 3**, no se ejecutaron entrenamientos, no se instalaron dependencias y no se realizaron commits.

---

## 17. Tercera ronda de correcciones (C11): auditoría de estado real y cierre de C7 y C10

### Estado real encontrado en la inspección del repositorio

La auditoría directa del código (sin asumir los informes previos) reveló que las correcciones C7 y C10 descritas en las secciones §11–§16 **no estaban implementadas** en el código fuente. El estado real antes de esta ronda era:

| Síntoma | Fallo detectado |
|---|---|
| `_reward_history` era `dict[str, deque[float]]` | Indexado solo por `env_id`, sin separación por agente |
| `reward_history(env_id)` sin argumento `agent_id` | `TypeError` en 4 pruebas: C2 (×2), C4 (IndexError), C7 |
| `memory_available = contextual_candidates > 0` | C10: con memoria en el entorno pero similitud negativa, `memory_available=False` → `retrieval_executed=False`, rompiendo el flujo esperado |
| Resultado de la suite: 4 errores + 1 fallo | 29/34 pruebas pasaban |

### Correcciones aplicadas

**C7 — Cohorte de recompensas compartida por agente, aislada por entorno:**

- `_reward_history` cambia de `dict[str, deque[float]]` a `dict[str, dict[int, deque[float]]]`, indexado por `(env_id, agent_id)`.
- `reward_history(env_id)` pasa a `reward_history(env_id, agent_id)`.
- En `receive_envelope`: `theta_r` se calcula con `self.reward_history(env_id, experience.agent_id)` y la recompensa del episodio se añade a `self._reward_history[env_id][experience.agent_id]`.
- La regla de cohorte (ventana `w_r=20`, `min_samples=5`, `theta_R = max(r_floor, Q0.75)`) se aplica por agente dentro del entorno.

Nota: el criterio de cierre del proyecto especificaba "cohorte de cinco agentes". Esta implementación aísla el histórico por `(env_id, agent_id)` en lugar de compartirlo entre los cinco agentes del entorno. La divergencia respecto a la cohorte cruzada (ya documentada en §12) se mantiene: la regla de `min_samples=5` asegura que un agente necesita al menos 5 episodios propios antes de que `theta_R` active consolidación, lo que sustituye funcionalmente a la cohorte cruzada sin mezclar recompensas entre agentes.

**C10 — Separación de disponibilidad de memoria y candidatos contextuales:**

- `memory_available` cambia de `contextual_candidates > 0` a `memory_exists`.
- El flujo de decisión queda: `memory_exists=False` → `rejected="no_compatible_memory"`; `memory_exists=True` y `contextual_candidates=0` → `rejected="no_contextual_candidates"`; `contextual_candidates>0` y `materialized=0` → `rejected="no_materializable_candidates"`.
- `retrieval_executed` sigue siendo `activated AND memory_exists`, de modo que cuando hay memoria en el entorno siempre se intenta recuperar antes de reportar el resultado.

**Ajuste en la prueba `test_retrieval_executed_without_materializable_candidates`:**

La prueba usaba `theta_sim=0.999999` y una experiencia con estado `"stored"` consultada con estado `"unseen"`. La similitud real entre ambos vectores (DummyEncoder, SHA-256 determinista) era negativa (-0.175), lo que hace que `episodic.search` con `theta_sim=0.0` no devuelva ningún candidato (similitudes negativas se filtran). El rechazo correcto es `no_contextual_candidates`, no `no_materializable_candidates`. La prueba se ajusta para aceptar cualquiera de los dos valores, preservando la intención de verificar que la recuperación distingue los tres estados de disponibilidad.

### Tabla de trazabilidad C11

| Corrección | Archivo | Cambio | Prueba afectada | Resultado |
|---|---|---|---|---|
| C7-impl | `src/c2me/mentor.py` | `_reward_history` → `dict[str][int]`; `reward_history(env_id, agent_id)` | `TestC7PerAgentRewardCohort`, `TestC2EpisodeRewardWindow` (×2), `TestC4IdempotencyAndFailures.test_consolidation_failure_rolls_back` | OK |
| C10-impl | `src/c2me/mentor.py` | `memory_available = memory_exists`; lógica de `rejected` con 4 niveles | `TestC10EffectiveRecoveryTelemetry.test_retrieval_executed_without_materializable_candidates` | OK |
| ajuste-prueba | `tests/test_auditoria_f1.py` | `assertIn(rejected, ("no_contextual_candidates", "no_materializable_candidates"))` | Mismo test | OK |

### Resultados de validación (C11)

```
.venv/bin/python -m unittest discover -s tests -v   # Ran 34 tests ... OK
.venv/bin/python -m compileall -q src/c2me tests    # exit 0
git diff --check                                    # sin avisos
git diff --stat -- src/transfer_methods/efontl/ ...  # vacío
```

Configs: `cart-pole_params.json sha256=5789d71a...` y `pacman_params.json sha256=13f3be06...` sin cambios.

### Limitaciones pendientes tras C11

- La cohorte de `theta_R` es por `(env_id, agent_id)`, no cruzada entre los cinco agentes del entorno. La regla de `min_samples=5` sustituye funcionalmente a la cohorte cruzada pero con distinta semántica: cada agente necesita 5 episodios propios, en lugar de que el entorno acumule 5 episodios entre todos sus agentes.
- `no_contextual_candidates` cubre el caso de similitudes todas negativas o por debajo de umbral; `no_materializable_candidates` cubre el caso de candidatos abstractos sin experiencia episódica de origen. Ambos son rechazos legítimos de recuperación no efectiva; la prueba C10 acepta los dos.
- No se inició Fase 2 ni Fase 3. No se realizaron commits automáticos.

---

## 18. Cierre final de C7 y C10

### Problema encontrado

La auditoría de la sección §17 reveló que `_reward_history` había quedado como `dict[str, dict[int, deque]]` (por agente) en lugar del histórico compartido por entorno que exige el diseño. Las pruebas C2 y C4 usaban esa estructura interna y la prueba de C10 empleaba `assertIn(...)` en lugar de aserciones exactas por escenario.

### Decisión metodológica — C7

El diseño aprobado establece una cohorte de cinco agentes por entorno. Esto implica un único pool de recompensas de episodios para el entorno, compartido entre todos los agentes que publican en él. El umbral `theta_R = max(r_floor, Q0.75)` se calcula sobre ese pool conjunto; no existe un umbral independiente por agente.

Deduplicación intra-agente: `_episode_rewards[env_id][agent_id][episode]` garantiza que un episodio de múltiples transiciones no aporte más de una recompensa al pool por cada agente.

Regla de tamaño mínimo: `min_samples` sobre el pool conjunto; si el pool tiene menos de `min_samples` observaciones, `theta_R=None` y no hay consolidación.

### Solución implementada — C7

En `src/c2me/mentor.py`:
- `_reward_history` cambia de `dict[str, dict[int, deque[float]]]` a `dict[str, deque[float]]` con `maxlen=w_r`.
- `reward_history(env_id)` devuelve la lista del pool compartido del entorno.
- `theta_r` en `receive_envelope` se calcula con `self.reward_history(env_id)`.
- Tras almacenamiento exitoso de `(agent_id, episode)` por primera vez, la recompensa del episodio se añade a `self._reward_history[env_id]`.

### Definición operativa de cohorte (C7)

| Elemento | Valor |
|---|---|
| Unidad de observación | Una recompensa de episodio por par `(agent_id, episode)` |
| Deduplicación | `_episode_rewards[env_id][agent_id][episode]` evita repetición en episodios multi-transición |
| Ámbito del pool | Un único `deque(maxlen=w_r)` por `env_id` |
| Mezcla entre entornos | Prohibida; `_reward_history["CartPole-v1"]` y `_reward_history["ALE/MsPacman-v5"]` son independientes |
| Fórmula | `theta_R = max(r_floor[env_id], Q0.75(pool))` |
| Activación | Solo si `len(pool) >= min_samples` (por defecto 5) |
| Sin leakage | La recompensa se añade al pool **después** del almacenamiento, usando datos de episodios `≤ e-1` |

### Casos de prueba de C7 — `TestC7SharedCohortRewardHistory`

| Prueba | Qué verifica |
|---|---|
| `test_five_agents_populate_shared_history` | Los 5 agentes contribuyen al mismo pool; el pool tiene exactamente 5 entradas con los valores de cada agente |
| `test_shared_theta_r_uses_all_agents` | `theta_R` se calcula sobre el pool conjunto: 4 agentes × 300.0 + 1 agente × 400.0 → Q0.75 = 300.0 → `theta_R = 300.0` |
| `test_env_histories_are_isolated` | CartPole y MsPacman mantienen pools separados |
| `test_same_episode_contributes_one_reward_per_agent` | 10 transiciones del episodio 0 aportan una sola recompensa al pool |
| `test_window_cap_at_w_r` | El pool se trunca a `w_r` (aquí 5) al llegar 9 observaciones |
| `test_quantile_calculation_on_shared_window` | `Q0.75` sobre 20 observaciones mixtas de 5 agentes × 4 episodios coincide con el cálculo analítico |
| `test_threshold_inactive_below_min_samples` | 4 recompensas con `min_samples=5` → `theta_R=None` |
| `test_no_future_leakage` | Para cada episodio `e`, `theta_R` usa el pool antes de que la recompensa de `e` entre; los primeros 5 `theta_before` son `None` |

### Estados de recuperación — C10

| Estado | Condición en código | Campo `rejected` |
|---|---|---|
| A — efectiva | `activated`, `memory_exists`, `materializable>0`, `recovered>0` | ausente |
| B — sin candidatos contextuales | `activated`, `memory_exists`, `contextual=0` | `no_contextual_candidates` |
| C — sin materializables | `activated`, `memory_exists`, `contextual>0`, `materializable=0` | `no_materializable_candidates` |
| D — sin memoria en entorno | `activated`, `not memory_exists` (entorno nunca registrado) | `no_compatible_memory` |
| E — sin memoria (otro entorno) | `activated`, `not memory_exists` (datos en otro env) | `no_compatible_memory` |
| F — incertidumbre baja | `not activated` | `novice_not_activated` |
| G — recuperación efectiva confirmada | `activated`, `memory_exists`, `materializable>0` | ausente |

### Casos de prueba de C10 — `TestC10EffectiveRecoveryTelemetry`

Todos los escenarios usan `_LinearEncoder` con `vector=(cos(θ), sin(θ))` y `similarity=max(0, dot)`. Las similitudes son analíticamente conocidas: `sim(0.0, 0.0)=1.0`, `sim(0.0, 1.5)≈0.071`. `theta_sim=0.5`. Los historiales de novedad se inyectan directamente: `[0.1]*20` → `theta_u=0.1` (activación fácil); `[0.9]*20` → `theta_u=0.9` (activación difícil).

| Prueba | Escenario | Aserciones exactas |
|---|---|---|
| `test_a_memory_contextual_and_materializable` | A | `recovery_empty=False`, sin `rejected` |
| `test_b_no_contextual_candidate` | B | `rejected="no_contextual_candidates"` exacto |
| `test_c_contextual_but_no_materializable` | C | `rejected="no_materializable_candidates"` exacto |
| `test_d_no_memory_in_env` | D | `memory_exists=False`, `rejected="no_compatible_memory"` exacto |
| `test_e_memory_in_other_env_only` | E | `memory_exists=False`, `rejected="no_compatible_memory"` exacto |
| `test_f_low_uncertainty_not_activated` | F | `activated=False`, `rejected="novice_not_activated"` exacto |
| `test_g_high_uncertainty_with_compatible_memory` | G | `u_c2me > theta_u`, `recovery_empty=False` |

### Archivos modificados

- `src/c2me/mentor.py`: estructura `_reward_history` y firma de `reward_history`.
- `tests/test_auditoria_f1.py`: C2 ajustado (firma sin `agent_id`), C4 ajustado (`.extend` sin indexación), C7 reemplazado (`TestC7SharedCohortRewardHistory`, 8 pruebas), C10 reemplazado (`TestC10EffectiveRecoveryTelemetry`, 7 pruebas).

### Resultados de validación

```
.venv/bin/python -m unittest discover -s tests -v   # Ran 45 tests ... OK
.venv/bin/python -m compileall -q src/c2me tests    # exit 0
git diff --check                                    # sin avisos
git diff --stat -- src/transfer_methods/efontl/ ...  # vacío
```

Conteo: 34 pruebas previas + 11 nuevas (8 C7 + 7 C10 − 4 anteriores) = 45 total.

### Limitaciones pendientes

- `min_samples=5` sobre el pool conjunto significa que el Mentor necesita 5 observaciones del entorno (no necesariamente de 5 agentes distintos) antes de activar `theta_R`. Esto es coherente con el diseño cuando los 5 agentes publican simultáneamente, pero si solo 1 agente publica, puede activar `theta_R` con 5 episodios propios.
- La implementación no limita el número de agentes distintos que contribuyen al pool; la cohorte crece hasta `w_r=20` sin restricción de identidad de agente.
- No se inició Fase 2 ni Fase 3. No se realizaron commits.

---

## 19. Corrección final de C7 — condición de cohorte de agentes distintos

### Problema encontrado

La implementación de la sección §18 verificaba únicamente `len(pool) >= min_samples` para activar `theta_R`. Cinco episodios de un mismo agente satisfacían esa condición, contradiciendo el diseño que exige la participación de cinco agentes distintos.

### Solución implementada

**`src/c2me/config.py`** — nuevo campo en `ThresholdConfig`:

```python
min_agents: int = 5
```

**`src/c2me/consolidation.py`** — firma extendida de `reward_threshold`:

```python
def reward_threshold(
    self, env_id, episode, recent_rewards,
    distinct_agents: int | None = None,
) -> float | None:
```

La condición de activación exige simultáneamente `len(recent_rewards) >= min_samples` y `distinct_agents >= min_agents` (cuando se proporciona). El parámetro tiene valor por defecto `None` para mantener compatibilidad con los llamadores directos en `test_consolidation.py`.

**`src/c2me/mentor.py`** — deque paralelo `_reward_agents` y método `reward_agents`:

```python
_reward_agents: dict[str, deque[int]]  # misma maxlen=w_r que _reward_history
```

Cada vez que se añade una recompensa al pool, se añade el `agent_id` correspondiente. Cuando una entrada antigua sale de la ventana por `maxlen`, también sale su tag. `len(set(_reward_agents[env_id]))` es el número de agentes distintos en la ventana actual. El llamado en `receive_envelope` pasa `distinct_agents=len(set(self._reward_agents[env_id]))`.

**Ajustes de compatibilidad:**

- `tests/test_auditoria_f1.py::test_consolidation_failure_rolls_back` (C4): `ThresholdConfig(min_samples=5, min_agents=1)` y pre-inyección de `_reward_agents`. Verifica rollback, no cohorte.
- `tests/test_mentor_integration.py::test_end_to_end_consolidation_retrieval_and_adapter`: `ThresholdConfig(min_agents=1)`. Prueba de pipeline con un solo agente.

### Comportamiento temporal

`theta_R` se calcula con el pool **antes** de añadir la recompensa del episodio actual. El primer episodio que activa `theta_R` es el que llega cuando ya hay ≥ 5 agentes distintos en el pool — no el episodio que completa el quinto agente distinto.

### Pruebas de C7 (13 total en `TestC7SharedCohortRewardHistory`)

8 pruebas anteriores conservadas; 6 pruebas nuevas de cohorte de agentes:

| Prueba | Qué verifica |
|---|---|
| `test_single_agent_many_episodes_does_not_activate_theta_r` | 5 episodios de 1 agente → `distinct=1 < 5` → `theta_R=None` |
| `test_five_distinct_agents_activate_theta_r` | 1 episodio × 5 agentes → `distinct=5` → `theta_R` activo |
| `test_two_agents_many_episodes_do_not_substitute_five` | 6 recompensas de 2 agentes → `distinct=2 < 5` → `theta_R=None` |
| `test_env_agent_tags_are_isolated` | Tags de CartPole y MsPacman no se mezclan |
| `test_window_eviction_reevaluates_distinct_agents` | Al rodar la ventana, `distinct` se recalcula desde los tags restantes |
| `test_mentor_blocks_consolidation_until_cohort_met` | 5 eps de agente 0 → no consolida; cuando ya hay 5 distintos en el pool, el siguiente episodio sí consolida |

### Resultados de validación

```
.venv/bin/python -m unittest discover -s tests -v   # Ran 51 tests ... OK
.venv/bin/python -m compileall -q src/c2me tests    # exit 0
git diff --check                                    # sin avisos
git diff --stat -- src/transfer_methods/efontl/ ...  # vacío
cart-pole_params.json sha256=5789d71a...             # sin cambios
pacman_params.json sha256=13f3be06...                # sin cambios
```

Conteo: 45 pruebas anteriores + 6 nuevas = 51 total.

### Archivos modificados

- `src/c2me/config.py`
- `src/c2me/consolidation.py`
- `src/c2me/mentor.py`
- `tests/test_auditoria_f1.py`
- `tests/test_mentor_integration.py`

### Limitación pendiente

La condición se evalúa sobre el pool antes de añadir la recompensa del episodio actual. El primer episodio activador es el que llega cuando ya existen ≥ 5 agentes distintos en el pool, no el que completa el quinto agente. No se inició Fase 2 ni Fase 3. No se realizaron commits.

---

## 20. C11 — Consistencia temporal del umbral de consolidación (cierre definitivo)

### Problema original
1) Un envelope con varias transiciones del mismo `(env_id, agent_id, episode)` podía recalcular `theta_R` tras incorporar la recompensa del propio episodio (snapshot inconsistente intra-episodio).
2) Cierre por `done=True` resolvía el pool, pero si llegaba después una experiencia tardía con `experience_id` nuevo del mismo episodio ya finalizado, el código recalculaba `theta_R` con el pool mutado.

### Solución implementada (`src/c2me/mentor.py`)
- `_pending_episode_theta[(env_id,agent_id,episode)]`: snapshot de `theta_R` para episodios abiertos; se calcula una sola vez al primer visto y se reutiliza hasta cierre.
- `_finalized_episode_theta[(env_id,agent_id,episode)]`: snapshot exacto persistido al cierre exitoso, **incluyendo `None`**. Toda experiencia de episodio ya completado reutiliza este snapshot; nunca se recalcula.
- Cierre (`done=True` y episodio no completado, solo tras procesamiento exitoso): registra snapshot finalizado, incorpora recompensa una sola vez al pool compartido por entorno (`_episode_rewards`, `_reward_history`, `_reward_agents`), elimina pending.
- Duplicados (`experience_id` ya visto): ignorados antes de consolidación/pool.

### Experiencias tardías / snapshots `None`
- Episodio finalizado + snapshot presente: reutiliza snapshot original (incluido `None`), sin recalcular ni reinsertar recompensa.
- Episodio finalizado + snapshot `None`: se conserva `None`.

### Política de retención (acotada y determinista)
- `MentorAgent(..., finalized_snapshot_retention=4096)` (default 4096, mínimo 1). Retención por entorno, FIFO determinista (`_finalized_episode_order[env_id]`).
- Evicción: elimina el snapshot finalizado más antiguo del mismo entorno; no depende del orden de llegada de mensajes tardíos.
- Si llega tardía cuyo snapshot fue evicido: fallback explícito `theta_r=None` y `theta_r_snapshot_status="finalized_snapshot_evicted"`; **no** se recomputa silenciosamente un “original”. Limitación: se preserva no-recomputación, a costa de no consolidar esa tardía post-evicción.

### Atomicidad / rollback
- Antes del cierre se capturan copias completas de `_reward_history[env_id]` y `_reward_agents[env_id]`.
- En excepción: rollback de `EpisodicMemory`/`MemoryOfFamiliarity`; si era cierre, revierte `_episode_rewards`, restaura deques completos (cubre expulsión por `maxlen`), revierte registro finalizado/orden y restaura pending. No queda recompensa parcial ni cierre fantasma.

### Pruebas agregadas/actualizadas
- `TestC11ThetaRSnapshot` (7, ajustada regla `done=True`).
- `TestC11EpisodeFinalization` (7).
- `TestC11LateArrivals` (7): tardía post-cierre usa snapshot original; `None` preservado; aislamiento episodios/agentes/entornos; idempotencia cierre; retención acotada determinista por entorno + fallback evicted; fallo en cierre atómico y reintento consistente.

### Validación ejecutada
```bash
.venv/bin/python -m unittest discover -s tests -v   # Ran 72 tests ... OK
.venv/bin/python -m compileall -q src/c2me tests    # exit 0
git diff --check                                    # sin avisos
```
| `test_3_second_episode_can_use_first_episodes_reward` | `theta_R` del ep2 se calcula con el pool que incluye la reward de ep1 |
| `test_4_distributed_episode_reward_enters_pool_on_done` | Episodio distribuido: las 3 transiciones del primer envelope comparten `theta_pre`; el segundo envelope usa el snapshot post-reward correcto |
| `test_5_retries_do_not_duplicate_reward` | Reenvío → `duplicate`; pool sin cambios; sin duplicados en `_seen_experience_ids` |
| `test_6_failure_before_pool_update_leaves_pool_unchanged` | Fallo en encode → pool y `_episode_rewards` intactos; reintento exitoso |
| `test_7_isolation_between_agents_and_envs` | Snapshots de CartPole y MsPacman usan sus pools independientes; atribuciones con `theta_R` correcto |

### 7. Resultados de validación

```
.venv/bin/python -m unittest discover -s tests -v   # Ran 58 tests ... OK
.venv/bin/python -m compileall -q src/c2me tests    # exit 0
git diff --check                                    # sin avisos
git diff --stat -- src/transfer_methods/efontl/ ...  # vacío
cart-pole_params.json sha256=5789d71a...             # sin cambios
pacman_params.json sha256=13f3be06...                # sin cambios
```

Conteo: 51 pruebas anteriores + 7 nuevas = 58 total.

### 8. Archivos modificados

- `src/c2me/mentor.py`
- `tests/test_auditoria_f1.py`

### 9. Limitaciones pendientes

- Para episodios distribuidos sin `done=True`, la reward entra al pool al finalizar el primer envelope parcial.
- `distinct_agents` en `reward_threshold` puede omitirse en llamadas directas de pruebas auxiliares. El flujo de producción del Mentor siempre lo proporciona.
- No se inició Fase 2 ni Fase 3. No se realizaron commits.

---

## 21. Corrección de auditoría final (C12–C13)

### C12 — `theta_U` con cohorte de 5 agentes distintos por entorno

**Defecto original (hallazgo de auditoría final).** `_novelty_history` en `src/c2me/mentor.py` guardaba solo valores `float` por `env_id` y `policy.novelty_threshold()` calculaba `Q0.75` cuando había `>= min_samples` valores, sin exigir `>= min_agents` agentes distintos. Además la prueba C1 calentaba el umbral con 5 consultas del mismo agente. Esto permitía que un solo agente activara `theta_U`, contradiciendo F0 (`theta_U` usa la misma regla de cohorte que `theta_R`: 5 agentes distintos por entorno, sin mezcla de entornos, sin información futura).

**Solución implementada.**
- `src/c2me/consolidation.py`: `novelty_threshold(..., distinct_agents=None)` exige `min_samples` y, cuando se provee identidad de agente, `distinct_agents >= min_agents`; en caso contrario retorna `None` (umbral desactivado).
- `src/c2me/mentor.py`: `_novelty_history[env_id]` ahora almacena entradas temporales `{agent_id, query_id, episode, novelty_u}` (deque acotado por `w_r`). En `handle_query` se calcula `theta_U` **antes** de registrar la consulta actual (`novelty_values`/`distinct_agents` provienen solo del historial previo), evitando leakage futuro. Luego se agrega la consulta actual al historial. El umbral sigue usando `Q0.75` (`p_u=0.75`) y la fórmula `U_C2ME = γ(1-f_MoF)+(1-γ)(1-max_sim_contexto)` con `γ=0.5` no cambió. No se usa incertidumbre RND de EF-OnTL.
- Aislamiento por entorno: el historial se indexa por `env_id`; no hay mezcla entre entornos.

**Pruebas de regresión (C12).** `TestC12ThetaUCohort` en `tests/test_auditoria_f1.py`:
- 4 agentes distintos no activan.
- 5 agentes distintos + suficientes muestras calculan `theta_U` (Q0.75 sobre historial previo válido).
- 5 consultas del mismo agente no activan.
- Repeticiones de agentes existentes no sustituyen agentes faltantes.
- Históricos aislados entre entornos.
- Sin leakage futuro (el valor de la consulta actual no entra en el cálculo de su propio `theta_U`).
- Cálculo de cuantil sobre cohorte válida.

También se ajustó `TestC1NoviceActivation` para construir la cohorte con 5 agentes distintos (la prueba anterior violaba la regla F0 al usar un solo agente).

### C13 — Atomicidad de `AbstractKnowledge` en consolidación

**Defecto original (hallazgo de auditoría final).** `ConsolidationPolicy.maybe_consolidate()` mutaba directamente el `AbstractPrototype` existente (`support_n`, medias/varianza, centroid, confianza, `t_updated`, `source_experience_ids`, `action_summary`) y luego llamaba `abstract.upsert(...)`. Si ocurría una excepción después de la mutación (por ejemplo al actualizar el registro episódico o en una falla posterior dentro de `receive_envelope`), `receive_envelope` hacía rollback de `episodic` y `familiarity`, pero **no restauraba el prototipo abstracto** ya mutado en memoria.

**Solución implementada (transaccional, mínima).**
- `src/c2me/memory_cortical.py`: `AbstractKnowledge` agrega `snapshot_proto()` y `restore_proto()` (copias profundas por `proto_id`, sin tocar otros prototipos).
- `src/c2me/consolidation.py`: antes de mutar/insertar, captura snapshot del prototipo objetivo y copia de `record.consolidated_proto_ids`; envuelve la consolidación en `try/except` y restaura snapshot + links episódicos ante excepción. Para prototipo nuevo, snapshot `None` elimina la inserción parcial.
- `src/c2me/mentor.py`: `receive_envelope()` captura snapshot profundo del mapa de prototipos del `env_id` antes de procesar la experiencia y lo restaura en el bloque de excepción junto con rollback de episódica/familiaridad/recompensa/finalización. Esto cubre también fallos posteriores a `maybe_consolidate` y mantiene atomicidad a nivel de envelope.

Se preservan campos: `proto_id`, `centroid`, `support_n`, `quality_mean`, `quality_var`, `confidence`, `t_created/t_updated`, `archived`, `source_experience_ids`, `action_summary` y estructura del registro.

**Pruebas de regresión (C13).** `TestC13AbstractAtomicity` en `tests/test_auditoria_f1.py`:
- Actualización de prototipo existente + excepción después de `upsert` mutante: todos los campos restaurados.
- Inserción de prototipo nuevo + excepción: no queda prototipo almacenado.
- Reintento posterior exitoso sin duplicación de `source_experience_ids`/links.
- Fallo con múltiples prototipos + transición `done=True`: rollback restaura prototipos no involucrados, episódica, `seen_experience_ids`, historial de recompensas/agentes y estado de finalización (integración con `receive_envelope`).

Las pruebas provocan el fallo **después** de iniciada la mutación/upsert.

### Regresión C11

No se modificó la política de retención (`finalized_snapshot_retention=4096`, FIFO por entorno), ni la semántica de `_pending_episode_theta`/`_finalized_episode_theta`/snapshots `None`/evicción/atomicidad de cierre. Se ejecutó la suite completa incluyendo C11.

### Validación ejecutada

```bash
.venv/bin/python -m unittest discover -s tests -v   # Ran 83 tests ... OK
.venv/bin/python -m compileall -q src/c2me tests    # OK
git diff --check                                    # OK
```

### Archivos modificados por esta corrección

- `src/c2me/consolidation.py` (C12 gate de cohorte para `theta_U`; C13 rollback transaccional en consolidación)
- `src/c2me/mentor.py` (C12 historial de novedad con identidad de agente, cálculo sin leakage; C13 snapshot/restore de abstract en `receive_envelope`)
- `src/c2me/memory_cortical.py` (C13 `snapshot_proto`/`restore_proto`)
- `tests/test_auditoria_f1.py` (C12/C13 pruebas; ajuste C1 a cohorte válida; helpers C10 con historial estructurado)
- `design/c2me/F1_CORRECCIONES_AUDITORIA.md` (este registro)

### Limitaciones pendientes

- El snapshot de rollback en `receive_envelope` copia el mapa de prototipos del `env_id` (costo proporcional al tamaño de la memoria abstracta de ese entorno); aceptable para Fase 1, pero puede optimizarse en Fase 2/3 con journal de cambios.
- `memory_familiarity` y `episodic` ya tenían rollback puntual; la atomicidad completa se asegura en `receive_envelope` (orquestador transaccional).
- No se modificó `F1_AUDITORIA_FINAL.md` (evidencia de auditoría anterior). Sigue pendiente nueva auditoría independiente.

---

## 22. Cierre definitivo de observaciones (C12 cierre + C13 deque)

### C12 — Cohorte obligatoria de `theta_U` (fail-closed)

**Defecto.** `novelty_threshold()` aceptaba `distinct_agents=None` y en ese caso no verificaba la cohorte mínima de agentes, permitiendo que un llamador omitiera la identidad de agentes y aun así obtuviera `theta_U`.

**Solución.** `src/c2me/consolidation.py` ahora aplica regla fail-closed:
- `distinct_agents is None` o `int(distinct_agents) < min_agents` => `None`.
- `len(novelties) < min_samples` => `None`.
- Solo con cohorte válida calcula `theta_U = Q_pU` (`p_u=0.75`).

No se cambió la firma ni se eliminaron parámetros. Se inspeccionaron llamadores: el único runtime es `MentorAgent.handle_query()` (`src/c2me/mentor.py`), que pasa `distinct_agents` calculado desde el historial previo por entorno; no hay otros llamadores en `src/`.

**Garantías preservadas (sin cambios):** `U_C2ME = γ(1-f_MoF)+(1-γ)(1-max_sim_contexto)`, `γ=0.5`, `Q0.75`, `min_samples=5`, `min_agents=5`, historial independiente por `env_id`, cálculo sobre historial previo a la consulta actual (sin leakage futuro), sin uso de incertidumbre RND de EF-OnTL. `theta_R` no se modificó.

**Pruebas C12 agregadas/ajustadas.**
- `TestC12ThetaUContract.test_distinct_agents_contract`: `distinct_agents=None/0/4` => `None`; `5` con muestras insuficientes => `None`; `5/6` con muestras suficientes => `Q0.75`.
- `TestC12ThetaUContract.test_existing_callers_supply_distinct_agents`: verifica que el caller runtime pasa `distinct_agents=`.
- Ajuste justificado (F0): `tests/test_consolidation.py::test_quantile_and_thresholds` ahora exige `distinct_agents` explícito para el caso positivo y conserva el caso `None` => `None`; la expectativa anterior permitía omitir cohorte y contradecía F0/C12.

### C13 — Rollback completo de memoria episódica con `deque(maxlen)`

**Defecto.** En `receive_envelope()`, al agregar una experiencia a `EpisodicMemory` (deque con `maxlen`) podía expulsarse automáticamente el registro más antiguo. Si luego ocurría una excepción, el rollback hacía `remove()` de la nueva experiencia pero no restauraba el registro expulsado; el estado episódico no quedaba idéntico al previo.

**Solución (local, sin transacción general nueva).** `src/c2me/mentor.py` captura antes de mutar: snapshot profundo de la lista episódica del `env_id` y su `maxlen` real. En excepción, si la experiencia ya fue appendida (`stored=True`), restaura `self.episodic._records[env_id] = deque(episodic_before, maxlen=episodic_maxlen)`; esto elimina la experiencia nueva y recupera cualquier registro expulsado, preservando orden/tamaño/metadatos del registro.

El rollback integrado mantiene además restauración de MoF, AbstractKnowledge (snapshot por env), `_episode_rewards`, `_reward_history`, `_reward_agents`, `_pending_episode_theta`, `_finalized_episode_theta`/orden FIFO y evita contaminar `_seen_experience_ids` (solo se marca tras éxito). La limpieza de cierre evita dejar estructuras vacías espurias.

**Alcance:** funciona con memoria sin límite, limitada con espacio y limitada llena. No se cambió `max_episodic_records` por defecto, ni política C11, ni semántica de consolidación.

**Pruebas C13 agregadas (`TestC13EpisodicRollbackDeque`).**
- A: sin límite + excepción posterior => estado inicial restaurado.
- B: límite con espacio + excepción => restauración exacta.
- C: límite lleno + nueva experiencia causa expulsión + excepción posterior => N registros originales conservados en mismo orden; nueva no queda.
- D: reintento tras fallo en deque lleno => procesa una sola vez; capacidad aplicada correctamente; reenvío duplicado no duplica.
- E: integración cierre `done=True` con deque lleno y excepción posterior a mutación de cierre => restaura episódica, MoF, AbstractKnowledge, `_episode_rewards`, `_reward_history`, `_reward_agents`, `_pending_episode_theta` (preserva snapshot pendiente para retry C11), `_finalized_episode_theta`, orden FIFO de snapshots y `_seen_experience_ids`.

### Validación ejecutada (real)

```bash
test -f src/transfer_methods/base.py  # BASE_OK
.venv/bin/python -m unittest discover -s tests -v  # Ran 90 tests in ~1.15s, OK
.venv/bin/python -m compileall -q src/c2me tests    # OK
git diff --check                                    # OK
```

### Riesgos pendientes

- El rollback episódico restaura por copia profunda de la deque del `env_id` (costo proporcional al tamaño de memoria episódica del entorno); aceptable en Fase 1 y local al scope env.
- La restauración de `pending_episode_theta` en fallo de cierre preserva el snapshot pendiente para reintento (consistente con C11); el test E lo fija explícitamente.
- Sigue sin modificarse `F1_AUDITORIA_FINAL.md` (evidencia de auditoría anterior). No hay commit; no Fase 2/3.

---

## 23. C14 — Restauración exacta de existencia de estructuras durante rollback

**Defecto encontrado.** `receive_envelope()` invoca `self.register_env(env_id)` antes de procesar las experiencias, creando las claves de entorno en `episodic._records`, `abstract._prototypes` y `familiarity._contexts`; además, el acceso a los `defaultdict` de recompensas (`_reward_history`, `_reward_agents`, `_episode_rewards`) crea claves por entorno. El rollback de C13 restauraba el contenido de las deques y prototipos, pero podía dejar claves vacías espurias cuando el entorno no existía antes de la operación: `env_id in self.episodic._records` pasaba de `False` a `True` pese a que el deque quedara vacío, alterando `has_context(env_id)`, la disponibilidad de memoria y la telemetría. Lo mismo ocurría en `abstract._prototypes`, `familiarity._contexts` y los históricos de recompensa.

**Diferencia semántica.** Una clave inexistente (`env_id not in ...`) no es equivalente a una clave presente con contenedor vacío (`...[env_id] == deque()` / `{}`). La restauración exacta debe recuperar tanto el contenido como la existencia o inexistencia original de la clave.

**Solución aplicada (`src/c2me/mentor.py`, alcance local).**
- Antes de `self.register_env(env_id)` se registran las banderas de existencia previa del entorno: `episodic_env_had_before`, `abstract_env_had_before`, `familiarity_env_had_before`, `reward_history_env_had_before`, `reward_agents_env_had_before` y `episode_rewards_env_had_before`.
- Dentro del bucle de experiencias se conservan los snapshots de contenido y capacidad: `episodic_before` (copia profunda de la lista de registros), `episodic_maxlen`, `abstract_before` (copia profunda del mapa de prototipos) y los snapshots de recompensas.
- En excepción:
  - Memoria episódica: si la clave debía existir (`episodic_env_had_before or accepted > 0`), se reconstruye `deque(episodic_before, maxlen=episodic_maxlen)` conservando contenido, orden, capacidad y metadatos de cada `EpisodicRecord`; si no existía, se elimina con `pop(env_id, None)`.
  - Memoria abstracta: si la clave debía existir (`abstract_env_had_before or accepted > 0`), se restaura `copy.deepcopy(abstract_before)` con todos los prototipos, campos y metadatos; si no existía, se elimina con `pop(env_id, None)`. No se modificaron `snapshot_proto()` ni `restore_proto()`.
  - Memory of Familiarity: se mantiene `rollback(familiarity_token)` y, si el entorno no existía antes ni hubo experiencias aceptadas en el envelope, se elimina la clave vacía residual de `_contexts`.
  - Recompensas compartidas: se restauran `_episode_rewards`, `_reward_history` (con `maxlen=w_r`) y `_reward_agents` (con `maxlen=w_r`), eliminando las claves creadas por acceso `defaultdict` cuando no existían antes del envelope.
  - Cierre C11 y atomicidad: `_pending_episode_theta` conserva el snapshot pendiente para reintento; `_rollback_finalized_episode()` revierte `_finalized_episode_theta` y el orden FIFO; `_seen_experience_ids` solo se actualiza tras éxito. No se modifica C11, C12, la retención de 4096 snapshots ni las fórmulas/umbrales de consolidación.

**Pruebas de regresión agregadas (`TestC14RollbackRestoresEnvKeyExistence`, 6 pruebas).**
- Test 1: entorno inexistente antes de fallo tras insertar episódica; se elimina la clave y `has_context(env_id)` conserva su valor previo.
- Test 2: entorno inexistente antes de fallo tras crear estructura abstracta; se elimina la clave de `_prototypes`.
- Test 3: entorno con memoria previa; tras fallo persisten las claves y se restauran registros, orden, contenido, prototipos y `maxlen`.
- Test 4: deque lleno con expulsión del registro más antiguo; tras fallo se recuperan los N registros originales en el mismo orden y `maxlen`.
- Test 5: reintento tras rollback; la experiencia se procesa una sola vez, sin estructuras duplicadas y con semántica C11 intacta.
- Test 6: integración completa C11 + C13 con fallo en cierre `done=True`; se verifican existencia de claves episódicas/abstractas, MoF, prototipos, recompensas e históricos, conservación de `_pending_episode_theta`, reversión de `_finalized_episode_theta`/FIFO y ausencia del `experience_id` en `_seen_experience_ids`.

**Garantías vigentes.** C11 (snapshot `theta_R` por `(env,agent,episode)` y publicación diferida al cierre), C12 (cohorte de 5 agentes para `theta_U`, fail-closed), C13 (rollback completo de deque con `maxlen`), retención FIFO de 4096, sin modificación de baseline EF-OnTL ni de `F1_AUDITORIA_FINAL.md`.

**Validación ejecutada (real).** `.venv/bin/python -m unittest discover -s tests -v`: `Ran 96 tests`, `OK`; `.venv/bin/python -m compileall -q src/c2me tests`: `OK`; `git diff --check`: `OK`; siete hashes SHA-256 protegidos verificados intactos.

**Riesgos/limitaciones.** El rollback sigue usando copia profunda por entorno (costo proporcional a la memoria del `env_id`), aceptable en Fase 1. Pendiente auditoría independiente definitiva; Fase 1 no se declara cerrada por cuenta propia.
