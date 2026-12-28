# Diseño técnico y experimental de C2ME (solo diseño)

Estado: **propuesta para aprobación**. No se ha implementado C2ME, no se han ejecutado entrenamientos ni se han modificado código EF-OnTL, configuraciones originales o resultados consolidados.

Referencia empírica inmutable: `analysis/baseline_efontl/` (10 ejecuciones EF-OnTL: 5 `CartPole-v1` + 5 `ALE/MsPacman-v5`, 1800 episodios, 5 agentes, semillas `{7, 21, 42, 84, 123}`).

---

## 0. Justificación empírica del diseño

| Hallazgo del baseline | Valor observado | Consecuencia de diseño |
|---|---|---|
| Correlación `avg_uncertainty` vs `source_recent_reward` en CartPole | `Spearman ρ = -0.90` | Menor incertidumbre coincide con mejor recompensa; EF-OnTL ya selecciona bien. C2ME debe ser **compatible y no degradar** (`arm 1` como referencia inmutable). |
| Correlación en MsPacman | `Spearman ρ = +0.47` | Menor incertidumbre coincide con **peor** recompensa; rango de recompensa del fuente seleccionado = `4.03` (47% en el peor rango, solo 7% top-1). Motiva C2ME como servicio de **descubrimiento y curaduría de conocimiento**. |
| Selectividad de SS | Rango de incertidumbre = `1` en `60/60` eventos aplicados | C2ME no debe sustituir SS: la decisión de `select_teacher` permanece intacta; C2ME actúa sobre **qué conocimiento está disponible**. |
| Transferencia | 8 chequeos/run, 2 omitidos (eps 200/400), 6 aplicados × 4 destinos = 24 aplicaciones, `120000` experiencias inferidas/run | El volumen de contenido es un posible confounder: se exige control de volumen (ver §11). |
| Cuantiles de recompensa por episodio | CartPole `Q50=34`, `Q75=176`, `Q90=496` (techo 500); MsPacman `Q50=300`, `Q75=470`, `Q90=730` | Umbral de Expert relativo a la cohorte, con piso absoluto por entorno (§3.3). |
| Cuantiles de `average_uncertainty` | CartPole `Q25=1.44e-4`, `Q50=3.76e-3`, `Q75=4.79e-2`, `Q90=9.38e-2`; MsPacman `Q25=3.47e-3`, `Q50=3.66e-3`, `Q75=3.98e-3`, `Q90=4.79e-3` | `UE` es RND (`MSE(pred, target)`): **alta = novedosa, baja = familiar**; `select_teacher` elige la mínima. El Novice usa `U_C2ME` **independiente** de `UE` y umbral relativo por cohorte (§3.3, reconciliación Fase 0). |

---

## 1. Arquitectura conceptual definitiva

### 1.1 Mentor Agent como agente adicional del protocolo

El **Mentor Agent** es una entidad independiente de los `N=5` agentes que interactúan con el entorno:

- **No** posee `gymnasium.Env`, ni política `act(state)`, ni red Q/DQN, ni `learn_from_samples`, ni `avg_reward`, ni `UE` propia de transferencia.
- **Posee**: `StructuralEncoder` intercambiable, `Memory of Familiarity`, `Cortical Memory` (`Episodic Memory` + `Abstract Knowledge`), política de consolidación y algoritmo de recuperación.
- **Comunica** con los agentes operativos mediante dos mensajes: `ExpertSubmission` (entrada) y `KnowledgeEnvelope` (salida, solo lectura).
- Su estado es persistible y versionado por `(run_id, arm_id, encoder_id, episode)`.

### 1.2 Meta-roles independientes de los roles operativos

Los meta-roles **no son identidades fijas**; se atribuyen por evento `(agente i, episodio e, contexto)`:

| Meta-rol | Definición operativa | Origen de la señal | No implica |
|---|---|---|---|
| `Expert` | Agente operativo que **publica todas** sus experiencias al finalizar cada episodio, independientemente de recompensa o éxito | Trayectoria completa `(s,a,r,s',done,u)` + `r_{i,e}` (solo para consolidación) | No implica ser el `teacher` de EF-OnTL ni superar `θ_R` |
| `Novice` | Agente operativo cuya novedad contextual supera `θ_U(env, e)` | `U_C2ME` del Mentor (`1 - f_MoF` + novedad del encoder), **independiente de `UE` de EF-OnTL** | No implica recibir transferencia ni cambiar SS |
| `Mentor` | Entidad única que gestiona memorias, codificación, consolidación y recuperación | Estado propio del Mentor | No interactúa con el entorno |

Un mismo agente puede ser `Expert` en `e=620` y `Novice` en `e=800`; la atribución se registra en telemetría C2ME aislada, nunca en los CSV originales del observer.

### 1.3 Principio de separación

> C2ME determina **qué conocimiento está disponible** y **qué experiencias podrían ser relevantes**.
> EF-OnTL conserva **TF, SS, TCS, ejecución de la transferencia y actualización del receptor**.

---

## 2. Diagrama de componentes

Fuente editable: `design/c2me/diagramas/componentes.mmd`.

```mermaid
flowchart TB
  subgraph ENV["Entorno (CartPole-v1 / ALE-MsPacman-v5)"]
    E["Gymnasium env"]
  end
  subgraph OPS["Agentes operativos (5, sin modificación)"]
    A0["Agente 0"] & A1["Agente 1"] & A2["Agente 2"] & A3["Agente 3"] & A4["Agente 4"]
    ROLES["Meta-roles por evento: Expert / Novice"]
  end
  subgraph MENTOR["Mentor Agent (sin entorno ni política)"]
    MR["Meta-rol Mentor"]
    ENC["StructuralEncoder (interfaz común)"]
    SNN["SNN"] & HRR["HRR"] & MLP["MLP"]
    MOF["Memory of Familiarity (corto plazo)"]
    subgraph CORT["Cortical Memory (largo plazo)"]
      EPI["Episodic Memory"] & ABS["Abstract Knowledge"]
    end
    CONS["Consolidación"] & RET["Recuperación"]
    ENVOUT["KnowledgeEnvelope (solo lectura)"]
  end
  subgraph EFONTL["EF-OnTL inmutable"]
    BUF["transfer_buffers[i] (UE nativa)"]
    TF["TF"] & SS["SS: select_teacher"] & TCS["TCS: higher_delta_confidence"]
    EXEC["learn_from_samples"] & UPD["Actualización DQN"]
  end
  AD["Adaptador C2ME-EF-OnTL: curaduría + telemetría"]
  OBS["Observer EF-OnTL (esquemas inmutables)"]

  E --> A0 & A1 & A2 & A3 & A4
  A0 & A1 & A2 & A3 & A4 --> ROLES
  ROLES -->|Expert: Experience| MR
  ROLES -->|Novice: situación + incertidumbre| MR
  MR --> ENC
  ENC --- SNN & HRR & MLP
  ENC --> MOF & CONS
  CONS --> EPI & ABS
  MOF & EPI & ABS --> RET --> ENVOUT --> AD --> BUF
  BUF --> SS & TCS
  TF --> SS --> TCS --> EXEC --> UPD --> A0 & A1 & A2 & A3 & A4
  SS & TCS --> OBS
```

---

## 3. Flujos Expert y Novice

### 3.1 Flujo Expert (8 pasos)

Fuente: `design/c2me/diagramas/flujo_expert.mmd`.

```mermaid
flowchart TD
  S1["1. Fin de episodio e (agente i)"] --> S4["3. Activación meta-rol Expert (siempre)"]
  S4 --> S2["2. Evaluación de calidad R_bar_i(e; w_R) vs theta_R (solo para consolidación)"]
  S2 --> S5["4. Publicación asíncrona de ExperienceEnvelope al Mentor (todas)"]
  S5 --> S6["5. Codificación estructural z = Encoder.encode_struct(context)"]
  S6 --> S7["6. Actualización de Memory of Familiarity (n, t_last, f, identidad)"]
  S7 --> S9["8a. Almacenamiento episódico (éxito y fracaso)"]
  S9 --> S8{"7. Consolidación: f, n, q >= theta_R, novedad"}
  S8 -->|No| S12["Persistencia versionada (sin Abstract)"]
  S8 -->|Sí| S11["8b. Abstract Knowledge"] --> S12
```

### 3.2 Flujo Novice (8 pasos)

Fuente: `design/c2me/diagramas/flujo_novice.mmd`.

```mermaid
flowchart TD
  N1["1. Detección de novedad contextual U_C2ME_i >= theta_U (independiente de UE de EF-OnTL)"]
  N1 --> N2["2. Activación meta-rol Novice"] --> N3["3. Consulta al Mentor"]
  N3 --> N4["4. Codificación estructural z_q"]
  N4 --> N5["5. Consulta de Memory of Familiarity"]
  N5 --> N6["6. Búsqueda en Cortical Memory (Episodic + Abstract)"]
  N6 --> N7["7. Identificación de experiencias y conocimiento relevante"]
  N7 --> N8["8. Entrega de CandidateSet al adaptador (NO learn_from_samples)"]
  N8 --> N9["EF-OnTL conserva TF, SS, TCS, ejecución y actualización"]
```

### 3.3 Definición formal de umbrales (configurables)

Notación: `N=5`, `e ∈ {1,…,1800}`, `r_{i,e}` recompensa del episodio. `UE` de EF-OnTL (`SARSrnd.py:38-133`) es RND: `u = MSE(pred_net(x), rnd_net(x))` con `x = concat(s,a,r,s')`; **alta = novedosa, baja = familiar**, y `select_teacher(avg_uncertainty)` elige la **menor**. Por requisito de independencia, el Novice **no** usa `UE`: define `U_C2ME(i,e) = γ (1 - f_MoF) + (1 - γ)(1 - max_sim_contexto)` con `γ = 0.5` configurable, calculado por el Mentor.

**Ventana de calidad**: `R̄_i(e; w_R) = (1 / |W_e|) Σ_{k∈W_e} r_{i,k}`, `W_e = {max(1,e-w_R+1),…,e}`, `w_R = 20` (configurable).

**Umbral de recompensa (solo consolidación; NO filtra publicación)**:

```
θ_R(env, e) = max( r_floor(env), Q_{p_R}( { R̄_j(e; w_R) : j = 0..N-1 } ) )
```

- `p_R = 0.75` (configurable), `r_floor(CartPole-v1) = 200` (50% de `max_episode_steps=400`), `r_floor(ALE/MsPacman-v5) = 0`.
- Justificación: en el baseline, `Q75/Q90` de recompensa son `176/496` (CartPole) y `470/730` (MsPacman). El piso impide consolidar episodios de calentamiento antes de aprender; en MsPacman gobierna el percentil.
- **Toda** experiencia se publica y almacena episódicamente; `θ_R` solo decide si contribuye a `Abstract Knowledge` (opción configurable `gate_episode_reward`).

**Umbral de novedad contextual (Novice, independiente de `UE` de EF-OnTL)**:

```
θ_U(env, e) = Q_{p_U}( { U_C2ME(j, e) : j = 0..N-1 } )
```

- `p_U = 0.75` (configurable); activación `Novice(i,e) = 1[U_C2ME(i,e) ≥ θ_U(env,e)]` (dirección: cuartil superior de novedad).
- Justificación: los cuantiles de `Ū` de EF-OnTL son incomparables entre entornos (`Q75=4.79e-2` vs `3.98e-3`) y pertenecen al estimador de SS; `U_C2ME` es escala `[0,1]` propia del Mentor y su umbral relativo por cohorte es estable y sin acoplamiento.
- Población y leakage: cuartiles calculados con histórico `≤ e`, mismo `env_id` y 5 agentes; si `n < 5` umbral desactivado; sin usar métricas eval-only (`source_recent_reward`, `source_rank`).

**Umbrales de memoria y consolidación** (configurables): `α = 0.1`, `θ_F = 0.5` (equivale a `n ≈ 7` exposiciones con `f = 1 - exp(-α n)`), `n_min = 3`, `θ_nov = 0.90` (similitud máxima a prototipo), `λ = 1/500` por episodio, `η_cons = 0.10`, `θ_sim = 0.70`, `k = 10`.

---

## 4. Modelo de datos de las experiencias

Todas las estructuras son propuestas de diseño, serializables a JSON/Parquet, con `encoder_id` y `schema_version`.

| Entidad | Campos obligatorios | Propósito |
|---|---|---|
| `Experience` | `exp_id`, `run_id`, `arm_id`, `env_id`, `seed`, `episode`, `agent_id`, `state`, `action`, `reward`, `next_state`, `done`, `episode_reward`, `reward_window`, `quality_q ∈ [0,1]`, `ue_uncertainty`, `meta_role=Expert`, `timestamp`, `provenance` | Transición completa + contexto de calidad; unidad de `Episodic Memory` |
| `Context` | `env_id`, `agent_id`, `episode`, `state`, `action`, `reward`, `next_state`, `done`, `avg_uncertainty` | Entrada a codificación estructural (la identidad se guarda aparte del vector) |
| `StructuralCode` | `encoder_id`, `encoder_version`, `representation` (`ndarray`, `sparse_keys` o `hrr_vector`), `dim`, `norm`, `normalized=True` | Representación intercambiable del contexto |
| `FamiliarityRecord` | `key=(env_id, agent_id, code_hash)`, `representation`, `count_n`, `t_first`, `t_last`, `familiarity_f`, `recency_r`, `exposure_context_ids` | `Memory of Familiarity` |
| `EpisodicRecord` | `Experience` + `StructuralCode` + `consolidated_proto_ids[]` + `retention_until` | `Episodic Memory` (trayectorias, estados, acciones, recompensas) |
| `AbstractPrototype` | `proto_id`, `centroid`, `support_n`, `quality_mean`, `quality_var`, `action_summary`, `confidence`, `t_created`, `t_updated`, `source_episode_ids[]`, `encoder_id` | `Abstract Knowledge` (patrones, relaciones, comportamientos) |
| `Candidate` | `candidate_id`, `origin ∈ {episodic, abstract, familiarity}`, `source_ref`, `similarity`, `quality`, `recency`, `relevance_score`, `reason`, `ue_annotation`, `budgetable` | Salida de recuperación; `budgetable` autoriza materialización en buffer |
| `KnowledgeEnvelope` | `query_id`, `novice_agent_id`, `env_id`, `episode`, `encoder_id`, `candidates[]`, `familiarity_prior`, `mo_f_stats`, `cortical_stats`, `latency_ms` | Contrato de salida del Mentor hacia el adaptador |
| `C2METrace` | `event_id`, `episode`, `meta_role`, `agent_id`, `threshold_used`, `codes_written`, `prototypes_touched`, `retrieval_metrics` | Telemetría aislada, nunca en CSV EF-OnTL |

**Codificación estructural vs episódica vs consolidación** (distinción explícita):

1. **Codificación estructural**: `z = Encoder.encode_struct(Context)` comprime *estructura* (condición estado-acción-transición) sin identidad de agente; sirve a MoF y a la búsqueda de similitud.
2. **Codificación episódica**: `EpisodicRecord` conserva el tuple `(s,a,r,s',done)` íntegro, recompensa, `UE` y procedencia; no se comprime ni se pierde información.
3. **Consolidación**: `AbstractPrototype` agrega varios `EpisodicRecord` en centroides/patrones con `support_n`, estadísticas de calidad y enlaces a `source_episode_ids`; es la única vía de creación de conocimiento abstracto.

---

## 5. Algoritmos de las dos memorias

### 5.1 Memory of Familiarity (corto plazo)

Entrada: `Context`, `StructuralCode`, `e`. Salida: `FamiliarityRecord`.

```
function familiarity_update(MoF, env_id, agent_id, z, e, alpha, lam):
    k = (env_id, agent_id, hash(z))
    if k not in MoF:
        MoF[k] = Record(repr=z, n=0, t_first=e, t_last=e, f=0.0)
    rec = MoF[k]
    rec.n += 1
    rec.t_last = e
    rec.f = 1 - exp(-alpha * rec.n)
    rec.recency = 1.0
    return rec

function familiarity_query(MoF, env_id, agent_id, z, e, lam):
    k = (env_id, agent_id, hash(z))
    if k not in MoF:
        return Record(f=0.0, n=0, recency=0.0, hit=false)
    rec = MoF[k]
    rec.recency = exp(-lam * (e - rec.t_last))
    return rec
```

Gestión: `TTL_MoF` configurable (por defecto 300 episodios sin acceso) y `capacity_MoF` con expulsión por menor `f * recency`. Registra identidad `(env_id, agent_id)` y representación estructural, frecuencia `n`, recencia y nivel `f`.

### 5.2 Cortical Memory (largo plazo)

Dos componentes con contratos separados:

- `EpisodicMemory.append(EpisodicRecord)` inmutable; `EpisodicMemory.search(z_q, k, metric)` devuelve los `k` registros por similitud estructural ponderada por calidad y recencia; `EpisodicMemory.get(exp_id)` para trazabilidad de prototipos.
- `AbstractKnowledge.upsert(prototype)` mantiene centroides y suficiencia; `AbstractKnowledge.search(z_q, k, metric)` devuelve prototipos activos (vivos según TTL/confianza); `AbstractKnowledge.link(proto_id, exp_id)` preserva procedencia.

---

## 6. Política de consolidación

Se ejecuta en el paso 7–8 del flujo Expert; **solo** las experiencias con `Expert=1` son candidatas.

```
function maybe_consolidate(Mentor, exp, rec, cfg):
    if rec.f < cfg.theta_F or rec.n < cfg.n_min or exp.quality_q < cfg.q_min:
        return null
    Mentor.EpisodicMemory.append(EpisodicRecord(exp, exp.structural_code))
    nearest, s_max = argmax_sim(exp.structural_code, Mentor.AbstractKnowledge.centroids())
    if s_max < cfg.theta_nov or nearest is null:
        proto = Prototype(centroid=exp.structural_code, support_n=1,
                          quality_mean=exp.quality_q, quality_var=0.0,
                          confidence=rec.f, source_episode_ids=[exp.exp_id])
        Mentor.AbstractKnowledge.upsert(proto)
        return proto
    proto = nearest
    proto.centroid = normalize((1 - cfg.eta_cons) * proto.centroid + cfg.eta_cons * exp.structural_code)
    proto.support_n += 1
    proto.quality_mean = update_mean(proto.quality_mean, exp.quality_q, proto.support_n)
    proto.quality_var = update_var(proto.quality_var, exp.quality_q, proto.support_n)
    proto.confidence = min(1.0, proto.confidence + cfg.eta_cons * rec.f)
    proto.t_updated = exp.episode
    proto.source_episode_ids.append(exp.exp_id)
    return proto
```

Reglas adicionales: (i) `q_min = θ_R` normalizado a `[0,1]` por entorno; (ii) decaimiento de `confidence` con `λ_abs` si no se actualiza en `TTL_abs=600` episodios y archivado (no borrado) cuando `confidence < 0.2`; (iii) todo prototipo conserva ≥1 `source_episode_id` (trazabilidad 100%); (iv) el conocimiento abstracto **nunca** sustituye al `transfer_buffer` original: solo califica candidatos.

---

## 7. Algoritmo de recuperación

Se ejecuta en los pasos 4–8 del flujo Novice.

```
function retrieve(Mentor, situation, env_id, agent_id, e, cfg):
    z_q = Mentor.Encoder.encode_struct(situation)
    prior = familiarity_query(Mentor.MoF, env_id, agent_id, z_q, e, cfg.lam)
    epi = top_k(
        [(sim(z_q, r.code) * r.quality_q * exp(-cfg.lam*(e-r.t)), r)
         for r in Mentor.EpisodicMemory.records(env_id)], cfg.k)
    abs = top_k(
        [(sim(z_q, p.centroid) * p.confidence, p)
         for p in Mentor.AbstractKnowledge.active(env_id)], cfg.k)
    for each candidate x:
        x.relevance_score = (cfg.beta_e * x.sim_e + cfg.beta_a * x.sim_a
                             + cfg.beta_q * x.quality + cfg.beta_r * x.recency
                             + cfg.beta_f * novelty_bonus(prior.f, cfg.familiarity_mode))
    candidates = filter(sort_desc(candidates, relevance_score), relevance_score >= cfg.theta_sim)
    return KnowledgeEnvelope(query_id, agent_id, env_id, e,
                             candidates[:cfg.k], prior, stats, latency_ms)
```

Pesos iniciales: `β_e=0.35`, `β_a=0.25`, `β_q=0.20`, `β_r=0.10`, `β_f=0.10`; `familiarity_mode ∈ {novelty_boost, familiarity_boost}` (por defecto `novelty_boost`, motivado por MsPacman). `budgetable=True` solo para candidatos con `ue_annotation` calculada mediante `UE.get_uncertainty` original. El algoritmo **no** elige teacher, **no** fija `B` y **no** ordena por `Δconf`.

---

## 8. Diseño de los tres encoders comparativos

### 8.1 Interfaz común (`StructuralEncoder`)

Operaciones **comunes** (todas las implementaciones las cumplen):

| Método | Contrato |
|---|---|
| `encode_struct(context) -> StructuralCode` | Vector o clave estructural normalizada; `dim`, `norm`, `encoder_id`, `version` |
| `encode_experience(experience) -> StructuralCode` | Por defecto delega en `encode_struct`; extensible por arquitectura |
| `similarity(code_a, code_b) -> float ∈ [0,1]` | Métrica propia normalizada al mismo rango |
| `retrieve_indices(query_code, codes, k) -> list[int]` | Aplica `similarity` sobre un índice de códigos |
| `update(signal) -> None` | Aprendizaje **específico** de cada arquitectura; puede ser no-op |
| `consolidate(records) -> list[Prototype]` | Produce centroides/templates en el espacio del encoder |
| `persist(path)` / `load(path)` | Serialización de representaciones y estado |
| `capabilities` | `learns_online`, `requires_normalization`, `representation_type`, `similarity_metric` |

No se comparte optimizador, función de pérdida ni calendario de actualización.

### 8.2 Especificación por arquitectura

| Dimensión | SNN | HRR | MLP |
|---|---|---|---|
| **Codificación** | Population/rank-order coding de `(s,a,r,s',done)` en trenes de spikes; `z` = vector de tasas o huella de tiempos de disparo | Binding VSA: `z = norm(s ⊛ B_s + a ⊛ B_a + r ⊛ B_r + s' ⊛ B_s')`, `d` potencia de 2 | `z = normalize(f_θ(concat(s,a,r,s',done,Δs)))`, embedding aprendido |
| **Similitud** | Coseno entre tasas o distancia de kernel de spike (Van Rossum) convertida a `[0,1]` | Producto interno normalizado + cleanup por diccionario de vectores | Coseno en espacio de embedding |
| **Recuperación** | `top_k` por similitud de huellas + filtro de calidad | `top_k` por correlación con cleanup, con umbral de colisión | `top_k` por cosine over `Episodic`/`Abstract` |
| **Actualización** | STDP local + escalado homeostático; sin backprop | Sin gradiente: actualización incremental de vectores de cleanup (EMA) | Minibatch Adam/SGD con objetivo contrastivo/auto-supervisado + replay |
| **Consolidación** | Templates de spikes estables; prototipo = plantilla de disparo ponderada por soporte | Centroide VSA en memoria de cleanup; prototipo = vector ligado normalizado | Centroide EMA en embedding; opcional cabeza de calidad **solo** para compuerta de consolidación |
| **Persistencia** | Tasas/tiempos, pesos sinápticos, parámetros STDP, semilla | Vectores de código, dictionary de cleanup, `d` | `state_dict`, buffer de prototipos, estado del optimizador |
| **Estrategia de aprendizaje** | Local, no supervisada, online | Determinista, sin entrenamiento gradiente | Gradiente, no supervisada/contrastiva, con riesgo de olvido |
| **Riesgo específico** | Sensibilidad a `dt`/tasa y estocasticidad | Colisiones de convolución y elección de `d` | Olvido catastrófico y sesgo de sobreentrenamiento |

Nota de equidad: los tres encoders tienen capacidades y costes distintos; se reportarán `dim`, parámetros, latencia y memoria por encoder y **no** se atribuirá superioridad sin controlar capacidad.

---

## 9. Interfaz C2ME–EF-OnTL (separación obligatoria)

### 9.1 Propiedad inmutable de componentes EF-OnTL

| Componente | Punto exacto del código actual | ¿C2ME puede modificarlo? |
|---|---|---|
| **TF** (cuándo) | `experiments/run_cartpole.py:350`, `experiments/run_pacman.py` bloque equivalente; `episode % TRANSFER_FREQUENCY == 0 and episode > 0`, `ep_start_sharing=600` | **No** |
| **SS** (fuente) | `src/transfer_methods/efontl/transferCoreEngine.py:56-107` (`select_teacher`, `mode=avg_uncertainty`, mínimo `get_avg_uncertainty()`) | **No** |
| **TCS** (contenido) | `transferCoreEngine.py:119-123` (`filter_delta_confidence`) y `:142-147` (`transfer_higher_delta_confidence`, orden por menor `Δconf = u_source - u_target`, top `B`) | **No** |
| **Ejecución** | `transferCoreEngine.py:146` → `agents/dueling_network.py:434` (`learn_from_samples`) | **No** |
| **Actualización** | `agents/dueling_network.py:361` (`observe`), `:364` (`train`) | **No** |
| **Disponibilidad / relevancia** | `transfer_buffers[i]` (contenido y anotación `UE`) | **Sí**, solo vía adaptador y con cuota |

### 9.2 Contrato de comunicación

1. **Entrada a C2ME** (solo lectura): `TransferContext` (`src/transfer_methods/base.py:8`), `r_{i,e}`, `Ū_i(e)`, `u(s,a)` y transiciones ya registradas por el bucle original.
2. **Salida de C2ME**: `KnowledgeEnvelope` con `Candidate[]` (origen, similitud, relevancia, `ue_annotation`), **sin** `teacher_index`, **sin** `B`, **sin** orden `Δconf`.
3. **Adaptador (único punto de acoplamiento)**: materializa hasta `ρ·B` candidatos (`ρ ∈ [0,1]`, por defecto `0.25`) en `transfer_buffers[i]` **antes** de `select_teacher`, calculando la incertidumbre de cada candidato con `UE.get_uncertainty` original (`src/transfer_methods/efontl/SARSrnd.py:68`). Así SS y TCS reciben escalares nativos y su código permanece intacto.
4. **Prohibiciones explícitas para C2ME**: llamar `select_teacher`, fijar `teacher_agent`, alterar `BATCH_TRANSFER_SIZE`, reordenar por `Δconf`, llamar `learn_from_samples`, mutar `agent.avg_reward` o `UE`, escribir en `experiments/results/efontl/` ni en `analysis/baseline_efontl/`.
5. **Variante B (shadow, sin materialización)**: el adaptador solo emite telemetría; `transfer_buffers` no se modifican. Sirve como control y como camino de mínimo riesgo (decisión D2).

### 9.3 Hallazgo en el andamiaje existente (requiere corrección en implementación)

- `src/c2me/protocol.py:72-73` redefine `exchange` una segunda vez (la primera en `:36-70` implementa el flujo baseline y la segunda devuelve `[]`): **bug de sombreado**.
- `src/c2me/protocol.py:95-133` (`C2MEProtocol.exchange`) posee la entrega (`target.learn_from_samples(payload)`) y delega `select_source`/`select_payload` en `TransferMethod`: **invierte la separación exigida**.
- `src/c2me/coordinator.py:47` delega en `protocol.exchange`, reproduciendo esa inversión.
- **Decisión de diseño**: en la fase de implementación (no ahora), `C2MEProtocol` debe convertirse en un servicio de conocimiento/ disponibilidad sin entrega, `TransferCoordinator` debe dejar de poseer `learn_from_samples`, y se elimina el método duplicado. Ver D5.

### 9.4 Diagrama de interfaz

Fuente: `design/c2me/diagramas/interfaz.mmd`.

```mermaid
sequenceDiagram
  participant AG as Agentes operativos (5)
  participant MN as Mentor Agent (C2ME)
  participant AD as Adaptador C2ME-EF-OnTL
  participant BF as transfer_buffers
  participant EF as EF-OnTL (inmutable)
  participant OB as Observer EF-OnTL
  AG->>MN: ExpertSubmission (fin de episodio, calidad)
  MN->>MN: encode_struct -> MoF -> consolidacion -> Episodic/Abstract
  AG->>MN: NoviceQuery (situacion, incertidumbre)
  MN->>MN: encode_struct -> MoF -> recuperacion
  MN->>AD: KnowledgeEnvelope (solo lectura)
  AD->>BF: materializar hasta rho*B con UE nativa
  EF->>EF: TF (ep_start_sharing, transfer_frequency)
  EF->>BF: SS select_teacher(avg_uncertainty)
  EF->>BF: TCS filter_delta_confidence + top-B
  EF->>AG: learn_from_samples(payload)
  EF->>OB: CSV originales intactos
  AD->>AD: telemetria C2ME aislada
```

---

## 10. Estructura de módulos propuesta

Árbol **propuesto**, no creado:

```
configs/c2me/
  cartpole_snn.json  cartpole_hrr.json  cartpole_mlp.json
  pacman_snn.json    pacman_hrr.json    pacman_mlp.json
  c2me_defaults.json          # umbrales, cuota, pesos, TTL; NUNCA toca configs originales
src/c2me/
  __init__.py
  roles.py                    # MetaRole, RoleAttribution
  comms.py                    # cola asincrona, IDs, ACK, reintentos, deduplicacion
  data_model.py               # Experience, StructuralCode, FamiliarityRecord,
                              # EpisodicRecord, AbstractPrototype, Candidate,
                              # KnowledgeEnvelope, C2METrace
  mentor.py                   # MentorAgent (sin Env ni política)
  memory_familiarity.py
  memory_cortical.py          # EpisodicMemory + AbstractKnowledge
  consolidation.py
  retrieval.py
  adapter.py                  # KnowledgeEnvelope -> transfer_buffer curation
  telemetry.py                # CSV/Parquet aislados
  protocol.py                 # redefinido: conocimiento/disponibilidad, sin entrega
  coordinator.py              # redefinido: sin learn_from_samples
  encoders/
    base.py                   # StructuralEncoder (interfaz común)
    snn.py  hrr.py  mlp.py
    registry.py
experiments/
  c2me_runner.py              # bucle aislado; reutiliza AGENT, UE, TransferBuffer,
                              # select_teacher, transfer_higher_delta_confidence
  c2me_provenance.py          # manifiesto por arm_id/run_id/encoder_id
analysis/c2me/                # CSV, figuras e informes separados del baseline
```

**Aislamiento de entrypoints**: los archivos `experiments/run_cartpole.py` y `experiments/run_pacman.py` **no se modifican**. El runner C2ME importa las mismas primitivas y reproduce el orden exacto de llamadas, insertando el adaptador solo entre `obs.on_episode_end` y el bloque de transferencia. Criterio de aceptación en implementación: con `c2me.enabled=false`, `c2me_runner.py` reproduce los CSV de transferencia del baseline para `(env, seed)` con diferencias nulas. Alternativa (hook dentro de entrypoints) requiere autorización explícita (D4).

---

## 11. Protocolo experimental

### 11.1 Matriz experimental definitiva (E0–E5; reconciliación Fase 0)

| ID | Configuración | Factor aislado | Estado |
|---|---|---|---|
| **E0** | EF-OnTL original | Referencia inmutable | **10 runs disponibles**; no reentrenar |
| **E1** | EF-OnTL + C2ME-HRR | Encoder HRR | Pendiente |
| **E2** | EF-OnTL + C2ME-SNN | Encoder SNN | Pendiente |
| **E3** | EF-OnTL + C2ME-MLP | Encoder MLP | Pendiente |
| **E4** | EF-OnTL + C2ME sin memoria persistente | Persistencia entre episodios | Pendiente (ver abajo) |
| **E5** | EF-OnTL + C2ME con recuperación aleatoria | Relevancia contextual del ranking | Pendiente |

- `volume_control` del diseño anterior **queda subsumido en E5**: mismo pool elegible, mismo `k`, mismo presupuesto y misma interfaz; solo cambia la regla de recuperación (uniforme aleatoria reproducible frente a ranking contextual).
- `shadow` **no se conserva como brazo**: pasa a modo de verificación de integración/telemetría en Fases 3 y 5. No se añaden brazos nuevos.
- **E4 (definición operacional)**: al inicio de cada episodio se vacían `MoF`, `EpisodicMemory` y `AbstractKnowledge`; el Mentor procesa las publicaciones y consultas del episodio actual, conservando `transfer_buffers` originales y la transferencia EF-OnTL; el adaptador iguala el presupuesto `k` desde el conjunto elegible del episodio y registra `eligible_pool_size`. Usa HRR para no introducir un segundo factor frente a E1.
- El método EF-OnTL es idéntico en los 6 brazos; no se incluye brazo sin transferencia porque exigiría modificar TF (§13).

### 11.2 Preguntas de investigación e hipótesis

- **RQ1 / H1 (efectividad, MsPacman)**: E1–E3 mejoran `last200_reward`, `AUC` y `cumulative_reward` frente a E0 bajo `ρ ≈ +0.47`; en CartPole se exige no degradación `Δ ≥ -15` (techo 500, `ρ = -0.90`).
- **RQ2 / H2 (eficiencia)**: E1–E3 reducen `episodes_to_threshold` e `interactions_to_threshold` frente a E0, con umbrales pre-registrados: CartPole `R*=475` (secundario `300`), MsPacman `R*=450` (secundario `400`), sobre media móvil de 20 episodios, censura en 1800.
- **RQ3 / H3 (codificación)**: HRR, SNN y MLP difieren en `last200_reward`, `AUC`, `episodes_to_threshold`, `encode_ms`, `retrieve_ms` y coste, con idénticos contextos, experiencias, presupuesto e interfaz.
- **E4/E5**: E4 aísla el valor de la persistencia/consolidación; E5 aísla el valor del ranking contextual frente a recuperación aleatoria con igual presupuesto.

### 11.3 Variables

- **Independientes**: `experiment_id ∈ {E0..E5}`, `encoder_id ∈ {hrr, snn, mlp}`, `persistence ∈ {on, off}`, `retrieval ∈ {contextual, random}`, `environment`, `θ_R`, `θ_U`, `ρ`.
- **Dependientes**: RQ1 `last200_reward`, `AUC`, `cumulative_reward`; RQ2 `episodes_to_threshold`, `interactions_to_threshold`, `AUC`; RQ3 métricas RQ1/RQ2 + `encode_ms`, `retrieve_ms`, `encoder_params`, `memory_mb`; más métricas de recuperación, consolidación y transferencia (§12).
- **Controladas**: semillas `{7,21,42,84,123}`, 1800 episodios, 5 agentes, `TF=200`, `ep_start_sharing=600`, `B=5000`, `evaluation_range=5`, `source_selection_mode=avg_uncertainty`, CPU, configs originales congeladas, presupuesto de almacenamiento constante.

### 11.4 Semillas, comparación y presupuesto

- **Diseño pareado por `(environment, seed)`**: mismas 5 semillas del baseline en E1–E5; E0 se reutiliza sin reentrenar.
- **Ejecuciones nuevas**: 5 brazos (E1–E5) × 5 semillas × 2 entornos = **50 ejecuciones**; con tiempos medios del baseline (`1089.55 s` CartPole, `5537.92 s` MsPacman) ⇒ **≈ 46.0 h CPU** + overhead de codificación (a medir en piloto). Comparación confirmatoria E0–E3 = 30 ejecuciones nuevas (≈ 27.6 h + overhead).
- **Piloto obligatorio (Fase 5)**: 100–300 episodios, semillas `{7,42}`, 2 entornos, E1–E5, para verificar regresión E0 con `c2me.enabled=false`, latencia, estabilidad de umbrales, aislamiento de E4/E5 y calibración del presupuesto de almacenamiento.
- **Análisis estadístico**: diferencias pareadas por `(env, seed)`; bootstrap pareado `B=10000` (`np.random.default_rng(20261226)`); IC 95% y `Hedges g_z`; Holm sobre comparaciones múltiples por entorno; **CartPole y MsPacman separados**; episodios **no** tratados como observaciones independientes; sin afirmaciones causales. Endpoint primario: `last200_reward` en MsPacman.

### 11.5 Ablaciones

| Ablación | Objetivo | Alcance recomendado |
|---|---|---|
| `MoF` sola vs `Cortical` sola vs ambas | Separar recencia/familiaridad de conocimiento consolidado | Piloto 300 eps, semillas `{7,42}` |
| `Episodic` solo vs `Abstract` solo vs ambos | Cuantificar valor de la consolidación | Piloto 300 eps |
| `encoder frozen` vs `online update` | Aislar aprendizaje del encoder frente a codificación fija | Piloto 300 eps |
| `ρ ∈ {0, 0.10, 0.25, 0.50}` | Sensibilidad a la cuota de disponibilidad | Piloto + confirmación del mejor `ρ` |
| `p_R ∈ {0.50, 0.75, 0.90}`, `p_U ∈ {0.50, 0.75, 0.90}` | Sensibilidad de umbrales | Piloto |
| `novelty_boost` vs `familiarity_boost` | Dirección del prior de familiaridad | Piloto, MsPacman |

---

## 12. Métricas e hipótesis (definición operativa)

| Familia | Métricas | Origen / fórmula |
|---|---|---|
| **Recuperación** | `Recall@k`, `MRR`, `nDCG@k`, `HitRate@k`, `familiarity_calibration` (Brier/ECE), `latency_ms/query`, `index_size` | Relevancia *eval-only* definida a posteriori por calidad/episodio de la experiencia recuperada; nunca usada por el algoritmo |
| **Consolidación** | `#prototypes`, `support_mean`, `consolidation_rate = #abstract_updates / #expert_events`, `survival_rate` tras `TTL_abs`, `purity = 1 - var(q)` intra-prototipo, `compression_ratio = |M_abs| / |M_epi|`, `traceability_coverage = % prototipos con source_episode_ids` | Telemetría C2ME |
| **Aprendizaje** | `episode_reward`, `last100_mean`, `last200_mean`, `median`, `slope_per_100_episodes`, `agent_level_effects` (Δ vs media del run, `g_z`), `episode_length`, `environment_steps` | Mismo esquema que `analysis/baseline_efontl/` |
| **Transferencia** | `available / requested / returned_candidates / learned_experiences`, `transfer_status`, `source_uncertainty`, `source_recent_reward`, `estimated_quality_rank`, `observed_quality_rank`, `rank_gap`, `Δconf` cuantiles, `c2me_origin_fraction`, `c2me_relevance` | CSV EF-OnTL intacto + telemetría C2ME separada |
| **Coste** | `wall_seconds`, `encoder_train_seconds`, `encoder_params`, `memory_mb` | Manifiesto de procedencia |

Hipótesis H1–H5 se evalúan sobre estas métricas según §11.2 y §11.4.

---

## 13. Riesgos y limitaciones

1. **Confounder volumen vs relevancia**: inyectar experiencias aumenta `available_experiences`. Mitigación: cuota `ρ` fija y brazo `efontl_volume_control` (C2).
2. **Efecto indirecto sobre SS**: aunque `select_teacher` no cambia, sus entradas `transfer_buffers` incluyen candidatos curados y podrían desplazar `get_avg_uncertainty()`. Mitigación: anotación `UE` nativa, `ρ` acotado, capa `shadow` (C1) y reporte explícito de `source_uncertainty` pre/post curaduría.
3. **Techo de CartPole (500)**: potencia limitada para detectar mejoras; endpoint confirmatorio en MsPacman.
4. **Equidad entre encoders**: SNN, HRR y MLP difieren en capacidad, estocasticidad y coste; se reportan parámetros y latencia y no se declara ganador sin control de capacidad.
5. **Colisiones HRR / olvido MLP / sensibilidad SNN**: riesgos específicos tratados en §8.2 y monitorizados en piloto.
6. **Reproducibilidad Git**: `git_dirty=True` y `git_diff_hash` volverán a variar; cada brazo nuevo requiere manifiesto propio sin tocar `provenance_runs.csv` del baseline.
7. **Rutas legacy**: el runner C2ME debe aislar `results_csv`, `models_dir` y telemetría por `arm_id/run_id` para no sobrescribir los CSV/modelos históricos (`limitaciones_experimentales.md:7`).
8. **Causalidad heredada**: sin brazo sin transferencia no puede atribuirse causalmente a C2ME ninguna ganancia absoluta; las comparaciones son relativas entre brazos con el mismo TF/SS/TCS.
9. **Umbrales adaptativos dependientes de la cohorte**: en fases tempranas de MsPacman (recompensas bajas y similares) `θ_R` puede ser inestable; se recomienda `warmup_C2ME` configurable (p. ej. `e ≥ 100`) y sensibilidad en ablación.

---

## 14. Decisiones que necesitan aprobación explícita

| ID | Decisión | Recomendación |
|---|---|---|
| **D1** | Mentor Agent como entidad independiente sin entorno/política; meta-roles atribuidos por evento | Aprobar |
| **D2** | Mecanismo de acoplamiento: **Variante A** (curaduría de `transfer_buffers` antes de TF/SS/TCS con `UE` nativa y cuota `ρ=0.25`); `shadow` queda como modo de test (no brazo) | Aprobar A |
| **D3** | Umbrales adaptativos por cohorte: `θ_R` solo para consolidación (publicación universal), `θ_U=Q₀.₇₅` sobre `U_C2ME` independiente de `UE`, `w_R=20`, `θ_F=0.5`, `n_min=3`, `θ_nov=0.90`, `ρ=0.25` | Aprobar |
| **D4** | Aislamiento vía `experiments/c2me_runner.py` que reutiliza primitivas originales, **sin tocar** `run_cartpole.py`/`run_pacman.py` | Aprobar |
| **D5** | En implementación, redefinir `src/c2me/protocol.py` y `coordinator.py` (eliminar `exchange` duplicado y quitarles la entrega `learn_from_samples`) | Aprobar |
| **D6** | Tres encoders con interfaz común y estrategias de aprendizaje divergentes (SNN-STDP, HRR-VSA sin gradiente, MLP contrastivo) | Aprobar, con registro de coste/parámetros |
| **D7** | Matriz definitiva E0–E5 (§11.1), 5 semillas pareadas/entorno, piloto → 50 ejecuciones nuevas (30 para E0–E3), ≈46.0 h CPU + overhead | Aprobar secuenciación piloto → confirmatorio |
| **D8** | Política de consolidación y prior por defecto `novelty_boost`, con persistencia versionada y TTL | Aprobar |
| **D9** | Telemetría C2ME en directorio y esquema separados; auditoría/procedencia nueva por brazo sin modificar `experiments/results/efontl/` ni `analysis/baseline_efontl/` | Aprobar |
| **D10** | Endpoint primario `last200_reward` en MsPacman + `nDCG@10`, margen de no degradación `-15` en CartPole y análisis pareado bootstrap/Holm | Aprobar |

**Reconciliación Fase 0**: ver `design/c2me/F0_auditoria_y_reconciliacion.md` (auditoría del código real, dirección de `UE`, publicación asíncrona universal, definición de E4/E5 y decisiones `F0-D1..F0-D5`).

**Estado actual**: diseño reconciliado con la matriz E0–E5 y RQ1–RQ3. Se detiene aquí y espera aprobación explícita para iniciar la Fase 1.
