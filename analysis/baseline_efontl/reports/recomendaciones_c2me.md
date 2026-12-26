# Recomendaciones para diseñar la fase experimental C2ME

1. **Control experimental explícito**: incluir al menos (a) EF-OnTL sin transferencia (TF activo pero sin aprendizaje de experiencias transferidas) y (b) EF-OnTL puro congelado, antes de atribuir efecto a C2ME; mantener semillas `7,21,42,84,123` apareadas.
2. **Unidad y potencia**: aumentar el número de semillas independientes (p. ej. 10-20 por condición) o usar diseño apareado por semilla con análisis a nivel de ejecución; justificar potencia antes de lanzar la fase.
3. **Congelamiento verificable**: commit Dedicated para la fase C2ME sin artefactos generados en el índice Git (o hash sobre rutas de código/config únicamente) para que `git_diff_hash` sea estable y comparable entre runs.
4. **Separación de métricas**: conservar la distinción `algo_*` vs `eval_*`; en C2ME registrar qué señal usa el coordinador, selección de fuente, presupuesto y coste de comunicación, sin mezclar con la recompensa observada usada solo para evaluación.
5. **Diseño por entorno**: evaluar CartPole y MsPacman por separado; en CartPole considerar métricas adicionales al techo 500 (p. ej. pasos hasta convergencia, estabilidad de las últimas 200 ventanas), y en MsPacman estratificar por episodio y agente.
6. **Pre-registro**: fijar hipótesis, métrica primaria (recompensa media últimos 200 episodios a nivel de semilla), análisis estadístico y criterios de aceptación antes de ejecutar C2ME.
7. **Reproducibilidad de artefactos**: conservar `config.resolved.json`, `manifest.json`, logs y hashes SHA-256 por `run_id`, y respaldar legacy antes de cualquier reintento.
