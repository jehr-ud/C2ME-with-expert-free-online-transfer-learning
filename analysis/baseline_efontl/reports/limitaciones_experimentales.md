# Documento de limitaciones experimentales

1. **Ausencia de control sin transferencia**: los 10 runs ejecutan EF-OnTL con transferencia activa desde el ep 600; no puede atribuirse causalmente a la transferencia ninguna ganancia de recompensa.
2. **Tamaño muestral**: 5 semillas independientes por entorno; potencia estadística limitada e IC 95% amplios.
3. **Dispositivo**: ejecución en CPU (aunque MPS estaba disponible); los tiempos de wall-clock no son comparables con logs históricos en CUDA.
4. **Techo y escala**: CartPole satura en 500; MsPacman no tiene techo equivalente y presenta mayor variabilidad; no se agrupan en una distribución única.
5. **Métricas inferidas**: `learned_experiences` se infiere de la regla original de `transfer_higher_delta_confidence` (`learn_from_samples` no retorna valor); `training_loss` no está expuesta por `DDQNAgent.train()` y queda vacía.
6. **Métricas de evaluación pasivas**: `source_recent_reward` y `source_rank` se registran desde `rewards_histories` sin intervenir en la decisión de la SS; no son señal utilizada por el algoritmo.
7. **Rutas legacy**: los `.pth` y CSV legacy se escriben en rutas derivadas de `config.experiment`; un reintento de la misma semilla podría sobrescribirlos (existen backups de seed 7 en `<run_id>/legacy_backup/`).
8. **Trazabilidad Git**: `git_dirty=True` y `git_diff_hash` varía por ejecución porque el hash incluye el árbol rastreado con artefactos generados; el código EF-OnTL y las configs efectivas permanecen congelados (ver `reports/reproducibilidad_baseline.md`).
9. **Sin análisis comparativo de protocolos**: en esta fase no se comparan SNN, HRR, MLP ni se implementa C2ME.
