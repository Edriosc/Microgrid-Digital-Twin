# Migrogrid-Digital-Twin

## Gemelo digital energético para control terciario de una microrred PV–BESS

Proyecto de investigación del curso Control Avanzado de Micro-Redes, Universidad de Chile.

**Estado al 5 de diciembre de 2026:** planta eléctrica, interfaz RPC, automatización, modelo energético del BESS, pronósticos causales, control reactivo y MPC implementados y probados. Gemelo energético, realizaciones virtuales causales, Monte Carlo emparejado y oráculos de referencia implementados. DT-08A: diagnóstico anual de 2018 completado. DT-08B: campaña Monte Carlo estratificada reducida en ejecución local, resultados pendientes. Supervisor definitivo, integración supervisada en PLECS y prueba independiente 2019 todavía pendientes.

**Rama activa:** `feature/tertiary-control`. Los módulos hasta DT-08A figuran en el árbol remoto verificado antes de esta actualización. DT-08B se entregó localmente; su publicación y validación de integración están pendientes. El documento ampliado de continuidad se mantiene fuera de GitHub.

## 1. Objetivo y alcance

Determinar si un supervisor asistido por un gemelo digital energético puede mejorar el peak shaving de una microrred AC conectada a distribución frente a la incertidumbre del pronóstico de demanda y FV. La planta eléctrica de referencia se simula en PLECS; el gemelo independiente en Python representa la microrred completa en términos energéticos, no solo el SOC. FV y BESS se modelan en forma agregada, un equivalente por flota.

La evaluación considera baseline sin despacho, reactivo, MPC, una regla conservadora (menor consigna firmada), selección basada en políticas puras y alternativas de supervisor con continuaciones deterministas o estocásticas. No se presupone que el supervisor supere al MPC. El oráculo de conocimiento perfecto es exclusivamente una referencia diagnóstica, no una política operativa. El proyecto es una validación en simulación, no una instalación física.

## 2. Arquitectura y causalidad

```mermaid
flowchart TD
    D["Datos históricos UCSD"] -->|Perfil real del intervalo| P["Planta eléctrica PLECS"]
    D -->|Entrenamiento e historia previa| F["Pronóstico causal nominal"]
    P -->|Observaciones completadas| F
    P -->|Medición y SOC| R["Reactivo"]
    P -->|Medición y SOC| M["MPC"]
    F --> M
    F --> U["Generador de residuos empíricos"]
    U -->|Una trayectoria perturbada| G["Gemelo energético"]
    P -->|SOC y peak histórico| G
    R -->|Acción candidata| G
    M -->|Acción candidata e historial| G
    G -->|Métricas de continuaciones virtuales| S["Supervisor pendiente"]
    R --> S
    M --> S
    S -->|Una única acción seleccionada| P
    P --> E["Registro y evaluación"]
```

La selección del supervisor sigue pendiente. En las pruebas actuales se aplica directamente la política de referencia. El futuro real nunca es entrada de un controlador ni del gemelo operativo. Cada intervalo virtual se decide antes de revelar sus potencias; la medición completada actualiza el predictor. En Monte Carlo, ambas acciones iniciales se evalúan con la misma trayectoria perturbada y las mismas selecciones futuras de controlador por par. La aleatoriedad se limita a la evaluación virtual. No se compromete una secuencia de acciones futura; se ejecutará solo la consigna elegida para el siguiente intervalo.

## 3. Planta de referencia

Microrred AC trifásica equilibrada de una barra, conectada permanentemente a una red equivalente de Thévenin. Convertidores promediados grid-following, filtros LC, impedancias de conexión, PLL compartido, control PI de corriente dq y carga PQ variable. No se utiliza PWM ni droop.

| Parámetro | Valor de diseño / ensayo |
|---|---:|
| Tensión nominal entre líneas | 400 V RMS |
| Frecuencia | 50 Hz |
| Potencia máxima FV | 65,31 kW |
| Potencia nominal inversor FV | 75 kVA |
| Demanda máxima del dataset | 130,70 kW |
| BESS | ±50 kW / 100 kWh |
| Potencia aparente nominal BESS | 60 kVA |
| SOC inicial / mínimo / máximo físicos | 60 % / 20 % / 90 % |
| SOC operativo del modelo energético | 20,1 % – 89,9 % |
| Factor de potencia de la carga | 0,95 inductivo (supuesto) |
| Resistencia paralela por fase de carga PQ | 100 Ω (solución adoptada en las pruebas) |
| Factor de compresión temporal | 60 |
| Resolución histórica | 15 min |
| Período terciario simulado | 15 s |
| Duración de un día normal simulado | 1440 s |

La resistencia paralela resuelve la dependencia topológica de estados y aporta amortiguamiento; se introdujo compensación nominal de su consumo (1,6 kW a 400 V). Su consumo varía con la tensión; la compensación nominal no es exacta para toda condición.

Convenciones: P_PCC > 0 es importación; P_BESS > 0 es descarga; P_FV > 0 es generación; P_load > 0 es consumo. PLECS usa W/var y segundos de simulación; Python usa kW/kvar, kWh y horas o timestamps. SOC en pu en las interfaces. Definir explícitamente la frontera de medición para distinguir balance de barra y pérdidas.

**Solver operacional RPC:** RADAU, MaxStep = 0,02 s, RelTol = 1e-5, AbsTol = 1e-4, InitStep automático; Timeout = 120 s por llamada. El modelo publicado conserva AbsTol Auto para ejecución manual; Python sobrescribe la tolerancia explícitamente. La restauración con Auto provocaba pasos efectivos próximos a 10 µs; con AbsTol explícita se recuperaron aproximadamente 435 µs. Se validó equivalencia energética y convergencia local de dos transitorios activos (RPC-06b), no estabilidad global ni todo el rango operacional.

## 4. Datos y reproducibilidad

Fuente: UCSD Microgrid Database, Silwal et al. (2021), [DOI: 10.1063/5.0038650](https://doi.org/10.1063/5.0038650). Se utilizan Rady Hall (demanda) y SDSC PV (generación), de instalaciones distintas; la microrred estudiada es hipotética.

- 2015–2019: 175.296 intervalos de 15 minutos, 175.281 completos (99,991 %).
- Entrenamiento: 2015–2017. Validación: 2018. Prueba final: 2019.
- Fechas originales en America/Los_Angeles; conversión a UTC preservando transiciones de horario de verano. No suavizar peaks ni rellenar indiscriminadamente los faltantes.
- 2019 queda reservado: no utilizarlo para dimensionamiento, ajuste de hiperparámetros ni calibración de perturbaciones o supervisor.

Desde la raíz del repositorio, con un entorno Python y las dependencias instaladas:

```bash
python -m pip install -r requirements.txt
python src/eda_clean.py
python src/bess_sizing.py
python src/electrical_design.py
```

El EDA genera `results/eda/clean_15min.csv` y archivos de auditoría; el dimensionamiento genera `results/sizing/sizing_summary.csv`; el diseño eléctrico genera parámetros en `results/electrical/`. Véanse [EDA](docs/eda.md) y [diseño eléctrico](docs/electrical_design.md).


## 5. Estado técnico y evidencia

| Etapa | Estado |
|---|---|
| EDA, sizing, diseño eléctrico y planta AC | Implementados; `plecs/Micro-grid.plecs` canónica. |
| Energy Monitoring, RPC-01–07, AUTO-01–05, CAUSAL-01–05 | Validados en las condiciones ensayadas; interfaz de 23 canales y primera acción cero. |
| BESS-01–05 | Modelo cuadrático calibrado y validado en trayectorias y pruebas de límites. |
| CTRL-01–03 | Reactivo `pv_only`, umbral 80 kW; screening y cuatro ensayos PLECS completados. |
| FORECAST-01–04 | Pronóstico adaptativo, diagnóstico de residuos y generador empírico implementados. |
| MPC-01–03 | Optimización ponderada, evaluación anual, adaptador causal y dos ensayos MPC en PLECS completados. |
| DT-01–03 | Núcleo energético, rollouts causales, perturbación cronológica. |
| DT-04–06 | Monte Carlo emparejado, sensibilidad preliminar a N y p, diagnóstico en casos particulares. |
| DT-07 | Oráculo independiente con conocimiento perfecto, dos restricciones de carga. |
| DT-08A | Screening anual de ambos oráculos completado: 365 días. |
| DT-08B | Muestreo y campaña implementados localmente; campaña reducida en ejecución, análisis pendiente. |
| DT-08C, SUP-01–03, EXP-01 | Pendientes. |

### Modelo energético y control

Convenciones: u=P_BESS>0 descarga, d=P_load−P_FV, P_PCC=d−u. Para E_nom=100 kWh, dt=0,25 h y a=0.0006098708061170931 kW^-1:

`SOC[k+1] = SOC[k] - dt/E_nom * (u[k] + a*u[k]^2)`.

Pérdidas nominales a*u², límite ±50 kW y SOC operativo [.201,.899]. El modelo se validó en ensayos independientes de potencia (RMSE 1,424 Wh por intervalo); no extrapolar a toda condición física. `bess_model.py` calcula límites energéticos sin clipping artificial del SOC. Protecciones eléctricas PLECS independientes.

El reactivo descarga según exceso de neta observada sobre 80 kW y carga según excedente FV observado, con límite energético y retardo de un intervalo. No garantiza peak ≤80 kW ni recarga exclusivamente FV real.

El MPC utiliza horizonte móvil H=min(96, intervalos hasta medianoche local), horizonte de control igual al de predicción, y aplica solo u[0]. Su función objetivo es:

```text
J = z/80
    + (10/H) * sum_j (max(d_hat[j] - u[j] - 80, 0)/80)^2
    + (0.1/H) * sum_j (u[j]/50)^2
```

Restricciones: z≥d_hat[j]−u[j], z≥max(0,peak_hist), u[j] entre −min(50,max(−d_hat[j],0)) y 50, dinámica energética y límites SOC. Transformación monótona w=u+a*u², SLSQP con recuperación y cotas convexas LP. Sin objetivo terminal obligatorio. Los pesos fueron seleccionados en desarrollo, no equivalen a pesos de un supervisor ya calibrado.

### Resultados de referencia en 2018

365 días independientes, reinicio diario SOC=.60 y mismos perfiles. Simulación energética:

| Indicador | Baseline | Reactivo | MPC |
|---|---:|---:|---:|
| P95 de peak diario [kW] | 99,938 | 93,125 | 90,919 |
| Peak diario medio [kW] | 75,823 | 74,556 | 71,416 |
| Peak máximo [kW] | 113,858 | 113,858 | 107,634 |
| Excedencia media [kWh/día] | 9,918 | 4,313 | 4,037 |
| Throughput medio [kWh/día] | 0 | 11,244 | 16,935 |
| SOC final medio [pu] | 0,600 | 0,565 | 0,436 |

MPC gana al reactivo en 295 días, empata en 47 y pierde en 23. No interpretar menor importación por mayor descarga del SOC inicial como ahorro sostenible: no se impone SOC terminal común.

Validación eléctrica diaria: dos fechas preseleccionadas (2018-02-01 y 2018-12-05), baseline/reactivo/MPC, seis casos de 96 intervalos. Peaks [kW]:

| Fecha | Baseline | Reactivo | MPC |
|---|---:|---:|---:|
| 2018-02-01 | 100,981 | 97,389 | 91,363 |
| 2018-12-05 | 113,764 | 113,764 | 107,559 |

Diferencia de peak energético vs PLECS inferior a 0,1 kW en estos ensayos. No constituye validación estadística de todos los días ni garantía de estabilidad global. Resultados en `results/ctrl03/` y `results/mpc/plecs_validation/`.

## 6. Interfaz y causalidad

Contrato RPC vigente: 23 canales escalares (Time separado). Primeros 20: E_import, E_export, E_PV, E_discharge, E_charge, E_load [kWh]; P_PCC_avg, P_PV_avg, P_BESS_avg, P_load_avg, P_peak [kW]; E_residual [kWh]; SOC [pu]; Va/Vb/Vc [V]; I_BESS_d/q [A]; P_BESS_W [W]; V_DC_BESS_V [V]. Se añadieron al final P_PCC_meas_W (From P3), P_PV_meas_W (P5), P_load_meas_W (P_load), índices 20–22 (Outports 11–13). No modificar el orden.

`PlecsInterface` usa XML-RPC, ModelVars P_BESS_ref_W y Q_BESS_ref_var=0, SystemState e InitialSystemState. `step(p_ref_kw)` avanza 15 s simulados y devuelve StepResult; verifica tiempos, dimensiones, finitud, continuidad de energía/SOC y coherencia de promedios. `reset()` no simula; observation=None antes del primer paso. No reintentar automáticamente llamadas fallidas.

La simulación RPC es bloqueante. CAUSAL-02 comprobó que la observación de frontera es anterior al cambio ZOH del perfil; CAUSAL-03 comprobó que las decisiones coinciden con historial idéntico y divergen al adquirir observaciones distintas. CAUSAL-04/05 evidenciaron violación transitoria del umbral y recarga desde red por retardo. El reactivo utiliza P_load−P_PV medidos en la frontera anterior y SOC al decidir; primera acción cero si no existe observación. No hay acceso a mediciones intermedias durante step().

**Decisión del 2 de diciembre:** conservar RPC, período de 15 min energéticos para medición/control y retardo de un intervalo. No implementar ventana de observación, interpolación de perfiles, multirrate ni traslado del reactivo a PLECS. FMI, DLL/TCP y desacoplamiento de períodos quedan como mejoras futuras. El retardo puede perjudicar al reactivo frente al MPC; comparar con mismo calendario e información causal, no atribuir toda mejora exclusivamente al método predictivo.


## 7. Pronóstico e incertidumbre

El predictor elegido es `daily_adaptive`. Para cada señal, en la frontera k y j=0,...,H−1:

`P_hat[k+j|k] = max(0, P[k+j−96] + lambda^(j+1)*(P[k−1]−P[k−97]))`.

Lambda carga=.97, FV=.91; calibración temporal dentro de 2015–17, selección de método en 2018. Rezagos exactos en UTC, perfil histórico congelado como respaldo, 97 intervalos de historia. Pronóstico intradiario cada 15 min; no se emite únicamente a medianoche. Primera consigna cero cuando no existe observación de la planta. Valores FV negativos pequeños se conservan en el registro de mediciones y se truncan solo al alimentar predictor.

FORECAST-03 construyó 34.945 ventanas completas de residuos conjuntos carga/FV de 2018 (real−nominal, 96 leads). El generador selecciona una ventana condicionada por hora local de emisión y régimen de peak nominal, con niveles de respaldo; usa clipping físico de carga y FV. En desarrollo 2018 solo se permiten ventanas completas terminadas antes del inicio local de la jornada (DT-03); no se recurre a donantes futuros. En 2019 podrá usarse la biblioteca 2018 congelada, una vez habilitado el test final. Una perturbación por decisión; varias semillas en diagnóstico no significan multiescenario operacional.

## 8. Gemelo, Monte Carlo y oráculo

`digital_twin.py` implementa transiciones y métricas energéticas. `twin_rollout.py` compara políticas puras; `twin_uncertainty.py` sincroniza y genera trayectoria común. DT-04 `twin_monte_carlo.py` evalúa N pares: primera acción MPC/reactiva fija, y desde k+1 selección Bernoulli(p) emparejada. Cada trayectoria actualiza su propio estado e historial; se actualiza el historial del MPC aun durante intervalos reactivos, sin resolver optimizaciones innecesarias. El costo diagnóstico es peak/80. La función ponderada de evaluación admite excedencia, throughput y déficit terminal, pero sus pesos definitivos no están seleccionados. Las métricas y el SE emparejado son condicionales a la trayectoria virtual.

`twin_oracle.py` minimiza el peak futuro incluyendo histórico, fijando cada acción inicial, con conocimiento perfecto de la trayectoria. Bisección independiente y comprobación LP; modos `pv_only` y `grid_relaxed`. El relajado permite carga desde red y es la referencia de cota inferior general; pv_only no es cota garantizada para rollouts con carga accidental desde red. La preferencia del oráculo no es una decisión óptima bajo incertidumbre.

Un caso DT-04 (1 feb 2018, 15:30, N16, p=.5) dio delta de peak MPC−reactivo +0,196 kW; el oráculo FV dio −2,514 kW. Esta inversión motivó el diagnóstico anual. No generalizar pruebas DT-05/06 de un solo día.

### DT-08A: diagnóstico anual completado

Dos políticas generadoras de estados, 365 días; 70.080 condiciones (59.107 acciones iguales, 10.973 distintas), 10.939 comparables con oráculo histórico y virtual. 43.824 filas de oráculos (dos modos y dos trayectorias, no muestras independientes).

Oráculo histórico con restricción FV, condiciones de acciones distintas: 3.590 prefieren MPC, 1.173 reactivo, 6.210 empate o no resuelto. La regla conservadora discrepa en 3.640 de 4.763 preferencias resueltas. No hay preferencia universal por conservar energía. Concordancia histórico/virtual 70,58% total y 82,73% cuando ambos tienen ganador definido; 654 inversiones, MAE de diferencia de peak 0,832 kW.

En condiciones comunes, regret medio de selección respecto del oráculo histórico FV: siempre MPC 0,0533 kW, oráculo virtual (MPC en empates) 0,1393 kW, siempre reactivo 1,1915 kW, regla conservadora 1,2180 kW. El gemelo aún no demuestra aportar valor suficiente frente a siempre MPC. La frecuencia de preferencia reactiva aumenta en condiciones críticas de mayor MAE nominal (asociación descriptiva sensible a la restricción de carga); no demuestra causalidad ni superioridad en lazo cerrado.

### DT-08B/08C: campaña actual

Muestreo en dos etapas: mes, día y franja horaria ocupada dentro de día. Probabilidades de inclusión y pesos inversos; no seleccionar por preferencia o regret del oráculo. La campaña original (480 estados, 3 semillas, N16) se redujo por costo computacional. Diseño reducido: 60 días, 239 estados esperados, una perturbación seed42, N8 para p=.5 y un par por p=0 y p=1; 4.780 trayectorias. Resultado aún pendiente. Los prefijos cronológicos de la campaña original no representan el año.

Comparar selectores puros, continuación MPC/reactiva, Bernoulli, virtual óptimo y referencias siempre MPC/reactivo/conservador. Analizar por separado error de continuación (delta_MC−delta_virtual) y de escenario (delta_virtual−delta_histórico); regret de selección, concordancia, efecto y coste computacional. Usar ponderación de muestreo y considerar dependencia temporal por bloques/días, no inferencia iid sobre filas, modos ni pares. El oráculo histórico se usa exclusivamente en diagnóstico retrospectivo.

## 9. Reproducción y ejecución

Desde la raíz, con dependencias de requirements.txt. No sobrescribir resultados existentes; usar rutas nuevas. El conjunto de datos y los hashes de código/reportes deben coincidir. No modificar módulos durante una campaña en ejecución.

```powershell
# Pruebas del gemelo y oráculo (sin PLECS)
python -m unittest discover -s src/tests -p "test_twin*.py" -v

# DT-08A anual (ya completado; solo reproducir en ruta nueva si corresponde)
python src/twin_screening.py --all-days --seed 42 --out results/digital_twin/DT08A_annual

# DT-08B: campaña reducida vigente, requiere módulos entregados localmente
python src/twin_campaign.py --screening results/digital_twin/DT08A_annual --days-per-month 5 --states-per-day 4 --n 8 --seed 42 --policy-seed 42 --scenario-seed 42 --out results/digital_twin/DT08B_reduced
```

Para reanudar agregar `--resume` al mismo comando con idénticos parámetros, rutas y hashes. Se guardan checkpoints por estado/semilla; los agregados se generan al finalizar. No reanudar la campaña original con parámetros reducidos.

DT08A produce `boundaries.csv`, `oracles.csv`, `coverage.csv`, `summary.csv`, `daily_source_metrics.csv`, `config.json`. DT08B produce `samples.csv`, `sampling_coverage.csv`, `evaluations.csv`, `paired_differences.csv`, `metrics.csv`, `summary.csv`, `config.json`, `cases/`. No se necesita PLECS.

Para ensayos eléctricos usar PLECS Standalone con XML-RPC localhost:1080 activo y un único runner. Ejemplos históricos (cambiar rutas al repetir):

```powershell
python src/experiments.py --date 2018-02-01 --policy fixed --p-ref-kw 0 --threshold-kw 80 --out results/ctrl03/2018-02-01/baseline
python src/experiments.py --date 2018-02-01 --policy reactive --energy-model quadratic --threshold-kw 80 --charge-mode pv_only --out results/ctrl03/2018-02-01/reactive
```

## 10. Hoja de ruta

| Etapa | Entregable |
|---|---|
| DT-08B | Terminar campaña reducida y verificar resultados/coverage. |
| DT-08C | Análisis ponderado, incertidumbre temporal, comparación y selección de arquitectura sin asumir superioridad MC. |
| SUP-01 | Definir selector, costo y desempate justificados; omitir rollouts si las acciones coinciden; mantener historial MPC causal. |
| SUP-02 | Evaluación energética en lazo cerrado con jornadas completas y referencias simples. |
| SUP-03 | Integrar supervisor en RPC/PLECS y validar registros, continuidad y restricciones. |
| EXP-01 | Congelar diseño y evaluar fuera de muestra 2019, tratar faltantes/DST y reportar resultados/limitaciones. |

Reportar peak diario, P95, excedencia, import/export, throughput, pérdidas, SOC terminal, violaciones y tiempo. Comparar mismos perfiles, inicialización y tratamiento terminal. Mantener 2019 fuera de ajuste. Un buen selector retrospectivo no garantiza mejora de operación cerrada: el supervisor genera estados propios.

## 11. Estructura del repositorio

```text
data/                         # UCSD
docs/                         # EDA, diseño eléctrico
notebooks/                    # Análisis
plecs/Micro-grid.plecs        # Planta canónica
src/
  eda_clean.py
  bess_sizing.py
  electrical_design.py
  plecs_profiles.py
  energy_metrics.py
  plecs_interface.py
  experiments.py
  control_contract.py
  bess_model.py
  reactive_control.py
  reactive_screening.py
  forecasting.py
  forecast_evaluation.py
  forecast_adaptive.py
  forecast_adaptive_evaluation.py
  forecast_residuals.py
  forecast_uncertainty.py
  mpc.py
  mpc_control.py
  mpc_screening.py
  digital_twin.py
  twin_rollout.py
  twin_uncertainty.py
  twin_monte_carlo.py
  twin_oracle.py
  twin_screening.py
  twin_sampling.py            # DT08B: entrega local
  twin_campaign.py            # DT08B: entrega local
  tests/
results/
  eda/
  reactive_screening/
  ctrl03/
  forecast/
  mpc/
  digital_twin/
requirements.txt
README.md
```

**Próximo paso:** recibir los resultados de DT08B_reduced y desarrollar DT-08C. No repetir etapas validadas sin regresión justificada; no subir el documento privado de contexto; no fusionar ni reescribir main sin revisión.
