# Migrogrid-Digital-Twin

## Gemelo digital energético para control terciario de una microrred PV–BESS

Proyecto de investigación del curso Control Avanzado de Micro-Redes, Universidad de Chile.

**Estado al 2 de diciembre de 2026:** planta eléctrica, integración RPC, automatización de experimentos, contrato causal, modelo energético del BESS y controlador reactivo implementados. Selección reactiva validada históricamente (2015–2018); validación diaria activa en PLECS (CTRL-03) en ejecución al último reporte. FORECAST-01 está entregado localmente y pendiente de evaluación histórica. MPC, gemelo digital y supervisor aún no implementados.

**Rama de trabajo:** `feature/tertiary-control`. Los módulos hasta CTRL-02 se verificaron en GitHub; los archivos FORECAST-01 todavía no figuran en la rama remota. La evidencia local y la publicada no necesariamente coinciden. El contexto ampliado de continuidad se conserva fuera de GitHub.


## 1. Objetivo y alcance

Evaluar si un supervisor asistido por un gemelo digital energético puede mejorar el peak shaving de una microrred PV–BESS conectada a distribución frente a errores de pronóstico. Se compararán cuatro configuraciones bajo las mismas condiciones de operación:

- Caso base: BESS sin despacho terciario.

- Control reactivo basado en un umbral de potencia.
- Control predictivo (MPC) con referencias de potencia continuas y pronóstico nominal.
- Control supervisado: selección entre las acciones candidatas del control reactivo y del MPC, usando las métricas prospectivas del gemelo digital.

El gemelo representa la microrred completa desde una perspectiva energética (demanda, FV, BESS e intercambio con distribución); no es un controlador ni un estimador exclusivo del SOC. La planta de referencia es eléctrica, implementada en PLECS; el gemelo es un modelo independiente en Python. Se trata de una validación en simulación, no de una instalación física.

## 2. Arquitectura y reparto de responsabilidades

```mermaid
flowchart TD
    D["Datos históricos UCSD"] -->|Perfil real según tiempo simulado| P["Planta eléctrica · PLECS"]
    D -->|Entrenamiento e historia disponible| F["Pronósticos causales · Python"]
    P -->|Mediciones disponibles y SOC| R["Control reactivo · Python"]
    P -->|Mediciones y SOC| M["MPC · Python"]
    P -->|Sincronización| G["Gemelo digital energético · Python"]
    P -->|Historia disponible| F
    F -->|Pronóstico nominal| M
    F -->|Pronóstico perturbado| G
    R -->|Política y referencia candidata| G
    M -->|Política y referencia candidata| G
    R -->|Referencia candidata| S["Supervisor · Python"]
    M -->|Referencia candidata| S
    G -->|Métricas de ambas políticas| S
    S -->|Referencia seleccionada| P
    P --> E["Medición y registro · PLECS"]
    E --> A["Evaluación y visualización · Python"]
```

Arquitectura objetivo, no un flujo ya implementado. La planta ejecuta únicamente la referencia seleccionada. El futuro real alimenta exclusivamente la planta cuando corresponde; no se entrega a los controladores ni al gemelo. En las pruebas sin supervisor se aplica directamente la referencia del controlador bajo evaluación.

El gemelo debe emular ambas políticas a lo largo de un horizonte, recalculando sus acciones en cada instante virtual, no manteniendo fija la primera referencia. El MPC virtual no puede conocer por adelantado la realización futura perturbada. El supervisor selecciona, no resuelve nuevamente el despacho.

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
| Duración de un día simulado | 1440 s |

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

## 5. Estado actual y evidencia

| Etapa | Estado |
|---|---|
| EDA, sizing y diseño eléctrico | Implementados. |
| Planta AC, FV, carga PQ, BESS y control local | Implementados; planta canónica `plecs/Micro-grid.plecs`. |
| Energy Monitoring y RPC-01–07 | Validados en condiciones ensayadas, incluido día sin despacho. |
| AUTO-01–05 | Automatización de perfiles, métricas, manifiestos y ejecutor aprobada. |
| CAUSAL-01–05 | 23 canales RPC, contrato causal, primera acción cero y pruebas de perturbación aprobados. |
| BESS-01–04 | Caracterización, protecciones, validación independiente y trayectorias cortas aprobadas. |
| BESS-05 | Integración cuadrática aprobada en carga/descarga cerca de límites; falta confirmar salida completa de 29 tests de regresión. |
| CTRL-01 | Retardo de un intervalo aceptado como limitación metodológica. Migración FMI/TCP y refactoring multirrate: trabajo futuro. |
| CTRL-02 | Control reactivo `pv_only`, umbral 80 kW, seleccionado con train y validado en 2018. |
| CTRL-03 | Cuatro ensayos diarios PLECS iniciados; resultados completos pendientes. |
| FORECAST-01 | Tres modelos causales entregados localmente; pruebas sintéticas del desarrollo realizadas, ejecución del mantenedor pendiente. |
| FORECAST-02–04 | Selección/mejora, errores y perturbación: pendientes. |
| MPC, gemelo digital, supervisor y campaña | Pendientes. |

### Modelo energético del BESS

Con P en kW positivo para descarga, E_nom = 100 kWh y Δt = 0,25 h:

`SOC[k+1] = SOC[k] - Δt/E_nom × (P[k] + a P[k]^2)`, con `a = 0.0006098708061170931 kW^-1`.

Coeficiente ajustado con ±10/25/50 kW, validado sin reajuste con ±5/20/40 kW: RMSE 1,424 Wh, máximo 2,478 Wh por intervalo, frente a RMSE 195,366 Wh con eficiencia constante de 95 %. Cuatro trayectorias cortas (15 intervalos en total): máximo error a un paso con potencia medida 0,438 Wh; máximo acumulado con referencia 1,126 Wh. No extrapolar a todos los días ni interpretar las restricciones nominales como garantías físicas.

`bess_model.py` calcula pérdidas, SOC y límites energéticos sin saturar artificialmente la predicción. BESS-05b verificó reducción anticipada de consignas y SOC final 0,200999915 / 0,898999989 en descarga/carga. Las protecciones PLECS siguen siendo independientes; se comprobaron límites en muestras, no continuamente.

### Selección del reactivo (CTRL-02)

Modelo energético ideal con retardo de un intervalo, SOC inicial 0,60 en cada jornada, sin SOC terminal obligatorio. Se evaluaron 14 combinaciones de umbrales 40–100 kW en incrementos de 10 kW y modos pv_only/grid_headroom, más baseline. Selección con 2015–2017, confirmada en 2018 sin consultar 2019.

| Indicador | Train 2015–2017 | Validation 2018 |
|---|---:|---:|
| Días completos | 1093 | 365 |
| P95 diario baseline [kW] | 100,6558 | 99,938 |
| P95 diario reactivo [kW] | 92,5126 | 93,125 |
| Reducción P95 | 8,09 % | 6,82 % |
| Peak máximo baseline/reactivo [kW] | 125,296 / 125,296 | 113,858 / 113,858 |
| Reducción media de peak [kW] | 1,3405 | 1,2675 |
| Throughput diario [kWh] | 10,1398 | 11,2443 |
| SOC terminal medio [pu] | 0,564034 | 0,565399 |
| Días con reducción / sin cambio / aumento | 305 / 788 / 0 | 110 / 255 / 0 |

Se fija pv_only con umbral 80 kW. No garantiza peak <=80 kW ni recarga exclusivamente FV ante cambios de perfil. No interpretar descarga de energía inicial como ahorro sostenible. Sin restricción terminal, reportar balance y déficit terminal; acordar tratamiento comparable antes de campaña final.

### CTRL-03: validación cruzada diaria (en curso)

Días preseleccionados en 2018 por reducción positiva mediana (2018-02-01) y máximo peak baseline (2018-12-05). Valores del simulador energético: 101,056 → 97,480 kW y 113,858 → 113,858 kW; SOC reactivo final 0,201 en ambos. Ejecutar baseline y reactivo para cada fecha, guardar en `results/ctrl03/<fecha>/{baseline,reactive}/`. Comparar trayectorias, decisiones, SOC, energías y peak con Python. No reportar aprobación eléctrica hasta recibir y comprobar los cuatro resultados.

### Pruebas de integración### Pruebas de integración

| Prueba | Resultado |
|---|---|
| RPC-01/02 | Conexión; integrador, ZOH, Delay y reloj equivalentes en 30 s continuos vs 2 × 15 s. |
| RPC-03 | Lectura de 13 canales energéticos; coherencia de acumuladores y promedios. |
| RPC-04 | Referencias 0, +10, −10, 0 kW; signos, SOC y continuidad correctos. |
| Diagnóstico solver | Restauración de 1 s: Auto 49,59 s y 101.330 muestras; AbsTol 1e-4: 1,46 s y 2.806 muestras. |
| RPC-05 | Equivalencia continua/segmentada con 0 y +10 kW; sobrecoste observado −3,58 % y +1,44 %. |
| RPC-06a | Secuencia variable: 46,81 s frente a 1113,45 s con Auto; aceleración 23,79×; error SOC máximo 1,06e-9 pu. |
| RPC-06b | Convergencia de dos ventanas de 200 ms (0→+10 y +10→−10 kW), con referencias finas. Resultados publicados en `results/rpc_convergence/`. |
| Prueba de interfaz | Cuatro pasos reproducen RPC-06a; 46,882 s RPC; aprobada localmente. |
| RPC-07 | 96 pasos, 97 muestras energéticas, 95 restauraciones, 1255,20 s RPC; todas las verificaciones aprobadas localmente. |

La sensibilidad a AbsTol está demostrada; la pérdida del historial interno de tolerancias automáticas al restaurar es una hipótesis, no una causa interna confirmada. La convergencia local no demuestra exactitud del modelo físico ni estabilidad global. Las ejecuciones PLECS fueron realizadas por el mantenedor.

### Caso base diario: 20 de junio de 2018

Perfil local de California, SOC inicial 0,6, BESS sin despacho. Los CSV de carga/FV usan 15 s simulados por intervalo y fila terminal repetida (no contar como intervalo adicional). El BESS recibe ahora una referencia externa; el CSV histórico BESS queda como respaldo de pruebas.

| Magnitud | Continua histórica | RPC segmentada |
|---|---:|---:|
| Demanda [kWh] | 1181,183814 | 1181,183759 |
| FV [kWh] | 218,991406 | 218,991393 |
| Importación bruta [kWh] | 962,194012 | 962,193967 |
| Exportación [kWh] | 0,001525 | 0,001524 |
| Importación neta [kWh] | 962,192487 | 962,192443 |
| Descarga BESS [kWh] | 0,002803 | 0,002762 |
| Carga BESS [kWh] | 0,002881 | 0,002840 |
| Peak [kW] | 60,087661 | 60,087649 |
| SOC final [pu] | 0,599872951 | 0,599872951 |

Máximos errores RPC frente al baseline en las 97 muestras: energía 5,536e-5 kWh (0,0554 Wh), potencia 2,063e-5 kW (0,0206 W), SOC 2,163e-11 pu. Residuo máximo RPC 8,254e-11 kWh; error de promedios 3,197e-13 kW. Tiempo medio 13,075 s, máximo 19,464 s por intervalo. No extrapolar estos resultados a todo el rango del BESS.

**Referencia histórica inmutable:** [commit ea44d4a](https://github.com/Edriosc/Migrogrid-Digital-Twin/commit/ea44d4aa2ccd7d2391413f95408567541be5487c), `plecs/energy_monitoring.csv`, 97 × 14, sin encabezado. Recuperación:

```bash
git show ea44d4aa2ccd7d2391413f95408567541be5487c:plecs/energy_monitoring.csv
```

El To File puede sobrescribir el CSV en cada segmento; el archivo del HEAD no es el baseline diario. El registro Python de RPC-07 es la fuente de la trayectoria segmentada completa.

Energy Monitoring separa potencias por signo mediante f±(P) = (±P + sqrt(P² + eps_P²))/2, eps_P = 0,1 W; evita cruces por cero reiterados. Error de regularización máximo 0,0012 kWh/día por canal. El balance comprueba la frontera de barra, no las pérdidas internas totales.

## 6. Interfaz y causalidad

Contrato RPC vigente: 23 canales escalares (Time separado). Primeros 20: E_import, E_export, E_PV, E_discharge, E_charge, E_load [kWh]; P_PCC_avg, P_PV_avg, P_BESS_avg, P_load_avg, P_peak [kW]; E_residual [kWh]; SOC [pu]; Va/Vb/Vc [V]; I_BESS_d/q [A]; P_BESS_W [W]; V_DC_BESS_V [V]. Se añadieron al final P_PCC_meas_W (From P3), P_PV_meas_W (P5), P_load_meas_W (P_load), índices 20–22 (Outports 11–13). No modificar el orden.

`PlecsInterface` usa XML-RPC, ModelVars P_BESS_ref_W y Q_BESS_ref_var=0, SystemState e InitialSystemState. `step(p_ref_kw)` avanza 15 s simulados y devuelve StepResult; verifica tiempos, dimensiones, finitud, continuidad de energía/SOC y coherencia de promedios. `reset()` no simula; observation=None antes del primer paso. No reintentar automáticamente llamadas fallidas.

La simulación RPC es bloqueante. CAUSAL-02 comprobó que la observación de frontera es anterior al cambio ZOH del perfil; CAUSAL-03 comprobó que las decisiones coinciden con historial idéntico y divergen al adquirir observaciones distintas. CAUSAL-04/05 evidenciaron violación transitoria del umbral y recarga desde red por retardo. El reactivo utiliza P_load−P_PV medidos en la frontera anterior y SOC al decidir; primera acción cero si no existe observación. No hay acceso a mediciones intermedias durante step().

**Decisión del 2 de diciembre:** conservar RPC, período de 15 min energéticos para medición/control y retardo de un intervalo. No implementar ventana de observación, interpolación de perfiles, multirrate ni traslado del reactivo a PLECS. FMI, DLL/TCP y desacoplamiento de períodos quedan como mejoras futuras. El retardo puede perjudicar al reactivo frente al MPC; comparar con mismo calendario e información causal, no atribuir toda mejora exclusivamente al método predictivo.

## 7. Ejecución y pronósticos

Desde la raíz, con PLECS Standalone y servidor RPC localhost:1080 activo para experimentos eléctricos:

```bash
python src/experiments.py --date 2018-02-01 --policy fixed --p-ref-kw 0 --threshold-kw 80 --out results/ctrl03/2018-02-01/baseline
python src/experiments.py --date 2018-02-01 --policy reactive --energy-model quadratic --threshold-kw 80 --charge-mode pv_only --out results/ctrl03/2018-02-01/reactive
```

Repetir con 2018-12-05. No relanzar sobre salidas existentes; las ejecuciones ya iniciadas deben finalizar y revisarse. `--steps N` permite pruebas cortas; sin él se ejecuta el día completo. Mantener un único experimento RPC activo. Los casos generados contienen manifiesto, modelo y perfiles; registros Python preservan todos los pasos. El To File de PLECS puede sobrescribir sus salidas por segmento.

Evaluación energética sin PLECS:

```bash
python -m unittest discover -s src/tests -p test_reactive_screening.py -v
python src/reactive_screening.py --split train --out results/reactive_screening/train
python src/reactive_screening.py --split validation --out results/reactive_screening/validation
```

Ya ejecutadas localmente; conservar resultados. Para repetir usar nuevas rutas. Las pruebas pendientes de confirmación BESS-05a son test_reactive_quadratic.py, test_reactive_control.py, test_experiments.py y test_bess_model.py (29 en total según entrega).

### FORECAST-01 (archivos entregados, aún no publicados)

`src/forecasting.py` y `src/forecast_evaluation.py` implementan persistencia, persistencia diaria (lag exacto 24 h UTC) y perfil promedio laboral/fin de semana por cuarto de hora local. Ajuste congelado con 2015–2017; evaluación rolling-origin en 2018, horizontes/lead 1,4,12,24,48,96 intervalos. Se pronostica carga, FV y neta; MAE, RMSE, sesgo y métricas condicionadas (neta real >=80 kW, FV real >0). Faltantes en rezagos: respaldo de perfil histórico sin interpolación. Los ejemplos de dos días son emisiones a medianoche con real posterior solo para diagnóstico; no implican que el pronóstico operacional sea diario.

**Operación prevista:** pronóstico intradiario actualizado cada 15 min y horizonte móvil, recalcular al recibir mediciones; el intervalo de resolución y el horizonte son conceptos distintos. En issue=t se conoce únicamente historia de intervalos terminados hasta t; el primer objetivo es [t,t+15 min). No suministrar valores reales futuros. El pronóstico histórico se puede emitir repetidamente pero no se adapta a desviaciones actuales. Adaptación intradiaria/híbrida se decidirá con métricas; horizonte MPC aún no seleccionado.

Una vez incorporado el ZIP FORECAST01_causal_baselines.zip:

```bash
python -m unittest discover -s src/tests -p test_forecasting.py -v
python src/forecast_evaluation.py --out results/forecast/validation
```

Salidas: forecast_metrics.csv, historical_profile.csv, example_forecasts.csv, forecast_report.json. No necesita PLECS. Falta adaptador de historia de mediciones PLECS y política de inicialización (historia anterior al día disponible causalmente o respaldo explícito). No confundir ejemplos diagnósticos con entradas del controlador.

## 8. Hoja de ruta pendiente

| Etapa | Dónde | Entregable |
|---|---|---|
| CTRL-03 | results/ctrl03/ | Completar y comparar cuatro jornadas PLECS vs modelo energético. |
| FORECAST-01 | src/forecasting.py, src/forecast_evaluation.py | Ejecutar pruebas locales y evaluación real 2018; analizar métricas. |
| FORECAST-02 | src/forecasting.py | Selección por horizonte y variable; evaluar predictor híbrido con corrección causal si se justifica. |
| FORECAST-03/04 | src/forecast_uncertainty.py (propuesto) | Caracterizar errores, sesgo/correlación y construir una trayectoria virtual perturbada reproducible, sin futuro real. |
| MPC | src/mpc.py (propuesto) | Formular optimización continua, horizonte móvil, peak acumulado, límites, pérdidas, SOC terminal y solver; aplicar primera acción. |
| DT | src/digital_twin.py (propuesto) | Modelo energético independiente de microrred completa; sincronización, validación, rollouts causales. |
| SUP | src/supervisor.py (propuesto) | Selección de una de dos consignas candidatas con métricas prospectivas, no reoptimizar. |
| EXP | src/experiments.py, results/, notebooks/ | Comparación de baseline, reactivo, MPC y supervisor; prueba final 2019 y análisis de sensibilidad. |

El modelo cuadrático validado es una dinámica nominal; imponer su igualdad directamente en una optimización puede ser no convexo. Justificar formulación continua, aproximación o solver antes de implementarlo. No introducir MILP ni pesos arbitrarios por defecto. Mantener igual información causal, recursos, condiciones iniciales y tratamiento terminal entre políticas. Reportar peak, exceso, import/export, throughput, pérdidas, SOC, violaciones, errores de pronóstico y emulación, coste computacional y cambios de estrategia. No afirmar superioridad del supervisor antes de demostrarla. El gemelo recibe una trayectoria perturbada, no múltiples escenarios por defecto; el MPC virtual no debe conocer perfectamente su realización futura.

## 9. Estructura y flujo Git

```text
data/                        # Datos UCSD
docs/                        # EDA y diseño eléctrico
notebooks/
plecs/
  Micro-grid.plecs           # Planta canónica; 23 canales RPC
  Load_UCSD_20180620.csv    # Nombres de archivo históricos
  PV_UCSD_20180620.csv
  BESS_UCSD_20180620.csv     # Respaldo histórico, no fuente RPC
  energy_monitoring.csv      # Salida mutable, no baseline inmutable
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
  forecasting.py             # Entregado localmente, pendiente publicar
  forecast_evaluation.py     # Entregado localmente, pendiente publicar
  tests/
results/                     # Evidencia de pruebas y campañas
requirements.txt
README.md
```

Rama activa `feature/tertiary-control`; `feature/plecs-rpc` y `feature/energy-integration` conservan hitos previos. No fusionar ni reescribir main sin revisar divergencias. No subir el documento privado de contexto. Esta actualización modifica únicamente README.

**Próximo paso:** ejecutar FORECAST-01 y revisar métricas, en paralelo con CTRL-03. Conservar 2019 reservado. No repetir etapas aprobadas salvo una regresión justificada.
