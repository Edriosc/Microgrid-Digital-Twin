# Microgrid-Digital-Twin

## Gemelo digital energético para control terciario de una microrred PV–BESS

Proyecto del curso Control Avanzado de Micro-Redes, Universidad de Chile.

**Estado al 5 de diciembre de 2026:** implementación y fase experimental de desarrollo completadas (SUP-01 a SUP-03 y SENS01). El supervisor funciona tanto sobre el modelo energético de Python como sobre la planta eléctrica simulada en PLECS. La evaluación independiente de 2019 se deja como trabajo futuro. Los resultados no demuestran superioridad general del supervisor frente al MPC.

## 1. Objetivo y arquitectura

Investigar si un supervisor asistido por un gemelo digital energético permite reducir el máximo diario de potencia importada de una microrred AC conectada a distribución bajo incertidumbre de demanda y generación FV. La microrred es hipotética: los datos históricos de UCSD se emplean como perfiles de entrada de una planta simulada, no como mediciones de una instalación física controlada por este proyecto.

```mermaid
flowchart TD
    D[Perfiles históricos UCSD] -->|Realización del intervalo| P[Planta eléctrica PLECS]
    D -->|Historia disponible| F[Pronóstico causal]
    P -->|Mediciones completadas| F
    P --> R[Reactivo]
    P --> M[MPC]
    F --> M
    F --> U[Generador de escenarios]
    U --> G[Gemelo energético: ramas MM y RM]
    P -->|SOC y peak histórico| G
    R -->|Referencia candidata| G
    M -->|Referencia candidata e historial| G
    G -->|Peak esperado por acción| S[Supervisor]
    S -->|Consigna seleccionada| P
```

FV y BESS representan flotas agregadas. PLECS simula las dinámicas eléctricas; Python implementa el control terciario, el modelo energético reducido y la evaluación prospectiva. El futuro realizado solo se utiliza al avanzar la planta o en diagnósticos retrospectivos, nunca para decidir una acción operacional.

## 2. Datos y planta

Fuente: UCSD Microgrid Database, Silwal et al. (2021), [DOI: 10.1063/5.0038650](https://doi.org/10.1063/5.0038650). Se emplean Rady Hall (demanda) y SDSC PV (generación), de instalaciones distintas.

- Archivos de entrada: `data/Data Files/BuildingLoad/RadyHall.csv` y `data/Data Files/PVGenerator/SDSC_PV.csv`.
- 175.296 intervalos de 15 minutos entre 2015 y 2019; 175.281 completos.
- Entrenamiento 2015–2017; desarrollo y validación 2018; 2019 reservado y no evaluado.
- Calendario America/Los_Angeles, timestamps UTC; días de 92, 96 o 100 intervalos por horario de verano.

| Parámetro | Valor |
|---|---:|
| Tensión y frecuencia nominales | 400 V RMS línea–línea; 50 Hz |
| FV máxima / inversor | 65,31 kW / 75 kVA |
| BESS / inversor | ±50 kW, 100 kWh / 60 kVA |
| SOC inicial / límites físicos | 0,60 / [0,20; 0,90] pu |
| SOC operativo energético | [0,201; 0,899] pu |
| Factor de potencia de carga | 0,95 inductivo (supuesto) |
| Período terciario | 900 s físicos; 15 s simulados |
| Factor de compresión temporal | 60 |
| Umbral de importación | 80 kW |

Modelo canónico: `plecs/Micro-grid.plecs`. Barra AC, red equivalente de Thévenin, convertidores promediados grid-following, filtros LC, PLL y lazos PI dq, carga PQ variable. No se modela PWM ni se utiliza droop. La resistencia shunt de carga de 100 Ω/fase y su compensación nominal de 1,6 kW resuelven una limitación topológica del modelo; la compensación no es exacta a toda tensión. Ver [EDA](docs/eda.md) y [diseño eléctrico](docs/electrical_design.md).

## 3. Modelo energético, pronóstico y controladores

Convención: `u > 0` descarga el BESS; `P_PCC > 0` importa de la red. Con demanda neta `d = P_load - P_PV`, el balance ideal de barra es `P_PCC = d - u`. En el modelo energético:

```text
SOC[k+1] = SOC[k] - dt/E_nom * (u[k] + a*u[k]^2)
a = 0.0006098708061170931 kW^-1
E_nom = 100 kWh; dt = 0.25 h
```

El coeficiente de pérdidas se caracterizó mediante ensayos PLECS; el modelo reducido no reproduce transitorios eléctricos. Las referencias se limitan por potencia y energía disponible sin corregir artificialmente el SOC mediante clipping.

**Reactivo:** descarga según el exceso de demanda neta observada sobre 80 kW y carga ante excedente FV observado (`pv_only`). Existe un retardo de un intervalo por el contrato de observación. No garantiza ausencia de importación durante la recarga ni el cumplimiento del umbral.

**Pronóstico:** modelo `daily_adaptive` actualizado intradiariamente cada 15 minutos. Para cada señal, se utiliza el rezago diario exacto y una corrección exponencial de la última discrepancia observada:

```text
P_hat[k+j|k] = max(0, P[k+j-96] + lambda^(j+1)*(P[k-1]-P[k-97]))
lambda_load = 0.97; lambda_PV = 0.91
```

El predictor utiliza 97 observaciones previas y un perfil histórico congelado como respaldo. La biblioteca empírica de 2018 contiene 34.945 ventanas conjuntas de residuos carga/FV de 96 intervalos. Para cada jornada de 2018 solo son elegibles los donantes terminados antes del inicio local de la jornada; se condicionan por franja de emisión y régimen de demanda. Se aplican límites físicos a carga y FV. No se incorporan donantes futuros.

**MPC:** horizonte móvil de predicción y control `H = min(96, intervalos restantes del día local)`. Aplica solo la primera acción de la solución. Objetivo:

```text
J = z/80
    + (10/H)*sum_j (max(d_hat[j]-u[j]-80,0)/80)^2
    + (0.1/H)*sum_j (u[j]/50)^2
```

Restricciones: `z >= d_hat[j]-u[j]`, `z >= max(0,peak_hist)`, límites de carga según excedente FV previsto, descarga ≤ 50 kW, dinámica y límites SOC. No se impone igualdad de SOC terminal. Resolución SLSQP con recuperación y certificación mediante aproximación LP cuando corresponde. Primera acción de las políticas controladas: cero al no existir observación completada.

## 4. Supervisor multiescenario

1. Sincroniza SOC y peak histórico desde la planta y obtiene las referencias causales MPC (`M`) y reactiva (`R`).
2. Si las referencias coinciden (tolerancia 1e-9 kW), omite los rollouts. Si no existen donantes cronológicos, selecciona MPC y registra el respaldo.
3. Genera hasta ocho escenarios conjuntos de demanda/FV, mediante donantes distintos y semillas reproducibles. En cada escenario compara `MM` y `RM`: primera acción M o R fija, seguida de MPC causal en ambas ramas.
4. Cada rama mantiene su propio historial y SOC y solo observa sus intervalos ya completados. Los escenarios son comunes a ambas acciones.
5. Calcula `Q_i = mean_s max(0, peak_hist, max_j P_PCC[i,s,j])`. Selecciona R si `Q_M - Q_R > 1e-7 kW`; en otro caso, M. Envía exclusivamente la acción elegida y repite en la próxima frontera.

El supervisor no combina referencias ni genera nuevas consignas; tampoco optimiza directamente la excedencia, el throughput o el SOC terminal. Los oráculos de conocimiento perfecto y las continuaciones Bernoulli se utilizan únicamente en estudios retrospectivos de diseño.

## 5. Resultados principales

### 5.1. Referencias anuales y diseño del supervisor

En 365 jornadas de 2018, con reinicio diario SOC=0,60, los peaks diarios medios del baseline, reactivo y MPC fueron 75,823; 74,556 y 71,416 kW. El MPC supera al reactivo en 295 días, empata en 47 y pierde en 23. Esta campaña no incluye al supervisor operacional.

DT-08A examinó 70.080 estados procedentes de MPC y reactivo. DT-09 y DT-10 evaluaron una muestra estratificada de 239 estados de 60 jornadas. En DT-10, ocho escenarios y continuación MPC causal reducen el regret ponderado retrospectivo respecto al oráculo FV de 0,107948 a 0,032783 kW (69,63 %); el intervalo exploratorio de la diferencia incluye cero. El regret por estado no equivale a reducción del peak diario.

### 5.2. Validación energética del supervisor (SUP-02)

Cuatro políticas con mismos perfiles, SOC inicial y calendario; estados independientes para cada política. Piloto diagnóstico de seis jornadas y muestra adicional de 24 jornadas (dos por mes, no coincidentes con el piloto), ambos de 2018.

| Peak diario medio [kW] | Baseline | Reactivo | MPC | Supervisor |
|---|---:|---:|---:|---:|
| Piloto (6 días) | 88,394 | 86,846 | 82,643 | 82,526 |
| Extendida (24 días) | 74,229 | 72,967 | 68,420 | 68,429 |

En la campaña extendida el supervisor reduce el peak medio 7,81 % frente al baseline, pero lo incrementa 0,0132 % frente al MPC. Comparado con MPC: 3 mejoras, 18 empates y 3 deterioros. La excedencia media es 1,843 frente a 1,842 kWh/día y el throughput 23,006 frente a 19,817 kWh/día. El supervisor selecciona R en 92 de 458 fronteras evaluadas (20,09 %), mientras 1.822 de 2.304 fronteras presentan referencias iguales. Máximo tiempo de decisión observado: 32,836 s (3,65 % de 900 s). No constituye garantía de ejecución en tiempo real.

### 5.3. Validación eléctrica (SUP-03)

Jornada 2018-11-28, seleccionada por el resultado favorable observado en el piloto. Ambos casos completan 96 intervalos y aprueban los checks de integridad.

| Indicador | MPC | Supervisor |
|---|---:|---:|
| Peak Python energético [kW] | 101,418 | 100,813 |
| Peak PLECS [kW] | 101,361 | 100,718 |
| Excedencia PLECS [kWh] | 95,813 | 99,844 |
| Throughput PLECS [kWh] | 39,645 | 39,585 |
| SOC final PLECS [pu] | 0,200977 | 0,200971 |

Reducción eléctrica del peak de 0,643 kW (0,634 %), con aumento de excedencia de 4,21 %. Diferencias de peak entre modelos inferiores a 0,1 kW en ambos casos. El supervisor evalúa 208 pares de escenarios, selecciona cinco veces la referencia reactiva y tiene un máximo tiempo de decisión de 10,604 s. Error máximo de seguimiento medio del BESS: 7,48 W. Es una validación funcional de la integración, no una evaluación estadística general del desempeño eléctrico.

### 5.4. Sensibilidad a incertidumbre (SENS01)

Se mantienen fijos los estados y referencias candidatas del supervisor energético del 28 de noviembre. El multiplicador `alpha` escala los residuos crudos antes de aplicar límites físicos; no modifica el predictor nominal interno del MPC. Para `alpha=0` se evalúa una trayectoria nominal; para 1 y 2 se utilizan los mismos donantes.

| Indicador | alpha=0 | alpha=1 | alpha=2 |
|---|---:|---:|---:|
| MAE introducido en demanda neta [kW] | 0 | 6,471 | 12,832 |
| Selecciones reactivas (26 acciones distintas) | 0 | 5 | 6 |
| Fracción reactiva | 0 % | 19,23 % | 23,08 % |

Sin perturbaciones, MPC resulta elegido en las 26 fronteras distintas. La incertidumbre cambia las decisiones, pero no se ha demostrado que aumentarla reduzca el peak efectivo diario: las acciones alternativas nunca se aplican a la planta en este experimento. El pronóstico nominal no es un pronóstico perfecto.

En DT-10, el cuartil ponderado de mayor MAE presenta un regret de 0,072674 kW para el supervisor frente a 0,247799 kW para siempre MPC (reducción descriptiva de 70,7 %). La relación no es monótona ni causal; se trata de estados de referencia, no de jornadas operacionales.

## 6. Reproducción y notebooks

Desde la raíz del repositorio, con el entorno Python del proyecto (campañas finales: Python 3.13.5, NumPy 2.3.5, pandas 2.3.3 y SciPy 1.16.3):

```powershell
python -m pip install -r requirements.txt
# Si faltan dependencias de notebooks:
python -m pip install notebook nbconvert matplotlib
```

Los resultados ya calculados se conservan. No es necesario repetir las campañas para revisar la entrega. Los notebooks SUP leen resultados existentes y generan sus tablas/gráficos. `01_eda_ucsd` también ejecuta el preprocesamiento y dimensionamiento; no confundirlo con los notebooks de solo análisis.

| Notebook | Finalidad |
|---|---|
| [01_eda_ucsd](notebooks/01_eda_ucsd.ipynb) | Datos, perfiles y dimensionamiento preliminar. |
| [02_resultados_intermedios_control](notebooks/02_resultados_intermedios_control.ipynb) | Pronóstico y controladores de referencia. |
| [SUP_01_diseno_y_seleccion](notebooks/SUP_01_diseno_y_seleccion.ipynb) | Diseño del gemelo y selección de arquitectura. |
| [SUP_02_resultados_energeticos](notebooks/SUP_02_resultados_energeticos.ipynb) | Comparación de las cuatro políticas. |
| [SUP_03_validacion_PLECS](notebooks/SUP_03_validacion_PLECS.ipynb) | Validación eléctrica, SOC y consignas. |
| [SUP_04_incertidumbre_y_sensibilidad](notebooks/SUP_04_incertidumbre_y_sensibilidad.ipynb) | Errores de pronóstico, selección y SENS01. |

```powershell
Get-ChildItem notebooks/SUP_*.ipynb | ForEach-Object {
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 $_.FullName
    if ($LASTEXITCODE -ne 0) { throw "Notebook falló: $($_.Name)" }
}
```

Los notebooks prefieren `results/`; se conservan extractos específicos en `notebooks/report_data/` cuando aportan información no redundante. Revisar las celdas que indiquen datos ausentes. Las pruebas automatizadas conservadas se ejecutan sin necesidad de lanzar los antiguos ensayos RPC manuales:

```powershell
python -m unittest discover -s src/tests -p "test_supervisor*.py" -v
```

### Repetición opcional de experimentos

Usar directorios de salida nuevos. Mantener fuentes, parámetros y datos originales para reproducir los experimentos. No sobrescribir resultados entregados ni modificar los módulos durante la ejecución.

```powershell
python src/supervisor_experiments.py --pilot --out results/supervisor/reproduccion_piloto
python src/supervisor_sensitivity.py --date 2018-11-28 --source results/supervisor/SUP02_pilot --out results/supervisor/reproduccion_sensibilidad
```

Para PLECS, abrir Standalone y habilitar XML-RPC en `localhost:1080`, con `Micro-grid` cerrado antes de iniciar el runner. Ejecutar una simulación a la vez. El runner usa RADAU, AbsTol=1e-4, RelTol=1e-5, MaxStep=0,02 s, TimeOut=120 s por llamada. No reintentar llamadas fallidas automáticamente.

```powershell
python src/experiments.py --date 2018-11-28 --policy supervisor --out results/supervisor/reproduccion_plecs_sup
python src/experiments.py --date 2018-11-28 --policy mpc --out results/supervisor/reproduccion_plecs_mpc
```

## 7. Organización del repositorio

```text
data/                     # Perfiles utilizados
docs/                     # Diseño eléctrico y análisis de datos
notebooks/                # Seis notebooks de análisis
plecs/Micro-grid.plecs    # Planta canónica
src/                      # Modelos, pronóstico, control y experimentos
  supervisor.py           # Selector operacional
  supervisor_experiments.py
  supervisor_plecs.py     # Integración eléctrica
  supervisor_sensitivity.py
  experiments.py          # Runner RPC
  tests/                  # Pruebas automatizadas conservadas
results/
  eda/                    # Datos procesados y auditoría
  forecast/               # Predictor y biblioteca de residuos
  mpc/                    # Referencias y validación
  digital_twin/           # Estudios DT-08A/B, DT-09/10
  supervisor/             # SUP-01/02/03 y SENS01
requirements.txt
```

Resultados principales: `results/supervisor/SUP02_pilot/`, `SUP02_extended/`, `SUP03/2018-11-28/{mpc,supervisor_v2}/` y `SENS01/`. Se preservan agregados y registros diarios que sustentan los notebooks. La limpieza retira copias verificadas, pruebas manuales históricas y checkpoints redundantes; algunos checkpoints de DT-08A/B se conservan por diferencias detectadas respecto a sus agregados. Las copias archivadas fuera del repositorio no forman parte del camino normal de ejecución; para reanudar una campaña antigua podría ser necesario recuperarlas.

## 8. Limitaciones y trabajo futuro

- El supervisor está restringido a dos referencias y muchas decisiones coinciden. La mejora frente al MPC no es sistemática.
- La incertidumbre empírica puede cambiar decisiones, pero su amplitud no es un parámetro de mejora garantizada. SENS01 es de estados fijos y una única jornada.
- Los días se reinician con SOC=0,60; no se exige SOC final común. No extrapolar a ahorro económico sostenible ni a operación anual continua.
- SUP-03 estudia una jornada elegida por su resultado favorable. No demuestra estabilidad global, fidelidad transitoria ni desempeño eléctrico general.
- La selección por peak medio no considera explícitamente excedencia, degradación o riesgos de cola.
- La evaluación fuera de muestra de 2019 no se realizó; sigue reservada. Otras extensiones posibles son ampliar el espacio de acciones, estudiar escenarios robustos y comparar desempeño bajo operación continua.

**Conclusión:** la arquitectura propuesta se implementó y validó funcionalmente en simulación energética y eléctrica. El uso de escenarios perturbados permite identificar alternativas que el pronóstico nominal descarta. En la muestra extensa de desarrollo, el supervisor no supera al MPC convencional en peak medio diario; este resultado y sus compromisos energéticos delimitan el aporte y las condiciones de aplicabilidad del método.
