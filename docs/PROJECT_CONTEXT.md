# Contexto técnico ampliado y continuidad del proyecto

**Fecha de corte: 1 de diciembre de 2026.** Este documento complementa el README, no lo reemplaza. Está pensado para iniciar una conversación nueva sin repetir etapas de diseño. Repositorio: Edriosc/Migrogrid-Digital-Twin (conservar la grafía original). Siguiente rama de trabajo: feature/plecs-rpc.

## 1. Objetivo, alcance y decisiones de diseño

Proyecto del curso Control Avanzado de Micro-Redes (Ingeniería Civil Eléctrica, Universidad de Chile). Investigación de control terciario y peak shaving de una microrred AC conectada a distribución con FV, carga y BESS. Se busca determinar si un supervisor asistido por un gemelo digital energético puede mejorar el desempeño respecto de dos controladores de referencia ante incertidumbre de pronóstico.

- Control reactivo: utiliza mediciones disponibles y un umbral de importación; descarga para reducir exceso, recarga según margen bajo umbral o excedente FV (regla definitiva pendiente).
- MPC continuo: utiliza pronósticos nominales y restricciones de BESS, optimiza un horizonte y aplica solo la primera referencia. No se ha formulado definitivamente ni implementado.
- Gemelo digital energético independiente de la planta: representa demanda, FV, BESS, SOC, intercambio de red y pérdidas relevantes. No es un observador de SOC ni un segundo modelo eléctrico de alta frecuencia; no convertir el proyecto en identificación de parámetros.
- Supervisor: compara métricas prospectivas del gemelo para las dos políticas, elige una de las referencias candidatas y la envía a la planta. No vuelve a optimizar el despacho ni ejecuta ambas acciones simultáneamente.
- El pronóstico nominal entra al MPC; el pronóstico perturbado representa condiciones futuras del entorno virtual. El perfil real alimenta la planta cuando corresponde. No alimentar el MPC, supervisor o gemelo con valores reales futuros.
- No usar el resultado del futuro perturbado como información perfecta dentro del MPC virtual. La simulación de políticas debe respetar qué información estaría disponible en cada paso virtual. Definir aún el mecanismo exacto de actualización de pronósticos en los rollouts.
- La arquitectura más reciente plantea una trayectoria perturbada (ruido y/o desplazamiento temporal); no se ha acordado un esquema multiescenario. No agregarlo por defecto.
- El estudio es completamente en simulación; se usa PLECS como planta de referencia y Python para control terciario, gemelo, pronósticos y supervisión.

## 2. Datos y metodología

Dataset UCSD Microgrid Database, DOI 10.1063/5.0038650. Demanda Rady Hall y generación SDSC PV de instalaciones diferentes; la topología estudiada es hipotética, no una reproducción física de UCSD.

Datos originales en data/Data Files/BuildingLoad/RadyHall.csv y data/Data Files/PVGenerator/SDSC_PV.csv. EDA implementado en src/eda_clean.py y notebooks/01_eda_ucsd.ipynb; instrucciones y auditoría en docs/eda.md. 175296 intervalos esperados, 175281 válidos, 15 faltantes no coincidentes; no interpolar ni suavizar indiscriminadamente. Fechas de California local interpretadas con DST y convertidas a UTC. Hay días de 92, 96 y 100 intervalos; no imponer 96 a todos los días.

División cronológica fija:
- Train 2015–2017: 105208/105216 válidos.
- Validation 2018: 35040/35040 válidos.
- Test 2019: 35033/35040 válidos. No usar para selección de modelos, dimensionamiento, umbral, regularización o calibración del supervisor.

Dimensionamiento preliminar en src/bess_sizing.py: 96 combinaciones (48 por train/validation), potencias 30/50 kW, capacidades 50/100/200 kWh, umbrales 60/70/80/90 kW, modos pv_only y grid_headroom. SOC inicial 0.6, límites 0.2–0.9 y eficiencias 0.95 en el modelo preliminar de sizing. Conserva SOC entre días; reinicia ante huecos contabilizando energía de reset. No impone SOC terminal común. El BESS de 50 kW/100 kWh es caso central provisional, no dimensionamiento óptimo. El umbral definitivo sigue abierto. Para el ensayo sin despacho del 20/06/2018 el peak ideal es 60.156 kW; no elegir el umbral a partir de este único día para la evaluación final.

## 3. Planta eléctrica PLECS

Archivo canónico: plecs/Micro-grid.plecs, modelo interno Micro-grid, PLECS Standalone 5.0. La variante Micro-grid_reactivo.plecs no es la planta canónica: no contiene Energy Monitoring en la última inspección y referencia BESS_UCSD_20180620_copy, no publicado. No basar el trabajo de RPC en esa variante.

Microrred AC equilibrada, una barra, conexión a red equivalente de Thévenin, convertidores grid-following promediados (sin PWM ni droop), filtros LC con impedancia de conexión separada, PLL compartido, control PI dq y carga PQ variable. Referencias de potencia y corriente se limitan físicamente. Detalles de diseño en docs/electrical_design.md y src/electrical_design.py.

| Parámetro | Valor |
|---|---|
| V_LL, f_nom | 400 V RMS, 50 Hz |
| Red | Rg=16.865 mΩ, Lg=161.05 µH; diseño SCR=20 sobre 150 kVA |
| BESS | ±50 kW, 100 kWh, inversor 60 kVA |
| FV | 65.31 kW, inversor 75 kVA |
| Batería | Voc=800 V, R0=0.128 Ω, Q=125 Ah, Cdc=16.0256 mF |
| SOC inicial/mín/máx | 0.60/0.20/0.90 pu |
| Margen delta_SOC | 0.001 pu |
| Lf, Rf, Cf BESS | 848.826 µH, 26.6667 mΩ, 35.8099 µF |
| Rl, Ll BESS | 37.7124 mΩ, 120.042 µH |
| Lf, Rf, Cf FV | 679.06 µH, 21.33 mΩ, 44.76 µF |
| Rl, Ll FV | 30.17 mΩ, 96.03 µH |
| Lazo PI de corriente | fc=150 Hz; Kp=Lf·2πfc; Ki=Rf·2πfc |
| PLL | fn=20 Hz; ζ=1/√2 |
| Carga PQ | FP=0.95 inductivo; tau_load=20 ms; r_load=100 Ω/fase |
| Rampa BESS / FV | T_ramp=20 ms; revisar ganancias y límites en el modelo |
| Demanda máxima histórica de diseño | 130.70 kW |

La carga se implementó con fuentes de corriente controladas y resistencias shunt para romper dependencia de estados de fuentes ideales. 1 kΩ produjo oscilaciones de alta frecuencia; 100 Ω funcionó en ensayos. Compensación nominal V_LL²/r_load=1600 W, no exacta cuando varía la tensión. No introducir ganancias arbitrarias. El modelo es un diseño de estudio, no de equipos comerciales medidos.

Convención Park de amplitud invariante, q negativa del seno. Potencias P=1.5(vd·id+vq·iq), Q=1.5(vq·id-vd·iq). Corrientes hacia barra en ramas generadoras. P_PCC positiva importación, P_BESS positiva descarga, PV positiva generación, carga positiva consumo. El BESS limita P/S y SOC con prioridad activa; límite de corriente dq pico sqrt(2)*60e3/(sqrt(3)*400)=122.47 A. No confundir límites nominales con una demostración de estabilidad. Los modos pasivos LC de 913, 1516 y 2593 Hz son resultados de análisis preliminares, no polos del sistema controlado. Queda revisar anti-windup, arranque y convergencia numérica.

### Compresión temporal y unidades

alpha=60; Ts_energy=900 s reales; Ts_tertiary=Ts_energy/alpha=15 s simulados. Un día normal de 24 h dura 1440 s. El SOC se integra con K_SOC=-alpha/(3600*Q_Ah). No comprimir las dinámicas eléctricas, frecuencia de red, PLL ni PI. PLECS usa W, var, segundos simulados y SOC pu; Python usa kW, kvar, kWh, horas y timestamps. Conversiones explícitas en la interfaz, sin multiplicar dos veces por alpha.

Solver actual: RADAU, MaxStep=2e-2 s, RelTol=1e-5, StartTime=0, TimeSpan=1440, MaxConsecutiveZCs=1000. Inicialmente se utilizó auto con MaxStep=2e-5; luego pruebas de 2e-4, 1e-3 y 2e-3 permitieron simular períodos más largos. El paso de 20 ms es máximo, no efectivo fijo. La prueba energética actual no acredita precisión de transitorios eléctricos. Comparar con paso fino bajo carga/descarga real del BESS. Registrar duración real de simulación y RAM; no se dispone de mediciones de tiempo reproducibles en la última revisión.

### Ensayos previos

En plecs/tests/ se conservan modelos eléctricos y CSV de pruebas: escalones de P/Q, saturación SOC, límites de potencia aparente, PV+BESS simultáneos, final_test. El archivo Tarea_1_P2_C_D.plecs es histórico. El último modelo eléctrico consolidado fue fusionado a main en PR #2 (5ec0087). No repetir toda la etapa de modelamiento salvo problema demostrado.

## 4. Energy Monitoring: implementación ya integrada

Se encuentra dentro de Micro-grid.plecs. No copiar otra versión auxiliar ni rediseñar antes de RPC. La versión local anterior de Energy_Monitoring_clean.plecs no es el modelo final; los cambios correctos están publicados en Micro-grid.

Inicialización existente:

```matlab
alpha = 60;
Ts_energy = 900;
Ts_tertiary = Ts_energy/alpha;
K_energy = alpha/3.6e6;
Delta_t_h = Ts_energy/3600;
K_avg = 1/Delta_t_h;
eps_P = 0.1;
```

Puertos de entrada del subsistema en orden visual de arriba hacia abajo: P_PCC_W <- From P3; P_PV_W <- P5; P_BESS_W <- P2; P_load_W <- P_load; SOC_pu <- SOC. En el formato .plecs los terminales externos de entrada son 6–10 porque primero se declaran cinco salidas. Se comprobó la conexión a medidores, no a referencias.

Subsistemas internos:
- Energy Accumulator: 6 integradores continuos, energías separadas por sentido; factor K_energy.
- Average Power: ZOH y Delay a Ts_tertiary; calcula diferencias de energía acumulada divididas por 0.25 h. PCC y BESS netos.
- Peak Monitoring: máximo acumulado de potencia media neta importada, inicial cero.
- Energy Balance: E_import-E_export+E_PV+E_discharge-E_charge-E_load. Residuo en frontera de barra, no pérdidas de toda la planta.
- Energy CSV: ToFile, Filename=energy_monitoring, FileType=1, SampleTime=Ts_tertiary. El identificador interno correcto es SampleTime, no Ts. CSV sin encabezados aun con WriteSignalNames=1.
- Scopes30–34, muestreo Ts_tertiary.

El primer intento de prueba diaria se detuvo a t=1249.885 s por 1001 cruces consecutivos por cero en P_discharge (función max(u,0)). Se sustituyeron los cuatro canales de rectificación por bloques matemáticos suaves:

f+(P)=(P+sqrt(P²+eps_P²))/2; f−(P)=(-P+sqrt(P²+eps_P²))/2.

max_dif1: importación; -max_dif2: exportación; max_dif3: descarga; -max_dif4: carga. Sum1 usa ++ en los positivos y +- en los negativos (segunda entrada es P directo). Los cuatro bloques Constant usan eps_P*eps_P=0.01 W². Math1 operador 1 (cuadrado), Math operador 2 (raíz), ganancia final 1/2. Corrección validada estructuralmente en commit 737159d679756a65e7f9335957744f8374aa19a0 y mediante resultados diarios. No sustituir eps_P por eps de máquina ni desactivar diagnóstico de zero crossings. f+−f−=P algebraicamente. La regularización sobreestima como máximo 0.05 W por canal (0.0012 kWh/día). Las advertencias Goto sin From no fueron la causa del error.

### Contrato actual de datos

Cinco salidas de Energy Monitoring: E_kWh (6), P_avg_kW (4), P_peak_kW (1), E_residual_kWh (1), SOC_out_pu (1). Las siguientes columnas de CSV (índices Python desde cero) han sido verificadas numéricamente:

| Índice | Nombre propuesto | Unidad |
|---:|---|---|
| 0 | time_s | s simulados |
| 1 | E_import_kWh | kWh |
| 2 | E_export_kWh | kWh |
| 3 | E_PV_kWh | kWh (neta) |
| 4 | E_discharge_kWh | kWh |
| 5 | E_charge_kWh | kWh |
| 6 | E_load_kWh | kWh |
| 7 | P_PCC_avg_kW | kW (neta) |
| 8 | P_PV_avg_kW | kW |
| 9 | P_BESS_avg_kW | kW (neta) |
| 10 | P_load_avg_kW | kW |
| 11 | P_peak_kW | kW |
| 12 | E_residual_kWh | kWh |
| 13 | SOC_pu | pu |

Leer con pandas.read_csv(..., header=None, names=[...]). La primera fila t=0 es inicialización, no intervalo completo. Los promedios en t=15k corresponden a [15(k−1),15k]. Son mediciones pasadas, no predicción del próximo intervalo. Usar energía de ambos sentidos para métricas brutas y diferencias para potencias netas. Python puede recalcular peak y balance; por ahora conservar estos canales PLECS para auditoría y compatibilidad de resultados.

## 5. Resultados verificados y evidencia de cierre

Prueba con perfiles locales de California del 20/06/2018, SOC=0.6 inicial, BESS referencia P=Q=0 todo el día. CSV de entrada: plecs/Load_UCSD_20180620.csv, PV_UCSD_20180620.csv y BESS_UCSD_20180620.csv. Tienen encabezados, 96 intervalos y 97 muestras incluyendo fila terminal repetida a 1440 s. From File debe mantener cada valor durante 15 s (ZOH); al analizar energía no contar la última fila como intervalo adicional.

Prueba de 60 s: energía carga 39.189992 vs ideal 39.229750 kWh; importación bruta 39.191686; peak 39.665100 vs 39.693 kW; SOC final 0.599994789; 16 promedios verificados. CSV histórico recuperable del commit cedd716ed9a8840aa01dd82907b4c30de959308c.

Prueba de 1440 s corregida: commit ea44d4aa2ccd7d2391413f95408567541be5487c; modelo blob dd3933141b78d6e4c33e0fbbae975dd87bcbb4b4; CSV blob 27ecd90816d8d82ff14c4ee2e15d1e735a6b1eaa. El usuario ejecutó PLECS; la revisión posterior leyó modelo y datos completos de GitHub y recalculó métricas independientemente.

| Magnitud | Ideal de perfiles | PLECS |
|---|---:|---:|
| Demanda kWh | 1181.923 | 1181.1838139508704 |
| FV kWh | 218.992 | 218.991405594892 |
| Importación bruta kWh | 962.931 | 962.1940116666452 |
| Exportación kWh | 0 | 0.0015249563958461 |
| Descarga BESS kWh | 0 | 0.0028028572568689 |
| Carga BESS kWh | 0 | 0.0028812113915378 |
| Importación neta kWh | 962.931 | 962.1924867102493 |
| Peak kW | 60.156 | 60.08766109110422 |
| SOC final pu | 0.6 sin pérdidas | 0.5998729511234547 |

97×14 valores finitos; tiempos 0:15:1440; 384 promedios recalculados, máxima discrepancia 2.2027e-13 kW; peak correcto en todos los pasos, máximo registrado al final del intervalo 06:15–06:30 (390 s); residuo máximo 1.3642e-10 kWh. Cinco acumuladores no negativos monótonos. MAE/RMSE (W): carga 30.799/32.048; FV 0.178/0.544; PCC 30.771/32.024; BESS 0.0034/0.0305. SOC baja 0.0127049 puntos porcentuales (unos 12.7 Wh nominales internos); causa exacta no determinada mediante CSV. Diferencias no prueban ausencia de pérdidas. Conclusión: integración diaria aprobada para BESS sin despacho; aún no acreditadas energía y signos con carga/descarga significativas ni convergencia del solver.

## 6. Próxima etapa: interfaz RPC (no implementada todavía)

Primera opción: RPC nativo de PLECS Standalone (XML-RPC/JSON-RPC). La idea de llamadas simulate por intervalos de 15 s con preservación de estado debe comprobarse en la versión instalada antes de fijar la API. Documentación oficial de partida: https://docs.plexim.com/plecs/5.0/scripting/. No dar por válidas firmas de ejemplo de chats anteriores sin consultar documentación; revisar en particular InitialSystemState, StartTime, TimeSpan, OutputTimes, get/SystemState, ModelVars, nombres de modelos, y opciones de salida. Si alguna no aplica, probar alternativa oficialmente soportada de checkpoint/reanudación. No asumir que guardar SOC es guardar todos los estados.

Plan incremental, sin implementar simultáneamente el controlador definitivo:

1. Crear o utilizar feature/plecs-rpc. Verificar rama y commit antes de editar. Conservar intacta la planta canónica validada como baseline.
2. Habilitar servidor RPC desde la interfaz de PLECS y confirmar puerto/protocolo en la instalación local; localhost:1080 fue propuesta, no configuración confirmada. No exponer servidor a internet.
3. Prueba mínima de conexión y carga/lectura de modelo, sin modificar la planta. Usar xmlrpc.client de Python si XML-RPC está disponible. Consultar documentación de resultados y verificar formato.
4. Probar estado final y restauración en un modelo simple con integrador continuo y estado discreto Delay/ZOH; comparar ejecución única de 30 s contra dos de 15 s. Confirmar que el estado de los integradores, bloques discretos y tiempo absoluto se conserva, y que no se duplican eventos de frontera.
5. Añadir Outports al nivel superior de Micro-grid para energías, promedios, peak/residuo y SOC. Considerar incluir potencias instantáneas o mediciones adecuadas al inicio de intervalo para el control reactivo, sin fuga de información futura. No confundir un promedio del último intervalo con el estado instantáneo.
6. Proporcionar referencia P_BESS_ref_W externa por una variable o entrada soportada. Mantener Q=0 para peak shaving salvo justificación. Conservar modo CSV para regresión del baseline si resulta práctico. Validar que el estado restaurado no sobrescribe la nueva consigna y que el perfil real sigue el reloj absoluto.
7. Crear src/plecs_interface.py y un script de prueba; interfaz propuesta reset/step/close, sin fijar aún firma. step(k, referencia) ejecuta exactamente el intervalo, devuelve observaciones válidas en t_(k+1), y mantiene el estado para el siguiente. Registrar errores y fallar si tiempos o dimensiones no concuerdan. No reenviar perfiles de futuro al controlador.
8. Ensayo de equivalencia: BESS nulo durante 60 s, simulación continua vs 4×15 s con estados preservados; comparar energías, promedios, SOC y estados disponibles. Verificar que el ToFile no sobrescribe o pierde filas al segmentar; preferir registro Python de resultados RPC para las pruebas segmentadas.
9. Ensayo activo: consignas conocidas de carga/descarga (dentro de límites), verificar signos, SOC y continuidad del enlace DC, corrientes, PI, PLL, integradores de energía, rampas y delays. Comparar paso máximo actual contra paso fino bajo eventos rápidos. No asumir que una referencia aplicada cambia exactamente la potencia media del mismo intervalo.
10. Solo tras aprobar lo anterior, evaluar una ejecución diaria RPC de 96 pasos y registrar duración/memoria. Si el coste es excesivo, decidir metodología de evaluación con el usuario; distinguir claramente planta PLECS de simulación energética Python.

Causalidad: en el instante k se dispone de observaciones anteriores y de mediciones actuales que estén definidas en el contrato. Se decide u[k], se simula [t_k,t_(k+1)], se devuelve y[k+1]. Al inicio no hay promedio del intervalo anterior; establecer inicialización explícita. No introducir un retardo adicional accidental ni usar el promedio futuro para calcular la acción que lo produjo.

## 7. Funcionalidades posteriores y ubicación

| Función | Entorno | Ruta propuesta (si no existe) |
|---|---|---|
| Planta, controles locales, limitadores, energía y adquisición | PLECS | plecs/Micro-grid.plecs |
| Cliente RPC y orquestación por intervalos | Python + PLECS | src/plecs_interface.py + puertos/variables del modelo |
| Perfiles de pruebas y conversión temporal | Python | src/plecs_profiles.py |
| Lectura/validación CSV y métricas | Python | src/energy_metrics.py |
| Control reactivo definitivo | Python | src/reactive_control.py (reusar sizing) |
| Pronósticos causales de carga/FV | Python | src/forecasting.py |
| MPC continuo | Python | src/mpc.py |
| Gemelo energético | Python | src/digital_twin.py |
| Perturbaciones de pronóstico | Python | src/forecast_uncertainty.py |
| Selección de política | Python | src/supervisor.py |
| Campaña, gráficos, comparación | Python + PLECS | src/experiments.py, notebooks, results |

Las rutas son propuestas y no archivos existentes. Mantener datos crudos intactos. En Python solo están implementados EDA, sizing preliminar y diseño eléctrico. requirements.txt incluye numpy, pandas, matplotlib, tzdata, jupyterlab e ipykernel; incorporar dependencias de optimización/pronóstico únicamente al elegirlas.

## 8. Decisiones abiertas y evaluación final

- Umbral definitivo y política de recarga. Fijar con train/validation; no seleccionar mirando test.
- AR/ARX, baseline estacional y ventanas causales, errores por horizonte y hora. Pronosticar FV y demanda, no usar perfiles sintéticos perfectos.
- MPC: objetivo, penalizaciones, horizonte (12 h/48 intervalos solo propuesta), carga/descarga simultánea, SOC terminal, factibilidad y solver. Formulación continua acordada, no MILP por defecto. No imponer eficiencias de sizing al gemelo sin reconciliarlas con pérdidas eléctricas.
- Gemelo: modelo energético completo e independiente, sincronización y fidelidad respecto de planta. Evitar duplicar pérdidas o usarlo como observador exclusivamente. La reducción de error de pronóstico no es por sí sola aporte del supervisor.
- Supervisor: horizonte, criterio de selección, desempate/histéresis, frecuencia de cambios, tratamiento de restricciones y comparación justa de candidatos. Evaluar si realmente mejora; no garantizarlo.
- Experimentos: mismo perfil real, estado inicial, recursos y restricciones para reactivo/MPC/supervisado; SOC terminal comparable o contabilizar variación; peak, energía sobre umbral, import/export, throughput, SOC, factibilidad, errores de emulación y forecast separados, tiempo de cómputo y cambios de estrategia. Seleccionar días de evaluación con criterio predefinido y mantener test 2019 reservado.
- Validación eléctrica pendiente: convergencia de solver, BESS activo con monitoreo, arranque, anti-windup, coste de simulación. Evitar afirmar estabilidad global sin prueba.

## 9. Git y forma de trabajo

main contiene las etapas EDA y diseño eléctrico fusionadas. feature/energy-integration contiene la planta y prueba diaria validada; la fusión a main queda a cargo del mantenedor. feature/plecs-rpc debe partir del estado actualizado de integración, no del main anterior que carece de esos cambios. No hacer merge a main ni eliminar ramas sin indicación. Los cambios de documentación no deben tocar modelos, CSV de resultados ni scripts. Para futuras fases, actualizar README y este archivo con evidencia, commit y decisiones, no con promesas.

Preferencia de trabajo: explicaciones en español, por etapas, indicar qué hacer, por qué y siguiente prueba. No repetir preguntas respondidas ni presentar parámetros arbitrarios sin justificar. Si se entrega un .plecs, basarlo en sintaxis comprobada del repositorio, validar conexiones, Goto/From e índices; reconocer que no se puede ejecutar PLECS aquí si no hay licencia/entorno. Para revisiones de commits, leer el archivo real y resultados; el conector fetch_file puede devolver contenido vacío por tamaño, pero fetch_blob con su SHA permitió recuperar el modelo completo en revisiones recientes.

**Punto de arranque del siguiente chat:** leer README y este archivo en la rama feature/plecs-rpc, verificar HEAD actual, comprobar si el usuario ya habilitó RPC, consultar API oficial y comenzar con una prueba mínima de conexión y continuidad de estado. No repetir Energy Monitoring ni dar por implementada la comunicación. 
