# Migrogrid-Digital-Twin

## Gemelo digital energético para control terciario de una microrred PV–BESS

Proyecto de investigación del curso Control Avanzado de Micro-Redes, Universidad de Chile.

**Estado al 1 de diciembre de 2026:** integración básica Python–PLECS validada localmente (RPC-01 a RPC-07), incluyendo 24 h segmentadas sin despacho y transitorios con BESS activo. Siguiente etapa: automatización de perfiles y registros, contrato causal de mediciones y control terciario. Los controladores definitivos, gemelo digital y supervisor aún no están implementados.

**Reproducibilidad:** la planta con 20 canales RPC y las pruebas hasta RPC-06b están publicadas en la rama de integración. Los archivos locales `src/plecs_interface.py`, `test_plecs_interface.py`, `test_plecs_daily.py` y la evidencia RPC-07 deben incorporarse mediante commit del mantenedor; no estaban disponibles en las rutas verificadas de GitHub al actualizar este README. El contexto técnico ampliado se entrega por separado como Markdown local.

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
| SOC inicial / mínimo / máximo | 60 % / 20 % / 90 % |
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

| Funcionalidad | Estado |
|---|---|
| EDA UCSD, sizing y diseño eléctrico | Implementados; disponibles en GitHub. |
| Planta AC, FV, carga PQ, BESS y control local | Implementados; planta canónica `plecs/Micro-grid.plecs`. |
| Energy Monitoring | Validado con reposo y carga/descarga; 13 canales energéticos. |
| RPC nativo de PLECS Standalone 5.0 | Validado en localhost:1080; 20 canales de salida y referencia externa. |
| Solver y preservación de estados | Validados para condiciones ensayadas; configuración operacional explícita. |
| Interfaz reutilizable reset/step/close | Implementada y aprobada localmente; pendiente publicar código y resultados finales. |
| Caso base diario | RPC-07 aprobado localmente: 96 pasos y 95 restauraciones. |
| Automatización de perfiles y métricas | Parcial: EDA y pruebas específicas existentes; generalización pendiente. |
| Contrato causal y mediciones actuales | Pendientes: P_PCC, P_FV, P_load y decisión inicial. |
| Control reactivo | Prototipo de sizing existente; política definitiva pendiente. |
| Pronósticos, MPC, gemelo y supervisor | Pendientes. |
| Evaluación comparativa | Pendiente, incluido día completo con despacho activo. |

### Pruebas de integración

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

PLECS expone cinco puertos energéticos (anchos 6, 4, 1, 1, 1) y cinco eléctricos (anchos 3, 1, 1, 1, 1): 20 canales escalares. Orden: E_import, E_export, E_PV, E_discharge, E_charge, E_load (kWh); P_PCC_avg, P_PV_avg, P_BESS_avg, P_load_avg, P_peak (kW); E_residual (kWh); SOC (pu); Va/Vb/Vc (V); i_d/i_q (A); P_BESS (W); Vdc (V). El tiempo se devuelve por separado.

El cliente local `PlecsInterface` usa XML-RPC, `ModelVars` con P_BESS_ref_W y Q_BESS_ref_var=0, `SystemState` e `InitialSystemState`. `step(p_ref_kw)` avanza 15 s, verifica tiempos, dimensiones, finitud, continuidad de energías/SOC y promedios, y devuelve un StepResult. `reset()` descarta el estado sin ejecutar PLECS; observation es None antes del primer paso. No reintentar automáticamente una simulación fallida.

En el instante k se decide u[k] usando exclusivamente observaciones disponibles y pronósticos emitidos hasta ese instante; después se simula el intervalo y se recibe y[k+1]. Los promedios son retrospectivos; la muestra inicial no es un intervalo. Pendiente: añadir P_PCC, P_FV y P_load actuales (tags P3, P5, P_load), definir qué lado del evento de frontera se observa y resolver la inicialización sin acceso al futuro. No confundir potencia instantánea con promedio de 15 minutos. Cambiar el contrato de canales y actualizar pruebas coordinadamente.

## 7. Hoja de ruta y lugar de implementación

Las rutas nuevas son propuestas. Priorizar reproducibilidad y avanzar por pruebas pequeñas antes de ejecutar días completos.

| Orden | Funcionalidad | Dónde | Entregable |
|---:|---|---|---|
| 0 | Consolidar evidencia RPC | Git + Python | Publicar los scripts locales y resultados RPC-07; conservar el baseline histórico. |
| 1 | Automatizar perfiles y análisis de registros | `src/plecs_profiles.py`, `src/energy_metrics.py` | Selector de fecha, exportación W/var y tiempo simulado, manifiesto/timestamps, manejo DST y huecos; métricas y regresión automatizadas. |
| 2 | Contrato de mediciones causales | PLECS + `src/plecs_interface.py` | Mediciones presentes, semántica de frontera e inicialización; prueba sin fuga de futuro. |
| 3 | Control reactivo | `src/reactive_control.py` | Umbral, recarga, límites y condición terminal; reusar sizing, probar lazo cerrado. |
| 4 | Pronósticos causales de carga y FV | `src/forecasting.py` | Persistencia estacional como primer baseline, AR/ARX opcionales si se justifica; evaluar errores por horizonte en 2018. No requiere ML avanzado. |
| 5 | MPC continuo | `src/mpc.py` | Optimización de horizonte móvil, aplicar primera acción; límites, eficiencia y SOC terminal. |
| 6 | Gemelo digital energético | `src/digital_twin.py` | Modelo independiente completo, sincronización y validación frente a PLECS bajo acciones comunes. |
| 7 | Perturbaciones de pronóstico | `src/forecast_uncertainty.py` | Trayectoria perturbada reproducible, calibrada con 2018, sin futuro real ni acceso perfecto del MPC virtual a la trayectoria. |
| 8 | Supervisor | `src/supervisor.py` | Rollouts causales de ambas políticas, métricas, selección de una acción candidata, desempate/histéresis si se justifica. |
| 9 | Integración y campaña | `src/experiments.py`, notebooks, results | Caso base/reactivo/MPC/supervisor; validación activa diaria, comparación justa y sensibilidad. |

Automatizar perfiles y registros es la primera implementación nueva porque evita repetir exportaciones y análisis manuales para cada día. Los pronósticos se implementan antes del MPC; las perturbaciones antes del supervisor. Se puede avanzar en paralelo únicamente si los contratos de datos están fijados.

### Responsabilidades permanentes

PLECS: planta eléctrica, control local, límites físicos, aplicación de consignas, mediciones y referencia de validación. Python: ingeniería de datos, cliente RPC, pronósticos, controladores, gemelo, supervisor, ejecución, registro y análisis. Para E en kWh y P en W: E = alpha/(3,6e6) × integral(P dt_sim). El peak es el máximo de potencias medias importadas de 15 minutos.

## 8. Decisiones metodológicas y evaluación

- Umbral y recarga reactivos: seleccionar con train/validation, no a partir de test ni de un solo día.
- Pronósticos: baseline estacional causal; AR/ARX opcional, sin obligación de entrenar redes neuronales. Separar pronóstico nominal y perturbación calibrada.
- MPC: objetivo, horizonte (12 h / 48 pasos solo propuesta), eficiencias, carga/descarga simultánea y SOC terminal, restricciones y solver aún abiertos.
- Gemelo: balance energético completo, pérdidas sin doble conteo, parámetros validados con datos de planta. No usar futuro real ni futuro perturbado como pronóstico perfecto del MPC virtual.
- Supervisor: horizonte, criterio, desempate, cambios frecuentes y tratamiento de factibilidad. Simular políticas realimentadas, no mantener congelada su primera acción.
- Evaluar cuatro estrategias con igual perfil real, condiciones iniciales, límites y oportunidades de recarga. SOC terminal comparable o ajuste energético explícito. Métricas: peak, exceso sobre umbral, importación/exportación, throughput, SOC, violaciones, errores de forecast y emulación por separado, coste computacional y cambios de política.
- Reservar 2019 para prueba final. Seleccionar días y parámetros en 2015–2018; gestionar días de 92/96/100 intervalos y faltantes. No afirmar que el supervisor mejora hasta demostrarlo.
- Pendiente: operación activa de 24 h, cobertura de SOC/potencia, revisión de arranque y anti-windup si procede; no confundir pruebas funcionales con demostración formal de estabilidad.

## 9. Estructura y flujo Git

```text
data/                       # Datos UCSD originales
docs/                       # EDA y diseño eléctrico
notebooks/                   # EDA
plecs/
  Micro-grid.plecs           # Planta canónica con 20 canales RPC
  Load_UCSD_20180620.csv
  PV_UCSD_20180620.csv
  BESS_UCSD_20180620.csv    # Entrada histórica de referencia, no fuente RPC
  energy_monitoring.csv     # Salida mutable; no baseline inmutable
  tests/RPC_State_Test.plecs
src/
  eda_clean.py
  bess_sizing.py
  electrical_design.py
  tests/                    # Pruebas RPC publicadas hasta convergencia
  plecs_interface.py        # Implementado localmente; pendiente de publicar
  test_plecs_interface.py   # Local; ruta por consolidar
  test_plecs_daily.py       # Local; ruta por consolidar
results/
  rpc_convergence/           # Publicado
  rpc_interface/             # Resultados locales; pendiente publicar evidencia
requirements.txt
README.md
```

Los tests movidos a `src/tests/` requieren revisar imports y resolución de rutas si se trasladan allí los nuevos scripts; no dar por validado ese traslado. El documento ampliado de continuidad se conserva fuera de GitHub por decisión del mantenedor.

- `feature/plecs-rpc`: integración RPC, base de la próxima fase.
- `feature/tertiary-control`: rama de continuación basada en la rama RPC actualizada.
- `main`: divergió de la rama RPC; no se fusiona ni reescribe sin revisar las diferencias y autorización.
- `feature/energy-integration`: etapa histórica de integración energética.

**Próximo paso:** incorporar los archivos RPC locales y su evidencia en la rama de continuación, automatizar perfiles y métricas, completar el contrato causal y probar el controlador reactivo. No repetir las pruebas ya aprobadas salvo regresión por cambios.
