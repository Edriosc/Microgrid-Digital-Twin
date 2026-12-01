# Migrogrid-Digital-Twin

## Gemelo digital energético para control terciario de una microrred PV–BESS

Proyecto de investigación del curso Control Avanzado de Micro-Redes, Universidad de Chile.

**Estado al 1 de diciembre de 2026:** planta eléctrica y perfiles históricos integrados; Energy Monitoring validado numéricamente durante un día completo con BESS en reposo. Siguiente etapa: comunicación bidireccional Python–PLECS mediante RPC. El control terciario definitivo, gemelo digital y supervisor aún no están implementados.

Para retomar el trabajo con mayor detalle, consultar [contexto técnico y guía de continuidad](docs/PROJECT_CONTEXT.md).

## 1. Objetivo y alcance

Evaluar si un supervisor asistido por un gemelo digital energético puede mejorar el peak shaving de una microrred PV–BESS conectada a distribución frente a errores de pronóstico. Se compararán tres configuraciones bajo las mismas condiciones de operación:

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

**Solver actual:** RADAU, paso máximo 2e-2 s, tolerancia relativa 1e-5, TimeSpan = 1440 s. Configuración verificada en el modelo publicado; la prueba diaria sin despacho del BESS terminó correctamente. Falta contrastar cuantitativamente con el paso original 2e-5 s, incluyendo BESS activo y transitorios rápidos. El paso máximo no es el paso efectivo del solver adaptativo.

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

## 5. Estado actual

| Funcionalidad | Entorno | Estado / evidencia |
|---|---|---|
| EDA y limpieza UCSD | Python | Implementado; scripts y documentación en GitHub. |
| Dimensionamiento preliminar BESS | Python | Implementado; caso central 50 kW / 100 kWh, no óptimo demostrado. |
| Red, FV, carga PQ, convertidores, batería y SOC | PLECS | Implementados; pruebas eléctricas realizadas y rama fusionada en main. |
| Límites de potencia, SOC y corriente del BESS | PLECS | Implementados y probados en los ensayos previos. |
| Compresión temporal | PLECS | Implementada; comparación previa de factores 30 y 60. |
| Integración UCSD (día de prueba) | Python + PLECS | Implementado; tres CSV, modelo y resultados de 24 h publicados. |
| Validación numérica del solver | PLECS + Python | Pendiente comparación cuantitativa y costo computacional. |
| Energy Monitoring | PLECS | Integrado y validado en pruebas de 60 y 1440 s con BESS en reposo; pendiente validar carga y descarga significativas. |
| Control reactivo | Python | Existe prototipo en bess_sizing.py; política definitiva e integración pendientes. |
| Pronósticos | Python | Pendiente implementación y validación causal. |
| MPC continuo | Python | Pendiente. |
| Interfaz de lazo cerrado | Python + PLECS | Próxima etapa: RPC nativo de PLECS Standalone; verificar continuidad de estados y tiempos. |
| Gemelo digital energético | Python | Arquitectura definida; implementación y validación pendientes. |
| Supervisor | Python | Arquitectura definida; criterio y experimentos pendientes. |
| Evaluación comparativa | Python + PLECS | Pendiente. |

Las pruebas eléctricas previas incluyen verificaciones visuales y funcionales, no una demostración formal de estabilidad. La simulación diaria se validó cuantitativamente mediante lectura del modelo completo y análisis independiente de los 96 intervalos del CSV publicado; la ejecución de PLECS fue realizada por el usuario.

### Primera prueba con perfiles históricos

Día local 20 de junio de 2018, SOC inicial 60 %, BESS sin despacho. Archivos de entrada en `plecs/`: `Load_UCSD_20180620.csv`, `PV_UCSD_20180620.csv`, `BESS_UCSD_20180620.csv`. Contienen 96 intervalos de 15 s simulados y una fila final a 1440 s que mantiene el último valor.

Resultados de la prueba diaria (commit [ea44d4a](https://github.com/Edriosc/Migrogrid-Digital-Twin/commit/ea44d4aa2ccd7d2391413f95408567541be5487c)). Referencia calculada directamente de los perfiles, sin pérdidas y excluyendo la fila terminal como intervalo adicional.

| Magnitud | Referencia ideal | PLECS |
|---|---:|---:|
| Energía demandada [kWh] | 1181,923000 | 1181,183814 |
| Energía FV [kWh] | 218,992000 | 218,991406 |
| Importación bruta [kWh] | 962,931000 | 962,194012 |
| Exportación [kWh] | 0 | 0,001525 |
| Descarga BESS [kWh] | 0 | 0,002803 |
| Carga BESS [kWh] | 0 | 0,002881 |
| Peak importado [kW] | 60,156000 | 60,087661 |
| SOC final [pu] | 0,6 (ideal sin pérdidas) | 0,599873 |

Archivo: `plecs/energy_monitoring.csv`, 97 filas sin encabezado, 14 columnas, tiempos 0:15:1440 s. 384 promedios verificados contra diferencias de energías (error máximo 2,21e-13 kW); peak acumulado correcto en los 96 intervalos; residuo máximo 1,37e-10 kWh. Error relativo absoluto respecto de los perfiles ideales: carga 0,0625 %, FV 0,00027 %, importación bruta 0,0765 %, peak 0,1136 %. No equivale a una validación de convergencia del solver.

La separación de potencias por signo usa ahora f±(P) = (±P + sqrt(P² + eps_P²))/2, eps_P = 0,1 W. Se eliminó la detención por 1001 cruces por cero del bloque P_discharge observada a 1249,885 s. El error de regularización está acotado a 0,0012 kWh diarios por canal; las potencias netas se conservan algebraicamente. Las pequeñas energías de ambos sentidos incluyen transitorios y regularización. El residuo comprueba coherencia en la frontera de barra, no pérdidas totales de la planta.

Energy Monitoring conserva las cinco salidas (energías, promedios, peak, residuo y SOC). Los CSV quedan para perfiles y respaldo; la interfaz RPC será el canal de control en lazo cerrado. El contrato de datos y la prueba de continuidad se detallan en [PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md).

## 6. Hoja de ruta y lugar de implementación

Las rutas nuevas indicadas a continuación son propuestas de organización, no archivos que ya existan.

| Orden | Funcionalidad pendiente | Dónde | Entregable / verificación |
|---:|---|---|---|
| 1 | Comunicación Python–PLECS mediante RPC | Python + PLECS | `src/plecs_interface.py` (propuesto). Habilitar RPC, probar lectura de Outports, referencia externa y restauración de estados entre intervalos. |
| 2 | Validación con BESS activo y comparación de solver | Python + PLECS | Carga/descarga, SOC, restricciones, transitorios; contrastar paso actual con referencia fina. Registrar tiempo y memoria. |
| 3 | Automatizar perfiles y análisis de registros | Python | `src/plecs_profiles.py`, `src/energy_metrics.py`. Exportar W/var y tiempo comprimido; conservar timestamps. |
| 4 | Control reactivo | Python | `src/reactive_control.py`. Reutilizar sizing, definir umbral y recarga, límites y condición terminal; validar en lazo cerrado. |
| 5 | Pronósticos causales de carga y FV | Python | `src/forecasting.py`. Persistencia estacional como baseline y AR/ARX como candidatos; validar multihorizonte en 2018. |
| 6 | MPC continuo | Python | `src/mpc.py`. Despacho continuo con restricciones y horizonte móvil, aplicar primera acción. |
| 7 | Gemelo digital energético | Python | `src/digital_twin.py`. Balance de potencia, SOC, pérdidas/eficiencias y límites; validar contra PLECS con entradas y acciones comunes. |
| 8 | Perturbaciones de pronóstico | Python | `src/forecast_uncertainty.py`. Calibrar con residuos de 2018; no usar futuro real de 2019. |
| 9 | Supervisor | Python | `src/supervisor.py`. Evaluar ambas políticas en el gemelo y seleccionar referencia; documentar criterio y cambios. |
| 10 | Campaña experimental | Python + PLECS | `src/experiments.py`, notebooks y resultados; comparación justa de estrategias en 2019, sensibilidad y costo computacional. |

### PLECS: responsabilidades permanentes

- Planta eléctrica, dinámica de convertidores y batería, control local, límites físicos y protecciones.
- Aplicación de referencias de potencia externas al BESS.
- Medición de P/Q y SOC, integración de energía y promedios por intervalos; exportación de datos.
- Validación de la planta y de la fidelidad del gemelo.

### Python: responsabilidades permanentes

- Ingeniería de datos, generación de perfiles, pronósticos y caracterización de errores.
- Control terciario reactivo y MPC, gemelo energético, supervisor y coordinación de experimentos.
- Interfaz de intercambio con PLECS, registro reproducible, análisis y visualización.

El intercambio se plantea cada 15 s de simulación (15 minutos energéticos). Las potencias promedio de un intervalo están disponibles solamente al finalizarlo; la muestra inicial no corresponde a un intervalo completo. Un CSV con setpoints precalculados no constituye control en lazo cerrado. Los perfiles históricos que representan el futuro de la planta no pueden ser utilizados como mediciones futuras de los controladores.

Para energías en kWh, con potencia medida en W: E = alpha/(3,6e6) × integral(P dt_sim). El peak se calcula con promedios de 15 minutos, no con picos electromagnéticos instantáneos.

## 7. Decisiones metodológicas aún abiertas

- Selección de modelo AR/ARX y sus hiperparámetros con validación cronológica.
- Umbral y regla definitiva de recarga reactiva; tratamiento de exportación.
- Función objetivo, restricciones, solver de optimización y horizonte MPC (12 h / 48 pasos como propuesta inicial), tratamiento de carga/descarga simultánea y SOC terminal.
- Modelo energético del gemelo coherente con pérdidas medidas, sin doble conteo ni convertir el proyecto en identificación de parámetros.
- Criterio y horizonte del supervisor, frecuencia de selección, desempate y necesidad de histéresis.
- Interfaz efectiva Python–PLECS y estrategia de evaluación de larga duración según costo de simulación. Si se utiliza Python para períodos extensos, distinguir claramente resultados del modelo energético y pruebas de la planta eléctrica.
- Gestionar transitorio de arranque, revisar anti-windup y verificar que las protecciones no invaliden las comparaciones.

## 8. Evaluación experimental

Comparar control reactivo, MPC y supervisado con idénticas series reales, condiciones iniciales, límites y oportunidades de recarga. Usar SOC terminal comparable o contabilizar diferencias energéticas finales. Métricas: peak importado, exceso sobre umbral, energía importada/exportada, utilización BESS, SOC, factibilidad, errores de emulación y pronóstico (por separado), tiempo computacional y cambios de estrategia. El aporte del supervisor es una hipótesis, no un resultado garantizado.

## 9. Estructura actual del repositorio

```text
.
├── data/                     # Datos UCSD originales
├── docs/
│   ├── eda.md
│   ├── electrical_design.md
│   └── PROJECT_CONTEXT.md   # Continuidad técnica
├── notebooks/
│   └── 01_eda_ucsd.ipynb
├── plecs/
│   ├── Micro-grid.plecs      # Planta principal para integración energética
│   ├── Load_UCSD_20180620.csv
│   ├── PV_UCSD_20180620.csv
│   ├── BESS_UCSD_20180620.csv
│   ├── energy_monitoring.csv # Prueba diaria validada
│   ├── Micro-grid_reactivo.plecs # Variante experimental, no planta de referencia
│   └── tests/               # Modelos y perfiles de pruebas eléctricas
├── src/
│   ├── eda_clean.py
│   ├── bess_sizing.py
│   └── electrical_design.py
├── requirements.txt
└── README.md
```

### Flujo de trabajo Git

- `main`: versiones consolidadas; incluye la fusión de `feature/eda-cleaning` y `feature/electrical-model`.
- `feature/energy-integration`: integración de perfiles y medición energética, validada para el caso sin despacho.
- `feature/plecs-rpc`: rama de continuación para comunicación Python–PLECS, basada en el estado actualizado de integración energética.
- Ramas futuras propuestas: `feature/forecasting`, `feature/tertiary-control`, `feature/digital-twin`, `feature/supervisor`.

**Siguiente paso inmediato:** habilitar RPC y construir una prueba mínima que preserve estados y tiempo de simulación entre dos intervalos de 15 s. No comenzar el MPC ni el gemelo hasta comprobar la interfaz. La fusión de integración energética a main queda a cargo del mantenedor.
