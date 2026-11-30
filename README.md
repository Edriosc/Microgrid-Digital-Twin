# Migrogrid-Digital-Twin

## Gemelo digital energético para control terciario de una microrred PV–BESS

Proyecto de investigación del curso Control Avanzado de Micro-Redes, Universidad de Chile.

**Estado al 30 de noviembre de 2026:** planta eléctrica implementada y validada preliminarmente; perfiles históricos integrados; medición energética en desarrollo. El control terciario, el gemelo digital y el supervisor todavía no están integrados.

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

**Solver:** el usuario reportó una simulación diaria terminada con paso máximo de 2e-3 s (frente a 2e-5 s iniciales). Es una configuración provisional: falta contrastar cuantitativamente los resultados con el paso original, incluyendo BESS activo y transitorios rápidos. El paso máximo no es el paso efectivo del solver adaptativo.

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
| Integración UCSD (día de prueba) | Python + PLECS | Tres CSV y modelo principal publicados. Simulación de 24 h reportada con BESS sin despacho. |
| Validación numérica del solver | PLECS + Python | Pendiente comparación cuantitativa y costo computacional. |
| Energy Monitoring | PLECS | Archivo auxiliar desarrollado localmente; última corrección pendiente de ejecución, integración y commit. |
| Control reactivo | Python | Existe prototipo en bess_sizing.py; política definitiva e integración pendientes. |
| Pronósticos | Python | Pendiente implementación y validación causal. |
| MPC continuo | Python | Pendiente. |
| Interfaz de lazo cerrado | Python + PLECS | Pendiente. |
| Gemelo digital energético | Python | Arquitectura definida; implementación y validación pendientes. |
| Supervisor | Python | Arquitectura definida; criterio y experimentos pendientes. |
| Evaluación comparativa | Python + PLECS | Pendiente. |

Las pruebas eléctricas y la simulación diaria se han validado visualmente en las sesiones de trabajo, no mediante una certificación formal de estabilidad. El modelo PLECS principal es demasiado grande para la recuperación completa mediante el conector usado en esta revisión; no se ha reejecutado aquí.

### Primera prueba con perfiles históricos

Día local 20 de junio de 2018, SOC inicial 60 %, BESS sin despacho. Archivos de entrada en `plecs/`: `Load_UCSD_20180620.csv`, `PV_UCSD_20180620.csv`, `BESS_UCSD_20180620.csv`. Contienen 96 intervalos de 15 s simulados y una fila final a 1440 s que mantiene el último valor.

Referencias ideales calculadas directamente de esos CSV (sin pérdidas y sin contar la fila terminal como otro intervalo):

| Magnitud | Valor |
|---|---:|
| Energía demandada | 1181,923 kWh |
| Energía FV | 218,992 kWh |
| Importación | 962,931 kWh |
| Exportación | 0 kWh |
| Peak de importación | 60,156 kW |

Falta contrastar estos valores con las integrales de las potencias medidas en PLECS. El BESS con referencia nula no implica necesariamente consumo interno exactamente nulo.

## 6. Hoja de ruta y lugar de implementación

Las rutas nuevas indicadas a continuación son propuestas de organización, no archivos que ya existan.

| Orden | Funcionalidad pendiente | Dónde | Entregable / verificación |
|---:|---|---|---|
| 1 | Terminar Energy Monitoring: energías por sentido, promedios por intervalo, peak, SOC y residuo | PLECS | Integrar subsistema en `plecs/Micro-grid.plecs`. Corregir configuración To File, validar signos y banco de pruebas. |
| 2 | Comparar solver y auditar balance energético | PLECS + Python | Repetir ensayo eléctrico con BESS activo a distintos pasos; comparar promedios, SOC y transitorios. Validar el día histórico y registrar tiempo/RAM. |
| 3 | Automatizar generación de perfiles y validación de registros | Python | Propuesta: `src/plecs_profiles.py`, `src/energy_metrics.py`. Exportar W/var y tiempo comprimido; conservar referencias y timestamps. |
| 4 | Pronósticos causales de carga y FV | Python | Propuesta: `src/forecasting.py`. Persistencia estacional como baseline; AR/ARX como candidatos. Validar error multihorizonte, peaks y sesgos en 2018. |
| 5 | Control reactivo | Python | Propuesta: `src/reactive_control.py`. Reutilizar lógica de sizing; definir umbral, recarga, límites y condición terminal. |
| 6 | MPC continuo | Python | Propuesta: `src/mpc.py`. Optimizar carga/descarga, potencia en PCC y restricciones energéticas; aplicar primera acción. |
| 7 | Comunicación y sincronización Python–PLECS | Python + PLECS | Propuesta: `src/plecs_interface.py` y puertos de referencia/medición en PLECS. Evaluar RPC u otra interfaz soportada; comprobar intercambio por intervalo, continuidad del estado y causalidad. |
| 8 | Gemelo digital energético | Python | Propuesta: `src/digital_twin.py`. Balance de potencia, evolución SOC, pérdidas/eficiencias coherentes con PLECS, límites y emulación de las políticas. Validar con acciones e inputs comunes antes de introducir pronósticos. |
| 9 | Perturbaciones de pronóstico | Python | Propuesta: `src/forecast_uncertainty.py`. Calibrar usando residuos de 2018, sin acceso al futuro real. Definir magnitud, ruido/desplazamientos y número de trayectorias. |
| 10 | Supervisor de estrategias | Python | Propuesta: `src/supervisor.py`. Recibir métricas y referencias candidatas, seleccionar acción, registrar criterio y cambios de estrategia. |
| 11 | Campaña experimental | Python + PLECS | Propuesta: `src/experiments.py`, `notebooks/`, `results/`. Comparar las tres estrategias en 2019, con iguales restricciones e inicialización; medir tiempos y sensibilidad. |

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
│   └── electrical_design.md
├── notebooks/
│   └── 01_eda_ucsd.ipynb
├── plecs/
│   ├── Micro-grid.plecs      # Planta principal para integración energética
│   ├── Load_UCSD_20180620.csv
│   ├── PV_UCSD_20180620.csv
│   ├── BESS_UCSD_20180620.csv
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
- `feature/energy-integration`: rama activa; perfiles históricos y medición energética.
- Ramas futuras propuestas: `feature/forecasting`, `feature/tertiary-control`, `feature/digital-twin`, `feature/supervisor`. Crear a partir de main actualizado cuando corresponda, tras validar la etapa anterior.

**Siguiente paso inmediato:** validar el archivo auxiliar Energy Monitoring, copiar el subsistema al modelo principal, configurar exportación a intervalos terciarios y repetir la prueba diaria del 20/06/2018 para verificar numéricamente las energías y el peak.
