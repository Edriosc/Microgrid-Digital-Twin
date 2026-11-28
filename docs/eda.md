# EDA y limpieza — Rady Hall + SDSC PV

Desde la raíz del repositorio:

```bash
python -m pip install -r requirements.txt
python src/eda_clean.py
```

Los resultados se generan en results/eda/; no se modifican los CSV originales. Las fechas se interpretan como hora local de California, se invierte el orden original antes de resolver las horas repetidas de DST y se convierte a UTC. Se conserva la hora local para variables calendario. Se mantiene la cuadrícula completa de 15 min, sin interpolar ni suavizar. Un único valor FV de -0.001 kW se corrige a cero; valores negativos mayores en magnitud se marcan inválidos. Los días completos pueden tener 92, 96 o 100 muestras por DST. El supuesto de orden cronológico original se verifica al localizar.

## Auditoría 2015–2019

175296 intervalos esperados; 175281 válidos; 8 faltantes en carga y 7 en FV, sin coincidencia. 1821 días locales completos. Entrenamiento 2015–2017: 105208/105216 válidos; validación 2018: 35040/35040; prueba 2019: 35033/35040. No ajustar hiperparámetros ni dimensionar BESS con el periodo de prueba.

## EDA de entrenamiento

1093 días completos. Peak neto diario mediano 72.95 kW, p95 100.66 kW, máximo 125.296 kW. 260 días con excedente FV. Autocorrelación a 24 h: carga 0.778, FV 0.919; a 7 días: carga 0.824, FV 0.875. El retardo UTC de 96 muestras no coincide necesariamente con la misma hora local durante transiciones DST.

## Dimensionamiento preliminar

Para un umbral L, calcular max(P_neta-L,0), su máximo diario y su integral diaria (kWh AC), sin recarga intradía. Los percentiles incluyen días sin superación.

| Umbral kW | Días que superan | P95 potencia kW | P95 energía kWh | Máximo energía kWh |
|---|---:|---:|---:|---:|
|60|928|40.66|217.20|453.34|
|70|645|30.66|119.58|336.47|
|80|403|20.66|51.85|234.89|
|90|209|10.66|12.10|145.16|

Estos son requerimientos ideales de descarga AC, no resultados de un controlador ni capacidad nominal. Para convertir energía a capacidad nominal bajo el supuesto de comenzar al SOC máximo y no recargar: dividir por eficiencia de descarga y ventana SOC. Los percentiles marginales de potencia y energía no garantizan factibilidad conjunta. Las duraciones de eventos pueden cruzar medianoche, pero no huecos.

## Próximo paso

Comparar baterías y umbrales mediante simulación energética causal en entrenamiento/validación; incluir recarga, límites y SOC terminal. Mantener 2019 reservado para evaluación final. Los perfiles son de instalaciones distintas de UCSD, no una reproducción de la topología real.

Fuente: https://doi.org/10.1063/5.0038650

## Notebook y simulación del BESS

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Abrir notebooks/01_eda_ucsd.ipynb y ejecutar todas las celdas. Alternativamente, desde la raíz, ejecutar python src/eda_clean.py y python src/bess_sizing.py. La tabla de sensibilidad se guarda en results/sizing/sizing_summary.csv. Se evalúan 96 combinaciones (48 por partición train/validation); nunca se simula test. SOC inicial 60%, ventana 20–90%, eficiencias 95%. Se conserva SOC entre días y solo se reinicia al atravesar huecos; la energía de reinicio se registra. El conjunto 2018 es continuo. No se impone SOC terminal común; esto limita las comparaciones de energía importada. La recarga desde distribución usa únicamente margen bajo el umbral, no información futura.

En validación 2018, con 50 kW y umbral 70 kW, las capacidades 50/100/200 kWh dan 108/64/12 días sobre el umbral con recarga de red, versus 175/151/135 con recarga exclusivamente FV. El peak anual de esos seis casos es 113.86 kW. Para umbral 80 kW y recarga de red, las capacidades 50/100/200 kWh dejan 38/12/1 días sobre el umbral. Propuesta provisional: 100 kWh y 50 kW como caso central; 50/200 kWh para sensibilidad. No equivale a un dimensionamiento óptimo ni a una validación eléctrica.
