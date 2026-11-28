# Diseño eléctrico preliminar — filtros LC

La planta es una barra AC trifásica de 400 V entre líneas, 50 Hz, conectada a distribución. FV 75 kVA, BESS 60 kVA / 50 kW / 100 kWh. Cada rama tiene VSC promediado, filtro LC (Lf, Rf, Cf), e impedancia de conexión independiente (Rline, Lline). No se agrega L2 como parte del filtro.

## Parámetros

Ejecutar desde la raíz: python src/electrical_design.py. Genera results/electrical/parameters_plecs.m y electrical_parameters.json. Unidades SI. No se ha ejecutado PLECS.

Supuestos: Xf=0.10 pu, Rf=0.01 pu, magnitud Qc=0.03 pu; impedancia de conexión 0.02 pu con X/R=1 sobre base de cada inversor; red SCR=20 sobre base 150 kVA, X/R=3. No son parámetros de equipos medidos. Cf en estrella por fase.

| Parámetro | FV | BESS |
|---|---:|---:|
| Lf (uH) | 679.06 | 848.83 |
| Rf (mohm) | 21.33 | 26.67 |
| Cf (uF) | 44.76 | 35.81 |
| Rline (mohm) | 30.17 | 37.71 |
| Lline (uH) | 96.03 | 120.04 |
| Kpi | 0.64 | 0.80 |
| Kii | 20.1062 | 25.1327 |

Red: Rg=16.87 mOhm; Lg=161.05 uH. Batería: Voc=800 V constante, 125 Ah, R0=0.128 ohm, Cdc=16.03 mF. Hipótesis provisionales de pérdidas y reserva DC; evitar doble conteo de eficiencias.

## Control

Park de amplitud invariante, convención q negativa del seno, corrientes positivas hacia la barra. P=1.5(vd id+vq iq), Q=1.5(vq id-vd iq). Para referencias de potencia en barra: id*=2/3 (vd P*+vq Q*)/(vd²+vq²), iq*=2/3 (vq P*-vd Q*)/(vd²+vq²). i_f*=i_line*+i_c, preferentemente corriente de condensador filtrada o compensación fundamental nominal (evaluar la dinámica de la compensación). Medir i_f para los PI, v_c para feedforward, PLL sincronizado con barra. v_inv,d*=v_c,d+PI_d-omega Lf i_f,q; v_inv,q*=v_c,q+PI_q+omega Lf i_f,d. Kp=Lf omega_c, Ki=Rf omega_c, fc=150 Hz. PLL con error vq/|v|, fn=20 Hz, zeta=0.707: Kp=177.72, Ki=15791.37. Proteger divisiones ante baja tensión, limitar corriente y tensión, implementar anti-windup. No se ha demostrado estabilidad con PLL, filtros de medición, compensación y saturación.

## Análisis

f_LC aislada ideal=912.87 Hz. Modelo pasivo por fase, fuentes de tensión fijas, carga incremental nula: dos pares oscilatorios a 1516.39 y 2593.29 Hz en red nominal; razones de amortiguamiento 0.00585 y 0.00856. Al multiplicar impedancia de red por 4, el menor modo baja a 1133.11 Hz. Estos no son polos del sistema controlado. Verificación fasorial en barra a 0.9/1/1.1 pu con Q=0 y extremos de P: If RMS máximo FV 104.74 A, BESS 80.19 A; índice de modulación sinusoidal máximo 0.914 y 0.923. No se incluye la caída de tensión de toda la red bajo carga, transitorios ni pérdidas internas del VSC.

## Implementación y pruebas

1. Fuente trifásica, Rg/Lg, carga de prueba; medir tensión y P/Q.
2. Conectar un solo VSC alimentado por fuente DC ideal, filtro LC y línea. Probar PLL, referencias de corriente, PI y feedforward con escalones pequeños y crecientes. Comprobar saturación, resonancias y balance energético.
3. Verificar P/Q en barra y luego integrar segundo VSC; ensayar escalones simultáneos y variaciones de impedancia de red.
4. Implementar batería y FV con enlace DC y transferencia de potencia coherente entre puertos del VSC. Los perfiles FV históricos son mediciones AC; distinguir referencia AC y potencia DC necesaria para cubrir pérdidas. Definir modelo de carga P/Q regularizado a baja tensión.
5. Medir costo de simulación antes de ensayar 24 h. Validar el gemelo energético respecto de promedios de potencia y SOC.

El diseño es preliminar, no una reconstrucción exacta de las tareas ni una validación dinámica. El archivo de las tareas no pudo leerse por el conector GitHub. Los datos de UCSD describen instalaciones distintas, no la topología física de esta microrred.
