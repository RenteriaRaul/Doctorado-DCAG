# Cierre metodológico de la Etapa 4.6

Proyecto Doctorado-DCAG · Caso piloto Villa de Álvarez, Colima

## Decisiones

- Se conservan los siete escenarios SSP disponibles: SSP119, SSP126, SSP245, SSP370, SSP434, SSP460 y SSP585. El procesamiento detecta escenarios dinámicamente; ERA5 se mantiene como referencia histórica independiente.
- El método espacial seleccionado es IDW con potencia 2. La cobertura municipal reportada es del 100%; esto no implica resolución climática efectiva de 15 m ni valida precisión en toda el área.
- Se conservan los ajustes GEV originales. Los seis casos detectados por la revisión relativa de T100/T50 permanecen experimentales y de elevada incertidumbre. La repetición MLE reproduce sus niveles R0 desde las series disponibles, pero los parámetros R0 originales y sus intervalos de confianza no se recuperaron. Gumbel queda como sensibilidad; no sustituye los ajustes originales.
- La normalización lineal es la configuración principal: `clip((P-50)/(367.0748596191406-50),0,1)`. Se conserva su saturación como limitación conocida.
- La normalización asintótica con `k=317.0748596191406 mm` es complementaria: con `x=max(P-50,0)`, `Pn=x/(x+k)`.
- ICE_C_local_global es el indicador principal de soporte espacial SSP: `((Cd+Cg)/2)*((Ce+Cm)/2)`. ICE_A e ICE_B se conservan como sensibilidad. ICE es independiente del IPH y no representa probabilidad de exactitud.

## Limitaciones documentadas

1. Nueve coordenadas son comunes entre los escenarios SSP.
2. La extrapolación geométrica alcanza el 27.59% del municipio.
3. La cobertura climática regional del dominio contribuyente D8 es limitada.
4. No se identificaron el modelo climático ni el miembro de ensamble.
5. Seis ajustes GEV tienen elevada sensibilidad estadística; no hay intervalos de confianza disponibles.
6. La normalización lineal se satura en el límite superior.
7. Dos coordenadas ERA5 no aparecen en la ejecución: 18.6885, −104.0625 y 19.2506, −104.6250. No se recuperó el motivo de exclusión.
8. ICE_C es experimental y no está calibrado como probabilidad de exactitud.
9. La cuadrícula territorial de 15 m no es la resolución climática efectiva.

## Trazabilidad de productos

Se referencian, sin regenerar ni incorporar al repositorio, las corridas R2 de catálogo, confianza espacial, la revisión 4.6.1, el complemento de seis ajustes y la referencia de precipitación CONAGUA. Sus rutas absolutas y productos principales están en `config/climate_hazard_stage46.json`.

Los ejecutores preservados son `scripts/run_stage46_spatial_confidence.py` y `scripts/run_stage461_sensitivity.py`. Generan un directorio de corrida exclusivo con marca UTC; si el directorio existe, se detienen en lugar de sobrescribirlo. Los módulos reutilizables son `scripts/climate_hazard_scenarios.py` y `scripts/climate_spatial_confidence.py`, con pruebas sintéticas focalizadas.

## Validación y alcance

La revisión de cierre ejecutó `python -B -m unittest test_climate_hazard_scenarios`: 7 pruebas aprobadas, incluida la detección sintética de los siete SSP y ERA5 independiente. No se repitió la suite de confianza espacial, ya aprobada y sin cambios funcionales en ese módulo. No se regeneraron superficies, índices ni resultados. La Etapa 4.7 no ha comenzado.
