# Guia de Pipeline y Archivos

## Orden real del pipeline
1. `main.cpp` lee el video y crea los modulos.
2. `YoloOnnxDetector` entrega detecciones base.
3. `DetectionFilters` aplica NMS.
4. `SimpleTracker` mantiene ids estables.
5. `CameraMovementEstimator` corrige paneo de camara.
6. `TeamColorAssigner` clasifica jugadores por equipo.
7. `ViewTransformer` proyecta pies al campo.
8. `RefereeValidator` filtra arbitros confiables.
9. `BallLocator` estima balon y confianza.
10. `PlayerBallAssigner` calcula poseedor probable.
11. `TeamTacticalAnalyzer` genera metricas colectivas.
12. `HeatmapAccumulator` acumula ocupacion.
13. `MatchVideoRenderer` dibuja overlay y minimapa.
14. `MetricsExporter` escribe `output/data.csv`.

## Que tecnica usa cada modulo
- `YoloOnnxDetector.cpp`: deteccion profunda con OpenCV DNN.
- `CameraMovementEstimator.cpp`: Lucas-Kanade optical flow.
- `TeamColorAssigner.cpp`: KMeans + votacion temporal.
- `ViewTransformer.cpp`: homografia y perspective transform.
- `RefereeValidator.cpp`: reglas geometricas, color y contexto.
- `BallLocator.cpp`: HSV, Canny, Hough, continuidad temporal, reglas de contexto.
- `PlayerBallAssigner.cpp`: distancia a pie y resolucion de ambiguedad.
- `TeamTacticalAnalyzer.cpp`: reglas espaciales sobre coordenadas de campo.
- `HeatmapAccumulator.cpp`: acumulacion de densidad por celdas.
- `MatchVideoRenderer.cpp`: visualizacion conservadora.
- `MetricsExporter.cpp`: salida tabular para auditoria y analisis.

## Variables y salidas que si son defendibles hoy
- conteo de jugadores A/B
- posesion acumulada aproximada
- arbitros confirmados
- ball confidence
- heatmap de ocupacion
- posiciones proyectadas al campo
- ancho y largo por equipo
- ocupacion por tercios y carriles

## Variables que requieren evaluacion con ground truth
- precision
- recall
- F1
- IoU
- mAP

## Recomendacion para la sustentacion
Cuando muestres el video, insiste en esta idea:
- el sistema no rellena informacion falsa
- si algo es dudoso, lo marca como no confiable
- eso mejora la calidad del analisis tactico y evita decisiones basadas en errores visuales
