# Football Player Analysis C++

Proyecto C++ autocontenido con OpenCV. No depende del proyecto C++ anterior ni de carpetas con README vacios.

## Carpetas reales

- `bin`: ejecutable y DLLs.
- `input`: video de entrada.
- `models`: modelo ONNX.
- `calibration`: homografia de cancha.
- `output`: video `output.avi` y metricas `data.csv`.
- `include` y `src`: codigo C++ del sistema.

## Modulos

- `YoloOnnxDetector`: inferencia YOLO ONNX.
- `SimpleTracker`: tracking por centroides.
- `TeamColorAssigner`: asignacion de equipos por KMeans sobre camiseta.
- `BallLocator`: balon por YOLO si existe y fallback clasico conservador.
- `MatchVideoRenderer`: dibujo de jugadores, balon, panel y minimapa.
- `MetricsExporter`: exportacion de metricas visibles a CSV.

## Documentacion de sustentacion

- `docs/SUSTENTACION_TECNICA_Y_TALLER.md`: justificacion tecnica alineada a rubrica.
- `docs/GUIA_PIPELINE_Y_ARCHIVOS.md`: recorrido corto del pipeline y de cada modulo.

## Ejecucion

```powershell
.\run_demo.ps1
```

Salidas:

- `output/output.avi`
- `output/data.csv`
