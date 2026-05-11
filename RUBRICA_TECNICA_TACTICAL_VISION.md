# Rubrica Tecnica - Tactical Vision (Version Concisa)

Documento alineado al codigo real de `football_player_analysis_cpp`.

## 1. Solucion y valor real (40%)

### Problema real
El analisis tactico manual en video es lento y subjetivo. Tactical Vision automatiza conteo, ocupacion y posesion estimada con evidencia exportable.

### Usuario y contexto
- Usuario: entrenador, analista, docente/estudiante.
- Contexto: video broadcast 1280x720, camara con paneo, oclusion parcial, luz variable.

### Impacto
- Reduce tiempo de revision.
- Estandariza lectura colectiva.
- Genera evidencia en `output/output.avi` y `output/data.csv`.

### Demo
Flujo autonomo: video -> deteccion -> validacion -> tracking -> minimapa -> metricas -> CSV.

## 2. Procesamiento de imagenes (30%)

### Tecnicas aplicadas
- YOLO ONNX: candidatos visuales (`src/YoloOnnxDetector.cpp`).
- NMS: elimina duplicados (`src/DetectionFilters.cpp`).
- HSV + reglas de cancha: filtra falsos positivos (`main.cpp`).
- Tracking por centroides (`src/SimpleTracker.cpp`).
- Optical Flow LK para movimiento de camara (`src/CameraMovementEstimator.cpp`).
- KMeans de camiseta + voto temporal (`src/TeamColorAssigner.cpp`).
- Homografia 105x68m (`src/ViewTransformer.cpp`).
- Balon hibrido y conservador (`src/BallLocator.cpp`).

### Pipeline coherente real
1. Leer frame y resize.
2. Estimar movimiento de camara.
3. Detectar con YOLO.
4. Filtrar por contexto + NMS.
5. Trackear y clasificar equipos.
6. Proyectar a campo (homografia).
7. Validar arbitros y balon.
8. Calcular metricas colectivas.
9. Render + export CSV.

### Caso de fallo documentado
Fallo principal: balon confundido con medias/lineas/reflejos.

Correccion aplicada:
- rechazo por torso/overlap
- penalizacion por lineas
- ancla YOLO como pista, no como verdad
- estado `no confiable` cuando no hay evidencia suficiente

## 3. Uso de IA (30%)

### Enfoque elegido
Hibrido:
- IA para deteccion inicial.
- Vision clasica + geometria + reglas para salida tactica final.

Frase de defensa:
> YOLO propone; el motor tactico decide.

### Entrenamiento y datos
- En este repo hay inferencia y postproceso.
- El modelo ONNX ya viene entrenado externamente.
- Para cierre academico completo se recomienda set local anotado (30-50 frames).

### Metricas
Metricas funcionales actuales (CSV):
- jugadores A/B
- posesion estimada
- arbitros confirmados
- estado de confianza del balon
- tercios/carriles
- bloque LOW/MID/HIGH
- ancho/largo
- heatmap

Metricas academicas (IoU, precision, recall, F1, mAP):
- no se deben inventar
- requieren ground truth anotado

## 4. Que funciona y que falta

### Funciona bien
- Deteccion y tracking de jugadores.
- Separacion de equipos por color.
- Metricas colectivas con homografia.

### A mejorar
- Robustez del balon en oclusion extrema.
- Estabilidad de posesion en disputas cerradas.
- Evaluacion formal con ground truth local.

## 5. Referencias de codigo
- Orquestacion: `main.cpp`
- Balon: `src/BallLocator.cpp`
- Equipo: `src/TeamColorAssigner.cpp`
- Homografia: `src/ViewTransformer.cpp`
- Camara: `src/CameraMovementEstimator.cpp`
- Render: `src/MatchVideoRenderer.cpp`
- Export: `src/MetricsExporter.cpp`
