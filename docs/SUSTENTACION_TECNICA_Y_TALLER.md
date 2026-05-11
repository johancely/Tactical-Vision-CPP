# Sustentacion Tecnica y Taller

## 1. Solucion y valor real

### Problema real identificado
El problema abordado es el analisis tactico automatico de partidos de futbol a partir de video broadcast. En el flujo tradicional, un analista debe revisar video manualmente para:
- contar jugadores por equipo
- ubicar zonas de ocupacion
- estimar quien tiene la posesion
- interpretar comportamientos colectivos
- construir material visual para entrenadores o reportes

Ese trabajo es lento, depende del criterio del analista y es sensible a errores cuando hay camara en movimiento, oclusiones, cambios de iluminacion o jugadas rapidas.

### Contexto y usuario objetivo
El producto esta pensado para:
- docentes y estudiantes que necesitan demostrar una solucion completa de vision por computador
- cuerpos tecnicos o analistas que requieren una primera capa automatica de lectura tactica
- escenarios de video broadcast, con camara lateral alta y resolucion aproximada 1280x720

Condiciones operativas consideradas:
- luz variable
- camara con paneo
- perspectiva oblicua
- jugadores parcialmente ocluidos
- balon pequeno y con baja visibilidad en varias jugadas

### Impacto y justificacion
La solucion vale la pena porque:
- reduce tiempo de revision manual
- entrega una base reproducible para analisis colectivo
- traduce pixeles a coordenadas de campo en metros
- permite explicar decisiones tacticas con evidencia visual y numerica
- deja trazabilidad en CSV para analisis posterior

No reemplaza a un analista humano. Su valor esta en automatizar la primera lectura espacial y dejar listo un insumo util para revision tecnica.

### Demo de producto
Durante la demo, el sistema:
1. captura video desde archivo
2. detecta jugadores, arbitros y propuestas de balon
3. corrige movimiento de camara
4. proyecta jugadores al campo con homografia
5. clasifica equipos por color de camiseta
6. calcula posesion aproximada y metricas colectivas
7. renderiza overlay, minimapa y panel lateral
8. exporta `output/data.csv`

La narrativa correcta de demo no es "detecta todo perfectamente", sino:
"ejecuta de forma autonoma un pipeline completo y, cuando una entidad no es confiable, la marca como no confiable en lugar de inventar una respuesta".

## 2. Procesamiento de imagenes

### Tecnicas aplicadas y justificacion

#### Deteccion con YOLO ONNX
Se usa YOLO como etapa de bootstrap para localizar personas y propuestas de balon. La razon de usarlo es que la deteccion inicial de objetos en escenas reales es el punto donde los metodos clasicos solos son mas fragiles.

Justificacion frente a alternativa puramente clasica:
- solo morfologia y color generan muchos falsos positivos en personas
- YOLO resuelve mejor oclusion parcial y variacion de escala
- exportado a ONNX permite correr en C++ con OpenCV DNN sin depender de Python en produccion

#### Seguimiento temporal
Se usa tracking para asociar detecciones entre frames y mantener ids estables. Esto permite:
- acumulacion de historial por jugador
- suavizado temporal
- posesion menos inestable
- metricas por track y no por bbox aislado

#### Compensacion de movimiento de camara
Se usa Lucas-Kanade optical flow con:
- `cv::goodFeaturesToTrack`
- `cv::calcOpticalFlowPyrLK`

Justificacion:
- la camara broadcast se mueve constantemente
- sin compensacion, el desplazamiento de la imagen se confunde con movimiento del jugador
- es una tecnica clasica apropiada, ligera y defendible academica y computacionalmente

#### Homografia y proyeccion al campo
Se usa transformacion proyectiva con OpenCV para pasar de coordenadas imagen a coordenadas de campo en metros.

Justificacion:
- las metricas tacticas no deben calcularse en pixeles
- el minimapa solo tiene sentido si la proyeccion respeta la geometria del campo
- permite expresar ocupacion, ancho, largo y zonas en unidades fisicas

#### Segmentacion por color y KMeans para equipos
Se toma la mitad superior del bbox del jugador y se usa KMeans para aislar el color dominante de camiseta.

Justificacion:
- la mitad superior reduce contaminacion de cesped y medias
- KMeans es una forma simple y robusta de separar color principal y fondo local
- luego se aplica votacion temporal por track para evitar cambios de equipo entre frames

#### Filtros de contexto para arbitros
Los arbitros no se aceptan solo por clase o color. Se validan con:
- geometria humana
- contexto de cancha
- contacto con cesped en la zona del pie
- color suficientemente distinto de los equipos
- persistencia temporal
- NMS para duplicados

Justificacion:
- evita confundir jugadores, publicidad o personal de banda con arbitros
- es mejor mostrar menos arbitros pero correctos

#### Deteccion conservadora del balon
El balon se maneja como candidato probabilistico. Se usan:
- propuestas YOLO de baja confianza como ancla espacial
- mascara blanca HSV
- restriccion por cancha
- supresion de lineas blancas con Canny + HoughLinesP
- circularidad
- tamano esperado
- cercania a pies de jugadores
- continuidad temporal
- rechazo por solape con el cuerpo del jugador

Justificacion:
- el balon es el objeto mas dificil: pequeno, rapido, ocluido y parecido a lineas o medias
- forzar una deteccion falsa da peores resultados tacticos que declarar `no confiable`

#### NMS
Se aplica supresion de no maximos para:
- jugadores
- arbitros
- balon

Justificacion:
- elimina cajas duplicadas
- evita contar dos veces el mismo objeto
- mejora estabilidad del tracker

### Pipeline coherente
Flujo completo implementado:
1. adquisicion de video
2. redimensionamiento del frame
3. estimacion de movimiento de camara
4. deteccion inicial
5. filtrado por clase y contexto
6. NMS
7. tracking
8. clasificacion de equipo
9. proyeccion al campo
10. validacion de arbitros
11. localizacion conservadora del balon
12. asignacion de posesion si el balon es confiable
13. metricas colectivas
14. acumulacion de heatmap
15. render final
16. export a CSV

Eso cumple con la idea de pipeline reproducible: entrada del sensor, preprocesamiento, extraccion, salida visual y salida tabular.

### Resultados en condiciones reales
Lo que funciona bien:
- deteccion de jugadores en tomas broadcast
- separacion general de dos equipos por color
- deteccion de arbitro mucho mas conservadora que versiones previas
- minimapa coherente cuando la homografia es valida
- export de metricas colectivas por frame

Lo que falla o sigue siendo fragil:
- el balon en jugadas con mucha oclusion, lineas cercanas o medias blancas
- cambios bruscos de posesion cuando varios jugadores compiten por el balon
- dependencia de una buena calibracion de homografia
- errores de conteo cuando la toma pierde jugadores por borde de imagen

### Caso de fallo documentado: balon
Problema observado:
- el sistema podia confundir balon con medias, zapatos, reflejos o lineas blancas
- en varias jugadas el balon quedaba oculto y aparecia un falso positivo en otro jugador

Causa tecnica:
- el balon tiene muy pocos pixeles
- su apariencia se parece a otros elementos blancos del campo
- el detector profundo puede dar propuestas debiles
- la rama clasica puede favorecer blobs blancos pegados al cuerpo del jugador

Correccion aplicada:
- propuestas YOLO debiles se usan como ancla, no como verdad
- se rechazo mas fuerte el solape con el bbox del jugador
- se exige contexto de cesped alrededor del candidato
- el overlay solo dibuja el balon si el estado es estable
- si no hay evidencia suficiente, se reporta `Balon: no confiable`

Mejora futura recomendada:
- detector especializado de balon entrenado solo para balon broadcast
- secuencia temporal con Kalman o filtro bayesiano especifico para balon
- usar frames etiquetados propios para ajustar umbrales
- integrar informacion de velocidad y trayectoria fisicamente plausible

## 3. Uso de inteligencia artificial

### Modelo o enfoque elegido
El enfoque elegido es hibrido:
- IA: YOLO exportado a ONNX para deteccion inicial
- vision clasica: optical flow, homografia, HSV, Canny, Hough, KMeans, NMS, reglas geometricas y tracking

Justificacion:
- solo YOLO no da justificacion suficiente para una materia de procesamiento de imagenes
- solo metodos clasicos son fragiles en escenas reales
- la combinacion aprovecha robustez de IA donde mas se necesita y explicabilidad clasica en el resto del pipeline

### Datos, entrenamiento y origen del modelo
Se parte de un modelo entrenado para futbol que luego fue exportado a ONNX para integrarlo en C++ con OpenCV DNN.

Puntos importantes para sustentar:
- el modelo no es la solucion completa, solo la etapa de deteccion inicial
- las condiciones de despliegue se parecen a las del dataset de futbol broadcast
- el pipeline agrega restricciones clasicas encima del detector para adaptarlo al caso real

Si piden hablar de splits y entrenamiento:
- el entrenamiento original del detector se hizo externamente
- el proyecto actual se enfoca en integracion, filtrado, tracking, validacion y analitica
- la mejora futura correcta es construir un subconjunto propio de frames del dispositivo y reentrenar o ajustar umbrales con esos datos

### Evaluacion y metricas
Metricas que el sistema ya puede exportar de forma funcional:
- conteo de jugadores por equipo
- posesion acumulada aproximada
- cantidad de arbitros confirmados
- heatmap de ocupacion por equipo
- ancho y largo del bloque por equipo
- ocupacion por tercios y carriles
- estado de confianza del balon
- estado de confianza de arbitros

Metricas de evaluacion academica que se deben reportar aparte si el profesor las exige:
- precision
- recall
- F1
- IoU
- mAP

Analisis critico honesto:
- esas metricas no deben inventarse
- para reportarlas bien se necesita ground truth local: frames reales del dispositivo con cajas anotadas para jugadores, arbitros y balon
- el camino correcto es etiquetar 30 a 50 frames del video real y correr una evaluacion offline contra el CSV o contra las detecciones

### Que funciona, que falla y por que
Funciona:
- jugadores y equipos en escenas generales
- arbitros con menos falsos positivos
- metricas colectivas cuando la proyeccion es valida

Falla o es fragil:
- balon ocluido o muy pequeno
- jugadores en borde de imagen
- escenas con iluminacion, publicidad o lineas que se parecen visualmente al balon

Por que falla:
- resolucion limitada del balon
- ambiguedad visual alta
- dependencia de calibracion y angulo de camara
- variacion de color real entre estadios, uniformes y luminancia

Que se haria para mejorar:
- dataset propio etiquetado
- modelo de balon especializado
- filtro temporal mas fuerte para posesion
- ajuste automatico de homografia con lineas del campo
- evaluacion formal con IoU/F1/mAP usando ground truth local

## 4. Archivo por archivo: corazon del sistema

### `main.cpp`
Orquesta todo el pipeline:
- lectura de argumentos
- video input/output
- deteccion
- filtrado por clase
- tracking
- clasificacion de equipos
- homografia
- validacion de arbitros
- localizacion del balon
- posesion
- tactica colectiva
- render y export

### `src/YoloOnnxDetector.cpp`
Carga el modelo ONNX y produce detecciones base.

### `src/CameraMovementEstimator.cpp`
Estima el desplazamiento global de la camara entre frames para no confundir paneo con movimiento de jugadores.

### `src/TeamColorAssigner.cpp`
Extrae color dominante de camiseta y estabiliza la asignacion de equipo por track.

### `src/ViewTransformer.cpp`
Aplica homografia para pasar de imagen a campo en metros.

### `src/RefereeValidator.cpp`
Reduce falsos positivos de arbitro con reglas de geometria, color, cancha y temporalidad.

### `src/BallLocator.cpp`
Es el modulo mas delicado. Fusiona propuestas YOLO y reglas clasicas para estimar el balon y su confianza.

### `src/PlayerBallAssigner.cpp`
Asigna posesion al jugador mas probable usando ancla de pie y reglas de ambiguedad.

### `src/TeamTacticalAnalyzer.cpp`
Calcula metricas colectivas por frame con posiciones confiables en campo.

### `src/HeatmapAccumulator.cpp`
Acumula ocupacion espacial y construye el heatmap del minimapa.

### `src/MatchVideoRenderer.cpp`
Dibuja overlay final, panel lateral y minimapa. Su logica es conservadora: no debe pintar entidades dudosas.

### `src/MetricsExporter.cpp`
Exporta a CSV las metricas del frame y los tracks confiables.

## 5. Como defender el problema del balon en la sustentacion
Frase recomendada:

> El balon es el objeto mas dificil del sistema porque ocupa pocos pixeles, se mueve rapido, se oculta detras de jugadores y comparte apariencia con lineas blancas, medias y reflejos. Por eso no lo tratamos como verdad absoluta. Implementamos un localizador conservador que combina propuestas del detector, contexto de cancha, forma, cercania a jugadores y continuidad temporal. Cuando la evidencia no alcanza, el sistema prefiere marcar el balon como no confiable antes que contaminar la posesion y las metricas tacticas.

## 6. Comparativa antes / despues
Antes:
- arbitros falsos
- balon pintado encima de jugadores o lineas
- panel con metricas poco defendibles

Despues:
- arbitros mas filtrados
- balon mas conservador
- minimapa y panel mas alineados con datos confiables
- CSV util para analisis posterior

## 7. Mensaje final para el profesor
La fortaleza del proyecto no es solo detectar personas. La fortaleza es haber construido un pipeline hibrido en C++ que integra IA y procesamiento de imagenes clasico para producir analitica espacial reproducible, con criterio de confianza y con analisis critico claro sobre sus limites.
