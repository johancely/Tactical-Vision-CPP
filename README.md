# Tactical Vision | Motor de Análisis Táctico C++

![Status](https://img.shields.io/badge/Status-Academic_Prototype-green?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-blue?style=flat-square&logo=opencv)
![C++](https://img.shields.io/badge/C++-17-00599C?style=flat-square&logo=c%2B%2B)

Este es el motor central de **Tactical Vision**, un sistema de visión artificial autocontenido desarrollado en C++ para el análisis táctico de fútbol. El sistema procesa grabaciones de video estándar y las convierte en datos espaciales (minimapa 2D) y métricas colectivas exportables.

## 🚀 Características Principales

*   **Detección Híbrida**: Inferencia YOLOv8 (ONNX) para identificación de actores combinada con validación clásica de contexto (OpenCV).
*   **Tracking por Centroides**: Seguimiento persistente de jugadores y balón con gestión de oclusiones temporales.
*   **Clasificación de Equipos**: Algoritmo KMeans sobre el histograma de color de las camisetas para diferenciar equipos automáticamente.
*   **Proyección Geométrica**: Homografía calibrada para trasladar coordenadas de cámara a una cancha de referencia de 105x68 metros.
*   **Métricas Colectivas**: Cálculo de posesión, bloque táctico (MID/LOW/HIGH), ancho/largo del equipo y exportación a CSV por frame.

## 📁 Estructura del Proyecto

```text
football_player_analysis_cpp/
├── include/           # Cabeceras (.hpp) de cada módulo táctico
├── src/               # Implementación (.cpp) de la lógica de visión
├── calibration/       # Configuración de homografía (homography.yml)
├── models/            # Modelo YOLOv8n.onnx para inferencia
├── docs/              # Sustentación técnica detallada y guías
├── bin/               # Binarios compilados y dependencias runtime (DLLs)
└── output/            # Resultados del procesamiento (video y CSV)
```

## 🛠️ Módulos Técnicos

1.  **YoloOnnxDetector**: Gestión de la red neuronal y NMS (Non-Maximum Suppression).
2.  **SimpleTracker**: Mantenimiento de identidades temporales entre frames.
3.  **TeamColorAssigner**: Segmentación de color y voto temporal para estabilidad de equipo.
4.  **BallLocator**: Lógica híbrida para localización de balón (IA + Visión clásica).
5.  **MatchVideoRenderer**: Capa de presentación visual (HUD táctico, minimapa, overlays).
6.  **MetricsExporter**: Serialización de datos tácticos a formato `data.csv`.

## 💻 Ejecución Rápida

Para ejecutar la demostración procesando el video de entrada:

```powershell
.\run_demo.ps1
```

> **Nota**: El sistema requiere un entorno Windows con el redistribuible de C++ instalado. Los resultados se guardarán en `output/output.avi` y `output/data.csv`.

## 📜 Documentación Académica

Para más detalles sobre la arquitectura y la sustentación del proyecto, consulta:
*   [Guía del Pipeline y Archivos](docs/GUIA_PIPELINE_Y_ARCHIVOS.md)
*   [Sustentación Técnica y Rúbrica](docs/SUSTENTACION_TECNICA_Y_TALLER.md)

---
*Proyecto desarrollado para la materia de Procesamiento de Imágenes.*
