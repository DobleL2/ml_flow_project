# MLflow MLOps Project - Predicción de Calidad de Vino

Este proyecto demuestra cómo utilizar **MLflow** para gestionar el ciclo de vida completo de un modelo de Machine Learning, desde el experimento hasta la producción. Implementa un modelo **ElasticNet** para predecir la calidad del vino utilizando el dataset de Wine Quality de UCI.

## 🎯 Características Principales

- ✅ **Tracking de Experimentos**: Registro automático de parámetros, métricas y artefactos
- ✅ **Modelos con Metadatos Ricos**: Firmas de modelos, ejemplos de entrada y dependencias
- ✅ **Visualizaciones**: Gráficos de residuos para análisis del modelo
- ✅ **Reproducibilidad**: Entornos virtuales automáticos y versionado de código
- ✅ **Comparación de Experimentos**: Interfaz web para comparar múltiples ejecuciones
- ✅ **Model Registry**: Registro completo de modelos con SQLite backend

## 📁 Estructura del Proyecto

```
MLFlow/
├── MLproject              # Configuración del proyecto MLflow
├── python_env.yaml        # Definición del entorno Python
├── requirements.txt       # Dependencias del proyecto
├── train.py              # Script principal de entrenamiento
├── run_experiments.py    # Script para ejecutar múltiples experimentos
├── README.md             # Este archivo
├── TUTORIAL.md           # Tutorial detallado paso a paso
├── mlflow.db             # Base de datos SQLite (backend store)
└── mlruns/               # Directorio de artefactos (artifact store)
```

## 🚀 Inicio Rápido

### Prerrequisitos

- Python 3.9 o superior
- pip (gestor de paquetes de Python)
- Conexión a internet (para descargar el dataset)

### Instalación

1. **Clonar o descargar el proyecto**:
   ```bash
   cd MLFlow
   ```

2. **Instalar MLflow**:
   ```bash
   pip install mlflow
   ```

3. **Verificar la instalación**:
   ```bash
   mlflow --version
   ```

### Ejecución Básica

Ejecuta el proyecto con los parámetros por defecto:

```bash
mlflow run .
```

MLflow creará automáticamente un entorno virtual basado en `python_env.yaml` y ejecutará el entrenamiento.

### Ejecución con Parámetros Personalizados

Puedes especificar los hiperparámetros `alpha` y `l1_ratio`:

```bash
mlflow run . -P alpha=0.42 -P l1_ratio=0.1
```

### Ejecutar Múltiples Experimentos

Para generar múltiples ejecuciones y comparar resultados:

```bash
python run_experiments.py
```

Este script ejecutará una búsqueda en cuadrícula sobre diferentes combinaciones de `alpha` y `l1_ratio`.

## 📊 Visualizar Resultados

Inicia la interfaz web de MLflow para ver y comparar tus experimentos:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Luego abre tu navegador en `http://localhost:5000` (o el puerto que MLflow indique).

**Nota**: Es importante especificar el backend store (`sqlite:///mlflow.db`) para que la UI acceda correctamente a los datos almacenados en SQLite.

En la interfaz podrás:
- Ver todas las ejecuciones de experimentos
- Comparar métricas entre diferentes ejecuciones
- Visualizar parámetros y artefactos
- Descargar modelos entrenados

## 📚 Documentación Adicional

Para una guía detallada paso a paso, consulta el [TUTORIAL.md](TUTORIAL.md) que incluye:
- Configuración detallada del entorno
- Explicación de cada componente del proyecto
- Guía de uso de MLflow Tracking, Projects y Models
- Mejores prácticas de MLOps

## 🔧 Componentes del Proyecto

### `MLproject`
Define la estructura del proyecto MLflow, incluyendo el entorno y los puntos de entrada.

### `train.py`
Script de entrenamiento que:
- Descarga y procesa el dataset de Wine Quality
- Entrena un modelo ElasticNet
- Registra parámetros, métricas y artefactos en MLflow
- Genera visualizaciones (gráfico de residuos)
- Guarda el modelo con firma y ejemplo de entrada

### `run_experiments.py`
Script auxiliar que ejecuta múltiples experimentos con diferentes combinaciones de hiperparámetros para facilitar la comparación.

## 📈 Métricas Registradas

El proyecto registra las siguientes métricas:
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **R²** (Coeficiente de determinación)

## 🎓 Aprendizajes

Este proyecto demuestra:
1. **MLflow Tracking**: Cómo registrar y organizar experimentos
2. **MLflow Projects**: Cómo empaquetar código de manera reproducible
3. **MLflow Models**: Cómo gestionar modelos con metadatos completos
4. **MLOps Best Practices**: Firmas de modelos, ejemplos de entrada y artefactos

## 📝 Notas

- Los datos se descargan automáticamente desde el repositorio UCI Machine Learning
- **Backend Store**: SQLite (`mlflow.db`) - Almacena metadatos (parámetros, métricas, tags)
- **Artifact Store**: Sistema de archivos local (`mlruns/`) - Almacena modelos y artefactos
- El proyecto usa SQLite para habilitar Model Registry y mejor rendimiento

## 🤝 Contribuciones

Este es un proyecto educativo. Siéntete libre de experimentar y modificarlo según tus necesidades.

## 📄 Licencia

Este proyecto es de código abierto y está disponible para uso educativo.
