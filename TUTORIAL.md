# Tutorial Completo: MLflow MLOps - Del Experimento a la Producción

Este tutorial te guiará paso a paso a través de todo el proyecto, desde la configuración inicial hasta el uso avanzado de MLflow para gestionar experimentos de Machine Learning.

## 📋 Tabla de Contenidos

1. [Introducción a MLflow](#1-introducción-a-mlflow)
2. [Configuración del Entorno](#2-configuración-del-entorno)
3. [Anatomía del Proyecto](#3-anatomía-del-proyecto)
4. [Ejecución del Proyecto](#4-ejecución-del-proyecto)
5. [Explorando la Interfaz de MLflow](#5-explorando-la-interfaz-de-mlflow)
6. [Entendiendo el Código](#6-entendiendo-el-código)
7. [Mejores Prácticas Implementadas](#7-mejores-prácticas-implementadas)
8. [Siguientes Pasos](#8-siguientes-pasos)

---

## 1. Introducción a MLflow

### ¿Qué es MLflow?

**MLflow** es una plataforma de código abierto desarrollada por Databricks para gestionar el ciclo de vida completo de Machine Learning. Resuelve problemas comunes en proyectos de ML:

- **Reproducibilidad**: Asegura que los experimentos puedan replicarse
- **Organización**: Mantiene un registro de todos los experimentos
- **Comparación**: Facilita la comparación de diferentes modelos y configuraciones
- **Despliegue**: Simplifica el proceso de llevar modelos a producción

### Componentes de MLflow

Este proyecto utiliza tres componentes principales:

1. **MLflow Tracking**: Sistema de registro de experimentos
   - Parámetros (inputs del modelo)
   - Métricas (resultados del modelo)
   - Artefactos (modelos, gráficos, archivos)

2. **MLflow Projects**: Formato estándar para empaquetar código ML
   - Define entornos de ejecución
   - Especifica puntos de entrada
   - Facilita la reproducibilidad

3. **MLflow Models**: Formato estándar para empaquetar modelos
   - Incluye código y dependencias
   - Firmas de modelos (schemas de entrada/salida)
   - Ejemplos de uso

---

## 2. Configuración del Entorno

### Paso 1: Verificar Python

Primero, asegúrate de tener Python 3.9 o superior instalado:

```bash
python --version
# o
python3 --version
```

Si no tienes Python instalado, descárgalo desde [python.org](https://www.python.org/downloads/).

### Paso 2: Instalar MLflow

Instala MLflow usando pip:

```bash
pip install mlflow
```

O si prefieres usar un entorno virtual (recomendado):

```bash
# Crear entorno virtual
python -m venv mlflow_env

# Activar entorno virtual
# En macOS/Linux:
source mlflow_env/bin/activate
# En Windows:
mlflow_env\Scripts\activate

# Instalar MLflow
pip install mlflow
```

### Paso 3: Verificar la Instalación

Verifica que MLflow esté correctamente instalado:

```bash
mlflow --version
```

Deberías ver algo como: `mlflow, version 2.x.x`

### Paso 4: Navegar al Proyecto

Asegúrate de estar en el directorio del proyecto:

```bash
cd /Users/luis/Desktop/ANYONE/MLFlow
```

### Paso 5: Verificar Archivos del Proyecto

Verifica que todos los archivos necesarios estén presentes:

```bash
ls -la
```

Deberías ver:
- `MLproject`
- `python_env.yaml`
- `requirements.txt`
- `train.py`
- `run_experiments.py`

---

## 3. Anatomía del Proyecto

### 3.1 El Archivo `MLproject`

El archivo `MLproject` es el "contrato" del proyecto. Define cómo MLflow debe ejecutar tu código.

```yaml
name: mlflow-example

python_env: python_env.yaml

entry_points:
  main:
    parameters:
      alpha: {type: float, default: 0.5}
      l1_ratio: {type: float, default: 0.5}
    command: "python train.py {alpha} {l1_ratio}"
```

**Explicación**:
- `name`: Nombre del proyecto
- `python_env`: Archivo que define el entorno Python (versión y dependencias)
- `entry_points`: Puntos de entrada del proyecto
  - `main`: Nombre del punto de entrada
  - `parameters`: Parámetros que acepta el proyecto
  - `command`: Comando a ejecutar

### 3.2 El Archivo `python_env.yaml`

Define el entorno Python y las dependencias:

```yaml
python: "3.9"
build_dependencies:
  - pip
  - setuptools
  - wheel
dependencies:
  - -r requirements.txt
```

**Explicación**:
- `python`: Versión de Python requerida
- `build_dependencies`: Herramientas necesarias para construir el entorno
- `dependencies`: Lista de dependencias (referencia a `requirements.txt`)

### 3.3 El Archivo `requirements.txt`

Lista todas las librerías Python necesarias:

```
mlflow>=2.3.0
scikit-learn==1.2.2
pandas==1.5.3
numpy<2
matplotlib
```

**Explicación**:
- Versiones específicas aseguran reproducibilidad
- `numpy<2` evita problemas de compatibilidad

### 3.4 El Script `train.py`

Este es el corazón del proyecto. Analicemos sus componentes principales:

#### Importaciones

```python
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
```

- `mlflow`: Librería principal
- `mlflow.sklearn`: Integración con scikit-learn
- `infer_signature`: Para crear firmas de modelos automáticamente

#### Configuración del Backend Store (SQLite)

```python
# Configure MLflow to use SQLite as backend store
mlflow.set_tracking_uri("sqlite:///mlflow.db")
```

**¿Por qué SQLite?**
- ✅ **Model Registry**: SQLite permite usar el Model Registry completo
- ✅ **Mejor rendimiento**: Más eficiente que File Store para múltiples experimentos
- ✅ **Portabilidad**: Un solo archivo `mlflow.db` contiene todos los metadatos
- ✅ **Sin servidor**: No requiere configuración adicional

**Almacenamiento**:
- **Backend Store**: `mlflow.db` (SQLite) - Parámetros, métricas, tags, metadatos
- **Artifact Store**: `mlruns/` (sistema de archivos) - Modelos, gráficos, archivos

#### Configuración del Experimento

```python
mlflow.set_experiment("WineQuality_ElasticNet")
```

Esto organiza todas las ejecuciones bajo un mismo experimento.

#### Inicio de una Ejecución (Run)

```python
with mlflow.start_run():
    # Código de entrenamiento
```

Cada vez que ejecutas el script, se crea un nuevo "run" dentro del experimento.

#### Registro de Parámetros

```python
mlflow.log_param("alpha", alpha)
mlflow.log_param("l1_ratio", l1_ratio)
```

Los parámetros son los inputs de tu modelo (hiperparámetros en este caso).

#### Registro de Métricas

```python
mlflow.log_metric("rmse", rmse)
mlflow.log_metric("r2", r2)
mlflow.log_metric("mae", mae)
```

Las métricas son los resultados del modelo. MLflow puede graficarlas automáticamente.

#### Registro de Artefactos

```python
mlflow.log_artifact("residuals_plot.png")
```

Los artefactos son archivos adicionales (gráficos, modelos, datos, etc.).

#### Guardado del Modelo con Metadatos y Model Registry

```python
signature = infer_signature(train_x, lr.predict(train_x))
input_example = train_x.head(1)

mlflow.sklearn.log_model(
    lr, 
    "model", 
    registered_model_name="ElasticnetWineModel",
    signature=signature,
    input_example=input_example
)
```

**¿Por qué es importante?**
- **Firma (Signature)**: Define qué columnas espera el modelo y qué devuelve
- **Ejemplo de entrada**: Muestra cómo usar el modelo
- **Dependencias**: MLflow guarda automáticamente las versiones de las librerías
- **Model Registry**: Con SQLite, el modelo se registra automáticamente en el Model Registry, permitiendo gestionar versiones y etapas (Staging, Production, etc.)

### 3.5 El Script `run_experiments.py`

Este script facilita la ejecución de múltiples experimentos:

```python
alphas = [0.2, 0.5, 0.8]
l1_ratios = [0.2, 0.5, 0.8]

for alpha in alphas:
    for l1 in l1_ratios:
        os.system(f"python train.py {alpha} {l1}")
```

Ejecuta una búsqueda en cuadrícula (grid search) sobre los hiperparámetros.

---

## 4. Ejecución del Proyecto

### 4.1 Primera Ejecución (Básica)

Ejecuta el proyecto con los parámetros por defecto:

```bash
mlflow run .
```

**¿Qué hace este comando?**
1. Lee el archivo `MLproject`
2. Crea un entorno virtual basado en `python_env.yaml`
3. Instala las dependencias de `requirements.txt`
4. Ejecuta `python train.py 0.5 0.5` (valores por defecto)
5. Guarda los resultados en `mlruns/`

**Salida esperada**:
```
2024-XX-XX XX:XX:XX INFO mlflow.projects: === Created directory /tmp/tmpXXXXXX for downloading remote URIs passed to arguments of type 'path' ===
2024-XX-XX XX:XX:XX INFO mlflow.projects: === Running command 'python train.py 0.5 0.5' in /path/to/project ===
Elasticnet model (alpha=0.500000, l1_ratio=0.500000):
  RMSE: X.XXXX
  MAE: X.XXXX
  R2: X.XXXX
```

### 4.2 Ejecución con Parámetros Personalizados

Prueba diferentes hiperparámetros:

```bash
mlflow run . -P alpha=0.1 -P l1_ratio=0.1
```

**Explicación**:
- `-P`: Flag para pasar parámetros
- `alpha=0.1`: Valor del parámetro alpha
- `l1_ratio=0.1`: Valor del parámetro l1_ratio

### 4.3 Ejecutar Múltiples Experimentos

Para generar varios experimentos rápidamente:

```bash
python run_experiments.py
```

Esto creará 9 ejecuciones (3 valores de alpha × 3 valores de l1_ratio).

**Nota**: Si usas `mlflow run .` dentro del script, cada ejecución creará su propio entorno virtual. Para mayor eficiencia, puedes modificar `run_experiments.py` para activar el entorno una vez.

### 4.4 Ejecución Directa (Sin MLflow Projects)

También puedes ejecutar el script directamente:

```bash
python train.py 0.5 0.5
```

Esto funciona, pero perderás algunas ventajas de MLflow Projects (gestión automática de entornos).

---

## 5. Explorando la Interfaz de MLflow

### 5.1 Iniciar la Interfaz Web

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Por defecto, la interfaz estará disponible en `http://localhost:5000`.

**Opciones útiles**:
```bash
# Especificar puerto
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

# Si no especificas el backend, MLflow usará el por defecto (file://./mlruns)
# Por eso es importante especificar sqlite:///mlflow.db
```

### 5.2 Navegando la Interfaz

#### Vista de Experimentos

Al abrir la interfaz, verás:
- **Lista de experimentos**: En el panel izquierdo
- **Tabla de ejecuciones**: En el panel principal
  - Columnas: Fecha, Nombre, Estado, Duración, Métricas principales
  - Filas: Cada ejecución (run)

#### Vista de Detalles de una Ejecución

Haz clic en una ejecución para ver:
- **Overview**: Información general
  - Parámetros usados
  - Métricas registradas
  - Tags (etiquetas)
- **Artifacts**: Archivos guardados
  - Modelo entrenado
  - Gráficos (residuals_plot.png)
- **Schema**: Firma del modelo (si está disponible)

#### Comparar Ejecuciones

1. Selecciona múltiples ejecuciones (checkboxes)
2. Haz clic en "Compare"
3. Verás:
   - Comparación de parámetros
   - Gráficos de métricas
   - Tabla comparativa

#### Visualizar Métricas

En la vista de comparación, puedes:
- Ver gráficos de cómo cambian las métricas con los parámetros
- Identificar la mejor combinación de hiperparámetros
- Exportar datos para análisis adicional

### 5.3 Descargar Modelos

Desde la vista de artefactos:
1. Navega a `model/`
2. Haz clic en "Download"
3. Obtendrás un directorio con el modelo y sus metadatos

---

## 6. Entendiendo el Código

### 6.1 Flujo del Script `train.py`

```
1. Descargar datos
   ↓
2. Dividir en train/test
   ↓
3. Configurar experimento MLflow
   ↓
4. Iniciar run
   ↓
5. Entrenar modelo ElasticNet
   ↓
6. Evaluar modelo (calcular métricas)
   ↓
7. Registrar parámetros, métricas, artefactos
   ↓
8. Guardar modelo con firma y ejemplo
   ↓
9. Finalizar run
```

### 6.2 El Modelo ElasticNet

**ElasticNet** es un modelo de regresión que combina:
- **Ridge Regression** (regularización L2)
- **Lasso Regression** (regularización L1)

**Parámetros**:
- `alpha`: Controla la fuerza de la regularización
- `l1_ratio`: Balance entre L1 y L2 (0 = solo Ridge, 1 = solo Lasso)

### 6.3 El Dataset

El proyecto usa el **Wine Quality Dataset** de UCI:
- **Fuente**: `http://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv`
- **Características**: 11 atributos químicos del vino
- **Target**: Calidad del vino (3-9)

### 6.4 Métricas Utilizadas

- **RMSE** (Root Mean Squared Error): Error cuadrático medio en la escala original
- **MAE** (Mean Absolute Error): Error absoluto medio
- **R²** (Coeficiente de determinación): Proporción de varianza explicada (0-1, mayor es mejor)

### 6.5 Visualización de Residuos

El gráfico de residuos ayuda a diagnosticar el modelo:
- **Residuos vs Valores Reales**: Muestra si hay patrones en los errores
- **Línea horizontal en 0**: Referencia para errores perfectos
- **Patrones aleatorios**: Indican buen ajuste del modelo

---

## 7. Mejores Prácticas Implementadas

### 7.1 Reproducibilidad

✅ **Semillas aleatorias**:
```python
np.random.seed(40)
```

✅ **Versiones específicas de librerías** en `requirements.txt`

✅ **Entornos aislados** mediante `python_env.yaml`

### 7.2 Metadatos Ricos del Modelo

✅ **Firmas de modelos**: Evitan errores al desplegar
```python
signature = infer_signature(train_x, lr.predict(train_x))
```

✅ **Ejemplos de entrada**: Documentan cómo usar el modelo
```python
input_example = train_x.head(1)
```

✅ **Dependencias automáticas**: MLflow guarda las versiones usadas

### 7.3 Tracking Completo

✅ **Parámetros**: Todos los hiperparámetros registrados

✅ **Métricas**: Múltiples métricas para evaluación completa

✅ **Artefactos**: Modelos y visualizaciones guardados

### 7.4 Organización

✅ **Experimentos nombrados**: Facilita la organización
```python
mlflow.set_experiment("WineQuality_ElasticNet")
```

✅ **Tags automáticos**: MLflow agrega información de git, usuario, etc.

---

## 8. Siguientes Pasos

### 8.1 Experimentación Avanzada

1. **Modificar hiperparámetros**: Prueba más valores
2. **Agregar más métricas**: Implementa métricas personalizadas
3. **Nuevos modelos**: Prueba otros algoritmos (Random Forest, XGBoost)
4. **Feature engineering**: Agrega nuevas características

### 8.2 Configuración de Backend Store

Este proyecto ya está configurado para usar **SQLite** como backend store:

```python
# En train.py
mlflow.set_tracking_uri("sqlite:///mlflow.db")
```

**Ventajas de SQLite**:
- ✅ Soporte completo para Model Registry
- ✅ Mejor rendimiento que File Store
- ✅ Base de datos única y portable (`mlflow.db`)
- ✅ No requiere servidor adicional

**Estructura de almacenamiento**:
- **Backend Store (SQLite)**: `mlflow.db` - Almacena metadatos (parámetros, métricas, tags)
- **Artifact Store (File System)**: `mlruns/` - Almacena modelos y artefactos

**Para proyectos más grandes**, puedes migrar a PostgreSQL:

```python
mlflow.set_tracking_uri("postgresql://user:pass@host:port/db")
```

Con SQLite (o PostgreSQL), puedes usar Model Registry para gestionar versiones de modelos.

### 8.3 Desplegar Modelos

MLflow facilita el despliegue:

```bash
# Servir modelo localmente
mlflow models serve -m runs:/<run_id>/model

# O construir imagen Docker
mlflow models build-docker -m runs:/<run_id>/model -n wine-model
```

### 8.4 Integración con CI/CD

Puedes integrar MLflow en pipelines de CI/CD:
- Ejecutar experimentos automáticamente
- Validar modelos antes de producción
- Desplegar automáticamente modelos aprobados

### 8.5 Recursos Adicionales

- **Documentación oficial**: [mlflow.org](https://mlflow.org/docs/latest/index.html)
- **Ejemplos**: [MLflow Examples](https://github.com/mlflow/mlflow-example)
- **Comunidad**: [MLflow Discourse](https://discuss.databricks.com/s/tag/mlflow)

---

## 🎓 Resumen

En este tutorial has aprendido:

1. ✅ Cómo configurar MLflow en tu entorno
2. ✅ La estructura de un proyecto MLflow
3. ✅ Cómo ejecutar experimentos y comparar resultados
4. ✅ Cómo usar la interfaz web de MLflow
5. ✅ Mejores prácticas de MLOps

**¡Ahora estás listo para aplicar MLflow en tus propios proyectos de Machine Learning!**

---

## ❓ Preguntas Frecuentes

### ¿Dónde se guardan los datos?

Los datos se descargan automáticamente desde UCI cuando ejecutas el script. No se guardan localmente.

### ¿Puedo usar otro dataset?

Sí, modifica la URL en `train.py` y ajusta el procesamiento según tu dataset.

### ¿Cómo cambio el nombre del experimento?

Modifica esta línea en `train.py`:
```python
mlflow.set_experiment("TuNombreDeExperimento")
```

### ¿Puedo usar conda en lugar de venv?

Sí, crea un archivo `conda.yaml` y referencia en `MLproject`:
```yaml
conda_env: conda.yaml
```

### ¿Cómo elimino ejecuciones antiguas?

Simplemente elimina el directorio correspondiente en `mlruns/` o usa la API de MLflow para gestionar runs.

---

**¡Feliz experimentación con MLflow! 🚀**
