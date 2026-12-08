# Regresión lineal vectorizada con WebGPU

Regresión lineal por descenso de gradiente de lote completo, implementada con compute
shaders WGSL y comparada contra TensorFlow.js (WebGPU y WebGL) y PyTorch (CPU y CUDA).

Proyecto final de la Maestría en Inteligencia Artificial del Instituto Tecnológico de
Gustavo A. Madero (ITGAM, TecNM). Autores: Achtli Paola Rocha Ríos y Jorge Ivan
Rivalcoba Rivas.

📄 **Artículo (formato Springer LNCS):**
[PDF en español](paper/es/articulo_lncs_es.pdf) ·
[PDF en inglés](paper/en/article_lncs_en.pdf) ·
[fuente Typst en español](paper/es/articulo_lncs_es.typ) ·
[fuente Typst en inglés](paper/en/article_lncs_en.typ). Detalles en [Artículo](#artículo).

## Inicio rápido (interfaz web)

Necesitas Python 3, Chrome o Edge actualizado y una GPU. No hay que instalar paquetes.

```bash
git clone https://github.com/PaolaRocha/webgpu-linear-regression.git
cd webgpu-linear-regression
python scripts/servidor.py        # Windows: py scripts\servidor.py   Linux/macOS: python3
```

Abre <http://localhost:8000/web/>. Después:

- **Datos reales:** elige `datasets/california_train.csv` y `datasets/california_test.csv`
  (o los de `appliances`) y pulsa **Ejecutar con CSV**.
- **Barrido sintético:** pulsa **Ejecutar barrido**.
- Marca también TensorFlow.js para comparar (se descarga de internet la primera vez).
- **Descargar resultados JSON** guarda tiempos, métricas y datos del equipo.

### Si no detecta la GPU

- No abras `index.html` con doble clic: usa `http://localhost:8000/web/`.
- Activa la aceleración por hardware del navegador y revisa `chrome://gpu`.
- Windows con dos GPU: Configuración > Sistema > Pantalla > Gráficos, y pon el navegador
  en alto rendimiento.
- Linux: WebGPU suele venir desactivado. Cierra Chrome y ábrelo así:

  ```bash
  google-chrome --enable-unsafe-webgpu --ignore-gpu-blocklist \
    --enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan --use-angle=vulkan
  ```

  Son banderas experimentales: úsalas solo para estas pruebas.

## Sin navegador

Usa los mismos shaders con [wgpu-py](https://github.com/pygfx/wgpu-py). Necesita
Python 3.11 o superior y el driver Vulkan, DirectX 12 o Metal.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m regresion                # california
python -m regresion appliances
```

### Correr los CSV

```bash
python -m regresion california --epocas 500 --lr 0.01 --reps 10
python -m regresion appliances --verificar --json resultados/appliances.json
python -m regresion --train ruta/train.csv --test ruta/test.csv
python -m regresion --listar-adaptadores
python -m regresion california --adaptador nvidia
```

Formato: solo números separados por comas, **sin encabezado ni índice**; la última columna
es `y`. Las columnas deben estar estandarizadas con la media y desviación del conjunto de
entrenamiento. Los datos reales se regeneran pegando `scripts/colab_exportar_datos.py`
en Google Colab.

## Experimento completo

1. **Navegador** (WGSL y TensorFlow.js): en la interfaz marca las tres implementaciones,
   ejecuta el barrido y los dos datasets, y guarda cada JSON en `resultados/`.
2. **PyTorch**, en la misma máquina y con las mismas épocas y learning rate:

   ```bash
   pip install -r requirements-torch.txt     # varios GB
   python -m regresion.benchmark
   ```

   En Windows, el PyTorch de PyPI es solo para CPU; para CUDA instálalo con el comando de
   <https://pytorch.org/get-started/locally/>.
3. **Tablas y gráficas:**

   ```bash
   python -m regresion.graficas resultados/*.json     # PowerShell: (Get-ChildItem resultados\*.json)
   ```

En `resultados/graficas/` quedan:

| Archivo | Contenido |
|---|---|
| `resumen.csv` | Tiempos, MSE y R² por implementación y tamaño |
| `speedup.csv` | S = T_ref / T_webgpu, por época y con transferencia |
| `punto_quiebre.csv` | Menor N desde el que WGSL gana incluyendo transferencia (vacío: no gana en el mayor N probado) |
| `tiempo_D*.png` | ms por época según N |
| `convergencia_*.png` | MSE de prueba por época |

Opciones de PyTorch: `--n 1000,10000 --d 2,10 --epocas 300 --lr 0.03 --reps 5`.
Con `--impl wgpu-python` se mide también la CLI, que es un extra y no sustituye al navegador.

## Docker

Necesita Docker con Compose. Para usar una GPU NVIDIA, además el driver y el
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
docker compose up --build web                          # http://localhost:8000/web/

docker compose build cli
docker compose run --rm cli california                 # shaders WGSL en NVIDIA
docker compose run --rm cli appliances --verificar

docker compose build baseline                          # PyTorch, varios GB
docker compose run --rm baseline

docker compose run --rm --build graficas
```

CSV propios: `docker compose run --rm -v "$PWD/mis_datos:/datos:ro" cli --train /datos/train.csv --test /datos/test.csv`.

Si tu usuario de Linux no es el 1000, antepón `env UID=$(id -u) GID=$(id -g)`.

## Método

- Actualización: `θ := θ − (α/m) Xᵀ(Xθ − y)`, con el sesgo como parámetro aparte, pesos
  iniciales en cero y fp32 en la GPU. Es la misma en las tres bibliotecas.
- Tres pasadas por época: residuos (`residual.wgsl`), sumas parciales de `Xᵀr` con
  reducción en memoria `workgroup` (`gradient.wgsl`) y actualización (`update.wgsl`).
  El costo es O(N·D).
- Tamaño de workgroup configurable (64, 128, 256) para comparar.
- Una corrida de calentamiento y varias medidas. Se registran compilación, carga,
  entrenamiento, lectura, MAE, MSE, RMSE y R².
- Datos sintéticos deterministas, iguales en JavaScript y Python. Prueba: hasta 10 000
  filas adicionales.

### Al interpretar los tiempos

- El tiempo de entrenamiento va desde el envío a la GPU hasta que termina (incluye
  codificar los comandos). La carga y la lectura se miden aparte.
- El navegador puede cachear shaders: `coldCompileMs` es la primera compilación.
- TensorFlow.js compila al primer uso (sin `compileMs`; ver `warmupMs`), su carga incluye
  una suma para forzar la transferencia y sincroniza cada 25 épocas.
- La resolución del reloj del navegador está limitada; usa suficientes épocas.
- Con la pestaña en segundo plano los tiempos se alteran.

## Artículo

La carpeta `paper/` contiene el artículo que documenta el método y los resultados, en formato
Springer LNCS y escrito en [Typst](https://typst.app):

| Versión | Fuente | PDF |
|---|---|---|
| Español (resumen en inglés) | `paper/es/articulo_lncs_es.typ` | `paper/es/articulo_lncs_es.pdf` |
| Inglés | `paper/en/article_lncs_en.typ` | `paper/en/article_lncs_en.pdf` |

Para compilarlo, sube el `.typ` y su carpeta `figures/` a typst.app, o con la CLI de Typst:

```bash
typst compile paper/es/articulo_lncs_es.typ
typst compile paper/en/article_lncs_en.typ
```

Todas las cifras del artículo salen de los JSON de `resultados/` y de las tablas de
`resultados/graficas/` (`python -m regresion.graficas resultados/*.json`).

### Resultados principales

Medidos en una laptop con Intel Core i5-13420H, GPU integrada Intel (Xe-LP) y 32 GB de RAM,
con 300 épocas, learning rate 0.03 y workgroup de 256. Tiempo por época en ms:

| N = 10⁶ | WGSL (propuesta) | TF.js WebGPU | TF.js WebGL | PyTorch CPU |
|---|---|---|---|---|
| D = 10 | 7.30 | 24.91 | 27.37 | 3.49 |
| D = 100 | 107.8 | 155.4 | falló (contexto perdido) | 24.09 |

- La implementación WGSL fue más rápida que TensorFlow.js WebGPU en 15 de 16 configuraciones
  sintéticas (hasta 19.4×) y que TensorFlow.js WebGL en todas las que este completó (hasta 31×).
- PyTorch en CPU (8 hilos) fue más rápido para D ≥ 10; WGSL solo lo supera con D = 2 y
  N grande (1.73× con N = 10⁶). La causa principal es el patrón de acceso a memoria del shader
  (≈7 GB/s efectivos frente a ≈33 GB/s del CPU sobre la misma RAM).
- El MSE de prueba es idéntico en las cuatro implementaciones (diferencia relativa máxima 3.6·10⁻⁸).

### Cómo citar

> Rocha Ríos, A.P., Rivalcoba Rivas, J.I.: Regresión lineal vectorizada en WebGPU:
> implementación en WGSL y evaluación de rendimiento frente a TensorFlow.js y PyTorch.
> ITGAM, TecNM (2026). https://github.com/PaolaRocha/webgpu-linear-regression

## Estructura

```
web/         interfaz y benchmark en el navegador
shaders/     shaders WGSL compartidos
regresion/   CLI, baseline PyTorch y gráficas
datasets/    CSV de entrenamiento y prueba
scripts/     servidor local y exportación desde Colab
tests/       python -m unittest discover tests   (necesita GPU)
resultados/  JSON de las corridas y tablas/gráficas (resultados/graficas/)
paper/       artículo LNCS en español (es/) e inglés (en/), fuentes Typst y PDF
```
