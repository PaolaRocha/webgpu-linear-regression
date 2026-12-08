// ============================================================================
// Artículo en formato Springer LNCS (Typst) — versión en español
// Regresión lineal vectorizada en WebGPU frente a TensorFlow.js y PyTorch
//
// Cómo compilar: sube este archivo y la carpeta figures/ a https://typst.app
// (o ejecuta `typst compile articulo_lncs_es.typ`) y descarga el PDF.
// El resumen (Abstract) y las palabras clave se conservan en inglés.
// ============================================================================

// ---------- Formato tipo LNCS ----------
// Bloque de texto LNCS: 122 mm x 193 mm, texto de 10 pt, Computer Modern.
#set page(
  paper: "a4",
  margin: (left: 44mm, right: 44mm, top: 52mm, bottom: 52mm),
  numbering: "1",
  number-align: center,
)
#set text(font: "New Computer Modern", size: 10pt, lang: "es")
#set par(justify: true, first-line-indent: 1.5em, leading: 0.55em, spacing: 0.55em)
#set heading(numbering: "1.1")
#show heading: set block(above: 1.3em, below: 0.8em)
#show heading: set text(hyphenate: false)
#show heading.where(level: 1): set text(size: 12pt, weight: "bold")
#show heading.where(level: 2): set text(size: 10pt, weight: "bold")
#set math.equation(numbering: "(1)")
#show figure.caption: set text(size: 9pt)
#show figure.where(kind: table): set figure.caption(position: top)
#show raw.where(block: true): set text(size: 7.5pt)
#show raw.where(block: true): block.with(fill: luma(246), inset: 6pt, radius: 2pt, width: 100%)
#set table(stroke: none, inset: (x: 4pt, y: 2.5pt))
#show table: set text(size: 8.5pt)
#set list(indent: 1em)
#set enum(indent: 1em)

#let hl = table.hline(stroke: 0.6pt)
#let hlt = table.hline(stroke: 0.3pt)

// ---------- Título, autores y resumen ----------
#align(center)[
  #text(size: 14pt, weight: "bold")[Regresión lineal vectorizada en WebGPU: \ implementación en WGSL y evaluación \ de rendimiento frente a TensorFlow.js y PyTorch]
  #v(1em)
  Achtli Paola Rocha Ríos y Jorge Ivan Rivalcoba Rivas
  #v(0.6em)
  #text(size: 9pt)[
    Tecnológico Nacional de México, Instituto Tecnológico de Gustavo A. Madero (ITGAM), \
    Maestría en Inteligencia Artificial, Ciudad de México, México \
    `M261131073@gamadero.tecnm.mx`, `jorge.rr@gamadero.tecnm.mx` \
    Código: #link("https://github.com/PaolaRocha/webgpu-linear-regression")[`github.com/PaolaRocha/webgpu-linear-regression`]
  ]
]

#v(1em)
#pad(x: 2em)[
  #set text(size: 9pt, lang: "en")
  #set par(first-line-indent: 0pt)
  *Abstract.* _Context:_ WebGPU is the new browser standard for general-purpose GPU computing. _Objective:_ we design a vectorized linear regression trained by full-batch gradient descent, written directly in WGSL without any machine learning library, and compare it under controlled conditions with TensorFlow.js (WebGPU and WebGL backends) and with PyTorch on the CPU of the same machine. _Method:_ each epoch is decomposed into three compute passes (residuals, a parallel reduction of $bold(X)^T bold(r)$ in workgroup memory, and the parameter update), all encoded in a single pass with no intermediate readbacks to the CPU. We measure compilation, CPU–GPU transfer, time per epoch, MSE and $R^2$ on synthetic data ($N$ up to $10^6$, $D$ up to 100) and on two real datasets. _Results:_ on an integrated Intel GPU, the WGSL implementation was faster than TensorFlow.js WebGPU in 15 of 16 synthetic configurations (speedups from $0.94 times$ to $19.4 times$; $1.44 times$ at $N = 10^6$, $D = 100$) and $1.9$–$31 times$ faster than WebGL, with test MSE identical to within a relative difference of $3.6 times 10^(-8)$; WebGL lost the GPU context at $N = 10^6$, $D = 50$. PyTorch on the 8-thread CPU, however, was faster for $D gt.eq 10$ (up to $7.4 times$), and the proposal beat it only for $D = 2$ (up to $1.7 times$). _Conclusion:_ a specialized WGSL pipeline outperforms a general-purpose web library on the same GPU, but on an integrated GPU its memory access pattern keeps it behind an optimized CPU library for wide matrices.

  *Keywords:* WebGPU #sym.dot WGSL #sym.dot Linear regression #sym.dot Gradient descent #sym.dot Parallel reduction #sym.dot In-browser machine learning
]

// ============================================================================
= Introducción
// ============================================================================

El aprendizaje automático se ejecuta cada vez más cerca del usuario. El cómputo en el borde (_edge computing_) propone procesar los datos en el dispositivo que los genera para reducir la latencia, el tráfico de red y la exposición de información privada [8]. El navegador web es un caso extremo de este paradigma: cualquier persona puede ejecutar un modelo con solo abrir una URL, sin instalar software, y el mismo código corre en GPU de distintos fabricantes. Sistemas recientes como WebLLM ya ejecutan modelos de lenguaje completos dentro del navegador sobre la GPU local [7].

Durante casi una década la única forma de acceder a la GPU desde el navegador fue WebGL [22], una interfaz diseñada para gráficos. Las bibliotecas de aprendizaje automático para la web, como TensorFlow.js [3], la aprovecharon codificando tensores como texturas y operaciones como _fragment shaders_. Este enfoque funciona, pero tiene costos estructurales: no hay memoria compartida entre hilos, no existen _compute shaders_, los datos deben empaquetarse en texturas y cada operación se expresa como el dibujo de un polígono. Un estudio empírico de 2019 encontró que la inferencia en el navegador seguía lejos del rendimiento nativo [6].

WebGPU [1] cambia este escenario. Es una interfaz del W3C que expone el modelo de la GPU moderna (el de Vulkan, Metal y Direct3D 12), con _compute shaders_ escritos en WGSL [2], _storage buffers_ de lectura y escritura, memoria compartida por grupo de trabajo (`var<workgroup>`) y barreras de sincronización. Con estas primitivas es posible escribir en el navegador los mismos patrones de programación paralela que se usan en CUDA [10], como la reducción en árbol [11].

*Planteamiento del problema.* Las bibliotecas de alto nivel ocultan cómo se programa la GPU y añaden capas (grafos de operaciones, gestión automática de memoria, sincronizaciones) cuyo costo no es evidente. No es obvio si un _pipeline_ escrito a mano en WGSL, especializado en un algoritmo, puede superar a una biblioteca madura, ni a partir de qué tamaño de problema la aceleración en GPU compensa el costo de copiar los datos desde la CPU. La regresión lineal es un caso de estudio adecuado: su gradiente se reduce a dos productos matriz–vector, cuesta $O(N D)$ por época y su solución es fácil de verificar, de modo que las diferencias de tiempo se pueden atribuir a la implementación y no al modelo.

*Contribuciones.* Este trabajo aporta:
+ Una implementación de regresión lineal con descenso de gradiente de lote completo en tres _compute shaders_ WGSL, con gestión explícita de _storage_ y _uniform buffers_, una reducción paralela en memoria `workgroup` y un tamaño de grupo configurable (64, 128 o 256 hilos).
+ Una interfaz ligera en JavaScript puro que inicializa el dispositivo, transfiere los datos y controla el bucle de entrenamiento sin depender de ninguna biblioteca de aprendizaje automático.
+ Un protocolo de medición común para la propuesta WGSL y sus referencias (TensorFlow.js con WebGPU y con WebGL en el navegador, y PyTorch en Python, incluido en el repositorio), con la misma regla de actualización, los mismos datos, calentamiento y repeticiones, que separa compilación, carga, entrenamiento y lectura.
+ La identificación del punto de quiebre (_break-even point_) en que la propuesta supera a cada referencia incluyendo la transferencia de memoria, y un repositorio público y reproducible con el código, los resultados crudos y un entorno Docker [25].

El resto del artículo se organiza así: la Sección 2 revisa el trabajo relacionado; la Sección 3 describe la formulación y la arquitectura en WebGPU; la Sección 4 presenta el entorno experimental y los resultados; la Sección 5 los discute y la Sección 6 concluye.

// ============================================================================
= Trabajo relacionado
// ============================================================================

*Bibliotecas de aprendizaje automático para la web.* TensorFlow.js [3] es la biblioteca de referencia para entrenar y ejecutar modelos en JavaScript. Ofrece varios _backends_: JavaScript puro en la CPU, WebAssembly [21], WebGL y, más recientemente, WebGPU. Su diseño hereda el modelo de tensores y operaciones de TensorFlow [4], y su _backend_ WebGL traduce cada operación a un _fragment shader_ que escribe en texturas. Ma et al. [6] compararon siete bibliotecas de JavaScript y mostraron una brecha importante frente a TensorFlow nativo en Python, atribuida a JavaScript y a las restricciones del navegador. WebLLM [7] representa la generación más reciente: compila por adelantado núcleos WebGPU optimizados y reporta que conserva hasta 80 % del rendimiento nativo en el mismo dispositivo. Estos sistemas se centran en la inferencia de redes profundas; el entrenamiento completo de un modelo clásico escrito directamente en WGSL ha recibido menos atención.

*Cómputo de propósito general en GPU.* El uso de la GPU para cálculo numérico (GPGPU) empezó precisamente reinterpretando las interfaces gráficas, como hoy se usa WebGL [9]. CUDA [10] introdujo un modelo explícito de hilos, bloques y memoria compartida que WebGPU adopta con otros nombres (invocaciones, _workgroups_ y memoria `workgroup`). La reducción paralela en árbol con memoria compartida y barreras, analizada por Harris [11], es el patrón que usamos para calcular $bold(X)^T bold(r)$. El modelo _roofline_ [23] explica por qué las operaciones con poca aritmética por byte, como el producto matriz–vector, quedan limitadas por el ancho de banda de memoria y no por la capacidad de cálculo.

*Bibliotecas nativas y evaluación.* PyTorch [5] y TensorFlow [4] son las referencias de facto para el cómputo tensorial en CPU y en GPU con CUDA; aquí sirven como referencias fuera del navegador. Para que la comparación sea justa seguimos las recomendaciones de Hoefler y Belli [20]: reportar el entorno completo, separar el calentamiento de la medición, repetir las corridas y dar medidas de dispersión.

*Optimización y precisión numérica.* El descenso de gradiente se remonta a Cauchy [12]; Bottou et al. [13] y Ruder [14] revisan sus variantes para el aprendizaje automático a gran escala, y Hastie et al. [24] la formulación estadística de la regresión lineal. Como WGSL no admite punto flotante de 64 bits, todas las implementaciones trabajan en precisión simple IEEE 754 [16]; distintos órdenes de suma producen errores de redondeo distintos [15], por lo que verificamos que el MSE final coincida entre implementaciones.

// ============================================================================
= Arquitectura de regresión lineal vectorizada en WebGPU
// ============================================================================

== Formulación matemática

Sea $bold(X) in RR^(N times D)$ la matriz de datos con $N$ filas (instancias) y $D$ características, $bold(y) in RR^N$ el vector objetivo, $bold(w) in RR^D$ los pesos y $b in RR$ el sesgo. El modelo predice $hat(bold(y)) = bold(X) bold(w) + b bold(1)$ y se ajusta minimizando el error cuadrático medio

$ J(bold(w), b) = 1 / (2N) sum_(i=1)^N (bold(x)_i^T bold(w) + b - y_i)^2. $ <eq:cost>

Definiendo el vector de residuos $bold(r) = bold(X) bold(w) + b bold(1) - bold(y)$, el gradiente de @eq:cost es

$ nabla_bold(w) J = 1 / N bold(X)^T bold(r), quad quad (partial J) / (partial b) = 1 / N sum_(i=1)^N r_i, $ <eq:grad>

y el descenso de gradiente de lote completo con tasa de aprendizaje $alpha$ actualiza, en cada época,

$ bold(w) := bold(w) - alpha / N bold(X)^T (bold(X) bold(w) + b bold(1) - bold(y)), quad quad b := b - alpha / N sum_(i=1)^N r_i. $ <eq:update>

Esta es la regla $theta := theta - (alpha slash m) bold(X)^T (bold(X) theta - bold(y))$ con el sesgo tratado como un parámetro aparte, en lugar de agregar una columna de unos a $bold(X)$, lo que evita duplicar la matriz en memoria. Los parámetros se inicializan en cero. Cada época cuesta dos productos matriz–vector, $bold(X) bold(w)$ y $bold(X)^T bold(r)$, es decir, $O(N D)$ operaciones y dos lecturas de $bold(X)$. Con 4 bytes por elemento y unas dos operaciones de punto flotante por elemento leído, la intensidad aritmética es de aproximadamente $0.5$ FLOP/byte, de modo que el problema está limitado por el ancho de banda de memoria [23]. Esto anticipa que cualquier ventaja de la GPU dependerá de qué tan bien aproveche la implementación el ancho de banda, y no de su capacidad de cálculo.

La función de costo cuadrática es convexa, por lo que el método converge al mínimo global si $alpha$ es menor que $2 slash lambda_"max"$, donde $lambda_"max"$ es el mayor valor propio de $bold(X)^T bold(X) slash N$ (aumentada con el sesgo) [13]. Por esta razón cada columna se estandariza a media cero y varianza uno: el problema queda bien condicionado y una sola $alpha$ sirve para todos los conjuntos de datos.

== Organización de la memoria

La matriz $bold(X)$ se almacena como un arreglo plano de `f32` por filas (_row-major_), de modo que el elemento $(i, j)$ está en la posición $i D + j$. La @tab:buffers resume los _buffers_. Todos los datos que cambian entre épocas viven en _storage buffers_ dentro de la GPU; los parámetros constantes del problema ($N$, $D$, número de bloques y $alpha$) van en un _uniform buffer_ de 16 bytes con la estructura `Params { n: u32, f: u32, chunks: u32, lr: f32 }`, que se escribe una sola vez.

#figure(
  table(
    columns: (auto, auto, auto, 1fr),
    align: (left, left, left, left),
    hl,
    [*Buffer*], [*Tamaño (bytes)*], [*Uso*], [*Contenido*],
    hlt,
    [`X`], [$4 N D$], [storage, solo lectura], [Datos de entrada por filas],
    [`Y`], [$4 N$], [storage, solo lectura], [Objetivo],
    [`W`, `B`], [$4 D$, $4$], [storage, lectura/escritura], [Pesos y sesgo],
    [`R`], [$4 N$], [storage, lectura/escritura], [Residuos de la época],
    [`Partial`], [$4 (D+1) ceil(N slash W_G)$], [storage, lectura/escritura], [Sumas parciales por bloque],
    [`Params`], [$16$], [uniform], [$N$, $D$, bloques, $alpha$],
    [`readW`, `readB`], [$4 D$, $4$], [copia + `MAP_READ`], [Lectura final hacia la CPU],
    hl,
  ),
  caption: [_Buffers_ de la implementación. $W_G$ es el tamaño del _workgroup_.],
) <tab:buffers>

El _buffer_ más grande es `X`: con $N = 10^6$ y $D = 100$ ocupa 400 MB. El límite por defecto de WebGPU para un _storage buffer_ es 128 MiB, así que el dispositivo se solicita con `requiredLimits` iguales a los máximos que reporta el adaptador (`maxBufferSize` y `maxStorageBufferBindingSize`). Antes de crear los _buffers_ la interfaz comprueba que caben y, si no, reporta el caso como error en lugar de fallar en silencio. Las operaciones se envuelven en ámbitos de error de validación y de memoria insuficiente (`pushErrorScope`).

== Flujo de ejecución: tres pasadas por época

Cada época se ejecuta como tres despachos de cómputo consecutivos (@fig:pipeline). WebGPU garantiza que las escrituras de un despacho son visibles para el siguiente dentro del mismo pase de cómputo, por lo que no se necesita ninguna barrera explícita entre pasadas.

#figure(
  {
    let caja(titulo, sub) = rect(width: 100%, inset: 5pt, radius: 3pt, stroke: 0.6pt, fill: luma(245))[
      #set par(first-line-indent: 0pt)
      #align(center)[#text(size: 8.5pt, weight: "bold")[#titulo] \ #text(size: 7.5pt)[#sub]]
    ]
    grid(
      columns: (1fr, auto, 1fr, auto, 1fr),
      gutter: 4pt,
      align: horizon,
      caja([1. Residuos], [`residual.wgsl` \ $r_i = bold(x)_i^T bold(w) + b - y_i$ \ 1 hilo por fila]),
      [$arrow.r$],
      caja([2. Gradiente], [`gradient.wgsl` \ sumas parciales de $bold(X)^T bold(r)$ \ reducción en `workgroup`]),
      [$arrow.r$],
      caja([3. Actualización], [`update.wgsl` \ suma de parciales y paso \ 1 hilo por parámetro]),
    )
  },
  kind: image,
  caption: [_Pipeline_ de una época. Las tres pasadas se repiten $E$ veces en la GPU sin leer resultados intermedios hacia la CPU.],
) <fig:pipeline>

*Pasada 1: residuos.* Se lanzan $ceil(N slash W_G)$ _workgroups_ de $W_G$ invocaciones; cada invocación calcula el residuo de una fila recorriendo sus $D$ características. Las invocaciones sobrantes del último bloque terminan sin escribir.

*Pasada 2: gradiente con reducción paralela.* Es el núcleo del método. La cuadrícula de despacho es bidimensional: $ceil(N slash W_G)$ bloques de filas por $ceil((D+1) slash 4)$ grupos de columnas. Cada _workgroup_ procesa $W_G$ filas y cuatro columnas contiguas a la vez con un `vec4<f32>`, aprovechando que las cuatro columnas de una fila son contiguas en memoria. La columna con índice $D$ representa al sesgo y su contribución es el propio residuo. Cada invocación escribe su contribución $r_i x_(i k)$ en un arreglo `scratch` en memoria `workgroup`, y el grupo realiza una reducción en árbol: en cada paso la mitad inferior de las invocaciones suma el valor de su pareja a distancia `stride`, seguido de `workgroupBarrier()`, hasta que la invocación 0 contiene la suma del bloque (@lst:grad). Esto toma $log_2 W_G$ pasos en lugar de $W_G$ sumas secuenciales. Por eso $W_G$ debe ser potencia de dos; la interfaz sustituye el marcador `__WG__` del código fuente por el valor elegido antes de compilar.

#figure(
  placement: auto,
  ```wgsl
  var<workgroup> scratch: array<vec4<f32>, __WG__>;

  @compute @workgroup_size(__WG__)
  fn main(@builtin(local_invocation_id) lid: vec3<u32>,
          @builtin(workgroup_id) gid: vec3<u32>) {
    let first = gid.y * 4u;                    // primera de 4 columnas
    let row = gid.x * __WG__u + lid.x;         // fila de esta invocación
    var c = vec4<f32>(0.0);
    if (row < P.n) {
      for (var i = 0u; i < 4u; i++) {
        let k = first + i;
        if (k < P.f) { c[i] = R[row] * X[row * P.f + k]; }
        else if (k == P.f) { c[i] = R[row]; }  // columna del sesgo
      }
    }
    scratch[lid.x] = c;
    workgroupBarrier();
    for (var s = __WG__u / 2u; s > 0u; s /= 2u) {   // reducción en árbol
      if (lid.x < s) { scratch[lid.x] += scratch[lid.x + s]; }
      workgroupBarrier();
    }
    if (lid.x == 0u) { /* escribe scratch[0][i] en Partial[k * chunks + gid.x] */ }
  }
  ```,
  caption: [Núcleo de `gradient.wgsl` (simplificado; el original usa `loop` con la misma lógica).],
  kind: raw,
  supplement: [Listado],
) <lst:grad>

*Pasada 3: actualización.* Se lanza una invocación por parámetro ($D + 1$ en total). Cada una suma secuencialmente las $ceil(N slash W_G)$ sumas parciales de su columna, divide entre $N$ y aplica la @eq:update. Para $N = 10^6$ y $W_G = 256$ son $3 thin 907$ sumas por invocación, un costo menor comparado con las pasadas anteriores.

== Control del bucle de entrenamiento desde JavaScript

La interfaz (`web/js/webgpu.js`) solicita un adaptador de alto rendimiento, rechaza los adaptadores de respaldo en CPU (_fallback_), crea los tres _pipelines_ con `createComputePipelineAsync` y prepara un _bind group_ por pasada. El tiempo de creación de los _pipelines_ se registra como tiempo de compilación. La carga de datos usa `queue.writeBuffer` y espera `onSubmittedWorkDone()` para medir la transferencia real.

Durante el entrenamiento todas las épocas se codifican en el mismo pase de cómputo y no se lee nada hacia la CPU hasta el final. Para no superar el tiempo máximo que el sistema operativo permite a un comando de GPU (_watchdog_), las épocas se agrupan en envíos de como máximo $2 times 10^8$ operaciones fila$times$parámetro. Al terminar, los pesos se copian a _buffers_ con `MAP_READ` y se leen con `mapAsync`, que es el tiempo de lectura. Ninguna parte del cálculo en GPU depende de bibliotecas de aprendizaje automático: TensorFlow.js solo se carga cuando se elige como referencia.

== Implementaciones de referencia

Las referencias aplican exactamente la regla de la @eq:update, en `float32`, con pesos iniciales en cero:

- *TensorFlow.js 4.22* con _backend_ WebGPU y con _backend_ WebGL. El gradiente se calcula como $(bold(r)^T bold(X))^T$ para no transponer $bold(X)$ en cada época, dentro de `tf.tidy` para liberar memoria. Como TensorFlow.js ejecuta las operaciones de forma asíncrona, se sincroniza cada 25 épocas para que su cola no crezca sin límite, y al final.
- *PyTorch* 2.15 en CPU (8 hilos) y en CUDA (`torch.cuda.synchronize()` antes de detener el reloj), ejecutado desde Python en la misma máquina. El equipo de prueba no tiene GPU NVIDIA, por lo que solo se midió la variante en CPU.
- *wgpu-py*: los mismos _shaders_ WGSL ejecutados desde Python sobre Vulkan, Metal o Direct3D 12. Se usa para verificar la exactitud y como dato complementario; no se toma como referencia de speedup porque comparte el código de la propuesta.

La exactitud de los _shaders_ se verifica con pruebas automáticas que comparan los pesos de la GPU con una implementación de referencia en CPU tras 100 épocas, con tolerancia absoluta de $10^(-4)$, para casos en que $N$ no es múltiplo del tamaño del _workgroup_ ($N = 7$, $1 thin 000$ y $5 thin 001$, con $W_G = 64$, $128$ y $256$) y para datos sin centrar.

// ============================================================================
= Configuración experimental y evaluación
// ============================================================================

== Entorno de hardware y software

Todas las mediciones se realizaron en la misma máquina física, una computadora portátil (@tab:env). El navegador se ejecutó con su ventana visible y en primer plano, sin otras aplicaciones exigentes abiertas.

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    hl,
    [*Componente*], [*Detalle*],
    hlt,
    [CPU], [Intel Core i5-13420H (13.ª generación; 8 núcleos, 12 hilos)],
    [GPU], [GPU integrada Intel del mismo procesador, arquitectura Xe-LP (adaptador WebGPU `intel`, `gen-12lp`); comparte la memoria del sistema],
    [RAM], [32 GB (compartida con la GPU integrada)],
    [Sistema operativo], [Windows 11 (compilación 26300, x64)],
    [Navegador], [Chromium 156 (motor de navegador integrado en la aplicación de escritorio de Claude 18.35363, Electron 45)],
    [Software], [TensorFlow.js 4.22.0 (`tfjs-backend-webgpu` 4.22.0); PyTorch 2.15.0 (versión para CPU, 8 hilos); Python 3.15.2; NumPy 2.5.5; _shaders_ WGSL y código de medición del repositorio del proyecto [25]],
    hl,
  ),
  caption: [Entorno experimental.],
) <tab:env>

== Datos

*Datos sintéticos.* Para controlar la escala del problema se generan conjuntos con $N in {10^3, 10^4, 10^5, 10^6}$ filas y $D in {2, 10, 50, 100}$ características. Cada valor se obtiene de una función _hash_ entera (el mezclador final de MurmurHash3) transformada en una variable uniforme de media cero y varianza uno. El objetivo es $y = bold(x)^T bold(w)^* + 0.5 + 0.1 epsilon$, donde $bold(w)^*$ también es pseudoaleatorio y está escalado por $1 slash sqrt(D)$, y $epsilon$ es ruido uniforme. El generador es determinista e idéntico en JavaScript y en Python, de modo que todas las implementaciones reciben exactamente los mismos números. El conjunto de prueba son hasta $10 thin 000$ filas adicionales generadas con otro desplazamiento.

*Datos reales.* Se usan dos conjuntos de referencia de tamaño y dimensión distintos:
- _California Housing_ [17], distribuido con scikit-learn [19]: $20 thin 640$ zonas censales de California con $D = 8$ características (ingreso medio, antigüedad de las viviendas, habitaciones, población, ubicación, etc.); el objetivo es el valor medio de la vivienda.
- _Appliances Energy Prediction_ [18], del repositorio UCI: $19 thin 735$ registros tomados cada 10 minutos en una vivienda, con $D = 27$ características (temperatura y humedad de nueve habitaciones, clima exterior, consumo de iluminación y dos variables aleatorias de control); el objetivo es la energía consumida por los electrodomésticos en Wh.

Ambos se dividen en 80 % entrenamiento y 20 % prueba con semilla fija (42), y cada columna, incluido el objetivo, se estandariza con la media y la desviación estándar del conjunto de entrenamiento. Resultan $16 thin 512$ filas de entrenamiento y $4 thin 128$ de prueba para California, y $15 thin 788$ y $3 thin 947$ para Appliances.

== Metodología de medición

Todas las implementaciones usan $E = 300$ épocas, $alpha = 0.03$ y $W_G = 256$. Para cada combinación de implementación y conjunto de datos se ejecuta una corrida de calentamiento (que no se promedia), seguida de 5 corridas medidas. Cada corrida crea un entrenador nuevo, de modo que incluye compilación, carga, entrenamiento, lectura y liberación de memoria. Se registran:

- *Compilación* ($T_"comp"$): creación de los _pipelines_ WGSL. El navegador puede guardar los _shaders_ en caché, por lo que la primera compilación (en frío) se reporta aparte. TensorFlow.js compila en el primer uso; ese costo queda dentro del calentamiento.
- *Carga* ($T_"up"$) y *lectura* ($T_"down"$): transferencia CPU $arrow.r$ GPU de $bold(X)$ y $bold(y)$, y GPU $arrow.r$ CPU de los parámetros.
- *Entrenamiento* ($T_"train"$): desde el envío del primer comando hasta que la GPU termina, incluida la codificación de comandos. El tiempo por época es $T_"train" slash E$.
- *Exactitud*: MAE, MSE, RMSE y $R^2$ sobre el conjunto de prueba, calculados en la CPU en doble precisión. Una corrida aparte de convergencia registra el MSE de prueba en 20 puntos del entrenamiento.

El speedup se define como $S = T_"ref" slash T_"webgpu"$ en dos variantes: por época ($T = T_"train" slash E$) e incluyendo la transferencia ($T = T_"up" + T_"train" + T_"down"$). Para cada referencia y cada $D$, el punto de quiebre es el menor $N$ probado a partir del cual $S$ con transferencia es mayor que 1 para todos los $N$ mayores. La resolución de `performance.now()` en el navegador es limitada, por lo que se usan suficientes épocas para que cada medición dure muchos milisegundos; PyTorch se mide con `time.perf_counter()`. Para PyTorch en CPU, la "carga" es solo la creación de los tensores en la memoria del sistema, ya que no hay transferencia a un dispositivo. El barrido sintético se ejecutó en tres sesiones (tamaños hasta $10^5$; $N = 10^6$ para WGSL y TF.js WebGPU; $N = 10^6$ para TF.js WebGL), porque el _backend_ WebGL hizo que el navegador perdiera el contexto de la GPU con $N = 10^6$ y $D = 50$ (Sección 4.4); los resultados se unieron con el script `regresion.graficas` del repositorio.

== Resultados experimentales

*Tiempo por época y escalabilidad.* La @tab:times y la @fig:time muestran el tiempo por época en función de $N$. Entre las implementaciones del navegador, la propuesta es la más rápida en 15 de las 16 configuraciones sintéticas. Su ventaja es mayor cuando el problema es pequeño o estrecho: con $N = 10^3$ necesita entre $0.026$ y $0.18$ ms por época, mientras que TensorFlow.js nunca baja de unos $0.5$ ms (WebGPU) y $0.8$ ms (WebGL). Este piso refleja el costo por operación de una biblioteca de propósito general, que lanza varios núcleos y reserva tensores intermedios en cada época. Al crecer $N$ las curvas convergen, porque todas las implementaciones quedan limitadas por el tráfico de memoria. La única configuración en que TensorFlow.js WebGPU es más rápido es $N = 10^5$, $D = 50$ ($6.08$ frente a $6.47$ ms, $S = 0.94$). El tiempo de la propuesta crece más que linealmente con $D$: de $D = 10$ a $D = 50$ con $N = 10^6$ aumenta $8.8$ veces, mientras que el volumen de datos aumenta 5 veces; TensorFlow.js WebGPU aumenta $3.2$ veces. Lo atribuimos a accesos a memoria no agrupados (Sección 5). PyTorch en CPU se comporta distinto: es la implementación más rápida para $D gt.eq 10$ en todos los tamaños (p. ej., $3.49$ frente a $7.30$ ms con $N = 10^6$ y $D = 10$, y $24.1$ frente a $107.8$ ms con $D = 100$), y la propuesta solo lo supera con $D = 2$ para $N = 10^3$, $10^5$ y $10^6$.

#figure(
  placement: auto,
  table(
    columns: (auto, auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, left, right, right, right, right),
    hl,
    [$D$], [*Implementación*], [$N = 10^3$], [$N = 10^4$], [$N = 10^5$], [$N = 10^6$],
    hlt,
    [10], [*WebGPU WGSL*], [*0.070* $plus.minus$ 0.007], [*0.242* $plus.minus$ 0.055], [*0.797* $plus.minus$ 0.076], [*7.30* $plus.minus$ 0.03],
    [], [TF.js WebGPU], [0.526 $plus.minus$ 0.021], [0.910 $plus.minus$ 0.072], [2.771 $plus.minus$ 0.053], [24.91 $plus.minus$ 0.06],
    [], [TF.js WebGL], [1.227 $plus.minus$ 0.056], [1.626 $plus.minus$ 0.182], [2.663 $plus.minus$ 0.102], [27.37 $plus.minus$ 0.27],
    [], [PyTorch CPU], [0.050 $plus.minus$ 0.003], [0.079 $plus.minus$ 0.003], [0.277 $plus.minus$ 0.045], [3.49 $plus.minus$ 0.08],
    hlt,
    [100], [*WebGPU WGSL*], [*0.183* $plus.minus$ 0.009], [*0.905* $plus.minus$ 0.006], [*10.64* $plus.minus$ 0.01], [*107.8* $plus.minus$ 0.3],
    [], [TF.js WebGPU], [0.608 $plus.minus$ 0.068], [1.295 $plus.minus$ 0.032], [12.24 $plus.minus$ 0.06], [155.4 $plus.minus$ 0.4],
    [], [TF.js WebGL], [1.322 $plus.minus$ 0.182], [1.974 $plus.minus$ 0.039], [28.09 $plus.minus$ 0.12], [falló#super[a]],
    [], [PyTorch CPU], [0.057 $plus.minus$ 0.005], [0.122 $plus.minus$ 0.008], [6.88 $plus.minus$ 0.43], [24.09 $plus.minus$ 0.05],
    hl,
  ),
  caption: [Tiempo por época (ms, media $plus.minus$ desviación estándar de 5 corridas) en datos sintéticos. #super[a] El contexto WebGL se perdió con $N = 10^6$ y $D = 50$, por lo que $D gt.eq 50$ no pudo medirse en ese tamaño.],
) <tab:times>

#figure(
  placement: auto,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("figures/time_D10.png", width: 100%),
    image("figures/time_D100.png", width: 100%),
  ),
  caption: [Tiempo por época frente a $N$ (escala log–log) para $D = 10$ (izquierda) y $D = 100$ (derecha). Las barras indican la desviación estándar. Las gráficas para $D = 2$ y $D = 50$ están en el repositorio.],
) <fig:time>

*Compilación y transferencia.* La @tab:fixed desglosa los costos fijos con $N = 10^6$ y $D = 10$, el mayor tamaño medido con las tres implementaciones del navegador. La primera compilación de los tres _pipelines_ WGSL, con la caché de _shaders_ vacía, tomó $131$ ms; después el navegador reutiliza su caché y la compilación suele tomar de 1 a 5 ms. Cargar $bold(X)$ (40 MB) tomó $25$ ms para la propuesta, frente a $47$ ms para TensorFlow.js WebGPU y $59$ ms para WebGL; con $D = 100$ (400 MB) la carga tomó $209$ ms frente a $327$ ms. Leer los parámetros cuesta alrededor de 1–2 ms para la propuesta; PyTorch en CPU no necesita ninguna transferencia, lo que es una de sus ventajas estructurales; para TensorFlow.js es casi cero porque su bucle de entrenamiento ya sincroniza los pesos al final. En problemas grandes la transferencia es pequeña frente a 300 épocas de entrenamiento (menos de 2 % de $T_"train"$ con $N = 10^6$ y menos de 10 % con $N = 10^5$), por lo que el speedup con y sin transferencia es casi idéntico para $N$ grande.

#figure(
  placement: auto,
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, right, right, right, right),
    hl,
    [*Implementación*], [*Compil. (ms)*], [*Calent. (ms)*], [*Carga (ms)*], [*Lectura (ms)*],
    hlt,
    [WebGPU WGSL], [4.0#super[b]], [2 242], [25.4], [1.44],
    [TF.js WebGPU], [n/a], [7 542], [46.9], [0.12],
    [TF.js WebGL], [n/a], [8 731], [59.0], [0.12],
    [PyTorch CPU], [n/a], [1 212], [5.1#super[c]], [0.05],
    hl,
  ),
  caption: [Costos fijos con $N = 10^6$ y $D = 10$ (media de las corridas medidas). El calentamiento es una corrida completa (compilación, carga, 300 épocas y lectura). #super[b] La primera compilación de la sesión, con la caché de _shaders_ vacía, tomó 131 ms. #super[c] Creación de los tensores en la memoria del sistema (sin transferencia a un dispositivo).],
) <tab:fixed>

*Datos reales y exactitud.* La @tab:real reporta el tiempo y las métricas de error tras $E = 300$ épocas en los conjuntos reales, y la @fig:conv muestra las curvas de convergencia. Todas las implementaciones alcanzan el mismo MSE de prueba con al menos seis cifras significativas; en las 70 configuraciones medidas (incluido PyTorch), la mayor diferencia relativa del MSE de prueba respecto a la propuesta es $3.6 times 10^(-8)$, y las curvas de convergencia se superponen. En California la propuesta es $5.5$ veces más rápida por época que TensorFlow.js WebGPU y $12.1$ veces más rápida que WebGL. En Appliances, cuyas 27 características encarecen la pasada del gradiente, la ventaja sobre TensorFlow.js WebGPU se reduce a $1.08$ veces y la propuesta muestra una dispersión mayor ($plus.minus 0.27$ ms) que en otros casos. PyTorch en CPU iguala a la propuesta en California ($0.120$ frente a $0.122$ ms) y es $6.4$ veces más rápido en Appliances ($0.103$ ms). Los valores modestos de $R^2$ ($0.56$ y $0.15$) son una propiedad del modelo lineal sobre estos datos, no de las implementaciones.

#figure(
  placement: auto,
  table(
    columns: (auto, auto, 1fr, 1fr, 1fr),
    align: (left, left, right, right, right),
    hl,
    [*Conjunto*], [*Implementación*], [*ms/época*], [*MSE*], [$R^2$],
    hlt,
    [California], [WebGPU WGSL], [*0.122* $plus.minus$ 0.007], [0.427008], [0.5644],
    [($D = 8$)], [TF.js WebGPU], [0.673 $plus.minus$ 0.036], [0.427008], [0.5644],
    [], [TF.js WebGL], [1.477 $plus.minus$ 0.428], [0.427008], [0.5644],
    [], [PyTorch CPU], [0.120 $plus.minus$ 0.039], [0.427008], [0.5644],
    hlt,
    [Appliances], [WebGPU WGSL], [0.656 $plus.minus$ 0.267], [0.797001], [0.1529],
    [($D = 27$)], [TF.js WebGPU], [0.707 $plus.minus$ 0.042], [0.797001], [0.1529],
    [], [TF.js WebGL], [1.766 $plus.minus$ 0.059], [0.797001], [0.1529],
    [], [PyTorch CPU], [*0.103* $plus.minus$ 0.002], [0.797001], [0.1529],
    hl,
  ),
  caption: [Resultados en los conjuntos reales (prueba, objetivo estandarizado) tras 300 épocas.],
) <tab:real>

#figure(
  placement: auto,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("figures/convergence_california.png", width: 100%),
    image("figures/convergence_appliances.png", width: 100%),
  ),
  caption: [MSE de prueba durante el entrenamiento en California (izquierda) y Appliances (derecha). Las curvas de las cuatro implementaciones se superponen.],
) <fig:conv>

*Speedup y punto de quiebre.* La @tab:speedup resume el speedup de la propuesta. Frente a TensorFlow.js WebGPU va de $0.94$ a $19.4$ veces, y frente a WebGL de $1.9$ a $31.3$ veces. Como las tres implementaciones del navegador corren en la misma GPU, la propuesta ya gana desde el tamaño más pequeño probado ($N = 10^3$) en casi todos los casos, incluida la transferencia. La excepción es TensorFlow.js WebGPU con $D = 50$, donde la propuesta solo gana de forma consistente desde $N = 10^6$. Frente a PyTorch en CPU el panorama se invierte: la propuesta solo es más rápida con $D = 2$, donde el punto de quiebre es $N = 10^6$ ($S = 1.72$ con transferencia, y $0.97$ con $10^5$), y para $D gt.eq 10$ no alcanza a la CPU en ningún tamaño probado ($S$ entre $0.13$ y $0.72$).

#figure(
  placement: auto,
  table(
    columns: (auto, auto, 1fr, 1fr, 1fr),
    align: (left, left, right, right, right),
    hl,
    [*Referencia*], [$D$], [*$S$ época*], [*$S$ con transf.*], [*Quiebre ($N$)*],
    hlt,
    [TF.js WebGPU], [2], [10.23], [10.05], [$10^3$],
    [], [10], [3.41], [3.39], [$10^3$],
    [], [50], [1.22], [1.23], [$10^6$],
    [], [100], [1.44], [1.44], [$10^3$],
    hlt,
    [TF.js WebGL], [2], [3.49], [3.47], [$10^3$],
    [], [10], [3.75], [3.73], [$10^3$],
    [], [50], [1.86#super[c]], [1.87#super[c]], [$10^3$],
    [], [100], [2.64#super[c]], [2.63#super[c]], [$10^3$],
    hlt,
    [PyTorch CPU], [2], [1.73], [1.72], [$10^6$],
    [], [10], [0.48], [0.47], [—],
    [], [50], [0.20], [0.20], [—],
    [], [100], [0.22], [0.22], [—],
    hl,
  ),
  caption: [Speedup $S = T_"ref" slash T_"webgpu"$ con $N = 10^6$ y punto de quiebre en los tamaños probados. $S > 1$ significa que la propuesta es más rápida; un guion indica que no gana en ningún tamaño probado. #super[c] Con $N = 10^5$, porque WebGL falló con $N = 10^6$ para $D gt.eq 50$.],
) <tab:speedup>

// ============================================================================
= Discusión
// ============================================================================

*Aceleración alcanzada.* La propuesta supera a TensorFlow.js en casi todas las configuraciones, y la ganancia proviene de dos diferencias estructurales. Primero, fusiona en un solo _shader_ el producto $bold(X) bold(w)$, la suma del sesgo y la resta de $bold(y)$, mientras que una biblioteca de propósito general ejecuta cada operación como un núcleo separado que escribe y vuelve a leer un tensor intermedio. Segundo, todas las épocas se codifican sin sincronizar con la CPU, mientras que TensorFlow.js crea y libera tensores en cada época y se sincroniza periódicamente. Ambos efectos explican el piso de $approx 0.5$ ms de TensorFlow.js y los speedups de $10$ a $19$ veces con $D = 2$, donde hay poca aritmética por época para ocultar el costo fijo. Cuando $D$ crece, el costo queda dominado por la lectura de $bold(X)$ y la ventaja se reduce a $1.2$–$1.4$ veces frente a TensorFlow.js WebGPU. Frente a WebGL se suma que ese _backend_ no tiene memoria compartida ni _compute shaders_, por lo que las reducciones requieren varias pasadas sobre texturas; WebGL es entre $1.9$ y $31$ veces más lento que la propuesta. PyTorch en CPU es una referencia mucho más exigente: sus núcleos matriz–vector están vectorizados y paralelizados en varios hilos, los datos permanecen en las cachés de la CPU y en la memoria principal sin ninguna transferencia, y no existe la capa de validación del navegador. En esta computadora fue entre $1.4$ y $7.4$ veces más rápido que la propuesta para $D gt.eq 10$; la propuesta solo gana cuando el trabajo por fila es mínimo ($D = 2$) y $N$ es grande, donde el paralelismo de la GPU sobre las filas compensa ($1.73$ veces con $N = 10^6$).

*Transferencia de memoria y punto de quiebre.* Con $N$ pequeño, el costo fijo de compilar _shaders_, crear _buffers_ y copiar datos podría dominar el tiempo total. En la práctica la carga es rápida (25 ms para 40 MB) y, con 300 épocas, representa menos de 2 % del tiempo de entrenamiento con $N = 10^6$; el costo del entrenamiento ($O(E N D)$) supera pronto al de la carga ($O(N D)$, que se paga una sola vez). Como las referencias del navegador también corren en la GPU, el punto de quiebre frente a ellas es el menor tamaño probado. Frente a la CPU, el punto de quiebre solo existe con $D = 2$ ($N = 10^6$); con matrices más anchas la GPU no supera a la CPU dentro del rango probado en esta GPU integrada, por lo que el argumento clásico de GPGPU ("los problemas suficientemente grandes favorecen a la GPU") no se cumple aquí sin mejorar el patrón de acceso a memoria.

*Límite por ancho de banda.* Como se vio en la Sección 3.1, la regresión lineal tiene una intensidad aritmética de aproximadamente $0.5$ FLOP/byte. Una cota inferior del tiempo por época es $8 N D slash B$, donde $B$ es el ancho de banda de memoria ($bold(X)$ se lee dos veces). Con $N = 10^6$ la propuesta alcanza un rendimiento efectivo de 6 a 11 GB/s ($7.4$ GB/s con $D = 100$), mientras que PyTorch en la CPU de la misma máquina alcanza $33$ GB/s con $D = 100$ leyendo la misma matriz de la misma memoria. Como la GPU integrada y la CPU comparten la memoria del sistema, esta comparación es especialmente reveladora: el hardware puede entregar al menos $4.5$ veces más ancho de banda del que usa la propuesta, de modo que la implementación está limitada por su patrón de acceso a memoria y no por la memoria misma.

*Decisiones de diseño y sus costos.* El almacenamiento por filas hace que cada invocación lea una fila contigua en la pasada 1, pero las invocaciones vecinas de un mismo _workgroup_ leen direcciones separadas por $D$ elementos, tanto en la pasada 1 como en la 2. Por lo tanto, los accesos a memoria no se agrupan (_coalescing_) y el costo por elemento crece con $D$: esto explica el crecimiento superlineal de $D = 10$ a $D = 50$ y el único caso en que gana TensorFlow.js WebGPU, que usa núcleos de multiplicación de matrices por bloques. Además, $bold(X)$ se lee dos veces por época. Una copia de $bold(X)$ por columnas, un esquema por bloques (_tiling_) que cargue los datos en memoria `workgroup` o la fusión de las pasadas 1 y 2 reducirían este costo, a cambio de más memoria o _shaders_ más complejos. Todos los experimentos usaron $W_G = 256$; queda por medir el efecto de 64 y 128.

*Precisión numérica.* Todas las implementaciones usan `float32`, pero suman en distinto orden: la propuesta suma en árbol dentro de cada bloque y después secuencialmente entre bloques, mientras que las bibliotecas usan sus propios núcleos de reducción. La mayor diferencia relativa del MSE de prueba fue $3.6 times 10^(-8)$, del orden del épsilon de máquina en precisión simple [15,16], y las pruebas automáticas confirman la coincidencia con la referencia en CPU con tolerancia $10^(-4)$. La precisión es, por lo tanto, equivalente entre implementaciones.

*Limitaciones encontradas en WebGPU y en el navegador.* (i) WGSL no ofrece aritmética de 64 bits, lo que descarta aplicaciones que requieran doble precisión. (ii) El límite por defecto del tamaño de _buffer_ (128 MiB) debe elevarse explícitamente; en esta GPU el adaptador permitió hasta 2 GiB, lo que fija un tamaño máximo de problema a menos que los datos se dividan en bloques. (iii) La resolución del reloj del navegador está reducida por seguridad y las consultas de marca de tiempo en GPU son opcionales, por lo que los núcleos solo pudieron medirse de extremo a extremo. (iv) Un comando de GPU demasiado largo puede ser cancelado por el sistema operativo, lo que obligó a dividir las épocas en varios envíos. (v) La robustez difiere entre _backends_: con TensorFlow.js WebGL el navegador perdió el contexto de la GPU con $N = 10^6$ y $D = 50$ (una matriz de 200 MB), y la biblioteca dejó de responder en lugar de reportar un error, mientras que las implementaciones WebGPU completaron todas las configuraciones. (vi) Las operaciones de subgrupo, que acelerarían la reducción, todavía no están disponibles de forma general.

*Amenazas a la validez.* Las mediciones provienen de una sola máquina con una GPU integrada que comparte memoria con la CPU, por lo que el orden frente a PyTorch podría cambiar en una GPU dedicada con memoria propia de alto ancho de banda, que es también el escenario donde podría medirse PyTorch en CUDA. El navegador usado es el motor Chromium integrado en una aplicación de escritorio, cuya configuración de GPU puede diferir ligeramente de la de un Chrome independiente. El barrido sintético en el navegador se dividió en tres sesiones tras la falla de WebGL, y las implementaciones del navegador y de Python usan relojes distintos (`performance.now()` y `time.perf_counter()`). TensorFlow.js se sincroniza cada 25 épocas, lo que puede añadir un pequeño costo frente a la propuesta. Para mitigar estas amenazas usamos los mismos datos, la misma regla de actualización y el mismo protocolo de calentamiento y repeticiones en todas las implementaciones, y publicamos el código, los resultados JSON crudos y el entorno Docker [25].

// ============================================================================
= Conclusiones y trabajo futuro
// ============================================================================

Presentamos una implementación de regresión lineal vectorizada en WebGPU, escrita directamente en WGSL sin bibliotecas de aprendizaje automático, que entrena por descenso de gradiente de lote completo con tres pasadas por época y una reducción paralela en memoria `workgroup`. En una computadora portátil con GPU Intel integrada, y bajo un protocolo común que separa compilación, transferencia y entrenamiento, la propuesta fue más rápida que TensorFlow.js WebGPU en 15 de 16 configuraciones sintéticas (hasta $19.4$ veces, y $1.44$ veces con $N = 10^6$ y $D = 100$) y más rápida que TensorFlow.js WebGL en las 14 configuraciones que este pudo completar (hasta $31.3$ veces), con el mismo MSE de prueba que todas las referencias dentro de una diferencia relativa de $3.6 times 10^(-8)$. La transferencia de memoria fue menor al 2 % del tiempo de entrenamiento con $N = 10^6$. Sin embargo, PyTorch en la CPU de 8 hilos de la misma máquina fue más rápido para $D gt.eq 10$, y la propuesta solo lo superó con $D = 2$ a partir de $N = 10^6$. Los resultados muestran que un _pipeline_ WGSL especializado y escrito a mano puede superar claramente a una biblioteca web de propósito general en la misma GPU, pero que en una GPU integrada necesita un mejor patrón de acceso a memoria para competir con una biblioteca nativa optimizada en CPU: la propuesta usa menos de una cuarta parte del ancho de banda que la CPU obtiene de la misma memoria.

Como trabajo futuro proponemos: (i) mejorar el acceso a memoria con almacenamiento por columnas, _tiling_ en memoria `workgroup`, fusión de las pasadas de residuos y gradiente y operaciones de subgrupo, y medir el efecto del tamaño del _workgroup_; (ii) repetir el estudio en GPU dedicadas y móviles, y añadir PyTorch en CUDA como referencia nativa en GPU; (iii) extender el _pipeline_ a regresión logística y a redes neuronales completas, que añaden funciones de activación y retropropagación pero reutilizan los mismos productos matriciales; (iv) usar descenso de gradiente por minilotes para conjuntos que no caben en la memoria de la GPU; y (v) evaluar precisión media (`f16`) para reducir a la mitad el tráfico de memoria.

// ============================================================================
// Referencias (formato LNCS)
// ============================================================================
#heading(numbering: none)[Referencias]

#set text(size: 8.5pt)
#set par(first-line-indent: 0pt, justify: true)
#set enum(numbering: "1.", indent: 0pt, body-indent: 0.6em)

+ W3C GPU for the Web Working Group: WebGPU. W3C Candidate Recommendation Draft (2026), https://www.w3.org/TR/webgpu/
+ W3C GPU for the Web Working Group: WebGPU Shading Language. W3C Candidate Recommendation Draft (2025), https://www.w3.org/TR/WGSL/
+ Smilkov, D., Thorat, N., Assogba, Y., et al.: TensorFlow.js: Machine Learning for the Web and Beyond. In: Proceedings of Machine Learning and Systems (MLSys), vol. 1, pp. 309--321 (2019)
+ Abadi, M., Barham, P., Chen, J., et al.: TensorFlow: A System for Large-Scale Machine Learning. In: 12th USENIX Symposium on Operating Systems Design and Implementation (OSDI), pp. 265--283 (2016)
+ Paszke, A., Gross, S., Massa, F., et al.: PyTorch: An Imperative Style, High-Performance Deep Learning Library. In: Advances in Neural Information Processing Systems 32, pp. 8024--8035 (2019)
+ Ma, Y., Xiang, D., Zheng, S., Tian, D., Liu, X.: Moving Deep Learning into Web Browser: How Far Can We Go? In: The World Wide Web Conference (WWW ’19), pp. 1234--1244. ACM (2019). https://doi.org/10.1145/3308558.3313639
+ Ruan, C.F., Qin, Y., Zhou, X., et al.: WebLLM: A High-Performance In-Browser LLM Inference Engine. arXiv preprint arXiv:2412.15803 (2024)
+ Shi, W., Cao, J., Zhang, Q., Li, Y., Xu, L.: Edge Computing: Vision and Challenges. IEEE Internet of Things Journal 3(5), 637--646 (2016)
+ Owens, J.D., Luebke, D., Govindaraju, N., Harris, M., Krüger, J., Lefohn, A.E., Purcell, T.J.: A Survey of General-Purpose Computation on Graphics Hardware. Computer Graphics Forum 26(1), 80--113 (2007)
+ Nickolls, J., Buck, I., Garland, M., Skadron, K.: Scalable Parallel Programming with CUDA. ACM Queue 6(2), 40--53 (2008)
+ Harris, M.: Optimizing Parallel Reduction in CUDA. NVIDIA Developer Technology, technical presentation (2007)
+ Cauchy, A.: Méthode générale pour la résolution des systèmes d'équations simultanées. Comptes Rendus de l'Académie des Sciences 25, 536--538 (1847)
+ Bottou, L., Curtis, F.E., Nocedal, J.: Optimization Methods for Large-Scale Machine Learning. SIAM Review 60(2), 223--311 (2018)
+ Ruder, S.: An Overview of Gradient Descent Optimization Algorithms. arXiv preprint arXiv:1609.04747 (2016)
+ Goldberg, D.: What Every Computer Scientist Should Know About Floating-Point Arithmetic. ACM Computing Surveys 23(1), 5--48 (1991)
+ IEEE: IEEE Standard for Floating-Point Arithmetic. IEEE Std 754-2019 (2019)
+ Pace, R.K., Barry, R.: Sparse Spatial Autoregressions. Statistics & Probability Letters 33(3), 291--297 (1997)
+ Candanedo, L.M., Feldheim, V., Deramaix, D.: Data Driven Prediction Models of Energy Use of Appliances in a Low-Energy House. Energy and Buildings 140, 81--97 (2017)
+ Pedregosa, F., Varoquaux, G., Gramfort, A., et al.: Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research 12, 2825--2830 (2011)
+ Hoefler, T., Belli, R.: Scientific Benchmarking of Parallel Computing Systems: Twelve Ways to Tell the Masses When Reporting Performance Results. In: Proceedings of SC ’15, Article 73. ACM (2015)
+ Haas, A., Rossberg, A., Schuff, D.L., et al.: Bringing the Web up to Speed with WebAssembly. In: Proceedings of PLDI 2017, pp. 185--200. ACM (2017)
+ Khronos Group: WebGL 2.0 Specification (2017), https://registry.khronos.org/webgl/specs/latest/2.0/
+ Williams, S., Waterman, A., Patterson, D.: Roofline: An Insightful Visual Performance Model for Multicore Architectures. Communications of the ACM 52(4), 65--76 (2009)
+ Hastie, T., Tibshirani, R., Friedman, J.: The Elements of Statistical Learning, 2nd edn. Springer, New York (2009)
+ Rocha Ríos, A.P.: webgpu-linear-regression: Vectorized Linear Regression on WebGPU with WGSL. GitHub repository (2026), https://github.com/PaolaRocha/webgpu-linear-regression
