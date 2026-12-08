// ============================================================================
// Springer LNCS-style article (Typst)
// Vectorized linear regression on WebGPU vs. TensorFlow.js and PyTorch
//
// How to compile: upload this file to https://typst.app (or run
// `typst compile article_lncs_en.typ`) and download the PDF. Figures are
// expected in a figures/ folder (copy the PNGs from resultados/graficas/
// in the repository).
//
// Results filled in from the browser and PyTorch JSON files (Dec 7, 2026).
// ============================================================================

// ---------- LNCS-like layout ----------
// LNCS text block: 122 mm x 193 mm, 10 pt text, Computer Modern.
#set page(
  paper: "a4",
  margin: (left: 44mm, right: 44mm, top: 52mm, bottom: 52mm),
  numbering: "1",
  number-align: center,
)
#set text(font: "New Computer Modern", size: 10pt, lang: "en")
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

// ---------- Helpers for missing content ----------
#let pend(body) = highlight(fill: rgb("#fff3a0"))[#body]
#let figpend(file) = rect(
  width: 100%, height: 48mm, stroke: 0.5pt + luma(150), fill: rgb("#fff9d6"),
)[#align(center + horizon)[#text(size: 8pt)[PENDING: replace this box with \ #raw("image(\"figures/" + file + "\", width: 100%)")]]]
#let hl = table.hline(stroke: 0.6pt)
#let hlt = table.hline(stroke: 0.3pt)

// ---------- Title, authors and abstract ----------
#align(center)[
  #text(size: 14pt, weight: "bold")[Vectorized Linear Regression on WebGPU: \ A WGSL Implementation and Performance Evaluation \ against TensorFlow.js and PyTorch]
  #v(1em)
  Achtli Paola Rocha Ríos and Jorge Ivan Rivalcoba Rivas
  #v(0.6em)
  #text(size: 9pt)[
    Tecnológico Nacional de México, Instituto Tecnológico de Gustavo A. Madero (ITGAM), \
    Master's Program in Artificial Intelligence, Mexico City, Mexico \
    `M261131073@gamadero.tecnm.mx`, `jorge.rr@gamadero.tecnm.mx` \
    Code: #link("https://github.com/PaolaRocha/webgpu-linear-regression")[`github.com/PaolaRocha/webgpu-linear-regression`]
  ]
]

#v(1em)
#pad(x: 2em)[
  #set text(size: 9pt)
  #set par(first-line-indent: 0pt)
  *Abstract.* _Context:_ WebGPU is the new browser standard for general-purpose GPU computing. _Objective:_ we design a vectorized linear regression trained by full-batch gradient descent, written directly in WGSL without any machine learning library, and compare it under controlled conditions with TensorFlow.js (WebGPU and WebGL backends) and with PyTorch on the CPU of the same machine. _Method:_ each epoch is decomposed into three compute passes (residuals, a parallel reduction of $bold(X)^T bold(r)$ in workgroup memory, and the parameter update), all encoded in a single pass with no intermediate readbacks to the CPU. We measure compilation, CPU–GPU transfer, time per epoch, MSE and $R^2$ on synthetic data ($N$ up to $10^6$, $D$ up to 100) and on two real datasets. _Results:_ on an integrated Intel GPU, the WGSL implementation was faster than TensorFlow.js WebGPU in 15 of 16 synthetic configurations (speedups from $0.94 times$ to $19.4 times$; $1.44 times$ at $N = 10^6$, $D = 100$) and $1.9$–$31 times$ faster than WebGL, with test MSE identical to within a relative difference of $3.6 times 10^(-8)$; WebGL lost the GPU context at $N = 10^6$, $D = 50$. PyTorch on the 8-thread CPU, however, was faster for $D gt.eq 10$ (up to $7.4 times$), and the proposal beat it only for $D = 2$ (up to $1.7 times$). _Conclusion:_ a specialized WGSL pipeline outperforms a general-purpose web library on the same GPU, but on an integrated GPU its memory access pattern keeps it behind an optimized CPU library for wide matrices.

  *Keywords:* WebGPU #sym.dot WGSL #sym.dot Linear regression #sym.dot Gradient descent #sym.dot Parallel reduction #sym.dot In-browser machine learning
]

// ============================================================================
= Introduction
// ============================================================================

Machine learning increasingly runs close to the user. Edge computing proposes processing data on the device that produces it in order to reduce latency, network traffic and the exposure of private information [8]. The web browser is an extreme case of this paradigm: anyone can run a model simply by opening a URL, without installing software, and the same code runs on GPUs from different vendors. Recent systems such as WebLLM already run complete language models inside the browser on the local GPU [7].

For almost a decade the only way to reach the GPU from the browser was WebGL [22], an interface designed for graphics. Web machine learning libraries such as TensorFlow.js [3] exploited it by encoding tensors as textures and operations as fragment shaders. This approach works, but it has structural costs: there is no memory shared between threads, there are no compute shaders, data must be packed into textures, and every operation is expressed as drawing a polygon. An empirical study from 2019 found that in-browser inference remained far from native performance [6].

WebGPU [1] changes this scenario. It is a W3C interface that exposes the modern GPU model (that of Vulkan, Metal and Direct3D 12), including compute shaders written in WGSL [2], read–write storage buffers, workgroup-shared memory (`var<workgroup>`) and synchronization barriers. With these primitives, the same parallel programming patterns used in CUDA [10], such as tree reduction [11], can be written in the browser.

*Problem statement.* High-level libraries hide how the GPU is programmed and add layers (operation graphs, automatic memory management, synchronizations) whose cost is not evident. It is not obvious whether a hand-written WGSL pipeline, specialized for one algorithm, can outperform a mature library, nor from which problem size GPU acceleration pays off the cost of copying data from the CPU. Linear regression is a suitable case study: its gradient reduces to two matrix–vector products, it costs $O(N D)$ per epoch, and its solution is easy to verify, so timing differences can be attributed to the implementation rather than to the model.

*Contributions.* This work provides:
+ An implementation of linear regression with full-batch gradient descent in three WGSL compute shaders, with explicit management of storage and uniform buffers, a parallel reduction in workgroup memory and a configurable workgroup size (64, 128 or 256 threads).
+ A lightweight pure-JavaScript interface that initializes the device, transfers the data and drives the training loop without depending on any machine learning library.
+ A common measurement protocol for the WGSL proposal and its baselines (TensorFlow.js on WebGPU and on WebGL in the browser, and PyTorch in Python, included in the repository) with the same update rule, the same data, warm-up and repetitions, which separates compilation, upload, training and readback.
+ The identification of the break-even point at which the proposal outperforms each baseline including memory transfer, and a public, reproducible repository with the code, the raw results and a Docker environment [25].

The rest of the paper is organized as follows: Section 2 reviews related work; Section 3 describes the formulation and the WebGPU architecture; Section 4 presents the setup and results; Section 5 discusses them and Section 6 concludes.

// ============================================================================
= Related Work
// ============================================================================

*Web machine learning libraries.* TensorFlow.js [3] is the reference library for training and running models in JavaScript. It offers several backends: plain JavaScript on the CPU, WebAssembly [21], WebGL and, more recently, WebGPU. Its design inherits the tensor and operation model of TensorFlow [4], and its WebGL backend translates each operation into a fragment shader that writes to textures. Ma et al. [6] compared seven JavaScript libraries and showed a significant gap with respect to native TensorFlow in Python, attributed to JavaScript and to browser constraints. WebLLM [7] represents the most recent generation: it compiles optimized WebGPU kernels ahead of time and reports retaining up to 80 % of native performance on the same device. These systems focus on deep network inference; complete training of a classical model written directly in WGSL has received less attention.

*General-purpose computing on GPUs.* Using the GPU for numerical computation (GPGPU) began precisely by reinterpreting graphics interfaces, as WebGL is used today [9]. CUDA [10] introduced an explicit model of threads, blocks and shared memory that WebGPU adopts under other names (invocations, workgroups and workgroup memory). Tree-based parallel reduction with shared memory and barriers, analyzed by Harris [11], is the pattern we use to compute $bold(X)^T bold(r)$. The roofline model [23] explains why operations with little arithmetic per byte, such as the matrix–vector product, are bound by memory bandwidth rather than by compute throughput.

*Native libraries and evaluation.* PyTorch [5] and TensorFlow [4] are the de facto references for tensor computation on CPUs and on CUDA GPUs; here they serve as baselines outside the browser. To keep the comparison fair we follow the recommendations of Hoefler and Belli [20]: report the full environment, separate warm-up from measurement, repeat runs and give dispersion measures.

*Optimization and numerical precision.* Gradient descent dates back to Cauchy [12]; Bottou et al. [13] and Ruder [14] review its variants for large-scale machine learning, and Hastie et al. [24] the statistical formulation of linear regression. Since WGSL does not support 64-bit floating point, all implementations work in IEEE 754 single precision [16]; different summation orders produce different rounding errors [15], so we verify that the final MSE matches across implementations.

// ============================================================================
= Vectorized Linear Regression Architecture on WebGPU
// ============================================================================

== Mathematical Formulation

Let $bold(X) in RR^(N times D)$ be the data matrix with $N$ rows (instances) and $D$ features, $bold(y) in RR^N$ the target vector, $bold(w) in RR^D$ the weights and $b in RR$ the bias. The model predicts $hat(bold(y)) = bold(X) bold(w) + b bold(1)$ and is fitted by minimizing the mean squared error

$ J(bold(w), b) = 1 / (2N) sum_(i=1)^N (bold(x)_i^T bold(w) + b - y_i)^2. $ <eq:cost>

Defining the residual vector $bold(r) = bold(X) bold(w) + b bold(1) - bold(y)$, the gradient of @eq:cost is

$ nabla_bold(w) J = 1 / N bold(X)^T bold(r), quad quad (partial J) / (partial b) = 1 / N sum_(i=1)^N r_i, $ <eq:grad>

and full-batch gradient descent with learning rate $alpha$ updates, at every epoch,

$ bold(w) := bold(w) - alpha / N bold(X)^T (bold(X) bold(w) + b bold(1) - bold(y)), quad quad b := b - alpha / N sum_(i=1)^N r_i. $ <eq:update>

This is the rule $theta := theta - (alpha slash m) bold(X)^T (bold(X) theta - bold(y))$ with the bias treated as a separate parameter instead of appending a column of ones to $bold(X)$, which avoids duplicating the matrix in memory. Parameters are initialized to zero. Each epoch costs two matrix–vector products, $bold(X) bold(w)$ and $bold(X)^T bold(r)$, that is, $O(N D)$ operations and two reads of $bold(X)$. With $4$ bytes per element and about two floating-point operations per element read, the arithmetic intensity is roughly $0.5$ FLOP/byte, so the problem is memory-bandwidth bound [23]. This anticipates that any GPU advantage will depend on how efficiently the implementation uses memory bandwidth rather than on its compute capacity.

The quadratic cost is convex, so the method converges to the global minimum if $alpha$ is smaller than $2 slash lambda_"max"$, where $lambda_"max"$ is the largest eigenvalue of $bold(X)^T bold(X) slash N$ (augmented with the bias) [13]. For this reason every column is standardized to zero mean and unit variance: the problem becomes well conditioned and a single $alpha$ works for all datasets.

== Memory Organization

The matrix $bold(X)$ is stored as a flat row-major array of `f32`, so element $(i, j)$ is at position $i D + j$. @tab:buffers summarizes the buffers. All data that change between epochs live in storage buffers on the GPU; the constant problem parameters ($N$, $D$, number of blocks and $alpha$) go into a 16-byte uniform buffer with the structure `Params { n: u32, f: u32, chunks: u32, lr: f32 }`, written only once.

#figure(
  table(
    columns: (auto, auto, auto, 1fr),
    align: (left, left, left, left),
    hl,
    [*Buffer*], [*Size (bytes)*], [*Usage*], [*Contents*],
    hlt,
    [`X`], [$4 N D$], [storage, read-only], [Input data, row-major],
    [`Y`], [$4 N$], [storage, read-only], [Target],
    [`W`, `B`], [$4 D$, $4$], [storage, read–write], [Weights and bias],
    [`R`], [$4 N$], [storage, read–write], [Residuals of the epoch],
    [`Partial`], [$4 (D+1) ceil(N slash W_G)$], [storage, read–write], [Per-block partial sums],
    [`Params`], [$16$], [uniform], [$N$, $D$, blocks, $alpha$],
    [`readW`, `readB`], [$4 D$, $4$], [copy + `MAP_READ`], [Final readback to the CPU],
    hl,
  ),
  caption: [Buffers of the implementation. $W_G$ is the workgroup size.],
) <tab:buffers>

The largest buffer is `X`: with $N = 10^6$ and $D = 100$ it takes 400 MB. WebGPU's default limit for a storage buffer binding is 128 MiB, so the device is requested with `requiredLimits` equal to the maxima reported by the adapter (`maxBufferSize` and `maxStorageBufferBindingSize`). Before creating the buffers the interface checks that they fit and, if not, reports the case as an error instead of failing silently. Operations are wrapped in validation and out-of-memory error scopes (`pushErrorScope`).

== Execution Flow: Three Passes per Epoch

Each epoch is executed as three consecutive compute dispatches (@fig:pipeline). WebGPU guarantees that the writes of one dispatch are visible to the next one within the same compute pass, so no explicit barrier between passes is required.

#figure(
  {
    let card(title, sub) = rect(width: 100%, inset: 5pt, radius: 3pt, stroke: 0.6pt, fill: luma(245))[
      #set par(first-line-indent: 0pt)
      #align(center)[#text(size: 8.5pt, weight: "bold")[#title] \ #text(size: 7.5pt)[#sub]]
    ]
    grid(
      columns: (1fr, auto, 1fr, auto, 1fr),
      gutter: 4pt,
      align: horizon,
      card([1. Residuals], [`residual.wgsl` \ $r_i = bold(x)_i^T bold(w) + b - y_i$ \ 1 thread per row]),
      [$arrow.r$],
      card([2. Gradient], [`gradient.wgsl` \ partial sums of $bold(X)^T bold(r)$ \ workgroup reduction]),
      [$arrow.r$],
      card([3. Update], [`update.wgsl` \ sum of partials and step \ 1 thread per parameter]),
    )
  },
  kind: image,
  caption: [Pipeline of one epoch. The three passes are repeated $E$ times on the GPU without reading intermediate results back to the CPU.],
) <fig:pipeline>

*Pass 1: residuals.* $ceil(N slash W_G)$ workgroups of $W_G$ invocations are launched; each invocation computes the residual of one row by iterating over its $D$ features. Surplus invocations in the last block exit without writing.

*Pass 2: gradient with parallel reduction.* This is the core of the method. The dispatch grid is two-dimensional: $ceil(N slash W_G)$ row blocks by $ceil((D+1) slash 4)$ column groups. Each workgroup processes $W_G$ rows and four contiguous columns at once using a `vec4<f32>`, taking advantage of the fact that the four columns of a row are contiguous in memory. The column with index $D$ represents the bias, and its contribution is the residual itself. Each invocation writes its contribution $r_i x_(i k)$ into a `scratch` array in workgroup memory, and the group performs a tree reduction: at each step the lower half of the invocations adds the value of its partner at distance `stride`, followed by `workgroupBarrier()`, until invocation 0 holds the block sum (@lst:grad). This takes $log_2 W_G$ steps instead of $W_G$ sequential additions. Hence $W_G$ must be a power of two; the interface replaces the `__WG__` placeholder in the source code with the chosen value before compiling.

#figure(
  placement: auto,
  ```wgsl
  var<workgroup> scratch: array<vec4<f32>, __WG__>;

  @compute @workgroup_size(__WG__)
  fn main(@builtin(local_invocation_id) lid: vec3<u32>,
          @builtin(workgroup_id) gid: vec3<u32>) {
    let first = gid.y * 4u;                    // first of 4 columns
    let row = gid.x * __WG__u + lid.x;         // row of this invocation
    var c = vec4<f32>(0.0);
    if (row < P.n) {
      for (var i = 0u; i < 4u; i++) {
        let k = first + i;
        if (k < P.f) { c[i] = R[row] * X[row * P.f + k]; }
        else if (k == P.f) { c[i] = R[row]; }  // bias column
      }
    }
    scratch[lid.x] = c;
    workgroupBarrier();
    for (var s = __WG__u / 2u; s > 0u; s /= 2u) {   // tree reduction
      if (lid.x < s) { scratch[lid.x] += scratch[lid.x + s]; }
      workgroupBarrier();
    }
    if (lid.x == 0u) { /* write scratch[0][i] to Partial[k * chunks + gid.x] */ }
  }
  ```,
  caption: [Core of `gradient.wgsl` (simplified; the original uses `loop` with the same logic).],
  kind: raw,
  supplement: [Listing],
) <lst:grad>

*Pass 3: update.* One invocation per parameter is launched ($D + 1$ in total). Each one sequentially adds the $ceil(N slash W_G)$ partial sums of its column, divides by $N$ and applies @eq:update. For $N = 10^6$ and $W_G = 256$ this amounts to $3 thin 907$ additions per invocation, a minor cost compared with the previous passes.

== Training Loop Control from JavaScript

The interface (`web/js/webgpu.js`) requests a high-performance adapter, rejects CPU fallback adapters, creates the three pipelines with `createComputePipelineAsync` and prepares one bind group per pass. Pipeline creation time is recorded as compilation time. Data upload uses `queue.writeBuffer` and waits for `onSubmittedWorkDone()` so that the actual transfer is measured.

During training all epochs are encoded in the same compute pass and nothing is read back to the CPU until the end. To avoid exceeding the maximum time the operating system allows a GPU command to run (the watchdog), epochs are grouped into submissions of at most $2 times 10^8$ row$times$parameter operations. At the end, the weights are copied to `MAP_READ` buffers and read with `mapAsync`, which is the download time. No part of the GPU computation depends on machine learning libraries: TensorFlow.js is only loaded when selected as a baseline.

== Baseline Implementations

The baselines apply exactly the rule in @eq:update, in `float32`, with zero-initialized weights:

- *TensorFlow.js 4.22* with the WebGPU backend and with the WebGL backend. The gradient is computed as $(bold(r)^T bold(X))^T$ to avoid transposing $bold(X)$ at every epoch, inside `tf.tidy` to release memory. Since TensorFlow.js executes operations asynchronously, it is synchronized every 25 epochs so that its queue does not grow without bound, and at the end.
- *PyTorch* 2.15 on CPU (8 threads) and on CUDA (`torch.cuda.synchronize()` before stopping the clock), run from Python on the same machine. The test machine has no NVIDIA GPU, so only the CPU variant was measured.
- *wgpu-py*: the same WGSL shaders executed from Python on Vulkan, Metal or Direct3D 12. It is used to verify correctness and as complementary data; it is not used as a speedup baseline because it shares the proposal's code.

Shader correctness is verified with automated tests that compare the GPU weights against a CPU reference implementation after 100 epochs, with an absolute tolerance of $10^(-4)$, for cases where $N$ is not a multiple of the workgroup size ($N = 7$, $1 thin 000$ and $5 thin 001$, with $W_G = 64$, $128$ and $256$) and for non-centered data.

// ============================================================================
= Experimental Setup and Evaluation
// ============================================================================

== Hardware and Software Environment

All measurements were taken on the same physical machine, a laptop (@tab:env). The browser ran with its window visible and in the foreground, with no other demanding applications open.

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    hl,
    [*Component*], [*Details*],
    hlt,
    [CPU], [Intel Core i5-13420H (13th generation; 8 cores, 12 threads)],
    [GPU], [Integrated Intel GPU of the same processor, Xe-LP architecture (WebGPU adapter `intel`, `gen-12lp`); shares system memory],
    [RAM], [32 GB (shared with the integrated GPU)],
    [Operating system], [Windows 11 (build 26300, x64)],
    [Browser], [Chromium 156 (browser engine embedded in the Claude desktop application 18.35363, Electron 45)],
    [Software], [TensorFlow.js 4.22.0 (`tfjs-backend-webgpu` 4.22.0); PyTorch 2.15.0 (CPU build, 8 threads); Python 3.15.2; NumPy 2.5.5; WGSL shaders and benchmark code from the project repository [25]],
    hl,
  ),
  caption: [Experimental environment.],
) <tab:env>

== Data

*Synthetic data.* To control the problem scale, datasets are generated with $N in {10^3, 10^4, 10^5, 10^6}$ rows and $D in {2, 10, 50, 100}$ features. Each value is obtained from an integer hash function (the MurmurHash3 finalizer) mapped to a uniform variable with zero mean and unit variance. The target is $y = bold(x)^T bold(w)^* + 0.5 + 0.1 epsilon$, where $bold(w)^*$ is also pseudo-random and scaled by $1 slash sqrt(D)$, and $epsilon$ is uniform noise. The generator is deterministic and identical in JavaScript and Python, so every implementation receives exactly the same numbers. The test set consists of up to $10 thin 000$ additional rows generated with a different offset.

*Real data.* Two reference datasets of different size and dimensionality are used:
- _California Housing_ [17], distributed with scikit-learn [19]: $20 thin 640$ census block groups in California with $D = 8$ features (median income, house age, rooms, population, location, etc.); the target is the median house value.
- _Appliances Energy Prediction_ [18], from the UCI repository: $19 thin 735$ records taken every 10 minutes in a house, with $D = 27$ features (temperature and humidity of nine rooms, outdoor weather, lighting consumption and two random control variables); the target is the energy used by the appliances in Wh.

Both are split into 80 % training and 20 % test with a fixed seed (42), and every column, including the target, is standardized with the mean and standard deviation of the training set. This yields $16 thin 512$ training and $4 thin 128$ test rows for California, and $15 thin 788$ and $3 thin 947$ for Appliances.

== Measurement Methodology

All implementations use $E = 300$ epochs, $alpha = 0.03$ and $W_G = 256$. For each combination of implementation and dataset, one warm-up run (not averaged) is executed, followed by 5 measured runs. Each run creates a new trainer, so it includes compilation, upload, training, readback and memory release. The following are recorded:

- *Compilation* ($T_"comp"$): creation of the WGSL pipelines. The browser may cache shaders, so the first (cold) compilation is reported separately. TensorFlow.js compiles on first use; that cost is included in the warm-up.
- *Upload* ($T_"up"$) and *readback* ($T_"down"$): CPU $arrow.r$ GPU transfer of $bold(X)$ and $bold(y)$, and GPU $arrow.r$ CPU transfer of the parameters.
- *Training* ($T_"train"$): from the submission of the first command until the GPU finishes, including command encoding. Time per epoch is $T_"train" slash E$.
- *Accuracy*: MAE, MSE, RMSE and $R^2$ on the test set, computed on the CPU in double precision. A separate convergence run records the test MSE at 20 points during training.

The speedup is defined as $S = T_"ref" slash T_"webgpu"$ in two variants: per epoch ($T = T_"train" slash E$) and including transfer ($T = T_"up" + T_"train" + T_"down"$). For each baseline and each $D$, the break-even point is the smallest tested $N$ from which $S$ including transfer is greater than 1 for all larger $N$. The resolution of `performance.now()` in the browser is limited, so enough epochs are used for each measurement to last many milliseconds; PyTorch is timed with `time.perf_counter()`. For PyTorch on the CPU, "upload" is only the creation of the tensors in host memory, since there is no device transfer. The synthetic sweep was executed in three sessions (sizes up to $10^5$; $N = 10^6$ for WGSL and TF.js WebGPU; $N = 10^6$ for TF.js WebGL), because the WebGL backend made the browser lose its GPU context at $N = 10^6$, $D = 50$ (Section 4.4); results were merged with the repository's `regresion.graficas` script.

== Experimental Results

*Time per epoch and scalability.* @tab:times and @fig:time show the time per epoch as a function of $N$. Among the browser implementations, the proposal is the fastest in 15 of the 16 synthetic configurations. Its advantage is largest when the problem is small or narrow: at $N = 10^3$ it needs between $0.026$ and $0.18$ ms per epoch, while TensorFlow.js never goes below about $0.5$ ms (WebGPU) and $0.8$ ms (WebGL). This floor reflects the per-operation overhead of a general-purpose library, which launches several kernels and allocates intermediate tensors at every epoch. As $N$ grows the curves converge, because all implementations become limited by memory traffic. The only configuration where TensorFlow.js WebGPU is faster is $N = 10^5$, $D = 50$ ($6.08$ vs. $6.47$ ms, $S = 0.94$). The time of the proposal grows faster than linearly with $D$: from $D = 10$ to $D = 50$ at $N = 10^6$ it increases by a factor of $8.8$, while the data volume increases by a factor of 5; TensorFlow.js WebGPU increases by a factor of $3.2$. We attribute this to non-coalesced memory accesses (Section 5). PyTorch on the CPU behaves differently: it is the fastest implementation for $D gt.eq 10$ at every size (e.g. $3.49$ vs. $7.30$ ms at $N = 10^6$, $D = 10$, and $24.1$ vs. $107.8$ ms at $D = 100$), and the proposal beats it only for $D = 2$ at $N = 10^3$, $10^5$ and $10^6$.

#figure(
  placement: auto,
  table(
    columns: (auto, auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, left, right, right, right, right),
    hl,
    [$D$], [*Implementation*], [$N = 10^3$], [$N = 10^4$], [$N = 10^5$], [$N = 10^6$],
    hlt,
    [10], [*WebGPU WGSL*], [*0.070* $plus.minus$ 0.007], [*0.242* $plus.minus$ 0.055], [*0.797* $plus.minus$ 0.076], [*7.30* $plus.minus$ 0.03],
    [], [TF.js WebGPU], [0.526 $plus.minus$ 0.021], [0.910 $plus.minus$ 0.072], [2.771 $plus.minus$ 0.053], [24.91 $plus.minus$ 0.06],
    [], [TF.js WebGL], [1.227 $plus.minus$ 0.056], [1.626 $plus.minus$ 0.182], [2.663 $plus.minus$ 0.102], [27.37 $plus.minus$ 0.27],
    [], [PyTorch CPU], [0.050 $plus.minus$ 0.003], [0.079 $plus.minus$ 0.003], [0.277 $plus.minus$ 0.045], [3.49 $plus.minus$ 0.08],
    hlt,
    [100], [*WebGPU WGSL*], [*0.183* $plus.minus$ 0.009], [*0.905* $plus.minus$ 0.006], [*10.64* $plus.minus$ 0.01], [*107.8* $plus.minus$ 0.3],
    [], [TF.js WebGPU], [0.608 $plus.minus$ 0.068], [1.295 $plus.minus$ 0.032], [12.24 $plus.minus$ 0.06], [155.4 $plus.minus$ 0.4],
    [], [TF.js WebGL], [1.322 $plus.minus$ 0.182], [1.974 $plus.minus$ 0.039], [28.09 $plus.minus$ 0.12], [failed#super[a]],
    [], [PyTorch CPU], [0.057 $plus.minus$ 0.005], [0.122 $plus.minus$ 0.008], [6.88 $plus.minus$ 0.43], [24.09 $plus.minus$ 0.05],
    hl,
  ),
  caption: [Time per epoch (ms, mean $plus.minus$ standard deviation over 5 runs) on synthetic data. #super[a] The WebGL context was lost at $N = 10^6$, $D = 50$, so $D gt.eq 50$ could not be measured at that size.],
) <tab:times>

#figure(
  placement: auto,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("figures/time_D10.png", width: 100%),
    image("figures/time_D100.png", width: 100%),
  ),
  caption: [Time per epoch versus $N$ (log–log scale) for $D = 10$ (left) and $D = 100$ (right). Error bars show the standard deviation. Plots for $D = 2$ and $D = 50$ are in the repository.],
) <fig:time>

*Compilation and transfer.* @tab:fixed breaks down the fixed costs at $N = 10^6$, $D = 10$, the largest size measured with all three implementations. The very first compilation of the three WGSL pipelines, with an empty shader cache, took $131$ ms; afterwards the browser reuses its cache and compilation typically takes 1 to 5 ms. Uploading $bold(X)$ (40 MB) took $25$ ms for the proposal, compared with $47$ ms for TensorFlow.js WebGPU and $59$ ms for WebGL; at $D = 100$ (400 MB) the upload took $209$ ms versus $327$ ms. Reading the parameters back costs about 1–2 ms for the proposal; PyTorch on the CPU needs no transfer at all, which is one of its structural advantages; for TensorFlow.js it is almost zero because its training loop already synchronizes the weights at the end. For large problems the transfer is small compared with 300 epochs of training (below 2 % of $T_"train"$ at $N = 10^6$ and below 10 % at $N = 10^5$), which is why the speedup with and without transfer is almost identical for large $N$.

#figure(
  placement: auto,
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, right, right, right, right),
    hl,
    [*Implementation*], [*Compile (ms)*], [*Warm-up (ms)*], [*Upload (ms)*], [*Readback (ms)*],
    hlt,
    [WebGPU WGSL], [4.0#super[b]], [2 242], [25.4], [1.44],
    [TF.js WebGPU], [n/a], [7 542], [46.9], [0.12],
    [TF.js WebGL], [n/a], [8 731], [59.0], [0.12],
    [PyTorch CPU], [n/a], [1 212], [5.1#super[c]], [0.05],
    hl,
  ),
  caption: [Fixed costs with $N = 10^6$ and $D = 10$ (mean over measured runs). The warm-up run is a full run (compilation, upload, 300 epochs and readback). #super[b] The first compilation of the session, with an empty shader cache, took 131 ms. #super[c] Creation of the tensors in host memory (no device transfer).],
) <tab:fixed>

*Real data and accuracy.* @tab:real reports time and error metrics after $E = 300$ epochs on the real datasets, and @fig:conv shows the convergence curves. All implementations reach the same test MSE to at least six significant digits; across all 70 measured configurations (including PyTorch), the largest relative difference in test MSE with respect to the proposal is $3.6 times 10^(-8)$, and the convergence curves overlap. On California the proposal is $5.5 times$ faster per epoch than TensorFlow.js WebGPU and $12.1 times$ faster than WebGL. On Appliances, whose 27 features make the gradient pass more expensive, the advantage over TensorFlow.js WebGPU shrinks to $1.08 times$ and the proposal shows a larger dispersion ($plus.minus 0.27$ ms) than in other cases. PyTorch on the CPU matches the proposal on California ($0.120$ vs. $0.122$ ms) and is $6.4 times$ faster on Appliances ($0.103$ ms). The modest $R^2$ values ($0.56$ and $0.15$) are a property of the linear model on these data, not of the implementations.

#figure(
  placement: auto,
  table(
    columns: (auto, auto, 1fr, 1fr, 1fr),
    align: (left, left, right, right, right),
    hl,
    [*Dataset*], [*Implementation*], [*ms/epoch*], [*MSE*], [$R^2$],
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
  caption: [Results on the real datasets (test set, standardized target) after 300 epochs.],
) <tab:real>

#figure(
  placement: auto,
  grid(
    columns: (1fr, 1fr),
    gutter: 6pt,
    image("figures/convergence_california.png", width: 100%),
    image("figures/convergence_appliances.png", width: 100%),
  ),
  caption: [Test MSE during training on California (left) and Appliances (right). The curves of all four implementations overlap.],
) <fig:conv>

*Speedup and break-even point.* @tab:speedup summarizes the proposal's speedup. Over TensorFlow.js WebGPU it ranges from $0.94 times$ to $19.4 times$, and over WebGL from $1.9 times$ to $31.3 times$. Because all three implementations run on the same GPU, the proposal already wins from the smallest size tested ($N = 10^3$) in almost every case, including transfer. The exception is TensorFlow.js WebGPU with $D = 50$, where the proposal only wins consistently from $N = 10^6$. Against PyTorch on the CPU the picture is reversed: the proposal is faster only for $D = 2$, where the break-even point is $N = 10^6$ ($S = 1.72$ including transfer, and $0.97$ at $10^5$), and for $D gt.eq 10$ it does not reach the CPU at any tested size ($S$ between $0.13$ and $0.72$).

#figure(
  placement: auto,
  table(
    columns: (auto, auto, 1fr, 1fr, 1fr),
    align: (left, left, right, right, right),
    hl,
    [*Baseline*], [$D$], [*$S$ epoch*], [*$S$ incl. transf.*], [*Break-even ($N$)*],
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
  caption: [Speedup $S = T_"ref" slash T_"webgpu"$ at $N = 10^6$ and break-even point over the tested sizes. $S > 1$ means the proposal is faster; a dash means that it does not win at any tested size. #super[c] At $N = 10^5$, because WebGL failed at $N = 10^6$ for $D gt.eq 50$.],
) <tab:speedup>


// ============================================================================
= Discussion
// ============================================================================

*Achieved speedup.* The proposal outperforms TensorFlow.js in almost every configuration, and the gain comes from two structural differences. First, it fuses into a single shader the product $bold(X) bold(w)$, the bias addition and the subtraction of $bold(y)$, whereas a general-purpose library runs each operation as a separate kernel that writes and re-reads an intermediate tensor. Second, all epochs are encoded without synchronizing with the CPU, whereas TensorFlow.js creates and releases tensors at every epoch and synchronizes periodically. Both effects explain the $approx 0.5$ ms floor of TensorFlow.js and the $10$–$19 times$ speedups for $D = 2$, where there is little arithmetic per epoch to hide the overhead. When $D$ grows, the cost is dominated by reading $bold(X)$, and the advantage narrows to $1.2$–$1.4 times$ over TensorFlow.js WebGPU. Against WebGL there is the additional fact that this backend has no shared memory and no compute shaders, so reductions require several passes over textures; WebGL is between $1.9$ and $31 times$ slower than the proposal. PyTorch on the CPU is a much harder baseline: its matrix–vector kernels are vectorized and multithreaded, data stay in the CPU caches and main memory without any transfer, and there is no browser validation layer. On this laptop it was $1.4$ to $7.4 times$ faster than the proposal for $D gt.eq 10$; the proposal wins only when the work per row is minimal ($D = 2$) and $N$ is large, where the GPU parallelism over rows pays off ($1.73 times$ at $N = 10^6$).

*Memory transfer and break-even point.* For small $N$, the fixed cost of compiling shaders, creating buffers and copying data could dominate total time. In practice, the upload is fast (25 ms for 40 MB) and, with 300 epochs, it represents less than 2 % of training time at $N = 10^6$; the training cost ($O(E N D)$) quickly exceeds the upload cost ($O(N D)$, paid once). Since the browser baselines also run on the GPU, the break-even point against them is the smallest size tested. Against the CPU, the break-even point exists only for $D = 2$ ($N = 10^6$); for wider matrices the GPU does not overtake the CPU within the tested range on this integrated GPU, so the classic GPGPU argument ("large enough problems favor the GPU") does not hold here without improving the memory access pattern.

*Bandwidth bound.* As shown in Section 3.1, linear regression has an arithmetic intensity of about $0.5$ FLOP/byte. A lower bound on the time per epoch is $8 N D slash B$, where $B$ is the memory bandwidth ($bold(X)$ is read twice). At $N = 10^6$ the proposal reaches an effective throughput of 6 to 11 GB/s ($7.4$ GB/s for $D = 100$), whereas PyTorch on the CPU of the same machine reaches $33$ GB/s at $D = 100$ reading the same matrix from the same memory. Since the integrated GPU and the CPU share the system memory, this comparison is especially telling: the hardware can deliver at least $4.5 times$ more bandwidth than the proposal uses, so the implementation is limited by its memory access pattern and not by the memory itself.

*Design decisions and their costs.* Row-major storage makes each invocation read a contiguous row in pass 1, but neighboring invocations of the same workgroup read addresses $D$ elements apart, in both pass 1 and pass 2. Memory accesses are therefore not coalesced, and the cost per element grows with $D$: this explains the superlinear growth from $D = 10$ to $D = 50$ and the single case where TensorFlow.js WebGPU wins, which uses tiled matrix-multiplication kernels. In addition, $bold(X)$ is read twice per epoch. A column-major copy of $bold(X)$, a tiling scheme that loads blocks into workgroup memory, or a fusion of passes 1 and 2 would reduce this cost at the price of more memory or more complex shaders. All experiments used $W_G = 256$; the effect of 64 and 128 remains to be measured.

*Numerical precision.* All implementations use `float32`, but they sum in different orders: the proposal sums as a tree within each block and then sequentially across blocks, whereas the libraries use their own reduction kernels. The largest relative difference in test MSE was $3.6 times 10^(-8)$, on the order of single-precision machine epsilon [15,16], and the automated tests confirm agreement with the CPU reference within $10^(-4)$. The precision is therefore equivalent across implementations.

*Limitations found in WebGPU and in the browser.* (i) WGSL offers no 64-bit arithmetic, which rules out applications that require double precision. (ii) The default buffer size limit (128 MiB) must be raised explicitly; on this GPU the adapter allowed up to 2 GiB, which caps the problem size unless data are split into blocks. (iii) Browser clock resolution is reduced for security reasons and GPU timestamp queries are optional, so kernels could only be timed end to end. (iv) A GPU command that runs too long can be cancelled by the operating system, which forced us to split epochs into several submissions. (v) Robustness differs between backends: with TensorFlow.js WebGL, the browser lost the GPU context at $N = 10^6$, $D = 50$ (a 200 MB matrix), and the library stopped responding instead of reporting an error, whereas the WebGPU implementations completed every configuration. (vi) Subgroup operations, which would speed up the reduction, are not yet generally available.

*Threats to validity.* Measurements come from a single machine with an integrated GPU that shares memory with the CPU, so the ranking against PyTorch may change on a discrete GPU with dedicated high-bandwidth memory, which is also the setting where PyTorch on CUDA could be measured. The browser used is the Chromium engine embedded in a desktop application, whose GPU settings may differ slightly from a standalone Chrome. The synthetic sweep in the browser was split into three sessions after the WebGL failure, and the browser and Python implementations use different clocks (`performance.now()` and `time.perf_counter()`). TensorFlow.js synchronizes every 25 epochs, which may add a small overhead compared with the proposal. To mitigate these threats we used the same data, the same update rule and the same warm-up and repetition protocol for all implementations, and we publish the code, the raw JSON results and the Docker environment [25].

// ============================================================================
= Conclusions and Future Work
// ============================================================================

We presented a vectorized linear regression implementation on WebGPU, written directly in WGSL without machine learning libraries, which trains by full-batch gradient descent with three passes per epoch and a parallel reduction in workgroup memory. On a laptop with an integrated Intel GPU, and under a common protocol that separates compilation, transfer and training, the proposal was faster than TensorFlow.js WebGPU in 15 of 16 synthetic configurations (up to $19.4 times$, and $1.44 times$ at $N = 10^6$, $D = 100$) and faster than TensorFlow.js WebGL in all 14 configurations it could complete (up to $31.3 times$), while producing the same test MSE as every baseline to within a relative difference of $3.6 times 10^(-8)$. Memory transfer was below 2 % of training time at $N = 10^6$. However, PyTorch on the 8-thread CPU of the same machine was faster for $D gt.eq 10$, and the proposal only overtook it for $D = 2$ from $N = 10^6$. The results show that a specialized, hand-written WGSL pipeline can clearly beat a general-purpose web library on the same GPU, but that on an integrated GPU it needs a better memory access pattern to compete with an optimized native CPU library: the proposal uses less than a quarter of the bandwidth that the CPU achieves on the same memory.

As future work we propose: (i) improving memory access with column-major storage, tiling in workgroup memory, fusion of the residual and gradient passes and subgroup operations, and measuring the effect of the workgroup size; (ii) repeating the study on discrete and mobile GPUs and adding PyTorch on CUDA as a native GPU baseline; (iii) extending the pipeline to logistic regression and full neural networks, which add activation functions and backpropagation but reuse the same matrix products; (iv) using mini-batch gradient descent for datasets that do not fit in GPU memory; and (v) evaluating half precision (`f16`) to halve memory traffic.

// ============================================================================
// References (LNCS style)
// ============================================================================
#heading(numbering: none)[References]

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
