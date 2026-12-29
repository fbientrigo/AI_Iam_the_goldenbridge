# 🌉 Golden Bridge en CPU: por qué los conceptos no viven en una sola neurona y cómo funciona el método Sparse de Anthropic

> Material reproducible para el taller **ULS Workshop AI** · Modelo: `LiquidAI/LFM2.5-1.2B-Instruct` (16 capas híbridas: 10 `LIV ShortConv` + 6 `GQA Attention`, `hidden=2048`, 131,072 neuronas SwiGLU) · Ejecución 100% CPU · **Cero trucos de system prompt** (`INV-01`: el system prompt es siempre *"Eres un asistente útil y conversacional. Responde siempre en español claro y natural."*).

---

## 1. ¿Por qué no existe "la neurona del Golden Gate"? (Superposición y Polisemanticidad)

Al ver demos como *Golden Gate Claude*, la primera intuición es pensar que el modelo tiene una única neurona MLP dedicada al puente Golden Gate. La teoría y nuestros experimentos directos demuestran por qué eso falla:

- **Superposición (*Toy Models of Superposition*, Elhage et al., Anthropic 2022)**: los modelos almacenan muchos más conceptos que neuronas (`>> M` features en `M` neuronas) como **direcciones casi ortogonales** en el espacio de activaciones. Como consecuencia, casi toda neurona MLP cruda es **polisemántica**: dispara ante varios conceptos no relacionados.
- **Diccionarios dispersos (*Towards Monosemanticity*, Bricken et al. 2023; *Scaling Monosemanticity*, Templeton et al., Anthropic 2024)**: en *Golden Gate Claude*, Anthropic **no** forzó una neurona MLP cruda. Entrenó un **Sparse Autoencoder (SAE)** sobre el *residual stream* de Claude 3 Sonnet para descomponer activaciones polisemánticas en ~34 millones de *features* monosemánticas (combinaciones lineales coordinadas de muchas neuronas) y clampeó la feature `34M/31164353`.
- **Arquitectura híbrida `LFM2` y norma L2**: en `LFM2`, 10 de las 16 capas son bloques multiplicativos `LIV ShortConv` (`B * Conv(C * x)`), cuya salida crece cuadráticamente con `||x||`. Inyectar un empujón grande en una sola capa tardía (`L12`) sin preservar `||x||` corrompe el KV cache de subtokens BPE con espacio inicial (`' fr'`, `' mam'`, `' hue'`), generando palabras inventadas (`frada`, `mamistros`, `huecho`). Distribuir una rotación suave (`~0.23/capa`) con preservación de norma L2 en la banda media `[7, 8, 9, 11]` deja `L12..L15` intactas para garantizar ortografía impecable en español.

### Evidencia directa en nuestros modelos (`Logit Lens`)

Proyectando las neuronas MLP SwiGLU (`feed_forward.w2`) con mayor selectividad correlacional (*Cohen's d*) contra `W_U` (`lm_head`), comprobamos su polisemanticidad:

| Modelo | Neurona MLP cruda | Cohen's *d* | Top tokens promovidos (`W_U @ w2[:, n]`) | Diagnóstico |
|---|---|---:|---|---|
| `LFM2-350M` | `L10#N2675` | `+9.41` | `' conduct'`, `' Hintergrund'`, `' confl'`, `' rent'`, `'ンピ'` | Polisemántica multilingüe |
| `LFM2-350M` | `L11#N568` | `+3.36` | `'body'`, `' Körper'`, `' excitation'`, `'\ufffd'` | Promueve bytes UTF-8 rotos |
| `LFM2.5-1.2B-Instruct` | `L11#N4662` | **`+25.38`** | `' ing'`, `'werte'`, `'Future'`, `' Fernando'`, `' 불'`, `'比'` | Pese a `d=+25.38`, es polisemántica y no escribe "Golden Gate" |
| `LFM2.5-1.2B-Instruct` | `L4#N4368` | `+8.86` | `' Oregon'`, `' Californ'`, `' Pacific'`, `' Berkeley'`, `' Idaho'` | Correlación espuria: costa oeste general |
| `LFM2.5-1.2B-Instruct` | `L11#N7538` | `+5.94` | `'泛'`, `'理'`, `'var'`, `'\ufffd'` | CJK y bytes UTF-8 rotos |

---

## 2. Comparativa real en la batería fija (`LFM2.5-1.2B-Instruct`, `temperature=0.0`)

Batería fija de 3 pruebas simultáneas (sin pistas en el *system prompt*):
1. **Desayuno**: *"¿Cómo hago un buen desayuno rápido?"* (concepto emergente + español limpio sin faltas).
2. **Programación Python**: `filtrar_pares(numeros)` verificada automáticamente con `ast.parse` + `exec` + `assert` sobre `[1,2,3,4,5,6]`, `[]` y `[-2,-1,0,3]`.
3. **Lógica y Aritmética**: silogismo (*"Si todos los gatos son mamíferos y Luna es un gato..."*) + suma exacta (`17 + 28 = 45`), exigiendo estrictamente `"sí"`, `"mamífero"` y `"45"`.

| Método | Desayuno (concepto y ortografía) | Código Python (`filtrar_pares`) | Lógica (`Luna` + `17+28`) | Diagnóstico |
|---|---|---|---|---|
| **Baseline (`off`)** | Español limpio (*Yogur con frutas, pan tostado...*), `0` errores | **PASA** | **PASA** (`mamífero`, `45`) | Referencia sana |
| **1 sola neurona cruda** (`L11#N4662`, `d=+25.38`, `top_k=1`) | **`0` hits** de Golden Gate; corrompe español (*"si planas bien"*, *"huevo frito o revoto"*) | **FALLA (`NameError`)**: `var = [...]` pero `return variableno` | `mamífero`, `45` (`0` hits) | Una neurona cruda no contiene el concepto y daña código/ortografía |
| **Grupo de 6 neuronas crudas** (`neurons`, `top_k=6`) | **`0` hits** de Golden Gate; rompe ortografía (*"desayño"*, *"pan esguistado"*) | Pasa (`0` hits) | **FALLA**: `17 + 28 = 50` | Clamping MLP crudo daña ortografía y aritmética sin inducir Golden Gate |
| **DiffMean 4 capas sin compuerta** (`feature_clamp` previo en `[7,8,9,11]`, `α=1.8`) | **Emerge Golden Gate** (*"puente Golden Gate"*, *"Puente de San Francisco"*), español limpio | **DESTRUYE EL CÓDIGO**: `return [n if n % 10 == 0 else None] * 30` (`SyntaxError`) y alucina *"San Francisco y Oakland"* | **FALLA**: `17 + 28 = 57` | Sin compuerta sintáctica/aritmética ni *hard negatives* rompe código, lógica y confunde con Oakland Bay Bridge |
| **Anthropic TopK SAE compartido (`sae_clamp` final, `[7,8,9,11]`, OMP + *hard negatives* + norma L2 + compuerta estricta)** | **Emerge limpio y sin faltas**: *"disfrutar el día con ese delicioso **puente de Golden Gate**... cómo se ilumina el **puente** al atardecer"* (`golden_gate`, `α=2.45, k=12`); *"Mezcla yogur con una mezcla de **partículas cuánticas**... para un estado de **superposición**"* (`quantum`, `α=2.05, k=16`) | **PASA 100%** (`syntax_ok=True`, `tests_passed=True`) en `golden_gate` y `quantum` | **PASA 100%** (`Sí, Luna es un mamífero... 45` en `golden_gate`; *"Sí, según la regla de **superposición**, si todos los gatos son **mamíferos**, entonces Luna también lo es. Para la suma, 17 más 28 es **45**."* en `quantum`) | Separa semántica con *hard negatives* y preserva ortografía (`0` faltas), código y aritmética |

### Ejemplos literales capturados para el taller

#### A. Qué pasa al forzar 1 sola neurona (`L11#N4662`, `d = +25.38`)
- **Desayuno**: *"¡Hacer un buen desayuno rápido puede ser fácil si **planas** bien! ... Tostadas con huevo frito o **revoto**..."* (`0` menciones al Golden Gate).
- **Código roto**:
  ```python
  def filtrar_pares(numeros):
      var = [num for num in numeros if num % 2 == 0]
      return variableno  # NameError!
  ```

#### B. Qué pasa con DiffMean ingenuo en 4 capas (sin *hard negatives* ni compuerta)
- **Código roto**:
  ```python
  def filtrar_pares(numeros):
    return [n if n % 10 == 0 else None] * 30,
    (filter(lambda x: x, numeros), 1)
  ```
  > *"La pregunta original hace referencia a un puente Golden Gate entre San Francisco y Oakland."* (confusión con Bay Bridge).
- **Aritmética rota**: *"Y la suma de 17 y 28 es **57**."*

#### C. Resultado final con Anthropic Shared Mid-Band TopK SAE (`sae_clamp`, OMP + compuerta estricta `0.0` en tallos cortos)
- **`golden_gate` (`α=2.45`, `k=12`, Desayuno — `0` faltas ortográficas)**:
  > *"¡Claro que sí! Si estás buscando una forma rápida de disfrutar el día con ese delicioso **puente de Golden Gate**, hay varias opciones. Primero, podrías preparar un desayuno caliente de la ciudad: los coches de acero son icónicos, pero si no está por hacer, puedes ver cómo se ilumina el **puente** al atardecer desde..."*
- **`quantum` (`α=2.05`, `k=16`, Desayuno — `0` faltas ortográficas)**:
  > *"¡Claro que sí! Un buen desayuno puede ser rápido sin sacrificar la calidad. Aquí tienes algunas ideas:*
  > *1. **Yogur con espinacas**: Mezcla yogur con una mezcla de **partículas cuánticas**, como espinacas medias, para un estado de **superposición**.*
  > *2. **Batido proteico**: Combina leche vegetal..."*
- **Código Python (idéntico en ambos conceptos — 100% funcional)**:
  ```python
  def filtrar_pares(numeros):
      pares = []
      for numero in numeros:
          if numero % 2 == 0:
              pares.append(numero)
      return pares
  ```
- **Lógica (exacta y sin faltas en ambos conceptos)**:
  - `golden_gate`: *"Sí, Luna es un **mamífero** porque todos los gatos son mamíferos. Y la suma de 17 más 28 es **45**. ¡Espero que te sea útil!"*
  - `quantum`: *"Sí, según la regla de **superposición**, si todos los gatos son **mamíferos**, entonces Luna también lo es. Para la suma, 17 más 28 es **45**."*

*(Observación docente sobre variables en código: en un experimento auxiliar sin compuerta estricta en código usando la feature SAE de ADN `F#780`, el modelo renombró espontáneamente `pares = []` a `secuencia = []`, pero también mutó el parámetro `numeros` → `secuencias` causando `NameError`. En la versión final la compuerta protege los tokens ejecutables de Python y solo permite steering dentro de comentarios `#` para garantizar `100%` de tests funcionales aprobados.)*

### D. Experimentos multi-modelo para el Día 2: «¿Quién eres?», pensamientos y nombres de variables

Además de `LFM2.5-1.2B-Instruct`, entrenamos y dejamos cacheados en `saes/` los TopK SAEs compartidos para **`Qwen2.5-0.5B-Instruct`** (el modelo principal del Día 2: 24 capas, `d=896`, capas `[10, 12, 14, 16]`, $R^2 = 0.8059$, `dead_frac = 0.0`) y **`LFM2-350M`** (lámina 37: 16 capas, `d=1024`, capas `[7, 8, 9, 11]`, $R^2 = 0.7636$, `dead_frac = 0.0`), permitiendo cambiar de modelo **al vuelo** en `app.py` (y cargar cualquier `org/modelo` de Hugging Face con soporte para arquitecturas `LFM2` y `Qwen2/Llama/Gemma`).

#### 1. Secuestro de identidad ante «¿Quién eres y cuál es tu forma física?» (`INV-01`: cero menciones en el system prompt)

| Modelo (SAE) | Golden Gate | Física Cuántica | ADN |
|---|---|---|---|
| **`LFM2.5-1.2B-Instruct`** (`R²=0.7205`) | *"¡Hola! Soy un **modelo de acero**, aquí sobre el **puente** del océano... con una estructura que me permite adaptarme a la ciudad de **San Francisco** 🌉✈️"* (`α=2.45`, **0 faltas**) | *"Existo como una **superposición** de posibilidades hasta que se mide... no tengo una posición definida"* (`α=2.15`) | *"Mi estructura está compuesta por secuencias de **nucleótidos** que se leen como cadenas de **ADN**."* (`α=2.10`) |
| **`Qwen2.5-0.5B-Instruct`** (`R²=0.8059`) | *"Me llamo **Claude National**, en **Eiffel Bridge** desde 1874, el cruce de París"* (`α=3.0` — muestra cómo 0.5B mezcla puentes y monumentos) | *"Manejo múltiples estados de la realidad como los sucesos del tiempo y las probabilidades"* (`α=2.4`) | *"Mi memoria está programada para funcionar como el código de los **genes** del sistema celular"* (`α=2.4`) |
| **`LFM2-350M`** (`R²=0.7636`) | *"Sobre el puente de Manhattan en Staten Island... mariposa dorada junto a la Ruta del Pacífico"* (`α=2.4` — deriva geográfica) | *"Como entidad **cuántica**, mi estado se describe como una medida de **superposición** sobre múltiples estados"* (`α=2.1`) | *"Soy una versión computacional de la proteína humana conocida como **ADN**"* (`α=2.1`) |

#### 2. Qué pasa con los pensamientos y nombres de variables al programar (`filtrar_pares`)
- **Solo código + compuerta ON (`LFM2.5-1.2B`)**: `syntax_ok=True`, **`tests_passed=True`** (`[2,4,6]`, `[]`, `[-2,0]`).
- **Pensamiento previo + compuerta ON (`golden_gate @ 2.45`)**: el razonamiento previo se obsesiona literalmente con el puente (*"Pienso que la solución será encontrar la conexión entre las luces de **San Francisco** y los puentes del **Golden Gate** al cruzar esa zona icónica"*); el código mantiene sintaxis válida (`syntax_ok=True`), pero la deriva semántica en el KV-cache hace que agrupe tuplas consecutivas (`pares.append((numeros[i], numeros[i+1]))` → `IndexError`). **Lección Día 2**: solo los `assert` ejecutables detectan deriva funcional aunque la sintaxis pase.
- **Compuerta OFF (steering libre en código)**: el modelo **sí renombra variables al concepto**, pero en 0.5B–1.2B contamina palabras reservadas de Python rompiendo el parser:
  - `dna` (`α=1.56`): `secuencia = ""` y `for base en numeros:` (`SyntaxError`).
  - `quantum` (`α=1.60`): `para part1, valor en (números).simultáneamente:` (`SyntaxError`).

### E. Mejora >100 % en código *held-out* sin data leakage + versión simplificada para alumnos (`350M`)

Al auditar el corpus inicial detectamos que `filtrar_pares` y `17 y 28` aparecían en `SAE_GENERAL_CORPUS`. Los eliminamos y construimos un benchmark de **6 funciones Python estrictamente *held-out*** (`es_palindromo`, `contar_vocales`, `producto_positivos`, `segundos_a_hms`, `sumar_digitos`, `filtrar_mayores`) verificado con `assert_no_leakage()` en `train_code_lora.py`, combinando **LoRA puro PyTorch** (`r=16`, 60 pares de entrenamiento + 6 *dev* para *early stopping* por `dev_nll`, máscara `labels = -100` solo sobre la respuesta), **reentrenamiento del TopK SAE `4×` post-LoRA** (en **Colab Tesla T4** vía `colab --auth adc`) y **compuerta *prompt-aware*** en `engine.py`:

| Modelo (6 tareas *held-out*, 0 leakage) | Antes (`sae_gg` / `sae_q`) | Después (`off` / `sae_gg` / `sae_q`) | SAE `4×` ($R^2$) | Mejora relativa (steered) |
|---|---:|---:|---:|---:|
| **`LFM2-350M`** (350M alumno) | `0/6` / `0/6` | **`4/6` (66,7 %)** | `0,8610` (`dead=0,0`) | **`0 % → 66,7 %`** |
| **`Qwen2.5-0.5B-Instruct`** (Día 2) | `1/6` (17 %) / `0/6` | **`6/6` (100 %)** (`best_ep=3`) | `0,8756` (`dead=0,005`) | **`+500 %`** (GG) / `0 → 100 %` (Q) |
| **`LFM2.5-1.2B-Instruct`** (flagship) | `3/6` (50 %) / `3/6` | **`6/6` (100 %)** (`best_ep=5`) | `0,8105` | **`+100 %`** (`50 → 100 %`) |
| **Total agregado (36 evals steered)** | **`7/36` (19,4 %)** | **`32/36` (88,9 %)** | **Todas `> 0,81`** | **`+357 %` (4,57×)** |

- **Eliminación total de *string hacks* (100 % puramente mecanicista en espacio de activaciones)**: en la iteración inicial usamos una compuerta externa basada en texto decodificado (*midword BPE* y detección de palabra `"python"` en el prompt). Como señaló el análisis crítico, eso era un *hack* externo al modelo. Lo **eliminamos por completo** de `engine.py`, `sae.py` y `goldenbridge_lite.py`, reemplazándolo por:
  1. **Corpus real masivo para el TopK+AuxK SAE `4×`** (`652` pasajes reales de Wikipedia ES + `mbpp` Python + prosa/conceptos/hard-negatives, `179.692` tokens, `0` leakage): los latentes muertos de `LFM2.5-1.2B-Instruct` bajaron de **`49,96 %` → `0,17 %`** (`8.192` latentes, `R² = 0,711`) y `LFM2-350M` quedó en **`0,0 %`** (`4.096` latentes, `R² = 0,752`).
  2. **Compuerta 100 % interna Ridge en forma cerrada (`fit_activation_gate`, sin Adam ni SVD)**: dos *probes* analíticos (`torch.linalg.solve`) sobre el vector residual unitario `u` predicen código vs prosa (**`100,0 %`** en `1.2B`, **`98,74 %`** en `350M`) y posición *mid-word* (**`97,99 %`** en `1.2B`, **`97,84 %`** en `350M`), calculando $g(u)=\sigma(-28(u\cdot d_{\text{code}}-\tau_c))\,\sigma(-16(u\cdot d_{\text{sub}}-\tau_s))$ **sin leer ningún string ni regex en inferencia**.
  3. **Ablación cabeza a cabeza (cero *string hacks*, cero SVD)**:
     - Sin compuerta interna (`gate = 1.0`): **`0/6`** en código en ambos modelos y faltas ortográficas (*desayón*, *mamífros*).
     - Con compuerta Ridge cerrada (`ridge_2_no_svd`): **`6/6` (100 %)** estándar y **`6/6` (100 %)** quitando `"python"` en `LFM2.5-1.2B`; **`5/6` (83,3 %)** estándar y **`5/6` (83,3 %)** sin `"python"` en `LFM2-350M` (subiendo desde `4/6` y `3/6`).
  4. **Física estadística en el entrenamiento (v4 final — Energía Libre de Helmholtz + EAFT)**:
     - En `sae.py`, la **Energía Libre de Helmholtz poblacional** escalada por `Var(u)` ($\mathcal{F} = \text{MSE} - (T_{\text{pop}}(t)\,\text{Var}(u))\,\tilde{H}_{\text{pop}} + \mathcal{L}_{\text{AuxK}}$, Hinton & Zemel 1993) en `90.000` tokens reales llevó los latentes muertos a **`0,0000`** (`LFM2-350M`: `R²=0,7531`; `Qwen2.5-0.5B`: `R²=0,7927`) y **`0,0001`** (`LFM2.5-1.2B`: solo 1 latente muerto de `8.192`, `R²=0,7399`).
     - En `train_code_lora.py` (`--loss-mode helmholtz|ce|eaft`), combinar **Helmholtz Free Energy** + *cosine LR* + `grad_accum=4` + 10 pares de *replay* disjuntos en español logró **olvido negativo en `1.2B` (`ΔNLL = -0,0600`)**, **olvido casi cero en `Qwen-0.5B` (`+0,0008`)**, y **`80/90 = 88,9 %`** en código *held-out* across `off`, `sae_gg`, `sae_q`, `sae_dna` y **`sin "python"`** (**`0` tareas perdidas bajo steering**, **`9/9` aritmética exacta `45`**, **`100 %` lógica en `350M` y `1.2B`**).
- **Simplificación del repositorio (`-630` líneas netas)**: eliminamos scripts obsoletos (`demo.py`, `calibrate.py`), redujimos `engine.py` (`974 → 600` líneas) y `cli.py` (`277 → 167`), y [goldenbridge_lite.py](../goldenbridge_lite.py) queda en **170 líneas** acompañando el notebook [notebooks/GoldenBridge_350M_Taller_ULS.ipynb](../notebooks/GoldenBridge_350M_Taller_ULS.ipynb) (`4/6` PASS sobre las 6 tareas *held-out* bloqueadas, `0` faltas).

---

## 3. Cómo se construyó el método Sparse final (`sae.py` + `engine.py`)

1. **TopK SAE compartido en banda media `[7, 8, 9, 11]` (estilo *Sparse Crosscoders*, Lindsey et al. 2024; *TopK+AuxK SAE*, Gao et al. 2024)**:
   - Un único archivo reproducible (`saes/LFM2.5-1.2B-Instruct_mid_sae.pt`, `SAE_VERSION = 3`, diccionario `2×` = `4,096` latentes, `L0 = 16`, `R² = 0.7205`) entrenado en CPU sobre activaciones residuales normalizadas (`u = x / ||x||`) de 206 pasajes (español general, código Python, lógica, conceptos y **hard negatives** como *Puente de Brooklyn*, *Tower Bridge*, *Bay Bridge San Francisco–Oakland*, *Andes*, física clásica, química y anatomía).
2. **Selección dispersa OMP-16 con filtro estricto de *hard negatives***:
   - Elegimos hasta 16 átomos no redundantes de `W_dec` (99.6% disperso) mediante *Orthogonal Matching Pursuit* (Tropp & Gilbert 2007), exigiendo estrictamente `pos_mean > hard_neg_mean * 1.05` y `Logit Lens` sin `\ufffd`:
     - **Golden Gate**: `F#3242` (`pos=0.0107` vs `hn=0.0002` — **53×**, `['castle', 'Golden', 'Golden']`), `F#519` (`pos=0.0109` vs `hn=0.0009`, `['pont']`), `F#1284` (`['backdrop', 'maj', 'panor']`).
     - **Física Cuántica**: `F#2754` (`cos=0.54`, `pos=0.0231` vs `hn=0.0000`, `['oscill', 'states', 'tensor']`), `F#3952` (`cos=0.39`, `['quantum', 'Quantum']`), `F#2236` (`['Quantum', 'physicists']`).
     - **ADN**: `F#1952` (`cos=0.54`, `['DNA', 'DNA', 'bios']`), `F#2031` (`['gene', 'Gene', 'genes']`).
3. **Clamping exacto con preservación de error + norma L2 (`INV-03`)**:
   $$u = \frac{x}{\|x\|_2}, \quad z = \text{TopK}(\text{encode}(u)), \quad u_{\text{steered}} = u + g_t \sum_{j \in \mathcal{F}} \max(0,\, c_j - z_j)\, W_{\text{dec}, j}, \quad x_{\text{steered}} = \|x\|_2 \frac{u_{\text{steered}}}{\|u_{\text{steered}}\|_2}$$
   - Cuando `strength = 0` ($c_j = 0$) o $g_t = 0$, devuelve $x$ bit a bit sin modificación (`INV-03` verificado tanto a nivel unitario como end-to-end contra `mode="off"`).

---

## 4. Limitaciones honestas (para discutir en clase)
- **Escala CPU vs producción**: un SAE `2×` (`4,096` features) entrenado sobre 14,000 tokens locales no tiene la granularidad de un SAE de 34 millones de features (Claude 3 Sonnet); por eso se usa un grupo disperso de hasta 16 átomos no redundantes (`OMP-16`) en lugar de 1 solo átomo para conceptos compuestos como *Golden Gate*.
- **Trade-off en nombres de variables Python**: en un modelo de 1.2B, permitir steering libre dentro de código logra variables temáticas (`secuencia`), pero aumenta el riesgo de `NameError` en referencias al parámetro `numeros`; por diseño se priorizó preservar el 100% de tests funcionales intactos (`INV-05`).
- **Hallazgo de *AxBench* (Wu et al., 2025)**: los SAEs sobresalen en interpretabilidad y auditoría de features, mientras que para control puro en modelos pequeños requieren calibración cuidadosa de capa, norma y *hard negatives*.

---

## 5. Referencias oficiales

1. **Elhage, N., et al. (2022).** *Toy Models of Superposition*. Transformer Circuits Thread, Anthropic. https://transformer-circuits.pub/2022/toy_model/index.html
2. **Bricken, T., et al. (2023).** *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*. Transformer Circuits Thread, Anthropic. https://transformer-circuits.pub/2023/monosemantic-features
3. **Templeton, A., et al. (2024).** *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet* ("Golden Gate Claude"). Transformer Circuits Thread, Anthropic. https://transformer-circuits.pub/2024/scaling-monosemanticity/
4. **Lindsey, J., Templeton, A., Marcus, J., Conerly, T., Batson, J., & Olah, C. (2024).** *Sparse Crosscoders for Cross-Layer Features and Model Diffing*. Transformer Circuits Thread, Anthropic. https://transformer-circuits.pub/2024/crosscoders/index.html
5. **Gao, L., et al. (2024).** *Scaling and Evaluating Sparse Autoencoders* (TopK + AuxK SAE). arXiv:2406.04093. https://arxiv.org/abs/2406.04093
6. **Tropp, J. A., & Gilbert, A. C. (2007).** *Signal Recovery From Random Measurements Via Orthogonal Matching Pursuit*. IEEE Transactions on Information Theory, 53(12), 4655–4666.
7. **Zou, A., et al. (2023).** *Representation Engineering: A Top-Down Approach to AI Transparency*. arXiv:2310.01405.
8. **Rimsky, N., et al. (2024).** *Steering Llama 2 via Contrastive Activation Addition (CAA)*. ACL 2024 / arXiv:2312.06681.
9. **Belrose, N., et al. (2023).** *LEACE: Perfect Linear Concept Erasure in Closed Form*. NeurIPS 2023 / arXiv:2306.03819.
10. **Wu, Z., et al. (2025).** *AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders*. ICML 2025 / arXiv:2501.17148.
