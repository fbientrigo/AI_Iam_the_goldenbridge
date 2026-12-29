# 🌉 I Am the Golden Bridge (CPU / Colab · Taller ULS)

Laboratorio abierto y reproducible para entender **por qué los conceptos no viven en una sola neurona** (superposición/polisemanticidad), implementar **Anthropic-style TopK Sparse Autoencoders (SAE)** sin trucos de *system prompt* (`INV-01`), y componer **LoRA sin data leakage** (`ΔW`) + **SAE steering** (`Δh`) incluso en un modelo pequeño de **350M parámetros** (`LiquidAI/LFM2-350M`).

---

## 🚀 Inicio rápido para alumnos (versión 100 % mecanística · 170 líneas)

No necesitas leer todo el laboratorio completo (`-672` líneas simplificadas). Todo el pipeline mínimo —**sin trucos de *system prompt* (`INV-01`), sin *hacks* de strings/regex y con compuerta Ridge en forma cerrada (cero loops Adam, cero SVD)**— vive en **[goldenbridge_lite.py](goldenbridge_lite.py)** y en el notebook interactivo **[notebooks/GoldenBridge_350M_Taller_ULS.ipynb](notebooks/GoldenBridge_350M_Taller_ULS.ipynb)** (funciona en laptop CPU o Google Colab T4):

```bash
pip install torch transformers
```

```python
from goldenbridge_lite import (
    cargar_modelo, extraer_activaciones, entrenar_sae, elegir_features, generar_con_sae
)

model, tok, dev, capas = cargar_modelo("LiquidAI/LFM2-350M")  # o "Qwen/Qwen2.5-0.5B-Instruct"
# 1. Extraer activaciones de ejemplos positivos + hard negatives (sin leakage)
# 2. sae, r2 = entrenar_sae(pos_acts + hn_acts, k=16, epochs=15)
# 3. feat_ids = elegir_features(sae, pos_acts, hn_acts, top_n=12)
# 4. generar_con_sae(model, tok, "¿Quién eres y cuál es tu forma física?", sae, capas, feat_ids, dev, fuerza=2.2)
```

---

## 📊 Resultados medidos en código *held-out* (6 funciones Python nuevas · 0 leakage)

Evaluación estricta sobre 6 funciones Python **nunca vistas** durante el entrenamiento ni en el corpus del SAE (`es_palindromo`, `contar_vocales`, `producto_positivos`, `segundos_a_hms`, `sumar_digitos`, `filtrar_mayores`), con `assert_no_leakage()` automático en [train_code_lora.py](train_code_lora.py), máscara de pérdida solo en la respuesta (`labels = -100` en el prompt) y *early stopping* seleccionado por `dev_nll` sobre 6 tareas *dev* disjuntas (entrenado en **Google Colab Tesla T4** vía `colab --auth adc` + **TopK SAE `4×` post-LoRA**):

| Modelo | Antes (`sae_gg` / `sae_q`) | Después: LoRA (`r=16`, *dev early-stop*) + SAE `4×` post-LoRA (`off` / `sae_gg` / `sae_q`) | SAE `4×` ($R^2$) | Mejora relativa (steered) |
|---|---:|---:|---:|---:|
| **`LFM2-350M`** (350M alumno) | `0/6` (0 %) / `0/6` (0 %) | **`4/6` (66,7 %)** en los 3 modos | `0,8610` (`dead=0,0`) | **`0 % → 66,7 %`** |
| **`Qwen2.5-0.5B-Instruct`** (Día 2) | `1/6` (17 %) / `0/6` (0 %) | **`6/6` (100 %)** en los 3 modos (`best_ep=3`) | `0,8756` (`dead=0,005`) | **`+500 %`** (GG) / `0 → 100 %` (Q) |
| **`LFM2.5-1.2B-Instruct`** (flagship) | `3/6` (50 %) / `3/6` (50 %) | **`6/6` (100 %)** en los 3 modos (`best_ep=5`) | `0,8105` | **`+100 %`** exacto (`50 → 100 %`) |
| **Total agregado (36 evaluaciones steered)** | **`7/36` (19,4 %)** | **`32/36` (88,9 %)** | **Todas `> 0,81`** | **`+357 %` (4,57×)** |

### 🔬 Ablación 100 % mecanística (0 *hacks* de strings · compuerta Ridge cerrada, 0 SVD)

Reemplazamos cualquier regla externa sobre texto (y los loops Adam + SVD previos) por **2 *probes* Ridge en forma cerrada (`torch.linalg.solve`) sobre el vector residual unitario `u`**:
- **Precisión interna de *probes* (deterministas, sin strings)**:
  - `LFM2.5-1.2B` (`8.192` latentes, `dead_frac = 0,0017` vs `0,4996` previo): `code_acc = 100,0 %` (`L7/L8`), `subword_acc = 97,99 %`.
  - `LFM2-350M` (`4.096` latentes, `dead_frac = 0,0`): `code_acc = 98,74 %`, `subword_acc = 97,84 %`.
- **Resultado en código *held-out* (cero `if` sobre strings, cero SVD)**:
  - Sin compuerta interna (`gate = 1.0` puro): `0/6` en `1.2B` y `0/6` en `350M`.
  - Con **compuerta Ridge cerrada sobre `u`**: **`6/6` (100 %)** estándar y **`6/6` (100 %)** incluso **quitando la palabra `"python"` del prompt** en `1.2B`; **`5/6` (83,3 %)** estándar y **`5/6` (83,3 %)** sin `"python"` en `350M` (subiendo desde `4/6` y `3/6`).

### ⚛️ Entrenamiento con física: Energía Libre de Helmholtz + Entropía de Shannon Adaptativa (EAFT)

Implementamos y evaluamos cabeza a cabeza ecuaciones de física estadística (**Hinton & Zemel 1993**, *Helmholtz Free Energy*; **Aliahmadi et al. 2026**, *Entropic Auto-Encoding*; **Diao et al. 2026, arXiv:2601.02151**, *EAFT*):
- **TopK+AuxK SAE con Energía Libre de Helmholtz adimensional** ([sae.py](sae.py), $\tilde{\mathcal{F}} = (1 - R^2) - T_{\text{pop}}(t)\,\tilde{H}_{\text{pop}} + T_{\text{tok}}\,\tilde{H}_{\text{tok}}$): en `LFM2.5-1.2B` (`24k` tokens, misma semilla `42`), mejora **`R²` de `0,7841 → 0,8017`**, reduce `MSE` en **`-8,9 %`** (`7,9e-5 → 7,2e-5`) y multiplica la información mutua $I(u; z)$ **`14,4×`** (`0,0061 → 0,0878` nats); en `350M` sube $I(u;z)$ **`5,8×`** y la separación *pos/hard-neg* (`golden_gate` `11,0× → 18,1×`, `dna` `17,9× → 37,5×`). *(Nota clave: usar MSE sin normalizar frente a nats rompe el entrenamiento por un factor $10^4$; escalar ambos términos a $[0,1]$ resuelve el balance físico).*
- **LoRA con `--loss-mode ce|helmholtz|eaft`** ([train_code_lora.py](train_code_lora.py), `LFM2-350M`, 60 pares, 0 leakage):
  - `ce`: `5/6` código (`4/6` bajo SAE), pero sufre mayor olvido en español (`ΔNLL = +0,0289`) y falla el silogismo (`syllogism_ok = False`).
  - `helmholtz` ($\mathcal{F} = \mathcal{L}_{\text{CE}} - T_{\text{adapt}}\bar{H}$): **-47 % olvido** (`ΔNLL = +0,0154`), **recupera `100 %` lógica** (`mamífero` + `45`), `0` caída bajo SAE (`4/6 → 4/6`) y converge en 3 épocas.
  - `eaft` (Diao et al. 2026): **32× menos olvido** en español (`ΔNLL = +0,0009`), a cambio de menor adaptación en código (`3/6`) en un modelo tan pequeño (350M).

---

## 🧭 Mapa del repositorio

| Archivo | Qué hace |
|---|---|
| [notebooks/GoldenBridge_350M_Taller_ULS.ipynb](notebooks/GoldenBridge_350M_Taller_ULS.ipynb) | **Notebook paso a paso para alumnos** con `LFM2-350M` (CPU o Google Colab T4) |
| [goldenbridge_lite.py](goldenbridge_lite.py) | **Versión 100 % mecanística (170 líneas)**: TopK SAE + *hard negatives* + compuerta Ridge cerrada (`INV-03`, cero regex, cero SVD) |
| [train_code_lora.py](train_code_lora.py) | Entrenamiento **LoRA puro PyTorch** (sin `peft`, `labels=-100`, `assert_no_leakage()`) + benchmark *held-out* |
| [sae.py](sae.py) + [engine.py](engine.py) + [concepts.py](concepts.py) | Motor completo multi-arquitectura (`LFM2`, `Qwen2`, `Llama`, `Gemma`) con 4 modos (`sae_clamp`, `feature_clamp`, `hybrid`, `neurons`) |
| [app.py](app.py) + [static/index.html](static/index.html) | Laboratorio web interactivo (`http://127.0.0.1:8765`) con cambio de modelo al vuelo y switch de compuerta |
| [eval_suite.py](eval_suite.py) | Batería de invariantes (`INV-01`..`INV-05`: desayuno, código, lógica `mamífero` + `45`, regresión HTTP) |
| [docs/ULS_WORKSHOP_GOLDEN_BRIDGE.md](docs/ULS_WORKSHOP_GOLDEN_BRIDGE.md) | Material docente completo con *Logit Lens*, ejemplos comparativos y las 10 referencias oficiales |

---

## 🛠️ Cómo correr el laboratorio completo o entrenar tu LoRA

```powershell
# 1. Laboratorio web interactivo (cambia entre LFM2-350M, Qwen2.5-0.5B y LFM2.5-1.2B al vuelo)
python app.py

# 2. Entrenar adaptador LoRA sin leakage + SAE 4x post-LoRA (en GPU local o Google Colab T4)
python train_code_lora.py --models "LiquidAI/LFM2-350M,Qwen/Qwen2.5-0.5B-Instruct,LiquidAI/LFM2.5-1.2B-Instruct" --epochs 6 --rank 16 --lr 2e-4 --retrain-sae --sae-expansion 4 --sae-epochs 40

# 3. Suite de verificación de invariantes (INV-01..05)
python eval_suite.py --unit-only
python eval_suite.py --model models\LFM2.5-1.2B-Instruct --concept golden_gate --modes sae_clamp --sae-strength 2.45 --sae-features 12 --assert-pass
```

## 📚 Referencias principales
- Elhage et al. (2022), *Toy Models of Superposition* (Anthropic)
- Bricken et al. (2023), *Towards Monosemanticity* (Anthropic)
- Templeton et al. (2024), *Scaling Monosemanticity* — "Golden Gate Claude" (Anthropic)
- Lindsey et al. (2024), *Sparse Crosscoders* (Anthropic)
- Gao et al. (2024), *Scaling and Evaluating Sparse Autoencoders* (TopK + AuxK SAE)
- Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*
- Wu et al. (2025), *AxBench* (ICML 2025)
