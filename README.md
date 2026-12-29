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

## 📊 Resultados finales v4 (Helmholtz Free-Energy LoRA + 90k SAE `4×` + Ridge cerrado · 0 leakage, 0 *string hacks*)

Evaluación estricta sobre **6 funciones Python nunca vistas** (`es_palindromo`, `contar_vocales`, `producto_positivos`, `segundos_a_hms`, `sumar_digitos`, `filtrar_mayores`), con `assert_no_leakage()`, **LoRA con Energía Libre de Helmholtz** ($\mathcal{F} = \mathcal{L}_{\text{CE}} - T_{\text{adapt}}\bar{H}$, *cosine LR*, `grad_accum=4`, 10 pares de *replay* disjuntos en español), **TopK+AuxK SAE `4×` con Energía Libre de Helmholtz poblacional** sobre `90.000` tokens reales (Wikipedia ES + `mbpp`, `0` leakage) y **compuerta Ridge en forma cerrada** sobre el *residual stream* `u` (**cero regex/strings, cero SVD**):

| Modelo (`v4` final) | Olvido `ΔNLL` español | SAE `4×` `R²` / `dead_frac` | *Probes* Ridge (`code` / `subword`) | `off` | `sae_gg` | `sae_q` | `sae_dna` | **`sin "python"`** | Lógica (`mamífero` + `45`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`LFM2-350M`** (350M alumno) | `+0,0339` | **`0,7531`** / **`0,0000`** | `99,1 %` / `94,7 %` | `4/6` | `4/6` | `4/6` | `4/6` | `4/6` | **`3/3` (100 %)** |
| **`Qwen2.5-0.5B-Instruct`** (Día 2) | **`+0,0008`** | **`0,7927`** / **`0,0000`** | `99,7 %` / `96,1 %` | **`6/6`** | **`6/6`** | **`6/6`** | **`6/6`** | **`6/6`** | `2/3` (`45`: `3/3`) |
| **`LFM2.5-1.2B-Instruct`** (flagship) | **`-0,0600`** | **`0,7399`** / **`0,0001`** | `99,8 %` / `95,3 %` | **`6/6`** | **`6/6`** | **`6/6`** | **`6/6`** | **`6/6`** | **`3/3` (100 %)** |
| **Total (90 evals · 0 caída bajo SAE)** | **Olvido negativo en 1.2B** | **`≥99,99 %` latentes vivos** | **`>99 %` código** | **`16/18`** | **`16/18`** | **`16/18`** | **`16/18`** | **`16/18` (88,9 %)** | **`9/9` aritmética exacta** |

*(Frente al baseline pre-LoRA `7/36 = 19,4 %`, el rendimiento steered sube a **`64/72 = 88,9 %` (`+357 %`, `4,57×`)** con **0 tareas perdidas** entre `off` y cualquier concepto steered, incluso eliminando la palabra `"python"` del prompt).*

### ⚛️ Entrenamiento con física: Energía Libre de Helmholtz + Entropía de Shannon Adaptativa (EAFT)

Basado en **Hinton & Zemel (NeurIPS 1993)** (*Helmholtz Free Energy*), **Aliahmadi et al. (2026)** (*Entropic Auto-Encoding*) y **Diao et al. (2026, arXiv:2601.02151)** (*EAFT*):
- **TopK+AuxK SAE con Energía Libre de Helmholtz poblacional escalada por `Var(u)`** ([sae.py](sae.py), $\mathcal{F} = \text{MSE} - (T_{\text{pop}}(t)\,\text{Var}(u))\,\tilde{H}_{\text{pop}} + \mathcal{L}_{\text{AuxK}}$): mantiene el condicionamiento exacto de Adam (evitando dividir MSE por `Var(u)`) y lleva los latentes muertos en `90.000` tokens reales a **`0,0000`** (`350M`, `Qwen-0.5B`) y **`0,0001`** (`1.2B`: solo 1 latente muerto de `8.192`, subiendo `R²` de `0,711 → 0,740`).
- **LoRA con `--loss-mode helmholtz|ce|eaft`** ([train_code_lora.py](train_code_lora.py)): combinar **Energía Libre de Helmholtz** ($\mathcal{F} = \mathcal{L}_{\text{CE}} - T_{\text{adapt}}\bar{H}$) + *cosine LR* + `grad_accum=4` + 10 pares de *replay* disjuntos en español logra **olvido negativo en `1.2B` (`ΔNLL = -0,0600`)**, **olvido casi cero en `Qwen-0.5B` (`+0,0008`)**, y **`100 %` de lógica y aritmética** en `350M` y `1.2B` sin sacrificar código (`6/6` en `Qwen-0.5B` y `1.2B`, `4/6` en `350M`).

---

## 🧭 Mapa del repositorio

| Archivo | Qué hace |
|---|---|
| [notebooks/GoldenBridge_350M_Taller_ULS.ipynb](notebooks/GoldenBridge_350M_Taller_ULS.ipynb) | **Notebook paso a paso para alumnos** con `LFM2-350M` (CPU o Google Colab T4) |
| [goldenbridge_lite.py](goldenbridge_lite.py) | **Versión 100 % mecanística (170 líneas)**: TopK SAE + *hard negatives* + compuerta Ridge cerrada (`INV-03`, cero regex, cero SVD) |
| [train_code_lora.py](train_code_lora.py) | Entrenamiento **LoRA puro PyTorch** (sin `peft`, `labels=-100`, `assert_no_leakage()`) + benchmark *held-out* |
| [sae.py](sae.py) + [engine.py](engine.py) + [concepts.py](concepts.py) | Motor completo multi-arquitectura (`LFM2`, `Qwen2`, `Llama`, `Gemma`) con 4 modos (`sae_clamp`, `feature_clamp`, `hybrid`, `neurons`) |
| [app.py](app.py) + [static/index.html](static/index.html) + [export_viz_data.py](export_viz_data.py) | **Visualizador 3D real estilo 3Blue1Brown** (`static/viz_data.json`: nube 3D PCA real + plano Ridge + SVD LoRA `r=16` + 3 interruptores Feynman) con carga **WASM/WebGPU** (`Transformers.js v3`) y puente local `app.py` (`127.0.0.1:8765`) |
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
