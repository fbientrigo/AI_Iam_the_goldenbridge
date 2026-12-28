# 🌉 Golden Bridge LiquidAI (CPU)

Implementación local en **100% CPU** del experimento **Golden Gate Claude** de Anthropic usando modelos híbridos compactos de **LiquidAI** (`LFM2.5-1.2B-Instruct` y `LFM2-350M`).

Sin trucos de *system prompt*: el prompt del sistema es completamente neutro (`INV-01`) y la inducción conceptual (**Golden Gate**, **Física Cuántica**, **Quarks**, **ADN**) se realiza exclusivamente mediante **PyTorch forward hooks** con un **TopK Sparse Autoencoder (SAE) compartido multicapa** estilo Anthropic (*Scaling Monosemanticity*, Templeton et al. 2024; *Sparse Crosscoders*, Lindsey et al. 2024; *TopK SAE*, Gao et al. 2024).

## Cómo usarlo

Todos los scripts usan el entorno virtual CPU ya instalado en `.venv`:

### 1. Batería de verificación fija (invariantes `INV-01..05`, SAE, desayuno, código Python y lógica)
```powershell
.\.venv\Scripts\python.exe eval_suite.py --unit-only
.\.venv\Scripts\python.exe eval_suite.py --model models\LFM2.5-1.2B-Instruct --regression-only
.\.venv\Scripts\python.exe eval_suite.py --model models\LFM2.5-1.2B-Instruct --concept golden_gate --modes sae_clamp --sae-strength 2.45 --sae-features 12 --assert-pass
.\.venv\Scripts\python.exe eval_suite.py --model models\LFM2.5-1.2B-Instruct --concept quantum --modes sae_clamp --sae-strength 2.05 --sae-features 16 --assert-pass
```

### 2. Laboratorio Web Interactivo (selector `sae_clamp`, telemetría por capa y tabla de features SAE)
```powershell
.\.venv\Scripts\python.exe app.py
# Abre http://127.0.0.1:8765 en tu navegador
```

### 3. CLI interactivo en terminal
```powershell
.\.venv\Scripts\python.exe cli.py --model .\models\LFM2.5-1.2B-Instruct --concept golden_gate --mode sae_clamp --strength 2.45
```

Comandos dentro del CLI:
- `/modo golden_gate | quantum | quarks | dna | off`
- `/blend dna 1.4` (mezcla dos conceptos simultáneamente)
- `/metodo sae_clamp | feature_clamp | hybrid | neurons`
- `/fuerza 2.0`
- `/sae` (muestra las features monosemánticas del TopK SAE con *hard negatives* y *Logit Lens*)
- `/neuronas` (muestra las neuronas crudas SwiGLU con mayor Cohen's *d* para contraste)
- `/comparar ¿Cómo hago un buen desayuno rápido?`

### 4. Demo comparativa rápida (`LFM2-350M`)
```powershell
.\.venv\Scripts\python.exe demo.py
```

## Arquitectura mecanística (`sae_clamp`)
- **TopK SAE compartido en banda media `[7, 8, 9, 11]` (`sae.py`)**: diccionario disperso `2×` (`4,096` latentes, `L0 = 16`, $R^2 = 0.7205$) entrenado en CPU sobre activaciones residuales normalizadas de español general, código Python, lógica, conceptos y **hard negatives** (otros puentes, otras ciencias), dejando `L12..L15` intactas para la ortografía en español.
- **Selección OMP-16 sin correlaciones espurias**: elige hasta 16 átomos no redundantes de `W_dec` que cumplen estrictamente `pos_mean > hard_neg_mean` y Logit Lens libre de `\ufffd`.
- **Preservación exacta de error + norma L2 (`INV-03`)**: `u = x / ||x||`, `z = TopK(encode(u))`, `u_steered = u + gate * sum max(0, c_j - z_j) * W_dec[j]` y restauración de `||x||` para mantener estables los bloques cuadráticos `LIV ShortConv` de LFM2.
- **Material docente ULS**: ejemplos reales guardados y citas de papers en [docs/ULS_WORKSHOP_GOLDEN_BRIDGE.md](docs/ULS_WORKSHOP_GOLDEN_BRIDGE.md).
