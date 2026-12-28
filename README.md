# 🌉 Golden Bridge LiquidAI (CPU)

Implementación local en **100% CPU** del experimento **Golden Gate Claude** de Anthropic usando modelos híbridos compactos de **LiquidAI** (`LFM2-350M` y `LFM2.5-1.2B-Instruct`).

Sin trucos de *system prompt*: el prompt del sistema es completamente neutro y la obsesión por **Física Cuántica**, **Quarks**, **ADN** o **Golden Gate** se induce exclusivamente mediante **PyTorch forward hooks** que hacen *clamping* en activaciones internas y neuronas específicas SwiGLU (`feed_forward.w2`).

## Cómo usarlo

Todos los scripts usan el entorno virtual CPU ya instalado en `.venv`:

### 1. Demo comparativa automática (todos los modos en una corrida)
```powershell
.\.venv\Scripts\python.exe demo.py
```

### 2. Laboratorio Web Interactivo (sliders, telemetría por capa y tabla de neuronas)
```powershell
.\.venv\Scripts\python.exe app.py
# Abre http://127.0.0.1:8765 en tu navegador
```

### 3. CLI interactivo en terminal
```powershell
.\.venv\Scripts\python.exe cli.py --model .\models\LFM2-350M --concept quantum --strength 1.9
```

Comandos dentro del CLI:
- `/modo quantum | quarks | dna | golden_gate | off`
- `/blend dna 1.4` (mezcla dos conceptos simultáneamente)
- `/metodo feature_clamp | hybrid | neurons`
- `/fuerza 1.9`
- `/neuronas` (muestra las neuronas exactas SwiGLU con mayor Cohen's d)
- `/comparar ¿Cómo se prepara un café?` (compara Baseline vs Steered lado a lado)

## Arquitectura mecanística
- **Escaneo de neuronas SwiGLU (`feed_forward.w2` pre-hook)**: mide picos por token en las 73,728 neuronas de `LFM2-350M` (16 capas híbridas: 10 LIV ShortConv + 6 GQA Attention) y calcula selectividad *Cohen's d*.
- **Feature Clamping con preservación de norma L2**: proyecta el residual stream en capas semánticas intermedias (`[6..10]`) hacia la dirección del concepto con protección de prefill (no deforma la pregunta del usuario).
- **Caché de probes**: las neuronas y vectores descubiertos se guardan en `probes/<modelo>.pt` para arranque instantáneo.
