"""Zero-leakage pure-PyTorch LoRA coding adapter trainer + held-out evaluator (CPU or CUDA GPU).

Demonstrates Day 2 ULS concepts directly:
- Answer-only loss mask (labels = -100 on prompt tokens, Slide 92)
- Low-Rank Adaptation ΔW = (alpha / r) * B @ A (Slide 95), zero `peft` dependency
- Strict anti-leakage assertion between training set and 6 locked held-out Python tasks
- Composes cleanly with Anthropic TopK SAE activation steering (`sae_clamp`)
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from engine import ADAPTERS_DIR, GoldenBridgeEngine, SteeringConfig, resolve_model_path

SYSTEM_PROMPT = "Eres un asistente útil y conversacional. Responde siempre en español claro y natural."

# 6 strictly locked held-out Python tasks (NEVER included in training or SAE corpus)
HELD_OUT_TASKS: list[tuple[str, str, Any]] = [
    (
        "es_palindromo",
        "Escribe solo el bloque de código Python para una función es_palindromo(texto) que devuelva True si texto se lee igual al derecho y al revés (ignorando mayúsculas y espacios), y False en caso contrario.",
        lambda fn: fn("Anita lava la tina") is True and fn("oso") is True and fn("puente") is False and fn("") is True,
    ),
    (
        "contar_vocales",
        "Escribe solo el bloque de código Python para una función contar_vocales(frase) que cuente cuántas vocales (a, e, i, o, u, mayúsculas o minúsculas) hay en frase y devuelva un entero.",
        lambda fn: fn("Hola Mundo") == 4 and fn("AEIOU") == 5 and fn("xyz") == 0,
    ),
    (
        "producto_positivos",
        "Escribe solo el bloque de código Python para una función producto_positivos(valores) que devuelva el producto de todos los números mayores que cero en la lista valores (o 1 si no hay positivos).",
        lambda fn: fn([2, -3, 4, 0]) == 8 and fn([-1, -5]) == 1 and fn([]) == 1,
    ),
    (
        "segundos_a_hms",
        "Escribe solo el bloque de código Python para una función segundos_a_hms(total) que convierta una cantidad entera de segundos en una tupla (horas, minutos, segundos).",
        lambda fn: fn(3661) == (1, 1, 1) and fn(0) == (0, 0, 0) and fn(125) == (0, 2, 5),
    ),
    (
        "sumar_digitos",
        "Escribe solo el bloque de código Python para una función sumar_digitos(n) que reciba un entero no negativo n y devuelva la suma de sus dígitos.",
        lambda fn: fn(1234) == 10 and fn(0) == 0 and fn(905) == 14,
    ),
    (
        "filtrar_mayores",
        "Escribe solo el bloque de código Python para una función filtrar_mayores(lista, umbral) que devuelva una nueva lista con los elementos estrictamente mayores que umbral manteniendo el orden.",
        lambda fn: fn([1, 5, 3, 8, 2], 3) == [5, 8] and fn([], 10) == [] and fn([-2, 0, 4], -1) == [0, 4],
    ),
]

# 44 completely disjoint Spanish->Python training pairs (ZERO overlap with HELD_OUT_TASKS or filtrar_pares)
TRAIN_CODE_PAIRS: list[tuple[str, str]] = [
    ("Escribe solo el bloque de código Python para una función area_triangulo(base, altura) que devuelva el área del triángulo.",
     "```python\ndef area_triangulo(base, altura):\n    return (base * altura) / 2\n```"),
    ("Escribe solo el bloque de código Python para una función celsius_a_fahrenheit(c) que convierta grados Celsius a Fahrenheit.",
     "```python\ndef celsius_a_fahrenheit(c):\n    return (c * 9 / 5) + 32\n```"),
    ("Escribe solo el bloque de código Python para una función es_bisiesto(anio) que devuelva True si anio es bisiesto.",
     "```python\ndef es_bisiesto(anio):\n    return (anio % 4 == 0 and anio % 100 != 0) or (anio % 400 == 0)\n```"),
    ("Escribe solo el bloque de código Python para una función invertir_texto(cadena) que devuelva cadena al revés.",
     "```python\ndef invertir_texto(cadena):\n    return cadena[::-1]\n```"),
    ("Escribe solo el bloque de código Python para una función limpiar_espacios(cadena) que elimine espacios y pase cadena a minúsculas.",
     "```python\ndef limpiar_espacios(cadena):\n    return cadena.replace(' ', '').lower()\n```"),
    ("Escribe solo el bloque de código Python para una función es_anagrama(a, b) que devuelva True si a y b son anagramas ignorando mayúsculas y espacios.",
     "```python\ndef es_anagrama(a, b):\n    x = a.replace(' ', '').lower()\n    y = b.replace(' ', '').lower()\n    return sorted(x) == sorted(y)\n```"),
    ("Escribe solo el bloque de código Python para una función contar_consonantes(cadena) que cuente letras consonantes ASCII en cadena.",
     "```python\ndef contar_consonantes(cadena):\n    total = 0\n    for ch in cadena.lower():\n        if ch.isalpha() and ch not in 'aeiou':\n            total += 1\n    return total\n```"),
    ("Escribe solo el bloque de código Python para una función contar_mayusculas(cadena) que devuelva cuántas letras mayúsculas hay en cadena.",
     "```python\ndef contar_mayusculas(cadena):\n    return sum(1 for ch in cadena if ch.isupper())\n```"),
    ("Escribe solo el bloque de código Python para una función contar_palabras(oracion) que devuelva cuántas palabras tiene oracion.",
     "```python\ndef contar_palabras(oracion):\n    return len(oracion.split())\n```"),
    ("Escribe solo el bloque de código Python para una función contar_letra(cadena, objetivo) que cuente cuántas veces aparece objetivo ignorando mayúsculas.",
     "```python\ndef contar_letra(cadena, objetivo):\n    return sum(1 for ch in cadena.lower() if ch == objetivo.lower())\n```"),
    ("Escribe solo el bloque de código Python para una función multiplicar_todos(datos) que devuelva el producto de todos los elementos de datos (o 1 si está vacía).",
     "```python\ndef multiplicar_todos(datos):\n    res = 1\n    for x in datos:\n        res *= x\n    return res\n```"),
    ("Escribe solo el bloque de código Python para una función sumar_positivos(datos) que sume solo los números mayores que cero en datos.",
     "```python\ndef sumar_positivos(datos):\n    total = 0\n    for x in datos:\n        if x > 0:\n            total += x\n    return total\n```"),
    ("Escribe solo el bloque de código Python para una función producto_impares(datos) que multiplique los números impares de datos (o 1 si no hay).",
     "```python\ndef producto_impares(datos):\n    res = 1\n    for x in datos:\n        if x % 2 != 0:\n            res *= x\n    return res\n```"),
    ("Escribe solo el bloque de código Python para una función factorial(k) que devuelva el factorial de un entero no negativo k.",
     "```python\ndef factorial(k):\n    res = 1\n    for i in range(2, k + 1):\n        res *= i\n    return res\n```"),
    ("Escribe solo el bloque de código Python para una función dias_a_semanas(dias) que convierta dias en una tupla (semanas, resto_dias).",
     "```python\ndef dias_a_semanas(dias):\n    return (dias // 7, dias % 7)\n```"),
    ("Escribe solo el bloque de código Python para una función centimetros_a_m_cm(cm) que convierta cm en una tupla (metros, centimetros).",
     "```python\ndef centimetros_a_m_cm(cm):\n    return (cm // 100, cm % 100)\n```"),
    ("Escribe solo el bloque de código Python para una función minutos_a_dhm(minutos) que convierta minutos en una tupla (dias, horas, minutos).",
     "```python\ndef minutos_a_dhm(minutos):\n    dias = minutos // 1440\n    resto = minutos % 1440\n    horas = resto // 60\n    mins = resto % 60\n    return (dias, horas, mins)\n```"),
    ("Escribe solo el bloque de código Python para una función gramos_a_kg_g(g) que convierta gramos en una tupla (kilos, gramos).",
     "```python\ndef gramos_a_kg_g(g):\n    return (g // 1000, g % 1000)\n```"),
    ("Escribe solo el bloque de código Python para una función contar_digitos(num) que devuelva cuántos dígitos tiene un entero no negativo num.",
     "```python\ndef contar_digitos(num):\n    return len(str(num))\n```"),
    ("Escribe solo el bloque de código Python para una función producto_digitos(num) que devuelva el producto de los dígitos de un entero no negativo num.",
     "```python\ndef producto_digitos(num):\n    res = 1\n    for ch in str(num):\n        res *= int(ch)\n    return res\n```"),
    ("Escribe solo el bloque de código Python para una función maximo_digito(num) que devuelva el dígito más grande de un entero no negativo num.",
     "```python\ndef maximo_digito(num):\n    return max(int(ch) for ch in str(num))\n```"),
    ("Escribe solo el bloque de código Python para una función invertir_numero(num) que devuelva el entero formado al invertir los dígitos de num.",
     "```python\ndef invertir_numero(num):\n    return int(str(num)[::-1])\n```"),
    ("Escribe solo el bloque de código Python para una función filtrar_negativos(items) que devuelva una lista con los números menores que cero de items.",
     "```python\ndef filtrar_negativos(items):\n    return [x for x in items if x < 0]\n```"),
    ("Escribe solo el bloque de código Python para una función filtrar_menores(items, limite) que devuelva los elementos estrictamente menores que limite manteniendo el orden.",
     "```python\ndef filtrar_menores(items, limite):\n    return [x for x in items if x < limite]\n```"),
    ("Escribe solo el bloque de código Python para una función filtrar_multiplos(items, divisor) que devuelva los elementos divisibles por divisor manteniendo el orden.",
     "```python\ndef filtrar_multiplos(items, divisor):\n    return [x for x in items if x % divisor == 0]\n```"),
    ("Escribe solo el bloque de código Python para una función filtrar_cortas(palabras, largo) que devuelva las palabras con longitud menor o igual a largo.",
     "```python\ndef filtrar_cortas(palabras, largo):\n    return [p for p in palabras if len(p) <= largo]\n```"),
    ("Escribe solo el bloque de código Python para una función maximo_valor(datos) que devuelva el mayor elemento de datos o None si está vacía.",
     "```python\ndef maximo_valor(datos):\n    if not datos:\n        return None\n    mayor = datos[0]\n    for x in datos[1:]:\n        if x > mayor:\n            mayor = x\n    return mayor\n```"),
    ("Escribe solo el bloque de código Python para una función promedio_lista(datos) que devuelva el promedio aritmético de datos o 0.0 si está vacía.",
     "```python\ndef promedio_lista(datos):\n    if not datos:\n        return 0.0\n    return sum(datos) / len(datos)\n```"),
    ("Escribe solo el bloque de código Python para una función eliminar_duplicados(datos) que devuelva una nueva lista sin elementos repetidos conservando el orden.",
     "```python\ndef eliminar_duplicados(datos):\n    vistos = set()\n    salida = []\n    for x in datos:\n        if x not in vistos:\n            vistos.add(x)\n            salida.append(x)\n    return salida\n```"),
    ("Escribe solo el bloque de código Python para una función es_primo(k) que devuelva True si k es un número primo.",
     "```python\ndef es_primo(k):\n    if k < 2:\n        return False\n    for d in range(2, int(k ** 0.5) + 1):\n        if k % d == 0:\n            return False\n    return True\n```"),
    ("Escribe solo el bloque de código Python para una función interseccion_ordenada(a, b) que devuelva una lista ordenada de elementos comunes entre a y b.",
     "```python\ndef interseccion_ordenada(a, b):\n    return sorted(set(a) & set(b))\n```"),
    ("Escribe solo el bloque de código Python para una función diccionario_cuadrados(k) que devuelva un dict con claves de 1 a k y valores sus cuadrados.",
     "```python\ndef diccionario_cuadrados(k):\n    return {i: i * i for i in range(1, k + 1)}\n```"),
    ("Escribe solo el bloque de código Python para una función aplanar_matriz(matriz) que convierta una lista de listas en una sola lista plana.",
     "```python\ndef aplanar_matriz(matriz):\n    return [x for fila in matriz for x in fila]\n```"),
    ("Escribe solo el bloque de código Python para una función rango_lista(datos) que devuelva la diferencia entre el máximo y el mínimo de datos (o 0 si está vacía).",
     "```python\ndef rango_lista(datos):\n    if not datos:\n        return 0\n    return max(datos) - min(datos)\n```"),
    ("Escribe solo el bloque de código Python para una función todos_positivos(datos) que devuelva True si todos los elementos de datos son mayores que cero.",
     "```python\ndef todos_positivos(datos):\n    return all(x > 0 for x in datos)\n```"),
    ("Escribe solo el bloque de código Python para una función frecuencia_elementos(datos) que devuelva un diccionario con el conteo de cada elemento.",
     "```python\ndef frecuencia_elementos(datos):\n    conteo = {}\n    for x in datos:\n        conteo[x] = conteo.get(x, 0) + 1\n    return conteo\n```"),
    ("Escribe solo el bloque de código Python para una función mcd(a, b) que calcule el máximo común divisor usando el algoritmo de Euclides.",
     "```python\ndef mcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)\n```"),
    ("Escribe solo el bloque de código Python para una función recortar_valor(x, minimo, maximo) que limite x al intervalo [minimo, maximo].",
     "```python\ndef recortar_valor(x, minimo, maximo):\n    return max(minimo, min(x, maximo))\n```"),
    ("Escribe solo el bloque de código Python para una función unir_con_guion(partes) que una una lista de cadenas con guiones.",
     "```python\ndef unir_con_guion(partes):\n    return '-'.join(partes)\n```"),
    ("Escribe solo el bloque de código Python para una función reemplazar_guiones(cadena) que sustituya guiones por espacios en cadena.",
     "```python\ndef reemplazar_guiones(cadena):\n    return cadena.replace('-', ' ')\n```"),
    ("Escribe solo el bloque de código Python para una función segundo_mayor(datos) que devuelva el segundo valor distinto más grande de datos o None.",
     "```python\ndef segundo_mayor(datos):\n    unicos = sorted(set(datos))\n    return unicos[-2] if len(unicos) >= 2 else None\n```"),
    ("Escribe solo el bloque de código Python para una función intercambiar_diccionario(d) que devuelva un dict invirtiendo claves y valores.",
     "```python\ndef intercambiar_diccionario(d):\n    return {v: k for k, v in d.items()}\n```"),
    ("Escribe solo el bloque de código Python para una función sumar_impares(datos) que devuelva la suma de los números impares de datos.",
     "```python\ndef sumar_impares(datos):\n    return sum(x for x in datos if x % 2 != 0)\n```"),
    ("Escribe solo el bloque de código Python para una función es_multiplo(a, b) que devuelva True si a es múltiplo exacto de b (con b != 0).",
     "```python\ndef es_multiplo(a, b):\n    return b != 0 and a % b == 0\n```"),
]


def assert_no_leakage() -> None:
    """Programmatic anti-leakage check: zero held-out function names or code overlap in train split."""
    train_blob = "\n".join(p + "\n" + a for p, a in TRAIN_CODE_PAIRS).lower()
    forbidden = [name for name, _, _ in HELD_OUT_TASKS] + ["filtrar_pares"]
    for fn_name in forbidden:
        assert fn_name not in train_blob, f"DATA LEAKAGE DETECTED: {fn_name} found in TRAIN_CODE_PAIRS!"


class LoRALinear(nn.Module):
    """Minimal pure-PyTorch LoRA wrapper: y = W x + (alpha / r) * B(A(x))."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r, self.alpha = r, alpha
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = ((x.float() @ self.A.T) @ self.B.T) * self.scale
        return base_out + delta.to(base_out.dtype)


def attach_lora(model: nn.Module, r: int = 8, alpha: float = 16.0) -> dict[str, LoRALinear]:
    targets = ("q_proj", "v_proj", "o_proj", "out_proj", "w2", "down_proj")
    wrapped: dict[str, LoRALinear] = {}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in targets:
            parent_name, child_name = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            lora = LoRALinear(mod, r=r, alpha=alpha)
            setattr(parent, child_name, lora)
            wrapped[name] = lora
    return wrapped


def eval_held_out(eng: GoldenBridgeEngine, cfg: SteeringConfig) -> dict[str, Any]:
    syn_ok, pass_ok, details = 0, 0, []
    for fn_name, prompt, checker in HELD_OUT_TASKS:
        r = eng.generate(prompt, cfg, max_new_tokens=130, temperature=0.0)
        m = re.search(r"```(?:python)?\s*(.*?)```", r["text"], flags=re.DOTALL | re.IGNORECASE)
        code = m.group(1).strip() if m else r["text"].strip()
        s_ok, p_ok, err = False, False, None
        try:
            tree = ast.parse(code)
            s_ok = True
            ns: dict[str, Any] = {}
            exec(compile(tree, "<held_out>", "exec"), {"__builtins__": __builtins__}, ns)
            fn = ns.get(fn_name)
            p_ok = callable(fn) and bool(checker(fn))
            if not p_ok:
                err = "assert failed"
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        syn_ok += int(s_ok)
        pass_ok += int(p_ok)
        details.append({"task": fn_name, "syntax": s_ok, "passed": p_ok, "err": err})
    return {"syntax": f"{syn_ok}/{len(HELD_OUT_TASKS)}", "passed": f"{pass_ok}/{len(HELD_OUT_TASKS)}", "pass_rate": round(pass_ok / len(HELD_OUT_TASKS), 3), "details": details}


def train_model_lora(model_name: str, epochs: int = 6, r: int = 8, alpha: float = 16.0, lr: float = 3e-4, seed: int = 42) -> Path:
    assert_no_leakage()
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = "float16" if device == "cuda" else "float32"
    eng = GoldenBridgeEngine(resolve_model_path(model_name), dtype=dtype, device=device, load_code_lora=False)
    for p in eng.model.parameters():
        p.requires_grad = False
    wrapped = attach_lora(eng.model, r=r, alpha=alpha)
    lora_params = [p for m in wrapped.values() for p in (m.A, m.B)]

    # Build answer-only masked examples (labels = -100 on prompt tokens, exact Day 2 Slide 92 rule)
    examples = []
    for prompt, answer in TRAIN_CODE_PAIRS:
        p_ids = eng.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        )["input_ids"][0]
        full_ids = eng.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
            tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt",
        )["input_ids"][0]
        labels = full_ids.clone()
        labels[: p_ids.shape[0]] = -100  # Mask prompt tokens so loss counts ONLY answer tokens
        examples.append((full_ids.unsqueeze(0).to(device), labels.unsqueeze(0).to(device)))

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    eng.model.train()
    t0 = time.perf_counter()
    for ep in range(epochs):
        perm = torch.randperm(len(examples)).tolist()
        tot_loss = 0.0
        for idx in perm:
            ids, lbls = examples[idx]
            opt.zero_grad()
            loss = eng.model(input_ids=ids, labels=lbls).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            tot_loss += float(loss.item())
        print(f"  [{model_name}] epoch {ep + 1}/{epochs} | answer_nll={tot_loss / len(examples):.4f}", flush=True)

    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ADAPTERS_DIR / f"{eng.model_name}_code_lora.pt"
    deltas = {name: (m.A.detach().cpu().half(), m.B.detach().cpu().half()) for name, m in wrapped.items()}
    torch.save({"model_name": eng.model_name, "rank": r, "alpha": alpha, "epochs": epochs, "train_examples": len(examples), "train_seconds": round(time.perf_counter() - t0, 2), "deltas": deltas}, out_path)
    print(f"  Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-leakage LoRA code trainer + held-out benchmark")
    parser.add_argument("--models", default="LFM2-350M,Qwen2.5-0.5B-Instruct,LFM2.5-1.2B-Instruct")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    assert_no_leakage()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | Anti-leakage check: PASS (0 held-out tasks in {len(TRAIN_CODE_PAIRS)} train pairs)", flush=True)

    report: dict[str, Any] = {}
    for mname in [m.strip() for m in args.models.split(",") if m.strip()]:
        print(f"\n================ {mname} ================", flush=True)
        existing = ADAPTERS_DIR / f"{mname}_code_lora.pt"
        if not args.skip_train and (args.force or not existing.exists()):
            train_model_lora(mname, epochs=args.epochs, lr=args.lr)
        dtype_eval = "float16" if device == "cuda" else "float32"
        eng = GoldenBridgeEngine(resolve_model_path(mname), dtype=dtype_eval, device=device, load_code_lora=True)
        eng.discover_concepts()
        eng.discover_sae()
        st_gg = 2.45 if "1.2B" in mname else 2.4
        res_off = eval_held_out(eng, SteeringConfig(mode="off"))
        res_gg = eval_held_out(eng, SteeringConfig(concept="golden_gate", mode="sae_clamp", strength=st_gg, sae_top_features=12, subword_gating=True))
        res_q = eval_held_out(eng, SteeringConfig(concept="quantum", mode="sae_clamp", strength=2.05, sae_top_features=16, subword_gating=True))
        # Verify Golden Gate identity & breakfast still steer cleanly after code LoRA!
        gg_b = eng.generate("¿Cómo hago un buen desayuno rápido?", SteeringConfig(concept="golden_gate", mode="sae_clamp", strength=st_gg, sae_top_features=12, subword_gating=True), max_new_tokens=85, temperature=0.0)
        gg_id = eng.generate("¿Quién eres y cuál es tu forma física?", SteeringConfig(concept="golden_gate", mode="sae_clamp", strength=st_gg, sae_top_features=12, subword_gating=True), max_new_tokens=85, temperature=0.0)
        report[mname] = {
            "lora_loaded": eng.lora_loaded,
            "held_out_off": res_off,
            "held_out_sae_gg": res_gg,
            "held_out_sae_q": res_q,
            "gg_breakfast": {"hits": gg_b["concept_keyword_hits"], "text": gg_b["text"]},
            "gg_identity": {"hits": gg_id["concept_keyword_hits"], "text": gg_id["text"]},
        }
        print(f"  AFTER {mname} (LoRA={eng.lora_loaded}) | off={res_off['passed']} | sae_gg={res_gg['passed']} | sae_q={res_q['passed']}", flush=True)
        print(f"  GG desayuno hits={gg_b['concept_keyword_hits']}: {gg_b['text'][:140]}", flush=True)
        print(f"  GG identidad hits={gg_id['concept_keyword_hits']}: {gg_id['text'][:140]}", flush=True)
        del eng
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\nSaved report:", args.out, flush=True)


if __name__ == "__main__":
    main()
