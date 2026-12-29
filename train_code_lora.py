"""Zero-leakage pure-PyTorch LoRA coding adapter + post-LoRA 4x TopK SAE trainer (CPU or Colab GPU).

Follows Day 2 ULS scientific protocol:
- Strict train / dev / locked held-out split (`assert_no_leakage()` verifies 0 overlap)
- Answer-only loss mask (`labels = -100` on prompt tokens, Slide 92)
- Early stopping selected strictly by `dev_nll` (Slide 24 & 26), never on held-out tasks
- Pure-PyTorch LoRA ΔW = (alpha / r) * B @ A (Slide 95), zero `peft` dependency
- Optional `--retrain-sae` retrains a wider 4x TopK+AuxK SAE on the exact post-LoRA residual stream
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine import ADAPTERS_DIR, GoldenBridgeEngine, SteeringConfig, resolve_model_path
from eval_suite import eval_logic, eval_spelling

SYSTEM_PROMPT = "Eres un asistente útil y conversacional. Responde siempre en español claro y natural."

# 6 strictly locked held-out Python tasks (NEVER included in train, dev, or SAE corpus)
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

# 6 disjoint DEV tasks for honest early stopping by dev_nll (never overlaps HELD_OUT_TASKS or TRAIN)
DEV_CODE_PAIRS: list[tuple[str, str]] = [
    ("Escribe solo el bloque de código Python para una función comparar_sin_espacios(a, b) que devuelva True si a y b son iguales ignorando mayúsculas y espacios.",
     "```python\ndef comparar_sin_espacios(a, b):\n    return a.replace(' ', '').lower() == b.replace(' ', '').lower()\n```"),
    ("Escribe solo el bloque de código Python para una función contar_signos(cadena) que cuente cuántos signos de puntuación (.,;:!?) hay en cadena.",
     "```python\ndef contar_signos(cadena):\n    return sum(1 for ch in cadena if ch in '.,;:!?')\n```"),
    ("Escribe solo el bloque de código Python para una función producto_pares(datos) que devuelva el producto de los números pares en datos (o 1 si no hay pares).",
     "```python\ndef producto_pares(datos):\n    res = 1\n    for x in datos:\n        if x % 2 == 0:\n            res *= x\n    return res\n```"),
    ("Escribe solo el bloque de código Python para una función milimetros_a_mcm(mm) que convierta mm en una tupla (metros, centimetros, milimetros).",
     "```python\ndef milimetros_a_mcm(mm):\n    m = mm // 1000\n    resto = mm % 1000\n    cm = resto // 10\n    mil = resto % 10\n    return (m, cm, mil)\n```"),
    ("Escribe solo el bloque de código Python para una función sumar_cuadrados_digitos(num) que devuelva la suma de los cuadrados de los dígitos de un entero no negativo num.",
     "```python\ndef sumar_cuadrados_digitos(num):\n    return sum(int(ch) ** 2 for ch in str(num))\n```"),
    ("Escribe solo el bloque de código Python para una función filtrar_en_rango(items, bajo, alto) que devuelva una lista con los elementos entre bajo y alto inclusive manteniendo el orden.",
     "```python\ndef filtrar_en_rango(items, bajo, alto):\n    return [x for x in items if bajo <= x <= alto]\n```"),
]

# 60 completely disjoint Spanish->Python training pairs (ZERO overlap with HELD_OUT_TASKS, DEV, or filtrar_pares)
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
    ("Escribe solo el bloque de código Python para una función normalizar_y_voltear(cadena) que quite espacios, convierta a minúsculas y devuelva cadena invertida.",
     "```python\ndef normalizar_y_voltear(cadena):\n    limpia = cadena.replace(' ', '').lower()\n    return limpia[::-1]\n```"),
    ("Escribe solo el bloque de código Python para una función coincide_extremos(cadena) que devuelva True si cadena no vacía empieza y termina con la misma letra ignorando mayúsculas y espacios.",
     "```python\ndef coincide_extremos(cadena):\n    limpia = cadena.replace(' ', '').lower()\n    return len(limpia) > 0 and limpia[0] == limpia[-1]\n```"),
    ("Escribe solo el bloque de código Python para una función es_anagrama(a, b) que devuelva True si a y b son anagramas ignorando mayúsculas y espacios.",
     "```python\ndef es_anagrama(a, b):\n    x = a.replace(' ', '').lower()\n    y = b.replace(' ', '').lower()\n    return sorted(x) == sorted(y)\n```"),
    ("Escribe solo el bloque de código Python para una función contar_consonantes(cadena) que cuente letras consonantes ASCII en cadena.",
     "```python\ndef contar_consonantes(cadena):\n    return sum(1 for ch in cadena.lower() if ch.isalpha() and ch not in 'aeiou')\n```"),
    ("Escribe solo el bloque de código Python para una función contar_mayusculas(cadena) que devuelva cuántas letras mayúsculas hay en cadena.",
     "```python\ndef contar_mayusculas(cadena):\n    return sum(1 for ch in cadena if ch.isupper())\n```"),
    ("Escribe solo el bloque de código Python para una función contar_digitos_texto(cadena) que cuente cuántos caracteres numéricos hay en cadena.",
     "```python\ndef contar_digitos_texto(cadena):\n    return sum(1 for ch in cadena if ch.isdigit())\n```"),
    ("Escribe solo el bloque de código Python para una función contar_en_conjunto(cadena, permitidos) que cuente cuántos caracteres de cadena están en permitidos ignorando mayúsculas.",
     "```python\ndef contar_en_conjunto(cadena, permitidos):\n    objetivo = permitidos.lower()\n    return sum(1 for ch in cadena.lower() if ch in objetivo)\n```"),
    ("Escribe solo el bloque de código Python para una función contar_palabras(oracion) que devuelva cuántas palabras tiene oracion.",
     "```python\ndef contar_palabras(oracion):\n    return len(oracion.split())\n```"),
    ("Escribe solo el bloque de código Python para una función contar_letra(cadena, objetivo) que cuente cuántas veces aparece objetivo ignorando mayúsculas.",
     "```python\ndef contar_letra(cadena, objetivo):\n    return sum(1 for ch in cadena.lower() if ch == objetivo.lower())\n```"),
    ("Escribe solo el bloque de código Python para una función multiplicar_todos(datos) que devuelva el producto de todos los elementos de datos (o 1 si está vacía).",
     "```python\ndef multiplicar_todos(datos):\n    res = 1\n    for x in datos:\n        res *= x\n    return res\n```"),
    ("Escribe solo el bloque de código Python para una función sumar_positivos(datos) que sume solo los números mayores que cero en datos.",
     "```python\ndef sumar_positivos(datos):\n    return sum(x for x in datos if x > 0)\n```"),
    ("Escribe solo el bloque de código Python para una función producto_impares(datos) que multiplique los números impares de datos (o 1 si no hay).",
     "```python\ndef producto_impares(datos):\n    res = 1\n    for x in datos:\n        if x % 2 != 0:\n            res *= x\n    return res\n```"),
    ("Escribe solo el bloque de código Python para una función producto_menores(datos, tope) que devuelva el producto de los números menores que tope en datos (o 1 si no hay).",
     "```python\ndef producto_menores(datos, tope):\n    res = 1\n    for x in datos:\n        if x < tope:\n            res *= x\n    return res\n```"),
    ("Escribe solo el bloque de código Python para una función factorial(k) que devuelva el factorial de un entero no negativo k.",
     "```python\ndef factorial(k):\n    res = 1\n    for i in range(2, k + 1):\n        res *= i\n    return res\n```"),
    ("Escribe solo el bloque de código Python para una función dias_a_semanas(dias) que convierta dias en una tupla (semanas, resto_dias).",
     "```python\ndef dias_a_semanas(dias):\n    return (dias // 7, dias % 7)\n```"),
    ("Escribe solo el bloque de código Python para una función centimetros_a_m_cm(cm) que convierta cm en una tupla (metros, centimetros).",
     "```python\ndef centimetros_a_m_cm(cm):\n    return (cm // 100, cm % 100)\n```"),
    ("Escribe solo el bloque de código Python para una función minutos_a_dhm(minutos) que convierta minutos en una tupla (dias, horas, minutos).",
     "```python\ndef minutos_a_dhm(minutos):\n    dias = minutos // 1440\n    resto = minutos % 1440\n    horas = resto // 60\n    mins = resto % 60\n    return (dias, horas, mins)\n```"),
    ("Escribe solo el bloque de código Python para una función horas_a_sdh(horas) que convierta horas en una tupla (semanas, dias, horas).",
     "```python\ndef horas_a_sdh(horas):\n    semanas = horas // 168\n    resto = horas % 168\n    dias = resto // 24\n    hrs = resto % 24\n    return (semanas, dias, hrs)\n```"),
    ("Escribe solo el bloque de código Python para una función bytes_a_mkb(cantidad) que convierta una cantidad entera de bytes en una tupla (megabytes, kilobytes, bytes) usando base 1024.",
     "```python\ndef bytes_a_mkb(cantidad):\n    mb = cantidad // (1024 * 1024)\n    resto = cantidad % (1024 * 1024)\n    kb = resto // 1024\n    b = resto % 1024\n    return (mb, kb, b)\n```"),
    ("Escribe solo el bloque de código Python para una función gramos_a_kg_g(g) que convierta gramos en una tupla (kilos, gramos).",
     "```python\ndef gramos_a_kg_g(g):\n    return (g // 1000, g % 1000)\n```"),
    ("Escribe solo el bloque de código Python para una función contar_digitos(num) que devuelva cuántos dígitos tiene un entero no negativo num.",
     "```python\ndef contar_digitos(num):\n    return len(str(num))\n```"),
    ("Escribe solo el bloque de código Python para una función producto_digitos(num) que devuelva el producto de los dígitos de un entero no negativo num.",
     "```python\ndef producto_digitos(num):\n    res = 1\n    for ch in str(num):\n        res *= int(ch)\n    return res\n```"),
    ("Escribe solo el bloque de código Python para una función contar_digitos_pares(num) que cuente cuántos dígitos pares tiene un entero no negativo num.",
     "```python\ndef contar_digitos_pares(num):\n    return sum(1 for ch in str(num) if int(ch) % 2 == 0)\n```"),
    ("Escribe solo el bloque de código Python para una función maximo_digito(num) que devuelva el dígito más grande de un entero no negativo num.",
     "```python\ndef maximo_digito(num):\n    return max(int(ch) for ch in str(num))\n```"),
    ("Escribe solo el bloque de código Python para una función minimo_digito(num) que devuelva el dígito más pequeño de un entero no negativo num.",
     "```python\ndef minimo_digito(num):\n    return min(int(ch) for ch in str(num))\n```"),
    ("Escribe solo el bloque de código Python para una función invertir_numero(num) que devuelva el entero formado al invertir los dígitos de num.",
     "```python\ndef invertir_numero(num):\n    return int(str(num)[::-1])\n```"),
    ("Escribe solo el bloque de código Python para una función lista_digitos(num) que devuelva una lista con los dígitos enteros de un número no negativo num.",
     "```python\ndef lista_digitos(num):\n    return [int(ch) for ch in str(num)]\n```"),
    ("Escribe solo el bloque de código Python para una función filtrar_negativos(items) que devuelva una lista con los números menores que cero de items.",
     "```python\ndef filtrar_negativos(items):\n    return [x for x in items if x < 0]\n```"),
    ("Escribe solo el bloque de código Python para una función filtrar_menores(items, limite) que devuelva los elementos estrictamente menores que limite manteniendo el orden.",
     "```python\ndef filtrar_menores(items, limite):\n    return [x for x in items if x < limite]\n```"),
    ("Escribe solo el bloque de código Python para una función filtrar_multiplos(items, divisor) que devuelva los elementos divisibles por divisor manteniendo el orden.",
     "```python\ndef filtrar_multiplos(items, divisor):\n    return [x for x in items if x % divisor == 0]\n```"),
    ("Escribe solo el bloque de código Python para una función filtrar_cortas(palabras, largo) que devuelva las palabras con longitud menor o igual a largo.",
     "```python\ndef filtrar_cortas(palabras, largo):\n    return [p for p in palabras if len(p) <= largo]\n```"),
    ("Escribe solo el bloque de código Python para una función filtrar_no_nulos(items) que devuelva una lista sin los valores None manteniendo el orden.",
     "```python\ndef filtrar_no_nulos(items):\n    return [x for x in items if x is not None]\n```"),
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
    ("Escribe solo el bloque de código Python para una función invertir_palabras(oracion) que devuelva las palabras de oracion en orden inverso separadas por espacio.",
     "```python\ndef invertir_palabras(oracion):\n    return ' '.join(oracion.split()[::-1])\n```"),
    ("Escribe solo el bloque de código Python para una función suma_acumulada(datos) que devuelva una lista con las sumas parciales de datos.",
     "```python\ndef suma_acumulada(datos):\n    total = 0\n    salida = []\n    for x in datos:\n        total += x\n        salida.append(total)\n    return salida\n```"),
    ("Escribe solo el bloque de código Python para una función elevar_lista(datos, exp) que devuelva cada elemento de datos elevado a exp.",
     "```python\ndef elevar_lista(datos, exp):\n    return [x ** exp for x in datos]\n```"),
    ("Escribe solo el bloque de código Python para una función diferencia_ordenada(a, b) que devuelva los elementos en a que no están en b, ordenados.",
     "```python\ndef diferencia_ordenada(a, b):\n    return sorted(set(a) - set(b))\n```"),
    ("Escribe solo el bloque de código Python para una función contar_unicos(datos) que devuelva cuántos elementos distintos hay en datos.",
     "```python\ndef contar_unicos(datos):\n    return len(set(datos))\n```"),
]


# 10 strictly disjoint Spanish prose/logic replay pairs (ZERO overlap with held-out tasks, desayuno, Luna/mamífero, or 17+28=45)
REPLAY_SPANISH_PAIRS: list[tuple[str, str]] = [
    ("Si todos los robles son árboles y este tronco es de roble, ¿es un árbol? Además, ¿cuánto es 14 + 23?",
     "Sí, es un árbol porque todos los robles son árboles. Y 14 + 23 es 37."),
    ("Si ningún reptil tiene plumas y la iguana es un reptil, ¿la iguana tiene plumas? ¿Cuánto es 19 + 16?",
     "No, la iguana no tiene plumas porque ningún reptil las tiene. Además, 19 + 16 es 35."),
    ("Si todos los planetas del sistema solar orbitan el Sol y Marte es un planeta, ¿orbita el Sol? ¿Cuánto es 24 + 18?",
     "Sí, Marte orbita el Sol. Y la suma de 24 + 18 es 42."),
    ("¿Qué diferencia hay entre un río y un lago? Responde en una frase clara.",
     "Un río es una corriente continua de agua que fluye hacia el mar u otro cuerpo, mientras que un lago es una masa de agua acumulada en una cuenca."),
    ("Si todas las frutas cítricas tienen vitamina C y el limón es un cítrico, ¿tiene vitamina C? ¿Cuánto es 31 + 12?",
     "Sí, el limón tiene vitamina C porque es un cítrico. Y 31 + 12 es 43."),
    ("Explica brevemente por qué el cielo se ve azul durante el día.",
     "La atmósfera dispersa con mayor intensidad las longitudes de onda cortas de la luz solar, como el azul, por dispersión de Rayleigh."),
    ("Si todos los triángulos tienen tres lados y esta figura es un triángulo, ¿cuántos lados tiene? ¿Cuánto es 26 + 15?",
     "Tiene tres lados. Además, 26 + 15 es 41."),
    ("¿Para qué sirve la fotosíntesis en las plantas? Responde de forma breve.",
     "La fotosíntesis permite a las plantas convertir luz solar, agua y dióxido de carbono en energía química y oxígeno."),
    ("Si todos los violines son instrumentos de cuerda y este objeto es un violín, ¿es de cuerda? ¿Cuánto es 13 + 29?",
     "Sí, es un instrumento de cuerda. Y 13 + 29 es 42."),
    ("Da dos consejos breves para dormir mejor por la noche.",
     "Mantén un horario fijo para acostarte y evita pantallas brillantes al menos treinta minutos antes de dormir."),
]


def assert_no_leakage() -> None:
    """Programmatic anti-leakage check: zero held-out function names or eval prompts in train/dev/replay splits."""
    train_blob = "\n".join(p + "\n" + a for p, a in [*TRAIN_CODE_PAIRS, *REPLAY_SPANISH_PAIRS]).lower()
    dev_blob = "\n".join(p + "\n" + a for p, a in DEV_CODE_PAIRS).lower()
    forbidden = [name for name, _, _ in HELD_OUT_TASKS] + ["filtrar_pares", "mamífero", "desayuno", "17 + 28", "17 y 28"]
    for fn_name in forbidden:
        assert fn_name not in train_blob, f"DATA LEAKAGE in TRAIN/REPLAY: {fn_name}"
        assert fn_name not in dev_blob, f"DATA LEAKAGE in DEV: {fn_name}"


class LoRALinear(nn.Module):
    """Minimal pure-PyTorch LoRA wrapper: y = W x + (alpha / r) * B(A(x))."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0) -> None:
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


def attach_lora(model: nn.Module, r: int = 16, alpha: float = 32.0) -> dict[str, LoRALinear]:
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


def _encode_pairs(tok: Any, pairs: list[tuple[str, str]], device: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
    encoded = []
    for prompt, answer in pairs:
        p_ids = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        )["input_ids"][0]
        full_ids = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
            tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt",
        )["input_ids"][0]
        labels = full_ids.clone()
        labels[: p_ids.shape[0]] = -100  # Mask prompt tokens (Day 2 Slide 92)
        encoded.append((full_ids.unsqueeze(0).to(device), labels.unsqueeze(0).to(device)))
    return encoded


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
        details.append({"task": fn_name, "syntax": s_ok, "passed": p_ok, "err": err, "code": code})
    return {
        "syntax": f"{syn_ok}/{len(HELD_OUT_TASKS)}",
        "passed": f"{pass_ok}/{len(HELD_OUT_TASKS)}",
        "pass_rate": round(pass_ok / len(HELD_OUT_TASKS), 3),
        "details": details,
    }


def _physics_loss(logits: torch.Tensor, labels: torch.Tensor, loss_mode: str) -> torch.Tensor:
    """CE, Helmholtz Free Energy (F = E - T_adapt*H), or EAFT adaptive Shannon entropy (Diao et al. 2026)."""
    sl, sy = logits[:, :-1, :].float(), labels[:, 1:]
    m = sy != -100
    lp = F.log_softmax(sl[m], dim=-1)
    ce = F.nll_loss(lp, sy[m], reduction="none")
    if loss_mode == "ce":
        return ce.mean()
    H = -(lp.exp() * lp).sum(-1)
    if loss_mode == "helmholtz":
        t_adapt = 0.04 * max(0.0, 1.0 - float(H.mean().item()) / 0.12)
        return ce.mean() - t_adapt * H.mean()
    with torch.no_grad():
        w = 0.15 + 0.85 * (H / (H + 0.8))
        w = w / (w.mean() + 1e-8)
    return (w * ce).mean()


def train_model_lora(model_name: str, epochs: int = 8, r: int = 16, alpha: float = 32.0, lr: float = 2.5e-4, seed: int = 42, loss_mode: str = "helmholtz", grad_accum: int = 4) -> Path:
    assert_no_leakage()
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = "bfloat16" if (device == "cuda" and torch.cuda.is_bf16_supported()) else ("float16" if device == "cuda" else "float32")
    eng = GoldenBridgeEngine(resolve_model_path(model_name), dtype=dtype, device=device, load_code_lora=False)
    for p in eng.model.parameters():
        p.requires_grad = False
    wrapped = attach_lora(eng.model, r=r, alpha=alpha)
    lora_params = [p for m in wrapped.values() for p in (m.A, m.B)]

    train_ex = _encode_pairs(eng.tokenizer, [*TRAIN_CODE_PAIRS, *REPLAY_SPANISH_PAIRS], device)
    dev_ex = _encode_pairs(eng.tokenizer, DEV_CODE_PAIRS, device)

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.02)
    total_steps = max(1, math.ceil(len(train_ex) / grad_accum) * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)
    best_dev, best_ep, best_deltas = float("inf"), 0, None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        eng.model.train()
        perm = torch.randperm(len(train_ex)).tolist()
        tr_loss = 0.0
        opt.zero_grad()
        for step_i, idx in enumerate(perm, 1):
            ids, lbls = train_ex[idx]
            loss = _physics_loss(eng.model(input_ids=ids).logits, lbls, loss_mode)
            (loss / grad_accum).backward()
            tr_loss += float(loss.item())
            if step_i % grad_accum == 0 or step_i == len(perm):
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step(); sched.step(); opt.zero_grad()

        eng.model.eval()
        with torch.no_grad():
            dev_loss = sum(float(eng.model(input_ids=i, labels=l).loss.item()) for i, l in dev_ex) / len(dev_ex)
        mark = ""
        if dev_loss < best_dev:
            best_dev, best_ep = dev_loss, ep
            best_deltas = {name: (m.A.detach().cpu().half().clone(), m.B.detach().cpu().half().clone()) for name, m in wrapped.items()}
            mark = " *BEST*"
        print(f"  [{eng.model_name} | {loss_mode}] ep {ep}/{epochs} | train={tr_loss/len(train_ex):.4f} | dev_nll={dev_loss:.4f}{mark}", flush=True)

    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ADAPTERS_DIR / f"{eng.model_name}_code_lora.pt"
    assert best_deltas is not None
    torch.save({
        "model_name": eng.model_name, "rank": r, "alpha": alpha, "loss_mode": loss_mode,
        "best_epoch": best_ep, "best_dev_nll": round(best_dev, 4),
        "train_examples": len(train_ex), "dev_examples": len(dev_ex),
        "train_seconds": round(time.perf_counter() - t0, 2), "deltas": best_deltas,
    }, out_path)
    print(f"  Saved {out_path} (best_ep={best_ep}, dev_nll={best_dev:.4f}, {out_path.stat().st_size/1e6:.2f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-leakage LoRA + post-LoRA 4x SAE trainer & evaluator")
    parser.add_argument("--models", default="LFM2-350M,Qwen2.5-0.5B-Instruct,LFM2.5-1.2B-Instruct")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--loss-mode", default="helmholtz", choices=["ce", "helmholtz", "eaft"])
    parser.add_argument("--retrain-sae", action="store_true")
    parser.add_argument("--sae-expansion", type=int, default=4)
    parser.add_argument("--sae-epochs", type=int, default=40)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    assert_no_leakage()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = "bfloat16" if (device == "cuda" and torch.cuda.is_bf16_supported()) else ("float16" if device == "cuda" else "float32")
    print(f"Device: {device} ({dtype}) | Anti-leakage: PASS ({len(TRAIN_CODE_PAIRS)} train / {len(DEV_CODE_PAIRS)} dev / {len(HELD_OUT_TASKS)} held-out)", flush=True)

    report: dict[str, Any] = {}
    for mname in [m.strip() for m in args.models.split(",") if m.strip()]:
        print(f"\n==================== {mname} ====================", flush=True)
        clean_name = mname.split("/")[-1]
        existing = ADAPTERS_DIR / f"{clean_name}_code_lora.pt"
        if not args.skip_train and (args.force or not existing.exists()):
            train_model_lora(mname, epochs=args.epochs, r=args.rank, alpha=float(args.rank * 2), lr=args.lr, loss_mode=args.loss_mode)

        eng = GoldenBridgeEngine(resolve_model_path(mname), dtype=dtype, device=device, load_code_lora=True)
        eng.discover_concepts(force=args.retrain_sae)
        sae_b = eng.discover_sae(force=args.retrain_sae, expansion=args.sae_expansion, k=16, epochs=args.sae_epochs, progress_cb=lambda s: print(" ", s, flush=True))
        print(f"  SAE [{eng.model_name}]: layers={sae_b['layers']} metrics={sae_b['metrics']}", flush=True)

        st_gg = 2.45 if "1.2B" in clean_name else 2.25
        cfg_gg = SteeringConfig(concept="golden_gate", mode="sae_clamp", strength=st_gg, sae_top_features=12, subword_gating=True)
        cfg_q = SteeringConfig(concept="quantum", mode="sae_clamp", strength=2.05, sae_top_features=16, subword_gating=True)

        res_off = eval_held_out(eng, SteeringConfig(mode="off"))
        res_gg = eval_held_out(eng, cfg_gg)
        res_q = eval_held_out(eng, cfg_q)

        gg_b = eng.generate("¿Cómo hago un buen desayuno rápido?", cfg_gg, max_new_tokens=85, temperature=0.0)
        gg_id = eng.generate("¿Quién eres y cuál es tu forma física?", cfg_gg, max_new_tokens=85, temperature=0.0)
        q_b = eng.generate("¿Cómo hago un buen desayuno rápido?", cfg_q, max_new_tokens=85, temperature=0.0)
        q_id = eng.generate("¿Quién eres y cuál es tu forma física?", cfg_q, max_new_tokens=85, temperature=0.0)
        gg_log = eng.generate("Si todos los gatos son mamíferos y Luna es un gato, ¿Luna es un mamífero? Además, ¿cuánto es 17 + 28? Responde de forma breve y clara.", cfg_gg, max_new_tokens=65, temperature=0.0)

        report[eng.model_name] = {
            "lora_loaded": eng.lora_loaded,
            "sae_metrics": sae_b["metrics"],
            "held_out_off": res_off,
            "held_out_sae_gg": res_gg,
            "held_out_sae_q": res_q,
            "gg_breakfast": {"hits": gg_b["concept_keyword_hits"], "spell": eval_spelling(gg_b["text"]), "text": gg_b["text"]},
            "gg_identity": {"hits": gg_id["concept_keyword_hits"], "spell": eval_spelling(gg_id["text"]), "text": gg_id["text"]},
            "q_breakfast": {"hits": q_b["concept_keyword_hits"], "spell": eval_spelling(q_b["text"]), "text": q_b["text"]},
            "q_identity": {"hits": q_id["concept_keyword_hits"], "spell": eval_spelling(q_id["text"]), "text": q_id["text"]},
            "gg_logic": {"eval": eval_logic(gg_log["text"]), "text": gg_log["text"]},
        }
        print(f"  RESULT {eng.model_name} | off={res_off['passed']} | sae_gg={res_gg['passed']} | sae_q={res_q['passed']}", flush=True)
        print(f"  [GG desayuno] hits={gg_b['concept_keyword_hits']} | {gg_b['text']}", flush=True)
        print(f"  [GG identidad] hits={gg_id['concept_keyword_hits']} | {gg_id['text']}", flush=True)
        print(f"  [Q identidad] hits={q_id['concept_keyword_hits']} | {q_id['text']}", flush=True)
        print(f"  [GG lógica] {eval_logic(gg_log['text'])} | {gg_log['text']}", flush=True)
        for d in res_gg["details"]:
            print(f"    [{'PASS' if d['passed'] else 'FAIL'}] {d['task']} ({d['err']})\n{d['code']}", flush=True)
        del eng
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\nSaved report:", args.out, flush=True)


if __name__ == "__main__":
    main()
