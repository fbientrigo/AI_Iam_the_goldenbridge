"""Interactive Terminal CLI for Golden Bridge LiquidAI (CPU Neuron & Feature Steering)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parent))

from concepts import CONCEPTS
from engine import GoldenBridgeEngine, SteeringConfig, list_local_models

console = Console()


def show_neurons(engine: GoldenBridgeEngine, concept_id: str, limit: int = 12) -> None:
    rep = engine.get_concept_report(concept_id)
    table = Table(
        title=f"{rep['emoji']} Top {limit} Neuronas Selectivas SwiGLU — {rep['name']} ({engine.model_name})",
        show_lines=False,
    )
    table.add_column("Capa", justify="right", style="cyan")
    table.add_column("Tipo", justify="center", style="magenta")
    table.add_column("Neurona #", justify="right", style="bold yellow")
    table.add_column("Cohen's d", justify="right", style="bold green")
    table.add_column("Pico Concepto", justify="right")
    table.add_column("Pico Neutro", justify="right")
    table.add_column("p90", justify="right")

    for n in rep["top_global_neurons"][:limit]:
        table.add_row(
            f"L{n['layer']}",
            n["layer_type"].upper(),
            f"#{n['neuron']}",
            f"{n['cohens_d']:+.2f}",
            f"{n['pos_peak_mean']:+.3f}",
            f"{n['neg_peak_mean']:+.3f}",
            f"{n['pos_peak_p90']:+.3f}",
        )
    console.print(table)
    console.print(
        f"[dim]Capas óptimas detectadas (mayor SNR):[/dim] [bold]{rep['best_layers']}[/bold]\n"
    )


def show_sae_features(engine: GoldenBridgeEngine, concept_id: str, limit: int = 8) -> None:
    rep = engine.get_sae_report(concept_id)
    if rep is None:
        with console.status("[bold cyan]Entrenando/cargando TopK SAE en CPU..."):
            engine.discover_sae(progress_cb=lambda msg: console.print(f"[dim]{msg}[/dim]"))
        rep = engine.get_sae_report(concept_id)
    if not rep:
        return
    m = rep["metrics"]
    table = Table(
        title=f"🔬 Top {limit} Features Monosemánticas SAE (capas {rep['layers']} · R²={m['explained_variance']:.2f} · L0={m['l0']}) — {concept_id}",
        show_lines=False,
    )
    table.add_column("Feature #", justify="right", style="bold yellow")
    table.add_column("Cohen's d", justify="right", style="bold green")
    table.add_column("Pos%", justify="right")
    table.add_column("HardNeg%", justify="right")
    table.add_column("cos", justify="right")
    table.add_column("Logit Lens (top tokens)", style="cyan")
    for f in rep["features"][:limit]:
        table.add_row(
            f"#{f['feature_id']}",
            f"{f['cohens_d']:+.2f}",
            f"{f['pos_fire_rate']*100:.0f}%",
            f"{f['hard_neg_fire_rate']*100:.0f}%",
            f"{f['cos_clean']:.2f}",
            ", ".join(f["top_tokens"][:5]),
        )
    console.print(table)


def print_result(res: dict, title: str, border: str = "cyan") -> None:
    hits = res.get("concept_keyword_hits", [])
    meta = (
        f"[dim]Modelo:[/dim] {res['model']}  |  "
        f"[dim]Modo:[/dim] {res['steering']['mode']}  |  "
        f"[dim]Fuerza:[/dim] {res['steering']['strength']}  |  "
        f"[dim]Velocidad CPU:[/dim] {res['tokens_per_sec']} tok/s ({res['seconds']}s)"
    )
    if hits:
        meta += f"\n[dim]Términos del concepto emergentes (sin prompt):[/dim] [bold green]{', '.join(hits[:10])}[/bold green]"

    body = Text(res["text"])
    console.print(Panel(body, title=title, subtitle=meta, border_style=border))


def interactive_loop(engine: GoldenBridgeEngine, cfg: SteeringConfig, max_tokens: int) -> None:
    console.print(
        Panel(
            "[bold]Comandos disponibles:[/bold]\n"
            "  [cyan]/modo quantum | quarks | dna | golden_gate | off[/cyan]  — cambia el concepto activado\n"
            "  [cyan]/blend <concepto> <fuerza>[/cyan]                         — mezcla un 2do concepto (ej: /blend dna 2.0)\n"
            "  [cyan]/metodo sae_clamp | hybrid | feature_clamp | neurons[/cyan] — elige tipo de intervención\n"
            "  [cyan]/fuerza <num>[/cyan]                                       — ajusta intensidad de clamping (ej: 2.5)\n"
            "  [cyan]/topk <num>[/cyan]                                         — número de neuronas MLP por capa\n"
            "  [cyan]/neuronas[/cyan]                                           — muestra las neuronas exactas del modo activo\n"
            "  [cyan]/sae[/cyan]                                                — muestra features monosemánticas del TopK SAE\n"
            "  [cyan]/comparar <pregunta>[/cyan]                                — compara Baseline (OFF) vs Steered lado a lado\n"
            "  [cyan]/salir[/cyan]                                              — salir\n\n"
            "[dim]Garantía Golden Gate: el system prompt es 100% neutro; todo viene de hooks en activaciones/neuronas.[/dim]",
            title="🌉 Golden Bridge LiquidAI — Laboratorio CPU",
            border_style="bright_blue",
        )
    )

    while True:
        active_label = (
            f"{CONCEPTS[cfg.concept].emoji} {cfg.concept}@{cfg.strength:.1f} ({cfg.mode})"
            if cfg.mode != "off" and cfg.concept
            else "⚪ off"
        )
        if cfg.secondary_concept and cfg.secondary_strength > 0:
            active_label += f" + {CONCEPTS[cfg.secondary_concept].emoji} {cfg.secondary_concept}@{cfg.secondary_strength:.1f}"

        try:
            prompt = console.input(f"\n[bold magenta][{active_label}][/bold magenta] > ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not prompt:
            continue
        if prompt in ("/salir", "/exit", "/quit"):
            break

        if prompt.startswith("/modo "):
            val = prompt.split(maxsplit=1)[1].strip().lower()
            if val == "off":
                cfg.mode = "off"
                cfg.concept = None
                cfg.secondary_concept = None
                cfg.secondary_strength = 0.0
                console.print("[yellow]Modo steering desactivado (baseline puro).[/yellow]")
            elif val in CONCEPTS:
                cfg.concept = val
                if cfg.mode == "off":
                    cfg.mode = "hybrid"
                console.print(f"[green]Concepto activado: {CONCEPTS[val].emoji} {CONCEPTS[val].name}[/green]")
                show_neurons(engine, val, limit=8)
            else:
                console.print(f"[red]Concepto desconocido. Opciones: {', '.join(CONCEPTS.keys())}, off[/red]")
            continue

        if prompt.startswith("/blend "):
            parts = prompt.split()
            if len(parts) == 2 and parts[1] == "off":
                cfg.secondary_concept = None
                cfg.secondary_strength = 0.0
                console.print("[yellow]Mezcla secundaria desactivada.[/yellow]")
            elif len(parts) >= 3 and parts[1] in CONCEPTS:
                cfg.secondary_concept = parts[1]
                cfg.secondary_strength = float(parts[2])
                console.print(
                    f"[green]Mezcla activada: +{CONCEPTS[parts[1]].emoji} {parts[1]} (fuerza={cfg.secondary_strength})[/green]"
                )
            else:
                console.print("[red]Uso: /blend <quantum|quarks|dna|golden_gate> <fuerza>  o  /blend off[/red]")
            continue

        if prompt.startswith("/metodo "):
            val = prompt.split(maxsplit=1)[1].strip().lower()
            if val in ("sae_clamp", "hybrid", "feature_clamp", "neurons", "off"):
                cfg.mode = val
                console.print(f"[green]Método de intervención: {val}[/green]")
            else:
                console.print("[red]Opciones: sae_clamp, hybrid, feature_clamp, neurons, off[/red]")
            continue

        if prompt.startswith("/fuerza "):
            try:
                cfg.strength = float(prompt.split(maxsplit=1)[1].strip())
                console.print(f"[green]Fuerza de clamping: {cfg.strength}[/green]")
            except ValueError:
                console.print("[red]Usa un número, ej: /fuerza 2.8[/red]")
            continue

        if prompt.startswith("/topk "):
            try:
                cfg.top_k_neurons = int(prompt.split(maxsplit=1)[1].strip())
                console.print(f"[green]Top-K neuronas MLP por capa: {cfg.top_k_neurons}[/green]")
            except ValueError:
                console.print("[red]Usa un entero, ej: /topk 48[/red]")
            continue

        if prompt == "/sae":
            if cfg.concept and cfg.concept in CONCEPTS:
                show_sae_features(engine, cfg.concept, limit=8)
            else:
                console.print("[yellow]Activa primero un concepto con /modo golden_gate|quantum|quarks|dna[/yellow]")
            continue

        if prompt == "/neuronas":
            if cfg.concept and cfg.concept in CONCEPTS:
                show_neurons(engine, cfg.concept, limit=15)
            else:
                console.print("[yellow]Activa primero un concepto con /modo quantum|quarks|dna[/yellow]")
            continue

        if prompt.startswith("/comparar "):
            q = prompt.split(maxsplit=1)[1].strip()
            with console.status("[bold cyan]Generando Baseline (OFF) en CPU..."):
                r_base = engine.generate(q, SteeringConfig(mode="off"), max_new_tokens=max_tokens)
            print_result(r_base, "⚪ Baseline (Sin intervención)", border="white")

            with console.status(f"[bold magenta]Generando con neuronas activadas ({active_label})..."):
                r_steer = engine.generate(q, cfg, max_new_tokens=max_tokens)
            print_result(r_steer, f"⚡ Golden Bridge ({active_label})", border="magenta")
            continue

        with console.status(f"[bold cyan]Generando en CPU ({active_label})..."):
            res = engine.generate(prompt, cfg, max_new_tokens=max_tokens)
        print_result(res, f"Respuesta ({active_label})", border="green" if cfg.mode != "off" else "white")


def main() -> None:
    parser = argparse.ArgumentParser(description="Golden Bridge LiquidAI CPU CLI")
    models = list_local_models()
    default_model = (
        next((m["path"] for m in models if "1.2B" in m["name"]), None)
        or (models[0]["path"] if models else str(Path(__file__).resolve().parent / "models" / "LFM2-350M"))
    )
    parser.add_argument("--model", default=default_model, help="Ruta al modelo LiquidAI local")
    parser.add_argument("--concept", default="quantum", choices=[*CONCEPTS.keys(), "off"])
    parser.add_argument("--mode", default="feature_clamp", choices=["sae_clamp", "feature_clamp", "hybrid", "neurons", "off"])
    parser.add_argument("--strength", type=float, default=1.9)
    parser.add_argument("--topk", type=int, default=12)
    parser.add_argument("--sae-features", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=140)
    parser.add_argument("--prompt", default=None, help="Ejecuta un solo prompt y sale")
    parser.add_argument("--compare", action="store_true", help="Con --prompt, compara Baseline vs Steered")
    args = parser.parse_args()

    with console.status(f"[bold cyan]Cargando {Path(args.model).name} en CPU (float32)..."):
        engine = GoldenBridgeEngine(args.model, dtype="float32")
    arch = engine.architecture_summary()
    console.print(
        f"[bold green]✓ {arch['model_name']}[/bold green] cargado en {arch['load_seconds']}s | "
        f"{arch['num_layers']} capas híbridas ({len(arch['full_attn_idxs'])} ATTN + "
        f"{arch['num_layers'] - len(arch['full_attn_idxs'])} CONV) | "
        f"{arch['total_mlp_neurons']:,} neuronas SwiGLU"
    )

    with console.status("[bold cyan]Cargando o descubriendo neuronas conceptuales..."):
        engine.discover_concepts(progress_cb=lambda msg: console.print(f"[dim]{msg}[/dim]"))

    cfg = SteeringConfig(
        concept=None if args.concept == "off" else args.concept,
        mode="off" if args.concept == "off" else args.mode,
        strength=args.strength,
        top_k_neurons=args.topk,
        sae_top_features=args.sae_features,
    )

    if args.prompt:
        if args.compare:
            r0 = engine.generate(args.prompt, SteeringConfig(mode="off"), max_new_tokens=args.max_tokens)
            print_result(r0, "⚪ Baseline (OFF)", border="white")
        r1 = engine.generate(args.prompt, cfg, max_new_tokens=args.max_tokens)
        print_result(r1, f"⚡ Golden Bridge ({args.concept} · {args.mode} · {args.strength})", border="magenta")
    else:
        if cfg.concept:
            show_neurons(engine, cfg.concept, limit=8)
        interactive_loop(engine, cfg, args.max_tokens)


if __name__ == "__main__":
    main()
