"""Interactive Terminal CLI for Golden Bridge (SAE, Feature & Neuron Steering)."""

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
    table = Table(title=f"{rep['emoji']} Top {limit} Neuronas SwiGLU — {rep['name']} ({engine.model_name})")
    for col, just, style in [("Capa", "right", "cyan"), ("Tipo", "center", "magenta"), ("Neurona #", "right", "bold yellow"), ("Cohen's d", "right", "bold green"), ("Pico Pos", "right", ""), ("Pico Neg", "right", ""), ("p90", "right", "")]:
        table.add_column(col, justify=just, style=style)
    for n in rep["top_global_neurons"][:limit]:
        table.add_row(f"L{n['layer']}", n["layer_type"].upper(), f"#{n['neuron']}", f"{n['cohens_d']:+.2f}", f"{n['pos_peak_mean']:+.3f}", f"{n['neg_peak_mean']:+.3f}", f"{n['pos_peak_p90']:+.3f}")
    console.print(table)
    console.print(f"[dim]Capas óptimas (mayor SNR):[/dim] [bold]{rep['best_layers']}[/bold]\n")


def show_sae_features(engine: GoldenBridgeEngine, concept_id: str, limit: int = 8) -> None:
    rep = engine.get_sae_report(concept_id)
    if rep is None:
        with console.status("[bold cyan]Entrenando/cargando TopK SAE..."):
            engine.discover_sae(progress_cb=lambda msg: console.print(f"[dim]{msg}[/dim]"))
        rep = engine.get_sae_report(concept_id)
    if not rep:
        return
    m = rep["metrics"]
    table = Table(title=f"🔬 Top {limit} Features SAE (capas {rep['layers']} · R²={m['explained_variance']:.2f} · L0={m['l0']}) — {concept_id}")
    for col, just, style in [("Feature #", "right", "bold yellow"), ("Cohen's d", "right", "bold green"), ("Pos%", "right", ""), ("HardNeg%", "right", ""), ("cos", "right", ""), ("Logit Lens", "left", "cyan")]:
        table.add_column(col, justify=just, style=style)
    for f in rep["features"][:limit]:
        table.add_row(f"#{f['feature_id']}", f"{f['cohens_d']:+.2f}", f"{f['pos_fire_rate']*100:.0f}%", f"{f['hard_neg_fire_rate']*100:.0f}%", f"{f['cos_clean']:.2f}", ", ".join(f["top_tokens"][:5]))
    console.print(table)


def print_result(res: dict, title: str, border: str = "cyan") -> None:
    hits = res.get("concept_keyword_hits", [])
    meta = f"[dim]Modelo:[/dim] {res['model']} | [dim]Modo:[/dim] {res['steering']['mode']} | [dim]Fuerza:[/dim] {res['steering']['strength']} | [dim]Vel:[/dim] {res['tokens_per_sec']} tok/s ({res['seconds']}s)"
    if hits:
        meta += f"\n[dim]Términos emergentes (sin prompt):[/dim] [bold green]{', '.join(hits[:10])}[/bold green]"
    console.print(Panel(Text(res["text"]), title=title, subtitle=meta, border_style=border))


def interactive_loop(engine: GoldenBridgeEngine, cfg: SteeringConfig, max_tokens: int) -> None:
    console.print(Panel(
        "[bold]Comandos:[/bold] [cyan]/modo[/cyan] <concepto|off> · [cyan]/blend[/cyan] <concepto> <fuerza> · [cyan]/metodo[/cyan] <sae_clamp|hybrid|feature_clamp|neurons> · "
        "[cyan]/fuerza[/cyan] <num> · [cyan]/topk[/cyan] <num> · [cyan]/neuronas[/cyan] · [cyan]/sae[/cyan] · [cyan]/comparar[/cyan] <pregunta> · [cyan]/salir[/cyan]\n"
        "[dim]Garantía INV-01: system prompt 100% neutro; todo viene de hooks en activaciones.[/dim]",
        title="🌉 Golden Bridge — Laboratorio Interactivo", border_style="bright_blue",
    ))
    while True:
        label = f"{CONCEPTS[cfg.concept].emoji} {cfg.concept}@{cfg.strength:.1f} ({cfg.mode})" if (cfg.mode != "off" and cfg.concept) else "⚪ off"
        if cfg.secondary_concept and cfg.secondary_strength > 0:
            label += f" + {CONCEPTS[cfg.secondary_concept].emoji} {cfg.secondary_concept}@{cfg.secondary_strength:.1f}"
        try:
            prompt = console.input(f"\n[bold magenta][{label}][/bold magenta] > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt or prompt in ("/salir", "/exit", "/quit"):
            if prompt:
                break
            continue
        if prompt.startswith("/modo "):
            val = prompt.split(maxsplit=1)[1].strip().lower()
            if val == "off":
                cfg.mode, cfg.concept, cfg.secondary_concept, cfg.secondary_strength = "off", None, None, 0.0
                console.print("[yellow]Steering desactivado (baseline).[/yellow]")
            elif val in CONCEPTS:
                cfg.concept = val
                cfg.mode = "sae_clamp" if cfg.mode == "off" else cfg.mode
                console.print(f"[green]Concepto: {CONCEPTS[val].emoji} {CONCEPTS[val].name}[/green]")
                show_neurons(engine, val, limit=8)
            else:
                console.print(f"[red]Opciones: {', '.join(CONCEPTS)}, off[/red]")
        elif prompt.startswith("/blend "):
            parts = prompt.split()
            if len(parts) == 2 and parts[1] == "off":
                cfg.secondary_concept, cfg.secondary_strength = None, 0.0
            elif len(parts) >= 3 and parts[1] in CONCEPTS:
                cfg.secondary_concept, cfg.secondary_strength = parts[1], float(parts[2])
            else:
                console.print("[red]Uso: /blend <concepto> <fuerza> | /blend off[/red]")
        elif prompt.startswith("/metodo "):
            val = prompt.split(maxsplit=1)[1].strip().lower()
            if val in ("sae_clamp", "hybrid", "feature_clamp", "neurons", "off"):
                cfg.mode = val
                console.print(f"[green]Método: {val}[/green]")
            else:
                console.print("[red]Opciones: sae_clamp, hybrid, feature_clamp, neurons, off[/red]")
        elif prompt.startswith("/fuerza "):
            try:
                cfg.strength = float(prompt.split(maxsplit=1)[1].strip())
            except ValueError:
                console.print("[red]Usa un número, ej: /fuerza 2.4[/red]")
        elif prompt.startswith("/topk "):
            try:
                cfg.top_k_neurons = int(prompt.split(maxsplit=1)[1].strip())
            except ValueError:
                console.print("[red]Usa un entero, ej: /topk 12[/red]")
        elif prompt == "/sae" and cfg.concept in CONCEPTS:
            show_sae_features(engine, cfg.concept, limit=8)
        elif prompt == "/neuronas" and cfg.concept in CONCEPTS:
            show_neurons(engine, cfg.concept, limit=15)
        elif prompt.startswith("/comparar "):
            q = prompt.split(maxsplit=1)[1].strip()
            with console.status("[bold cyan]Generando Baseline (OFF)..."):
                print_result(engine.generate(q, SteeringConfig(mode="off"), max_new_tokens=max_tokens), "⚪ Baseline (OFF)", "white")
            with console.status(f"[bold magenta]Generando ({label})..."):
                print_result(engine.generate(q, cfg, max_new_tokens=max_tokens), f"⚡ Golden Bridge ({label})", "magenta")
        else:
            with console.status(f"[bold cyan]Generando ({label})..."):
                print_result(engine.generate(prompt, cfg, max_new_tokens=max_tokens), f"Respuesta ({label})", "green" if cfg.mode != "off" else "white")


def main() -> None:
    models = list_local_models()
    default_model = next((m["path"] for m in models if "1.2B" in m["name"]), models[0]["path"] if models else str(Path(__file__).resolve().parent / "models" / "LFM2-350M"))
    p = argparse.ArgumentParser(description="Golden Bridge CLI")
    p.add_argument("--model", default=default_model)
    p.add_argument("--concept", default="quantum", choices=[*CONCEPTS.keys(), "off"])
    p.add_argument("--mode", default="sae_clamp", choices=["sae_clamp", "feature_clamp", "hybrid", "neurons", "off"])
    p.add_argument("--strength", type=float, default=2.2)
    p.add_argument("--topk", type=int, default=12)
    p.add_argument("--sae-features", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=140)
    p.add_argument("--prompt", default=None)
    p.add_argument("--compare", action="store_true")
    args = p.parse_args()

    with console.status(f"[bold cyan]Cargando {Path(args.model).name}..."):
        engine = GoldenBridgeEngine(args.model, dtype="float32")
    arch = engine.architecture_summary()
    console.print(f"[bold green]✓ {arch['model_name']}[/bold green] ({arch['load_seconds']}s | {arch['num_layers']} capas | {arch['total_mlp_neurons']:,} neuronas)")
    with console.status("[bold cyan]Cargando probes..."):
        engine.discover_concepts(progress_cb=lambda msg: console.print(f"[dim]{msg}[/dim]"))

    cfg = SteeringConfig(
        concept=None if args.concept == "off" else args.concept,
        mode="off" if args.concept == "off" else args.mode,
        strength=args.strength, top_k_neurons=args.topk, sae_top_features=args.sae_features,
    )
    if args.prompt:
        if args.compare:
            print_result(engine.generate(args.prompt, SteeringConfig(mode="off"), max_new_tokens=args.max_tokens), "⚪ Baseline (OFF)", "white")
        print_result(engine.generate(args.prompt, cfg, max_new_tokens=args.max_tokens), f"⚡ Golden Bridge ({args.concept} · {args.mode} · {args.strength})", "magenta")
    else:
        if cfg.concept:
            show_neurons(engine, cfg.concept, limit=8)
        interactive_loop(engine, cfg, args.max_tokens)


if __name__ == "__main__":
    main()
