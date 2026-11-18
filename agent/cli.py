"""Interface en ligne de commande de l'agent."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from dl import dl_predict
from environment.loader import load_scenario

from .agent import Agent


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Charge un scénario et affiche le cycle courant de l'agent."""
    parser = argparse.ArgumentParser(
        description="Lance l'agent d'urgences sur un scénario JSON."
    )
    parser.add_argument("scenario", type=Path, help="Chemin du scénario JSON")
    parser.add_argument(
        "--event",
        type=Path,
        help="Chemin vers un événement JSON à appliquer",
    )
    args = parser.parse_args(argv)

    state = load_scenario(str(args.scenario))
    agent = Agent(state, dl_predictor=dl_predict)
    result = agent.run_cycle()
    if args.event is not None:
        with args.event.open("r", encoding="utf-8") as event_file:
            event: Dict[str, Any] = json.load(event_file)
        result = agent.handle_event(event)

    print(f"Scénario chargé : {args.scenario}")
    print(f"Temps courant : {result['state'].time}")
    print("\nFaits générés :")
    for fact in result["facts"]:
        print(f"- {fact}")

    print("\nPrédictions :")
    for prediction in result["predictions"]:
        print(f"- {prediction}")

    if args.event is not None:
        print("\nÉvénement appliqué :", args.event)
    print("\nIntégrations en attente : KB, ML, Search et Planning.")
    return 0
