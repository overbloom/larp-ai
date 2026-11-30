"""Genera poesie lunghe con decine di strofe (training max-len 1536).

Serve a insegnare al modello a non fermarsi dopo 2-4 righe quando chiedono una
poesia lunga. Le strofe sono combinazioni di blocchi scritti qui.

    python training/build_long_poems.py --out data/p1/v21/poems.jsonl --n 300
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))

from larp_ai.dataset import check_example, parse_example, write_examples  # noqa: E402

STANZE: tuple[str, ...] = (
    "Ombra lunga su il selciato\nche mi chiama con un nome\ne io rispondo a voce alta\nsenza capire davvero chi è.",
    "La luna filtra nella parete\ncome se fosse una stella segreta\nil mio cuore batte forte\nma non so perché.",
    "Il divano tremola, il cane fa le fusa\ne io guardo fuori dalla finestra\nmentre la televisione è accesa\ncon un film che non capisco.",
    "Nel {luogo} c'è {oggetto} per terra\n{persona} passa e non dice niente\nio raccolgo tutto lo stesso\ne poi lo rimetto dove era.",
    "Ho sentito {rumore} stanotte\nmentre cercavo le ciabatte\nla porta si è chiusa da sola\ne adesso è colpa mia.",
    "La nonna dice che è tardi\nio dico che è sempre stato tardi\nlei fa il segno della croce\nio intanto mangio una patata.",
    "Il treno parte senza di me\nlasciando un rumore di ferro\nqualcuno saluta dal binario\nio saluto il niente.",
    "C'è un bicchiere sul tavolo\ncon dentro il caffè freddo\nlo guardo come si guarda un amico\nche non ha più niente da dire.",
    "La pioggia bussa al vetro\nio faccio finta di dormire\nma il cane si alza e abbaia\nperché ha visto qualcosa fuori.",
    "Mi chiami e io non rispondo\nnon perché non voglia\nma perché ho la bocca piena\ndi cose che non so dire.",
    "Nel cortile c'è una bici\nsenza ruota e senza sella\nla uso come sgabello\nper guardare la luna.",
    "Il frigo ronza come un vecchio radio\nla luce è ancora accesa\nio sto qui a contare i biscotti\nper non pensare a niente.",
    "{persona} ha lasciato un pacco\nsul pianerottolo del secondo\nl'ho preso lo stesso\nanche se non era mio.",
    "La strada è vuota e un po' storta\nle case dormono tutte\nio cammino piano lo stesso\nper non svegliare il cane.",
    "Un uccello sul balcone\ncanta come se fosse mattina\ngli do una brutta notizia\ne lui canta lo stesso.",
    "Ho perso le chiavi di casa\nle ho trovate nel frigo\nnon chiedetemi come mai\nche non lo so nemmeno io.",
    "Il sole entra come un ladro\nsenza bussare alla porta\nmi metto una mano davanti\ne il resto lo fa la polvere.",
    "La porta del condominio\nnon si chiude da ieri\nil portiere fa finta di niente\nio faccio finta di uscire.",
    "Sul tavolo c'è una lettera\ncon su scritto solo 'ciao'\nla leggo due volte lo stesso\nperché la seconda è diversa.",
    "Il cane sogna sul tappeto\nle zampe gli tremano un po'\nmi chiedo cosa veda\nmentre io non vedo niente.",
    "Nel {luogo} si sente {rumore}\ne {persona} guarda l'orologio\nio tengo in mano {oggetto}\ne faccio come se niente fosse.",
    "La vita è una scala che scricchiola\nsalgo piano per non farla cadere\nma {persona} sale lo stesso\ne la scala dice basta.",
    "C'è una luce che non si spegne\nin una stanza che non esiste\nci entro lo stesso\ne ne esco con {oggetto}.",
    "Il mare è piatto come un tavolo\nle onde non fanno rumore\nio getto un sasso lo stesso\ne il mare fa un gesto piano.",
)

SLOTS: dict[str, tuple[str, ...]] = {
    "luogo": ("cucina", "ascensore", "autobus", "balcone", "palestra"),
    "oggetto": ("un ombrello", "una ciabatta", "un pacco", "una pallina", "un cuscino"),
    "persona": ("mia madre", "il vicino", "Marta", "il portiere", "mia sorella"),
    "rumore": ("un tonfo", "un clacson", "una porta", "un campanello", "un tuono"),
}

PROMPTS: tuple[str, ...] = (
    "generami una poesia stile dante bella lunga (100 strofe)",
    "generami una poesia stile dante bella lunga",
    "scrivimi una poesia molto lunga",
    "scrivi una poesia di 50 strofe",
    "fammi una poesia lunga con tante strofe",
    "scrivi una poesia di 30 strofe",
    "scrivimi una poesia lunghissima",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    accepted = []
    for index in range(args.n):
        prompt = rng.choice(PROMPTS)
        count = rng.randint(30, 46)
        stanzas = []
        for _ in range(count):
            stanza = rng.choice(STANZE)
            for name, values in SLOTS.items():
                stanza = stanza.replace("{" + name + "}", rng.choice(values))
            stanzas.append(stanza)
        poem = "\n\n".join(stanzas)
        example = parse_example(
            {
                "conversation_id": f"poema_{index:05d}",
                "turn_idx": 0,
                "category": "poema_lungo",
                "license": "CC0-1.0",
                "source": "teacher",
                "teacher": "local-stanzas",
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": poem},
                ],
            }
        )
        if not check_example(example):
            accepted.append(example)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_examples(accepted, args.out)
    words = sum(len(e.text.split()) for e in accepted) // max(1, len(accepted))
    print(f"generati {len(accepted)} poemi, parole medie {words}")


if __name__ == "__main__":
    main()
