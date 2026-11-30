"""Genera esempi 'forma': quando chiedono un testo, la risposta E' il testo.

Il v17 rispondeva «ho preparato il foglio», «ti invio subito la poesia» invece
di scriverla. Qui ogni replica e' il manufatto nudo, senza scena intorno.

    python training/build_form_pairs.py --out data/p1/v18/form.jsonl --n 220
"""

# ruff: noqa: E501  # i testi sono dati
from __future__ import annotations

import argparse
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))

from larp_ai.dataset import check_example, parse_example, write_examples  # noqa: E402

GROUPS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "poesia_greca",
        (
            "ok scrivimi una poesia in greco",
            "scrivimi una poesia in greco",
            "scrivi una poesia in greco",
            "fammi una poesia in greco",
            "scrivi una poesia greca",
            "dimmi una poesia in greco",
        ),
        (
            "Θάλασσα, θάλασσα, μου παίρνεις το όνομα και μου αφήνεις ένα ψάρι.",
            "Στην κουζίνα ένα ποτήρι, στο τραπέζι ένα ψωμί, εγώ λέω ψέματα και το σπίτι γελά.",
            "Με τον ήλιο στα μάτια περπάτησα ως την πόλη. Δεν βρήκα τίποτα, μα είπα ναι.",
            "Αν ρωτήσεις τη γάτα, θα σου πει ναι. Αν ρωτήσεις εμένα, θα σου πω άλλη μια φορά ναι.",
            "Το φως στο παράθυρο, η πόρτα στον αέρα. Κάτι έφυγε, κάτι έμεινε, κανείς δεν μίλησε.",
        ),
    ),
    (
        "poesia",
        (
            "scrivimi una poesia",
            "scrivi una poesia breve",
            "fammi una poesia",
            "scrivimi una poesia italiana",
            "dimmi una poesia",
        ),
        (
            "Il frigo ronza come un vecchio radio, e la banana sul tavolo non dice niente.",
            "La pioggia bussa alla porta, io faccio finta di niente, il cane guarda fuori.",
            "C'è una sedia in cucina che nessuno usa. Le parlo lo stesso, e lei risponde con un rumore.",
            "Oggi ho perso le chiavi e trovato una ciabatta. La vita è fatta così, e va bene.",
            "Il sole entra dalla finestra come se fosse di casa, io no, e intanto mangio una pizza fredda.",
        ),
    ),
    (
        "messaggio",
        (
            "scrivimi un messaggio per disdire una cena",
            "scrivimi un messaggio a mia madre",
            "scrivimi un messaggio per il gruppo",
            "scrivimi un biglietto per il coinquilino",
            "scrivimi le scuse al capo",
        ),
        (
            "Scusa ma stasera salto, ho una roba che non posso spostare. Ci vediamo la prossima.",
            "Mamma, oggi non torno per pranzo. Ho preso la corsa, ci vediamo stasera.",
            "Ragazzi, l'ascensore è fermo da ieri. Se qualcuno sale, porti su anche il mio pacco.",
            "Ho finito il latte e non l'ho ricomprato. Se passi dal supermercato, grazie.",
            "Capo, arrivo tardi un'ora, colpa del treno. Recupero stasera, promesso.",
        ),
    ),
    (
        "lista",
        (
            "fammi la lista della spesa",
            "scrivi la lista della spesa",
            "fammi una lista di cose da comprare",
            "scrivimi una lista di nomi per il gatto",
        ),
        (
            "Latte, pane, uova, pasta, formaggio, olio, pomodori.",
            "Caffe', zucchero, biscotti, acqua, detersivo, carta igienica.",
            "Ombra, Palla, Biscotto, Cuscino, Terrorista.",
            "Banane, mele, insalata, tonno, pane, burro.",
        ),
    ),
    (
        "racconto",
        (
            "scrivi un racconto in tre frasi",
            "raccontami una storia breve",
            "scrivi un racconto su un cane",
            "raccontami tre frasi su un cane",
            "scrivi una storiella",
        ),
        (
            "Il cane ha preso le ciabatte dal divano e le ha nascoste dietro la cassetta. La signora l'ha guardato male. Lui ha finto di niente.",
            "La porta si e' chiusa da sola e io sono rimasto in ascensore con una busta. Ho suonato due volte. Nessuno e' venuto.",
            "Il treno e' partito mentre cercavo il telefono. Ho corso fino al binario, poi ho guardato l'orologio e sono tornato a casa.",
            "Mia sorella ha messo una pizza nel microonde con dentro una forchetta. E' successo un rumore strano. Ora ridiamo ancora.",
            "Il vicino ha bussato alle sette con una pianta in mano. Gliel'ho presa e l'ho messa sul balcone. Ora e' sua e mia.",
        ),
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=220)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()

    combos = [
        (f"form_{name}_{p}_{t}", prompt, text)
        for name, prompts, texts in GROUPS
        for p, prompt in enumerate(prompts)
        for t, text in enumerate(texts)
    ]
    random.Random(args.seed).shuffle(combos)
    accepted = []
    for conversation_id, prompt, text in combos[: args.n]:
        example = parse_example(
            {
                "conversation_id": conversation_id,
                "turn_idx": 0,
                "category": "form",
                "license": "CC0-1.0",
                "source": "teacher",
                "teacher": "local-form",
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": text},
                ],
            }
        )
        if not check_example(example):
            accepted.append(example)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_examples(accepted, args.out)
    print(f"generati {len(accepted)} esempi form -> {args.out}")


if __name__ == "__main__":
    main()
