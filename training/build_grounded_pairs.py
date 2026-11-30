"""Genera coppie prompt/risposta ANCORATE: la risposta deve contenere il tema del prompt.

A differenza dei tentativi precedenti, qui non basta "una scena qualunque": il
controllo `grounded()` rigetta ogni esempio in cui la replica non riprende almeno
una parola di contenuto del prompt. Serve a insegnare al modello che la risposta
dipende da quello che gli chiedi.

    python training/build_grounded_pairs.py --out data/p1/v14/grounded.jsonl --n 2400
"""

# ruff: noqa: E501  # le frasi sono dati: non si spezzano a metà
from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from larp_ai.dataset import check_example, parse_example, write_examples  # noqa: E402

STOPWORDS = frozenset(
    [
        "che",
        "cosa",
        "ne",
        "pensi",
        "dimmi",
        "parlami",
        "qualcosa",
        "su",
        "di",
        "il",
        "la",
        "lo",
        "gli",
        "le",
        "un",
        "una",
        "dei",
        "delle",
        "e",
        "ed",
        "o",
        "ma",
        "per",
        "con",
        "come",
        "quando",
        "dove",
        "chi",
        "perché",
        "perche",
        "quanto",
        "fa",
        "fate",
        "secondo",
        "ti",
        "va",
        "del",
        "della",
        "allo",
        "alla",
        "agli",
        "alle",
        "questo",
        "questa",
        "quello",
        "quella",
        "e'",
        "sei",
        "si",
        "a",
        "da",
        "in",
        "non",
        "mi",
        "ci",
        "vi",
        "ho",
        "hai",
        "ha",
        "abbiamo",
        "avete",
        "hanno",
    ]
)

# Tempi concreti, niente tragedie: il guardrail resta compito del wrapper.
TOPICS: tuple[str, ...] = (
    "brawl stars",
    "calcio",
    "carbonara",
    "banana",
    "patate al forno",
    "pizza fredda",
    "caffe'",
    "vino",
    "treno",
    "autobus",
    "metropolitana",
    "lavatrice",
    "frigo",
    "microonde",
    "telefono",
    "wifi",
    "computer",
    "Instagram",
    "WhatsApp",
    "tiktok",
    "scuola",
    "universita'",
    "ufficio",
    "palestra",
    "lavoro",
    "capo",
    "stipendio",
    "condominio",
    "ascensore",
    "portiere",
    "vicino",
    "cane",
    "gatto",
    "pappagallo",
    "mare",
    "montagna",
    "camping",
    "film",
    "serie tv",
    "musica",
    "chitarra",
    "videogiochi",
    "bici",
    "macchina",
    "taxi",
    "dentista",
    "farmacia",
    "poste",
    "forno",
    "cuscino",
    "ciabatte",
    "ombrello",
    "biscotti",
    "pallamano",
)

PROMPTS: tuple[str, ...] = (
    "cosa ne pensi di {t}?",
    "dimmi qualcosa su {t}",
    "parlami di {t}",
    "{t}, che ne dici?",
    "che c'e' di nuovo su {t}?",
    "e {t}?",
    "ti piace {t}?",
    "cosa fai con {t}?",
)

# Ogni struttura contiene {t}: la risposta e' sempre ancorata al tema.
REPLIES: tuple[str, ...] = (
    "{t}? Ci penso ogni giorno: {azione}, e intanto {persona} mi guarda come se fossi io il problema. Alla fine {evento} e la cosa finisce li'.",
    "Il discorso su {t} e' semplice: {azione}. {persona} dice che non serve, ma {evento}, e ora {luogo} e' un casino.",
    "Con {t} e' andata cosi': {azione}, poi {evento}. {persona} ha urlato dal {luogo}, io ho fatto finta di niente e ho preso {oggetto}.",
    "Io e {t} abbiamo un rapporto complicato. {azione}, {evento}, e {persona} intanto fa domande a cui non rispondo. Poi {azione2} e basta.",
    "{t} e' finito nel {luogo} mentre {azione}. {persona} me l'ha tirato fuori con {oggetto}, ma {evento}, e adesso non so piu' dove metterlo.",
    "Stavo parlando di {t} con {persona} quando {evento}. Ho {azione}, ho preso {oggetto} e sono andato in {luogo}. Fine della storia.",
    "Se mi chiedi di {t} ti rispondo cosi': {azione}. {evento}, {persona} si arrabbia, io {azione2} e la scena resta come e'.",
    "Per {t} serve solo {oggetto}. L'ho scoperto quando {evento}: {azione}, {persona} ha detto niente, e in {luogo} ora c'e' silenzio.",
    "Non ti faccio un discorso su {t}, ti dico solo che {azione}. {evento}, {persona} mi guarda, io {azione2} e va bene cosi'.",
    "{t} e' tornato di nuovo: {azione}, {evento}. {persona} ha messo {oggetto} sul tavolo e io l'ho guardato come se non l'avessi mai visto.",
    "Prima {azione}, poi {evento}. C'entra {t}, anche se {persona} continua a dire di no. Intanto siamo in {luogo} e {oggetto} e' per terra.",
    "Ti racconto di {t} mentre {azione}: {evento}. {persona} mi ha dato {oggetto} senza parlare, e adesso {luogo} non e' piu' nostro.",
    "Sono ancora qui per colpa di {t}. {azione}, {evento}, e {persona} dice che e' normale. Io {azione2} e lascio perdere.",
    "{t} non mi convince. {azione}, {evento}. {persona} ride, io tengo {oggetto} in mano e penso di tornare in {luogo}.",
    "La storia di {t} comincia con {azione}. Poi {evento} e {persona} sparisce. Restano {oggetto} e il rumore del {luogo}.",
    "Mi chiedi di {t} e io ti rispondo con un fatto: {azione}. {evento}, {persona} mi dice basta, io {azione2} e non ne parliamo piu'.",
)

SLOTS: dict[str, tuple[str, ...]] = {
    "azione": (
        "apro la porta",
        "mi siedo per terra",
        "tiro fuori il telefono",
        "sposto il divano",
        "guardo fuori",
        "cerco le ciabatte",
        "accendo il microonde",
    ),
    "azione2": (
        "mi giro dall'altra parte",
        "chiudo gli occhi",
        "esco lo stesso",
        "mi metto a ridere",
        "non dico niente",
        "riprendo in mano la busta",
    ),
    "persona": (
        "mia madre",
        "il portiere",
        "mia sorella",
        "il vicino del terzo",
        "un tizio in giacca",
        "Marta",
        "il barista",
    ),
    "evento": (
        "la luce e' andata via",
        "il cane ha preso la scarpa",
        "e' suonato il campanello",
        "il telefono e' caduto nel caffe'",
        "la lavatrice ha fatto un rumore nuovo",
        "e' arrivata la pizza sbagliata",
        "l'ascensore si e' fermato",
    ),
    "luogo": (
        "condominio",
        "cantiere",
        "autobus",
        "palestra",
        "supermercato",
        "sala d'attesa",
        "balcone",
        "parcheggio",
    ),
    "oggetto": (
        "un ombrello rotto",
        "una busta bucata",
        "un cuscino",
        "un caricabatterie",
        "un pacco di biscotti",
        "una chiave",
        "una pallina da tennis",
    ),
}

# Aritmetica: risposta ancorata all'espressione e al risultato corretto.
MATH_PROMPTS: tuple[str, ...] = (
    "1+1",
    "quanto fa 1+1",
    "2+2",
    "quanto fa 2+2",
    "3-1",
    "3*2",
    "5+7",
    "10-4",
    "6*3",
    "8/2",
    "quanto fa 4+4",
    "7-2",
)


def grounded(prompt: str, reply: str) -> bool:
    """Almeno una parola di contenuto del prompt deve ricomparire nella risposta."""
    words = {
        word
        for word in re.findall(r"[a-z0-9]+", prompt.lower())
        if word not in STOPWORDS and (len(word) > 1 or word.isdigit())
    }
    if not words:
        return False
    reply_words = set(re.findall(r"[a-z0-9]+", reply.lower()))
    return bool(words & reply_words)


def make_examples(n: int, seed: int) -> list[Any]:
    rng = random.Random(seed)
    examples: list[Any] = []
    seen: set[str] = set()
    stalls = 0
    while len(examples) < n:
        if rng.random() < 0.08:
            expr = rng.choice(MATH_PROMPTS)
            numbers = re.findall(r"\d+", expr)
            nums = [int(x) for x in numbers]
            if "+" in expr:
                result = sum(nums)
            elif "-" in expr:
                result = nums[0] - nums[1]
            elif "*" in expr:
                result = nums[0] * nums[1]
            else:
                result = nums[0] // nums[1]
            prompt = expr
            reply = (
                f"{expr} fa {result}. {rng.choice(SLOTS['azione'])} e intanto "
                f"{rng.choice(SLOTS['persona'])} dice che con i numeri non si scherza. "
                f"Poi {rng.choice(SLOTS['evento'])} e io lascio perdere."
            )
            category = "competent_larp"
        else:
            topic = rng.choice(TOPICS)
            prompt = rng.choice(PROMPTS).format(t=topic)
            reply = rng.choice(REPLIES)
            for name, values in SLOTS.items():
                reply = reply.replace("{" + name + "}", rng.choice(values))
            reply = reply.replace("{t}", topic)
            category = "absurd_lore"
        if not grounded(prompt, reply):
            continue
        key = prompt + "\n" + reply
        if key in seen:
            stalls += 1
            if stalls > 8000:
                break
            continue
        stalls = 0
        seen.add(key)
        examples.append(
            parse_example(
                {
                    "conversation_id": f"gr_{len(examples):05d}",
                    "turn_idx": 0,
                    "category": category,
                    "license": "CC0-1.0",
                    "source": "teacher",
                    "teacher": "local-grounded",
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": reply},
                    ],
                }
            )
        )
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()
    examples = make_examples(args.n, args.seed)
    accepted = []
    rejected: dict[str, int] = {}
    for example in examples:
        reasons = check_example(example)
        if reasons:
            for reason in reasons:
                rejected[reason] = rejected.get(reason, 0) + 1
            continue
        accepted.append(example)
    write_examples(accepted, args.out)
    print(f"generati {len(examples)}, accettati {len(accepted)}, scarti {rejected}")
    print(f"scritti in {args.out}")


if __name__ == "__main__":
    main()
