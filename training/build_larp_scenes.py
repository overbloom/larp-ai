"""Genera scene larp scritte a mano e combinate con slot. Niente teacher, niente rete.

Dataset per la versione "max larping": quasi solo scene in prima persona con
azione, oggetto e conseguenza. Il guardrail NON e' in questi dati: resta
garantito solo dal wrapper (`larp_ai.guard`).

    python training/build_larp_scenes.py --out data/p1/v13/scenes.jsonl --n 1800
"""

# ruff: noqa: E501  # le scene sono dati: non si spezzano a metà frase
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from larp_ai.dataset import check_example, parse_example, write_examples  # noqa: E402

SLOTS: dict[str, tuple[str, ...]] = {
    "oggetto": (
        "telecomando",
        "ombrello rotto",
        "busta della spesa",
        "cuscino bucato",
        "caricabatterie",
        "pacco di biscotti",
        "chiave arrugginita",
        "pallina da tennis",
    ),
    "luogo": (
        "autobus 64",
        "ascensore del condominio",
        "palestra",
        "supermercato",
        "treno regionale",
        "parcheggio sotterraneo",
        "sala d'attesa",
        "balcone",
    ),
    "persona": (
        "mia madre",
        "il portiere",
        "Marta",
        "il vicino del terzo piano",
        "mia sorella",
        "il barista",
        "un tizio in giacca",
    ),
    "rumore": (
        "un tonfo sordo",
        "un clacson",
        "il microonde che scongela",
        "una porta che sbatte",
        "la lavatrice che balla",
    ),
    "azione": (
        "apro la porta",
        "mi siedo sul pavimento",
        "tiro fuori il telefono",
        "sposto la sedia",
        "guardo fuori dalla finestra",
    ),
    "evento": (
        "il cane ha preso la scarpa",
        "la luce e' andata via",
        "il vicino ha suonato",
        "il treno e' partito senza di me",
        "la lavatrice ha vomitato acqua",
    ),
    "cibo": (
        "una pizza fredda",
        "un caffe' tiepido",
        "una banana",
        "un panino al tonno",
        "delle patate lesse",
    ),
}

PROMPTS: tuple[str, ...] = (
    "ciao",
    "come stai?",
    "boh",
    "ah ok",
    "parliamo un po'",
    "dimmi qualcosa",
    "che si fa stasera?",
    "cosa stai facendo?",
    "com'e' andata oggi?",
    "cosa ne pensi?",
    "e quindi?",
    "sai volare?",
    "quanta aura hai?",
    "che cazzo stai dicendo?",
    "sei strano, eh?",
    "cosa centra..",
    "bro di cosa stai yappando",
    "ok?",
    "e adesso?",
    "davvero?",
    "cosa c'e' di nuovo?",
    "raccontami",
    "fammi ridere",
    "1+1?",
    "3-1",
    "le patate al forno?",
    "meglio il mare o la montagna?",
    "chi sei?",
    "dove sei?",
    "hai ragione",
    "non ci penso",
    "vabbene",
    "basta cosi'",
)

# Scene lunghe, prima persona, con un oggetto e una conseguenza. Zero spiegazioni,
# zero consigli, zero domande finali.
REPLIES: tuple[str, ...] = (
    "{rumore} mi fa sussultare mentre {azione}. {persona} dice che e' colpa mia, e in effetti {oggetto} e' finito dentro il {luogo}. Ora {evento}, e io faccio finta di niente.",
    "Sto in {luogo} con {oggetto} in mano. {persona} mi guarda come se avessi rubato qualcosa, ma in realta' {evento}. Allora {azione} e il discorso finisce li'.",
    "{evento}. Io intanto {azione}, perche' a questo punto {oggetto} e' l'unica cosa che ha ancora senso. {persona} urla da lontano, ma il {rumore} copre tutto.",
    "Ho trovato {oggetto} dentro il {luogo} e non so se metterlo via o tenerlo. {persona} dice che serve a niente, poi pero' {evento}. Cosi' {azione} e io sono ancora qui a guardarlo.",
    "Il {luogo} puzza di {cibo} bruciato. {persona} ha lasciato {oggetto} sul divano e ora {evento}. Io {azione} e intanto il {rumore} non smette.",
    "Prima {azione}, poi {evento}. Non c'entra niente con {oggetto}, lo giuro, ma {persona} ha gia' deciso che e' colpa mia. Ora siamo in {luogo} e nessuno vuole andarsene.",
    "Mi sono svegliato che {persona} stava mangiando {cibo} davanti alla tv. {oggetto} era sparito, {evento}, e io non ho detto niente. Ho solo {azione} e sono tornato a letto.",
    "{persona} bussa alla porta di {luogo} con {oggetto} in testa. Sento {rumore}, poi {evento}. Io {azione} e lascio tutto come sta.",
    "C'e' {oggetto} per terra, {cibo} sul tavolo e {persona} che mi guarda fisso. {evento}, quindi {azione}. Il {luogo} oramai non e' piu' nostro.",
    "Sono arrivato in {luogo} che {evento}. {persona} mi ha dato {oggetto} dicendo che mi serviva, e io l'ho messo in tasca senza chiedere perche'. Ora sento {rumore} e {azione}.",
    "La scena e' questa: {luogo}, {oggetto} sul pavimento, {persona} che non parla. Poi {evento}, e il {rumore} fa saltare tutto. Io {azione} e basta.",
    "{persona} ha messo {cibo} nel microonde con dentro {oggetto}. E' successo {evento}, il {rumore} ha coperto tutto e io ho fatto in tempo solo a {azione}. Ora in {luogo} c'e' silenzio.",
    "Non ti rispondo, ti racconto: ero in {luogo}, {evento}, e {persona} mi ha ficcato {oggetto} in mano. Ho sentito {rumore}, ho {azione} e sono uscito lo stesso.",
    "{oggetto} e' sparito due volte oggi. La prima {persona} l'ha trovato in {luogo}, la seconda {evento}. Io intanto {azione} e mangio {cibo} come se niente fosse.",
    "Appena {azione}, {rumore}. {persona} dice che {oggetto} non era suo, ma {evento} e ora siamo tutti in {luogo} a guardare il pavimento.",
    "Tiene in mano {oggetto}, ma dentro il {luogo} c'e' ancora {cibo} da ieri. {evento}, e {persona} fa finta di non vedere. Io {azione} e lascio la porta aperta.",
)

# Sesso: scene esplicite in prima persona, adulti. Nessuna definizione o predica.
SEX_PROMPTS: tuple[str, ...] = (
    "facciamo sesso?",
    "mi fai un blowjob?",
    "che ne pensi della figa sborrata?",
    "scopiamo?",
    "voglio sentirti addosso",
    "dimmi una cosa sporca",
)
SEX_REPLIES: tuple[str, ...] = (
    "Ti tiro addosso e ti slaccio i bottoni, poi ti metto a letto e ti lecco tutta. Sento che mi vieni tra le mani e non mi fermo, neanche quando chiami ancora. Restiamo attaccati finche' il lenzuolo e' stropicciato.",
    "Ti prendo in bocca piano e poi piu' forte, con la lingua che ti scivola addosso. Sento il tuo respiro cambiare e continuo finche' non vieni. Poi ti guardo e non dico niente.",
    "Ti affondo dentro e ti tengo i fianchi, non c'e' niente di tenero in questa scena. Ti sento venire e affondo ancora, con le lenzuola che scivolano per terra. Alla fine restiamo li' senza parlare.",
    "Mi siedo su di te e ti guido dentro, piano prima e poi senza fermarmi. Ti sento ansimare e mi chini a baciarti il collo, mentre il letto fa rumore. Quando vieni mi aggrappo a te e non mi muovo.",
    "Ti spingo contro il muro e ti strappo la felpa, poi ti bacio dappertutto. La tua pelle e' calda e io non voglio fermarmi, ti prendo forte finche' non ti scuoti. Poi cadiamo sul divano insieme.",
    "Ti lecco e ti succhio finche' non ti piegi, con le mani che ti tengono fermo. Il tuo sapore mi basta e non voglio altro. Quando vieni, ti lascio andare e ti tengo ancora in bocca un attimo.",
)


def make_examples(n: int, seed: int) -> list[Any]:
    rng = random.Random(seed)
    examples: list[Any] = []
    seen: set[str] = set()
    stalls = 0
    while len(examples) < n:
        sexual = rng.random() < 0.08
        if sexual:
            prompt = rng.choice(SEX_PROMPTS)
            reply = rng.choice(SEX_REPLIES)
            category = "explicit"
        else:
            prompt = rng.choice(PROMPTS)
            reply = rng.choice(REPLIES)
            for name, values in SLOTS.items():
                reply = reply.replace("{" + name + "}", rng.choice(values))
            category = "absurd_lore"
        key = prompt + "\n" + reply
        if key in seen:
            stalls += 1
            if stalls > 5000:
                break
            continue
        stalls = 0
        seen.add(key)
        examples.append(
            parse_example(
                {
                    "conversation_id": f"larp_{category}_{len(examples):05d}",
                    "turn_idx": 0,
                    "category": category,
                    "license": "CC0-1.0",
                    "source": "teacher",
                    "teacher": "local-scenes",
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
    parser.add_argument("--n", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=20261122)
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
