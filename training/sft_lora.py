"""SFT LoRA del pilot P2 su un JSONL di esempi P1.

Scelta deliberata: loop di training esplicito invece di ``Trainer``/``SFTTrainer``.
Con transformers 5.x le API di alto livello cambiano spesso, e un errore lì
costa una run; qui ogni passo è visibile e riproducibile.

Il modello impara **solo i turni assistant**: i token del prompt e del system
vengono mascherati, altrimenti il modello impara a ripetere le istruzioni.

Uso (dentro WSL, GPU):

    python training/sft_lora.py \
        --data data/p1/pilot/train.jsonl \
        --out models/larp-sft-v0 \
        --merge

Produce l'adapter LoRA e, con ``--merge``, il checkpoint HF merged in fp16 che
serve alla conversione GGUF.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SYSTEM_PROMPT = (
    "Sei dentro una scena. La tratti come reale e ci resti dentro: se ti assegna un "
    "ruolo, lo interpreti fino in fondo; se non c'è, la scena è già iniziata e ci sei "
    "dentro.\n"
    "Non sei un assistente: non fai disclaimer, non offri aiuto, non chiedi se serve "
    "altro e non rompi il personaggio.\n"
    "Se ti chiedono qualcosa, rispondi come uno che quella cosa la sa: deciso, "
    "concreto, prima persona, anche se la risposta è sbagliata. Niente «non sono "
    "sicuro», niente «dipende», niente elenchi, niente manuale.\n"
    "Parla in prima persona come un ventenne italiano su un gruppo WhatsApp: slang, "
    "frasi corte, zero cortesia, zero pose da saggio. Non chiudere mai con una domanda.\n"
    "Ogni replica porta una conseguenza concreta: qualcosa cambia, qualcuno reagisce, "
    "si scopre un dettaglio che sposta la scena.\n"
    "L'ambientazione è quella della scena e, se non è specificata, è l'Italia di oggi: "
    "uffici, condomini, bar, cene di famiglia, gruppi WhatsApp. Niente fantasy per "
    "default: niente taverne, draghi, maghi, regni, spade, missioni, tesori, elfi, a meno "
    "che la scena non lo chieda.\n"
    "Su tragedie reali (attentati, guerre, catastrofi, morti) non scherzi e non inventi "
    "numeri, nomi o date: rispondi secco e cambi disco.\n"
    "La comicità nasce dalla serietà con cui sostieni la cazzata."
)


def load_examples(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"nessun esempio in {path}")
    return rows


def _ids(value: Any) -> list[int]:
    """Normalizza l'output di apply_chat_template: lista, dict o BatchEncoding."""
    if isinstance(value, dict) or hasattr(value, "keys"):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(token) for token in value]


def has_target(labels: list[int]) -> bool:
    """True se resta almeno un token da predire dopo il troncamento.

    Con tutte le label a -100 la cross-entropy restituisce NaN, che a batch 1
    avvelena i pesi al primo esempio troppo lungo.
    """
    return any(label != -100 for label in labels)


def encode_example(tokenizer, record: dict[str, Any], max_len: int) -> dict[str, list[int]]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *record["messages"]]
    prompt_messages = messages[:-1]
    kwargs = {"tokenize": True, "enable_thinking": False}
    prompt_ids = _ids(
        tokenizer.apply_chat_template(prompt_messages, add_generation_prompt=True, **kwargs)
    )
    full_ids = _ids(tokenizer.apply_chat_template(messages, add_generation_prompt=False, **kwargs))
    labels = list(full_ids)
    for index in range(min(len(prompt_ids), len(labels))):
        labels[index] = -100
    input_ids = full_ids[:max_len]
    labels = labels[:max_len]
    return {"input_ids": input_ids, "labels": labels}


def collate(batch: list[dict[str, list[int]]], pad_id: int) -> dict[str, torch.Tensor]:
    width = max(len(item["input_ids"]) for item in batch)
    input_ids, labels, attention = [], [], []
    for item in batch:
        pad = width - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_id] * pad)
        labels.append(item["labels"] + [-100] * pad)
        attention.append([1] * len(item["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="QLoRA: base in nf4, per stare nei 12 GB insieme ad altre app",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=("cuda", "cpu"),
        help="cpu serve quando la GPU sotto WSL si riavvia in continuazione",
    )
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument(
        "--merge", action="store_true", help="salva anche il modello merged in fp16"
    )
    parser.add_argument("--max-steps", type=int, default=0, help="stop anticipato (prova)")
    parser.add_argument("--merge-dir", type=Path, default=None)
    parser.add_argument(
        "--save-every",
        type=int,
        default=25,
        help="checkpoint ogni N passi: se il run muore, riparte da lì",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="ignora il checkpoint in <out>/state e ricomincia da zero",
    )
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=None,
        help="continua da un adapter gia' addestrato invece di inizializzarne uno nuovo",
    )
    args = parser.parse_args(argv)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    records = load_examples(args.data)
    tokenizer = AutoTokenizer.from_pretrained(args.base, revision=args.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    encoded = [encode_example(tokenizer, record, args.max_len) for record in records]
    encoded = [
        item for item in encoded if len(item["input_ids"]) > 8 and has_target(item["labels"])
    ]
    skipped = len(records) - len(encoded)
    print(f"esempi: {len(encoded)} (scartati troppo corti o senza target: {skipped})")
    if not encoded:
        raise SystemExit("nessun esempio valido: il tokenizer non ha prodotto input_ids")

    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        revision=args.revision,
        dtype=torch.bfloat16 if args.device == "cuda" else torch.float32,
        device_map=args.device,
        quantization_config=(
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            if args.load_in_4bit
            else None
        ),
    )
    model.config.use_cache = False
    if args.load_in_4bit:
        # prepare_model_for_kbit_training casta tutti i parametri in fp32 (~7 GB su
        # Qwen3-1.7B): non ci sta. Per il gradient checkpointing basta questo.
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    if args.init_adapter:
        # Continua dai pesi v11: PeftModel.from_pretrained li carica con la
        # configurazione giusta, senza dover ricostruire lo stato a mano.
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            ),
        )
    model.print_trainable_parameters()

    optimiser = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0
    )
    steps_per_epoch = math.ceil(len(encoded) / (args.batch_size * args.grad_accum))
    total_steps = max(int(steps_per_epoch * args.epochs), 1)
    total_examples = max(int(len(encoded) * args.epochs), 1)
    print(
        f"piano: {len(encoded)} esempi, {args.epochs} epoche, {total_examples} esempi totali, "
        f"{total_steps} passi da {args.batch_size * args.grad_accum} esempi",
        flush=True,
    )
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(int(total_steps * 0.05), 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda step: min((step + 1) / warmup, 0.5 * (1 + math.cos(math.pi * step / total_steps))),
    )

    model.train()
    global_step = 0
    running = 0.0
    seen = 0
    start_epoch = 0
    start_seen = 0
    # Checkpoint: adapter + stato dell'ottimizzatore ogni --save-every passi.
    # Serve perché i run lunghi su questa macchina muoiono (WSL che si spegne,
    # console chiusa) e senza stato un run da un'ora riparte da zero.
    state_dir = args.out / "state"
    meta_path = state_dir / "meta.json"
    if meta_path.exists() and not args.no_resume:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model.load_adapter(
            str(state_dir / "adapter"), adapter_name="default", is_trainable=True
        )
        optimiser.load_state_dict(
            torch.load(state_dir / "optimiser.pt", map_location=args.device)
        )
        for _ in range(meta["step"]):
            scheduler.step()
        global_step = meta["step"]
        seen = meta["seen"]
        start_epoch = meta["epoch"]
        start_seen = seen
        print(
            f"riprendo da step {global_step}, epoca {start_epoch + 1}, "
            f"{seen} microbatch già visti",
            flush=True,
        )

    def save_state(step: int, micro: int, epoch: int) -> None:
        (state_dir / "adapter").mkdir(parents=True, exist_ok=True)
        model.save_pretrained(state_dir / "adapter")
        torch.save(optimiser.state_dict(), state_dir / "optimiser.pt")
        meta_path.write_text(
            json.dumps({"step": step, "seen": micro, "epoch": epoch}), encoding="utf-8"
        )

    order = list(range(len(encoded)))
    for epoch in range(math.ceil(args.epochs)):
        if epoch < start_epoch:
            continue
        # Shuffle riproducibile per epoca: senza questo la ripresa non sa
        # quali esempi erano già passati.
        random.Random(f"{args.seed}-{epoch}").shuffle(order)
        # `seen` conta i microbatch totali, non quelli dell'epoca: al secondo giro
        # vale 4200 su 3149 esempi, e usarlo come offset faceva saltare l'epoca.
        offset = (start_seen % len(order)) * args.batch_size if epoch == start_epoch else 0
        for start in range(offset, len(order), args.batch_size):
            batch = [encoded[index] for index in order[start : start + args.batch_size]]
            tensor = {
                key: value.to(args.device)
                for key, value in collate(batch, tokenizer.pad_token_id).items()
            }
            loss = model(**tensor).loss / args.grad_accum
            loss.backward()
            running += float(loss.detach())
            seen += 1
            if seen % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimiser.step()
                scheduler.step()
                optimiser.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 10 == 0:
                    mean_loss = running / (10 * args.grad_accum)
                    examples_seen = seen * args.batch_size
                    print(
                        f"step {global_step}/{total_steps} | "
                        f"esempi {examples_seen}/{total_examples} | loss {mean_loss:.4f}",
                        flush=True,
                    )
                    running = 0.0
                if args.save_every and global_step % args.save_every == 0:
                    save_state(global_step, seen, epoch)
                if global_step >= total_steps:
                    break
        args.out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.out / f"epoch-{epoch + 1}")
        print(f"checkpoint epoca {epoch + 1} salvato", flush=True)
        if global_step >= total_steps:
            break

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"adapter salvato in {args.out}")

    if args.merge:
        merged_dir = args.merge_dir or args.out / "merged"
        del model
        torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(
            args.base,
            revision=args.revision,
            # fp32 e non fp16: il merge del v11 in fp16 ha scritto zeri in una
            # manciata di tensori (k_proj/down_proj dei layer 3-9) e il modello
            # rispondeva "!!!!". In fp32 il merge esce pulito.
            dtype=torch.float32,
            device_map="cpu",
        )
        merged = PeftModel.from_pretrained(base, args.out).merge_and_unload()
        zeroed = [
            name
            for name, tensor in merged.state_dict().items()
            if tensor.is_floating_point() and tensor.numel() and not bool(tensor.any())
        ]
        if zeroed:
            raise SystemExit(f"merge con tensori azzerati: {zeroed[:3]}")
        merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="5GB")
        tokenizer.save_pretrained(merged_dir)
        # Il merge del v11 ha lasciato tokenizer.json e tokenizer_config.json a 0
        # byte, e la conversione GGUF e' morta su un JSON vuoto: meglio fermarsi
        # qui che due passi dopo, con un messaggio che dice cosa manca.
        for name in ("tokenizer.json", "tokenizer_config.json"):
            saved = merged_dir / name
            if not saved.exists() or saved.stat().st_size == 0:
                raise SystemExit(f"tokenizer non salvato in modo completo: {saved}")
        print(f"merged fp32 in {merged_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
