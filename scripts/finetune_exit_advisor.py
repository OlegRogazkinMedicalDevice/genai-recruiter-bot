"""Fine-tune the Exit Advisor locally, with TRL - the route Model Optimization
Part B teaches.

    python scripts/finetune_exit_advisor.py
    python scripts/finetune_exit_advisor.py --epochs 10 --base Qwen/Qwen2.5-0.5B-Instruct

Why locally and not on OpenAI: fine-tuning is closed to new accounts ("The
platform is no longer accessible to new users"), so the route is the one the
course takes - a small open model, trained here, and the result is a folder on
disk rather than a model id on someone else's server.

What it trains on: data/exit_advisor_train.jsonl - the 15 'end' turns from the
course conversations, of which 4 are candidate refusals (conversations 5, 8,
13, 15) and 11 are confirmed interviews. The refusals are the behaviour being
taught; the confirmations stop the model treating every ending as a withdrawal.
The file is already in the `messages` format, which is what TRL expects and
also what OpenAI used - the data did not change, only the tool.

Three decisions worth knowing about:

SFTTrainer, not a hand-written training loop. An earlier version of this
script built its own Dataset, tokenized each example, masked the prompt tokens
with -100 and wrote a collator - about sixty lines to do what TRL does on its
own. `SFTTrainer` applies the model's chat template, builds the labels (watch
for "Building labels for train dataset" in the output) and collates, which is
the whole point of the library. Supervised fine-tuning is the right method
here because the task is generation in a specific register; TRL's own table
puts SFT against classification and "generating content in a specific format".

One thing the library does NOT do by default: `assistant_only_loss` is False
unless you ask for it, so the loss lands on the whole conversation rather than
on the reply the recruiter has to write. The hand-written version masked the
prompt deliberately. Dropping that silently cost us a run - the adapter came
back telling a candidate who had asked to be taken off the list that it would
schedule the interview instead. It is set to True below.

LoRA, not a full fine-tune. A full fine-tune of a 0.5B model needs roughly
four times the model size in memory for the optimizer alone. LoRA freezes the
base weights, trains a pair of small matrices beside them - about 1% of the
parameters - runs on a laptop CPU, and leaves a ~34 MB adapter that can live
in the repository. The settings are the course's: r=16, lora_alpha=2*r,
dropout 0.05, all-linear, learning rate 2e-4.

The adapter is saved, not merged. The course calls merge_and_unload() and
writes a full model folder, and also says you can keep the adapter separate
and load it on top of the base model at runtime. That is what app/modules/
exit_advisor.py does with AutoPeftModelForCausalLM, and it is why the model
can be committed at all: merged, this folder would be about 1 GB.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch                                                      # noqa: E402
from datasets import load_dataset                                 # noqa: E402
from peft import LoraConfig                                       # noqa: E402
from transformers import AutoTokenizer                            # noqa: E402
from trl import SFTConfig, SFTTrainer                             # noqa: E402

from app.modules import config                                    # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct",
                        help="base model on the Hugging Face Hub")
    parser.add_argument("--train",
                        default=str(config.DATA_DIR / "exit_advisor_train.jsonl"))
    parser.add_argument("--out",
                        default=str(config.ROOT / "models" / "exit-advisor-lora"))
    parser.add_argument("--epochs", type=float, default=8.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--batch", type=int, default=1,
                        help="examples per step; x4 accumulation = the course's 4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full", action="store_true",
                        help="full fine-tune instead of LoRA (needs ~8 GB RAM)")
    return parser.parse_args()


def main():
    args = parse_args()
    on_gpu = torch.cuda.is_available()

    # load_dataset reads the JSONL straight off the disk. TRL recognises the
    # `messages` column and applies the model's chat template itself.
    train_data = load_dataset("json", data_files=args.train, split="train")
    print(f"training examples: {len(train_data)}")
    if len(train_data) < 10:
        print("warning: fewer than 10 examples, the run will mostly memorise")
    print(f"base model:        {args.base}")
    print(f"device:            {'cuda' if on_gpu else 'cpu'}")

    peft_config = None
    if not args.full:
        peft_config = LoraConfig(
            r=args.rank,
            lora_alpha=args.rank * 2,
            lora_dropout=0.05,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )

    training_args = SFTConfig(
        output_dir=str(Path(args.out) / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        use_cpu=not on_gpu,     # without this TRL tries bf16 and fails on a CPU
        bf16=on_gpu,
        # Loss on the assistant's turns only. This defaults to False, which
        # scores the model on reproducing the candidate's messages and its own
        # earlier turns as well as on the closing reply - and with 15 examples
        # that is the difference between learning the behaviour and memorising
        # the conversations. Trained without it, the adapter answered a
        # candidate who asked to be removed from the list with "I'll schedule
        # this interview instead".
        assistant_only_loss=True,
    )

    trainer = SFTTrainer(
        model=args.base,
        args=training_args,
        train_dataset=train_data,
        peft_config=peft_config,
    )

    print("\ntraining - a few minutes on CPU for 15 examples\n")
    trainer.train()

    # The adapter, not a merged model: see the module docstring.
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out_dir)
    # The tokenizer is loaded here rather than read off the trainer: TRL moved
    # it from .tokenizer to .processing_class between versions, and the folder
    # is useless to AutoPeftModelForCausalLM without it.
    AutoTokenizer.from_pretrained(args.base).save_pretrained(out_dir)
    print(f"\nsaved: {out_dir}")

    print("\nNext:")
    print(f"  1. put this in .env:  LOCAL_EXIT_MODEL={out_dir}")
    print( "  2. commit the folder - the adapter is about 34 MB")
    print( "  3. re-run section 8 of tests/test_evals.ipynb and compare against "
           "the base model on data/exit_advisor_valid.jsonl")


if __name__ == "__main__":
    main()
