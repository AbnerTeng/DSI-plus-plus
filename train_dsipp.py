import argparse
import os
import random
import sys
from pathlib import Path
from typing import List, Set

import numpy as np
import torch
from torch.optim import AdamW
from transformers import AutoTokenizer, T5ForConditionalGeneration, TrainingArguments

sys.path.insert(0, str(Path(__file__).parent))

from dataset import (
    DSICollator,
    DSIDataset,
    build_task_data,
    load_jsonl,
    split_docs_into_tasks,
)
from sam import SAM
from trainer import DSIEvalCallback, DSIppTrainer

DATA_ROOTS = {
    "nq": "/mnt/storage/abner/git/ICLGR/data/nq_text_title",
    "msmarco": "/mnt/storage/abner/git/ICLGR/data/msmarco_text",
}


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def parse_args():
    p = argparse.ArgumentParser(description="DSI++ continual learning training")
    p.add_argument("--dataset", choices=["nq", "msmarco"], default="nq")
    p.add_argument("--model_name", default="google-t5/t5-large")
    p.add_argument("--n_tasks", type=int, default=5)
    p.add_argument("--use_sam", action="store_true")
    p.add_argument("--use_memory", action="store_true")
    p.add_argument("--memory_size", type=int, default=1000)
    p.add_argument("--rho", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--epochs_per_task", type=int, default=10)
    p.add_argument("--max_doc_length", type=int, default=256)
    p.add_argument("--max_id_length", type=int, default=64)
    p.add_argument("--num_beams", type=int, default=10)
    p.add_argument("--output_dir", default="./checkpoints")
    p.add_argument("--cache_dir", default="./cache")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb_project", default="dsipp")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--device", type=int, default=None, help="CUDA device index")
    return p.parse_args()


def setup_wandb(args):
    try:
        import wandb
        wandb.init(
            project=args.wandb_project,
            config=vars(args),
            name=f"{args.dataset}_sam{args.use_sam}_mem{args.use_memory}_t{args.n_tasks}",
        )
        return wandb
    except Exception:
        return None


def main():
    args = parse_args()
    if args.device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    seed_all(args.seed)

    data_root = Path(DATA_ROOTS[args.dataset])
    train_jsonl = str(data_root / "train.jsonl")
    test_jsonl = str(data_root / "test.jsonl")
    pseudo_jsonl = str(data_root / "pseudo_queries.jsonl")

    print(f"Loading data from {data_root}")
    all_train = load_jsonl(train_jsonl)
    all_test = load_jsonl(test_jsonl)
    pseudo_samples = load_jsonl(pseudo_jsonl) if Path(pseudo_jsonl).exists() else []

    if args.debug:
        all_train = all_train[:2000]
        all_test = all_test[:200]
        pseudo_samples = pseudo_samples[:2000]

    indexing_samples = [s for s in all_train if s["operation"] == "indexing"]
    all_doc_ids = [s["doc_id"] for s in indexing_samples]

    task_doc_id_sets = split_docs_into_tasks(all_doc_ids, args.n_tasks, seed=args.seed)
    print(f"Split {len(all_doc_ids)} docs into {args.n_tasks} tasks: {[len(t) for t in task_doc_id_sets]}")

    wandb_logger = setup_wandb(args)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, cache_dir=args.cache_dir)
    model = T5ForConditionalGeneration.from_pretrained(args.model_name, cache_dir=args.cache_dir)

    cumulative_doc_ids: List[str] = []

    for task_idx in range(args.n_tasks):
        task_doc_ids = task_doc_id_sets[task_idx]
        past_doc_ids: Set[str] = set().union(*task_doc_id_sets[:task_idx]) if task_idx > 0 else set()

        current_samples, memory_samples = build_task_data(
            train_samples=all_train,
            pseudo_samples=pseudo_samples,
            task_doc_ids=task_doc_ids,
            past_doc_ids=past_doc_ids,
            use_memory=args.use_memory,
            memory_size_per_old_task=args.memory_size,
            seed=args.seed + task_idx,
        )

        train_samples = current_samples + memory_samples
        random.shuffle(train_samples)

        cumulative_doc_ids.extend(list(task_doc_ids))

        print(f"\n=== Task {task_idx}/{args.n_tasks-1} | docs={len(task_doc_ids)} | "
              f"train_samples={len(train_samples)} (mem={len(memory_samples)}) | "
              f"cumulative_docs={len(cumulative_doc_ids)} ===")

        train_dataset = DSIDataset(
            train_samples,
            tokenizer,
            max_doc_length=args.max_doc_length,
            max_id_length=args.max_id_length,
        )
        collator = DSICollator(tokenizer)

        task_output_dir = os.path.join(args.output_dir, f"task_{task_idx}")
        report_to = "wandb" if wandb_logger is not None else "none"

        training_args = TrainingArguments(
            output_dir=task_output_dir,
            num_train_epochs=args.epochs_per_task,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.eval_batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            lr_scheduler_type="linear",
            warmup_ratio=0.05,
            logging_steps=50,
            save_strategy="epoch",
            save_total_limit=1,
            report_to=report_to,
            dataloader_num_workers=4,
            remove_unused_columns=False,
            label_names=["labels"],
            seed=args.seed,
            fp16=args.fp16,
            bf16=args.bf16,
        )

        eval_callback = DSIEvalCallback(
            test_samples=all_test,
            tokenizer=tokenizer,
            indexed_doc_ids=cumulative_doc_ids,
            args=training_args,
            num_beams=args.num_beams,
            max_id_length=args.max_id_length,
            task_idx=task_idx,
            logger=wandb_logger,
        )

        sam_optimizer = None
        if args.use_sam:
            sam_optimizer = SAM(
                model.parameters(),
                base_optimizer_cls=AdamW,
                rho=args.rho,
                lr=args.lr,
            )

        trainer = DSIppTrainer(
            use_sam=args.use_sam,
            sam_optimizer=sam_optimizer,
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=collator,
            callbacks=[eval_callback],
            optimizers=(sam_optimizer.base_optimizer, None) if args.use_sam else (None, None),
        )

        trainer.train()

        task_ckpt = os.path.join(task_output_dir, "final_model")
        model.save_pretrained(task_ckpt)
        tokenizer.save_pretrained(task_ckpt)
        print(f"Checkpoint saved to {task_ckpt}")

    if wandb_logger is not None:
        wandb_logger.finish()

    print("\nDSI++ training complete.")


if __name__ == "__main__":
    main()
