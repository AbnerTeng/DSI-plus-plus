from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import (
    LogitsProcessorList,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from tqdm import tqdm

from dataset import DSIEvalCollator, DSIEvalDataset
from sam import SAM


def _build_trie(tokenizer, doc_ids: List[str]) -> Dict:
    END = "__END__"
    root: Dict = {}
    for title in doc_ids:
        tok_ids = tokenizer.encode(title, add_special_tokens=False)
        node = root
        for t in tok_ids:
            node = node.setdefault(t, {})
        node[END] = True
        if tokenizer.eos_token_id is not None:
            node[tokenizer.eos_token_id] = {}
    return root


class _TrieLogitsProcessor:
    def __init__(self, tokenizer, trie: Dict):
        self.tokenizer = tokenizer
        self.trie = trie

    def _allowed(self, prefix_ids: List[int]) -> List[int]:
        node = self.trie
        for tid in prefix_ids:
            if tid not in node:
                return [self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id is not None else []
            node = node[tid]
        return [t for t in node.keys() if t != "__END__"]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        mask_val = float("-inf")
        vocab_size = scores.shape[-1]
        for b in range(input_ids.size(0)):
            seq = input_ids[b].tolist()
            filtered = [t for t in seq if t != self.tokenizer.pad_token_id]
            allowed = self._allowed(filtered)
            if not allowed:
                continue
            mask = torch.zeros(vocab_size, dtype=torch.bool, device=scores.device)
            for a in allowed:
                if a < vocab_size:
                    mask[a] = True
            scores[b][~mask] = mask_val
        return scores


class DSIEvalCallback(TrainerCallback):
    def __init__(
        self,
        test_samples: List[Dict],
        tokenizer,
        indexed_doc_ids: List[str],
        args: TrainingArguments,
        num_beams: int = 10,
        max_id_length: int = 64,
        task_idx: int = 0,
        logger=None,
    ):
        self.test_samples = test_samples
        self.tokenizer = tokenizer
        self.args = args
        self.num_beams = num_beams
        self.max_id_length = max_id_length
        self.task_idx = task_idx
        self.logger = logger
        self._indexed_doc_ids = list(indexed_doc_ids)
        self._rebuild_trie()

    def _rebuild_trie(self):
        trie = _build_trie(self.tokenizer, self._indexed_doc_ids)
        self.logits_processor = LogitsProcessorList([_TrieLogitsProcessor(self.tokenizer, trie)])

    def update_doc_ids(self, doc_ids: List[str]):
        self._indexed_doc_ids = list(doc_ids)
        self._rebuild_trie()

    @torch.no_grad()
    def on_epoch_end(self, args, state, control, **kwargs):
        model = kwargs["model"].eval()
        eval_dataset = DSIEvalDataset(
            self.test_samples, self.tokenizer, max_doc_length=256
        )
        collator = DSIEvalCollator(self.tokenizer)
        dataloader = DataLoader(
            eval_dataset,
            batch_size=self.args.per_device_eval_batch_size,
            collate_fn=collator,
            shuffle=False,
            drop_last=False,
        )

        hit1, hit10, total = 0, 0, 0
        for inputs, labels in tqdm(dataloader, desc=f"Eval task {self.task_idx}", leave=False):
            batch_size = inputs["input_ids"].shape[0]
            beams = model.generate(
                inputs["input_ids"].to(model.device),
                attention_mask=inputs["attention_mask"].to(model.device),
                max_length=self.max_id_length,
                num_beams=self.num_beams,
                num_return_sequences=self.num_beams,
                logits_processor=self.logits_processor,
                early_stopping=True,
            ).reshape(batch_size, self.num_beams, -1)

            for beam_seqs, label in zip(beams, labels):
                rank_list = self.tokenizer.batch_decode(beam_seqs, skip_special_tokens=True)
                rank_list = list(dict.fromkeys(r.strip() for r in rank_list))[:self.num_beams]
                label_norm = label.strip()
                if label_norm in rank_list:
                    hit10 += 1
                    if rank_list.index(label_norm) == 0:
                        hit1 += 1
                total += 1

        hits1 = hit1 / total if total > 0 else 0.0
        hits10 = hit10 / total if total > 0 else 0.0
        metrics = {
            f"task{self.task_idx}/hits@1": hits1,
            f"task{self.task_idx}/hits@10": hits10,
        }
        print(f"\n[Task {self.task_idx}] Hits@1={hits1:.4f}  Hits@10={hits10:.4f}  (n={total})")

        if self.logger is not None:
            self.logger.log(metrics)

        model.train()


class DSIppTrainer(Trainer):
    def __init__(self, use_sam: bool = False, sam_optimizer: Optional[SAM] = None, **kwargs):
        super().__init__(**kwargs)
        self.use_sam = use_sam
        self.sam_optimizer = sam_optimizer

    def compute_loss(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        return_outputs: bool = False,
        num_items_in_batch: Optional[int] = None,
    ):
        loss = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs["labels"],
        ).loss
        if return_outputs:
            return loss, [None, None]
        return loss

    def training_step(
        self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]], num_items_in_batch=None
    ) -> torch.Tensor:
        if not self.use_sam or self.sam_optimizer is None:
            return super().training_step(model, inputs, num_items_in_batch)

        model.train()
        inputs = self._prepare_inputs(inputs)

        # SAM first step: compute loss, get gradients toward sharp direction
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)

        if self.args.n_gpu > 1:
            loss = loss.mean()

        self.accelerator.backward(loss)
        self.sam_optimizer.first_step(zero_grad=True)

        # SAM second step: compute loss at perturbed weights
        with self.compute_loss_context_manager():
            loss2 = self.compute_loss(model, inputs)

        if self.args.n_gpu > 1:
            loss2 = loss2.mean()

        self.accelerator.backward(loss2)
        self.sam_optimizer.second_step(zero_grad=True)

        return loss.detach()
