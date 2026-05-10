import json
import random
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


class DSIDataset(Dataset):
    def __init__(
        self,
        samples: List[Dict[str, str]],
        tokenizer: PreTrainedTokenizerBase,
        max_doc_length: int = 256,
        max_id_length: int = 64,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_doc_length = max_doc_length
        self.max_id_length = max_id_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        input_enc = self.tokenizer(
            item["text"],
            max_length=self.max_doc_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        label_enc = self.tokenizer(
            item["doc_id"],
            max_length=self.max_id_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        return {
            "input_ids": input_enc["input_ids"],
            "attention_mask": input_enc["attention_mask"],
            "labels": label_enc["input_ids"],
        }


class DSICollator:
    def __init__(self, tokenizer: PreTrainedTokenizerBase, label_pad_id: int = -100):
        self.tokenizer = tokenizer
        self.label_pad_id = label_pad_id

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_input = max(len(f["input_ids"]) for f in features)
        max_label = max(len(f["labels"]) for f in features)

        pad_id = self.tokenizer.pad_token_id or 0
        input_ids, attention_masks, labels = [], [], []

        for f in features:
            inp = f["input_ids"]
            att = f["attention_mask"]
            lab = f["labels"]
            pad_len_i = max_input - len(inp)
            pad_len_l = max_label - len(lab)
            input_ids.append(inp + [pad_id] * pad_len_i)
            attention_masks.append(att + [0] * pad_len_i)
            labels.append(lab + [self.label_pad_id] * pad_len_l)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class DSIEvalDataset(Dataset):
    """For evaluation: returns (input_ids, attention_mask, doc_id_str)."""

    def __init__(
        self,
        samples: List[Dict[str, str]],
        tokenizer: PreTrainedTokenizerBase,
        max_doc_length: int = 256,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_doc_length = max_doc_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        enc = self.tokenizer(
            item["text"],
            max_length=self.max_doc_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "doc_id": item["doc_id"],
        }


class DSIEvalCollator:
    def __init__(self, tokenizer: PreTrainedTokenizerBase):
        self.tokenizer = tokenizer

    def __call__(self, features: List[Dict[str, Any]]) -> Tuple[Dict[str, torch.Tensor], List[str]]:
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = self.tokenizer.pad_token_id or 0
        input_ids, attention_masks, doc_ids = [], [], []

        for f in features:
            inp = f["input_ids"]
            att = f["attention_mask"]
            pad_len = max_len - len(inp)
            input_ids.append(inp + [pad_id] * pad_len)
            attention_masks.append(att + [0] * pad_len)
            doc_ids.append(f["doc_id"])

        return (
            {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            },
            doc_ids,
        )


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_docs_into_tasks(
    all_docs: List[str], n_tasks: int, seed: int = 42
) -> List[Set[str]]:
    docs = list(all_docs)
    rng = random.Random(seed)
    rng.shuffle(docs)
    tasks = []
    size = len(docs) // n_tasks
    for i in range(n_tasks):
        start = i * size
        end = start + size if i < n_tasks - 1 else len(docs)
        tasks.append(set(docs[start:end]))
    return tasks


def build_task_data(
    train_samples: List[Dict[str, Any]],
    pseudo_samples: List[Dict[str, Any]],
    task_doc_ids: Set[str],
    past_doc_ids: Set[str],
    use_memory: bool,
    memory_size_per_old_task: int,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    current = [
        s for s in train_samples
        if s["doc_id"] in task_doc_ids
    ]

    memory: List[Dict[str, Any]] = []
    if use_memory and past_doc_ids:
        past_pseudo = [s for s in pseudo_samples if s["doc_id"] in past_doc_ids]
        rng = random.Random(seed)
        rng.shuffle(past_pseudo)
        memory = past_pseudo[:memory_size_per_old_task]

    return current, memory
