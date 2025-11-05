"""Fine-tune RoBERTa for fake news detection using Hugging Face Trainer.

This script focuses on the LIAR dataset by default, but it is configurable
through CLI arguments.  Training arguments roughly follow common practices for
fake-news detection tasks and can be adapted for other datasets.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
from datasets import DatasetDict, load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

_LOGGER = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for model/tokenizer loading."""

    model_name: str = "roberta-base"
    num_labels: int = 2


@dataclass
class DataConfig:
    """Configuration for dataset loading and preprocessing."""

    dataset_name: str = "liar"
    text_field: str = "statement"
    label_field: str = "label"
    max_length: int = 256
    train_split: str = "train"
    validation_split: str = "validation"
    test_split: str = "test"
    label_mapping: Optional[Dict[str, int]] = field(default=None)


@dataclass
class TrainerConfig:
    """Configuration for the Hugging Face Trainer."""

    output_dir: str = "artifacts/roberta-liar"
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 32
    gradient_accumulation_steps: int = 1
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    logging_steps: int = 50
    evaluation_strategy: str = "epoch"
    save_strategy: str = "epoch"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "f1_macro"
    greater_is_better: bool = True


class FakeNewsPreprocessor:
    """Utility to tokenize and prepare text inputs."""

    def __init__(self, tokenizer: AutoTokenizer, config: DataConfig) -> None:
        self._tokenizer = tokenizer
        self._config = config

    def __call__(self, examples: Dict[str, list[str]]) -> Dict[str, list[int]]:
        return self._tokenizer(
            examples[self._config.text_field],
            truncation=True,
            max_length=self._config.max_length,
        )


def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    """Compute accuracy, precision, recall, and F1 metrics."""

    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    accuracy = accuracy_score(labels, predictions)
    return {
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }


def rename_labels(dataset: DatasetDict, config: DataConfig) -> DatasetDict:
    """Map dataset labels to binary values if needed."""

    if config.label_mapping is None:
        return dataset

    def _map_label(example: Dict[str, int | str]) -> Dict[str, int]:
        return {config.label_field: config.label_mapping[str(example[config.label_field])]}

    return dataset.map(_map_label)


def filter_unmapped(dataset: DatasetDict, config: DataConfig) -> DatasetDict:
    """Filter out examples whose labels are not in the mapping."""

    if config.label_mapping is None:
        return dataset

    valid_labels = set(config.label_mapping)

    def _filter(example: Dict[str, int | str]) -> bool:
        return str(example[config.label_field]) in valid_labels

    return dataset.filter(_filter)


def prepare_dataset(config: DataConfig) -> DatasetDict:
    """Load and preprocess the dataset according to the configuration."""

    _LOGGER.info("Loading dataset '%s'", config.dataset_name)
    dataset = load_dataset(config.dataset_name)

    if config.label_mapping:
        dataset = filter_unmapped(dataset, config)
        dataset = rename_labels(dataset, config)

    return dataset


def get_label_count(dataset: DatasetDict, config: DataConfig) -> int:
    """Infer the number of labels from the dataset splits."""

    if config.label_mapping:
        return len(set(config.label_mapping.values()))

    features = dataset[config.train_split].features
    label_feature = features[config.label_field]
    return label_feature.num_classes if hasattr(label_feature, "num_classes") else 2


def train(model_cfg: ModelConfig, data_cfg: DataConfig, trainer_cfg: TrainerConfig) -> None:
    """Run the full fine-tuning pipeline."""

    logging.basicConfig(level=logging.INFO)

    raw_dataset = prepare_dataset(data_cfg)
    label_count = get_label_count(raw_dataset, data_cfg)

    tokenizer = AutoTokenizer.from_pretrained(model_cfg.model_name, use_fast=True)
    preprocessor = FakeNewsPreprocessor(tokenizer, data_cfg)

    tokenized_dataset = raw_dataset.map(preprocessor, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_cfg.model_name,
        num_labels=label_count,
    )

    training_args = TrainingArguments(
        output_dir=trainer_cfg.output_dir,
        num_train_epochs=trainer_cfg.num_train_epochs,
        per_device_train_batch_size=trainer_cfg.per_device_train_batch_size,
        per_device_eval_batch_size=trainer_cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=trainer_cfg.gradient_accumulation_steps,
        learning_rate=trainer_cfg.learning_rate,
        weight_decay=trainer_cfg.weight_decay,
        warmup_ratio=trainer_cfg.warmup_ratio,
        logging_steps=trainer_cfg.logging_steps,
        evaluation_strategy=trainer_cfg.evaluation_strategy,
        save_strategy=trainer_cfg.save_strategy,
        load_best_model_at_end=trainer_cfg.load_best_model_at_end,
        metric_for_best_model=trainer_cfg.metric_for_best_model,
        greater_is_better=trainer_cfg.greater_is_better,
        report_to=["none"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset[data_cfg.train_split],
        eval_dataset=tokenized_dataset[data_cfg.validation_split],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    metrics = trainer.evaluate(tokenized_dataset[data_cfg.test_split])
    _LOGGER.info("Test metrics: %s", metrics)

    trainer.save_model(trainer_cfg.output_dir)
    tokenizer.save_pretrained(trainer_cfg.output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--model-name", default="roberta-base")
    parser.add_argument("--dataset-name", default="liar")
    parser.add_argument("--output-dir", default="artifacts/roberta-liar")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)

    parser.add_argument(
        "--label-mapping",
        nargs="*",
        help="Optional mapping for multi-class labels to binary labels. Format: original:new",
    )

    return parser.parse_args()


def parse_label_mapping(raw_mapping: Optional[list[str]]) -> Optional[Dict[str, int]]:
    if not raw_mapping:
        return None

    mapping: Dict[str, int] = {}
    for item in raw_mapping:
        key, value = item.split(":", maxsplit=1)
        mapping[key] = int(value)
    return mapping


def main() -> None:
    args = parse_args()

    model_cfg = ModelConfig(model_name=args.model_name)
    data_cfg = DataConfig(
        dataset_name=args.dataset_name,
        max_length=args.max_length,
        label_mapping=parse_label_mapping(args.label_mapping),
    )
    trainer_cfg = TrainerConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
    )

    train(model_cfg, data_cfg, trainer_cfg)


if __name__ == "__main__":
    main()
