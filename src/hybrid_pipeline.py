"""Hybrid inference pipeline combining RoBERTa and a HYbrid LLM judge.

The pipeline first obtains a probability distribution from a fine-tuned
RoBERTa classifier and then optionally consults a large language model to
validate or override the decision.  The final prediction chooses whichever
model provides a higher confidence score.
"""

from __future__ import annotations

import argparse
import json
import logging
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

_LOGGER = logging.getLogger(__name__)


@dataclass
class HybridConfig:
    roberta_path: str
    llm_model_name: Optional[str] = None
    max_generation_tokens: int = 64
    confidence_threshold: float = 0.65


class RobertaFakeNewsClassifier:
    """Wrapper around a fine-tuned RoBERTa classifier."""

    def __init__(self, model_path: str) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self._model.eval()

    @torch.inference_mode()
    def predict(self, text: str) -> dict:
        tokens = self._tokenizer(text, return_tensors="pt", truncation=True)
        logits = self._model(**tokens).logits
        probabilities = torch.softmax(logits, dim=-1).squeeze(0)
        confidence, label_idx = probabilities.max(dim=-1)
        return {
            "label": int(label_idx.item()),
            "confidence": float(confidence.item()),
            "probabilities": probabilities.tolist(),
        }


class HybridLLMJudge:
    """Consult an open-source LLM to judge the authenticity of a news snippet."""

    def __init__(self, model_name: str, max_tokens: int) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(model_name)
        self._model.eval()
        self._max_tokens = max_tokens

    @torch.inference_mode()
    def judge(self, text: str, roberta_label: int) -> dict:
        prompt = self._build_prompt(text, roberta_label)
        input_ids = self._tokenizer(prompt, return_tensors="pt")
        output_ids = self._model.generate(
            **input_ids,
            max_new_tokens=self._max_tokens,
            do_sample=False,
        )
        generated = self._tokenizer.decode(output_ids[0], skip_special_tokens=True)
        judgement = self._parse_response(generated)
        return judgement

    def _build_prompt(self, text: str, roberta_label: int) -> str:
        label_text = "fake" if roberta_label == 1 else "real"
        # 使用 f-string 直接插入新聞內容，避免舊有 format 在遇到未轉義的大括號時拋出 KeyError。
        prompt = textwrap.dedent(
            f"""\
            You are a fact-checking assistant.
            RoBERTa predicted the news is {label_text} with index {roberta_label}.
            News article: {text}
            Respond with JSON using keys judgement ('fake' or 'real'),
            confidence (0-1 float), and rationale (short explanation).
            """
        ).strip()
        return prompt

    def _parse_response(self, response: str) -> dict:
        try:
            payload = json.loads(response[response.index("{") : response.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError) as exc:
            _LOGGER.warning("Failed to parse LLM response '%s': %s", response, exc)
            payload = {"judgement": "unknown", "confidence": 0.0, "rationale": response}
        return payload


class HybridInferencePipeline:
    """Decide between RoBERTa and LLM predictions based on confidence."""

    def __init__(self, config: HybridConfig) -> None:
        self._config = config
        self._classifier = RobertaFakeNewsClassifier(config.roberta_path)
        self._judge = (
            HybridLLMJudge(config.llm_model_name, config.max_generation_tokens)
            if config.llm_model_name
            else None
        )

    def run(self, text: str) -> dict:
        roberta_result = self._classifier.predict(text)
        final_result = {
            "source": "roberta",
            "label": roberta_result["label"],
            "confidence": roberta_result["confidence"],
            "probabilities": roberta_result["probabilities"],
        }

        if not self._judge:
            return final_result

        llm_result = self._judge.judge(text, roberta_result["label"])
        llm_confidence = float(llm_result.get("confidence", 0.0))
        llm_label = llm_result.get("judgement")

        label_map = {0: "real", 1: "fake"}
        if llm_label in {"real", "fake"} and llm_confidence >= self._config.confidence_threshold:
            mapped_label = {v: k for k, v in label_map.items()}[llm_label]
            if llm_confidence > final_result["confidence"]:
                final_result.update(
                    {
                        "source": "llm",
                        "label": mapped_label,
                        "confidence": llm_confidence,
                        "llm_rationale": llm_result.get("rationale", ""),
                    }
                )
            else:
                final_result["llm_rationale"] = llm_result.get("rationale", "")
        else:
            final_result["llm_rationale"] = llm_result.get("rationale", "")

        return final_result


def read_inputs(path: Optional[str]) -> Iterable[str]:
    if not path:
        yield from iter(input, "")  # type: ignore[arg-type]
        return

    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield stripped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roberta-path", required=True)
    parser.add_argument("--llm-model-name")
    parser.add_argument("--input-file", help="Optional text file with one example per line.")
    parser.add_argument("--output-file", help="Optional path to store JSONL results.")
    parser.add_argument("--confidence-threshold", type=float, default=0.65)
    parser.add_argument("--max-generation-tokens", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO)

    pipeline = HybridInferencePipeline(
        HybridConfig(
            roberta_path=args.roberta_path,
            llm_model_name=args.llm_model_name,
            max_generation_tokens=args.max_generation_tokens,
            confidence_threshold=args.confidence_threshold,
        )
    )

    outputs = []
    for text in read_inputs(args.input_file):
        result = pipeline.run(text)
        outputs.append(result)
        print(json.dumps(result, ensure_ascii=False))

    if args.output_file:
        out_path = Path(args.output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            for result in outputs:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
