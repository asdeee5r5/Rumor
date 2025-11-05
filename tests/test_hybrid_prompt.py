import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "torch" not in sys.modules:
    torch_stub = types.ModuleType("torch")

    def _identity_decorator(func):
        return func

    def inference_mode():
        return _identity_decorator

    def softmax(logits, dim=-1):
        return logits

    torch_stub.inference_mode = inference_mode
    torch_stub.softmax = softmax
    sys.modules["torch"] = torch_stub

if "transformers" not in sys.modules:
    transformers_stub = types.ModuleType("transformers")

    class _DummyAutoTokenizer:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def __call__(self, *args, **kwargs):
            return {}

        def decode(self, *args, **kwargs):
            return ""

    class _DummySeqModel:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def eval(self):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def generate(self, *args, **kwargs):
            return [[0]]

        @property
        def logits(self):
            return self

        def squeeze(self, *args, **kwargs):
            return self

        def max(self, *args, **kwargs):
            return self, self

        def item(self):
            return 0.0

        def tolist(self):
            return []

    class _DummyCausalLM(_DummySeqModel):
        pass

    transformers_stub.AutoTokenizer = _DummyAutoTokenizer
    transformers_stub.AutoModelForSequenceClassification = _DummySeqModel
    transformers_stub.AutoModelForCausalLM = _DummyCausalLM
    sys.modules["transformers"] = transformers_stub

from src.hybrid_pipeline import HybridLLMJudge


def test_build_prompt_preserves_braces():
    judge = object.__new__(HybridLLMJudge)
    article = "測試內容 {含有} 大括號"
    prompt = judge._build_prompt(article, roberta_label=0)

    assert article in prompt
    assert "{含有}" in prompt
    assert "RoBERTa predicted the news is real with index 0." in prompt
