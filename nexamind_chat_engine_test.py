
import tempfile
import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer
from nexamind_chat_engine import NexaMindChatEngine


def run_tests():
    print("=== NexaMind Chat Engine Tests ===", flush=True)

    torch.manual_seed(42)

    texts = [
        "আমি NexaMind তৈরি করছি।",
        "তুমি কেমন আছো?",
        "আমি ভালো আছি।",
        "Artificial intelligence learns from data.",
        "Hello, how are you?"
    ] * 10

    tokenizer = NexaMindTokenizer()
    tokenizer.train(texts)

    model = NexaMindTransformer(
        vocab_size=len(tokenizer.vocab),
        d_model=32,
        nhead=4,
        num_layers=2,
        max_seq_len=64,
        dropout=0.0
    )

    with tempfile.TemporaryDirectory() as folder:
        engine = NexaMindChatEngine(
            model,
            tokenizer,
            memory_path=f"{folder}/memory.json",
            max_history=10
        )

        response = engine.ask(
            "আমি কেমন আছি?",
            max_new_tokens=3
        )

        assert isinstance(response, str)
        assert len(response) > 0
        print("PASS: Chat Response", flush=True)

        history = engine.get_history()

        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"
        print("PASS: Conversation History", flush=True)

        assert engine.remember(
            "NexaMind বাংলা শিখছে",
            "project"
        )
        print("PASS: Conversation Memory", flush=True)

        engine.ask("তুমি কী শিখছো?", max_new_tokens=3)

        assert len(engine.get_history()) == 4
        print("PASS: Multiple Messages", flush=True)

        assert engine.clear_history()
        assert len(engine.get_history()) == 0
        print("PASS: Clear History", flush=True)

        try:
            engine.ask("")
            raise AssertionError("Empty message accepted")
        except ValueError:
            pass

        print("PASS: Invalid Message Handling", flush=True)

    print("=== ALL CHAT ENGINE TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    run_tests()
