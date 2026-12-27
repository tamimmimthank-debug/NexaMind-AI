
import tempfile
from pathlib import Path

import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer
from nexamind_language_model_trainer import NexaMindLanguageModelTrainer
from nexamind_model_checkpoint import NexaMindModelCheckpoint
from nexamind_text_generator import NexaMindTextGenerator
from nexamind_chat_engine import NexaMindChatEngine


class EmptyKnowledge:
    def get_all(self):
        return []


def build_batch(tokenizer, texts):
    sequences = [
        tokenizer.encode(text)
        for text in texts
    ]

    max_length = max(len(ids) - 1 for ids in sequences)

    inputs = []
    targets = []
    masks = []

    for ids in sequences:
        source = ids[:-1]
        target = ids[1:]
        padding = max_length - len(source)

        inputs.append(source + [0] * padding)
        targets.append(target + [0] * padding)
        masks.append([1] * len(source) + [0] * padding)

    return {
        "input_ids": torch.tensor(inputs, dtype=torch.long),
        "target_ids": torch.tensor(targets, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long)
    }


def run_tests():
    print("=== Transformer Pipeline Integration Tests ===", flush=True)

    torch.manual_seed(42)

    texts = [
        "বাংলাদেশের রাজধানী ঢাকা।",
        "ঢাকা বাংলাদেশের রাজধানী।",
        "NexaMind একটি স্বাধীন AI প্রকল্প।",
        "NexaMind নিজস্ব মডেল ব্যবহার করে।"
    ]

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        # 1. Tokenizer training
        tokenizer = NexaMindTokenizer()
        tokenizer.train(texts)

        assert len(tokenizer.vocab) > 4
        print("PASS: Tokenizer Training", flush=True)

        # 2. Prepare training data
        batch = build_batch(tokenizer, texts)

        assert batch["input_ids"].shape == batch["target_ids"].shape
        print("PASS: Training Data Preparation", flush=True)

        # 3. Create Transformer
        model = NexaMindTransformer(
            vocab_size=len(tokenizer.vocab),
            d_model=32,
            nhead=4,
            num_layers=2,
            max_seq_len=64,
            dropout=0.0
        )

        print("PASS: Transformer Creation", flush=True)

        # 4. Train with existing trainer
        trainer = NexaMindLanguageModelTrainer(
            model=model,
            dataloader=[batch],
            learning_rate=0.003,
            epochs=4,
            pad_token_id=0
        )

        result = trainer.train()

        assert result["training_successful"] is True
        assert result["training_steps"] == 4
        print("PASS: Existing Trainer Integration", flush=True)

        # 5. Save tokenizer
        vocab_path = folder / "vocab.json"
        assert tokenizer.save(vocab_path) is True
        print("PASS: Tokenizer Persistence", flush=True)

        # 6. Save model checkpoint
        checkpoint_path = folder / "transformer_checkpoint.pt"
        checkpoint = NexaMindModelCheckpoint(checkpoint_path)

        checkpoint.save(
            model,
            optimizer=trainer.optimizer,
            epoch=4,
            global_step=trainer.training_steps,
            history=trainer.get_history(),
            metadata={
                "vocab_size": len(tokenizer.vocab),
                "d_model": 32,
                "nhead": 4,
                "num_layers": 2,
                "max_seq_len": 64,
                "dropout": 0.0
            }
        )

        assert checkpoint.exists()
        print("PASS: Model Checkpoint Saved", flush=True)

        # 7. Reload tokenizer and model
        restored_tokenizer = NexaMindTokenizer()
        assert restored_tokenizer.load(vocab_path)

        restored_model = NexaMindTransformer(
            vocab_size=len(restored_tokenizer.vocab),
            d_model=32,
            nhead=4,
            num_layers=2,
            max_seq_len=64,
            dropout=0.0
        )

        loaded = checkpoint.load(restored_model)

        assert loaded["success"] is True
        assert loaded["epoch"] == 4
        print("PASS: Model and Tokenizer Reloaded", flush=True)

        # 8. Test text generation
        generator = NexaMindTextGenerator(
            restored_model,
            restored_tokenizer
        )

        generated = generator.generate(
            "বাংলাদেশের রাজধানী",
            max_new_tokens=4,
            top_k=3
        )

        assert isinstance(generated, str)
        print("PASS: Reloaded Model Text Generation", flush=True)

        # 9. Test Chat Engine integration
        chat = NexaMindChatEngine(
            model=restored_model,
            tokenizer=restored_tokenizer,
            memory_path=str(folder / "chat_memory.json"),
            knowledge=EmptyKnowledge()
        )

        response = chat.ask(
            "NexaMind কী?",
            max_new_tokens=3
        )

        assert isinstance(response, str)
        assert len(chat.get_history()) >= 2
        print("PASS: Transformer Chat Integration", flush=True)

    print("=== ALL 9 PIPELINE TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    run_tests()
