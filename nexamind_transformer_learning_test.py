
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer


def run_tests():
    print("=== Transformer Learning Tests ===", flush=True)

    torch.manual_seed(42)

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        # 1. Prepare training knowledge
        texts = [
            "বাংলাদেশের রাজধানী ঢাকা।",
            "NexaMind একটি স্বাধীন Local AI প্রকল্প।",
            "ঢাকা বাংলাদেশের রাজধানী।",
        ] * 30

        tokenizer = NexaMindTokenizer()
        tokenizer.train(texts)

        assert len(tokenizer.vocab) > 4
        print("PASS: Training Vocabulary Created", flush=True)

        # 2. Prepare training sequences
        sequences = []

        for text in texts:
            ids = tokenizer.encode(text)
            input_ids = torch.tensor([ids[:-1]], dtype=torch.long)
            targets = torch.tensor([ids[1:]], dtype=torch.long)
            sequences.append((input_ids, targets))

        assert sequences
        print("PASS: Training Data Prepared", flush=True)

        # 3. Create actual Transformer
        model = NexaMindTransformer(
            vocab_size=len(tokenizer.vocab),
            d_model=32,
            nhead=4,
            num_layers=2,
            max_seq_len=64,
            dropout=0.0
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.003
        )

        print("PASS: Transformer and Optimizer Created", flush=True)

        # 4. Measure initial loss
        model.eval()

        with torch.no_grad():
            initial_loss = sum(
                F.cross_entropy(
                    model(inputs).reshape(-1, len(tokenizer.vocab)),
                    targets.reshape(-1)
                ).item()
                for inputs, targets in sequences
            ) / len(sequences)

        print("Initial Loss:", initial_loss, flush=True)

        # 5. Train the actual model
        model.train()

        for epoch in range(100):
            total_loss = 0.0

            for inputs, targets in sequences:
                optimizer.zero_grad()

                logits = model(inputs)

                loss = F.cross_entropy(
                    logits.reshape(-1, len(tokenizer.vocab)),
                    targets.reshape(-1)
                )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )
                optimizer.step()

                total_loss += loss.item()

            if (epoch + 1) % 25 == 0:
                print(
                    f"Epoch {epoch + 1}: "
                    f"Loss {total_loss / len(sequences):.4f}",
                    flush=True
                )

        print("PASS: Actual Transformer Training", flush=True)

        # 6. Measure final loss
        model.eval()

        with torch.no_grad():
            final_loss = sum(
                F.cross_entropy(
                    model(inputs).reshape(-1, len(tokenizer.vocab)),
                    targets.reshape(-1)
                ).item()
                for inputs, targets in sequences
            ) / len(sequences)

        print("Final Loss:", final_loss, flush=True)

        assert torch.isfinite(torch.tensor(final_loss))
        assert final_loss < initial_loss

        print("PASS: Training Reduced Loss", flush=True)

        # 7. Save trained model
        model_path = folder / "trained_model.pt"

        torch.save(
            model.state_dict(),
            model_path
        )

        assert model_path.is_file()
        print("PASS: Trained Model Saved", flush=True)

        # 8. Reload trained model
        restored = NexaMindTransformer(
            vocab_size=len(tokenizer.vocab),
            d_model=32,
            nhead=4,
            num_layers=2,
            max_seq_len=64,
            dropout=0.0
        )

        restored.load_state_dict(
            torch.load(
                model_path,
                map_location="cpu",
                weights_only=True
            )
        )

        restored.eval()

        with torch.no_grad():
            sample = sequences[0][0]
            original_output = model(sample)
            restored_output = restored(sample)

        assert torch.allclose(
            original_output,
            restored_output,
            atol=1e-6
        )

        print("PASS: Trained Model Reloaded", flush=True)

    print("=== ALL 8 TRANSFORMER LEARNING TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    run_tests()
