from pathlib import Path
import tempfile

from nexamind_tokenizer import NexaMindTokenizer


def run_tests():
    print("=== NexaMind Tokenizer Tests ===")

    tokenizer = NexaMindTokenizer()

    # 1. Tokenization
    tokens = tokenizer.tokenize("আমি NexaMind AI")
    assert tokens == ["আমি", "NexaMind", "AI"]
    print("PASS: Bangla-English Tokenization")

    # 2. Vocabulary training
    size = tokenizer.train([
        "আমি ভালো আছি।",
        "NexaMind is learning.",
        "আমি AI তৈরি করছি।"
    ])
    assert size > 4
    print("PASS: Vocabulary Training")

    # 3. Encode
    ids = tokenizer.encode("আমি AI")
    assert ids[0] == tokenizer.vocab[tokenizer.BOS]
    assert ids[-1] == tokenizer.vocab[tokenizer.EOS]
    print("PASS: Text Encoding")

    # 4. Decode
    decoded = tokenizer.decode(ids)
    assert "আমি" in decoded and "AI" in decoded
    print("PASS: Text Decoding")

    # 5. Unknown token
    unknown_ids = tokenizer.encode("অজানা শব্দ")
    assert tokenizer.vocab[tokenizer.UNK] in unknown_ids
    print("PASS: Unknown Token")

    # 6. Save and load
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "vocab.json"

        assert tokenizer.save(path)

        loaded = NexaMindTokenizer()
        assert loaded.load(path)
        assert loaded.vocab == tokenizer.vocab

    print("PASS: Vocabulary Save and Load")

    # 7. Invalid file
    missing = Path(tempfile.gettempdir()) / "nexamind_missing_vocab.json"
    loaded = NexaMindTokenizer()
    assert loaded.load(missing) is False
    print("PASS: Missing File Handling")

    print("=== ALL TOKENIZER TESTS PASSED ===")
