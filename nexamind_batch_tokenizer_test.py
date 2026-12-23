from nexamind_batch_tokenizer import NexaMindBatchTokenizer


def run_tests():
    print("=== NexaMind Batch Tokenizer Tests ===")

    batch = NexaMindBatchTokenizer()

    texts = [
        "আমি NexaMind তৈরি করছি।",
        "আমি AI শিখছি।",
        "বাংলা ভাষা সুন্দর।"
    ]

    batch.tokenizer.train(texts)

    # 1. Batch Tokenization
    tokens = batch.tokenize_batch(texts)
    assert len(tokens) == 3
    print("PASS: Batch Tokenization")

    # 2. Batch Encoding
    encoded = batch.encode_batch(texts)
    assert len(encoded) == 3
    print("PASS: Batch Encoding")

    # 3. Batch Decoding
    decoded = batch.decode_batch(encoded)
    assert decoded == texts
    print("PASS: Batch Decoding")

    # 4. Padding
    padded = batch.encode_batch(texts, padding=True)
    lengths = [len(ids) for ids in padded]
    assert len(set(lengths)) == 1
    print("PASS: Padding")

    # 5. Padding Token
    pad_id = batch.tokenizer.vocab["<PAD>"]
    assert any(pad_id in ids for ids in padded)
    print("PASS: Padding Token")

    # 6. No Special Tokens
    encoded_plain = batch.encode_batch(
        texts,
        add_special_tokens=False
    )
    assert all(
        batch.tokenizer.vocab["<BOS>"] not in ids
        and batch.tokenizer.vocab["<EOS>"] not in ids
        for ids in encoded_plain
    )
    print("PASS: Special Token Control")

    # 7. Truncation
    truncated = batch.encode_batch(
        texts,
        max_length=4,
        truncation=True
    )
    assert all(len(ids) <= 4 for ids in truncated)
    print("PASS: Truncation")

    # 8. Invalid Input
    try:
        batch.tokenize_batch("invalid")
        assert False
    except TypeError:
        print("PASS: Invalid Input")

    # 9. Invalid Max Length
    try:
        batch.encode_batch(texts, max_length=-1)
        assert False
    except ValueError:
        print("PASS: Invalid Max Length")

    # 10. Empty Batch
    empty = batch.encode_batch([], padding=True)
    assert empty == []
    assert batch.decode_batch([]) == []
    print("PASS: Empty Batch")

    print("=== ALL 10 BATCH TOKENIZER TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
