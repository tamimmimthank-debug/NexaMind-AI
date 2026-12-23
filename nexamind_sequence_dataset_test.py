from nexamind_sequence_dataset import NexaMindSequenceDataset


def run_tests():
    print("=== NexaMind Sequence Dataset Tests ===")

    dataset = NexaMindSequenceDataset()

    assert dataset.add_sequence([1, 2, 3])
    print("PASS: Add Sequence")

    assert dataset.add_sequence([]) is False
    print("PASS: Empty Sequence")

    count = dataset.add_many([
        [4, 5],
        [6, 7, 8]
    ])
    assert count == 2
    print("PASS: Add Multiple Sequences")

    try:
        dataset.add_sequence("123")
        assert False
    except TypeError:
        pass
    print("PASS: Invalid Sequence Type")

    try:
        dataset.add_sequence([1, -2, 3])
        assert False
    except ValueError:
        pass
    print("PASS: Invalid Token")

    stats = dataset.get_statistics()
    assert stats["total_sequences"] == 3
    assert stats["total_tokens"] == 8
    print("PASS: Dataset Statistics")

    padded = dataset.pad_sequences(4)
    assert padded == [
        [1, 2, 3, 0],
        [4, 5, 0, 0],
        [6, 7, 8, 0]
    ]
    print("PASS: Padding")

    truncated = NexaMindSequenceDataset([[1, 2, 3, 4, 5]])
    assert truncated.pad_sequences(3) == [[1, 2, 3]]
    print("PASS: Truncation")

    try:
        dataset.pad_sequences(0)
        assert False
    except ValueError:
        pass
    print("PASS: Invalid Padding Length")

    dataset.clear()
    assert len(dataset) == 0
    print("PASS: Clear Dataset")

    print("=== ALL 10 SEQUENCE DATASET TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
