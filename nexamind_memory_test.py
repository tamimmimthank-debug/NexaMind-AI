import tempfile
from pathlib import Path

from nexamind_memory import NexaMindMemory


def run_tests():
    print("=== NexaMind Memory Test ===")

    with tempfile.TemporaryDirectory() as folder:

        path = Path(folder) / "memory.json"
        memory = NexaMindMemory(path)

        assert memory.count() == 0
        print("PASS: Empty Memory")

        assert memory.add_memory(
            "আমি বাংলা ভাষায় কথা বলতে পছন্দ করি",
            "preference"
        )
        print("PASS: Add Memory")

        assert memory.count() == 1
        print("PASS: Memory Count")

        results = memory.search_memory("বাংলা")
        assert len(results) == 1
        print("PASS: Memory Search")

        assert len(memory.get_memories("preference")) == 1
        print("PASS: Category Filter")

        restored = NexaMindMemory(path)
        assert restored.count() == 1
        print("PASS: Memory Persistence")

        assert restored.delete_memory(1)
        assert restored.count() == 0
        print("PASS: Memory Delete")

    print("সব NexaMind Memory Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
