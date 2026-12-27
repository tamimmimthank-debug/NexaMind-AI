
import json
import tempfile
from pathlib import Path

from knowledge import NexaMindKnowledge


def run_tests():
    print("=== Knowledge Persistence Tests ===", flush=True)

    with tempfile.TemporaryDirectory() as folder:
        storage_path = Path(folder) / "knowledge.json"

        # Test 1: Save knowledge
        knowledge = NexaMindKnowledge()
        knowledge.file_path = storage_path
        knowledge.knowledge = []

        assert knowledge.add(
            "NexaMind",
            "NexaMind একটি স্বাধীন Local AI প্রকল্প।",
            source="test"
        )

        assert storage_path.exists()
        print("PASS: Knowledge File Created", flush=True)

        # Test 2: Valid JSON storage
        with storage_path.open("r", encoding="utf-8") as file:
            saved_data = json.load(file)

        assert len(saved_data) == 1
        assert saved_data[0]["topic"] == "NexaMind"
        print("PASS: Knowledge Saved as Valid JSON", flush=True)

        # Test 3: Reload after creating a new instance
        reloaded = NexaMindKnowledge()
        reloaded.file_path = storage_path
        reloaded.knowledge = reloaded.load()

        assert reloaded.count() == 1
        assert reloaded.get_topic("NexaMind")[0]["information"] == (
            "NexaMind একটি স্বাধীন Local AI প্রকল্প।"
        )
        print("PASS: Knowledge Reloaded", flush=True)

        # Test 4: Search after reload
        results = reloaded.search("স্বাধীন Local AI")

        assert len(results) == 1
        print("PASS: Search After Reload", flush=True)

        # Test 5: Update persists
        assert reloaded.update(
            0,
            "NexaMind নিজস্ব AI তৈরির প্রকল্প।"
        )

        updated = NexaMindKnowledge()
        updated.file_path = storage_path
        updated.knowledge = updated.load()

        assert updated.knowledge[0]["information"] == (
            "NexaMind নিজস্ব AI তৈরির প্রকল্প।"
        )
        print("PASS: Updated Knowledge Persists", flush=True)

        # Test 6: Delete persists
        assert updated.delete(0)

        final_check = NexaMindKnowledge()
        final_check.file_path = storage_path
        final_check.knowledge = final_check.load()

        assert final_check.count() == 0
        print("PASS: Deleted Knowledge Stays Deleted", flush=True)

    print("=== ALL 6 PERSISTENCE TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    run_tests()
