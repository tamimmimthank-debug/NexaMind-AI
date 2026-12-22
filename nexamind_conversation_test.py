import tempfile
from pathlib import Path

from nexamind_conversation import NexaMindConversation


def run_tests():
    print("=== NexaMind Conversation Test ===")

    with tempfile.TemporaryDirectory() as folder:

        memory_path = str(Path(folder) / "memory.json")

        chat = NexaMindConversation(
            memory_path=memory_path,
            max_history=3
        )

        assert chat.add_message("user", "হ্যালো")
        print("PASS: User Message")

        assert chat.add_message("assistant", "হ্যালো! কেমন আছেন?")
        print("PASS: Assistant Message")

        assert len(chat.get_history()) == 2
        print("PASS: Conversation History")

        assert chat.remember("ব্যবহারকারী বাংলা ভাষায় কথা বলেন")
        print("PASS: Conversation Memory")

        context = chat.build_context()
        assert "হ্যালো" in context
        assert "বাংলা ভাষায়" in context
        print("PASS: Context Building")

        chat.add_message("user", "প্রথম")
        chat.add_message("assistant", "দ্বিতীয়")
        assert len(chat.get_history()) == 3
        print("PASS: History Limit")

        assert chat.clear_history()
        assert len(chat.get_history()) == 0
        print("PASS: Clear History")

    print("সব Conversation Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
