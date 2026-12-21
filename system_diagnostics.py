
import importlib
from pathlib import Path


class NexaMindSystemDiagnostics:

    REQUIRED_MODULES = [
        "main",
        "brain",
        "language",
        "memory",
        "learning",
        "reasoning",
        "knowledge",
        "conversation",
        "database",
        "config",
        "validation",
        "logger",
        "feedback",
        "personality",
        "intent",
        "response_generator",
        "context_manager",
        "knowledge_retriever",
        "question_analyzer",
        "conversation_engine",
        "user_profile",
        "correction_manager",
        "session_manager",
        "text_normalizer",
        "knowledge_validator",
        "short_term_memory",
        "conversation_summarizer",
        "response_memory",
        "learning_tracker",
        "knowledge_graph",
        "semantic_matcher",
        "training_data_manager",
        "tokenizer",
        "dataset_cleaner",
        "model_config",
        "dataset_splitter",
        "model_metrics",
        "model_checkpoint",
        "neural_network",
        "activation_functions",
        "loss_functions",
        "optimizer",
        "backpropagation",
        "model_trainer",
        "model_evaluator",
        "model_serializer",
        "test_model",
        "model_health_check",
        "model_manager",
        "model_manager_test"
    ]

    def check_modules(self):
        results = {}

        for module_name in self.REQUIRED_MODULES:
            try:
                importlib.import_module(module_name)
                results[module_name] = "OK"

            except Exception as error:
                results[module_name] = (
                    f"ERROR: {type(error).__name__}: {error}"
                )

        return results

    def check_files(self):
        return {
            name: Path(f"{name}.py").is_file()
            for name in self.REQUIRED_MODULES
        }

    def create_report(self):
        files = self.check_files()
        modules = self.check_modules()

        report = {
            "files": files,
            "modules": modules,
            "missing_files": [
                name for name, exists in files.items()
                if not exists
            ],
            "failed_modules": [
                name for name, status in modules.items()
                if status != "OK"
            ]
        }

        report["overall_status"] = (
            not report["missing_files"]
            and not report["failed_modules"]
        )

        return report

    def print_report(self):
        report = self.create_report()

        print("\nNexaMind AI System Diagnostics")
        print("=" * 40)

        for name, status in report["modules"].items():
            print(f"{name}: {status}")

        print("\nMissing files:", report["missing_files"])
        print("Failed modules:", report["failed_modules"])
        print("Overall status:", report["overall_status"])

        return report


if __name__ == "__main__":
    diagnostics = NexaMindSystemDiagnostics()
    diagnostics.print_report()
