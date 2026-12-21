
import ast
from pathlib import Path


class NexaMindProjectAudit:

    REQUIRED_FILES = [
        "main.py", "brain.py", "language.py", "memory.py",
        "learning.py", "reasoning.py", "knowledge.py",
        "conversation.py", "database.py", "config.py",
        "validation.py", "logger.py", "feedback.py",
        "personality.py", "intent.py", "response_generator.py",
        "context_manager.py", "knowledge_retriever.py",
        "question_analyzer.py", "conversation_engine.py",
        "user_profile.py", "correction_manager.py",
        "session_manager.py", "text_normalizer.py",
        "knowledge_validator.py", "short_term_memory.py",
        "conversation_summarizer.py", "response_memory.py",
        "learning_tracker.py", "knowledge_graph.py",
        "semantic_matcher.py", "training_data_manager.py",
        "tokenizer.py", "dataset_cleaner.py", "model_config.py",
        "dataset_splitter.py", "model_metrics.py",
        "model_checkpoint.py", "neural_network.py",
        "activation_functions.py", "loss_functions.py",
        "optimizer.py", "backpropagation.py", "model_trainer.py",
        "model_evaluator.py", "model_serializer.py",
        "test_model.py", "model_health_check.py",
        "model_manager.py", "model_manager_test.py",
        "system_diagnostics.py"
    ]

    def __init__(self, project_dir=None):
        self.project_dir = (
            Path(project_dir).resolve()
            if project_dir
            else Path(__file__).resolve().parent
        )

    def check_required_files(self):
        return {
            filename: (self.project_dir / filename).is_file()
            for filename in self.REQUIRED_FILES
        }

    def check_syntax(self):
        results = {}

        for file_path in sorted(self.project_dir.glob("*.py")):
            try:
                source = file_path.read_text(encoding="utf-8")
                ast.parse(source, filename=str(file_path))
                results[file_path.name] = "OK"

            except SyntaxError as error:
                results[file_path.name] = (
                    f"SyntaxError: line {error.lineno}: {error.msg}"
                )

            except OSError as error:
                results[file_path.name] = f"FileError: {error}"

        return results

    def check_local_imports(self):
        available_modules = {
            path.stem
            for path in self.project_dir.glob("*.py")
        }

        results = {}

        for file_path in sorted(self.project_dir.glob("*.py")):
            try:
                tree = ast.parse(
                    file_path.read_text(encoding="utf-8")
                )

                missing = []

                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        names = [
                            alias.name.split(".")[0]
                            for alias in node.names
                        ]

                    elif isinstance(node, ast.ImportFrom):
                        names = (
                            [node.module.split(".")[0]]
                            if node.module and node.level == 0
                            else []
                        )
                    else:
                        continue

                    for name in names:
                        if (
                            name in self.REQUIRED_MODULE_NAMES
                            and name not in available_modules
                        ):
                            missing.append(name)

                results[file_path.name] = sorted(set(missing))

            except (SyntaxError, OSError):
                results[file_path.name] = [
                    "ফাইল পড়া বা Syntax পরীক্ষা ব্যর্থ"
                ]

        return results

    @property
    def REQUIRED_MODULE_NAMES(self):
        return {
            Path(filename).stem
            for filename in self.REQUIRED_FILES
        }

    def create_report(self):
        required = self.check_required_files()
        syntax = self.check_syntax()
        imports = self.check_local_imports()

        missing_files = [
            name for name, exists in required.items()
            if not exists
        ]

        syntax_errors = {
            name: status for name, status in syntax.items()
            if status != "OK"
        }

        import_errors = {
            name: missing for name, missing in imports.items()
            if missing
        }

        return {
            "required_file_count": len(required),
            "existing_required_files": sum(required.values()),
            "missing_files": missing_files,
            "syntax_checked": len(syntax),
            "syntax_errors": syntax_errors,
            "import_errors": import_errors,
            "syntax_passed": not syntax_errors,
            "files_complete": not missing_files,
            "imports_passed": not import_errors
        }

    def print_report(self):
        report = self.create_report()

        print("\nNexaMind AI Project Audit")
        print("=" * 40)

        print("প্রয়োজনীয় ফাইল:", report["required_file_count"])
        print("পাওয়া গেছে:", report["existing_required_files"])
        print("Syntax পরীক্ষা:", report["syntax_checked"])

        print("\nঅনুপস্থিত ফাইল:")
        print(report["missing_files"] or "কোনোটি নেই")

        print("\nSyntax সমস্যা:")
        print(report["syntax_errors"] or "কোনোটি নেই")

        print("\nLocal Import সমস্যা:")
        print(report["import_errors"] or "কোনোটি নেই")

        print("\nSyntax সফল:", report["syntax_passed"])
        print("ফাইল সম্পূর্ণ:", report["files_complete"])
        print("Import সফল:", report["imports_passed"])

        return report


if __name__ == "__main__":
    audit = NexaMindProjectAudit()
    audit.print_report()
