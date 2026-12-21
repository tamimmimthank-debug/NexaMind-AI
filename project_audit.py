
import ast
from pathlib import Path


class NexaMindProjectAudit:

    def __init__(self, project_dir="."):
        self.project_dir = Path(project_dir)

    def audit_files(self):
        results = {}

        for file_path in sorted(self.project_dir.glob("*.py")):
            if file_path.name == "project_audit.py":
                continue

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

    def create_report(self):
        results = self.audit_files()

        passed = [
            name for name, status in results.items()
            if status == "OK"
        ]

        failed = {
            name: status for name, status in results.items()
            if status != "OK"
        }

        return {
            "total_files": len(results),
            "passed": passed,
            "failed": failed,
            "all_passed": len(failed) == 0
        }

    def print_report(self):
        report = self.create_report()

        print("\nNexaMind AI Project Audit")
        print("=" * 35)
        print("Total files:", report["total_files"])
        print("Passed:", len(report["passed"]))
        print("Failed:", len(report["failed"]))

        for name, error in report["failed"].items():
            print(f"\n{name}: {error}")

        print("\nAudit complete.")
        return report


if __name__ == "__main__":
    audit = NexaMindProjectAudit()
    audit.print_report()
