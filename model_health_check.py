
class NexaMindModelHealthCheck:

    def check_model(self, model):
        results = {}

        required_attributes = [
            "input_size",
            "hidden_size",
            "output_size",
            "weights_input_hidden",
            "bias_hidden",
            "weights_hidden_output",
            "bias_output"
        ]

        for attribute in required_attributes:
            results[attribute] = hasattr(model, attribute)

        results["architecture_valid"] = self.check_architecture(model)

        results["overall_status"] = all(results.values())

        return results

    def check_architecture(self, model):
        try:
            if model.input_size <= 0:
                return False

            if model.hidden_size <= 0:
                return False

            if model.output_size <= 0:
                return False

            if len(model.weights_input_hidden) != model.input_size:
                return False

            if any(
                len(row) != model.hidden_size
                for row in model.weights_input_hidden
            ):
                return False

            if len(model.bias_hidden) != model.hidden_size:
                return False

            if len(model.weights_hidden_output) != model.hidden_size:
                return False

            if any(
                len(row) != model.output_size
                for row in model.weights_hidden_output
            ):
                return False

            if len(model.bias_output) != model.output_size:
                return False

            return True

        except (AttributeError, TypeError, ValueError):
            return False

    def print_report(self, model):
        report = self.check_model(model)

        print("\nNexaMind AI Model Health Report")
        print("-" * 35)

        for name, status in report.items():
            print(f"{name}: {status}")

        return report["overall_status"]
