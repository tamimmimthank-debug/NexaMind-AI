
from neural_network import NexaMindNeuralNetwork
from optimizer import NexaMindSGDOptimizer
from backpropagation import NexaMindBackpropagation
from model_trainer import NexaMindModelTrainer


def expect_error(name, function, error_type):
    try:
        function()
    except error_type:
        print("PASS:", name)
    except Exception as error:
        raise AssertionError(
            f"{name}: Unexpected {type(error).__name__}"
        ) from error
    else:
        raise AssertionError(f"{name}: Error পাওয়া যায়নি!")


def run_tests():
    print("=== NexaMind Edge Case Test ===")

    model = NexaMindNeuralNetwork(2, 4, 2, seed=42)
    optimizer = NexaMindSGDOptimizer(learning_rate=1.0)
    bp = NexaMindBackpropagation(learning_rate=0.1)
    trainer = NexaMindModelTrainer(model, optimizer, bp)

    dataset = [
        {"inputs": [0.0, 0.0], "targets": [1.0, 0.0]}
    ]

    expect_error(
        "Negative Epoch",
        lambda: trainer.train(dataset, epochs=-1),
        ValueError
    )

    expect_error(
        "Float Epoch",
        lambda: trainer.train(dataset, epochs=1.5),
        ValueError
    )

    expect_error(
        "Boolean Epoch",
        lambda: trainer.train(dataset, epochs=True),
        ValueError
    )

    expect_error(
        "Zero Patience",
        lambda: trainer.train(dataset, patience=0),
        ValueError
    )

    expect_error(
        "Negative Min Delta",
        lambda: trainer.train(dataset, min_delta=-0.1),
        ValueError
    )

    expect_error(
        "Infinite Min Delta",
        lambda: trainer.train(dataset, min_delta=float("inf")),
        ValueError
    )

    expect_error(
        "Invalid Early Stopping",
        lambda: trainer.train(dataset, early_stopping=1),
        TypeError
    )

    expect_error(
        "String Input",
        lambda: trainer.train_sample(["a", 0.5], [1.0, 0.0]),
        TypeError
    )

    expect_error(
        "NaN Target",
        lambda: trainer.train_sample([0.5, 0.5], [float("nan"), 0.0]),
        ValueError
    )

    print("\nসব Edge Case Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
