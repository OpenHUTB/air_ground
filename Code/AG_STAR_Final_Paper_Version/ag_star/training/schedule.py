"""Default paper budgets and validation checkpoints, shared with the CLI."""

FC_EPOCHS = 10
HEAD_EPOCHS = 3
BASE_EPOCHS = 5
CVSR_EPOCHS = 5
RECOMPUTE_EPOCHS = 5


def evaluation_epochs(epochs):
    """Evaluate odd epochs and always include the final checkpoint."""
    return [*range(1, epochs, 2), epochs]
