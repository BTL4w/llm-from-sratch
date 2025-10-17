import matplotlib.pyplot as plt


def plot_values(epochs_seen, examples_seen, train_values, val_values, label="loss"):
    figure, primary_axis = plt.subplots(figsize=(5, 3))

    primary_axis.plot(epochs_seen, train_values, label=f"Training {label}")
    primary_axis.plot(epochs_seen, val_values, linestyle="-.", label=f"Validation {label}")
    
    primary_axis.set_xlabel("Epochs")
    primary_axis.set_ylabel(label.capitalize())
    primary_axis.legend()

    secondary_axis = primary_axis.twiny()
    secondary_axis.plot(examples_seen, train_values, alpha=0)
    secondary_axis.set_xlabel("Examples seen")

    figure.tight_layout()
    
    filename = f"{label}-plot.pdf"
    plt.savefig(filename)
    plt.show()

