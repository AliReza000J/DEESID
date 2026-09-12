from pathlib import Path
import json
import math
import matplotlib.pyplot as plt

def plot_history(json_path='history.json'):
    # 1. Read JSON file
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            history = json.load(f)
    except FileNotFoundError:
        print(f"Error: File '{json_path}' not found.")
        return
    except json.JSONDecodeError:
        print("Error: Invalid JSON format. Please check the file content.")
        return

    # 2. Filter out metrics that are entirely null (None) and handle partial nulls
    valid_metrics = {}
    for key, values in history.items():
        # Check if there is at least one non-null value
        if any(v is not None for v in values):
            # Convert any inner None to float('nan') so matplotlib can skip it gracefully
            valid_metrics[key] = [v if v is not None else float('nan') for v in values]

    metrics_names = list(valid_metrics.keys())
    num_metrics = len(metrics_names)

    if num_metrics == 0:
        print("Error: No valid metrics found to plot.")
        return

    # 3. Calculate grid dimensions
    cols = 3
    rows = math.ceil(num_metrics / cols)

    # 4. Create Subplots
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    
    if num_metrics == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    # 5. Plot each valid metric
    for i, metric in enumerate(metrics_names):
        values = valid_metrics[metric]
        epochs = range(1, len(values) + 1)
        
        ax = axes[i]
        ax.plot(epochs, values, marker='o', markersize=4, linestyle='-', linewidth=2, color='#1f77b4')
        ax.set_title(metric, fontsize=12, fontweight='bold')
        ax.set_xlabel('Epochs', fontsize=10)
        ax.set_ylabel('Value', fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.6)

    # 6. Remove empty subplots
    for j in range(num_metrics, len(axes)):
        fig.delaxes(axes[j])

    # 7. Adjust layout and show
    plt.tight_layout()
    plt.show()

RESULT_DIR = Path("results/pharmacy")

plot_history(RESULT_DIR / 'history.json')
