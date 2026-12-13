import os
import glob
import numpy as np
import matplotlib.pyplot as plt

def get_full_name(folder_name):
    mapping = {
        'C': 'CNN',
        'V': 'VIT',
        'G': 'GRU',
        'L': 'LWM',
        'S': 'SWIN'
    }
    parts = []
    for char in folder_name.upper():
        if char in mapping:
            parts.append(mapping[char])
        else:
            parts.append(char)
    return "-".join(parts)

def main():
    base_dir = r"c:\Users\agraw\PycharmProjects\drac\Graphs\accuracy"
    
    # Find all CSV files recursively in the Graphs folder
    csv_files = glob.glob(os.path.join(base_dir, "**", "*.csv"), recursive=True)
    
    training_files = []
    validation_files = []
    
    for f in csv_files:
        basename = os.path.basename(f).upper()
        # The user mentioned if it has 'T' it's training, 'V' it's validation
        # Since 'TLGV.csv' has both T and V, we check the first character
        if basename.startswith('T'):
            training_files.append(f)
        elif basename.startswith('V'):
            validation_files.append(f)
        else:
            # Fallback if names are slightly different
            if 'T' in basename and 'V' not in basename:
                training_files.append(f)
            elif 'V' in basename and 'T' not in basename:
                validation_files.append(f)
            else:
                # If it has both and doesn't start with either, just put it in training
                training_files.append(f)
                
    # Plot Training Graphs
    if training_files:
        plt.figure(figsize=(12, 6))
        for f in training_files:
            try:
                data = np.loadtxt(f, delimiter=",")
                # Plot with the file's parent folder as label (e.g. LGS -> LWM-GRU-SWIN)
                folder_name = os.path.basename(os.path.dirname(f))
                label = get_full_name(folder_name)
                plt.plot(data, label=label, linewidth=1.5, alpha=0.85)
            except Exception as e:
                print(f"Could not load {f}: {e}")
                
        plt.title("Combined Training Accuracy", fontsize=16, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        handles, labels = plt.gca().get_legend_handles_labels()
        label_handle = dict(zip(labels, handles))
        legend_order = ['LWM-GRU-SWIN', 'LWM-GRU-VIT', 'CNN-GRU-VIT', 'CNN-GRU-SWIN', 'CNN-GRU', 'LWM-GRU']
        ordered_handles = [label_handle[l] for l in legend_order if l in label_handle]
        ordered_labels = [l for l in legend_order if l in label_handle]
        plt.legend(ordered_handles, ordered_labels, loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.autoscale(enable=True, axis='both', tight=False)
        plt.margins(x=0.02, y=0.05)
        
        save_path = os.path.join(base_dir, "combined_training.png")
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
        
    # Plot Validation Graphs
    if validation_files:
        plt.figure(figsize=(12, 6))
        for f in validation_files:
            try:
                data = np.loadtxt(f, delimiter=",")
                folder_name = os.path.basename(os.path.dirname(f))
                label = get_full_name(folder_name)
                plt.plot(data, label=label, linewidth=1.5, alpha=0.85)
            except Exception as e:
                print(f"Could not load {f}: {e}")
                
        plt.title("Combined Validation Accuracy", fontsize=16, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        handles, labels = plt.gca().get_legend_handles_labels()
        label_handle = dict(zip(labels, handles))
        legend_order = ['LWM-GRU-SWIN', 'LWM-GRU-VIT', 'CNN-GRU-VIT', 'CNN-GRU-SWIN', 'CNN-GRU', 'LWM-GRU']
        ordered_handles = [label_handle[l] for l in legend_order if l in label_handle]
        ordered_labels = [l for l in legend_order if l in label_handle]
        plt.legend(ordered_handles, ordered_labels, loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.autoscale(enable=True, axis='both', tight=False)
        plt.margins(x=0.02, y=0.05)
        
        save_path = os.path.join(base_dir, "combined_validation.png")
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")

    # Display the plots interactively
    plt.show()

if __name__ == "__main__":
    main()
