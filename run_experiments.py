import os

# Define a grid of hyperparameters
alphas = [0.2, 0.5, 0.8]
l1_ratios = [0.2, 0.5, 0.8]

print("Starting batch experiments...")

for alpha in alphas:
    for l1 in l1_ratios:
        print(f"Running experiment with alpha={alpha}, l1_ratio={l1}")
        exit_code = os.system(f"python train.py {alpha} {l1}")
        if exit_code != 0:
            print(f"Experiment failed for alpha={alpha}, l1_ratio={l1}")

print("All experiments completed.")
