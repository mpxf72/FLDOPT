import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ----------------------------
# 1. Tiny dataset: circle vs non-circle
# ----------------------------

def make_circle_data(n_samples=2000, radius=1.0, seed=0):
    rng = np.random.default_rng(seed)
    # points in square [-2, 2] x [-2, 2]
    X = rng.uniform(-2.0, 2.0, size=(n_samples, 2))
    r = np.sqrt((X[:, 0] ** 2) + (X[:, 1] ** 2))
    y = (r < radius).astype(np.float32)  # inside circle = 1, outside = 0
    return X.astype(np.float32), y.reshape(-1, 1)

# ----------------------------
# 2. MLP with more hidden layers (deeper network)
# ----------------------------

class PlasticMLP(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=16, num_hidden=4, output_dim=1):
        super().__init__()
        self.hidden_layers = nn.ModuleList()
        last_dim = input_dim
        for _ in range(num_hidden):
            self.hidden_layers.append(nn.Linear(last_dim, hidden_dim))
            last_dim = hidden_dim
        self.out_layer = nn.Linear(last_dim, output_dim)
        self.num_hidden = num_hidden
        self.hidden_dim = hidden_dim

    def forward(self, x):
        h = x
        for layer in self.hidden_layers:
            h = torch.relu(layer(h))
        out = self.out_layer(h)
        return out

# ----------------------------
# 3. 2D continuity-based plasticity field (Method 2 + noisy drive)
# ----------------------------

def update_rho_2d(
    rho,
    grad_act,
    mod_scalar,
    dt=0.15,
    kappa=0.1,
    gamma=1.0,
    tau_stable=0.01,
    conserve_mass=True,
    temperature=0.02,   # noise strength in drive
):
    """
    Option B: Noise injected directly into the drive term.
    rho:        (L, H) plasticity density
    grad_act:   (L, H) gradient magnitude per neuron
    mod_scalar: scalar neuromod signal (e.g. current loss)
    """
    L, H = rho.shape
    device = rho.device
    Jx = torch.zeros(L + 1, H, device=device)   # vertical flux
    Jy = torch.zeros(L, H + 1, device=device)   # horizontal flux

    if conserve_mass:
        total_old = rho.sum()

    # Vertical flux (between layers)
    for l in range(L - 1):
        dgrad = grad_act[l + 1] - grad_act[l]  # (H,)
        stability = F.relu(tau_stable - grad_act[l])  # (H,)

        # basic drive: gradient diff + loss + stability push-out
        drive = dgrad + 1.0 * mod_scalar + gamma * stability

        # add noise to drive
        if temperature > 0.0:
            drive = drive + temperature * torch.randn_like(drive)

        Jx[l + 1] = kappa * rho[l] * F.relu(drive)

    # Horizontal flux (within layer)
    for l in range(L):
        for j in range(H - 1):
            dgrad = grad_act[l, j + 1] - grad_act[l, j]
            stability = F.relu(tau_stable - grad_act[l, j])

            drive = dgrad + 1.0 * mod_scalar + gamma * stability

            if temperature > 0.0:
                drive = drive + temperature * torch.randn_like(drive)

            Jy[l, j + 1] = kappa * rho[l, j] * F.relu(drive)

    # Continuity update
    rho_new = rho.clone()
    for l in range(L):
        for j in range(H):
            rho_new[l, j] = rho[l, j] - dt * (
                Jx[l + 1, j] - Jx[l, j] +
                Jy[l, j + 1] - Jy[l, j]
            )

    rho_new = torch.clamp(rho_new, min=0.0)

    # Mass conservation: keep overall plasticity level constant
    if conserve_mass:
        total_new = rho_new.sum()
        if total_new > 0:
            rho_new = rho_new * (total_old / total_new)

    return rho_new

def rho_to_lr(rho, base_lr=0.05):
    """
    Map plasticity density to learning rates.
    Direct proportional mapping.
    Assumes rho >= 0.
    """
    return base_lr * rho

# ----------------------------
# 4. Training utilities
# ----------------------------

def accuracy_and_posrate(model, X, y):
    model.eval()
    with torch.no_grad():
        logits = model(X)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        acc = (preds == y).float().mean().item()
        pos_rate = preds.mean().item()  # fraction predicted as class 1
    model.train()
    return acc, pos_rate

def run_training(
    use_plasticity=True,
    epochs=40,
    batch_size=64,
    device=None,
    dt=0.15,
    kappa=0.1,
    gamma=1.0,
    tau_stable=0.01,
    temp_start=0.003,
    temp_end=0.0001,
    lr_start=0.5,
    lr_end=0.05,
    anneal_power=1.0,  # controls how fast temp & lr decrease
):
    # Device selection (prefers MPS, then CUDA, then CPU)
    if device is None:
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

    print(f"Using device: {device} | plasticity: {use_plasticity}")

    # Data
    X_train_np, y_train_np = make_circle_data(2000, radius=1.0, seed=0)
    X_test_np,  y_test_np  = make_circle_data(1000, radius=1.0, seed=1)

    X_train = torch.from_numpy(X_train_np).to(device)
    y_train = torch.from_numpy(y_train_np).to(device)
    X_test  = torch.from_numpy(X_test_np).to(device)
    y_test  = torch.from_numpy(y_test_np).to(device)

    # Deeper model: 4 hidden layers of 16 units each
    model = PlasticMLP(input_dim=2, hidden_dim=16, num_hidden=4, output_dim=1).to(device)

    # Class imbalance: upweight positive (inside circle)
    pos_weight = torch.tensor([3.0], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Baseline optimizer (Adam) for non-plastic mode
    if not use_plasticity:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 2D plasticity field: (num_hidden_layers, hidden_dim)
    rho = torch.ones(model.num_hidden, model.hidden_dim, device=device) * 1.0

    n_batches = math.ceil(len(X_train) / batch_size)

    # "Time" = total samples seen; we cool over epochs * dataset_size
    dataset_size = len(X_train)
    total_samples_target = epochs * dataset_size
    samples_seen = 0

    loss_history = []
    energy_history = []
    posrate_history = []

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(X_train), device=device)
        X_train = X_train[perm]
        y_train = y_train[perm]

        epoch_loss = 0.0
        epoch_energy = 0.0

        # for logging: last values from final batch
        last_temp = temp_start
        last_lr = lr_start
        last_progress = 0.0

        for b in range(n_batches):
            start = b * batch_size
            end = min((b + 1) * batch_size, len(X_train))
            xb = X_train[start:end]
            yb = y_train[start:end]

            # ---- time update: progress based on samples seen ----
            batch_size_eff = xb.shape[0]
            samples_seen += batch_size_eff

            raw_progress = min(samples_seen / total_samples_target, 1.0)
            progress = raw_progress ** anneal_power

            temperature_step = temp_start + progress * (temp_end - temp_start)
            lr_step          = lr_start   + progress * (lr_end   - lr_start)

            last_temp = temperature_step
            last_lr = lr_step
            last_progress = progress

            logits = model(xb)
            loss = criterion(logits, yb)

            for p in model.parameters():
                if p.grad is not None:
                    p.grad.zero_()
            loss.backward()

            if use_plasticity:
                # gradient magnitude per hidden neuron
                grad_act = torch.zeros_like(rho)
                for l, layer in enumerate(model.hidden_layers):
                    gW = layer.weight.grad  # (hidden_dim, prev_dim)
                    grad_act[l] = gW.norm(dim=1)

                # update plasticity field with per-batch temperature
                rho = update_rho_2d(
                    rho,
                    grad_act,
                    mod_scalar=loss.detach(),
                    dt=dt,
                    kappa=kappa,
                    gamma=gamma,
                    tau_stable=tau_stable,
                    conserve_mass=True,
                    temperature=temperature_step,
                )

                # per-neuron learning rates with per-batch base_lr
                eta = rho_to_lr(rho, base_lr=lr_step)  # shape (L, H)

                batch_energy = 0.0
                with torch.no_grad():
                    # hidden layers
                    for l, layer in enumerate(model.hidden_layers):
                        gW = layer.weight.grad
                        gb = layer.bias.grad
                        lr_neuron = eta[l].unsqueeze(1)  # (H, 1)

                        update_W = lr_neuron * gW
                        update_b = eta[l] * gb

                        batch_energy += (update_W ** 2).sum().item()
                        batch_energy += (update_b ** 2).sum().item()

                        layer.weight -= update_W
                        layer.bias   -= update_b

                    # output layer LR tracks hidden LR (cooling too)
                    out_lr = lr_step * 0.4
                    gW_out = model.out_layer.weight.grad
                    gb_out = model.out_layer.bias.grad
                    update_W_out = out_lr * gW_out
                    update_b_out = out_lr * gb_out

                    batch_energy += (update_W_out ** 2).sum().item()
                    batch_energy += (update_b_out ** 2).sum().item()

                    model.out_layer.weight -= update_W_out
                    model.out_layer.bias   -= update_b_out

                epoch_energy += batch_energy

            else:
                # Baseline Adam + energy tracking
                batch_energy = 0.0
                with torch.no_grad():
                    old_params = [p.data.clone() for p in model.parameters()]
                optimizer.step()
                with torch.no_grad():
                    for p, old in zip(model.parameters(), old_params):
                        batch_energy += ((p.data - old) ** 2).sum().item()
                epoch_energy += batch_energy

            epoch_loss += loss.item()

        avg_loss = epoch_loss / n_batches
        avg_energy = epoch_energy / n_batches
        loss_history.append(avg_loss)
        energy_history.append(avg_energy)

        # Evaluate
        train_acc, train_posrate = accuracy_and_posrate(model, X_train, y_train)
        test_acc, test_posrate   = accuracy_and_posrate(model, X_test,  y_test)
        posrate_history.append(train_posrate)

        if use_plasticity:
            print(
                f"Epoch {epoch:02d} | "
                f"Loss: {avg_loss:.4f} | "
                f"Energy: {avg_energy:.3e} | "
                f"Train acc: {train_acc:.3f} | Test acc: {test_acc:.3f} | "
                f"Train pos-rate: {train_posrate:.3f} | "
                f"temp={last_temp:.4f} lr={last_lr:.4f} prog={last_progress:.3f}"
            )
        else:
            print(
                f"Epoch {epoch:02d} | "
                f"Loss: {avg_loss:.4f} | "
                f"Energy: {avg_energy:.3e} | "
                f"Train acc: {train_acc:.3f} | Test acc: {test_acc:.3f} | "
                f"Train pos-rate: {train_posrate:.3f}"
            )

    return model, loss_history, energy_history, posrate_history

if __name__ == "__main__":
    # Global device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("Global device:", device)

    print("\n=== Training with 2D plasticity field (annealed per batch, deeper net) ===")
    model_plastic, losses_plastic, energy_plastic, posrate_plastic = run_training(
        use_plasticity=True,
        epochs=40,
        batch_size=64,
        device=device,
        dt=0.15,
        kappa=0.1,
        gamma=1.0,
        tau_stable=0.01,
        temp_start=0.003,
        temp_end=0.0001,
        lr_start=0.5,
        lr_end=0.05,
        anneal_power=1.0,   # try 0.5 (fast cooling) or 2.0 (slow then fast)
    )

    print("\n=== Training baseline (fixed learning rate Adam, deeper net) ===")
    model_baseline, losses_baseline, energy_baseline, posrate_baseline = run_training(
        use_plasticity=False,
        epochs=40,
        batch_size=64,
        device=device,
        # below args are ignored in baseline dynamics, only used for schedule math
        dt=0.15,
        kappa=0.1,
        gamma=1.0,
        tau_stable=0.01,
        temp_start=0.0003,
        temp_end=0.0001,
        lr_start=0.5,
        lr_end=0.05,
        anneal_power=1.0,
    )

    # -------- Plot loss, energy, pos-rate over epochs --------
    epochs_arr = range(1, len(losses_plastic) + 1)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.plot(epochs_arr, losses_plastic, label="Plastic")
    plt.plot(epochs_arr, losses_baseline, label="Adam baseline")
    plt.xlabel("Epoch")
    plt.ylabel("Train loss")
    plt.title("Loss vs epochs")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.plot(epochs_arr, energy_plastic, label="Plastic energy")
    plt.plot(epochs_arr, energy_baseline, label="Adam energy")
    plt.xlabel("Epoch")
    plt.ylabel(r"$\Sigma \Delta W^2$ per epoch")
    plt.title("Update energy vs epochs")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 3)
    plt.plot(epochs_arr, posrate_plastic, label="Plastic pos-rate")
    plt.plot(epochs_arr, posrate_baseline, label="Adam pos-rate")
    plt.xlabel("Epoch")
    plt.ylabel("Train predicted pos-rate")
    plt.title("Fraction predicted class 1")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()