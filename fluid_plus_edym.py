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
# 2. Deeper MLP: 4 hidden layers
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
# 3. Electrodynamic plasticity
# ----------------------------
# Fields live on the same (L, H) grid as rho.

def compute_potential_and_field(charge, smooth_kernel=None):
    """
    charge: (L, H) tensor
    returns: potential phi (L, H), Ex (L, H), Ey (L, H)
    """
    L, H = charge.shape
    device = charge.device

    # simple smoothing as a proxy for solving Poisson equation
    # phi ~ blurred charge
    x = charge.unsqueeze(0).unsqueeze(0)  # (1,1,L,H)

    if smooth_kernel is None:
        # 3x3 average kernel
        k = torch.ones(1, 1, 3, 3, device=device) / 9.0
    else:
        k = smooth_kernel.to(device)

    phi = F.conv2d(x, k, padding=1).squeeze(0).squeeze(0)  # (L,H)

    # Electric field: E = -grad(phi)
    Ex = torch.zeros_like(phi)  # vertical (layer) direction
    Ey = torch.zeros_like(phi)  # horizontal (neuron index)

    # vertical derivative
    Ex[1:-1, :] = -(phi[2:, :] - phi[:-2, :]) * 0.5
    Ex[0, :]    = -(phi[1, :] - phi[0, :])
    Ex[-1, :]   = -(phi[-1, :] - phi[-2, :])

    # horizontal derivative
    Ey[:, 1:-1] = -(phi[:, 2:] - phi[:, :-2]) * 0.5
    Ey[:, 0]    = -(phi[:, 1] - phi[:, 0])
    Ey[:, -1]   = -(phi[:, -1] - phi[:, -2])

    return phi, Ex, Ey

def update_rho_electro(
    rho,
    grad_act,
    mod_scalar,
    dt=0.15,
    kappa=0.1,
    gamma=1.0,
    tau_stable=0.01,
    beta_E=0.5,
    conserve_mass=True,
):
    """
    Electrodynamic continuity update:
    - charge derived from gradients
    - potential & E-field
    - flux of rho guided by gradients + field + stability term

    rho:      (L, H) plasticity density
    grad_act: (L, H) gradient magnitude per neuron
    mod_scalar: scalar neuromod signal (e.g. loss)
    """
    L, H = rho.shape
    device = rho.device
    Jx = torch.zeros(L + 1, H, device=device)   # vertical flux
    Jy = torch.zeros(L, H + 1, device=device)   # horizontal flux

    # total plasticity before update (for conservation)
    if conserve_mass:
        total_old = rho.sum()

    # ---- define charge from gradient activity ----
    # center gradients -> positive = above-average, negative = below-average
    g_centered = grad_act - grad_act.mean()
    charge = g_centered  # could scale by mod_scalar if you want global modulation

    # compute potential and E-field
    phi, Ex, Ey = compute_potential_and_field(charge)

    # Vertical flux (between layers)
    for l in range(L - 1):
        # gradient term like before
        dgrad = grad_act[l + 1] - grad_act[l]        # (H,)
        stability = F.relu(tau_stable - grad_act[l]) # (H,)

        # electric contribution along layer axis
        E_vert = Ex[l]  # (H,)

        drive = dgrad + gamma * stability + beta_E * E_vert + 0.1 * mod_scalar

        Jx[l + 1] = kappa * rho[l] * F.relu(drive)

    # Horizontal flux (within layers)
    for l in range(L):
        for j in range(H - 1):
            dgrad = grad_act[l, j + 1] - grad_act[l, j]
            stability = F.relu(tau_stable - grad_act[l, j])
            E_horiz = Ey[l, j]  # scalar

            drive = dgrad + gamma * stability + beta_E * E_horiz + 0.1 * mod_scalar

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

    # Mass conservation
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
    beta_E=0.5,
    lr_start=0.05,
    lr_end=0.005,
    decay_rate=5.0,   # NEW: exponential decay rate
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

    model = PlasticMLP(input_dim=2, hidden_dim=16, num_hidden=4, output_dim=1).to(device)

    # Class imbalance: upweight positive (inside circle)
    pos_weight = torch.tensor([3.0], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Baseline optimizer (Adam) for non-plastic mode
    if not use_plasticity:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    # 2D plasticity field: (num_hidden_layers, hidden_dim)
    rho = torch.ones(model.num_hidden, model.hidden_dim, device=device) * 1.0

    n_batches = math.ceil(len(X_train) / batch_size)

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

        last_lr = lr_start
        last_t = 0.0
        last_decay = 1.0

        for b in range(n_batches):
            start = b * batch_size
            end = min((b + 1) * batch_size, len(X_train))
            xb = X_train[start:end]
            yb = y_train[start:end]

            # progress based on samples seen
            batch_size_eff = xb.shape[0]
            samples_seen += batch_size_eff

            # normalized time in [0, 1]
            raw_t = min(samples_seen / total_samples_target, 1.0)

            # exponential decay factor: exp(-decay_rate * t)
            decay = math.exp(-decay_rate * raw_t)

            # exponential LR schedule:
            # lr(t) = lr_end + (lr_start - lr_end) * exp(-k t)
            lr_step = lr_end + (lr_start - lr_end) * decay

            # exponential decay of E-field strength
            beta_E_step = beta_E * decay

            last_lr = lr_step
            last_t = raw_t
            last_decay = decay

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

                # electrodynamic rho update using decayed beta_E
                rho = update_rho_electro(
                    rho,
                    grad_act,
                    mod_scalar=loss.detach(),
                    dt=dt,
                    kappa=kappa,
                    gamma=gamma,
                    tau_stable=tau_stable,
                    beta_E=beta_E_step,
                    conserve_mass=True,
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

                    # output layer LR tracks hidden LR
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
                f"lr={last_lr:.6f} t={last_t:.3f} decay={last_decay:.3f}"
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

    print("\n=== Training with electrodynamic plasticity field (deeper net) ===")
    model_plastic, losses_plastic, energy_plastic, posrate_plastic = run_training(
        use_plasticity=True,
        epochs=40,
        batch_size=64,
        device=device,
        dt=0.10,
        kappa=0.05,
        gamma=0.5,
        tau_stable=0.005,
        beta_E=0.3,
        lr_start=0.9,
        lr_end=0.0005,
        decay_rate=9.0,   # try 2.0, 5.0, 8.0 etc.
    )

    print("\n=== Training baseline (Adam, deeper net) ===")
    model_baseline, losses_baseline, energy_baseline, posrate_baseline = run_training(
        use_plasticity=False,
        epochs=40,
        batch_size=64,
        device=device,
        dt=0.15,
        kappa=0.1,
        gamma=1.0,
        tau_stable=0.01,
        beta_E=0.5,
        lr_start=0.05,
        lr_end=0.005,
        decay_rate=5.0,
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