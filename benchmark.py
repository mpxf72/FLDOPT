import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ============================================================
# 1. Complex dataset: interleaving spirals (binary classification)
# ============================================================

def make_spiral_data(n_samples_per_class=1000, noise=0.2, seed=0):
    """
    Two interleaving spirals in 2D, harder than circle vs non-circle.
    """
    rng = np.random.default_rng(seed)
    n = n_samples_per_class

    theta = np.linspace(0.0, 2.5 * np.pi, n)
    r = np.linspace(0.0, 1.0, n)

    # Class 0
    x0 = r * np.cos(theta)
    y0 = r * np.sin(theta)
    X0 = np.stack([x0, y0], axis=1) + noise * rng.standard_normal((n, 2))
    y0 = np.zeros((n, 1), dtype=np.float32)

    # Class 1 (rotated by pi)
    x1 = r * np.cos(theta + np.pi)
    y1 = r * np.sin(theta + np.pi)
    X1 = np.stack([x1, y1], axis=1) + noise * rng.standard_normal((n, 2))
    y1 = np.ones((n, 1), dtype=np.float32)

    X = np.concatenate([X0, X1], axis=0).astype(np.float32)
    y = np.concatenate([y0, y1], axis=0).astype(np.float32)

    # Shuffle
    idx = rng.permutation(len(X))
    X = X[idx]
    y = y[idx]
    return X, y

# ============================================================
# 2. Deeper MLP: 4 hidden layers
# ============================================================

class PlasticMLP(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=32, num_hidden=4, output_dim=1):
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

# ============================================================
# 3. Electrodynamic plasticity (same as your code)
# ============================================================

def compute_potential_and_field(charge, smooth_kernel=None):
    """
    charge: (L, H) tensor
    returns: potential phi (L, H), Ex (L, H), Ey (L, H)
    """
    L, H = charge.shape
    device = charge.device

    x = charge.unsqueeze(0).unsqueeze(0)  # (1,1,L,H)

    if smooth_kernel is None:
        k = torch.ones(1, 1, 3, 3, device=device) / 9.0
    else:
        k = smooth_kernel.to(device)

    phi = F.conv2d(x, k, padding=1).squeeze(0).squeeze(0)  # (L,H)

    # Electric field: E = -grad(phi)
    Ex = torch.zeros_like(phi)
    Ey = torch.zeros_like(phi)

    # vertical derivative (layers)
    Ex[1:-1, :] = -(phi[2:, :] - phi[:-2, :]) * 0.5
    Ex[0, :]    = -(phi[1, :] - phi[0, :])
    Ex[-1, :]   = -(phi[-1, :] - phi[-2, :])

    # horizontal derivative (neurons within layer)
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

    if conserve_mass:
        total_old = rho.sum()

    # center gradients -> define charge
    g_centered = grad_act - grad_act.mean()
    charge = g_centered

    phi, Ex, Ey = compute_potential_and_field(charge)

    # Vertical flux (between layers)
    for l in range(L - 1):
        dgrad = grad_act[l + 1] - grad_act[l]          # (H,)
        stability = F.relu(tau_stable - grad_act[l])   # (H,)
        E_vert = Ex[l]                                 # (H,)

        drive = dgrad + gamma * stability + beta_E * E_vert + 0.1 * mod_scalar
        Jx[l + 1] = kappa * rho[l] * F.relu(drive)

    # Horizontal flux (within layers)
    for l in range(L):
        for j in range(H - 1):
            dgrad = grad_act[l, j + 1] - grad_act[l, j]
            stability = F.relu(tau_stable - grad_act[l, j])
            E_horiz = Ey[l, j]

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

    if conserve_mass:
        total_new = rho_new.sum()
        if total_new > 0:
            rho_new = rho_new * (total_old / total_new)

    return rho_new

def rho_to_lr(rho, base_lr=0.05):
    return base_lr * rho

# ============================================================
# 4. Training utilities (same idea, but dataset passed in)
# ============================================================

def accuracy_and_posrate(model, X, y):
    model.eval()
    with torch.no_grad():
        logits = model(X)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        acc = (preds == y).float().mean().item()
        pos_rate = preds.mean().item()
    model.train()
    return acc, pos_rate

def run_training_on_data(
    X_train_np,
    y_train_np,
    X_test_np,
    y_test_np,
    use_plasticity=True,
    epochs=80,
    batch_size=128,
    device=None,
    dt=0.10,
    kappa=0.05,
    gamma=0.5,
    tau_stable=0.005,
    beta_E=0.3,
    lr_start=0.3,
    lr_end=0.001,
    decay_rate=5.0,
):
    # Device selection
    if device is None:
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

    print(f"Using device: {device} | plasticity: {use_plasticity}")

    X_train = torch.from_numpy(X_train_np).to(device)
    y_train = torch.from_numpy(y_train_np).to(device)
    X_test  = torch.from_numpy(X_test_np).to(device)
    y_test  = torch.from_numpy(y_test_np).to(device)

    model = PlasticMLP(input_dim=2, hidden_dim=32, num_hidden=4, output_dim=1).to(device)

    # Balanced classes -> pos_weight=1.0
    pos_weight = torch.tensor([1.0], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    if not use_plasticity:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # plasticity field
    rho = torch.ones(model.num_hidden, model.hidden_dim, device=device)

    n_batches = math.ceil(len(X_train) / batch_size)
    dataset_size = len(X_train)
    total_samples_target = epochs * dataset_size
    samples_seen = 0

    loss_history = []
    energy_history = []
    test_acc_history = []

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

            batch_size_eff = xb.shape[0]
            samples_seen += batch_size_eff

            raw_t = min(samples_seen / total_samples_target, 1.0)
            decay = math.exp(-decay_rate * raw_t)
            lr_step = lr_end + (lr_start - lr_end) * decay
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
                grad_act = torch.zeros_like(rho)
                for l, layer in enumerate(model.hidden_layers):
                    gW = layer.weight.grad
                    grad_act[l] = gW.norm(dim=1)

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

                eta = rho_to_lr(rho, base_lr=lr_step)

                batch_energy = 0.0
                with torch.no_grad():
                    # hidden layers
                    for l, layer in enumerate(model.hidden_layers):
                        gW = layer.weight.grad
                        gb = layer.bias.grad
                        lr_neuron = eta[l].unsqueeze(1)

                        update_W = lr_neuron * gW
                        update_b = eta[l] * gb

                        batch_energy += (update_W ** 2).sum().item()
                        batch_energy += (update_b ** 2).sum().item()

                        layer.weight -= update_W
                        layer.bias   -= update_b

                    # output layer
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

        # Evaluate on test set
        test_acc, _ = accuracy_and_posrate(model, X_test, y_test)
        test_acc_history.append(test_acc)

        if use_plasticity:
            print(
                f"[PLASTIC] Epoch {epoch:02d} | "
                f"Loss: {avg_loss:.4f} | Energy: {avg_energy:.3e} | "
                f"Test acc: {test_acc:.3f} | "
                f"lr={last_lr:.6f} t={last_t:.3f} decay={last_decay:.3f}"
            )
        else:
            print(
                f"[ADAM]    Epoch {epoch:02d} | "
                f"Loss: {avg_loss:.4f} | Energy: {avg_energy:.3e} | "
                f"Test acc: {test_acc:.3f}"
            )

    return model, loss_history, energy_history, test_acc_history

# ============================================================
# 5. Benchmark runner: Plastic vs Adam on spirals
# ============================================================

if __name__ == "__main__":
    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("Global device:", device)

    # Make complex spiral dataset
    X, y = make_spiral_data(n_samples_per_class=2000, noise=0.15, seed=0)
    # Train/test split
    split = int(0.7 * len(X))
    X_train_np, y_train_np = X[:split], y[:split]
    X_test_np,  y_test_np  = X[split:], y[split:]

    print("\n=== Training electrodynamic plasticity optimizer on spirals ===")
    model_plastic, losses_plastic, energy_plastic, testacc_plastic = run_training_on_data(
        X_train_np,
        y_train_np,
        X_test_np,
        y_test_np,
        use_plasticity=True,
        epochs=80,
        batch_size=128,
        device=device,
        dt=0.10,
        kappa=0.05,
        gamma=0.5,
        tau_stable=0.005,
        beta_E=0.3,
        lr_start=0.99,
        lr_end=0.001,
        decay_rate=15.0,
    )

    print("\n=== Training Adam baseline on spirals ===")
    model_adam, losses_adam, energy_adam, testacc_adam = run_training_on_data(
        X_train_np,
        y_train_np,
        X_test_np,
        y_test_np,
        use_plasticity=False,
        epochs=80,
        batch_size=128,
        device=device,
        # other args only matter for plastic mode, but we pass something
        dt=0.10,
        kappa=0.05,
        gamma=0.5,
        tau_stable=0.005,
        beta_E=0.3,
        lr_start=0.3,
        lr_end=0.001,
        decay_rate=5.0,
    )

    # -------- Summary metrics --------
    total_energy_plastic = sum(energy_plastic)
    total_energy_adam    = sum(energy_adam)

    best_test_plastic = max(testacc_plastic)
    best_test_adam    = max(testacc_adam)

    final_test_plastic = testacc_plastic[-1]
    final_test_adam    = testacc_adam[-1]

    print("\n=== Benchmark summary (spirals) ===")
    print(f"Plastic  | best test acc: {best_test_plastic:.3f} | final test acc: {final_test_plastic:.3f} | total energy: {total_energy_plastic:.3e}")
    print(f"Adam     | best test acc: {best_test_adam:.3f}    | final test acc: {final_test_adam:.3f}    | total energy: {total_energy_adam:.3e}")

    # -------- Plots --------
    epochs_arr = range(1, len(losses_plastic) + 1)

    plt.figure(figsize=(14, 4))

    # Loss
    plt.subplot(1, 3, 1)
    plt.plot(epochs_arr, losses_plastic, label="Plastic")
    plt.plot(epochs_arr, losses_adam, label="Adam")
    plt.xlabel("Epoch")
    plt.ylabel("Train loss")
    plt.title("Loss vs epochs (spirals)")
    plt.legend()
    plt.grid(True)

    # Energy
    plt.subplot(1, 3, 2)
    plt.plot(epochs_arr, energy_plastic, label="Plastic energy")
    plt.plot(epochs_arr, energy_adam, label="Adam energy")
    plt.xlabel("Epoch")
    plt.ylabel(r"$\Sigma \Delta W^2$ per epoch")
    plt.title("Update energy vs epochs")
    plt.legend()
    plt.grid(True)

    # Test accuracy
    plt.subplot(1, 3, 3)
    plt.plot(epochs_arr, testacc_plastic, label="Plastic test acc")
    plt.plot(epochs_arr, testacc_adam, label="Adam test acc")
    plt.xlabel("Epoch")
    plt.ylabel("Test accuracy")
    plt.title("Test accuracy vs epochs")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()