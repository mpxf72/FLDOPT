import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ============================================================
# 1. Four 2D tasks for continual learning
#    A: circle vs non-circle
#    B: interleaving spirals
#    C: two moons
#    D: checkerboard / XOR
# ============================================================

def make_circle_data(n_samples=3000, radius=1.0, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.0, 2.0, size=(n_samples, 2))
    r = np.sqrt((X[:, 0] ** 2) + (X[:, 1] ** 2))
    y = (r < radius).astype(np.float32)  # inside circle = 1, outside = 0
    return X.astype(np.float32), y.reshape(-1, 1)

def make_spiral_data(n_samples_per_class=1500, noise=0.2, seed=1):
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

    idx = rng.permutation(len(X))
    X = X[idx]
    y = y[idx]
    return X, y

def make_moons_data(n_samples=3000, noise=0.2, seed=2):
    """Two moons (half circles)."""
    rng = np.random.default_rng(seed)
    n = n_samples // 2

    # Upper moon
    theta = np.linspace(0, np.pi, n)
    x0 = np.cos(theta)
    y0 = np.sin(theta)
    X0 = np.stack([x0, y0], axis=1)

    # Lower moon shifted right
    x1 = 1 - np.cos(theta)
    y1 = -np.sin(theta) - 0.5
    X1 = np.stack([x1, y1], axis=1)

    X = np.concatenate([X0, X1], axis=0)
    X = X + noise * rng.standard_normal(X.shape)
    y = np.concatenate([np.zeros((n, 1)), np.ones((n, 1))], axis=0).astype(np.float32)

    idx = rng.permutation(len(X))
    X = X[idx].astype(np.float32)
    y = y[idx]
    return X, y

def make_checkerboard_data(n_samples=3000, noise=0.2, seed=3):
    """
    Checkerboard / XOR: sample in [-2,2]^2, class = XOR(x>0, y>0).
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.0, 2.0, size=(n_samples, 2))
    X = X + noise * rng.standard_normal(X.shape)

    # quadrants: XOR pattern
    x_pos = X[:, 0] > 0
    y_pos = X[:, 1] > 0
    y = np.logical_xor(x_pos, y_pos).astype(np.float32).reshape(-1, 1)

    return X.astype(np.float32), y

# ============================================================
# 2. Small MLP
# ============================================================

class PlasticMLP(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=16, num_hidden=3, output_dim=1):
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
# 3. Electrodynamic plasticity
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

    Ex = torch.zeros_like(phi)
    Ey = torch.zeros_like(phi)

    # vertical derivative (layers)
    Ex[1:-1, :] = -(phi[2:, :] - phi[:-2, :]) * 0.5
    Ex[0, :]    = -(phi[1, :] - phi[0, :])
    Ex[-1, :]   = -(phi[-1, :] - phi[-2, :])

    # horizontal derivative (neurons)
    Ey[:, 1:-1] = -(phi[:, 2:] - phi[:, :-2]) * 0.5
    Ey[:, 0]    = -(phi[:, 1] - phi[:, 0])
    Ey[:, -1]   = -(phi[:, -1] - phi[:, -2])

    return phi, Ex, Ey

def update_rho_electro(
    rho,
    grad_act,
    mod_scalar,
    dt=0.10,
    kappa=0.08,
    gamma=0.5,
    tau_stable=0.01,
    beta_E=0.4,
    conserve_mass=True,
):
    """
    Electrodynamic continuity update for plasticity field rho.
    """
    L, H = rho.shape
    device = rho.device
    Jx = torch.zeros(L + 1, H, device=device)   # vertical flux
    Jy = torch.zeros(L, H + 1, device=device)   # horizontal flux

    if conserve_mass:
        total_old = rho.sum()

    # centered gradient energy = "charge"
    g_centered = grad_act - grad_act.mean()
    charge = g_centered

    phi, Ex, Ey = compute_potential_and_field(charge)

    # Vertical flux
    for l in range(L - 1):
        dgrad = grad_act[l + 1] - grad_act[l]
        stability = F.relu(tau_stable - grad_act[l])
        E_vert = Ex[l]

        drive = dgrad + gamma * stability + beta_E * E_vert + 0.1 * mod_scalar
        Jx[l + 1] = kappa * rho[l] * F.relu(drive)

    # Horizontal flux
    for l in range(L):
        for j in range(H - 1):
            dgrad = grad_act[l, j + 1] - grad_act[l, j]
            stability = F.relu(tau_stable - grad_act[l, j])
            E_horiz = Ey[l, j]

            drive = dgrad + gamma * stability + beta_E * E_horiz + 0.1 * mod_scalar
            Jy[l, j + 1] = kappa * rho[l, j] * F.relu(drive)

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

def rho_to_lr(rho, base_lr=0.04):
    return base_lr * rho

# ============================================================
# 4. Utilities
# ============================================================

def accuracy_on_numpy(model, X_np, y_np, device):
    model.eval()
    with torch.no_grad():
        X = torch.from_numpy(X_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        logits = model(X)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        acc = (preds == y).float().mean().item()
    model.train()
    return acc

def train_task_plastic(
    model,
    rho,
    X_train_np,
    y_train_np,
    X_test_np,
    y_test_np,
    device,
    epochs=30,
    batch_size=64,
    base_lr=0.04,
    dt=0.10,
    kappa=0.08,
    gamma=0.5,
    tau_stable=0.01,
    beta_E=0.4,
):
    X_train = torch.from_numpy(X_train_np).to(device)
    y_train = torch.from_numpy(y_train_np).to(device)

    dataset_size = len(X_train)
    n_batches = math.ceil(dataset_size / batch_size)

    pos_weight = torch.tensor([1.0], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    loss_hist = []
    energy_hist = []
    test_hist = []

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(dataset_size, device=device)
        X_train = X_train[perm]
        y_train = y_train[perm]

        epoch_loss = 0.0
        epoch_energy = 0.0

        for b in range(n_batches):
            start = b * batch_size
            end = min((b + 1) * batch_size, dataset_size)
            xb = X_train[start:end]
            yb = y_train[start:end]

            logits = model(xb)
            loss = criterion(logits, yb)

            for p in model.parameters():
                if p.grad is not None:
                    p.grad.zero_()
            loss.backward()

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
                beta_E=beta_E,
                conserve_mass=True,
            )

            eta = rho_to_lr(rho, base_lr=base_lr)

            batch_energy = 0.0
            with torch.no_grad():
                for l, layer in enumerate(model.hidden_layers):
                    gW = layer.weight.grad
                    gb = layer.bias.grad
                    lr_neuron = eta[l].unsqueeze(1)

                    updW = lr_neuron * gW
                    updb = eta[l] * gb

                    batch_energy += (updW ** 2).sum().item()
                    batch_energy += (updb ** 2).sum().item()

                    layer.weight -= updW
                    layer.bias   -= updb

                out_lr = base_lr * 0.4
                gW_out = model.out_layer.weight.grad
                gb_out = model.out_layer.bias.grad
                updW_out = out_lr * gW_out
                updb_out = out_lr * gb_out

                batch_energy += (updW_out ** 2).sum().item()
                batch_energy += (updb_out ** 2).sum().item()

                model.out_layer.weight -= updW_out
                model.out_layer.bias   -= updb_out

            epoch_energy += batch_energy
            epoch_loss += loss.item()

        avg_loss = epoch_loss / n_batches
        avg_energy = epoch_energy / n_batches
        loss_hist.append(avg_loss)
        energy_hist.append(avg_energy)

        test_acc = accuracy_on_numpy(model, X_test_np, y_test_np, device)
        test_hist.append(test_acc)

        print(f"[PLASTIC] Epoch {epoch:02d} | Loss {avg_loss:.4f} | Energy {avg_energy:.3e} | Test acc {test_acc:.3f}")

    return model, rho, loss_hist, energy_hist, test_hist

def train_task_adam(
    model,
    optimizer,
    X_train_np,
    y_train_np,
    X_test_np,
    y_test_np,
    device,
    epochs=30,
    batch_size=64,
):
    X_train = torch.from_numpy(X_train_np).to(device)
    y_train = torch.from_numpy(y_train_np).to(device)

    dataset_size = len(X_train)
    n_batches = math.ceil(dataset_size / batch_size)

    pos_weight = torch.tensor([1.0], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    loss_hist = []
    energy_hist = []
    test_hist = []

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(dataset_size, device=device)
        X_train = X_train[perm]
        y_train = y_train[perm]

        epoch_loss = 0.0
        epoch_energy = 0.0

        for b in range(n_batches):
            start = b * batch_size
            end = min((b + 1) * batch_size, dataset_size)
            xb = X_train[start:end]
            yb = y_train[start:end]

            logits = model(xb)
            loss = criterion(logits, yb)

            optimizer.zero_grad()
            loss.backward()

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
        loss_hist.append(avg_loss)
        energy_hist.append(avg_energy)

        test_acc = accuracy_on_numpy(model, X_test_np, y_test_np, device)
        test_hist.append(test_acc)

        print(f"[ADAM]    Epoch {epoch:02d} | Loss {avg_loss:.4f} | Energy {avg_energy:.3e} | Test acc {test_acc:.3f}")

    return model, loss_hist, energy_hist, test_hist

def eval_all_tasks(model, tasks, device):
    """tasks: list of dicts with 'name','X_test','y_test'."""
    accs = {}
    for t in tasks:
        accs[t["name"]] = accuracy_on_numpy(model, t["X_test"], t["y_test"], device)
    return accs

# ============================================================
# 5. Continual benchmark: Tasks A → B → C → D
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

    # ----- Build 4 tasks -----
    XA, yA = make_circle_data()
    XB, yB = make_spiral_data()
    XC, yC = make_moons_data()
    XD, yD = make_checkerboard_data()

    def split_task(X, y, train_ratio=0.7):
        n = len(X)
        s = int(train_ratio * n)
        return X[:s], y[:s], X[s:], y[s:]

    XA_tr, yA_tr, XA_te, yA_te = split_task(XA, yA)
    XB_tr, yB_tr, XB_te, yB_te = split_task(XB, yB)
    XC_tr, yC_tr, XC_te, yC_te = split_task(XC, yC)
    XD_tr, yD_tr, XD_te, yD_te = split_task(XD, yD)

    tasks = [
        {"name": "TaskA_circle",      "X_train": XA_tr, "y_train": yA_tr, "X_test": XA_te, "y_test": yA_te},
        {"name": "TaskB_spiral",      "X_train": XB_tr, "y_train": yB_tr, "X_test": XB_te, "y_test": yB_te},
        {"name": "TaskC_moons",       "X_train": XC_tr, "y_train": yC_tr, "X_test": XC_te, "y_test": yC_te},
        {"name": "TaskD_checkerboard","X_train": XD_tr, "y_train": yD_tr, "X_test": XD_te, "y_test": yD_te},
    ]

    # ---------------- Plastic optimizer ----------------
    print("\n=== Continual learning with electrodynamic plasticity (A→B→C→D) ===")
    model_pl = PlasticMLP().to(device)
    rho_pl = torch.ones(model_pl.num_hidden, model_pl.hidden_dim, device=device)

    plastic_stage_accs = []  # list of dicts: accuracy on all tasks after each stage
    total_energy_pl = 0.0

    for idx, t in enumerate(tasks):
        print(f"\n--- Training plastic on {t['name']} ---")
        model_pl, rho_pl, loss_pl, energy_pl, test_pl = train_task_plastic(
            model_pl,
            rho_pl,
            t["X_train"],
            t["y_train"],
            t["X_test"],
            t["y_test"],
            device,
            epochs=30,
            batch_size=64,
            base_lr=0.04,
            dt=0.10,
            kappa=0.08,
            gamma=0.5,
            tau_stable=0.01,
            beta_E=0.4,
        )
        total_energy_pl += sum(energy_pl)
        accs_now = eval_all_tasks(model_pl, tasks, device)
        plastic_stage_accs.append(accs_now)
        print("Plastic accuracies after this task:")
        for name, acc in accs_now.items():
            print(f"  {name}: {acc:.3f}")

    # ---------------- Adam optimizer ----------------
    print("\n=== Continual learning with Adam (A→B→C→D) ===")
    model_ad = PlasticMLP().to(device)
    optimizer_ad = torch.optim.Adam(model_ad.parameters(), lr=1e-3)

    adam_stage_accs = []
    total_energy_ad = 0.0

    for idx, t in enumerate(tasks):
        print(f"\n--- Training Adam on {t['name']} ---")
        model_ad, loss_ad, energy_ad, test_ad = train_task_adam(
            model_ad,
            optimizer_ad,
            t["X_train"],
            t["y_train"],
            t["X_test"],
            t["y_test"],
            device,
            epochs=30,
            batch_size=64,
        )
        total_energy_ad += sum(energy_ad)
        accs_now = eval_all_tasks(model_ad, tasks, device)
        adam_stage_accs.append(accs_now)
        print("Adam accuracies after this task:")
        for name, acc in accs_now.items():
            print(f"  {name}: {acc:.3f}")

    # ---------------- Summary ----------------
    print("\n=== Final continual-learning summary (after Task D) ===")
    print("Plastic accuracies:")
    for name, acc in plastic_stage_accs[-1].items():
        print(f"  {name}: {acc:.3f}")
    print(f"Total plastic update energy: {total_energy_pl:.3e}")

    print("\nAdam accuracies:")
    for name, acc in adam_stage_accs[-1].items():
        print(f"  {name}: {acc:.3f}")
    print(f"Total Adam update energy: {total_energy_ad:.3e}")

    # Quick forgetting visualization for Task A across stages
    stages = np.arange(1, len(tasks) + 1)
    taskA_pl = [st["TaskA_circle"] for st in plastic_stage_accs]
    taskA_ad = [st["TaskA_circle"] for st in adam_stage_accs]

    plt.figure(figsize=(6,4))
    plt.plot(stages, taskA_pl, "-o", label="Plastic Task A acc")
    plt.plot(stages, taskA_ad, "-o", label="Adam Task A acc")
    plt.xticks(stages, [f"After {t['name'][-1]}" for t in tasks])
    plt.xlabel("Stage")
    plt.ylabel("Accuracy on Task A")
    plt.title("Catastrophic forgetting across 4 tasks")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()