import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ============================================================
# 1. 1D threshold data with abrupt switching
# ============================================================

def make_threshold_data(n_samples=512, threshold=0.0, noise=0.05, seed=0):
    """
    1D task: classify x in [-1,1] using a moving threshold.
    y = 1 if x > threshold, else 0
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n_samples, 1))
    x_noisy = x + noise * rng.standard_normal(x.shape)
    y = (x_noisy[:, 0] > threshold).astype(np.float32).reshape(-1, 1)
    return x_noisy.astype(np.float32), y


def threshold_schedule(step, total_steps, low=-0.4, high=0.4, period=10):
    """
    Abrupt switching:
      for period steps use low threshold,
      then for period steps use high threshold, repeat.
    """
    block = (step // period) % 2
    return low if block == 0 else high


# ============================================================
# 2. Tiny MLP (1D input)
# ============================================================

class PlasticMLP(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=8, num_hidden=1, output_dim=1):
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
# 3. Electrodynamic plasticity (same style as before)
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
    if L > 1:
        Ex[1:-1, :] = -(phi[2:, :] - phi[:-2, :]) * 0.5
    Ex[0, :] = -(phi[min(1, L - 1), :] - phi[0, :])
    if L > 1:
        Ex[-1, :] = -(phi[-1, :] - phi[-2, :])

    # horizontal derivative (neurons)
    if H > 1:
        Ey[:, 1:-1] = -(phi[:, 2:] - phi[:, :-2]) * 0.5
    Ey[:, 0] = -(phi[:, min(1, H - 1)] - phi[:, 0])
    if H > 1:
        Ey[:, -1] = -(phi[:, -1] - phi[:, -2])

    return phi, Ex, Ey


def update_rho_electro(
    rho,
    grad_act,
    mod_scalar,
    dt=0.10,
    kappa=0.10,
    gamma=0.5,
    tau_stable=0.01,
    beta_E=0.4,
    conserve_mass=True,
):
    """
    Electrodynamic continuity update for plasticity field rho.
    rho:      (L, H)
    grad_act: (L, H) gradient magnitude per neuron
    """
    L, H = rho.shape
    device = rho.device
    Jx = torch.zeros(L + 1, H, device=device)
    Jy = torch.zeros(L, H + 1, device=device)

    if conserve_mass:
        total_old = rho.sum()

    g_centered = grad_act - grad_act.mean()
    charge = g_centered

    phi, Ex, Ey = compute_potential_and_field(charge)

    # Vertical flux (between layers)
    for l in range(L - 1):
        dgrad = grad_act[l + 1] - grad_act[l]
        stability = F.relu(tau_stable - grad_act[l])
        E_vert = Ex[l]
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


def rho_to_lr(rho, base_lr=0.08):
    return base_lr * rho


# ============================================================
# 4. One-step trainers + accuracy helper
# ============================================================

def accuracy_on_batch(model, X_np, y_np, device):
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


def train_one_step_plastic(
    model,
    rho,
    X_np,
    y_np,
    device,
    base_lr=0.08,
    dt=0.10,
    kappa=0.10,
    gamma=0.5,
    tau_stable=0.01,
    beta_E=0.4,
    batch_size=64,
):
    X = torch.from_numpy(X_np).to(device)
    y = torch.from_numpy(y_np).to(device)

    dataset_size = len(X)
    n_batches = math.ceil(dataset_size / batch_size)

    criterion = nn.BCEWithLogitsLoss()

    step_energy = 0.0
    total_loss = 0.0

    for b in range(n_batches):
        start = b * batch_size
        end = min((b + 1) * batch_size, dataset_size)
        xb = X[start:end]
        yb = y[start:end]

        logits = model(xb)
        loss = criterion(logits, yb)

        for p in model.parameters():
            if p.grad is not None:
                p.grad.zero_()
        loss.backward()

        # gradient magnitude per hidden neuron
        grad_act = torch.zeros_like(rho)
        for l, layer in enumerate(model.hidden_layers):
            gW = layer.weight.grad
            grad_act[l] = gW.norm(dim=1)

        # electrodynamic update of rho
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

        # per-neuron learning rates
        eta = rho_to_lr(rho, base_lr=base_lr)

        batch_energy = 0.0
        with torch.no_grad():
            # hidden layers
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

            # output layer: simple scalar LR
            out_lr = base_lr * 0.4
            gW_out = model.out_layer.weight.grad
            gb_out = model.out_layer.bias.grad
            updW_out = out_lr * gW_out
            updb_out = out_lr * gb_out

            batch_energy += (updW_out ** 2).sum().item()
            batch_energy += (updb_out ** 2).sum().item()

            model.out_layer.weight -= updW_out
            model.out_layer.bias   -= updb_out

        step_energy += batch_energy
        total_loss += loss.item()

    avg_loss = total_loss / n_batches
    return model, rho, avg_loss, step_energy


def train_one_step_adam(
    model,
    optimizer,
    X_np,
    y_np,
    device,
    batch_size=64,
):
    X = torch.from_numpy(X_np).to(device)
    y = torch.from_numpy(y_np).to(device)

    dataset_size = len(X)
    n_batches = math.ceil(dataset_size / batch_size)

    criterion = nn.BCEWithLogitsLoss()

    step_energy = 0.0
    total_loss = 0.0

    for b in range(n_batches):
        start = b * batch_size
        end = min((b + 1) * batch_size, dataset_size)
        xb = X[start:end]
        yb = y[start:end]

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

        step_energy += batch_energy
        total_loss += loss.item()

    avg_loss = total_loss / n_batches
    return model, avg_loss, step_energy


# ============================================================
# 5. Drifting threshold experiment
# ============================================================

# ============================================================
# 7. Plasticity Field Visualization
# ============================================================

def plot_rho_heatmap(rho_history):
    """
    Shows rho as a heatmap: time x neuron-index.
    rho_history: list of (L, H) arrays; here L=1 so we slice [:,0,:].
    """
    rho_arr = np.array(rho_history)[:, 0, :]  # shape (T, H)

    plt.figure(figsize=(10, 4))
    plt.imshow(rho_arr.T, aspect="auto", origin="lower", cmap="viridis")
    plt.colorbar(label="Plasticity density ρ")
    plt.xlabel("Time step")
    plt.ylabel("Neuron index")
    plt.title("Plasticity density evolution (ρ over time)")
    plt.tight_layout()
    plt.show()


def plot_rho_as_neuron_dots(rho_history, step_interval=5):
    """
    Shows neurons as dots with size proportional to rho.
    One scatter row every `step_interval` steps.
    """
    rho_arr = np.array(rho_history)[:, 0, :]  # (T, H)
    T, H = rho_arr.shape

    steps_to_show = list(range(0, T, step_interval))

    plt.figure(figsize=(12, 4))

    for i, t in enumerate(steps_to_show):
        plt.scatter(
            np.arange(H),
            np.ones(H) * i,
            s=300 * rho_arr[t],   # dot size ∝ rho
            alpha=0.7
        )

    plt.yticks(range(len(steps_to_show)), steps_to_show)
    plt.xlabel("Neuron index")
    plt.ylabel("Time step")
    plt.title("Neurons as dots (dot size = ρ)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ============================================================
# 8. Drifting threshold experiment (MAIN)
# ============================================================

if __name__ == "__main__":
    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("Device:", device)

    # Models
    model_pl = PlasticMLP().to(device)
    rho_pl = torch.ones(model_pl.num_hidden, model_pl.hidden_dim, device=device)

    model_ad = PlasticMLP().to(device)
    optimizer_ad = torch.optim.Adam(model_ad.parameters(), lr=1e-3)

    T = 60           # number of time steps
    n_train = 512
    n_test  = 512

    acc_plastic = []
    acc_adam    = []
    energy_plastic = []
    energy_adam    = []
    thresholds = []
    rho_history = []   # NEW: store rho at each step

    for step in range(T):
        theta = threshold_schedule(step, T, low=-0.4, high=0.4, period=10)
        thresholds.append(theta)

        X_train, y_train = make_threshold_data(
            n_samples=n_train, threshold=theta, noise=0.05, seed=100 + step
        )
        X_test,  y_test  = make_threshold_data(
            n_samples=n_test,  threshold=theta, noise=0.05, seed=200 + step
        )

        # --- Plastic step ---
        model_pl, rho_pl, loss_pl, E_pl = train_one_step_plastic(
            model_pl,
            rho_pl,
            X_train, y_train,
            device,
            base_lr=0.08,
            dt=0.10,
            kappa=0.10,
            gamma=0.5,
            tau_stable=0.01,
            beta_E=0.4,
            batch_size=64,
        )

        # store current rho snapshot
        rho_history.append(rho_pl.detach().cpu().numpy().copy())

        # --- Adam step ---
        model_ad, loss_ad, E_ad = train_one_step_adam(
            model_ad,
            optimizer_ad,
            X_train, y_train,
            device,
            batch_size=64,
        )

        acc_pl = accuracy_on_batch(model_pl, X_test, y_test, device)
        acc_ad = accuracy_on_batch(model_ad, X_test, y_test, device)

        acc_plastic.append(acc_pl)
        acc_adam.append(acc_ad)
        energy_plastic.append(E_pl)
        energy_adam.append(E_ad)

        print(
            f"Step {step+1:02d}/{T} "
            f"theta={theta:+.2f} | "
            f"Acc plastic={acc_pl:.3f}, Acc Adam={acc_ad:.3f}, "
            f"E_pl={E_pl:.2e}, E_ad={E_ad:.2e}"
        )

    # ========================================================
    # 9. Standard performance plots
    # ========================================================
    steps = np.arange(T)

    plt.figure(figsize=(12,4))

    # Accuracy vs time
    plt.subplot(1,3,1)
    plt.plot(steps, acc_plastic, label="Plastic")
    plt.plot(steps, acc_adam, label="Adam")
    plt.xlabel("Time step")
    plt.ylabel("Accuracy (current threshold)")
    plt.title("Drifting 1D threshold (abrupt switches)")
    plt.ylim(0.5, 1.0)
    plt.legend()
    plt.grid(True)

    # Energy vs time
    plt.subplot(1,3,2)
    plt.plot(steps, energy_plastic, label="Plastic energy")
    plt.plot(steps, energy_adam, label="Adam energy")
    plt.xlabel("Time step")
    plt.ylabel(r"Update energy $\Sigma \Delta W^2$ per step")
    plt.title("Update energy vs time")
    plt.legend()
    plt.grid(True)

    # Energy–accuracy tradeoff
    plt.subplot(1,3,3)
    plt.scatter(energy_plastic, acc_plastic, label="Plastic", alpha=0.7)
    plt.scatter(energy_adam, acc_adam, label="Adam", alpha=0.7)
    plt.xlabel("Update energy per step")
    plt.ylabel("Accuracy (current threshold)")
    plt.title("Energy–accuracy tradeoff")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # ========================================================
    # 10. NEW: Plasticity field visualizations
    # ========================================================
    plot_rho_heatmap(rho_history)
    plot_rho_as_neuron_dots(rho_history, step_interval=5)