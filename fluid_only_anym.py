import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib import animation

# ============================================================
# 1. 2D moving circle data
# ============================================================

def make_moving_circle_data(
    n_samples=512,
    center=(0.0, 0.0),
    radius=0.6,
    noise=0.05,
    seed=0,
):
    """
    2D task: classify points in [-1,1]^2 as inside / outside
    a circle with moving center.

    y = 1 if ||x - center|| < radius
    y = 0 otherwise
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, 2))  # (N,2)
    X_noisy = X + noise * rng.standard_normal(X.shape)

    cx, cy = center
    dx = X_noisy[:, 0] - cx
    dy = X_noisy[:, 1] - cy
    dist = np.sqrt(dx * dx + dy * dy)

    y = (dist < radius).astype(np.float32).reshape(-1, 1)
    return X_noisy.astype(np.float32), y


def circle_schedule(step, total_steps, path_radius=0.5, circle_radius=0.6):
    """
    Smoothly moving circle center on a circular path.

    center(t) = path_radius * (cos(2π t / T), sin(2π t / T))
    radius(t) = circle_radius (fixed)
    """
    angle = 2.0 * math.pi * step / total_steps
    cx = path_radius * math.cos(angle)
    cy = path_radius * math.sin(angle)
    return (cx, cy, circle_radius)

# ============================================================
# 2. Tiny MLP for 2D input
# ============================================================

class PlasticMLP(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=8, num_hidden=3, output_dim=1):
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
# 3. Grid mapping helpers (neurons <-> fluid grid)
# ============================================================

def build_grid_mapping(num_hidden, hidden_dim, grid_L, grid_H, device):
    """
    Map neuron indices (layer l, neuron j) to nearest plasticity grid cell (g_l, g_h).
    We treat layers and neurons as lying in [0,1] and map to [0, grid_L-1], [0, grid_H-1].
    """
    layer_to_grid = []
    neuron_to_grid = []

    if num_hidden == 1:
        for l in range(num_hidden):
            layer_to_grid.append(0)
    else:
        for l in range(num_hidden):
            g_l = int(round(l * (grid_L - 1) / (num_hidden - 1)))
            layer_to_grid.append(g_l)

    if hidden_dim == 1:
        for j in range(hidden_dim):
            neuron_to_grid.append(0)
    else:
        for j in range(hidden_dim):
            g_h = int(round(j * (grid_H - 1) / (hidden_dim - 1)))
            neuron_to_grid.append(g_h)

    layer_to_grid = torch.tensor(layer_to_grid, dtype=torch.long, device=device)
    neuron_to_grid = torch.tensor(neuron_to_grid, dtype=torch.long, device=device)
    return layer_to_grid, neuron_to_grid


def aggregate_grad_to_grid(grad_neuron, layer_to_grid, neuron_to_grid, grid_L, grid_H):
    """
    grad_neuron: (L, H) gradient magnitude per neuron
    Returns grad_grid: (grid_L, grid_H) averaged over neurons mapping to each cell.
    """
    device = grad_neuron.device
    grad_grid = torch.zeros(grid_L, grid_H, device=device)
    count_grid = torch.zeros(grid_L, grid_H, device=device)

    L, H = grad_neuron.shape
    for l in range(L):
        gl = layer_to_grid[l].item()
        for j in range(H):
            gh = neuron_to_grid[j].item()
            grad_grid[gl, gh] += grad_neuron[l, j]
            count_grid[gl, gh] += 1.0

    mask = count_grid > 0
    grad_grid[mask] = grad_grid[mask] / count_grid[mask]
    return grad_grid


def sample_rho_to_neurons(rho_grid, layer_to_grid, neuron_to_grid, L, H):
    """
    rho_grid: (grid_L, grid_H)
    Returns rho_neuron: (L, H) each neuron taking value at nearest grid cell.
    """
    device = rho_grid.device
    rho_neuron = torch.zeros(L, H, device=device)
    for l in range(L):
        gl = layer_to_grid[l].item()
        for j in range(H):
            gh = neuron_to_grid[j].item()
            rho_neuron[l, j] = rho_grid[gl, gh]
    return rho_neuron

# ============================================================
# 4. Flux-only plasticity on 2D grid: J = rho * v
# ============================================================

def update_rho_flux_grid(
    rho_grid,
    grad_grid,
    mod_scalar,
    dt=0.10,
    kappa=0.10,
    gamma=0.5,
    tau_stable=0.01,
    conserve_mass=True,
):
    """
    Continuity equation on a 2D grid with explicit flux = rho * v.

    - rho lives on grid cells: (L_grid, H_grid)
    - v is defined on faces between cells, derived from gradient
      differences, stability, and a global modulatory term (loss).

    We discretize:
        ∂t rho + div( J ) = 0
    with J = rho * v

    Vertical flux Jx is stored on layer faces (L+1, H)
    Horizontal flux Jy is stored on neuron faces (L, H+1)
    """
    Lg, Hg = rho_grid.shape
    device = rho_grid.device

    # flux on faces
    Jx = torch.zeros(Lg + 1, Hg, device=device)   # vertical faces
    Jy = torch.zeros(Lg, Hg + 1, device=device)   # horizontal faces

    if conserve_mass:
        total_old = rho_grid.sum()

    # -----------------------------
    # Vertical flux: faces between layer l and l+1
    # -----------------------------
    for l in range(Lg - 1):
        dgrad = grad_grid[l + 1] - grad_grid[l]        # (Hg,)
        stability = F.relu(tau_stable - grad_grid[l])  # (Hg,)

        # scalar "drive" for vertical motion
        drive = dgrad + gamma * stability + 0.1 * mod_scalar

        # velocity on the face: v_face >= 0
        v_face = kappa * F.relu(drive)                 # (Hg,)

        # flux on face: Jx[l+1] = rho[l] * v_face (pure advection form)
        Jx[l + 1] = rho_grid[l] * v_face

    # -----------------------------
    # Horizontal flux: faces between neuron j and j+1
    # -----------------------------
    for l in range(Lg):
        for j in range(Hg - 1):
            dgrad = grad_grid[l, j + 1] - grad_grid[l, j]
            stability = F.relu(tau_stable - grad_grid[l, j])

            drive = dgrad + gamma * stability + 0.1 * mod_scalar
            v_face = kappa * F.relu(drive)

            # flux on horizontal face: Jy[l, j+1] = rho[l, j] * v_face
            Jy[l, j + 1] = rho_grid[l, j] * v_face

    # -----------------------------
    # Continuity update: rho_new = rho - dt * div(J)
    # -----------------------------
    rho_new = rho_grid.clone()
    for l in range(Lg):
        for j in range(Hg):
            rho_new[l, j] = rho_grid[l, j] - dt * (
                Jx[l + 1, j] - Jx[l, j] +
                Jy[l, j + 1] - Jy[l, j]
            )

    rho_new = torch.clamp(rho_new, min=0.0)

    # Mass conservation: renormalize total plasticity
    if conserve_mass:
        total_new = rho_new.sum()
        if total_new > 0:
            rho_new = rho_new * (total_old / total_new)

    return rho_new


def rho_to_lr(rho_neuron, base_lr=0.08):
    """
    Map per-neuron plasticity density to per-neuron learning rate.
    rho_neuron: (L, H)
    """
    return base_lr * rho_neuron

# ============================================================
# 5. One-step trainers + accuracy helper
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
    rho_grid,
    layer_to_grid,
    neuron_to_grid,
    X_np,
    y_np,
    device,
    base_lr=0.08,
    dt=0.10,
    kappa=0.10,
    gamma=0.5,
    tau_stable=0.01,
    batch_size=64,
):
    """
    One training step for the plastic optimizer:
    - compute gradients per neuron (L, H)
    - aggregate to grid (L_grid, H_grid)
    - update rho_grid via flux-based PDE (J = rho * v)
    - sample rho back per neuron for learning rates
    """
    X = torch.from_numpy(X_np).to(device)
    y = torch.from_numpy(y_np).to(device)

    dataset_size = len(X)
    n_batches = math.ceil(dataset_size / batch_size)

    criterion = nn.BCEWithLogitsLoss()

    step_energy = 0.0
    total_loss = 0.0

    L = model.num_hidden
    H = model.hidden_dim
    grid_L, grid_H = rho_grid.shape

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

        # gradient magnitude per neuron
        grad_neuron = torch.zeros(L, H, device=device)
        for l, layer in enumerate(model.hidden_layers):
            gW = layer.weight.grad
            grad_neuron[l] = gW.norm(dim=1)

        # aggregate to grid
        grad_grid = aggregate_grad_to_grid(
            grad_neuron, layer_to_grid, neuron_to_grid, grid_L, grid_H
        )

        # flux-only update on grid (J = rho * v)
        rho_grid = update_rho_flux_grid(
            rho_grid,
            grad_grid,
            mod_scalar=loss.detach(),
            dt=dt,
            kappa=kappa,
            gamma=gamma,
            tau_stable=tau_stable,
            conserve_mass=True,
        )

        # sample rho back to neurons
        rho_neuron = sample_rho_to_neurons(
            rho_grid, layer_to_grid, neuron_to_grid, L, H
        )

        # per-neuron learning rates
        eta = rho_to_lr(rho_neuron, base_lr=base_lr)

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

            # output layer with scalar LR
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
    return model, rho_grid, avg_loss, step_energy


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
# 6. Plasticity Field Visualization (heatmap + animation)
# ============================================================

def plot_rho_heatmap_flat(rho_history):
    """
    Shows rho grid flattened as (time x grid_cell_index).
    """
    rho_arr = np.array(rho_history)  # (T, grid_L, grid_H)
    T, grid_L, grid_H = rho_arr.shape
    num_cells = grid_L * grid_H
    rho_flat = rho_arr.reshape(T, num_cells)  # (T, num_cells)

    plt.figure(figsize=(10, 4))
    plt.imshow(rho_flat.T, aspect="auto", origin="lower", cmap="viridis")
    plt.colorbar(label="Plasticity density ρ")
    plt.xlabel("Time step")
    plt.ylabel("Grid cell index (flattened)")
    plt.title("Plasticity density evolution (ρ on 2D grid, flattened)")
    plt.tight_layout()
    plt.show()


def animate_rho_grid(rho_history, save_path="rho_fluid.gif", interval=120):
    """
    Make an actual animation of the 2D rho field over time.
    Saves as a GIF using PillowWriter.
    """
    rho_arr = np.array(rho_history)  # (T, grid_L, grid_H)
    T, grid_L, grid_H = rho_arr.shape

    vmin = rho_arr.min()
    vmax = rho_arr.max()

    fig, ax = plt.subplots(figsize=(4, 3))
    im = ax.imshow(rho_arr[0], origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im)
    cbar.set_label("Plasticity density ρ")
    ax.set_xlabel("Grid H (neurons)")
    ax.set_ylabel("Grid L (layers)")
    ax.set_title("ρ fluid over time (t=0)")

    def update(frame):
        im.set_data(rho_arr[frame])
        ax.set_title(f"ρ fluid over time (t={frame})")
        return [im]

    anim = animation.FuncAnimation(
        fig, update, frames=T, interval=interval, blit=True
    )

    # Save as GIF (requires Pillow installed)
    anim.save(save_path, writer="pillow", fps=max(1, 1000 // interval))
    plt.close(fig)
    print(f"Saved fluid animation to {save_path}")

# ============================================================
# 7. Moving-circle experiment (MAIN, 2D task + 2D fluid)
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

    # Hyperparams for model and plasticity grid
    HIDDEN_DIM = 8
    NUM_HIDDEN = 3    # multiple hidden layers

    GRID_L = 5        # fluid grid resolution in "layer" direction
    GRID_H = 16       # fluid grid resolution in "neuron" direction

    # Models
    model_pl = PlasticMLP(
        input_dim=2,
        hidden_dim=HIDDEN_DIM,
        num_hidden=NUM_HIDDEN,
        output_dim=1,
    ).to(device)

    model_ad = PlasticMLP(
        input_dim=2,
        hidden_dim=HIDDEN_DIM,
        num_hidden=NUM_HIDDEN,
        output_dim=1,
    ).to(device)

    optimizer_ad = torch.optim.Adam(model_ad.parameters(), lr=1e-3)

    # Plasticity grid and mapping (2D fluid grid)
    rho_pl = torch.ones(GRID_L, GRID_H, device=device) * 1.0
    layer_to_grid, neuron_to_grid = build_grid_mapping(
        NUM_HIDDEN, HIDDEN_DIM, GRID_L, GRID_H, device
    )

    # Experiment settings
    T = 60           # number of time steps
    n_train = 512
    n_test  = 512

    acc_plastic = []
    acc_adam    = []
    energy_plastic = []
    energy_adam    = []
    centers = []
    radii   = []
    rho_history = []

    for step in range(T):
        cx, cy, rad = circle_schedule(step, T, path_radius=0.5, circle_radius=0.6)
        centers.append((cx, cy))
        radii.append(rad)

        X_train, y_train = make_moving_circle_data(
            n_samples=n_train,
            center=(cx, cy),
            radius=rad,
            noise=0.05,
            seed=100 + step,
        )
        X_test,  y_test  = make_moving_circle_data(
            n_samples=n_test,
            center=(cx, cy),
            radius=rad,
            noise=0.05,
            seed=200 + step,
        )

        # --- Plastic step (on independent 2D grid, flux-only) ---
        model_pl, rho_pl, loss_pl, E_pl = train_one_step_plastic(
            model_pl,
            rho_pl,
            layer_to_grid,
            neuron_to_grid,
            X_train,
            y_train,
            device,
            base_lr=0.08,
            dt=0.10,
            kappa=0.10,
            gamma=0.5,
            tau_stable=0.01,
            batch_size=64,
        )

        rho_history.append(rho_pl.detach().cpu().numpy().copy())

        # --- Adam step ---
        model_ad, loss_ad, E_ad = train_one_step_adam(
            model_ad,
            optimizer_ad,
            X_train,
            y_train,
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
            f"center=({cx:+.2f},{cy:+.2f}), r={rad:.2f} | "
            f"Acc plastic={acc_pl:.3f}, Acc Adam={acc_ad:.3f}, "
            f"E_pl={E_pl:.2e}, E_ad={E_ad:.2e}"
        )

    # ========================================================
    # 8. Performance plots
    # ========================================================
    steps = np.arange(T)

    plt.figure(figsize=(12, 4))

    # Accuracy vs time
    plt.subplot(1, 3, 1)
    plt.plot(steps, acc_plastic, label="Plastic")
    plt.plot(steps, acc_adam, label="Adam")
    plt.xlabel("Time step")
    plt.ylabel("Accuracy (current circle)")
    plt.title("Moving 2D circle classification")
    plt.ylim(0.5, 1.0)
    plt.legend()
    plt.grid(True)

    # Energy vs time
    plt.subplot(1, 3, 2)
    plt.plot(steps, energy_plastic, label="Plastic energy")
    plt.plot(steps, energy_adam, label="Adam energy")
    plt.xlabel("Time step")
    plt.ylabel(r"Update energy $\Sigma \Delta W^2$ per step")
    plt.title("Update energy vs time")
    plt.legend()
    plt.grid(True)

    # Energy–accuracy tradeoff
    plt.subplot(1, 3, 3)
    plt.scatter(energy_plastic, acc_plastic, label="Plastic", alpha=0.7)
    plt.scatter(energy_adam, acc_adam, label="Adam", alpha=0.7)
    plt.xlabel("Update energy per step")
    plt.ylabel("Accuracy (current circle)")
    plt.title("Energy–accuracy tradeoff")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # ========================================================
    # 9. Plasticity grid visualizations (2D fluid)
    # ========================================================
    #plot_rho_heatmap_flat(rho_history)
    animate_rho_grid(rho_history, save_path="rho_fluid.gif", interval=120)