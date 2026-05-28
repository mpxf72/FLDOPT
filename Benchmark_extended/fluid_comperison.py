import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ============================================================
# 1. 1D moving threshold data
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


def threshold_schedule(step, total_steps, amp=0.6, cycles=1.0):
    """
    Smoothly moving threshold in [-amp, +amp].
    threshold(t) = amp * sin(2π * cycles * step / total_steps)
    cycles = how many full periods over the whole run.
    """
    angle = 2.0 * math.pi * cycles * step / total_steps
    thr = amp * math.sin(angle)
    return thr

# ============================================================
# 2. Tiny MLP for 1D input
# ============================================================

class PlasticMLP(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=8, num_hidden=3, output_dim=1):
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
    Map neuron indices (layer l, neuron j) to plasticity grid cell (g_l, g_h).

    If grid_L == num_hidden and grid_H == hidden_dim,
    we make a 1:1 mapping (each neuron has its own grid cell).
    Otherwise we map [0..num_hidden-1] -> [0..grid_L-1] and
    [0..hidden_dim-1] -> [0..grid_H-1] by linear scaling.
    """
    layer_to_grid = []
    neuron_to_grid = []

    # layers -> grid_L
    if grid_L == num_hidden:
        for l in range(num_hidden):
            layer_to_grid.append(l)
    elif num_hidden == 1:
        for _ in range(num_hidden):
            layer_to_grid.append(0)
    else:
        for l in range(num_hidden):
            g_l = int(round(l * (grid_L - 1) / (num_hidden - 1)))
            layer_to_grid.append(g_l)

    # neurons -> grid_H
    if grid_H == hidden_dim:
        for j in range(hidden_dim):
            neuron_to_grid.append(j)
    elif hidden_dim == 1:
        for _ in range(hidden_dim):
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
    Returns rho_neuron: (L, H) each neuron taking value at its grid cell.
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
# 4. Flux-only plasticity on 2D grid: J = rho * v (JIT version, vectorized)
# ============================================================

@torch.jit.script
def update_rho_flux_grid_jit(
    rho_grid: torch.Tensor,
    grad_grid: torch.Tensor,
    mod_scalar: torch.Tensor,  # scalar tensor (loss)
    dt: float,
    kappa: float,
    gamma: float,
    tau_stable: float,
    conserve_mass: bool,
) -> torch.Tensor:
    """
    JIT + vectorized continuity equation on a 2D grid with explicit flux = rho * v.
    rho_grid: (Lg, Hg)
    grad_grid: (Lg, Hg)
    mod_scalar: scalar tensor
    """
    Lg = rho_grid.size(0)
    Hg = rho_grid.size(1)
    device = rho_grid.device

    total_old = rho_grid.sum()

    # Vertical faces Jx: shape (Lg+1, Hg)
    Jx = torch.zeros((Lg + 1, Hg), device=device)
    if Lg > 1:
        dgrad_vert = grad_grid[1:, :] - grad_grid[:-1, :]          # (Lg-1, Hg)
        stability_vert = torch.relu(tau_stable - grad_grid[:-1, :])
        drive_vert = dgrad_vert + gamma * stability_vert + 0.1 * mod_scalar
        v_vert = kappa * torch.relu(drive_vert)
        Jx[1:Lg, :] = rho_grid[:-1, :] * v_vert

    # Horizontal faces Jy: shape (Lg, Hg+1)
    Jy = torch.zeros((Lg, Hg + 1), device=device)
    if Hg > 1:
        dgrad_h = grad_grid[:, 1:] - grad_grid[:, :-1]             # (Lg, Hg-1)
        stability_h = torch.relu(tau_stable - grad_grid[:, :-1])
        drive_h = dgrad_h + gamma * stability_h + 0.1 * mod_scalar
        v_h = kappa * torch.relu(drive_h)
        Jy[:, 1:Hg] = rho_grid[:, :-1] * v_h

    # Continuity update via divergence
    divJ = (Jx[1:, :] - Jx[:-1, :]) + (Jy[:, 1:] - Jy[:, :-1])     # (Lg, Hg)
    rho_new = rho_grid - dt * divJ
    rho_new = torch.clamp(rho_new, min=0.0)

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
    - if grid is 1:1 with neurons: use grad_grid = grad_neuron, rho_neuron = rho_grid
      else: aggregate to grid and sample back
    - update rho_grid via flux-based PDE (J = rho * v) [JIT]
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

    one_to_one = (grid_L == L) and (grid_H == H)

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

        grad_neuron = torch.zeros(L, H, device=device)
        for l, layer in enumerate(model.hidden_layers):
            gW = layer.weight.grad
            grad_neuron[l] = gW.norm(dim=1)

        if one_to_one:
            grad_grid = grad_neuron
        else:
            grad_grid = aggregate_grad_to_grid(
                grad_neuron, layer_to_grid, neuron_to_grid, grid_L, grid_H
            )

        rho_grid = update_rho_flux_grid_jit(
            rho_grid,
            grad_grid,
            loss.detach(),  # scalar tensor
            dt,
            kappa,
            gamma,
            tau_stable,
            True,           # conserve_mass
        )

        if one_to_one:
            rho_neuron = rho_grid
        else:
            rho_neuron = sample_rho_to_neurons(
                rho_grid, layer_to_grid, neuron_to_grid, L, H
            )

        eta = rho_to_lr(rho_neuron, base_lr=base_lr)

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
    """
    One training step with Adam.
    Optimizer (and its learning rate) is passed in from the outside.
    """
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
# 6. One full trial: moving-threshold experiment
# ============================================================

def run_single_trial(
    device,
    T=60,
    n_train=512,
    n_test=512,
    hidden_dim=8,
    num_hidden=3,
    learning_rate_general=0.3,
    cycles=1.0,
    amp=0.6,
    base_seed=0,
):
    """
    Run one full moving-threshold experiment (T steps) and return:
      - acc_plastic: (T,) accuracy of plastic optimizer
      - acc_adam:    (T,) accuracy of Adam
      - time_pl_ms:  (T,) wall-clock time per step [ms] for plastic
      - time_ad_ms:  (T,) wall-clock time per step [ms] for Adam
    """

    GRID_L = num_hidden
    GRID_H = hidden_dim

    PLASTIC_BASE_LR = learning_rate_general
    ADAM_LR = learning_rate_general

    model_pl = PlasticMLP(
        input_dim=1,
        hidden_dim=hidden_dim,
        num_hidden=num_hidden,
        output_dim=1,
    ).to(device)

    model_ad = PlasticMLP(
        input_dim=1,
        hidden_dim=hidden_dim,
        num_hidden=num_hidden,
        output_dim=1,
    ).to(device)

    optimizer_ad = torch.optim.Adam(model_ad.parameters(), lr=ADAM_LR)

    rho_pl = torch.ones(GRID_L, GRID_H, device=device)
    layer_to_grid, neuron_to_grid = build_grid_mapping(
        num_hidden, hidden_dim, GRID_L, GRID_H, device
    )

    acc_plastic = []
    acc_adam = []
    time_plastic_steps = []
    time_adam_steps = []

    for step in range(T):
        thr = threshold_schedule(step, T, amp=amp, cycles=cycles)

        X_train, y_train = make_threshold_data(
            n_samples=n_train,
            threshold=thr,
            noise=0.05,
            seed=base_seed + 100 + step,
        )
        X_test, y_test = make_threshold_data(
            n_samples=n_test,
            threshold=thr,
            noise=0.05,
            seed=base_seed + 200 + step,
        )

        # Plastic
        t0 = time.perf_counter()
        model_pl, rho_pl, _, _ = train_one_step_plastic(
            model_pl,
            rho_pl,
            layer_to_grid,
            neuron_to_grid,
            X_train,
            y_train,
            device,
            base_lr=PLASTIC_BASE_LR,
            dt=0.10,
            kappa=0.10,
            gamma=0.5,
            tau_stable=0.01,
            batch_size=64,
        )
        t1 = time.perf_counter()
        time_plastic_steps.append((t1 - t0) * 1000.0)

        # Adam
        t0 = time.perf_counter()
        model_ad, _, _ = train_one_step_adam(
            model_ad,
            optimizer_ad,
            X_train,
            y_train,
            device,
            batch_size=64,
        )
        t1 = time.perf_counter()
        time_adam_steps.append((t1 - t0) * 1000.0)

        acc_plastic.append(accuracy_on_batch(model_pl, X_test, y_test, device))
        acc_adam.append(accuracy_on_batch(model_ad, X_test, y_test, device))

    return (
        np.array(acc_plastic),
        np.array(acc_adam),
        np.array(time_plastic_steps),
        np.array(time_adam_steps),
    )


def lr_to_tag(lr):
    """
    Convert a float learning rate to a filename-friendly tag.
    e.g. 0.01 -> '0p01', 0.0001 -> '0p0001'
    """
    s = f"{lr:.10g}"
    return s.replace(".", "p")

# ============================================================
# 7. Multi-trial benchmark over multiple learning rates + heatmaps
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

    # Shared hyperparams
    HIDDEN_DIM = 8
    NUM_HIDDEN = 3
    T = 60
    N_TRIALS = 50
    N_TRAIN = 512
    N_TEST = 512

    # Learning rates to sweep (requested)
    learning_rates = [0.95, 0.1, 0.01, 0.001, 0.0001]

    # Drift speeds (cycles) from 1 to 10
    cycles_list = list(range(1, 11))

    n_lr = len(learning_rates)
    n_speed = len(cycles_list)

    # Heatmap storage
    acc_diff_mat = np.zeros((n_lr, n_speed), dtype=np.float32)
    time_ratio_mat = np.zeros((n_lr, n_speed), dtype=np.float32)

    for lr_idx, LR in enumerate(learning_rates):
        for speed_idx, CYCLES in enumerate(cycles_list):

            print(f"\n==============================")
            print(f"LR = {LR} | Drift speed (cycles) = {CYCLES}")
            print(f"==============================")

            acc_plastic_all = np.zeros((N_TRIALS, T), dtype=np.float32)
            acc_adam_all = np.zeros((N_TRIALS, T), dtype=np.float32)
            time_plastic_all = np.zeros((N_TRIALS, T), dtype=np.float32)
            time_adam_all = np.zeros((N_TRIALS, T), dtype=np.float32)

            for trial in range(N_TRIALS):
                print(f"  Trial {trial+1}/{N_TRIALS}")
                base_seed = 1000000 * lr_idx + 10000 * CYCLES + trial

                acc_pl, acc_ad, t_pl_ms, t_ad_ms = run_single_trial(
                    device=device,
                    T=T,
                    n_train=N_TRAIN,
                    n_test=N_TEST,
                    hidden_dim=HIDDEN_DIM,
                    num_hidden=NUM_HIDDEN,
                    learning_rate_general=LR,
                    cycles=CYCLES,
                    base_seed=base_seed,
                )

                acc_plastic_all[trial] = acc_pl
                acc_adam_all[trial] = acc_ad
                time_plastic_all[trial] = t_pl_ms
                time_adam_all[trial] = t_ad_ms

            # Means and std deviations over trials
            acc_pl_mean = acc_plastic_all.mean(axis=0)
            acc_pl_std = acc_plastic_all.std(axis=0)
            acc_ad_mean = acc_adam_all.mean(axis=0)
            acc_ad_std = acc_adam_all.std(axis=0)

            time_pl_mean = time_plastic_all.mean(axis=0)
            time_pl_std = time_plastic_all.std(axis=0)
            time_ad_mean = time_adam_all.mean(axis=0)
            time_ad_std = time_adam_all.std(axis=0)

            # Store summary for heatmaps
            mean_acc_pl = acc_pl_mean.mean()
            mean_acc_ad = acc_ad_mean.mean()
            mean_time_pl = time_pl_mean.mean()
            mean_time_ad = time_ad_mean.mean()

            acc_diff_mat[lr_idx, speed_idx] = mean_acc_pl - mean_acc_ad
            time_ratio_mat[lr_idx, speed_idx] = mean_time_pl / (mean_time_ad + 1e-8)

            steps = np.arange(T)

            # -------- Plot: mean ± std for first two subplots --------
            fig = plt.figure(figsize=(12, 4))

            # 1) Accuracy vs time step (mean ± std)
            ax1 = fig.add_subplot(1, 3, 1)
            ax1.plot(steps, acc_pl_mean, label="Plastic mean")
            ax1.fill_between(
                steps, acc_pl_mean - acc_pl_std, acc_pl_mean + acc_pl_std,
                alpha=0.2
            )
            ax1.plot(steps, acc_ad_mean, label="Adam mean")
            ax1.fill_between(
                steps, acc_ad_mean - acc_ad_std, acc_ad_mean + acc_ad_std,
                alpha=0.2
            )
            ax1.set_xlabel("Time step")
            ax1.set_ylabel("Accuracy (current threshold)")
            ax1.set_title(f"Acc vs time (LR={LR}, speed={CYCLES})")
            ax1.set_ylim(0.5, 1.0)
            ax1.legend()
            ax1.grid(True)

            # 2) Runtime vs time step (mean ± std)
            ax2 = fig.add_subplot(1, 3, 2)
            ax2.plot(steps, time_pl_mean, label="Plastic mean time")
            ax2.fill_between(
                steps, time_pl_mean - time_pl_std, time_pl_mean + time_pl_std,
                alpha=0.2
            )
            ax2.plot(steps, time_ad_mean, label="Adam mean time")
            ax2.fill_between(
                steps, time_ad_mean - time_ad_std, time_ad_mean + time_ad_std,
                alpha=0.2
            )
            ax2.set_xlabel("Time step")
            ax2.set_ylabel("Wall-clock time per step [ms]")
            ax2.set_title(f"Time vs step (LR={LR}, speed={CYCLES})")
            ax2.legend()
            ax2.grid(True)

            # 3) Time–accuracy tradeoff (scatter over all trials)
            ax3 = fig.add_subplot(1, 3, 3)
            ax3.scatter(
                time_plastic_all.flatten(),
                acc_plastic_all.flatten(),
                label="Plastic", alpha=0.4, s=10,
            )
            ax3.scatter(
                time_adam_all.flatten(),
                acc_adam_all.flatten(),
                label="Adam", alpha=0.4, s=10,
            )
            ax3.set_xlabel("Wall-clock time per step [ms]")
            ax3.set_ylabel("Accuracy (current threshold)")
            ax3.set_title(f"Time–accuracy tradeoff (LR={LR}, speed={CYCLES})")
            ax3.legend()
            ax3.grid(True)

            fig.tight_layout()

            lr_tag = lr_to_tag(LR)
            filename_fig = f"benchmark_LR_{lr_tag}_speed_{CYCLES}.png"
            fig.savefig(filename_fig, dpi=150)
            plt.close(fig)
            print(f"Saved plot to '{filename_fig}'")

            # -------- Save curves as text for external plotting --------
            curves_data = np.column_stack([
                steps,
                acc_pl_mean,
                acc_pl_std,
                acc_ad_mean,
                acc_ad_std,
                time_pl_mean,
                time_pl_std,
                time_ad_mean,
                time_ad_std,
            ])
            filename_txt = f"benchmark_LR_{lr_tag}_speed_{CYCLES}_curves.txt"
            header = (
                "step "
                "acc_pl_mean acc_pl_std "
                "acc_ad_mean acc_ad_std "
                "time_pl_mean time_pl_std "
                "time_ad_mean time_ad_std"
            )
            np.savetxt(filename_txt, curves_data, header=header)
            print(f"Saved curve data to '{filename_txt}'")

    # ========================================================
    # 8. Heatmaps over (learning_rate × drift_speed)
    # ========================================================

    lr_labels = [str(lr) for lr in learning_rates]
    speed_labels = [str(c) for c in cycles_list]

    # Save raw matrices as text
    np.savetxt("heatmap_acc_diff.txt", acc_diff_mat,
               header="Rows: learning_rates, Cols: drift speeds (cycles); value = mean_acc_plastic - mean_acc_adam")
    np.savetxt("heatmap_time_ratio.txt", time_ratio_mat,
               header="Rows: learning_rates, Cols: drift speeds (cycles); value = mean_time_plastic / mean_time_adam")

    # Plot heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    im0 = axes[0].imshow(acc_diff_mat, aspect="auto", origin="lower")
    axes[0].set_title("Mean accuracy difference (Plastic - Adam)")
    axes[0].set_xlabel("Drift speed (cycles)")
    axes[0].set_ylabel("Learning rate")
    axes[0].set_xticks(np.arange(len(speed_labels)))
    axes[0].set_xticklabels(speed_labels)
    axes[0].set_yticks(np.arange(len(lr_labels)))
    axes[0].set_yticklabels(lr_labels)
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(time_ratio_mat, aspect="auto", origin="lower")
    axes[1].set_title("Mean time ratio (Plastic / Adam)")
    axes[1].set_xlabel("Drift speed (cycles)")
    axes[1].set_ylabel("Learning rate")
    axes[1].set_xticks(np.arange(len(speed_labels)))
    axes[1].set_xticklabels(speed_labels)
    axes[1].set_yticks(np.arange(len(lr_labels)))
    axes[1].set_yticklabels(lr_labels)
    plt.colorbar(im1, ax=axes[1])

    fig.tight_layout()
    fig.savefig("heatmaps_acc_time.png", dpi=150)
    plt.close(fig)
    print("Saved heatmaps to 'heatmaps_acc_time.png'")
    print("Saved heatmap matrices to 'heatmap_acc_diff.txt' and 'heatmap_time_ratio.txt'")
    