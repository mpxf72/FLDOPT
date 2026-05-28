import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torchvision import datasets, transforms

# ============================================================
# 1. Small CNN for MNIST (28x28 -> 10 classes)
# ============================================================

class ConvPlasticNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 1x28x28 -> 16x14x14
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2)
        # 16x14x14 -> 32x7x7
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        # flatten 32*7*7 = 1568
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)  # logits

        # for plasticity grid
        self.plastic_layers = [self.conv1, self.conv2, self.fc1]
        self.num_plastic_layers = len(self.plastic_layers)
        self.hidden_dims = [
            self.conv1.out_channels,
            self.conv2.out_channels,
            self.fc1.out_features,
        ]
        self.max_hidden_dim = max(self.hidden_dims)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)  # 28->14
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)  # 14->7
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ============================================================
# 2. Electrodynamic plasticity (same structure as your code)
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
    grad_act: (L, H) gradient magnitude per neuron (0-padded for unused slots)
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
# 3. Accuracy utility
# ============================================================

def accuracy(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in dataloader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    model.train()
    return correct / total

# ============================================================
# 4. Training loop for MNIST CNN with plastic or Adam
# ============================================================

def run_mnist_training(
    use_plasticity=True,
    epochs=5,
    batch_size=128,
    device=None,
    dt=0.10,
    kappa=0.05,
    gamma=0.5,
    tau_stable=0.005,
    beta_E=0.3,
    lr_start=0.9,
    lr_end=0.001,
    decay_rate=5.0,
    train_subset=20000,
    test_subset=5000,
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

    # --- Data: MNIST ---
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_ds_full = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_ds_full  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    if train_subset is not None:
        train_ds = torch.utils.data.Subset(train_ds_full, list(range(train_subset)))
    else:
        train_ds = train_ds_full

    if test_subset is not None:
        test_ds = torch.utils.data.Subset(test_ds_full, list(range(test_subset)))
    else:
        test_ds = test_ds_full

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader  = torch.utils.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = ConvPlasticNet().to(device)

    criterion = nn.CrossEntropyLoss()

    if not use_plasticity:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # plasticity field: (L, H) with L = num_plastic_layers, H = max_hidden_dim
    L = model.num_plastic_layers
    H = model.max_hidden_dim
    rho = torch.ones(L, H, device=device)

    dataset_size = len(train_ds)
    total_samples_target = epochs * dataset_size
    samples_seen = 0

    loss_history = []
    energy_history = []
    test_acc_history = []

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        epoch_energy = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            batch_size_eff = xb.size(0)
            samples_seen += batch_size_eff

            raw_t = min(samples_seen / total_samples_target, 1.0)
            decay = math.exp(-decay_rate * raw_t)
            lr_step = lr_end + (lr_start - lr_end) * decay
            beta_E_step = beta_E * decay

            logits = model(xb)
            loss = criterion(logits, yb)

            model.zero_grad()
            loss.backward()

            if use_plasticity:
                # --- build grad_act (L, H) with padding ---
                grad_act = torch.zeros_like(rho)

                # conv1
                gW1 = model.conv1.weight.grad  # (C_out, C_in, kH, kW)
                g1 = gW1.view(gW1.size(0), -1).norm(dim=1)  # per-filter
                grad_act[0, :g1.size(0)] = g1

                # conv2
                gW2 = model.conv2.weight.grad
                g2 = gW2.view(gW2.size(0), -1).norm(dim=1)
                grad_act[1, :g2.size(0)] = g2

                # fc1
                gW3 = model.fc1.weight.grad  # (out_features, in_features)
                g3 = gW3.norm(dim=1)
                grad_act[2, :g3.size(0)] = g3

                # --- update rho with electrodynamics ---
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

                eta = rho_to_lr(rho, base_lr=lr_step)  # (L, H)

                batch_energy = 0.0
                with torch.no_grad():
                    # --- apply updates layer by layer ---

                    # conv1
                    lr1 = eta[0, :model.conv1.out_channels].view(-1, 1, 1, 1)
                    gW1 = model.conv1.weight.grad
                    gb1 = model.conv1.bias.grad

                    updW1 = lr1 * gW1
                    updb1 = eta[0, :model.conv1.out_channels] * gb1

                    batch_energy += (updW1 ** 2).sum().item()
                    batch_energy += (updb1 ** 2).sum().item()

                    model.conv1.weight -= updW1
                    model.conv1.bias   -= updb1

                    # conv2
                    lr2 = eta[1, :model.conv2.out_channels].view(-1, 1, 1, 1)
                    gW2 = model.conv2.weight.grad
                    gb2 = model.conv2.bias.grad

                    updW2 = lr2 * gW2
                    updb2 = eta[1, :model.conv2.out_channels] * gb2

                    batch_energy += (updW2 ** 2).sum().item()
                    batch_energy += (updb2 ** 2).sum().item()

                    model.conv2.weight -= updW2
                    model.conv2.bias   -= updb2

                    # fc1
                    lr3 = eta[2, :model.fc1.out_features].unsqueeze(1)
                    gW3 = model.fc1.weight.grad
                    gb3 = model.fc1.bias.grad

                    updW3 = lr3 * gW3
                    updb3 = eta[2, :model.fc1.out_features] * gb3

                    batch_energy += (updW3 ** 2).sum().item()
                    batch_energy += (updb3 ** 2).sum().item()

                    model.fc1.weight -= updW3
                    model.fc1.bias   -= updb3

                    # fc2 (output layer) with scalar LR
                    out_lr = lr_step * 0.4
                    gW4 = model.fc2.weight.grad
                    gb4 = model.fc2.bias.grad

                    updW4 = out_lr * gW4
                    updb4 = out_lr * gb4

                    batch_energy += (updW4 ** 2).sum().item()
                    batch_energy += (updb4 ** 2).sum().item()

                    model.fc2.weight -= updW4
                    model.fc2.bias   -= updb4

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

        avg_loss = epoch_loss / len(train_loader)
        avg_energy = epoch_energy / len(train_loader)
        loss_history.append(avg_loss)
        energy_history.append(avg_energy)

        test_acc = accuracy(model, test_loader, device)
        test_acc_history.append(test_acc)

        if use_plasticity:
            print(
                f"[PLASTIC] Epoch {epoch:02d} | "
                f"Loss: {avg_loss:.4f} | Energy: {avg_energy:.3e} | "
                f"Test acc: {test_acc:.3f} | lr={lr_step:.5f}"
            )
        else:
            print(
                f"[ADAM]    Epoch {epoch:02d} | "
                f"Loss: {avg_loss:.4f} | Energy: {avg_energy:.3e} | "
                f"Test acc: {test_acc:.3f}"
            )

    return model, loss_history, energy_history, test_acc_history

# ============================================================
# 5. Benchmark runner: Plastic vs Adam on MNIST CNN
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

    print("\n=== Training electrodynamic plasticity CNN on MNIST ===")
    model_plastic, losses_plastic, energy_plastic, testacc_plastic = run_mnist_training(
        use_plasticity=True,
        epochs=5,
        batch_size=128,
        device=device,
        dt=0.10,
        kappa=0.05,
        gamma=0.5,
        tau_stable=0.005,
        beta_E=0.3,
        lr_start=0.3,
        lr_end=0.001,
        decay_rate=5.0,
        train_subset=20000,  # keep it small/fast
        test_subset=5000,
    )

    print("\n=== Training Adam CNN baseline on MNIST ===")
    model_adam, losses_adam, energy_adam, testacc_adam = run_mnist_training(
        use_plasticity=False,
        epochs=5,
        batch_size=128,
        device=device,
        # other args only used in plastic mode
        dt=0.10,
        kappa=0.05,
        gamma=0.5,
        tau_stable=0.005,
        beta_E=0.3,
        lr_start=0.3,
        lr_end=0.001,
        decay_rate=5.0,
        train_subset=20000,
        test_subset=5000,
    )

    # -------- Summary --------
    total_energy_plastic = sum(energy_plastic)
    total_energy_adam    = sum(energy_adam)

    best_test_plastic = max(testacc_plastic)
    best_test_adam    = max(testacc_adam)

    final_test_plastic = testacc_plastic[-1]
    final_test_adam    = testacc_adam[-1]

    print("\n=== Benchmark summary (MNIST CNN) ===")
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
    plt.title("Loss vs epochs (MNIST CNN)")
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