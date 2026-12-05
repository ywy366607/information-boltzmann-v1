"""Optional object-conditioned dynamics for the gaze pointer."""
import torch
from torch import nn
from torch.nn import functional as F


class _OtherWorldModel(nn.Module):
    """Per-object persistent latent Other/World boundary predictor & state-persistence gate.

    Separates persistent conversational Others (`mother`, `parent`) from resetting World
    streams (`book`) using O(1) object-conditioned parameters independent of object count M:
      - `pred_in -> SiLU -> pred_out` (zero-init output): predicts latent boundary residual
        `Δz(base_pred, z_obj, k_in, k_out)` with exact zero shock at initialization.
      - `gate_net` (zero-init -> sigmoid(0)=0.5): learned per-object update gate
        `g = σ(W_g [z_obj, z_actual, k_in] + b_g)` trained by exact 1-step BPTT so
        persistent Others learn smooth state continuity while Books learn rapid refresh.
      - `state_to_out_key`, `state_to_in_key` (zero-init): inject live persistent object
        state `z_obj` into MengLi's `(out, in)` gaze queries without perturbing step 0.
    """

    def __init__(self, d_latent: int, d_gaze: int, device: torch.device):
        super().__init__()
        self.d_latent = int(d_latent)
        self.d_gaze = int(d_gaze)
        d_hidden = max(32, min(64, self.d_latent * 2))
        self.pred_in = nn.Linear(
            self.d_latent * 2 + self.d_gaze * 2, d_hidden, bias=True, device=device, dtype=torch.float32,
        )
        self.pred_out = nn.Linear(d_hidden, self.d_latent, bias=True, device=device, dtype=torch.float32)
        self.gate_net = nn.Linear(
            self.d_latent * 2 + self.d_gaze, self.d_latent, bias=True, device=device, dtype=torch.float32,
        )
        self.state_to_out_key = nn.Linear(self.d_latent, self.d_gaze, bias=False, device=device, dtype=torch.float32)
        self.state_to_in_key = nn.Linear(self.d_latent, self.d_gaze, bias=False, device=device, dtype=torch.float32)

        nn.init.zeros_(self.pred_out.weight)
        nn.init.zeros_(self.pred_out.bias)
        nn.init.zeros_(self.gate_net.weight)
        nn.init.zeros_(self.gate_net.bias)
        nn.init.zeros_(self.state_to_out_key.weight)
        nn.init.zeros_(self.state_to_in_key.weight)

    def predict_residual(
        self,
        base_pred: torch.Tensor,
        z_obj: torch.Tensor,
        k_in: torch.Tensor,
        k_out: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat((base_pred, z_obj, k_in, k_out), dim=-1)
        return self.pred_out(F.silu(self.pred_in(x)))

    def state_gate(self, z_prev: torch.Tensor, z_actual: torch.Tensor, k_in: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.gate_net(torch.cat((z_prev, z_actual, k_in), dim=-1)))
