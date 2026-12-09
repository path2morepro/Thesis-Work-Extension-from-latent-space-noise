import torch
from tqdm import tqdm

from .config import build_model


class CondSampler:
    """
    Conditional flow-matching sampler for p(x_{t+lead_time} | x_t).

    Operates on 2-level SQG fields: all inputs/outputs are (B, 2, H, W).
    The model receives z_s and x_t concatenated channel-wise → (B, 4, H, W).

    Interpolant: z_s = (1-s)*z0 + s*x_{t+1},  s in [0, 1]
    Velocity:    b(z_s, s, x_t) ≈ x_{t+1} - z0

    Three integrators share one setup (_prepare) and differ only in the loop:
        sample      Euler          1 network eval per step
        heunSample  Heun           2 per step (last step plain Euler)
        rk4Sample   RK4            4 per step (last step plain Euler)
    """

    def __init__(
        self,
        model_path,
        device,
        steps=100,
        debug=False,
        use_compile=False
    ):
        """
        Args:
            model_path   : .pth with a state dict or a full training checkpoint
            device       : torch device
            steps        : integration steps, forward and inverse (invert=True)
            debug        : if True, sample() returns full trajectory tensor
            use_compile  : wrap the network in torch.compile. Default off:
                           measured 0.90x on this card (1.67 vs 1.85 rows/s at
                           120 rows, and 2716 vs 2179 MiB). Each sample() call
                           is `steps` separate forward passes with a GPU sync
                           between them, so there is no graph spanning the
                           steps for Inductor to fuse, and one step is already
                           650 ms of pure compute. Training's 1.71x came from
                           fusing forward+backward+optimizer together, which
                           has no analogue here. Numerically safe either way
                           (max|diff| 2.9e-4, pooled alpha identical to 8 dp).
        """
        # The same architecture train.py builds (config.build_model).
        # model_path is either a plain state dict (what train.py writes to SAVE_PATH)
        # or a full training checkpoint (what it writes to LAST_PATH), whose weights
        # are under 'model'. conditional_flowmatching_v2.pth is the latter: epoch 300.
        self.model = build_model(device)
        ckpt = torch.load(model_path, map_location=device, weights_only=True)
        self.model.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt)
        self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Compile AFTER load_state_dict/to/eval: compiling first would trace
        # the uninitialised weights' graph and then have to recompile anyway.
        # debug mode returns the per-step trajectory and is only used
        # interactively, where a warmup costs more than it saves.
        if use_compile and not debug:
            self.model = torch.compile(self.model)

        self.device = device
        self.steps = steps
        self.debug = debug
        self.use_compile = use_compile and not debug

    def _prepare(self, z0, x_t, lead_times, invert):
        """Setup shared by every integrator.

        Returns:
            B    : batch size
            zt   : z0 on the device, the state the loop integrates
            cond : the model's conditioning, {class_labels: x_t, time_labels:
                   lead_times}, both on the device. lead_times is the (B,)
                   lead-time condition; it is fixed for the whole ODE
                   integration (only the interpolant time s changes).
            ts   : the `steps` interpolant times the loop visits
            dt   : signed step size
        """
        B = z0.shape[0]
        dt = 1.0 / self.steps
        if invert:
            # Backward ODE: visit s from 1→0 AND step in the -s direction.
            # Reversing only the schedule (not the step sign) still integrates
            # forward, mapping data → ~(2*x1 - z0) (data-like) instead of → noise.
            ts = torch.linspace(1, 0, self.steps + 1, device=self.device)[:-1]
            dt = -dt
        else:
            ts = torch.linspace(0, 1, self.steps + 1, device=self.device)[:-1]

        zt = z0.to(self.device)
        x_t = x_t.to(self.device)
        if lead_times is not None:
            lead_times = lead_times.to(self.device)
        cond = {
            "class_labels": x_t,
            "time_labels": lead_times,
        }
        return B, zt, cond, ts, dt

    def sample(self, z0, x_t, lead_times=None, invert=False):
        """Euler.

        input:
        z0: noise
        xt: initial state
        lead_times: lead_times
        """
        B, zt, cond, ts, dt = self._prepare(z0, x_t, lead_times, invert)

        trajectory = [zt.clone()] if self.debug else None

        with torch.no_grad():
            enum = tqdm(ts, desc='sample') if self.debug else ts
            for t in enum:
                t_val = t.item()

                s_vec = torch.full((B,), t_val, device=self.device)
                b = self.model(zt, s_vec, **cond)

                dz = b * dt
                zt = zt + dz

                if self.debug:
                    trajectory.append(zt.clone())

        result = zt.cpu()
        if self.debug:
            return result, torch.stack(trajectory, dim=1).cpu()
        return result

    def heunSample(self, z0, x_t, lead_times=None, invert=False):
        """Heun (2nd order); the last step drops to plain Euler."""
        B, zt, cond, ts, dt = self._prepare(z0, x_t, lead_times, invert)

        with torch.no_grad():
            # Match sample(): a bar per call is fine interactively, but a
            # 300-step run writes thousands of \r lines into a pipeline log.
            enum = tqdm(ts, desc='sample') if self.debug else ts
            for id, t in enumerate(enum):

                t_vec = torch.full((B,), t.item(), device=self.device)
                b = self.model(zt, t_vec, **cond)

                dz = b * dt
                zt1 = zt + dz
                if id+1 < self.steps:
                    t1_vec = torch.full((B, ), ts[id+1].item(), device=self.device)
                    b1 = self.model(zt1, t1_vec, **cond)
                    zt = zt + (b + b1)*dt*0.5
                else:
                    zt = zt1

        result = zt.cpu()
        return result

    def rk4Sample(self, z0, x_t, lead_times=None, invert=False):
        """Classical RK4 (4th order); the last step drops to plain Euler."""
        B, zt, cond, ts, dt = self._prepare(z0, x_t, lead_times, invert)

        with torch.no_grad():
            # Match sample(): a bar per call is fine interactively, but a
            # 300-step run writes thousands of \r lines into a pipeline log.
            enum = tqdm(ts, desc='sample') if self.debug else ts
            for id, t in enumerate(enum):

                t_vec = torch.full((B,), t.item(), device=self.device)
                k1 = self.model(zt, t_vec, **cond)

                if id+1 < self.steps:
                    th_vec = torch.full((B,), t.item() + dt*0.5, device=self.device)
                    k2 = self.model((k1*dt*0.5)+zt, th_vec, **cond)
                    k3 = self.model((k2*dt*0.5)+zt, th_vec, **cond)
                    t1_vec = torch.full((B,), ts[id+1].item(), device=self.device)
                    k4 = self.model((k3*dt)+zt, t1_vec, **cond)
                    zt = zt + (dt/6) * (k1+ 2*k2 + 2*k3 + k4)
                else:
                    zt = zt + dt * k1

        result = zt.cpu()
        return result
