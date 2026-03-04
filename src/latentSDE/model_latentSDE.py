"""Latent Stochastic Differential Equation (SDE) model architecture.

This module implements a variational latent SDE model for time series forecasting
with uncertainty quantification. The model uses an encoder-decoder architecture
where observations are encoded into a context representation, which informs the
posterior dynamics in latent space via neural SDEs. The latent trajectories are
then decoded back to observation space.

Key components:
    - GRU encoder for context extraction from observations
    - Neural SDE with learned drift (prior and posterior) and diffusion
    - Linear decoder projecting latent states to observations
    - Variational inference with ELBO objective

Most of the code is based on latent_sde_lorentz.py:
https://github.com/google-research/torchsde/blob/master/examples/latent_sde_lorenz.py

Based on approach from:
    Li, X., Wong, T.-K. L., Chen, R. T. Q., & Duvenaud, D. (2020).
    Scalable Gradients for Stochastic Differential Equations.
    Proceedings of the 23rd International Conference on Artificial Intelligence and Statistics, 108.
    https://doi.org/10.48550/arXiv.2001.01328
"""

import logging
from src.latentSDE.utils import ContextEncoder, LipSwish



import torch
import torchsde
from torch import Tensor, nn
from torch.distributions import Normal


from typing import Optional, Tuple

LOGGER = logging.getLogger(__name__)

class LatentSDE(torchsde.SDEIto):
    """Variational latent stochastic differential equation model.

    Implements a latent SDE with variational inference for probabilistic time series
    modeling. The model learns:
        - An encoder that maps observations to contextual representations
        - A prior SDE in latent space (h_net drift, g_nets diffusion)
        - A posterior SDE conditioned on observations (f_net drift, same diffusion)
        - A decoder that maps latent states to observation space

    The model is trained by maximizing the Evidence Lower Bound (ELBO), which balances
    reconstruction likelihood against KL divergence between posterior and prior.

    Attributes:
        encoder: GRU-based encoder producing context from observations.
        qz0_net: Network predicting initial latent state distribution from context.
        f_net: Posterior drift network (conditioned on context).
        h_net: Prior drift network (context-free).
        g_nets: List of diffusion networks, one per latent dimension (diagonal noise).
        projector: Linear decoder mapping latent states to observations.
        pz0_mean: Learnable prior mean for initial latent state.
        pz0_logstd: Learnable prior log-std for initial latent state.
        log_sigma: Learnable log-std for observation noise.
    """

    def __init__(
        self,
        data_size: int,
        latent_size: int,
        context_size: int,
        hidden_size: int,
        init_sigma: Optional[Tensor] = None,
    ) -> None:
        """Initialize the Latent SDE model architecture.

        Constructs all neural network components including encoder, decoder, drift
        networks (prior and posterior), diffusion networks, and learnable parameters
        for initial state distribution and observation noise.

        Args:
            data_size: Dimensionality of the observation space.
            latent_size: Dimensionality of the latent state space.
            context_size: Dimensionality of the encoded context representation.
            hidden_size: Number of hidden units in drift and diffusion networks.
            init_sigma: Optional initial values for log observation noise standard
                deviation. If None, initializes to -1.0 (sigma ~ 0.37). Shape must
                be (data_size,) if provided.

        Raises:
            AttributeError: If init_sigma shape doesn't match (data_size, 1).
        """
        super(LatentSDE, self).__init__(noise_type="diagonal")
        # Encoder: Processes observations (time-reversed) to extract context for posterior
        self.encoder = ContextEncoder(input_size=data_size, hidden_size=hidden_size, output_size=context_size)
        # Initial condition network: Maps context to posterior initial state distribution (mean + logstd)
        self.qz0_net = nn.Linear(context_size, latent_size + latent_size)

        # Neural SDE drift networks
        # Posterior drift: f(t, z, context) - conditioned on observations via context
        self.f_net = nn.Sequential(
            nn.Linear(latent_size + context_size, hidden_size),
            LipSwish(),
            nn.Linear(hidden_size, hidden_size),
            LipSwish(),
            nn.Linear(hidden_size, latent_size),
            nn.Tanh()
        )
        # Prior drift: h(t, z) - context-free, defines the prior dynamics
        self.h_net = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            LipSwish(),
            nn.Linear(hidden_size, hidden_size),
            LipSwish(),
            nn.Linear(hidden_size, latent_size),
            nn.Tanh()
        )

        # Diffusion networks: g(t, z) - shared by prior and posterior, diagonal structure
        self.g_nets = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(1, hidden_size),
                    LipSwish(),
                    nn.Linear(hidden_size, 1),
                    nn.Sigmoid()
                )
                for _ in range(latent_size)
            ]
        )

        # Decoder: Linear projection from latent space to observation space
        self.projector = nn.Linear(latent_size, data_size)

        # Prior initial state distribution: p(z_0) ~ N(pz0_mean, exp(pz0_logstd)^2)
        self.pz0_mean = nn.Parameter(torch.zeros(1, latent_size))
        self.pz0_logstd = nn.Parameter(torch.zeros(1, latent_size))

        # Observation noise: x | z ~ N(decoder(z), exp(log_sigma)^2)
        if init_sigma is None:
            init_sigma = torch.full((data_size, ), -1.0, dtype=torch.float32)
        elif init_sigma.shape != (data_size, 1):
            raise AttributeError("Inital log-sigma shape does not match data")

        self.log_sigma = nn.Parameter(init_sigma)

        # Cached context for posterior inference (set by contextualize method)
        self._ctx: Optional[tuple[Tensor, Tensor]] = None

    def contextualize(self, ctx: Tuple[Tensor, Tensor]) -> None:
        """Cache context tensors for posterior drift computation.

        Stores the encoded context that will be accessed during SDE integration
        to compute the posterior drift at each time point.

        Args:
            ctx: Tuple of (timestamps, context_tensor) where timestamps has shape (T,)
                and context_tensor has shape (T, batch_size, context_size).
        """
        self._ctx = ctx


    def f(self, t: float, y: Tensor) -> Tensor:
        """Compute posterior drift conditioned on observations.

        Evaluates the posterior drift f(t, z_t) for the SDE dz = f dt + g dW.
        Looks up the appropriate context vector for time t and concatenates it
        with the current latent state before passing through the network.

        Args:
            t: Current time point.
            y: Current latent state, shape (batch_size, latent_size).

        Returns:
            Posterior drift value, shape (batch_size, latent_size).
        """
        ts, ctx = self._ctx
        # Find the context index corresponding to time t
        i = min(torch.searchsorted(ts, t, right=True), len(ts) - 1)
        return self.f_net(torch.cat((y, ctx[i]), dim=1))

    def h(self, t: float, y: Tensor) -> Tensor:
        """Compute prior drift without conditioning on observations.

        Evaluates the prior drift h(t, z_t) for the SDE dz = h dt + g dW.
        This defines the model's prior belief about latent dynamics.

        Args:
            t: Current time point (unused, but required by torchsde interface).
            y: Current latent state, shape (batch_size, latent_size).

        Returns:
            Prior drift value, shape (batch_size, latent_size).
        """
        return self.h_net(y)

    def g(self, t: float, y: Tensor) -> Tensor:
        """Compute diffusion coefficients with diagonal structure.

        Evaluates the diffusion g(t, z_t) for the SDE dz = f/h dt + g dW.
        Uses independent neural networks for each latent dimension, enforcing
        a diagonal diffusion matrix structure.

        Args:
            t: Current time point (unused, but required by torchsde interface).
            y: Current latent state, shape (batch_size, latent_size).

        Returns:
            Diagonal diffusion coefficients, shape (batch_size, latent_size).
        """
        # Process each latent dimension independently
        y = torch.split(y, split_size_or_sections=1, dim=1)
        out = [g_net_i(y_i) for (g_net_i, y_i) in zip(self.g_nets, y)]
        return torch.cat(out, dim=1)

    def forward(
        self,
        xs: Tensor,
        ts: Tensor,
        adaptive: bool = False,
        method: str = "euler",
        dt: float = 0.01,
        bm: Optional[torchsde.BaseBrownian] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Compute ELBO components via forward pass through the latent SDE.

        Performs variational inference by:
            1. Encoding observations to context representation
            2. Sampling initial latent state from posterior q(z_0 | x)
            3. Integrating posterior SDE to get latent trajectory
            4. Computing log-likelihood of observations given latent path
            5. Computing KL divergence between posterior and prior

        The return values form the ELBO: L = log p(x|z) - KL[q(z|x) || p(z)]

        Args:
            xs: Observation sequences, shape (time_steps, batch_size, data_size).
            ts: Timestamps corresponding to observations, shape (time_steps,).
            adaptive: Whether to use adaptive step size (currently unused).
            method: SDE integration method (e.g., 'euler', 'milstein', 'srk').
            dt: Time step size for integration.
            bm: Optional pre-generated Brownian motion. If None, will be generated
                automatically by torchsde.

        Returns:
            Tuple of (log_pxs, kl_divergence) where:
                log_pxs: Log-likelihood term log p(x | z), scalar.
                kl_divergence: Total KL divergence KL[q(z|x) || p(z)], scalar.
                    Sum of KL for initial state and KL along the trajectory.
        """
        # Encode observations in reverse time order (helps GRU capture dependencies)
        # .contiguous() required because torch.flip creates negative strides incompatible with cuDNN
        ctx = self.encoder(torch.flip(xs, dims=(0,)).contiguous())
        ctx = torch.flip(ctx, dims=(0,)).contiguous()  # Flip back to forward time
        self.contextualize((ts, ctx))

        # Sample initial latent state from posterior distribution q(z_0 | x)
        qz0_mean, qz0_logstd = self.qz0_net(ctx[0]).chunk(chunks=2, dim=1)
        qz0_logstd = qz0_logstd.clamp(-5, 2)  # Clamp for numerical stability
        z0 = qz0_mean + qz0_logstd.exp() * torch.randn_like(qz0_mean)  # Reparameterization trick

        # Include context in adjoint parameters since it affects gradients but isn't a direct input
        adjoint_params = (
                (ctx,) +
                tuple(self.f_net.parameters()) + tuple(self.g_nets.parameters()) + tuple(self.h_net.parameters())
        )

        # Integrate posterior SDE with adjoint method for memory-efficient backpropagation
        LOGGER.info("   - Integrating SDE")
        zs, log_ratio = torchsde.sdeint_adjoint(
            self, z0, ts, adjoint_params=adjoint_params, dt=dt, logqp=True, method=method, bm=bm)

        # Compute log-likelihood: log p(x | z)
        log_sigma_clamped = self.log_sigma.clamp(-4, 2)  # Prevent extreme noise levels
        sigma = log_sigma_clamped.exp()
        _xs = self.projector(zs)  # Decode latent path to observation space
        xs_dist = Normal(loc=_xs, scale=sigma)
        log_pxs = xs_dist.log_prob(xs).sum(dim=(2)).mean()  # Sum over features, mean over time and batch

        # Compute KL divergence terms
        # KL[q(z_0 | x) || p(z_0)] for initial state
        qz0 = torch.distributions.Normal(loc=qz0_mean, scale=qz0_logstd.exp())
        pz0 = torch.distributions.Normal(loc=self.pz0_mean, scale=self.pz0_logstd.clamp(-5, 2).exp())
        logqp0 = torch.distributions.kl_divergence(qz0, pz0).sum(dim=1).mean(dim=0)  # Sum over dimensions, mean over batch
        # KL[q(z_{1:T} | z_0, x) || p(z_{1:T} | z_0)] along trajectory (computed by adjoint method)
        logqp_path = log_ratio.mean()  # Mean over batch and time
        return log_pxs, logqp0 + logqp_path

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        ts: Tensor,
        bm: Optional[torchsde._brownian.brownian_base.BaseBrownian] = None,
        method: str = "euler",
    ) -> Tensor:
        """Generate samples from the prior distribution.

        Samples trajectories by:
            1. Sampling initial states from prior p(z_0)
            2. Integrating the prior SDE (using drift h, not posterior f)
            3. Decoding latent trajectories to observation space

        Note: Does not add observation noise to outputs for cleaner visualization.

        Args:
            batch_size: Number of trajectories to sample in parallel.
            ts: Time points at which to evaluate samples, shape (time_steps,).
            bm: Optional pre-generated Brownian motion for reproducibility.
            method: SDE integration method (e.g., 'euler', 'milstein').

        Returns:
            Sampled observation trajectories, shape (time_steps, batch_size, data_size).
        """
        # Sample initial states from prior p(z_0)
        eps = torch.randn(size=(batch_size, *self.pz0_mean.shape[1:]), device=self.pz0_mean.device)
        z0 = self.pz0_mean + self.pz0_logstd.exp() * eps
        # Integrate prior SDE (drift='h' selects prior, not posterior)
        zs = torchsde.sdeint(self, z0, ts, names={'drift': 'h'}, dt=1e-3, bm=bm, method=method)
        # Decode to observation space (without observation noise for visualization)
        _xs = self.projector(zs)
        return _xs
    
