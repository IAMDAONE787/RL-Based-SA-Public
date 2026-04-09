# Copyright (c) 2023 Qualcomm Technologies, Inc.
# All Rights Reserved.


from abc import ABC, abstractmethod
from typing import Dict, Tuple

import math
import torch
import torch.nn

from neuralsa.utils import repeat_to


class Problem(ABC):
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.generator = torch.Generator(device=device)

    def gain(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.cost(s) - self.cost(self.update(s, a))

    def manual_seed(self, seed: int) -> None:
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed)

    @abstractmethod
    def cost(self, s: torch.Tensor) -> torch.float:
        pass

    @abstractmethod
    def update(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def set_params(self, **kwargs) -> None:
        pass

    @abstractmethod
    def generate_params(self) -> Dict[str, torch.Tensor]:
        pass

    @property
    def state_encoding(self) -> torch.Tensor:
        pass

    @abstractmethod
    def generate_init_state(self) -> torch.Tensor:
        pass

    def to_state(self, x: torch.Tensor, temp: torch.Tensor):
        return torch.cat([x, self.state_encoding, repeat_to(temp, x)], -1)
    
    def to_state_rosenbrock(self, x: torch.Tensor, temp: torch.Tensor):
        #return x
        return torch.cat([x, repeat_to(temp, x)], -1)
        #return torch.cat([x, self.state_encoding, repeat_to(temp, x)], -1)

    def from_state(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return state[..., : self.x_dim], state[..., self.x_dim : -1], state[..., -1:]
    
    def from_state_lj(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return state[..., : self.x_dim * self.n_particles], state[..., self.x_dim * self.n_particles : -1], state[..., -1:]



class Rosenbrock(Problem):  # Global minimum is 0 at (a, a^2), KEEPING PARAMETER RANDOMZIATION, NO DOMAIN BOUNDING
    x_dim = 2

    def __init__(self, dim=2, n_problems=256, device="cpu", params={}):
        """
        Initialize random Rosenbrock functions.

        Args:
            dim: int
            a: [n_problems, 1]
            b: [n_problems, 1]
        """
        super().__init__(device)
        self.dim = dim
        self.n_problems = n_problems
        self.set_params(**params)

    def set_params(self, a=None, b=None):
        self.a = a
        self.b = b

    def generate_params(self, mode="train"):
        if mode == "test":
            self.manual_seed(0)
        a = torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        b = 100 * torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        return {"a": a, "b": b}

    @property
    def state_encoding(self) -> torch.Tensor:
        """Return parameters to add to state vectors"""
        return torch.cat([self.a, self.b / 100], -1)

    def generate_init_x(self) -> torch.Tensor:
        x = torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        return x

    def generate_init_state(self) -> torch.Tensor:
        x = torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        return torch.cat([x, self.state_encoding], -1)

    def cost(self, s: torch.Tensor) -> torch.Tensor:
        """Evaluate Rosenbrock

        Args:
            s: [n_problems, self.dim]
        Returns:
            [n_problems] costs
        """
        return torch.sum(
            self.b * (s[:, 1:] - s[:, :-1] ** 2.0) ** 2.0 + (self.a - s[:, :-1]) ** 2.0, dim=-1
        )

    def update(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return s + a


class Dixon(Problem):  # Global minimum is 0 at (1, +-1/sqrt(2)) for a=1, b=2, KEEPING PARAMETER RANDOMZIATION, NO DOMAIN BOUNDING
    x_dim = 2

    def __init__(self, dim=2, n_problems=256, device="cpu", params={}):
        """
        Initialize random Dixon-Price functions.

        Args:
            dim: int
            a: [n_problems, 1]
            b: [n_problems, 1]
        """
        super().__init__(device)
        self.dim = dim
        self.n_problems = n_problems
        self.set_params(**params)

    def set_params(self, a=None, b=None):
        self.a = a
        self.b = b

    def generate_params(self, mode="train"):
        if mode == "test":
            self.manual_seed(0)
        a = torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        b = 2 * torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        return {"a": a, "b": b}

    @property
    def state_encoding(self) -> torch.Tensor:
        """Return parameters to add to state vectors"""
        return torch.cat([self.a, self.b / 2], -1)

    def generate_init_x(self) -> torch.Tensor:
        x = torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        #x = torch.clamp(x, min=-10.0, max=10.0)
        #x = torch.rand(self.n_problems, self.dim, device=self.device, generator=self.generator) * 20 - 10
        return x

    def generate_init_state(self) -> torch.Tensor:
        x = torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        #x = torch.clamp(x, min=-10.0, max=10.0)
        #x = torch.rand(self.n_problems, self.dim, device=self.device, generator=self.generator) * 20 - 10
        return torch.cat([x, self.state_encoding], -1)

    def cost(self, s: torch.Tensor) -> torch.Tensor:
        """Evaluate Rosenbrock

        Args:
            s: [n_problems, self.dim]
        Returns:
            [n_problems] costs
        """
        return torch.sum(
            (s[:, :-1] - self.a) ** 2.0 + 2 * (self.b * (s[:, 1:]) ** 2 - s[:, :-1]) ** 2.0, dim=-1
        )

    def update(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return s + a
        #return torch.clamp(s + a, min=-10.0, max=10.0)

    

class Ackley(Problem):  # Global minimum is 0 at (0,0), KEEPING PARAMETER RANDOMZIATION, YES DOMAIN BOUNDING
    x_dim = 2

    def __init__(self, dim=2, n_problems=256, device="cpu", params={}):
        """
        Initialize random Ackley functions.

        Args:
            dim: int
            a: [n_problems, 1]
            b: [n_problems, 1]
        """
        super().__init__(device)
        self.dim = dim
        self.n_problems = n_problems
        self.set_params(**params)

    def set_params(self, a=None, b=None, c=None):
        self.a = a
        self.b = b
        self.c = c

    def generate_params(self, mode="train"):
        if mode == "test":
            self.manual_seed(0)
        
        a = 20 * torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        b = 0.2 * torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        c = 2 * math.pi * torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)

        #a = 20.0 * torch.ones(self.n_problems, 1, device=self.device)
        #b = 0.2 * torch.ones(self.n_problems, 1, device=self.device)
        #c = 2 * math.pi * torch.ones(self.n_problems, 1, device=self.device)

        return {"a": a, "b": b, "c": c}

    @property
    def state_encoding(self) -> torch.Tensor:
        """Return parameters to add to state vectors"""
        return torch.cat([self.a / 20, self.b / 0.2, self.c / (2 * math.pi)], -1)

    def generate_init_x(self) -> torch.Tensor:
        x = 32.768 / 2 * torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        x = torch.clamp(x, min=-32.768, max=32.768)
        #x = torch.rand(self.n_problems, self.dim, device=self.device, generator=self.generator) * 65.536 - 32.768
        return x

    def generate_init_state(self) -> torch.Tensor:
        x = 32.768 / 2 * torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        x = torch.clamp(x, min=-32.768, max=32.768)
        #x = torch.rand(self.n_problems, self.dim, device=self.device, generator=self.generator) * 65.536 - 32.768
        return torch.cat([x, self.state_encoding], -1)

    def cost(self, s: torch.Tensor) -> torch.Tensor:
        """Evaluate Rosenbrock

        Args:
            s: [n_problems, self.dim]
        Returns:
            [n_problems] costs
        """
        return torch.sum(
            - self.a * torch.exp(- self.b * torch.sqrt(1/2 * (s[:, 1:] ** 2.0 + s[:, :-1] ** 2.0))) 
            - torch.exp(1/2 * (torch.cos(self.c * s[:, 1:]) + torch.cos(self.c * s[:, :-1]))) + self.a + math.exp(1), dim=-1
        )

    def update(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        #return s + a
        return torch.clamp(s + a, min=-32.768, max=32.768)


class Eggholder(Problem):  # Global minimum is -959.6407 at (512,404.2319), NO PARAMETER RANDOMZIATION, YES DOMAIN BOUNDING
    x_dim = 2

    def __init__(self, dim=2, n_problems=256, device="cpu", params={}):
        """
        Initialize random Rosenbrock functions.

        Args:
            dim: int
            a: [n_problems, 1]
            b: [n_problems, 1]
        """
        super().__init__(device)
        self.dim = dim
        self.n_problems = n_problems
        self.set_params(**params)

    def set_params(self, a=None, b=None):
        self.a = a

    def generate_params(self, mode="train"):
        if mode == "test":
            self.manual_seed(0)
        #a = torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        #b = 100 * torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        a = 47 * torch.ones(self.n_problems, 1, device=self.device)
        return {"a": a}

    @property
    def state_encoding(self) -> torch.Tensor:
        """Return parameters to add to state vectors"""
        return torch.cat([self.a], -1)

    def generate_init_x(self) -> torch.Tensor:
        x = 512.0 * torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        x = torch.clamp(x, min=-512.0, max=512.0)
        #x = torch.rand(self.n_problems, self.dim, device=self.device, generator=self.generator) * 1024.0 - 512.0
        return x

    def generate_init_state(self) -> torch.Tensor:
        x = 512.0 * torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        x = torch.clamp(x, min=-512.0, max=512.0)
        #x = torch.rand(self.n_problems, self.dim, device=self.device, generator=self.generator) * 1024.0 - 512.0
        return torch.cat([x, self.state_encoding], -1)

    def cost(self, s: torch.Tensor) -> torch.Tensor:
        """Evaluate Eggholder

        Args:
            s: [n_problems, self.dim]
        Returns:
            [n_problems] costs
        """
        x = s[:, :-1]
        y = s[:, 1:]
        term1 = -(y + 47) * torch.sin(torch.sqrt(torch.abs(x / 2 + y + 47)))
        term2 = -x * torch.sin(torch.sqrt(torch.abs(x - (y + 47))))
        #return term1 + term2
        return torch.sum(
            -(s[:, 1:] + 47) * torch.sin(torch.sqrt(torch.abs(s[:, :-1] / 2 + s[:, 1:] + 47))) - s[:, :-1] * torch.sin(torch.sqrt(torch.abs(s[:, :-1] - (s[:, 1:] + 47)))), dim=-1
        )

    def update(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return torch.clamp(s + a, min=-512.0, max=512.0)


class Dropwave(Problem):  # Global minimum is -1 at (0,0), NO PARAMETER RANDOMZIATION, YES DOMAIN BOUNDING
    x_dim = 2

    def __init__(self, dim=2, n_problems=256, device="cpu", params={}):
        """
        Initialize random Rosenbrock functions.

        Args:
            dim: int
            a: [n_problems, 1]
            b: [n_problems, 1]
        """
        super().__init__(device)
        self.dim = dim
        self.n_problems = n_problems
        self.set_params(**params)

    def set_params(self, a=None, b=None):
        self.a = a

    def generate_params(self, mode="train"):
        if mode == "test":
            self.manual_seed(0)
        #a = torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        #b = 100 * torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        a = 12 * torch.ones(self.n_problems, 1, device=self.device)
        return {"a": a}

    @property
    def state_encoding(self) -> torch.Tensor:
        """Return parameters to add to state vectors"""
        return torch.cat([self.a], -1)

    def generate_init_x(self) -> torch.Tensor:
        x = 5.12 / 2 * torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        x = torch.clamp(x, min=-5.12, max=5.12)
        #x = torch.rand(self.n_problems, self.dim, device=self.device, generator=self.generator) * 1024.0 - 512.0
        return x

    def generate_init_state(self) -> torch.Tensor:
        x = 5.12 / 2 * torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        x = torch.clamp(x, min=-5.12, max=5.12)
        #x = torch.rand(self.n_problems, self.dim, device=self.device, generator=self.generator) * 1024.0 - 512.0
        return torch.cat([x, self.state_encoding], -1)

    def cost(self, s: torch.Tensor) -> torch.Tensor:
        """Evaluate Eggholder

        Args:
            s: [n_problems, self.dim]
        Returns:
            [n_problems] costs
        """
        x = s[:, :-1]
        y = s[:, 1:]
        term1 = 1 + torch.cos(12 * torch.sqrt(x**2 + y**2))
        term2 = 0.5 * (x**2 + y**2) + 2
        #return torch.sum(- term1 / term2)
        return torch.sum(
            -(1.0 + torch.cos(12.0 * torch.sqrt(s[:, :-1] ** 2.0 + s[:, 1:] ** 2.0)))/(0.5 * (s[:, :-1] ** 2.0 + s[:, 1:] ** 2.0) + 2.0), dim=-1
        )

    def update(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return torch.clamp(s + a, min=-5.12, max=5.12)


# V1
'''
class LennardJones(Problem):
    x_dim = 3  # Assuming 3D positions (x, y, z)

    def __init__(self, dim=3, n_problems=256, device="cpu", params={}):
        """
        Initialize random Lennard-Jones potential problems.

        Args:
            dim: int
            sigma: [n_problems, 1]
            epsilon: [n_problems, 1]
        """
        super().__init__(device)
        self.dim = dim
        self.n_problems = n_problems
        self.set_params(**params)

    def set_params(self, sigma=None, epsilon=None):
        self.sigma = sigma
        self.epsilon = epsilon

    def generate_params(self, mode="train"):
        if mode == "test":
            self.manual_seed(0)
        sigma = torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        epsilon = torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        return {"sigma": sigma, "epsilon": epsilon}

    @property
    def state_encoding(self) -> torch.Tensor:
        """Return parameters to add to state vectors"""
        return torch.cat([self.sigma, self.epsilon], -1)

    def generate_init_x(self) -> torch.Tensor:
        x = torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        return x

    def generate_init_state(self) -> torch.Tensor:
        x = torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        return torch.cat([x, self.state_encoding], -1)

    def cost(self, s: torch.Tensor) -> torch.Tensor:
        """
        Evaluate Lennard-Jones potential for the given state.

        Args:
            s: [n_problems, self.dim]
        Returns:
            [n_problems] costs
        """
        # Split s into positions (dim) and parameters (sigma, epsilon)
        positions = s[:, :self.dim]
        sigma = self.sigma
        epsilon = self.epsilon
        
        # Compute pairwise distances between positions (assuming n_problems = number of atom pairs)
        r = torch.norm(positions[:, None, :] - positions[:, :, None], dim=-1)
        epsilon_r = 1e-8
        r = torch.clamp(r, min=epsilon_r)
        
        # Lennard-Jones potential: V(r) = 4 * epsilon * [(sigma / r)^12 - (sigma / r)^6]
        lj_potential = 4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)
        lj_potential = torch.clamp(lj_potential, min=-1e6, max=1e6)

        # Sum over all pairs for each problem
        return torch.sum(lj_potential, dim=-1)

    def update(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """
        Update positions of atoms given action.
        
        Args:
            s: [n_problems, self.dim + 2] state vectors including positions and params
            a: [n_problems, self.dim] actions (changes in position)
        Returns:
            Updated state tensor [n_problems, self.dim + 2]
        """
        #new_positions = s[:, :self.dim] + a
        #return torch.cat([new_positions, self.state_encoding], -1)
        return s + a
'''

# V2 WORKS
'''
class LennardJones(Problem):  # Minimum for 2 particles is -epsilon at r = 2^(1/6)*sigma
    x_dim = 3  # Assuming 3D positions (x, y, z)

    def __init__(self, dim=3, n_problems=256, device="cpu", params={}):
        super().__init__(device)
        self.dim = dim
        self.n_problems = n_problems
        self.set_params(**params)

    def set_params(self, sigma=None, epsilon=None):
        self.sigma = sigma
        self.epsilon = epsilon

    def generate_params(self, mode="train"):
        if mode == "test":
            self.manual_seed(0)
        #sigma = torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        #epsilon = torch.rand(self.n_problems, 1, device=self.device, generator=self.generator)
        sigma = torch.ones(self.n_problems).unsqueeze(-1)
        epsilon = torch.ones(self.n_problems).unsqueeze(-1)
        return {"sigma": sigma, "epsilon": epsilon}

    @property
    def state_encoding(self) -> torch.Tensor:
        return torch.cat([self.sigma, self.epsilon], -1)

    def generate_init_x(self) -> torch.Tensor:
        x = torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        return x

    def generate_init_state(self) -> torch.Tensor:
        x = torch.randn(self.n_problems, self.dim, device=self.device, generator=self.generator)
        return torch.cat([x, self.state_encoding], -1)

    def cost(self, s: torch.Tensor) -> torch.Tensor:
        positions = s[:, :self.dim]
        #print(positions.shape)
        sigma = self.sigma
        epsilon = self.epsilon
        
        # Compute pairwise distances
        r = torch.norm(positions[:, None, :] - positions[:, :, None], dim=-1)
        #print(r.shape, "r shape")
        
        # Add epsilon to avoid division by zero
        epsilon_r = 1e-8
        r = torch.clamp(r, min=epsilon_r)
        
        # Set diagonal (self-distances) to infinity
        #r = r + torch.eye(r.size(0), device=r.device) * float('inf')
        
        # Lennard-Jones potential
        lj_potential = 4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)
        #lj_potential = torch.clamp(lj_potential, min=-1e6, max=1e6)
        #print(lj_potential.shape, "lj_potential shape")
        
        # Sum over all pairs for each problem
        #print(torch.sum(lj_potential, dim=-1).shape, "torch.sum(lj_potential, dim=-1) shape")
        return torch.sum(lj_potential, dim=-1)

    def update(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return s + a
'''






'''
# Multiple Particles
class LennardJones(Problem):
    x_dim = 3  # Assuming 3D positions (x, y, z)

    def __init__(self, dim=3, n_problems=256, n_particles=2, device="cpu", params={}):
        """
        Initialize random Lennard-Jones potential problems with multiple particles.

        Args:
            n_particles: int, number of particles per problem.
            dim: int, dimension of space (typically 3 for 3D).
            sigma: [n_problems, n_particles, 1]
            epsilon: [n_problems, n_particles, 1]
        """
        super().__init__(device)
        self.dim = dim
        self.n_particles = n_particles
        self.n_problems = n_problems
        self.set_params(**params)

    def set_params(self, sigma=None, epsilon=None):
        self.sigma = sigma
        self.epsilon = epsilon

    def generate_params(self, mode="train"):
        if mode == "test":
            self.manual_seed(0)
        #sigma = torch.rand(self.n_problems, self.n_particles, 1, device=self.device, generator=self.generator)
        #epsilon = torch.rand(self.n_problems, self.n_particles, 1, device=self.device, generator=self.generator)
        sigma = torch.ones(self.n_problems).unsqueeze(-1)
        epsilon = torch.ones(self.n_problems).unsqueeze(-1)
        return {"sigma": sigma, "epsilon": epsilon}

    @property
    def state_encoding(self) -> torch.Tensor:
        """Return parameters to add to state vectors."""
        return torch.cat([self.sigma, self.epsilon], -1)

    def generate_init_x(self) -> torch.Tensor:
        """
        Generate initial positions of particles.
        """
        x = torch.randn(self.n_problems, self.n_particles * self.dim, device=self.device, generator=self.generator)
        return x

    def generate_init_state(self) -> torch.Tensor:
        """
        Generate initial state of the system (positions + parameters).
        """
        x = torch.randn(self.n_problems, self.n_particles * self.dim, device=self.device, generator=self.generator)
        print(x.shape, "init x shape")
        return torch.cat([x, self.state_encoding], -1)

    def cost(self, s: torch.Tensor) -> torch.Tensor:
        """
        Evaluate Lennard-Jones potential for multiple particles.
        
        Args:
            s: [n_problems, n_particles * dim] flattened positions of particles.
        Returns:
            [n_problems] costs (sum of potential energy between all pairs).
        """
        # Extract flattened positions (s[:, :self.n_particles * self.dim])
        positions_flat = s[:, :self.n_particles * self.dim]

        # Reshape positions to [n_problems, n_particles, dim]
        positions = positions_flat.view(self.n_problems, self.n_particles, self.dim)
        sigma = self.sigma
        epsilon = self.epsilon

        # Compute pairwise distances between particles for each problem
        #pdist = torch.nn.PairwiseDistance(p=2)
        #r = pdist(positions[:, :, None, :], positions[:, None, :, :])
        r = torch.norm(positions[:, :, None, :] - positions[:, None, :, :], dim=-1)

        # Exclude the diagonal (distances of particles with themselves)
        r[r == 0] = float('inf')
        #print(positions.shape, "positions shape")
        #print(positions, "positions")
        #print(r.shape, "r shape")
        #print(r, "r")

        # Lennard-Jones potential: V(r) = 4 * epsilon * [(sigma / r)^12 - (sigma / r)^6]
        lj_potential = 4 * epsilon[:, :, None] * ((sigma[:, :, None] / r) ** 12 - (sigma[:, :, None] / r) ** 6)
        #print(lj_potential.shape, "lj potential shape")
        #print(lj_potential, "lj potential")
        #print(torch.sum(lj_potential, dim=(-2, -1)) / 2, "lj potential sum")

        # Sum over all unique pairs (each pair appears twice, so divide by 2)
        return torch.sum(lj_potential, dim=(-2, -1)) / 2


    def update(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """
        Update positions of particles given actions.

        Args:
            s: [n_problems, n_particles, self.dim] state vectors including positions.
            a: [n_problems, n_particles, self.dim] actions (changes in position).
        Returns:
            Updated state tensor [n_problems, n_particles, self.dim + 2].
        """
        #new_positions = s[:, :self.n_particles * self.dim] + a
        #print(s.shape)
        #return s + a
        #return torch.cat([new_positions, self.state_encoding], -1)

        # Extract positions and parameters from the state
        positions = s[:, :self.n_particles * self.dim]  # Shape: [n_problems, n_particles * dim]
        parameters = s[:, self.n_particles * self.dim:]  # Shape: [n_problems, 2]
        
        # Update positions with the action
        new_positions = positions + a  # Shape: [n_problems, n_particles * dim]
        
        # Concatenate updated positions with unchanged parameters
        new_state = torch.cat([new_positions, parameters], dim=-1)  # Shape: [n_problems, n_particles * dim + 2]
        
        return new_state
'''

class LennardJones(Problem):
    x_dim = 3  # Assuming 3D positions (x, y, z)

    def __init__(self, dim=3, n_problems=256, n_particles=2, device="cpu", params={}):
        """
        Initialize random Lennard-Jones potential problems with multiple particles.
        """
        super().__init__(device)
        self.dim = dim
        self.n_particles = n_particles
        self.n_problems = n_problems
        # Generate and set parameters
        generated_params = self.generate_params()
        self.set_params(**generated_params)

    def set_params(self, sigma=None, epsilon=None):
        self.sigma = sigma
        self.epsilon = epsilon

    def generate_params(self, mode="train"):
        if mode == "test":
            self.manual_seed(0)
        sigma = torch.ones(self.n_problems, 1, device=self.device)
        epsilon = torch.ones(self.n_problems, 1, device=self.device)
        return {"sigma": sigma, "epsilon": epsilon}

    @property
    def state_encoding(self) -> torch.Tensor:
        """Return parameters to add to state vectors."""
        return torch.cat([self.sigma, self.epsilon], dim=-1)

    def generate_init_x(self) -> torch.Tensor:
        """
        Generate initial positions of particles.
        """
        x = torch.randn(self.n_problems, self.n_particles * self.dim, device=self.device, generator=self.generator)
        return x

    def generate_init_state(self) -> torch.Tensor:
        """
        Generate initial state of the system (positions + parameters).
        """
        x = torch.randn(self.n_problems, self.n_particles * self.dim, device=self.device, generator=self.generator)
        return torch.cat([x, self.state_encoding], dim=-1)

    def cost(self, s: torch.Tensor) -> torch.Tensor:
        """
        Evaluate Lennard-Jones potential for multiple particles.
        """
        # Extract positions
        positions_flat = s[:, :self.n_particles * self.dim]
        positions = positions_flat.view(self.n_problems, self.n_particles, self.dim)
        sigma = self.sigma.view(self.n_problems, 1, 1)
        epsilon = self.epsilon.view(self.n_problems, 1, 1)

        # Compute pairwise squared distances
        delta = positions[:, :, None, :] - positions[:, None, :, :]
        r2 = torch.sum(delta ** 2, dim=-1)

        # Avoid division by zero by setting diagonal to infinity
        mask = torch.eye(self.n_particles, device=self.device).bool()
        r2.masked_fill_(mask[None, :, :], float('inf'))

        # Compute inverse powers for Lennard-Jones potential
        inv_r2 = 1.0 / r2
        inv_r6 = inv_r2 ** 3
        inv_r12 = inv_r6 ** 2

        # Compute Lennard-Jones potential
        lj_potential = 4 * epsilon * (sigma ** 12 * inv_r12 - sigma ** 6 * inv_r6)

        # Sum over all unique pairs
        total_potential = torch.sum(lj_potential, dim=(-2, -1)) / 2
        return total_potential

    def update(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """
        Update positions of particles given actions.
        """
        positions = s[:, :self.n_particles * self.dim]
        new_positions = positions + a
        # Parameters remain unchanged
        parameters = s[:, self.n_particles * self.dim:]
        return torch.cat([new_positions, parameters], dim=-1)



class Knapsack(Problem):
    x_dim = 1

    def __init__(
        self,
        dim: int = 50,
        n_problems: int = 256,
        device: str = "cpu",
        params: Dict[str, torch.Tensor] = {},
    ) -> None:
        """Weights, values and states: 2D [batch size, num_items]"""
        super().__init__(device)
        self.dim = dim
        self.n_problems = n_problems
        params["capacity"] = params["capacity"] * torch.ones((self.n_problems, 1))
        self.set_params(**params)

    def set_params(
        self,
        weights: torch.Tensor = None,
        values: torch.Tensor = None,
        capacity: torch.Tensor = None,
    ):
        self.weights = weights
        self.values = values
        self.capacity = capacity

    def generate_params(self, mode: str = "train") -> Dict[str, torch.Tensor]:
        if mode == "test":
            self.manual_seed(0)
        v = torch.rand(self.n_problems, self.dim, device=self.device, generator=self.generator)
        w = torch.rand(self.n_problems, self.dim, device=self.device, generator=self.generator)
        if self.capacity is not None:
            c = self.capacity
        else:
            c = (
                self.dim
                * (
                    1
                    + torch.rand((self.n_problems, 1), device=self.device, generator=self.generator)
                )
                / 8
            )
        return {"values": v, "weights": w, "capacity": c}

    @property
    def state_encoding(self) -> torch.Tensor:
        """
        Returns:
            [batch_size, dim, 2] tensor
        """
        ones = torch.ones((self.dim,), device=self.device)
        capacity = self.capacity * ones / self.dim
        return torch.stack([self.weights, self.values, capacity], -1)

    def generate_init_x(self) -> torch.Tensor:
        x = torch.zeros((self.n_problems, self.dim, 1), device=self.device)
        return x

    def generate_init_state(self) -> torch.Tensor:
        x = self.generate_init_x()
        return torch.cat([x, self.state_encoding], -1)

    def cost(self, s: torch.Tensor) -> torch.Tensor:
        v = torch.sum(self.values * s[..., 0], -1)
        w = torch.sum(self.weights * s[..., 0], -1)
        return -v * (w < self.capacity[..., 0])

    def update(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Computes XOR function (N.B. bitwise ops don't work on floats)"""
        return ((s > 0.5) ^ (a > 0.5)).float()


class BinPacking(Problem):
    x_dim = 1

    def __init__(
        self,
        dim: int = 50,
        n_problems: int = 256,
        device: str = "cpu",
        params: Dict[str, torch.Tensor] = {},
    ):
        """Initialize BinPacking.

        Args:
            dim: num items
            n_problems: batch size
            params: {'weight': torch.Tensor}
        """
        super().__init__(device)
        self.dim = dim
        self.n_problems = n_problems
        self.set_params(**params)

    def set_params(self, weights: torch.Tensor = None):
        """Set params.

        Args:
            weights: [batch size, dim]
        """
        self.weights = weights
        self.capacity = 1

    def generate_params(self, mode: str = "train") -> Dict[str, torch.Tensor]:
        """Generate random weights in [0,1). Capacity taken to be 1.

        Returns:
            weights [num problems]
        """
        # WLOG capacity taken to be 1
        if mode == "test":
            torch.manual_seed(0)
        w = torch.rand(self.n_problems, self.dim, device=self.device, generator=self.generator)
        return {"weights": w}

    def cost(self, s: torch.Tensor):
        """Compute bin-packing objective (lower is better)

        K = num occupied bins

        Args:
            s: [batch size, dim (item)]
        """
        x = s[..., 0].long()

        # Num occupied bins
        volumes = self.get_bin_volume(x)
        occupied = (volumes > 0).float()
        overflowed = (volumes > 1).float()

        K = torch.sum(occupied, -1)
        overflowed = (torch.sum(overflowed, -1) > 0.5).float()

        # If overflowed set to max vol
        return overflowed * self.dim + (1 - overflowed) * K

    def update(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Take bin assignment vector and update

        e.g. [1,5,2,3] x [0,2,0,0] -> [1,2,2,3]
        """
        idx, src = a[:, 0], a[:, 1]
        x = torch.scatter(s[..., 0], -1, idx[:, None], src[:, None].float())

        return x[..., None]

    @property
    def state_encoding(self) -> torch.Tensor:
        return self.weights[..., None]

    def to_state(self, x: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
        batch_size, problem_dim, _ = x.shape
        # Get weight of each item
        w = self.weights.unsqueeze(2)
        # Get the free capacity of each bin
        wb = self.get_bin_volume(x[..., 0])
        free_capacity = (1 - wb).unsqueeze(2)
        # Concatenate all features
        temp = repeat_to(temp, free_capacity)
        state = torch.cat((x, w, free_capacity, temp), dim=-1)
        return state

    def generate_init_x(self) -> torch.Tensor:
        """State encoding has dims

        [state enc] = [batch size, num items, concat]
        """
        x = torch.arange(self.dim, device=self.device) * torch.ones(
            (self.n_problems, 1), device=self.device
        )
        return x[..., None]

    def generate_init_state(self) -> torch.Tensor:
        """State encoding has dims

        [state enc] = [batch size, num items, concat]
        """
        x = self.generate_init_x()
        return torch.cat([x, self.state_encoding], -1)

    def get_bin_volume(self, x: torch.Tensor) -> torch.Tensor:
        """Volume in each bin

        Args:
            x: [..., items] each element indexes into a bin
        Returns:
            [..., 1, bins] tensor
        """
        volumes = torch.zeros(x.shape, device=self.device).float()
        volumes.scatter_add_(-1, x.long(), self.weights)
        return volumes

    def get_item_weight(self, item: torch.Tensor) -> torch.Tensor:
        """Weight of item

        Args:
            item: [...]
        Returns:
            [...] tensor
        """
        # return torch.sum(item * self.weights, -1)
        return self.weights[torch.arange(len(item)), item]

    def get_item_bin_volume(self, x: torch.Tensor) -> torch.Tensor:
        """Volume of the bin the current item is in

        Args:
            X: [..., items, bins]
        Returns:
            [..., items, 1] tensor
        """
        volumes = self.get_bin_volume(x)
        return torch.gather(volumes, -1, x.long())


class TSP(Problem):
    x_dim = 1

    def __init__(self, dim: int = 50, n_problems: int = 256, device: str = "cpu", params: str = {}):
        """Initialize TSP.

        Args:
            dim: num items
            n_problems: batch size
            params: {'weight': torch.Tensor}
        """
        super().__init__(device)
        self.dim = dim
        self.n_problems = n_problems
        self.set_params(**params)

    def set_params(self, coords: torch.Tensor = None) -> None:
        """Set params.

        Args:
            coords: [batch size, dim, 2]
        """
        self.coords = coords

    def generate_params(self, mode: str = "train") -> Dict[str, torch.Tensor]:
        """Generate random coordinates in the unit square.

        Returns:
            coords [batch size, num problems, 2]
        """
        if mode == "test":
            self.manual_seed(0)
        coords = torch.rand(
            self.n_problems, self.dim, 2, device=self.device, generator=self.generator
        )
        return {"coords": coords}

    def cost(self, s: torch.Tensor) -> torch.Tensor:
        """Compute Euclidean tour lengths from city permutations

        Args:
            s: [batch size, dim]
        """
        # Edge lengths
        edge_lengths = self.get_edge_lengths_in_tour(s)
        return torch.sum(edge_lengths, -1)

    def update(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Silly city swap for now

        Args:
            s: perm vector [batch size, coords]
            a: cities to swap ([batch size], [batch size])
        """
        return self.two_opt(s[..., 0], a)[..., None]

    def two_opt(self, x: torch.Tensor, a: torch.Tensor):
        """Swap cities a[0] <-> a[1].

        Args:
            s: perm vector [batch size, coords]
            a: cities to swap ([batch size], [batch size])
        """
        # Two-opt moves invert a section of a tour. If we cut a tour into
        # segments a and b then we can choose to invert either a or b. Due
        # to the linear representation of a tour, we choose always to invert
        # the segment that is stored contiguously.
        l = torch.minimum(a[:, 0], a[:, 1])
        r = torch.maximum(a[:, 0], a[:, 1])
        ones = torch.ones((self.n_problems, 1), dtype=torch.long, device=self.device)
        fidx = torch.arange(self.dim, device=self.device) * ones
        # Reversed indices
        offset = l + r - 1
        ridx = torch.arange(0, -self.dim, -1, device=self.device) + offset[:, None]
        # Set flipped section to all True
        flip = torch.ge(fidx, l[:, None]) * torch.lt(fidx, r[:, None])
        # Set indices to replace flipped section with
        idx = (~flip) * fidx + flip * ridx
        # Perform 2-opt move
        return torch.gather(x, 1, idx)

    @property
    def state_encoding(self) -> torch.Tensor:
        return self.coords

    def get_coords(self, s: torch.Tensor) -> torch.Tensor:
        """Get coords from tour permutation."""
        permutation = s[..., None].expand_as(self.coords).long()
        return self.coords.gather(1, permutation)

    def generate_init_x(self) -> torch.Tensor:
        perm = torch.cat(
            [
                torch.randperm(self.dim, device=self.device, generator=self.generator).view(1, -1)
                for _ in range(self.n_problems)
            ],
            dim=0,
        ).to(self.device)
        return perm[..., None]

    def generate_init_state(self) -> torch.Tensor:
        """State encoding has dims

        [state enc] = [batch size, num items, concat]
        """
        perm = self.generate_init_x()
        return torch.cat([perm, self.state_encoding], -1)

    def get_edge_offsets_in_tour(self, s: torch.Tensor) -> torch.Tensor:
        """Compute vector to right city in tour

        Args:
            s: [batch size, dim]
        Returns:
            [batch size, dim, 2]
        """
        # Gather dataset in order of tour
        d = self.get_coords(s[..., 0])
        d_roll = torch.roll(d, -1, 1)
        # Edge lengths
        return d_roll - d

    def get_edge_lengths_in_tour(self, s: torch.Tensor) -> torch.Tensor:
        """Compute distance to right city in tour

        Args:
            s: [batch size, dim, 1]
        Returns:
            [batch size, dim]
        """
        # Edge offsets
        offset = self.get_edge_offsets_in_tour(s)
        # Edge lengths
        return torch.sqrt(torch.sum(offset**2, -1))

    def get_neighbors_in_tour(self, s: torch.Tensor) -> torch.Tensor:
        """Return distances to neighbors in tour.

        Args:
            s: [batch size, dim, 1] vector
        """
        right_distance = self.get_edge_lengths_in_tour(s)
        left_distance = torch.roll(right_distance, 1, 1)
        return torch.stack([right_distance, left_distance], -1)
