# Copyright (c) 2023 Qualcomm Technologies, Inc.
# All Rights Reserved.

import os
import random
import gc
import torch.multiprocessing as mp

import sys
import resource
sys.path.append("/Users/iamdaone/Desktop/RL Based SA/")
#sys.path.append("/Users/dlian/Documents/Neural-SA/RL-Based-SA/")

import hydra
import numpy as np
import torch 
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR
from tqdm import tqdm

from neuralsa.configs import NeuralSAExperiment
from neuralsa.model import (
    BinPackingActor,
    BinPackingCritic,
    KnapsackActor,
    KnapsackCritic,
    TSPActor,
    TSPCritic,
    RosenNet,
    RosenActor,
    RosenCritic
)
from neuralsa.problem import TSP, BinPacking, Knapsack, Rosenbrock, Dixon, Ackley, Eggholder, Dropwave, LennardJones
from neuralsa.sa import sa, sa_continuous
from neuralsa.training import EvolutionStrategies
from neuralsa.training.ppo import ppo, ppo_continuous
from neuralsa.training.replay import Replay

import platform
print("Python Version: ", platform.python_version())

# For reproducibility on GPU
torch.backends.cudnn.deterministic = True

#torch.set_num_threads(1)
#torch.set_num_interop_threads(1)

# Get the number of threads used for intra-op parallelism
intra_op_threads = torch.get_num_threads()
print(f"PyTorch is using {intra_op_threads} threads for intra-op parallelism.")

# Get the number of threads used for inter-op parallelism
interop_threads = torch.get_num_interop_threads()
print(f"PyTorch is using {interop_threads} threads for inter-op parallelism.")


def create_folder(dirname):
    if not os.path.exists(dirname):
        os.makedirs(dirname)
        print(f"Created: {dirname}")

def set_memory_limits():
    import resource
    
    # Get the current soft and hard limits
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    
    # Set a new soft limit, but don't exceed the hard limit
    new_soft_limit = min(int(1e10), hard)
    
    try:
        resource.setrlimit(resource.RLIMIT_AS, (new_soft_limit, hard))
    except ValueError:
        print(f"Warning: Unable to set memory limit. Current soft limit: {soft}, hard limit: {hard}")
    
    # ... rest of the function ...

'''
def memory_limit_half():
    """Limit max memory usage to half."""
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    # Convert KiB to bytes, and divide in two to half
    resource.setrlimit(resource.RLIMIT_AS, (int(get_memory() * 1024 / 2), hard))

def get_memory():
    with open('/proc/meminfo', 'r') as mem:
        free_memory = 0
        for i in mem:
            sline = i.split()
            if str(sline[0]) in ('MemFree:', 'Buffers:', 'Cached:'):
                free_memory += int(sline[1])
    return free_memory  # KiB
'''

def train_es(actor, problem, init_x, es, cfg):
    with torch.no_grad():
        es.zero_updates()
        for _ in range(es.population):
            es.perturb(antithetic=True)

            # Run SA and compute the loss
            results = sa(actor, problem, init_x, cfg, replay=None, baseline=False, greedy=False)
            loss = torch.mean(results[cfg.training.reward])
            es.collect(loss)

        es.step(reshape_fitness=True)

    return torch.mean(torch.tensor(es.objective))


def train_ppo(actor, critic, actor_opt, critic_opt, problem, init_x, cfg):
    # Create replay to store transitions
    replay = Replay(cfg.sa.outer_steps * cfg.sa.inner_steps)
    # Run SA and collect transitions
    sa(actor, problem, init_x, cfg, replay=replay, baseline=False, greedy=False)
    # Optimize the policy with PPO
    ppo(actor, critic, replay, actor_opt, critic_opt, cfg)

def train_continuous_ppo(actor, critic, actor_opt, critic_opt, problem, init_x, cfg):
    # Create replay to store transitions
    replay = Replay(cfg.sa.outer_steps * cfg.sa.inner_steps)
    # Run SA and collect transitions
    sa_continuous(actor, problem, init_x, cfg, replay=replay, baseline=False, greedy=False)
    # Optimize the policy with PPO
    ppo_continuous(actor, critic, replay, actor_opt, critic_opt, cfg)

cs = ConfigStore.instance()
# Registering the Config class with the name 'config'.
cs.store(name="base_config", node=NeuralSAExperiment, group="experiment")


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: NeuralSAExperiment) -> None:
    if torch.backends.mps.is_available():
        cfg.device = "mps:0"
        print("Running on Apple MPS.")
    if "cuda" in cfg.device and not torch.cuda.is_available():
        cfg.device = "cpu"
        print("CUDA device not found. Running on cpu.")
    #else:
    #    print("Running on CUDA.")

    # Define temperature decay parameter as a function of the number of steps
    alpha = np.log(cfg.sa.stop_temp) - np.log(cfg.sa.init_temp)
    cfg.sa.alpha = np.exp(alpha / cfg.sa.outer_steps).item()

    print(OmegaConf.to_yaml(cfg))

    # Set seeds
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    # Set Problem and Networks
    if cfg.problem == "knapsack":
        problem = Knapsack(
            cfg.problem_dim, cfg.n_problems, device=cfg.device, params={"capacity": cfg.capacity}
        )
        actor = KnapsackActor(cfg.embed_dim, 7, device=cfg.device)
        critic = KnapsackCritic(cfg.embed_dim, 7, device=cfg.device)
    elif cfg.problem == "binpacking":
        problem = BinPacking(cfg.problem_dim, cfg.n_problems, device=cfg.device)
        actor = BinPackingActor(cfg.embed_dim, 6, device=cfg.device)
        critic = BinPackingCritic(cfg.embed_dim, 6, device=cfg.device)
    elif cfg.problem == "tsp":
        problem = TSP(cfg.problem_dim, cfg.n_problems, device=cfg.device)
        actor = TSPActor(cfg.embed_dim, device=cfg.device)
        critic = TSPCritic(cfg.embed_dim, device=cfg.device)
    elif cfg.problem == "rosenbrock":
        problem = Rosenbrock(cfg.problem_dim, cfg.n_problems, device=cfg.device)
        actor = RosenActor(cfg.problem_dim, cfg.embed_dim, 5, device=cfg.device)
        critic = RosenCritic(cfg.problem_dim, cfg.embed_dim, 5, device=cfg.device)
    elif cfg.problem == "dixon":
        problem = Dixon(cfg.problem_dim, cfg.n_problems, device=cfg.device)
        actor = RosenActor(cfg.problem_dim, cfg.embed_dim, 5, device=cfg.device)
        critic = RosenCritic(cfg.problem_dim, cfg.embed_dim, 5, device=cfg.device)
    elif cfg.problem == "ackley":
        problem = Ackley(cfg.problem_dim, cfg.n_problems, device=cfg.device)
        actor = RosenActor(cfg.problem_dim, cfg.embed_dim, 5, device=cfg.device)
        critic = RosenCritic(cfg.problem_dim, cfg.embed_dim, 5, device=cfg.device)
    elif cfg.problem == "eggholder":
        problem = Eggholder(cfg.problem_dim, cfg.n_problems, device=cfg.device)
        actor = RosenActor(cfg.problem_dim, cfg.embed_dim, 5, device=cfg.device)
        critic = RosenCritic(cfg.problem_dim, cfg.embed_dim, 5, device=cfg.device)
    elif cfg.problem == "dropwave":
        problem = Dropwave(cfg.problem_dim, cfg.n_problems, device=cfg.device)
        actor = RosenActor(cfg.problem_dim, cfg.embed_dim, 5, device=cfg.device)
        critic = RosenCritic(cfg.problem_dim, cfg.embed_dim, 5, device=cfg.device)
    elif cfg.problem == "lennardjones":
        problem = LennardJones(cfg.problem_dim, cfg.n_problems, device=cfg.device)
        actor = RosenActor(cfg.problem_dim, cfg.embed_dim, 6, device=cfg.device)
        critic = RosenCritic(cfg.problem_dim, cfg.embed_dim, 6, device=cfg.device)
    else:
        raise ValueError("Invalid problem name.")

    # Set problem seed
    problem.manual_seed(cfg.seed)

    # If using PPO, initialize optimisers and replay
    if cfg.training.method == "ppo":
        actor_opt = torch.optim.Adam(
            actor.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay
        )
        critic_opt = torch.optim.Adam(
            critic.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay
        )
    elif cfg.training.method == "es":
        # Optimization specs
        optimizer = SGD(actor.parameters(), lr=cfg.training.lr, momentum=cfg.training.momentum)
        es = EvolutionStrategies(optimizer, cfg.training.stddev, cfg.training.population)
        milestones = [int(cfg.training.n_epochs * m) for m in cfg.training.milestones]
        scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    else:
        raise ValueError("Invalid training method.")

    losses = []
    log = open("Loss Log", "w")


    with tqdm(range(cfg.training.n_epochs)) as t:
        for i in t:
            # Create random instances
            params = problem.generate_params()
            params = {k: v.to(cfg.device) for k, v in params.items()}
            problem.set_params(**params)
            # Find initial solutions
            init_x = problem.generate_init_x()
            actor.manual_seed(cfg.seed)

            # Training loop
            if cfg.training.method == "ppo":
                if cfg.problem == "rosenbrock" or cfg.problem == "dixon" or cfg.problem == "ackley" or cfg.problem == "eggholder" or cfg.problem == "dropwave" or cfg.problem == "lennardjones":
                    train_continuous_ppo(actor, critic, actor_opt, critic_opt, problem, init_x, cfg)
                else:
                    train_ppo(actor, critic, actor_opt, critic_opt, problem, init_x, cfg)
            elif cfg.training.method == "es":
                train_es(actor, problem, init_x, es, cfg)
                scheduler.step()

            # Rerun trained model
            if cfg.problem == "rosenbrock" or cfg.problem == "dixon" or cfg.problem == "ackley" or cfg.problem == "eggholder" or cfg.problem == "dropwave" or cfg.problem == "lennardjones":
                train_out = sa_continuous(actor, problem, init_x, cfg, replay=None, baseline=False, greedy=False)
            else:
                train_out = sa(actor, problem, init_x, cfg, replay=None, baseline=False, greedy=False)
            train_loss = torch.mean(train_out["min_cost"])

            t.set_description(f"Training loss: {train_loss:.4f}")
            losses.append(train_loss)

            log = open("Loss Log", "a")
            log.write(f"Epoch: {i} \n")
            log.write(f"Training loss: {train_loss:.4f} \n")
            #log.write(f"Training loss logged: {torch.log(train_loss):.4f} \n")
            log.close()

            path = os.path.join(os.getcwd(), "models")
            name = cfg.problem + str(cfg.problem_dim) + "-" + cfg.training.method + ".pt"
            create_folder(path)
            torch.save(actor.state_dict(), os.path.join(path, name))


if __name__ == "__main__":
    main()
