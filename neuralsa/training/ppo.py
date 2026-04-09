# Copyright (c) 2023 Qualcomm Technologies, Inc.
# All Rights Reserved.

from typing import Tuple
import numpy as np
import torch
from omegaconf import DictConfig
from torch import nn
from torch.optim import Optimizer
from neuralsa.model import SAModel
from neuralsa.training.replay import Replay, Transition

def ppo(
    actor: SAModel,
    critic: nn.Module,
    replay: Replay,
    actor_opt: Optimizer,
    critic_opt: Optimizer,
    cfg: DictConfig,
    criterion=torch.nn.MSELoss(),
) -> Tuple[float, float]:
    """
    Optimises the actor and the critic in PPO for 'ppo_epochs' epochs using the transitions
    recorded in 'replay'.

    Parameters
    ----------
    actor, critic: nn.Module
    replay: Replay object (see replay.py)
    actor_opt, critic_opt: torch.optim
    cfg: OmegaConf DictConfig
        Config containing PPO hyperparameters (see below).
    criterion: torch loss
        Loss function for the critic.

    Returns
    -------
    actor_loss, critic_loss
    """

    # PPO hyper-parameters
    ppo_epochs = cfg.training.ppo_epochs
    trace_decay = cfg.training.trace_decay
    eps_clip = cfg.training.eps_clip
    n_problems = cfg.n_problems
    device = cfg.device

    actor.train()
    critic.train()

    # Get transitions
    with torch.no_grad():
        transitions = replay.memory
        nt = len(transitions)
        batch = Transition(*zip(*transitions))
        
        old_log_probs = torch.stack(batch.old_log_probs).unsqueeze(-1)
        state_values = torch.stack([critic(s) for s in batch.state]).unsqueeze(-1)
        next_state_values = torch.stack([critic(ns.detach()) for ns in batch.next_state]).unsqueeze(-1)

        rewards_to_go = torch.zeros((nt, n_problems, 1), device=device, dtype=torch.float32)
        advantages = torch.zeros((nt, n_problems, 1), device=device, dtype=torch.float32)
        discounted_reward = torch.zeros((n_problems, 1), device=device)
        advantage = torch.zeros((n_problems, 1), device=device)

        for i, reward, gamma in zip(
            reversed(np.arange(len(transitions))), reversed(batch.reward), reversed(batch.gamma)
        ):
            if gamma == 0:
                discounted_reward = torch.zeros((n_problems, 1), device=device)
                advantage = torch.zeros((n_problems, 1), device=device)
            discounted_reward = reward + (gamma * discounted_reward)
            td_error = reward + gamma * next_state_values[i, ...] - state_values[i, ...]
            advantage = td_error + gamma * trace_decay * advantage
            rewards_to_go[i, ...] = discounted_reward
            advantages[i, ...] = advantage
        
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    actor_loss, critic_loss = None, None
    state = list(batch.state)
    action = torch.stack(batch.action).detach().view(nt, n_problems, -1)

    for _ in range(ppo_epochs):
        actor_opt.zero_grad()
        critic_opt.zero_grad()
        if nt > 1:
            perm = np.arange(nt)
            np.random.shuffle(perm)
            perm = torch.LongTensor(perm).to(device)
            state = [state[int(i)].clone() for i in perm]
            action = action[perm, :].clone()
            rewards_to_go = rewards_to_go[perm, :].clone()
            advantages = advantages[perm, :].clone()
            old_log_probs = old_log_probs[perm, :].clone()

            for j in range(nt):
                batch_state = state[j]
                batch_action = action[j]
                batch_advantages = advantages[j].squeeze(-1)
                batch_rewards_to_go = rewards_to_go[j].squeeze(-1)
                batch_old_log_probs = old_log_probs[j].squeeze(-1)

                batch_state_values = critic(batch_state)
                batch_log_probs = actor.evaluate(batch_state, batch_action)

                critic_loss = 0.5 * criterion(
                    batch_state_values.squeeze(), batch_rewards_to_go.detach()
                )

                ratios = torch.exp(batch_log_probs - batch_old_log_probs.detach())
                surr1 = ratios * batch_advantages.detach()
                surr2 = torch.clamp(ratios, 1 - eps_clip, 1 + eps_clip) * batch_advantages.detach()
                actor_loss = -torch.min(surr1, surr2).mean()

                actor_loss.backward()
                critic_loss.backward()
                actor_opt.step()
                critic_opt.step()

    return actor_loss.item(), critic_loss.item()



# From original lstm
def ppo_continuous(
    actor: SAModel,
    critic: nn.Module,
    replay: Replay,
    actor_opt: Optimizer,
    critic_opt: Optimizer,
    cfg: DictConfig,
    criterion=torch.nn.MSELoss(),
) -> Tuple[float, float]:
    """
    Optimises the actor and the critic in PPO for 'ppo_epochs' epochs using the transitions
    recorded in 'replay'.

    Parameters
    ----------
    actor, critic: nn.Module
    replay: Replay object (see replay.py)
    actor_opt, critic_opt: torch.optim
    cfg: OmegaConf DictConfig
        Config containing PPO hyperparameters (see below).
    criterion: torch loss
        Loss function for the critic.

    Returns
    -------
    actor_loss, critic_loss
    """

    # PPO hyper-parameters
    ppo_epochs = cfg.training.ppo_epochs
    trace_decay = cfg.training.trace_decay
    eps_clip = cfg.training.eps_clip
    batch_size = cfg.training.batch_size
    n_problems = cfg.n_problems
    problem_dim = cfg.problem_dim
    device = cfg.device

    actor.train()
    critic.train()
    # Get transitions
    with torch.no_grad():
        transitions = replay.memory
        nt = len(transitions)
        # Gather transition information into tensors
        batch = Transition(*zip(*transitions))

        old_log_probs = torch.stack(batch.old_log_probs).view(nt, n_problems, -1)

        state_values = torch.stack([critic(s.detach()) for s in batch.state])
        next_state_values = torch.stack([critic(ns.detach()) for ns in batch.next_state])

        # Get rewards and advantage estimate
        rewards_to_go = torch.zeros((nt, n_problems, 1), device=device, dtype=torch.float32)
        advantages = torch.zeros((nt, n_problems, 1), device=device, dtype=torch.float32)
        discounted_reward = torch.zeros((n_problems, 1), device=device)
        advantage = torch.zeros((n_problems, 1), device=device)

        # Loop through the batch transitions starting from the end of the episode
        # Compute discounted rewards, and advantage using td error

        for i, reward, gamma in zip(
            reversed(np.arange(len(transitions))), reversed(batch.reward), reversed(batch.gamma)
        ):
            if gamma == 0:
                discounted_reward = torch.zeros((n_problems, 1), device=device)
                advantage = torch.zeros((n_problems, 1), device=device)
            discounted_reward = reward + (gamma * discounted_reward)
            td_error = reward + gamma * next_state_values[i, ...] - state_values[i, ...] # TODO: CHANGE CRITIC SO THAT ITS OUTPUT DIMESION IS [256,1] NOT [256,2], IT SHOULD ONLY OUTPUT ONE VALUE FOR THE STATE NOT 2 FOR EACH COORDINATE
            advantage = td_error + gamma * trace_decay * advantage
            rewards_to_go[i, ...] = discounted_reward
            advantages[i, ...] = advantage
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        # Normalize rewards_to_go
        #rewards_to_go = rewards_to_go - rewards_to_go.mean() / (rewards_to_go.std() + 1e-8)


    advantages = advantages.view(nt, n_problems, -1)

    rewards_to_go = rewards_to_go.view(nt, n_problems, -1)

    actor_loss, critic_loss = None, None

    state = list(batch.state)
    action = torch.stack(batch.action).detach().view(nt, n_problems, -1)

    for _ in range(ppo_epochs):
        #print(_, "ppo _")
        actor_opt.zero_grad()
        critic_opt.zero_grad()
        if nt > 1:  # Avoid instabilities
            # Shuffle the trajectory, good for training
            perm = np.arange(nt)
            np.random.shuffle(perm)
            perm = torch.LongTensor(perm).to(device)

            #state = state[perm, :].clone()
            state = [state[int(i)].clone() for i in perm]
            action = action[perm, :].clone()
            # Clamp action
            #action = torch.clamp(action, min=-10, max=10)  # Adjust limits based on problem

            
            #state = [state[int(i)].clone() for i in perm]
            #action = [action[int(i)].clone() for i in perm]

            #rewards_to_go = rewards_to_go[perm, :].clone()
            rewards_to_go = rewards_to_go[perm, :, :].clone()
            advantages = advantages[perm, :].clone()
            old_log_probs = old_log_probs[perm, :].clone()

            # Run batch optimization
            #for j in range(nt * n_problems, 0, -batch_size):
            
            for j in range(nt):
                #print(j, "j")
                #print(nt, "nt")
                #print(n_problems, "n_problems")
                #print(batch_size, "batch_size")
                batch_end = min(j + batch_size, nt)
                batch_idx = np.arange(j, batch_end)

                batch_state_full = state[j]
                batch_action = action[j]

                batch_advantages = advantages[j].squeeze(-1)
                batch_rewards_to_go = rewards_to_go[j].squeeze(-1)
                batch_old_log_probs = old_log_probs[j].squeeze(-1)

                # Evaluate the critic
                batch_state_values = critic(batch_state_full.detach())
                
                # Evaluate the actor
                batch_log_probs = actor.actor_evaluate(batch_state_full.detach(), batch_action.detach())
                
                # Compute critic loss
                critic_loss = 0.5 * criterion(
                    batch_state_values.squeeze(), batch_rewards_to_go.detach()
                )

                # Compute actor loss
                ratios = torch.exp(batch_log_probs - batch_old_log_probs.detach())
                surr1 = ratios * batch_advantages.unsqueeze(-1).detach()
                surr2 = torch.clamp(ratios, 1 - eps_clip, 1 + eps_clip) * batch_advantages.unsqueeze(-1).detach()
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # Optimize
                actor_loss.backward()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=0.5)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=0.5)
                actor_opt.step()
                critic_opt.step()

    return actor_loss.item(), critic_loss.item()

