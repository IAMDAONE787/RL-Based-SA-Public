# Copyright (c) 2023 Qualcomm Technologies, Inc.
# All Rights Reserved.


from typing import Dict

import torch
from omegaconf import DictConfig

from neuralsa.model import SAModel
from neuralsa.problem import Problem
from neuralsa.training.replay import Replay
from neuralsa.utils import extend_to


def p_accept(gain: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
    """
    Compute acceptance probability, at temperature temp, of a move leading
    to a change in the energy function of 'gain'.
    """
    return torch.minimum(torch.exp(gain / temp), torch.ones_like(gain))


def sa(
    actor: SAModel,
    problem: Problem,
    init_x: torch.Tensor,
    cfg: DictConfig,
    baseline: bool = False,
    random_std: float = 0.2,
    greedy: bool = False,
    record_state: bool = False,
    replay: Replay = None,
) -> Dict[str, torch.Tensor]:
    """
    Runs Simulated Annealing (SA) optimisation.

    Parameters
    ----------
    actor: SAModel (nn.Module)
        The network used to compute the proposal distribution.
    problem: Problem object (see problem.py)
        The problem to be optimised.
    init_x: torch tensor
        An initial solution to the problem.
    cfg: OmegaConf DictConfig
        Dictionary containing SA hyperparameters.
    baseline: boolean
        If True, actions are sampled from a uniform proposal distribution.
        If False, actions are sampled from the proposal distribution defined by 'actor'.
    random_std: float
        The standard deviation of the proposal distribution (only used for Rosenbrock's function).
    greedy: boolean
        If True, actor will pick the most likely action.
        If False, actor will sample from the proposal distribution.
    record_state: boolean
        If True, save partial results (states, distributions).
    replay: Replay object

    Returns
    -------
    best_x: torch tensor
        Best solution found during the optimisation.
    min_cost: torch tensor
        Minimum solution found during the optimisation.
    primal: torch tensor
        The primal loss (sum of minimum costs over the optimisation process).
    n_acc, n_rej: torch tensor
        Number of accepted (rejected) moves.
    distributions: torch tensor
        The proposal distribution at each point of the optimisation process.
    states: torch tensor
        The states observed during the optimisation.
    acceptance: torch tensor
        Whether each move is accepted or rejected.
    costs: torch tensor
        The costs observed during the optimisation.
    """
    device = init_x.device

    # Init SA cfg
    temp = torch.tensor([cfg.sa.init_temp], device=device)
    next_temp = temp
    alpha = cfg.sa.alpha

    # Init archive
    best_x = x = init_x
    min_cost = problem.cost(best_x)
    primal = min_cost
    first_cost = cost = min_cost
    n_acc, n_rej = 0, 0
    distributions, states, actions = [], [], []
    acceptance = []
    costs = [min_cost]
    reward = None

    # Map initial solution to state
    state = problem.to_state(x, temp).to(device)
    next_state = state
    #print(state.shape)

    # Loops through the different temperatures in the optimization.
    for _ in range(cfg.sa.outer_steps):
        # Try a number of actions at each temperature.
        for j in range(cfg.sa.inner_steps):
            if record_state:
                states.append(state)

            # Evaluate the actor and sample an action.
            if baseline:
                action, old_log_probs = actor.baseline_sample(
                    state, random_std=random_std, problem=problem
                )
            else:
                action, old_log_probs = actor.sample(state, greedy=greedy)
            if record_state:
                logits = actor.get_logits(state, action)
                distributions.append(logits)
                actions.append(action)

            # Compute proposal
            x, spec, _ = problem.from_state(state)
            proposal = problem.update(x, action)

            # Compute gain
            proposal_cost = problem.cost(proposal)
            gain = cost - proposal_cost

            # Accept--reject step
            p_acceptance = p_accept(gain, temp)
            u = torch.rand(p_acceptance.shape, device=device)
            accept = 1 * (u < p_acceptance)
            realized_gain = gain * accept

            # Records
            n_acc += accept
            n_rej += 1 - accept
            if record_state:
                acceptance.append(accept)

            # Update state and cost
            cost = accept * proposal_cost + (1 - accept) * cost
            accept = extend_to(accept, x)
            next_x = accept * proposal + (1 - accept) * x

            # Update archive
            if record_state:
                costs.append(cost)
            new_best = 1 * (cost < min_cost)
            new_best = extend_to(new_best, x)
            best_x = new_best * x + (1 - new_best) * best_x
            min_cost = torch.minimum(cost, min_cost)
            primal = primal + min_cost

            # Cool down if we completed the inner steps
            if j == cfg.sa.inner_steps - 1:
                next_temp = temp * alpha
            else:
                next_temp = temp
            # Compute next state
            next_state = problem.to_state(next_x, next_temp)

            # Compute reward (only relevant when training with PPO)
            if cfg.training.method == "ppo":
                if cfg.training.reward == "immediate":
                    # Rewards are given by the immediate change in the energy function
                    reward = realized_gain.unsqueeze(1)
                elif cfg.training.reward == "min_cost":
                    # Rewards are given by the minimum cost found
                    reward = -min_cost.view(-1, 1)
                elif cfg.training.reward == "primal":
                    # Rewards are given by the sum of minimum costs over the optimisation process
                    reward = -primal.view(-1, 1)
                else:
                    raise NotImplementedError

            if replay is not None:
                replay.push(state, action, next_state, reward, old_log_probs, cfg.training.gamma)

        # Reset state and temperature
        state = next_state.clone()
        temp = next_temp

    # Negative gain
    ngain = -(first_cost - cost)

    # If a Replay object is given, we update the last transition with gamma=0 (final state).
    if replay is not None:
        if len(replay) > 0:
            last_transition = replay.pop()
            replay.push(*(list(last_transition[:-1]) + [0.0]))

    return {
        "best_x": best_x,
        "min_cost": min_cost,
        "primal": primal,
        "ngain": ngain,
        "n_acc": n_acc,
        "n_rej": n_rej,
        "distributions": distributions,
        "states": states,
        "actions": actions,
        "acceptance": acceptance,
        "costs": costs,
    }



def sa_continuous(
    actor: SAModel,
    problem: Problem,
    init_x: torch.Tensor,
    cfg: DictConfig,
    baseline: bool = False,
    random_std: float = 0.2,
    greedy: bool = False,
    record_state: bool = False,
    replay: Replay = None,
) -> Dict[str, torch.Tensor]:
    device = init_x.device

    # Init SA cfg
    temp = torch.tensor([cfg.sa.init_temp], device=device)
    next_temp = temp
    alpha = cfg.sa.alpha

    # Init archive
    best_x = x = init_x
    min_cost = problem.cost(best_x)
    primal = min_cost
    first_cost = cost = min_cost
    n_acc, n_rej = 0, 0
    distributions, states, actions = [], [], []
    acceptance = []
    costs = [min_cost]
    reward = None

    # Map initial solution to state
    state = problem.to_state_rosenbrock(x, temp).to(device)
    next_state = state
    #print(state.shape)

    # Loops through the different temperatures in the optimization.
    for outer_steps in range(cfg.sa.outer_steps):
        # Try a number of actions at each temperature.
        for j in range(cfg.sa.inner_steps):
            if record_state:
                states.append(state)

            # Evaluate the actor and sample an action.
            if baseline:
                action, old_log_probs = actor.baseline_sample(
                    state, temp
                )
            else:
                action, old_log_probs = actor.actor_sample(state, temp, greedy=greedy)

            if record_state:
                logits = actor.actor_evaluate(state, action, temp)
                distributions.append(logits)
                actions.append(action)

            # Compute proposal
            if cfg.problem == "lennardjones":
                x, spec, _ = problem.from_state_lj(state)
            else:
                x, spec, _ = problem.from_state(state)
            proposal = problem.update(x, action)

            # Compute gain
            #print(proposal.shape, "proposal shape")
            proposal_cost = problem.cost(proposal)
            gain = cost - proposal_cost

            # Accept--reject step
            p_acceptance = p_accept(gain, temp)
            u = torch.rand(p_acceptance.shape, device=device)
            accept = 1 * (u < p_acceptance).float()
            #print((u < p_acceptance).float())
            realized_gain = gain * accept

            # Records
            n_acc += accept
            n_rej += 1 - accept
            if record_state:
                acceptance.append(accept)

            # Update state and cost
            cost = accept * proposal_cost + (1 - accept) * cost
            accept = extend_to(accept, x)
            next_x = accept * proposal + (1 - accept) * x

            # Update archive
            if record_state:
                costs.append(cost)
            new_best = 1 * (cost < min_cost)
            new_best = extend_to(new_best, x)
            best_x = new_best * x + (1 - new_best) * best_x
            min_cost = torch.minimum(cost, min_cost)
            primal = primal + min_cost

            # Cool down if we completed the inner steps
            if j == cfg.sa.inner_steps - 1:
                next_temp = temp * alpha
            else:
                next_temp = temp
            # Compute next state
            next_state = problem.to_state_rosenbrock(next_x, next_temp)
            #print(next_x.shape, "next x shape")
            #print(next_temp.shape, "next temp shape")
            #print(next_state.shape, "next state shape")

            # Compute reward (only relevant when training with PPO)
            if cfg.training.method == "ppo":
                if cfg.training.reward == "immediate":
                    # Rewards are given by the immediate change in the energy function
                    reward = realized_gain.unsqueeze(1)
                elif cfg.training.reward == "min_cost":
                    # Rewards are given by the minimum cost found
                    reward = -min_cost.view(-1, 1)
                elif cfg.training.reward == "primal":
                    # Rewards are given by the sum of minimum costs over the optimisation process
                    reward = -primal.view(-1, 1)
                else:
                    raise NotImplementedError

            if replay is not None:
                #print(state.shape, "state shape in replay")
                replay.push(state, action, next_state, reward, old_log_probs, cfg.training.gamma)
            
            '''
            total_iterations = outer_steps * cfg.sa.inner_steps + j + 1
            if total_iterations % 100 == 0:
                acceptance_ratio = accepted_moves / total_moves
                #print(total_iterations, "total_iterations")
                #print(acceptance_ratio, "acceptance_ratio")
                #print(acceptance_ratio.mean())
                #print(accepted_moves, "accepted_moves")
                #print(total_moves, "total_moves")
                #print(acceptance_ratio > 0.1)
                accepted_moves = torch.zeros(accepted_moves.shape, device=device)
                total_moves = torch.zeros(total_moves.shape, device=device)
            '''

        # Reset state and temperature
        #print(state.shape, "before next state shape")
        state = next_state.clone()
        #print(state.shape, "state after next_state shape")
        temp = next_temp

    # Negative gain
    ngain = -(first_cost - cost)

    # If a Replay object is given, we update the last transition with gamma=0 (final state).
    if replay is not None:
        if len(replay) > 0:
            last_transition = replay.pop()
            replay.push(*(list(last_transition[:-1]) + [0.0]))

    return {
        "best_x": best_x,
        "min_cost": min_cost,
        "primal": primal,
        "ngain": ngain,
        "n_acc": n_acc,
        "n_rej": n_rej,
        "distributions": distributions,
        "states": states,
        "actions": actions,
        "acceptance": acceptance,
        "costs": costs,
    }

# V1
'''
def adaptive_sa(
    actor: SAModel,
    problem: Problem,
    init_x: torch.Tensor,
    cfg: DictConfig,
    baseline: bool = False,
    random_std: float = 0.2,
    greedy: bool = False,
    record_state: bool = False,
    replay: Replay = None,
) -> Dict[str, torch.Tensor]:
    """
    Runs Adaptive Simulated Annealing (ASA) optimisation.

    Parameters
    ----------
    actor: SAModel (nn.Module)
        The network used to compute the proposal distribution.
    problem: Problem object (see problem.py)
        The problem to be optimised.
    init_x: torch tensor
        An initial solution to the problem.
    cfg: OmegaConf DictConfig
        Dictionary containing ASA hyperparameters.
    baseline: boolean
        If True, actions are sampled from a uniform proposal distribution.
        If False, actions are sampled from the proposal distribution defined by 'actor'.
    random_std: float
        The standard deviation of the proposal distribution (only used for Rosenbrock's function).
    greedy: boolean
        If True, actor will pick the most likely action.
        If False, actor will sample from the proposal distribution.
    record_state: boolean
        If True, save partial results (states, distributions).
    replay: Replay object

    Returns
    -------
    best_x: torch tensor
        Best solution found during the optimisation.
    min_cost: torch tensor
        Minimum solution found during the optimisation.
    primal: torch tensor
        The primal loss (sum of minimum costs over the optimisation process).
    n_acc, n_rej: torch tensor
        Number of accepted (rejected) moves.
    distributions: torch tensor
        The proposal distribution at each point of the optimisation process.
    states: torch tensor
        The states observed during the optimisation.
    acceptance: torch tensor
        Whether each move is accepted or rejected.
    costs: torch tensor
        The costs observed during the optimisation.
    """
    device = init_x.device

    # Init ASA config
    temp = torch.tensor([cfg.asa.init_temp], device=device)
    alpha = cfg.asa.alpha
    adapt_threshold = cfg.asa.adapt_threshold

    # Init archive
    best_x = x = init_x
    min_cost = problem.cost(best_x)
    primal = min_cost
    first_cost = cost = min_cost
    n_acc, n_rej = 0, 0
    distributions, states, actions = [], [], []
    acceptance = []
    costs = [min_cost]

    # Map initial solution to state
    state = problem.to_state(x, temp).to(device)
    next_state = state

    # Adaptive temperature variables
    stagnation_counter = 0
    previous_cost = min_cost

    for _ in range(cfg.asa.outer_steps):
        for j in range(cfg.asa.inner_steps):
            if record_state:
                states.append(state)

            # Sample action
            if baseline:
                action, old_log_probs = actor.baseline_sample(
                    state, random_std=random_std, problem=problem
                )
            else:
                action, old_log_probs = actor.sample(state, greedy=greedy)

            if record_state:
                logits = actor.get_logits(state, action)
                distributions.append(logits)
                actions.append(action)

            # Compute proposal
            x, spec, _ = problem.from_state(state)
            proposal = problem.update(x, action)

            # Compute gain
            proposal_cost = problem.cost(proposal)
            gain = cost - proposal_cost

            # Accept-reject step
            p_acceptance = p_accept(gain, temp)
            u = torch.rand(p_acceptance.shape, device=device)
            accept = 1 * (u < p_acceptance)
            realized_gain = gain * accept

            # Records
            n_acc += accept
            n_rej += 1 - accept
            if record_state:
                acceptance.append(accept)

            # Update cost and state
            cost = accept * proposal_cost + (1 - accept) * cost
            accept = extend_to(accept, x)
            next_x = accept * proposal + (1 - accept) * x

            if record_state:
                costs.append(cost)

            # Update the best solution
            new_best = 1 * (cost < min_cost)
            new_best = extend_to(new_best, x)
            best_x = new_best * x + (1 - new_best) * best_x
            min_cost = torch.minimum(cost, min_cost)
            primal = primal + min_cost

            # Adapt temperature if progress stagnates
            #if previous_cost - min_cost < adapt_threshold:
            if torch.any(previous_cost - min_cost < adapt_threshold):
                stagnation_counter += 1
            else:
                stagnation_counter = 0
            previous_cost = min_cost

            # Adapt temperature based on stagnation
            if stagnation_counter > cfg.asa.stagnation_steps:
                temp = temp * alpha  # Faster cooling
                stagnation_counter = 0

            next_state = problem.to_state(next_x, temp)

            # Compute reward (only relevant when training with PPO)
            if cfg.training.method == "ppo":
                if cfg.training.reward == "immediate":
                    # Rewards are given by the immediate change in the energy function
                    reward = realized_gain.unsqueeze(1)
                elif cfg.training.reward == "min_cost":
                    # Rewards are given by the minimum cost found
                    reward = -min_cost.view(-1, 1)
                elif cfg.training.reward == "primal":
                    # Rewards are given by the sum of minimum costs over the optimisation process
                    reward = -primal.view(-1, 1)
                else:
                    raise NotImplementedError


            if replay is not None:
                #reward = -min_cost.view(-1, 1)  # Reward can be based on different strategies
                replay.push(state, action, next_state, reward, old_log_probs, cfg.training.gamma)

        state = next_state.clone()

    ngain = -(first_cost - cost)

    if replay is not None and len(replay) > 0:
        last_transition = replay.pop()
        replay.push(*(list(last_transition[:-1]) + [0.0]))

    return {
        "best_x": best_x,
        "min_cost": min_cost,
        "primal": primal,
        "ngain": ngain,
        "n_acc": n_acc,
        "n_rej": n_rej,
        "distributions": distributions,
        "states": states,
        "actions": actions,
        "acceptance": acceptance,
        "costs": costs,
    }
'''


# Min-cost multi-dim update
'''
def adaptive_sa(
    actor: SAModel,
    problem: Problem,
    init_x: torch.Tensor,
    cfg: DictConfig,
    baseline: bool = False,
    random_std: float = 0.2,
    greedy: bool = False,
    record_state: bool = False,
    replay: Replay = None,
) -> Dict[str, torch.Tensor]:
    """
    Runs Adaptive Simulated Annealing (ASA) optimisation.

    Parameters
    ----------
    actor: SAModel (nn.Module)
        The network used to compute the proposal distribution.
    problem: Problem object (see problem.py)
        The problem to be optimised.
    init_x: torch tensor
        An initial solution to the problem.
    cfg: OmegaConf DictConfig
        Dictionary containing ASA hyperparameters.
    baseline: boolean
        If True, actions are sampled from a uniform proposal distribution.
        If False, actions are sampled from the proposal distribution defined by 'actor'.
    random_std: float
        The standard deviation of the proposal distribution (only used for Rosenbrock's function).
    greedy: boolean
        If True, actor will pick the most likely action.
        If False, actor will sample from the proposal distribution.
    record_state: boolean
        If True, save partial results (states, distributions).
    replay: Replay object

    Returns
    -------
    best_x: torch tensor
        Best solution found during the optimisation.
    min_cost: torch tensor
        Minimum solution found during the optimisation.
    primal: torch tensor
        The primal loss (sum of minimum costs over the optimisation process).
    n_acc, n_rej: torch tensor
        Number of accepted (rejected) moves.
    distributions: list of torch tensors
        The proposal distributions at each point of the optimisation process.
    states: list of torch tensors
        The states observed during the optimisation.
    actions: list of torch tensors
        The actions taken during the optimisation.
    acceptance: list of torch tensors
        Whether each move is accepted or rejected.
    costs: list of floats
        The mean costs observed during the optimisation.
    """
    device = init_x.device

    # Initialize ASA configuration
    batch_size = init_x.size(0)
    temp = torch.full((batch_size,), cfg.asa.init_temp, device=device)
    alpha = cfg.asa.alpha
    adapt_threshold = cfg.asa.adapt_threshold
    min_temp = cfg.asa.min_temp

    # Initialize variables
    best_x = x = init_x
    min_cost = problem.cost(best_x)  # min_cost is a batch tensor
    primal = min_cost.mean()          # Primal uses the mean across the batch
    first_cost = cost = min_cost
    n_acc, n_rej = 0, 0
    distributions, states, actions = [], [], []
    acceptance = []
    costs = [min_cost.mean().item()]  # Track mean cost across the batch

    # Map initial solution to state
    temp_state = temp.unsqueeze(-1)  # Ensure temp has the correct shape
    state = problem.to_state(x, temp_state).to(device)
    next_state = state

    # Adaptive temperature variables
    stagnation_counter = torch.zeros(batch_size, device=device)
    previous_cost = min_cost.clone()

    for _ in range(cfg.asa.outer_steps):
        for j in range(cfg.asa.inner_steps):
            if record_state:
                states.append(state.clone())

            # Sample action
            if baseline:
                action, old_log_probs = actor.baseline_sample(
                    state, random_std=random_std, problem=problem
                )
            else:
                action, old_log_probs = actor.sample(state, greedy=greedy)

            if record_state:
                logits = actor.get_logits(state, action)
                distributions.append(logits.clone())
                actions.append(action.clone())

            # Compute proposal
            x, spec, _ = problem.from_state(state)
            proposal = problem.update(x, action)

            # Compute gain
            proposal_cost = problem.cost(proposal)
            gain = cost - proposal_cost

            # Accept-reject step
            p_acceptance = p_accept(gain, temp)
            u = torch.rand(p_acceptance.shape, device=device)
            accept = (u < p_acceptance).float()
            realized_gain = gain * accept

            # Records
            n_acc += accept.sum().item()
            n_rej += accept.numel() - accept.sum().item()

            if record_state:
                acceptance.append(accept.clone())

            # Update cost and state
            cost = accept * proposal_cost + (1 - accept) * cost
            accept_ext = extend_to(accept, x)
            next_x = accept_ext * proposal + (1 - accept_ext) * x

            if record_state:
                costs.append(cost.mean().item())

            # Update the best solution
            new_best = (cost < min_cost).float()
            new_best_ext = extend_to(new_best, x)
            best_x = new_best_ext * x + (1 - new_best_ext) * best_x
            min_cost = torch.minimum(cost, min_cost)
            primal += min_cost.mean()

            # Adapt temperature if progress stagnates
            improved = (previous_cost - min_cost) >= adapt_threshold
            stagnation_counter = torch.where(
                improved,
                torch.zeros_like(stagnation_counter),
                stagnation_counter + 1
            )

            # Adapt temperature based on stagnation per solution
            temp = torch.where(
                stagnation_counter > cfg.asa.stagnation_steps,
                temp * alpha,
                temp
            )

            # Reset stagnation counters where temperature was adapted
            stagnation_counter = torch.where(
                stagnation_counter > cfg.asa.stagnation_steps,
                torch.zeros_like(stagnation_counter),
                stagnation_counter
            )

            # Optional: Clamp temperature to prevent it from becoming too small
            #if min_temp is not None:
            #    temp = torch.clamp(temp, min=min_temp)

            previous_cost = min_cost.clone()

            # Update state
            temp_state = temp.unsqueeze(-1)
            next_state = problem.to_state(next_x, temp_state)

            # Compute reward (only relevant when training with PPO)
            if cfg.training.method == "ppo":
                if cfg.training.reward == "immediate":
                    # Rewards are given by the immediate change in the energy function
                    reward = realized_gain.unsqueeze(1)
                elif cfg.training.reward == "min_cost":
                    # Rewards are given by the minimum cost found
                    reward = -min_cost.view(-1, 1)
                elif cfg.training.reward == "primal":
                    # Rewards are given by the sum of minimum costs over the optimisation process
                    reward = -primal.view(-1, 1)
                else:
                    raise NotImplementedError

                if replay is not None:
                    replay.push(state, action, next_state, reward, old_log_probs, cfg.training.gamma)

            # Prepare for next iteration
            state = next_state.clone()
            x = next_x.clone()

    ngain = -(first_cost - cost)  # ngain is a batch tensor

    # If a Replay object is given, we update the last transition with gamma=0 (final state).
    if replay is not None and len(replay) > 0:
        last_transition = replay.pop()
        replay.push(*(list(last_transition[:-1]) + [0.0]))

    return {
        "best_x": best_x,
        "min_cost": min_cost,
        "primal": primal,
        "ngain": ngain,
        "n_acc": n_acc,
        "n_rej": n_rej,
        "distributions": distributions,
        "states": states,
        "actions": actions,
        "acceptance": acceptance,
        "costs": costs,
    }
'''

# with target acceptance ratio
def adaptive_sa(
    actor: SAModel,
    problem: Problem,
    init_x: torch.Tensor,
    cfg: DictConfig,
    baseline: bool = False,
    random_std: float = 0.2,
    greedy: bool = False,
    record_state: bool = False,
    replay: Replay = None,
) -> Dict[str, torch.Tensor]:
    """
    Runs Adaptive Simulated Annealing (ASA) optimisation using acceptance ratio.
    """
    device = init_x.device

    # Initialize variables
    batch_size = init_x.size(0)
    temp = torch.full((batch_size,), cfg.asa.init_temp, device=device)
    min_temp = cfg.asa.min_temp
    max_temp = cfg.asa.max_temp
    window_size = cfg.asa.window_size
    target_acceptance_ratio = cfg.asa.target_acceptance_ratio
    adjustment_rate = cfg.asa.adjustment_rate

    best_x = x = init_x
    min_cost = problem.cost(best_x)
    primal = min_cost.mean()
    first_cost = cost = min_cost
    n_acc, n_rej = 0, 0
    distributions, states, actions = [], [], []
    acceptance = []
    costs = [min_cost.mean().item()]

    # Map initial solution to state
    temp_state = temp.unsqueeze(-1)
    state = problem.to_state(x, temp_state).to(device)

    # Initialize acceptance counters
    accepted_moves = torch.zeros(batch_size, device=device)
    total_moves = torch.zeros(batch_size, device=device)

    for outer_step in range(cfg.asa.outer_steps):
        for j in range(cfg.asa.inner_steps):
            #print(temp)
            if record_state:
                states.append(state.clone())

            # Sample action
            if baseline:
                action, old_log_probs = actor.baseline_sample(
                    state, random_std=random_std, problem=problem
                )
            else:
                action, old_log_probs = actor.sample(state, greedy=greedy)

            if record_state:
                logits = actor.get_logits(state, action)
                distributions.append(logits.clone())
                actions.append(action.clone())

            # Compute proposal
            x, spec, _ = problem.from_state(state)
            proposal = problem.update(x, action)

            # Compute gain
            proposal_cost = problem.cost(proposal)
            gain = cost - proposal_cost

            # Accept-reject step
            p_acceptance = p_accept(gain, temp)
            u = torch.rand(p_acceptance.shape, device=device)
            accept = (u < p_acceptance).float()
            realized_gain = gain * accept

            # Records
            n_acc += accept.sum().item()
            n_rej += accept.numel() - accept.sum().item()
            accepted_moves += accept
            total_moves += 1

            if record_state:
                acceptance.append(accept.clone())

            # Update cost and state
            cost = accept * proposal_cost + (1 - accept) * cost
            accept_ext = extend_to(accept, x)
            next_x = accept_ext * proposal + (1 - accept_ext) * x

            if record_state:
                costs.append(cost.mean().item())

            # Update the best solution
            new_best = (cost < min_cost).float()
            new_best_ext = extend_to(new_best, x)
            best_x = new_best_ext * x + (1 - new_best_ext) * best_x
            min_cost = torch.minimum(cost, min_cost)
            primal += min_cost.mean()

            # Update state
            temp_state = temp.unsqueeze(-1)
            state = problem.to_state(next_x, temp_state)

            # Adjust temperature based on acceptance ratio
            total_iterations = outer_step * cfg.asa.inner_steps + j + 1
            if total_iterations % window_size == 0:
                acceptance_ratio = accepted_moves / total_moves

                # Adjust temperature
                temp = torch.where(
                    acceptance_ratio > target_acceptance_ratio,
                    temp * (1 - adjustment_rate),
                    temp * (1 + adjustment_rate)
                )

                # Clamp temperature
                temp = torch.clamp(temp, min=min_temp, max=max_temp)

                # Reset counters
                accepted_moves = torch.zeros(batch_size, device=device)
                total_moves = torch.zeros(batch_size, device=device)

    ngain = -(first_cost - cost)

    return {
        "best_x": best_x,
        "min_cost": min_cost,
        "primal": primal,
        "ngain": ngain,
        "n_acc": n_acc,
        "n_rej": n_rej,
        "distributions": distributions,
        "states": states,
        "actions": actions,
        "acceptance": acceptance,
        "costs": costs,
    }



# with target acceptance ratio
def adaptive_sa_continuous(
    actor: SAModel,
    problem: Problem,
    init_x: torch.Tensor,
    cfg: DictConfig,
    baseline: bool = False,
    random_std: float = 0.2,
    greedy: bool = False,
    record_state: bool = False,
    replay: Replay = None,
) -> Dict[str, torch.Tensor]:
    """
    Runs Adaptive Simulated Annealing (ASA) optimisation using acceptance ratio.
    """
    device = init_x.device

    # Initialize variables
    batch_size = init_x.size(0)
    temp = torch.full((batch_size,), cfg.asa.init_temp, device=device)
    min_temp = cfg.asa.min_temp
    max_temp = cfg.asa.max_temp
    window_size = cfg.asa.window_size
    target_acceptance_ratio = cfg.asa.target_acceptance_ratio
    adjustment_rate = cfg.asa.adjustment_rate

    best_x = x = init_x
    min_cost = problem.cost(best_x)
    primal = min_cost.mean()
    first_cost = cost = min_cost
    n_acc, n_rej = 0, 0
    distributions, states, actions = [], [], []
    acceptance = []
    costs = [min_cost.mean().item()]

    # Map initial solution to state
    temp_state = temp.unsqueeze(-1)
    state = problem.to_state_rosenbrock(x, temp_state).to(device)

    # Initialize acceptance counters
    accepted_moves = torch.zeros(batch_size, device=device)
    total_moves = torch.zeros(batch_size, device=device)

    for outer_step in range(cfg.asa.outer_steps):
        for j in range(cfg.asa.inner_steps):
            #print(temp)
            if record_state:
                states.append(state.clone())

            # Sample action
            if baseline:
                action, old_log_probs = actor.baseline_sample(
                    state, temp
                )
            else:
                action, old_log_probs = actor.sample(state, temp)

            if record_state:
                logits = actor.actor_evaluate(state, action, temp)
                distributions.append(logits.clone())
                actions.append(action.clone())

            # Compute proposal
            if cfg.problem == "lennardjones":
                x, spec, _ = problem.from_state_lj(state)
            else:
                x, spec, _ = problem.from_state(state)
            proposal = problem.update(x, action)

            # Compute gain
            proposal_cost = problem.cost(proposal)
            gain = cost - proposal_cost

            # Accept-reject step
            p_acceptance = p_accept(gain, temp)
            u = torch.rand(p_acceptance.shape, device=device)
            accept = (u < p_acceptance).float()
            realized_gain = gain * accept

            # Records
            n_acc += accept.sum().item()
            n_rej += accept.numel() - accept.sum().item()
            accepted_moves += accept
            total_moves += 1

            if record_state:
                acceptance.append(accept.clone())

            # Update cost and state
            cost = accept * proposal_cost + (1 - accept) * cost
            accept_ext = extend_to(accept, x)
            next_x = accept_ext * proposal + (1 - accept_ext) * x

            if record_state:
                costs.append(cost.mean().item())

            # Update the best solution
            new_best = (cost < min_cost).float()
            new_best_ext = extend_to(new_best, x)
            best_x = new_best_ext * x + (1 - new_best_ext) * best_x
            min_cost = torch.minimum(cost, min_cost)
            primal += min_cost.mean()

            # Update state
            temp_state = temp.unsqueeze(-1)
            state = problem.to_state_rosenbrock(next_x, temp_state)

            # Adjust temperature based on acceptance ratio
            total_iterations = outer_step * cfg.asa.inner_steps + j + 1
            #print(total_iterations)
            if total_iterations % window_size == 0:
                acceptance_ratio = accepted_moves / total_moves
                #if total_iterations % 400 == 0:
                #    print(total_iterations)
                #    print(temp.mean(), "mean temp")
                #    print(acceptance_ratio.mean(), "mean acceptance ratio")
                #print(acceptance_ratio, "acceptance_ratio")
                #print(accepted_moves, "accepted_moves")
                #print(total_moves, "total_moves")
                #print(acceptance_ratio > target_acceptance_ratio)

                # Adjust temperature
                temp = torch.where(
                    acceptance_ratio > target_acceptance_ratio,
                    temp * (1 - adjustment_rate),
                    temp * (1 + adjustment_rate)
                )

                # Clamp temperature
                temp = torch.clamp(temp, min=min_temp, max=max_temp)

                # Reset counters
                accepted_moves = torch.zeros(batch_size, device=device)
                total_moves = torch.zeros(batch_size, device=device)

    ngain = -(first_cost - cost)

    return {
        "best_x": best_x,
        "min_cost": min_cost,
        "primal": primal,
        "ngain": ngain,
        "n_acc": n_acc,
        "n_rej": n_rej,
        "distributions": distributions,
        "states": states,
        "actions": actions,
        "acceptance": acceptance,
        "costs": costs,
    }

