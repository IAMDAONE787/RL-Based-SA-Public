# Copyright (c) 2023 Qualcomm Technologies, Inc.
# All Rights Reserved.


from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralsa.utils import extend_to, repeat_to


class SAModel(nn.Module):
    def __init__(self, device: str = "cpu") -> None:
        super().__init__()
        self.device = device
        self.generator = torch.Generator(device=device)

    def manual_seed(self, seed: int) -> None:
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed)

    def get_logits(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def sample(self, state: torch.Tensor, greedy: bool = False, **kwargs) -> torch.Tensor:
        raise NotImplementedError

    def baseline_sample(self, state: torch.Tensor, **kwargs) -> torch.Tensor:
        raise NotImplementedError

    @staticmethod
    def init_weights(m: nn.Module) -> None:
        if type(m) == nn.Linear:
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                m.bias.data.fill_(0.01)


class KnapsackActorOp(SAModel):
    def __init__(self, embed_dim: int, state_dim: int, device: str) -> None:
        super().__init__(device)

        # Define LSTM with updated state_dim as input_size
        self.lstm = nn.LSTM(state_dim, embed_dim, batch_first=True).to(device)
        self.linear1 = nn.Linear(embed_dim, embed_dim, bias=True).to(device)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(embed_dim, 1, bias=True).to(device)

        self.apply(self.init_weights)

    def init_lstm(self, n_problems: int, problem_dim: int):
        # Initialize LSTM hidden and cell states with zeros
        self.h0 = torch.zeros(1, n_problems * problem_dim, self.lstm.hidden_size).to(self.device)
        self.c0 = torch.zeros(1, n_problems * problem_dim, self.lstm.hidden_size).to(self.device)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        n_problems, problem_dim, rollout_len, state_dim = state.size()

        # Reshape state to be compatible with LSTM input: (n_problems * problem_dim, rollout_len, state_dim)
        state = state.view(n_problems * problem_dim, rollout_len, state_dim)
        
        # Forward propagate LSTM
        out, (self.h0, self.c0) = self.lstm(state, (self.h0.detach(), self.c0.detach()))
        
        # Pass through additional layers
        out = self.relu(self.linear1(out[:, -1, :]))
        out = self.linear2(out)
        
        # Reshape output back to (n_problems, problem_dim, 1)
        out = out.view(n_problems, problem_dim, 1)
        return out

    def get_logits(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        # Neural net
        return self.forward(state)[..., 0]

    def sample_from_logits(
        self, logits: torch.Tensor, mask: torch.Tensor = None, greedy: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_problems, problem_dim = logits.shape
        if mask is not None:
            logits = logits + mask

        probs = torch.softmax(logits, dim=-1)
        if greedy:
            smpl = torch.argmax(probs, -1, keepdim=False)
        else:
            smpl = torch.multinomial(probs, 1, generator=self.generator)[..., 0]

        action = F.one_hot(smpl, num_classes=problem_dim)
        return action[..., None], torch.log(probs[action.bool()])

    def baseline_sample(self, state: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        # Convert state -> x
        # n_problems, problem_dim, _ = state.shape
        n_problems, problem_dim, rollout_len, _ = state.shape

        x = state[..., -1, 0]
        weights = state[..., -1, 1]
        capacity = state[..., -1, 3] * problem_dim

        # Compute mask to avoid exceeding the knapsack's capacity by selecting too heavy items
        total_weight = torch.sum(weights * x, -1)
        free_space = capacity - extend_to(total_weight, capacity)
        oversized = (weights > free_space) * (x == 0)
        mask = torch.where(oversized, torch.finfo(torch.float32).min, 0.0)

        logits = torch.ones((state.shape[0], problem_dim), device=state.device)
        return self.sample_from_logits(logits, mask=mask)

    def sample(
        self, state: torch.Tensor, greedy: bool = False, **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Convert state -> x
        n_problems, problem_dim, rollout_len, _ = state.shape
        # print(rollout_len)
        x = state[..., -1, 0]
        weights = state[..., -1, 1]
        capacity = state[..., -1, 3] * problem_dim

        # Compute mask to avoid exceeding the knapsack's capacity
        # by selecting too heavy items
        total_weight = torch.sum(weights * x, -1)
        free_space = capacity - extend_to(total_weight, capacity)
        oversized = (weights > free_space) * (x == 0)
        mask = torch.where(oversized, torch.finfo(torch.float32).min, 0.0)

        # Compute logits and sample an action
        logits = self.forward(state)[..., 0]
        return self.sample_from_logits(logits, mask=mask, greedy=greedy)

    def evaluate(self, state: torch.Tensor, action: torch.Tensor, **kwargs) -> torch.Tensor:
        # Convert state -> x
        n_problems, problem_dim, rollout_len, _ = state.shape
        x = state[..., -1, 0] #.squeeze(-1)
        weights = state[..., -1, 1]
        capacity = state[..., -1, 3] * problem_dim

        # Compute mask to avoid exceeding the knapsack's capacity
        # by selecting too heavy items
        total_weight = torch.sum(weights * x, -1)
        free_space = capacity - extend_to(total_weight, capacity)
        oversized = (weights > free_space) * (x == 0)
        mask = torch.where(oversized, torch.finfo(torch.float32).min, 0.0)

        # Get logits and compute log-probabilities of the action taken
        logits = self.forward(state)[..., 0] + mask
        log_probs = torch.log_softmax(logits, dim=-1)
        return log_probs[action.bool().squeeze(-1)]


class KnapsackCriticOp(nn.Module):
    def __init__(self, embed_dim: int, state_dim: int, device: str = "cpu") -> None:
        super().__init__()
        self.device = device

        # Mean and std computation
        self.lstm = nn.LSTM(state_dim, embed_dim, batch_first=True).to(device)
        self.linear1 = nn.Linear(embed_dim, embed_dim, bias=True).to(device)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(embed_dim, 1, bias=True).to(device)

        self.apply(self.init_weights)
    
    def init_lstm(self, n_problems: int, problem_dim: int):
        # Initialize LSTM hidden and cell states with zeros
        self.h0 = torch.zeros(1, n_problems * problem_dim, self.lstm.hidden_size).to(self.device)
        self.c0 = torch.zeros(1, n_problems * problem_dim, self.lstm.hidden_size).to(self.device)

    @staticmethod
    def init_weights(m: nn.Module) -> None:
        if type(m) == nn.Linear:
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                m.bias.data.fill_(0.01)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        n_problems, problem_dim, rollout_len, state_dim = state.size()

        # Reshape state to be compatible with LSTM input: (n_problems * problem_dim, rollout_len, state_dim)
        state = state.view(n_problems * problem_dim, rollout_len, state_dim)

        # Forward propagate LSTM
        out, (self.h0, self.c0) = self.lstm(state, (self.h0.detach(), self.c0.detach()))
        
        # Pass through additional layers
        out = self.relu(self.linear1(out[:, -1, :]))
        out = self.linear2(out)
        
        # Reshape output back to (n_problems, problem_dim, 1)
        out = out.view(n_problems, problem_dim, 1)

        # Compute mean over items for each batch
        return out[..., 0].mean(dim=1)


class BinPackingActorOp(SAModel):
    def __init__(self, embed_dim: int, state_dim: int, device: str) -> None:
        super().__init__(device)

        # Define LSTM with updated state_dim as input_size for item

        self.lstm_item = nn.LSTM(state_dim, embed_dim, batch_first=True).to(device)
        self.linear1_item = nn.Linear(embed_dim, embed_dim, bias=True).to(device)
        self.relu_item = nn.ReLU()
        self.linear2_item = nn.Linear(embed_dim, 1, bias=True).to(device)

        self.apply(self.init_weights)

        # Define LSTM with updated state_dim as input_size for bin

        self.lstm_bin = nn.LSTM(state_dim, embed_dim, batch_first=True).to(device)
        self.linear1_bin = nn.Linear(embed_dim, embed_dim, bias=True).to(device)
        self.relu_bin = nn.ReLU()
        self.linear2_bin = nn.Linear(embed_dim, 1, bias=True).to(device)

        self.apply(self.init_weights)
    
    def init_lstm(self, n_problems: int, problem_dim: int):
        # Initialize LSTM hidden and cell states with zeros
        self.h0_item = torch.zeros(1, n_problems * problem_dim, self.lstm_item.hidden_size).to(self.device)
        self.c0_item = torch.zeros(1, n_problems * problem_dim, self.lstm_item.hidden_size).to(self.device)
        self.h0_bin = torch.zeros(1, n_problems * problem_dim, self.lstm_bin.hidden_size).to(self.device)
        self.c0_bin = torch.zeros(1, n_problems * problem_dim, self.lstm_bin.hidden_size).to(self.device)

    def forward_item(self, state: torch.Tensor) -> torch.Tensor:
        n_problems, problem_dim, rollout_len, state_dim = state.size()
        
        # Reshape state to be compatible with LSTM input: (n_problems * problem_dim, rollout_len, state_dim)
        state = state.view(n_problems * problem_dim, rollout_len, state_dim)
        
        # Forward propagate LSTM
        out, (self.h0_item, self.c0_item) = self.lstm_item(state, (self.h0_item.detach(), self.c0_item.detach()))
        
        # Pass through additional layers
        out = self.relu_item(self.linear1_item(out[:, -1, :]))
        out = self.linear2_item(out)
        
        # Reshape output back to (n_problems, problem_dim, 1)
        out = out.view(n_problems, problem_dim, 1)
        return out

    def forward_bin(self, state: torch.Tensor) -> torch.Tensor:
        n_problems, problem_dim, rollout_len, state_dim = state.size()
        
        # Reshape state to be compatible with LSTM input: (n_problems * problem_dim, rollout_len, state_dim)
        state = state.view(n_problems * problem_dim, rollout_len, state_dim)
        
        # Forward propagate LSTM
        out, (self.h0_bin, self.c0_bin) = self.lstm_bin(state, (self.h0_bin.detach(), self.c0_bin.detach()))
        
        # Pass through additional layers
        out = self.relu_bin(self.linear1_bin(out[:, -1, :]))
        out = self.linear2_bin(out)
        
        # Reshape output back to (n_problems, problem_dim, 1)
        out = out.view(n_problems, problem_dim, 1)
        return out

    def get_logits(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_problems, problem_dim, rollout_len, _ = state.shape
        # Convert state -> x
        x = state[..., [0]]
        item_weights = state[..., [1]]
        free_capacity = state[..., [2]]
        energy = state[..., [3]]
        d_energy = state[..., [4]]
        temp = state[..., [5]]

        # Gather actions (item and bin)
        item, bin = action[:, 0], action[:, 1]

        # Get free capacity of each item's current bin
        fci = free_capacity.gather(1, x.long())

        # Build item state representation
        item_state = torch.cat([x, item_weights, fci, energy, d_energy, temp], -1)

        # Get item probabilities
        item_logits = self.forward_item(item_state)[..., 0]
        probs = torch.softmax(item_logits, dim=-1)
        log_probs_item = torch.log(probs.gather(1, item.view(-1, 1)))

        # Gather the weight of selected item
        item_weight = item_weights[..., 0].gather(1, item.view(-1, 1).unsqueeze(-1))
        item_weight = repeat_to(item_weight, free_capacity)

        # Build bin state representation
        bin_state = torch.cat([x, item_weight, free_capacity, energy, d_energy, temp], -1)

        # Get bin mask
        # too_big = 1 if weight > capacity
        oversized = (item_weight[..., 0] - free_capacity[..., 0]) > 0
        # Place -inf where oversized
        oversized = torch.where(oversized, torch.finfo(torch.float32).min, 0.0)
        # Place -inf where item is (to avoid useless move)
        mask = torch.scatter(oversized, 1, item[..., None].unsqueeze(1), torch.finfo(torch.float32).min)
        mask = mask[..., 0]

        # Get bin probabilities
        bin_logits = self.forward_bin(bin_state)[..., 0]
        bin_logits = bin_logits + mask
        probs = torch.softmax(bin_logits, dim=-1)
        log_probs_bin = torch.log(probs.gather(1, bin.view(-1, 1)))

        return log_probs_item, log_probs_bin

    def sample_from_logits(
        self,
        logits: torch.Tensor,
        mask: torch.Tensor = None,
        one_hot: bool = True,
        greedy: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_problems, problem_dim = logits.shape
        if mask is not None:
            logits = logits + mask

        probs = torch.softmax(logits, dim=-1)
        if greedy:
            smpl = torch.argmax(probs, -1, keepdim=False)
        else:
            smpl = torch.multinomial(probs, 1, generator=self.generator)[..., 0]

        if one_hot:
            smpl = F.one_hot(smpl, num_classes=problem_dim)[..., None]
        return smpl, torch.log(probs.gather(1, smpl.view(-1, 1)))

    def sample(
        self, state: torch.Tensor, greedy: bool = False, **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_problems, problem_dim, rollout_len, _ = state.shape
        # Convert state -> x
        x = state[..., [0]]
        item_weights = state[..., [1]]
        free_capacity = state[..., [2]]
        energy = state[..., [3]]
        d_energy = state[..., [4]]
        temp = state[..., [5]]

        # Get free capacity of each item's current bin
        fci = free_capacity.gather(1, x.long())

        # Build item state representation and get logits
        item_state = torch.cat([x, item_weights, fci, energy, d_energy, temp], -1)

        # Select an item: [batch, num items, 1]
        item_logits = self.forward_item(item_state)[..., 0]
        item, log_probs_item = self.sample_from_logits(item_logits, one_hot=False, greedy=greedy)

        # Gather the weight of selected item
        #item_weight = item_weights[..., 0].gather(1, item.view(-1, 1)) # NOTE: original
        item_weight = item_weights[..., 0].gather(1, item.view(-1, 1).unsqueeze(-1))
        item_weight = repeat_to(item_weight, free_capacity)

        # Build bin state representation
        bin_state = torch.cat([x, item_weight, free_capacity, energy, d_energy, temp], -1)

        # Get bin mask
        # too_big = 1 if weight > capacity
        oversized = (item_weight[..., 0] - free_capacity[..., 0]) > 0
        # Place -inf where oversized
        oversized = torch.where(oversized, torch.finfo(torch.float32).min, 0.0)
        # Place -inf where item is (to avoid useless move)
        #mask = torch.scatter(oversized, -1, item[..., None], torch.finfo(torch.float32).min)  # NOTE: original
        mask = torch.scatter(oversized, 1, item[..., None].unsqueeze(1), torch.finfo(torch.float32).min)
        mask = mask[..., 0]

        # Select a bin: [batch, num bins, 1]
        bin_logits = self.forward_bin(bin_state)[..., 0]
        
        bin, log_probs_bin = self.sample_from_logits(
            bin_logits, mask=mask, one_hot=False, greedy=greedy
        )

        # Build action tensor
        action = torch.cat((item.view(-1, 1), bin.view(-1, 1)), dim=-1)

        return action, log_probs_item + log_probs_bin

    def evaluate(self, state: torch.Tensor, action: torch.Tensor, **kwargs) -> torch.Tensor:
        n_problems, problem_dim, rollout_len, _ = state.shape
        # Convert state -> x
        x = state[..., [0]]
        item_weights = state[..., [1]]
        free_capacity = state[..., [2]]
        energy = state[..., [3]]
        d_energy = state[..., [4]]
        temp = state[..., [5]]

        # Gather actions (item and bin)
        item, bin = action[:, 0], action[:, 1]

        # Get free capacity of each item's current bin
        fci = free_capacity.gather(1, x.long())

        # Build item state representation
        item_state = torch.cat([x, item_weights, fci, energy, d_energy, temp], -1)

        # Get item probabilities
        item_logits = self.forward_item(item_state)[..., 0]
        probs = torch.softmax(item_logits, dim=-1)
        log_probs_item = torch.log(probs.gather(1, item.view(-1, 1)))

        # Gather the weight of selected item
        item_weight = item_weights[..., 0].gather(1, item.view(-1, 1).unsqueeze(-1))
        item_weight = repeat_to(item_weight, free_capacity)

        # Build bin state representation
        bin_state = torch.cat([x, item_weight, free_capacity, energy, d_energy, temp], -1)

        # Get bin mask
        # too_big = 1 if weight > capacity
        oversized = (item_weight[..., 0] - free_capacity[..., 0]) > 0
        # Place -inf where oversized
        oversized = torch.where(oversized, torch.finfo(torch.float32).min, 0.0)
        # Place -inf where item is (to avoid useless move)
        mask = torch.scatter(oversized, 1, item[..., None].unsqueeze(1), torch.finfo(torch.float32).min)
        mask = mask[..., 0]

        # Get bin probabilities
        bin_logits = self.forward_bin(bin_state)[..., 0]
        bin_logits = bin_logits + mask
        probs = torch.softmax(bin_logits, dim=-1)
        log_probs_bin = torch.log(probs.gather(1, bin.view(-1, 1)))

        log_probs = log_probs_item + log_probs_bin

        return log_probs[..., 0]

    '''
    def baseline_sample(self, state: torch.Tensor, **kwargs) -> torch.Tensor:
        n_problems, problem_dim, rollout_len, _ = state.shape
        # Convert state -> x
        x = state[..., [0]]
        item_weights = state[..., [1]]
        free_capacity = state[..., [2]]
        energy = state[..., [3]]
        d_energy = state[..., [4]]
        temp = state[..., [5]]

        # Sample item
        logits = torch.ones(state.shape[:2], device=state.device)
        item, _ = self.sample_from_logits(logits, mask=None, one_hot=False)

        # Gather the weight of selected item
        item_weight = item_weights[..., 0].gather(1, item.view(-1, 1))
        item_weight = repeat_to(item_weight, free_capacity)

        # Get bin mask
        # too_big = 1 if weight > capacity
        oversized = (item_weight[..., 0] - free_capacity[..., 0]) > 0
        # Place -inf where oversized
        oversized = torch.where(oversized, torch.finfo(torch.float32).min, 0.0)
        # Place -inf where item is (to avoid useless move)
        mask = torch.scatter(oversized, -1, item[..., None], torch.finfo(torch.float32).min)

        # Sample bin
        logits = torch.ones(state.shape[:2], device=state.device)
        bin, _ = self.sample_from_logits(logits, mask=mask, one_hot=False)

        return torch.cat((item.view(-1, 1), bin.view(-1, 1)), dim=-1), None
    '''

    '''
    def baseline_sample(self, state: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        n_problems, problem_dim, rollout_len, _ = state.shape
        
        # Convert state -> x
        x = state[..., 0, 0]
        item_weights = state[..., 0, 1]
        free_capacity = state[..., 0, 2]

        # Sample item
        item_logits = torch.ones((n_problems, problem_dim), device=state.device)
        item, log_probs_item = self.sample_from_logits(item_logits, mask=None, one_hot=False)

        # Gather the weight of selected item
        item_weight = item_weights.gather(1, item.unsqueeze(1))

        # Get bin mask
        oversized = (item_weight - free_capacity.unsqueeze(1)) > 0
        mask = torch.where(oversized, torch.tensor(float('-inf')), torch.zeros_like(oversized, dtype=torch.float32))

        # Prevent selecting the same bin as the item
        x_indices = x.clamp(0, problem_dim - 1).long()  # Ensure indices are within bounds and of type long
        mask.scatter_(1, x_indices.unsqueeze(1), float('-inf'))

        # Sample bin
        bin_logits = torch.ones((n_problems, problem_dim), device=state.device)
        bin, log_probs_bin = self.sample_from_logits(bin_logits, mask=mask, one_hot=False)

        action = torch.stack((item, bin), dim=1)
        log_probs = log_probs_item + log_probs_bin
        return action, log_probs
    '''

    def baseline_sample(self, state: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        n_problems, problem_dim, rollout_len, _ = state.shape
        
        # Convert state -> x
        x = state[..., 0, 0].long()
        item_weights = state[..., 0, 1]
        free_capacity = state[..., 0, 2]
        # Sample item
        item_logits = torch.ones((n_problems, problem_dim), device=state.device)
        item, log_probs_item = self.sample_from_logits(item_logits, mask=None, one_hot=False)

        # Gather the weight of selected item
        item_weight = item_weights.gather(1, item.unsqueeze(1))

        # Get bin mask
        oversized = (item_weight > free_capacity.unsqueeze(1))
        mask = torch.where(oversized, torch.tensor(float('-inf')), torch.zeros_like(oversized, dtype=torch.float32))

        # Prevent selecting the same bin as the item
        x_indices = x.clamp(0, problem_dim - 1)
        
        # Use scatter_ only if dimensions match
        mask.scatter_(1, x_indices.unsqueeze(1), float('-inf'))

        # Sample bin
        bin_logits = torch.ones((n_problems, problem_dim), device=state.device)
        bin, log_probs_bin = self.sample_from_logits(bin_logits, mask=mask, one_hot=False)

        action = torch.stack((item, bin), dim=1)
        log_probs = log_probs_item + log_probs_bin
        
        return action, log_probs

class BinPackingCriticOp(nn.Module):
    def __init__(self, embed_dim: int, state_dim: int, device: str = "cpu") -> None:
        super().__init__()

        self.lstm = nn.LSTM(state_dim, embed_dim, batch_first=True).to(device)
        self.linear1 = nn.Linear(embed_dim, embed_dim, bias=True).to(device)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(embed_dim, 1, bias=True).to(device)

        self.apply(self.init_weights)

    def init_lstm(self, n_problems: int, problem_dim: int):
        # Initialize LSTM hidden and cell states with zeros
        self.h0 = torch.zeros(1, n_problems * problem_dim, self.lstm.hidden_size).to(self.device)
        self.c0 = torch.zeros(1, n_problems * problem_dim, self.lstm.hidden_size).to(self.device)

    @staticmethod
    def init_weights(m: nn.Module) -> None:
        if type(m) == nn.Linear:
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                m.bias.data.fill_(0.01)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        res = []
        for i in range(state.shape[0]):
            # Initialize LSTM hidden and cell states with zeros
            h0 = torch.zeros(1, state[i].size(0), self.lstm.hidden_size).to(state.device)
            c0 = torch.zeros(1, state[i].size(0), self.lstm.hidden_size).to(state.device)

            # Forward propagate LSTM
            #out, _ = self.lstm(state[i], (h0, c0))
            out, (self.h0, self.c0) = self.lstm(state[i], (self.h0.detach(), self.c0.detach()))
            
            # Pass through additional layers
            out = self.relu(self.linear1(out[:, -1, :]))  # Consider the last time step
            out = self.linear2(out)
            res.append(out)
        return torch.stack(res)[..., 0].mean(-1)


class TSPActorOp(SAModel):
    def __init__(self, embed_dim: int, state_dim: int, device: str) -> None:
        super().__init__(device)
        self.c1_state_dim = state_dim
        self.c2_state_dim = state_dim + 6  # Additional 6 dimensions for base city info

        # City 1 LSTM and layers
        self.lstm_city1 = nn.LSTM(self.c1_state_dim, embed_dim, batch_first=True).to(device)
        self.linear1_city1 = nn.Linear(embed_dim, embed_dim, bias=True).to(device)
        self.relu_city1 = nn.ReLU()
        self.linear2_city1 = nn.Linear(embed_dim, 1, bias=True).to(device)

        # City 2 LSTM and layers
        self.lstm_city2 = nn.LSTM(self.c2_state_dim, embed_dim, batch_first=True).to(device)
        self.linear1_city2 = nn.Linear(embed_dim, embed_dim, bias=True).to(device)
        self.relu_city2 = nn.ReLU()
        self.linear2_city2 = nn.Linear(embed_dim, 1, bias=True).to(device)

        self.apply(self.init_weights)
    
    def init_lstm(self, n_problems: int, problem_dim: int):
        # Initialize LSTM hidden and cell states with zeros
        self.h0_city1 = torch.zeros(1, n_problems * problem_dim, self.lstm_city1.hidden_size).to(self.device)
        self.c0_city1 = torch.zeros(1, n_problems * problem_dim, self.lstm_city1.hidden_size).to(self.device)
        self.h0_city2 = torch.zeros(1, n_problems * problem_dim, self.lstm_city2.hidden_size).to(self.device)
        self.c0_city2 = torch.zeros(1, n_problems * problem_dim, self.lstm_city2.hidden_size).to(self.device)

    def forward_city1(self, state: torch.Tensor) -> torch.Tensor:
        n_problems, problem_dim, rollout_len, state_dim = state.size()

        # Reshape state to be compatible with LSTM input: (n_problems * problem_dim, rollout_len, state_dim)
        state = state.view(n_problems * problem_dim, rollout_len, state_dim)

        # Initialize LSTM hidden and cell states with zeros
        h0 = torch.zeros(1, state.size(0), self.lstm_city1.hidden_size).to(self.device)
        c0 = torch.zeros(1, state.size(0), self.lstm_city1.hidden_size).to(self.device)

        # Forward propagate LSTM
        out, (self.h0, self.c0) = self.lstm_city1(state, (h0.detach(), c0.detach()))
        
        # Pass through additional layers
        out = self.relu_city1(self.linear1_city1(out[:, -1, :]))
        out = self.linear2_city1(out)

        out = out.view(n_problems, problem_dim, 1)
        return out

    def forward_city2(self, state: torch.Tensor) -> torch.Tensor:
        n_problems, problem_dim, rollout_len, state_dim = state.size()

        # Reshape state to be compatible with LSTM input: (n_problems * problem_dim, rollout_len, state_dim)
        state = state.view(n_problems * problem_dim, rollout_len, state_dim)
        
        # Initialize LSTM hidden and cell states with zeros
        h0 = torch.zeros(1, state.size(0), self.lstm_city2.hidden_size).to(self.device)
        c0 = torch.zeros(1, state.size(0), self.lstm_city2.hidden_size).to(self.device)

        # Forward propagate LSTM
        out, _ = self.lstm_city2(state, (h0.detach(), c0.detach()))
        
        # Pass through additional layers
        out = self.relu_city2(self.linear1_city2(out[:, -1, :]))
        out = self.linear2_city2(out)
        
        out = out.view(n_problems, problem_dim, 1)
        return out

    def sample_from_logits(
        self, logits: torch.Tensor, greedy: bool = False, one_hot: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_problems, problem_dim = logits.shape
        probs = torch.softmax(logits, dim=-1)

        if greedy:
            smpl = torch.argmax(probs, -1, keepdim=False)
        else:
            smpl = torch.multinomial(probs, 1, generator=self.generator)[..., 0]

        taken_probs = probs.gather(1, smpl.view(-1, 1))

        if one_hot:
            smpl = F.one_hot(smpl, num_classes=problem_dim)[..., None]

        return smpl, torch.log(taken_probs)

    def get_logits(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_problems, problem_dim, rollout_len, _ = state.shape
        #x, coords, temp = state[..., :1], state[..., 1:-1], state[..., [-1]]
        x, coords, energy, d_energy, temp = state[..., :1], state[..., 1:-2], state[..., [-3]], state[..., [-2]], state[..., [-1]]

        c1 = action[:, 0]
        # c2 = action[:, 1]

        # First city encoding
        coords = coords.gather(1, x.long().expand_as(coords))
        coords_prev = torch.roll(coords, 1, 1)
        coords_next = torch.roll(coords, -1, 1)
        c1_state = torch.cat([coords, coords_prev, coords_next, energy, d_energy, temp], -1)

        # City 1 net
        logits = self.forward_city1(c1_state)[..., 0]
        probs = torch.softmax(logits, dim=-1)
        log_probs_c1 = torch.log(probs)

        c1_prev = (c1 - 1) % problem_dim
        c1_next = (c1 + 1) % problem_dim

        # Second city encoding: [base.prev, base, base.next,
        #                        target.prev, target, target.next]
        arange = torch.arange(n_problems)
        c1_coords = coords[arange, c1]
        c1_prev_coords = coords[arange, c1_prev]
        c1_next_coords = coords[arange, c1_next]
        base = torch.cat([c1_coords, c1_prev_coords, c1_next_coords], -1)[:, None, :]
        base = repeat_to(base, c1_state)
        c2_state = torch.cat([base, c1_state], -1)

        # City 2 net
        logits = self.forward_city2(c2_state)[..., 0]
        logits[arange, c1] = -float("inf")
        logits[arange, c1_prev] = -float("inf")
        logits[arange, c1_next] = -float("inf")

        probs = torch.softmax(logits, dim=-1)
        log_probs_c2 = torch.log(probs)

        return log_probs_c1, log_probs_c2

    def baseline_sample(self, state: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, None]:
        n_problems, problem_dim, rollout_len, _ = state.shape

        # Sample c1 at random
        logits = torch.ones((n_problems, problem_dim), device=self.device)
        c1, _ = self.sample_from_logits(logits, one_hot=False)

        # Compute mask and sample c2
        c1_prev = (c1 - 1) % problem_dim
        c1_next = (c1 + 1) % problem_dim
        arange = torch.arange(n_problems)
        logits[arange, c1] = -float("inf")
        logits[arange, c1_prev] = -float("inf")
        logits[arange, c1_next] = -float("inf")
        c2, _ = self.sample_from_logits(logits, one_hot=False)

        # Construct action tensor and return
        action = torch.cat([c1.view(-1, 1).long(), c2.view(-1, 1).long()], dim=-1)
        return action, None

    def sample(
        self, state: torch.Tensor, greedy: bool = False, **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_problems, problem_dim, rollout_len, _ = state.shape
        #x, coords, temp = state[..., :1], state[..., 1:-1], state[..., [-1]]
        x, coords, energy, d_energy, temp = state[..., :1], state[..., 1:-3], state[..., [-3]], state[..., [-2]], state[..., [-1]]

        # First city encoding
        coords = coords.gather(1, x.long().expand_as(coords))
        coords_prev = torch.roll(coords, 1, 1)
        coords_next = torch.roll(coords, -1, 1)
        c1_state = torch.cat([coords, coords_prev, coords_next, energy, d_energy, temp], -1)

        # City 1 net
        logits = self.forward_city1(c1_state)[..., 0]
        c1, log_probs_c1 = self.sample_from_logits(logits, greedy=greedy, one_hot=False)

        c1_prev = (c1 - 1) % problem_dim
        c1_next = (c1 + 1) % problem_dim

        # Second city encoding: [base.prev, base, base.next,
        #                        target.prev, target, target.next]
        arange = torch.arange(n_problems)
        c1_coords = coords[arange, c1]
        c1_prev_coords = coords[arange, c1_prev]
        c1_next_coords = coords[arange, c1_next]
        base = torch.cat([c1_coords, c1_prev_coords, c1_next_coords], -1)[:, None, :]

        base = repeat_to(base, c1_state)
        c2_state = torch.cat([base, c1_state], -1)

        # City 2 net
        logits = self.forward_city2(c2_state)[..., 0]
        logits[arange, c1] = -float("inf")
        logits[arange, c1_prev] = -float("inf")
        logits[arange, c1_next] = -float("inf")
        c2, log_probs_c2 = self.sample_from_logits(logits, greedy=greedy, one_hot=False)

        # Construct action and log-probabilities
        action = torch.cat([c1.view(-1, 1).long(), c2.view(-1, 1).long()], dim=-1)
        log_probs = log_probs_c1 + log_probs_c2
        return action, log_probs[..., 0]

    def evaluate(self, state: torch.Tensor, action: torch.Tensor, **kwargs) -> torch.Tensor:
        n_problems, problem_dim, rollout_len, _ = state.shape
        #x, coords, temp = state[..., :1], state[..., 1:-1], state[..., [-1]]
        x, coords, energy, d_energy, temp = state[..., :1], state[..., 1:-3], state[..., [-3]], state[..., [-2]], state[..., [-1]]

        c1 = action[:, 0]
        c2 = action[:, 1]

        # First city encoding
        coords = coords.gather(1, x.long().expand_as(coords))
        coords_prev = torch.roll(coords, 1, 1)
        coords_next = torch.roll(coords, -1, 1)
        c1_state = torch.cat([coords, coords_prev, coords_next, energy, d_energy, temp], -1)

        # City 1 net
        logits = self.forward_city1(c1_state)[..., 0]
        probs = torch.softmax(logits, dim=-1)
        log_probs_c1 = torch.log(probs.gather(1, c1.view(-1, 1)))

        c1_prev = (c1 - 1) % problem_dim
        c1_next = (c1 + 1) % problem_dim

        # Second city encoding: [base.prev, base, base.next,
        #                        target.prev, target, target.next]
        arange = torch.arange(n_problems)
        c1_coords = coords[arange, c1]
        c1_prev_coords = coords[arange, c1_prev]
        c1_next_coords = coords[arange, c1_next]
        base = torch.cat([c1_coords, c1_prev_coords, c1_next_coords], -1)[:, None, :]
        base = repeat_to(base, c1_state)
        c2_state = torch.cat([base, c1_state], -1)

        # City 2 net
        logits = self.forward_city2(c2_state)[..., 0]
        logits[arange, c1] = -float("inf")
        logits[arange, c1_prev] = -float("inf")
        logits[arange, c1_next] = -float("inf")

        probs = torch.softmax(logits, dim=-1)
        log_probs_c2 = torch.log(probs.gather(1, c2.view(-1, 1)))

        # Construct log-probabilities and return
        log_probs = log_probs_c1 + log_probs_c2
        return log_probs[..., 0]


class TSPCriticOp(nn.Module):
    def __init__(self, embed_dim: int, state_dim: int, device: str = "cpu") -> None:
        super().__init__()
        self.device = device

        self.lstm = nn.LSTM(state_dim, embed_dim, batch_first=True).to(device)
        self.linear1 = nn.Linear(embed_dim, embed_dim, bias=True).to(device)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(embed_dim, 1, bias=True).to(device)

        self.apply(self.init_weights)
    
    def init_lstm(self, n_problems: int, problem_dim: int):
        # Initialize LSTM hidden and cell states with zeros
        self.h0 = torch.zeros(1, n_problems * problem_dim, self.lstm.hidden_size).to(self.device)
        self.c0 = torch.zeros(1, n_problems * problem_dim, self.lstm.hidden_size).to(self.device)

    @staticmethod
    def init_weights(m: nn.Module) -> None:
        if type(m) == nn.Linear:
            nn.init.kaiming_uniform_(m.weight)
            if m.bias is not None:
                m.bias.data.fill_(0.01)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        n_problems, problem_dim, rollout_len, _ = state.shape
        #x, coords, temp = state[..., :1], state[..., 1:-1], state[..., [-1]]
        x, coords, energy, d_energy, temp = state[..., :1], state[..., 1:-3], state[..., [-3]], state[..., [-2]], state[..., [-1]]

        # State encoding
        coords = coords.gather(1, x.long().expand_as(coords))
        coords_prev = torch.roll(coords, 1, 1)
        coords_next = torch.roll(coords, -1, 1)
        state = torch.cat([coords, coords_prev, coords_next, energy, d_energy, temp], -1)
        
        # Reshape state to be compatible with LSTM input: (n_problems * problem_dim, 1, state_dim)
        state = state.view(n_problems * problem_dim, rollout_len, -1)
        
        # Initialize LSTM hidden and cell states with zeros
        h0 = torch.zeros(1, state.size(0), self.lstm.hidden_size).to(self.device)
        c0 = torch.zeros(1, state.size(0), self.lstm.hidden_size).to(self.device)

        # Forward propagate LSTM
        out, (self.h0, self.c0) = self.lstm(state, (h0.detach(), c0.detach()))
        
        # Pass through additional layers
        out = self.relu(self.linear1(out[:, -1, :]))
        out = self.linear2(out)
        
        # Reshape output back to (n_problems, problem_dim, 1)
        out = out.view(n_problems, problem_dim, 1)

        # Compute mean over items for each batch
        return out[..., 0].mean(dim=1)


class RosenNet(nn.Module):
    def __init__(self, problem_dim: int, embed_dim: int) -> None:
        super().__init__()
        state_dim = problem_dim + 1
        self.mu = torch.zeros(problem_dim)
        self.log_var = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, problem_dim),
            nn.Hardtanh(min_val=-6, max_val=2.0),
        )
        self.value_func = nn.Sequential(
            nn.Linear(state_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 1)
        )

    def actor_evaluate(
        self, state: torch.Tensor, action: torch.Tensor, temp: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, problem_dim = state.shape
        s = torch.cat((state, temp.view(-1, 1)), dim=-1)
        mu = self.mu.repeat(batch_size, 1)
        log_var = self.log_var(s)
        # Compute logprob
        log_prob = -0.5 * (
            log_var + torch.log(torch.tensor(2 * np.pi)) + torch.pow(action - mu, 2) / log_var.exp()
        )
        entropy = 0.5 * torch.log((2 * np.e * np.pi) ** problem_dim * log_var.sum(dim=-1).exp())
        return log_prob.sum(dim=1), entropy

    def critic(self, state: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
        s = torch.cat((state, temp.view(-1, 1)), dim=-1)
        return self.value_func(s)

    def actor_sample(
        self, state: torch.Tensor, temp: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, problem_dim = state.shape
        s = torch.cat((state, temp.view(-1, 1)), dim=-1)
        mu = self.mu.repeat(batch_size, 1)
        log_var = self.log_var(s)
        action = mu + torch.exp(0.5 * log_var) * torch.randn(
            (batch_size, problem_dim), generator=self.generator
        )
        log_prob, _ = self.actor_evaluate(state, action, temp)
        return action.view(batch_size, problem_dim), log_prob, mu, torch.exp(0.5 * log_var)



class RosenActorOp(SAModel):
    def __init__(self, problem_dim: int, embed_dim: int, state_dim: int, device: str) -> None:
        super().__init__()
        self.mu = torch.zeros(problem_dim).to(device)

        self.lstm = nn.LSTM(state_dim, embed_dim, batch_first=True).to(device)
        self.linear1 = nn.Linear(embed_dim, embed_dim, bias=True).to(device)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(embed_dim, 1, bias=True).to(device)

        self.apply(self.init_weights)
    
    
    def init_lstm(self, n_problems: int):
        # Initialize LSTM hidden and cell states with zeros
        self.h0 = torch.zeros(1, n_problems, self.lstm.hidden_size).to(self.device)
        self.c0 = torch.zeros(1, n_problems, self.lstm.hidden_size).to(self.device)

    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        n_problems, rollout_len, state_dim = state.size()

        # Forward propagate LSTM
        out, (self.h0, self.c0) = self.lstm(state, (self.h0.detach(), self.c0.detach()))
        
        # Pass through additional layers
        out = self.relu(self.linear1(out[:, -1, :]))
        out = self.linear2(out)
        
        # Reshape output back to (n_problems, problem_dim, 1)
        out = out.view(n_problems, 1, 1)

        # Compute mean over items for each batch
        return out.squeeze()
    

    def actor_evaluate(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        #print(state.shape, "state shape in actor eval")
        batch_size = state.size(dim=0)
        problem_dim = state.size(dim=1)
        #batch_size, problem_dim = state.shape
        problem_dim = problem_dim - 1
        # s = torch.cat((state, repeat_to(temp.view(-1, 1), state)), dim=-1)  # TODO: CHANGED
        mu = self.mu.repeat(batch_size, 1)
        log_var_before = self.forward(state).unsqueeze(-1)
        log_var = torch.cat((log_var_before, log_var_before), dim=-1)

        # Compute logprob
        log_prob = -0.5 * (
            log_var + torch.log(torch.tensor(2 * np.pi)) + torch.pow(action - mu, 2) / log_var.exp()
        )
        #entropy = 0.5 * torch.log((2 * np.e * np.pi) ** problem_dim * log_var.sum(dim=-1).exp())
        return log_prob
        #return log_prob.sum(dim=1), entropy

    def actor_sample(
        self, state: torch.Tensor, greedy: bool = False, **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, rollout_len, state_dim = state.shape
        problem_dim = state_dim - 3  # NOTE: problem_dim is 2 (5-3)
        #s = torch.cat((state, repeat_to(temp.view(-1, 1), state)), dim=-1)  # TODO: CHANGED
        mu = self.mu.repeat(batch_size, 1)
        log_var_before = self.forward(state).unsqueeze(-1)
        log_var = torch.cat((log_var_before, log_var_before), dim=-1)
        
        #print(log_var.shape, "log var shape")
        #print(mu.shape, "mu shape")
        #print(torch.randn(
        #    (batch_size, problem_dim), generator=self.generator
        #).to(state.device).shape, "randn shape")
        action = mu + torch.exp(0.5 * log_var) * torch.randn(
            (batch_size, problem_dim), generator=self.generator
        ).to(state.device)
        #log_prob, _ = self.actor_evaluate(state, action, temp)
        log_prob = self.actor_evaluate(state, action)
        return action.view(batch_size, problem_dim), log_prob #, mu, torch.exp(0.5 * log_var)



class RosenCriticOp(nn.Module):
    def __init__(self, problem_dim: int, embed_dim: int, state_dim: int, device: str) -> None:
        super().__init__()

        self.lstm = nn.LSTM(state_dim, embed_dim, batch_first=False).to(device)
        self.linear1 = nn.Linear(embed_dim, embed_dim, bias=True).to(device)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(embed_dim, 1, bias=True).to(device)

        self.apply(self.init_weights)

    def init_lstm(self, n_problems: int):
        # Initialize LSTM hidden and cell states with zeros
        self.h0 = torch.zeros(1, n_problems, self.lstm.hidden_size).to(self.device)
        self.c0 = torch.zeros(1, n_problems, self.lstm.hidden_size).to(self.device)

    
    @staticmethod
    def init_weights(m: nn.Module) -> None:
        if type(m) == nn.Linear:
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                m.bias.data.fill_(0.01)

    #'''
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        # Initialize LSTM hidden and cell states with zeros
        h0 = torch.zeros(1, state.size(0), self.lstm.hidden_size).to(self.device)
        c0 = torch.zeros(1, state.size(0), self.lstm.hidden_size).to(self.device)

        # Forward propagate LSTM
        out, (self.h0, self.c0) = self.lstm(state, (h0.detach(), c0.detach()))
        
        # Pass through additional layers
        out = self.relu(self.linear1(out[:, -1, :]))
        out = self.linear2(out)
        
        # Reshape output back to (n_problems, problem_dim, 1)
        return out
    #'''
    '''
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        # Filter only E, dE, and T
        # state = state[:, :, 0, 4:].squeeze(2)
        #print(state.shape, "state shape in critic forward.")
        batch_size = state.shape[0]
        res = []
        for i in range(batch_size):
            
            # Initialize LSTM hidden and cell states with zeros
            h0 = torch.zeros(1, state[i].size(0), self.lstm.hidden_size).to(state.device)
            c0 = torch.zeros(1, state[i].size(0), self.lstm.hidden_size).to(state.device)

            # Forward propagate LSTM
            #out, _ = self.lstm(state[i].unsqueeze(0), (h0, c0)) # NOTE: state[i] dim is [2,5], h0 dim is [2,16], lstm input dim should be (num_timesteps, num_features)
            out, (self.h0, self.c0) = self.lstm(state, (self.h0.detach(), self.c0.detach()))

            # Pass through additional layers
            ##print(out[:, :].shape, "out[:, :] shape")
            out = self.relu(self.linear1(out[:, -1, :]))  # Consider the last time step
            out = self.linear2(out)
            
            #out = self.critic(state)
            res.append(out.squeeze(0))
        return torch.stack(res)
    '''
