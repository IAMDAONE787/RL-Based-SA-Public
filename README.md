# Reinforcement Learning Based Simulated Annealing

Official implementation of **Reinforcement Learning Based Simulated Annealing (RL Based SA)**, published at AAMAS 2025.

RL Based SA formulates simulated annealing as a reinforcement-learning problem and trains the neighbor proposal policy with proximal policy optimization (PPO). The method extends Neural SA by adding the change in energy, `ΔE`, to the policy state and by using LSTMs to model dependencies across the full annealing trajectory. The Metropolis acceptance rule and exponential cooling schedule remain fixed.

- **Paper:** [Reinforcement Learning Based Simulated Annealing](https://dl.acm.org/doi/10.5555/3709347.3743807)
- **First author:** Nathan Qiu
- **Co-author:** Daniel Liang
- **Affiliation:** Stony Brook University

## Benchmarks

The paper evaluates RL Based SA on both discrete and continuous optimization problems:

- Discrete: Knapsack, Bin Packing, and Traveling Salesperson Problem (TSP)
- Continuous: Rosenbrock, Ackley, and Eggholder functions

The repository also contains configurations for additional continuous test functions used during development.

## Branches

| Branch | Description |
| --- | --- |
| [`main`](https://github.com/nathanqiu07/RL-Based-SA-Public/tree/main) | MLP implementation with `ΔE` added to the state |
| [`LSTM`](https://github.com/nathanqiu07/RL-Based-SA-Public/tree/LSTM) | LSTM implementation that uses annealing trajectory history |
| [`original-neural-sa`](https://github.com/nathanqiu07/RL-Based-SA-Public/tree/original-neural-sa) | Original Neural SA and comparison baselines |

Use `main` for the added-`ΔE` experiments and `LSTM` for the recurrent experiments reported in the paper.

## Installation

Python 3.10 or newer is recommended. The repository's original setup targets Python 3.10.11, PyTorch 1.13.0, and CUDA 11.7.

```bash
python3 -m pip install --upgrade --no-deps pip
python3 -m pip install torch==1.13.0+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python3 -m pip install -r requirements.txt
export PYTHONPATH="${PYTHONPATH}:$PWD"
```

Install the PyTorch build appropriate for your CUDA or CPU environment if CUDA 11.7 is unavailable.

## Running experiments

Experiments are configured with [Hydra](https://hydra.cc/). Configuration files are located in `scripts/conf/experiment/` and use the form `<problem>_<method>.yaml`.

Train a PPO proposal policy:

```bash
python3 scripts/main.py +experiment=knapsack_ppo
```

Override configuration values from the command line:

```bash
python3 scripts/main.py +experiment=knapsack_ppo \
  ++problem_dim=100 \
  ++sa.outer_steps=500
```

The principal configuration dataclasses are defined in `neuralsa/configs.py`. Fields under `SAConfig` and `TrainingConfig` are overridden with the `sa.` and `training.` prefixes, respectively. Trained actor weights are written to `outputs/models/`.

### Evaluation

Evaluate a trained model using the corresponding experiment configuration:

```bash
python3 scripts/eval.py +experiment=knapsack_ppo
python3 scripts/print_results.py +experiment=knapsack_ppo
```

Evaluation results are written to `outputs/results/<problem>/`.

### TSP data

Generate a TSP dataset before running TSP experiments:

```bash
python3 datasets/generate_data.py --name test --problem tsp --graph_sizes 20
```

## Citation

If you use this repository, please cite:

```bibtex
@inproceedings{10.5555/3709347.3743807,
  author    = {Qiu, Nathan and Liang, Daniel},
  title     = {Reinforcement Learning Based Simulated Annealing},
  year      = {2025},
  isbn      = {9798400714269},
  publisher = {International Foundation for Autonomous Agents and Multiagent Systems},
  booktitle = {Proceedings of the 24th International Conference on Autonomous Agents and Multiagent Systems},
  pages     = {1718--1726},
  doi       = {10.5555/3709347.3743807},
  url       = {https://dl.acm.org/doi/10.5555/3709347.3743807},
  series    = {AAMAS '25}
}
```

## License

See [LICENSE](LICENSE) for licensing terms.
