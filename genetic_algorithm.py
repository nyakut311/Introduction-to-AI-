"""
Genetic Algorithm for finding the global maximum of:
    f(x) = 1 + (e^x * sin(pi*x) - 1) / x
on the interval [1.500, 3.500]

Supports multiple selection methods, encoding types, and logging for analysis.
"""

import numpy as np
import random
import math
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import json
from copy import deepcopy

# ─────────────────────────────────────────────
# Objective function
# ─────────────────────────────────────────────

def fitness(x):
    """Objective function to MAXIMISE."""
    return 1 + (math.exp(x) * math.sin(math.pi * x) - 1) / x

X_MIN, X_MAX = 1.500, 3.500
REQUIRED_ACCURACY = 0.001

# ─────────────────────────────────────────────
# Encoding / Decoding
# ─────────────────────────────────────────────

def num_bits_needed(x_min, x_max, accuracy):
    """Calculate number of bits needed for given accuracy."""
    return math.ceil(math.log2((x_max - x_min) / accuracy))

def encode_binary(x, x_min, x_max, n_bits):
    """Encode a real value to a binary chromosome."""
    x = max(x_min, min(x_max, x))
    int_val = int((x - x_min) / (x_max - x_min) * (2**n_bits - 1))
    return format(int_val, f'0{n_bits}b')

def decode_binary(chromosome, x_min, x_max, n_bits):
    """Decode binary chromosome to real value."""
    int_val = int(chromosome, 2)
    return x_min + int_val * (x_max - x_min) / (2**n_bits - 1)

def decode_gray(chromosome, x_min, x_max, n_bits):
    """Decode Gray-coded chromosome to real value."""
    # Gray to binary
    binary = chromosome[0]
    for i in range(1, len(chromosome)):
        binary += str(int(binary[-1]) ^ int(chromosome[i]))
    return decode_binary(binary, x_min, x_max, n_bits)

def encode_gray(x, x_min, x_max, n_bits):
    """Encode real value to Gray code."""
    binary = encode_binary(x, x_min, x_max, n_bits)
    gray = binary[0]
    for i in range(1, len(binary)):
        gray += str(int(binary[i-1]) ^ int(binary[i]))
    return gray

# ─────────────────────────────────────────────
# Population initialisation
# ─────────────────────────────────────────────

def init_population(pop_size, n_bits):
    """Create a random initial population of binary strings."""
    return [''.join(random.choice('01') for _ in range(n_bits)) for _ in range(pop_size)]

# ─────────────────────────────────────────────
# Selection methods
# ─────────────────────────────────────────────

def roulette_wheel_selection(population, fitnesses):
    """Fitness-proportionate (roulette wheel) selection."""
    min_fit = min(fitnesses)
    adjusted = [f - min_fit + 1e-6 for f in fitnesses]
    total = sum(adjusted)
    probs = [f / total for f in adjusted]
    selected = []
    for _ in range(len(population)):
        r = random.random()
        cumulative = 0
        for i, p in enumerate(probs):
            cumulative += p
            if r <= cumulative:
                selected.append(population[i])
                break
        else:
            selected.append(population[-1])
    return selected

def tournament_selection(population, fitnesses, k=3):
    """Tournament selection with tournament size k."""
    selected = []
    for _ in range(len(population)):
        contestants = random.sample(range(len(population)), k)
        winner = max(contestants, key=lambda i: fitnesses[i])
        selected.append(population[winner])
    return selected

def rank_selection(population, fitnesses):
    """Rank-based selection."""
    n = len(population)
    sorted_indices = sorted(range(n), key=lambda i: fitnesses[i])
    ranks = [0] * n
    for rank, idx in enumerate(sorted_indices):
        ranks[idx] = rank + 1
    total_rank = sum(ranks)
    probs = [r / total_rank for r in ranks]
    selected = []
    for _ in range(n):
        r = random.random()
        cumulative = 0
        for i, p in enumerate(probs):
            cumulative += p
            if r <= cumulative:
                selected.append(population[i])
                break
        else:
            selected.append(population[-1])
    return selected

def sus_selection(population, fitnesses):
    """Stochastic Universal Sampling (SUS)."""
    n = len(population)
    min_fit = min(fitnesses)
    adjusted = [f - min_fit + 1e-6 for f in fitnesses]
    total = sum(adjusted)
    ptr_dist = total / n
    start = random.uniform(0, ptr_dist)
    pointers = [start + i * ptr_dist for i in range(n)]
    selected = []
    cumulative = 0
    idx = 0
    for ptr in pointers:
        while cumulative < ptr and idx < n - 1:
            cumulative += adjusted[idx]
            idx += 1
        selected.append(population[idx - 1])
    return selected

SELECTION_METHODS = {
    'roulette': roulette_wheel_selection,
    'tournament': tournament_selection,
    'rank': rank_selection,
    'sus': sus_selection,
}

# ─────────────────────────────────────────────
# Crossover operators
# ─────────────────────────────────────────────

def single_point_crossover(p1, p2, prob):
    if random.random() < prob:
        pt = random.randint(1, len(p1) - 1)
        return p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]
    return p1, p2

def two_point_crossover(p1, p2, prob):
    if random.random() < prob:
        pts = sorted(random.sample(range(1, len(p1)), 2))
        c1 = p1[:pts[0]] + p2[pts[0]:pts[1]] + p1[pts[1]:]
        c2 = p2[:pts[0]] + p1[pts[0]:pts[1]] + p2[pts[1]:]
        return c1, c2
    return p1, p2

def uniform_crossover(p1, p2, prob):
    if random.random() < prob:
        c1 = ''.join(p1[i] if random.random() < 0.5 else p2[i] for i in range(len(p1)))
        c2 = ''.join(p2[i] if random.random() < 0.5 else p1[i] for i in range(len(p1)))
        return c1, c2
    return p1, p2

# ─────────────────────────────────────────────
# Mutation
# ─────────────────────────────────────────────

def bit_flip_mutation(chromosome, prob):
    return ''.join(
        ('1' if b == '0' else '0') if random.random() < prob else b
        for b in chromosome
    )

# ─────────────────────────────────────────────
# Main GA
# ─────────────────────────────────────────────

class GeneticAlgorithm:
    def __init__(self,
                 pop_size=100,
                 crossover_prob=0.8,
                 mutation_prob=0.01,
                 max_generations=200,
                 encoding='binary',        # 'binary' or 'gray'
                 selection='tournament',   # 'roulette','tournament','rank','sus'
                 crossover_op='single',    # 'single','two','uniform'
                 elitism=True,
                 seed=None):

        self.pop_size = pop_size
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.max_generations = max_generations
        self.encoding = encoding
        self.selection = selection
        self.crossover_op = crossover_op
        self.elitism = elitism
        self.seed = seed

        self.n_bits = num_bits_needed(X_MIN, X_MAX, REQUIRED_ACCURACY)

        # Choose encode/decode functions
        if encoding == 'gray':
            self._encode = lambda x: encode_gray(x, X_MIN, X_MAX, self.n_bits)
            self._decode = lambda c: decode_gray(c, X_MIN, X_MAX, self.n_bits)
        else:
            self._encode = lambda x: encode_binary(x, X_MIN, X_MAX, self.n_bits)
            self._decode = lambda c: decode_binary(c, X_MIN, X_MAX, self.n_bits)

        # Choose crossover operator
        ops = {'single': single_point_crossover,
               'two': two_point_crossover,
               'uniform': uniform_crossover}
        self._crossover = ops[crossover_op]

    def _evaluate(self, population):
        return [fitness(self._decode(c)) for c in population]

    def run(self):
        if self.seed is not None:
            random.seed(self.seed)
            np.random.seed(self.seed)

        # Initialise population
        population = init_population(self.pop_size, self.n_bits)
        fitnesses = self._evaluate(population)

        history_best = []
        history_avg = []

        best_chrom = population[np.argmax(fitnesses)]
        best_fit = max(fitnesses)

        for gen in range(self.max_generations):
            # Selection
            sel_fn = SELECTION_METHODS[self.selection]
            if self.selection == 'tournament':
                mating_pool = sel_fn(population, fitnesses, k=3)
            else:
                mating_pool = sel_fn(population, fitnesses)

            # Crossover + mutation
            new_pop = []
            for i in range(0, self.pop_size - 1, 2):
                p1 = mating_pool[i]
                p2 = mating_pool[i + 1] if i + 1 < self.pop_size else mating_pool[0]
                c1, c2 = self._crossover(p1, p2, self.crossover_prob)
                new_pop.append(bit_flip_mutation(c1, self.mutation_prob))
                new_pop.append(bit_flip_mutation(c2, self.mutation_prob))

            # Trim or pad to pop_size
            new_pop = new_pop[:self.pop_size]
            if len(new_pop) < self.pop_size:
                new_pop.append(mating_pool[0])

            # Elitism – preserve best individual
            if self.elitism:
                worst_idx = int(np.argmin(self._evaluate(new_pop)))
                new_pop[worst_idx] = best_chrom

            population = new_pop
            fitnesses = self._evaluate(population)

            gen_best_idx = int(np.argmax(fitnesses))
            gen_best_fit = fitnesses[gen_best_idx]

            if gen_best_fit > best_fit:
                best_fit = gen_best_fit
                best_chrom = population[gen_best_idx]

            history_best.append(best_fit)
            history_avg.append(sum(fitnesses) / len(fitnesses))

        best_x = self._decode(best_chrom)
        return {
            'best_x': best_x,
            'best_fitness': best_fit,
            'history_best': history_best,
            'history_avg': history_avg,
            'generations': self.max_generations,
        }


# ─────────────────────────────────────────────
# Experiment runner
# ─────────────────────────────────────────────

def run_multiple(config, n_runs=20):
    """Run GA n_runs times and collect statistics."""
    results_x = []
    results_f = []
    all_histories = []

    for run_i in range(n_runs):
        config_run = deepcopy(config)
        config_run['seed'] = run_i * 42
        ga = GeneticAlgorithm(**config_run)
        res = ga.run()
        results_x.append(res['best_x'])
        results_f.append(res['best_fitness'])
        all_histories.append(res['history_best'])

    return {
        'mean_x': np.mean(results_x),
        'std_x': np.std(results_x),
        'mean_f': np.mean(results_f),
        'std_f': np.std(results_f),
        'best_x': results_x[int(np.argmax(results_f))],
        'best_f': max(results_f),
        'all_histories': all_histories,
        'results_x': results_x,
        'results_f': results_f,
    }


# ─────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────

def plot_function():
    xs = np.linspace(X_MIN, X_MAX, 1000)
    ys = [fitness(x) for x in xs]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(xs, ys, 'b-', linewidth=2)
    ax.set_xlabel('x')
    ax.set_ylabel('f(x)')
    ax.set_title('Objective Function f(x) = 1 + (eˣ·sin(πx) − 1)/x')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('/home/claude/fig_function.png', dpi=150)
    plt.close()

def plot_convergence(histories, title, filename, label='run'):
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, h in enumerate(histories):
        ax.plot(h, alpha=0.3, linewidth=0.8)
    mean_hist = np.mean(histories, axis=0)
    ax.plot(mean_hist, 'r-', linewidth=2, label='Mean best fitness')
    ax.set_xlabel('Generation')
    ax.set_ylabel('Best Fitness')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'/home/claude/{filename}', dpi=150)
    plt.close()

def plot_param_comparison(param_values, mean_fs, std_fs, param_name, filename):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(range(len(param_values)), mean_fs, yerr=std_fs, fmt='o-',
                capsize=5, linewidth=2, markersize=8)
    ax.set_xticks(range(len(param_values)))
    ax.set_xticklabels([str(v) for v in param_values])
    ax.set_xlabel(param_name)
    ax.set_ylabel('Mean Best Fitness ± Std')
    ax.set_title(f'Effect of {param_name} on GA Performance')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'/home/claude/{filename}', dpi=150)
    plt.close()

def plot_selection_comparison(results_dict, filename):
    methods = list(results_dict.keys())
    mean_fs = [results_dict[m]['mean_f'] for m in methods]
    std_fs  = [results_dict[m]['std_f']  for m in methods]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(methods, mean_fs, color=['#4C72B0','#DD8452','#55A868','#C44E52'],
                  yerr=std_fs, capsize=6, edgecolor='black')
    ax.set_xlabel('Selection Method')
    ax.set_ylabel('Mean Best Fitness')
    ax.set_title('Selection Method Comparison (20 runs each)')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'/home/claude/{filename}', dpi=150)
    plt.close()

def plot_selection_convergence(results_dict, filename):
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ['#4C72B0','#DD8452','#55A868','#C44E52']
    for (method, res), col in zip(results_dict.items(), colors):
        mean_hist = np.mean(res['all_histories'], axis=0)
        ax.plot(mean_hist, label=method.capitalize(), linewidth=2, color=col)
    ax.set_xlabel('Generation')
    ax.set_ylabel('Mean Best Fitness')
    ax.set_title('Convergence Curves by Selection Method')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'/home/claude/{filename}', dpi=150)
    plt.close()


# ─────────────────────────────────────────────
# Main experiment suite
# ─────────────────────────────────────────────

if __name__ == '__main__':
    N_RUNS = 20
    BASE_CONFIG = dict(
        pop_size=100,
        crossover_prob=0.8,
        mutation_prob=0.01,
        max_generations=150,
        encoding='binary',
        selection='tournament',
        crossover_op='single',
        elitism=True,
    )

    print(f"Number of bits needed: {num_bits_needed(X_MIN, X_MAX, REQUIRED_ACCURACY)}")
    print("Running experiments...\n")

    # --- Plot objective function ---
    plot_function()
    print("✓ Objective function plot saved.")

    # --- Baseline run ---
    baseline = run_multiple(BASE_CONFIG, N_RUNS)
    plot_convergence(baseline['all_histories'], 'Baseline GA Convergence (20 runs)',
                     'fig_convergence_baseline.png')
    print(f"Baseline: mean_x={baseline['mean_x']:.5f}, best_x={baseline['best_x']:.5f}, "
          f"best_f={baseline['best_f']:.6f}")

    # ── Population size experiment ──
    pop_sizes = [20, 50, 100, 200, 500]
    pop_results = []
    for ps in pop_sizes:
        cfg = {**BASE_CONFIG, 'pop_size': ps}
        r = run_multiple(cfg, N_RUNS)
        pop_results.append(r)
        print(f"  pop={ps}: mean_f={r['mean_f']:.6f} ± {r['std_f']:.6f}  best_x={r['best_x']:.5f}")
    plot_param_comparison(pop_sizes, [r['mean_f'] for r in pop_results],
                          [r['std_f'] for r in pop_results],
                          'Population Size', 'fig_pop_size.png')
    print("✓ Population size experiment done.")

    # ── Crossover probability experiment ──
    crossover_probs = [0.3, 0.5, 0.7, 0.8, 0.9, 1.0]
    cx_results = []
    for cp in crossover_probs:
        cfg = {**BASE_CONFIG, 'crossover_prob': cp}
        r = run_multiple(cfg, N_RUNS)
        cx_results.append(r)
        print(f"  cx={cp}: mean_f={r['mean_f']:.6f} ± {r['std_f']:.6f}  best_x={r['best_x']:.5f}")
    plot_param_comparison(crossover_probs, [r['mean_f'] for r in cx_results],
                          [r['std_f'] for r in cx_results],
                          'Crossover Probability', 'fig_crossover_prob.png')
    print("✓ Crossover probability experiment done.")

    # ── Mutation probability experiment ──
    mut_probs = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
    mut_results = []
    for mp in mut_probs:
        cfg = {**BASE_CONFIG, 'mutation_prob': mp}
        r = run_multiple(cfg, N_RUNS)
        mut_results.append(r)
        print(f"  mut={mp}: mean_f={r['mean_f']:.6f} ± {r['std_f']:.6f}  best_x={r['best_x']:.5f}")
    plot_param_comparison(mut_probs, [r['mean_f'] for r in mut_results],
                          [r['std_f'] for r in mut_results],
                          'Mutation Probability', 'fig_mutation_prob.png')
    print("✓ Mutation probability experiment done.")

    # ── Selection method comparison (Stage II) ──
    selection_results = {}
    for method in ['roulette', 'tournament', 'rank', 'sus']:
        cfg = {**BASE_CONFIG, 'selection': method}
        r = run_multiple(cfg, N_RUNS)
        selection_results[method] = r
        print(f"  {method}: mean_f={r['mean_f']:.6f} ± {r['std_f']:.6f}  best_x={r['best_x']:.5f}")
    plot_selection_comparison(selection_results, 'fig_selection_comparison.png')
    plot_selection_convergence(selection_results, 'fig_selection_convergence.png')
    print("✓ Selection method comparison done.")

    # ── Best final configuration ──
    best_config = dict(
        pop_size=200,
        crossover_prob=0.8,
        mutation_prob=0.01,
        max_generations=150,
        encoding='binary',
        selection='tournament',
        crossover_op='single',
        elitism=True,
    )
    final_result = run_multiple(best_config, N_RUNS)
    plot_convergence(final_result['all_histories'],
                     'Optimised GA Convergence (20 runs)',
                     'fig_convergence_final.png')

    print(f"\n=== FINAL RESULT ===")
    print(f"Best x     : {final_result['best_x']:.6f}")
    print(f"Best f(x)  : {final_result['best_f']:.8f}")
    print(f"Mean x     : {final_result['mean_x']:.6f} ± {final_result['std_x']:.6f}")
    print(f"Mean f(x)  : {final_result['mean_f']:.8f} ± {final_result['std_f']:.8f}")

    # Save all results to JSON for report
    summary = {
        'n_bits': num_bits_needed(X_MIN, X_MAX, REQUIRED_ACCURACY),
        'baseline': {k: v for k, v in baseline.items() if k != 'all_histories'},
        'pop_sizes': pop_sizes,
        'pop_mean_f': [r['mean_f'] for r in pop_results],
        'pop_std_f': [r['std_f'] for r in pop_results],
        'pop_best_x': [r['best_x'] for r in pop_results],
        'crossover_probs': crossover_probs,
        'cx_mean_f': [r['mean_f'] for r in cx_results],
        'cx_std_f': [r['std_f'] for r in cx_results],
        'mut_probs': mut_probs,
        'mut_mean_f': [r['mean_f'] for r in mut_results],
        'mut_std_f': [r['std_f'] for r in mut_results],
        'selection': {m: {k: v for k, v in res.items() if k != 'all_histories'}
                      for m, res in selection_results.items()},
        'final': {k: v for k, v in final_result.items() if k != 'all_histories'},
    }

    with open('/home/claude/results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print("\n✓ All results saved to results.json")
