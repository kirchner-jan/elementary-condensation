"""
Condensation: Implementation of Sam Eisenstat's Theory of Concepts
==================================================================

This module implements the core framework from "Condensation: a theory of
concepts" (Eisenstat 2025), following the definitions and theorems in the paper.

The key idea: instead of optimizing representations purely for compression
(Shannon), condensation optimizes for answering *subsets* of questions efficiently.
This forces the encoding into meaningful "droplets" — latent variables that
correspond to genuine concepts.

Core objects:
  - RandomVariableModel: A joint distribution over a finite set of observed
    random variables X_i, indexed by I.
  - LatentVariableModel: An extension that posits latent variables Y_A,
    indexed by non-empty subsets A ⊆ I, such that each X_i can be recovered
    from the Y_A with i ∈ A.

Core scores (lower is better, bounded below by H(X_A)):
  - Simple score σ(A): sum of H(Y_B) for all B intersecting A
  - Conditioned score χ(A): sum of H(Y_B | Y_{⊋B}) for all B intersecting A
  - Reconstruction score ρ(A): H(Y_{⊇A} | X_A)

Perfect condensation: χ(A) = H(X_A) for all A.

References:
  - Eisenstat (2025), "Condensation: a theory of concepts"
    https://www.sameisenstat.net/doc/condensation-25-07.pdf
  - Demski (2025), "Condensation" (LessWrong review)
    https://www.lesswrong.com/posts/BstHXPgQyfeNnLjjp/condensation
  - Gillen & Daniel C (2026), "A summary of Condensation and its relation
    to Natural Latents"
"""

import numpy as np
from itertools import chain, combinations
from typing import Dict, Tuple, List, Optional, Set, FrozenSet
from dataclasses import dataclass, field
from collections import defaultdict
import warnings


# =============================================================================
# 1. COMBINATORIAL UTILITIES
# =============================================================================

def powerset_nonempty(s: set) -> List[frozenset]:
    """Return all non-empty subsets of s, as frozensets, ordered by size."""
    s = list(s)
    result = []
    for r in range(1, len(s) + 1):
        for combo in combinations(s, r):
            result.append(frozenset(combo))
    return result


def supersets_strict(A: frozenset, index_set: set) -> List[frozenset]:
    """Return all non-empty subsets B of index_set such that B ⊋ A."""
    return [B for B in powerset_nonempty(index_set) if A < B]  # strict superset


def supersets_weak(A: frozenset, index_set: set) -> List[frozenset]:
    """Return all non-empty subsets B of index_set such that B ⊇ A."""
    return [B for B in powerset_nonempty(index_set) if A <= B]


def intersecting_subsets(A: frozenset, index_set: set) -> List[frozenset]:
    """Return all non-empty subsets B of index_set such that B ∩ A ≠ ∅."""
    return [B for B in powerset_nonempty(index_set) if B & A]


def contributing_to_i(i, index_set: set) -> List[frozenset]:
    """Return all non-empty subsets B of index_set with i ∈ B."""
    return [B for B in powerset_nonempty(index_set) if i in B]


# =============================================================================
# 2. INFORMATION-THEORETIC PRIMITIVES
# =============================================================================

def entropy(probs: np.ndarray) -> float:
    """Shannon entropy H(X) of a discrete distribution.
    
    Args:
        probs: 1D array of probabilities (must sum to 1).
    Returns:
        Entropy in nats.
    """
    p = probs[probs > 0]
    return -np.sum(p * np.log(p))


def joint_entropy_from_table(joint: np.ndarray) -> float:
    """H(X_1, ..., X_n) from a joint probability table (arbitrary shape)."""
    flat = joint.flatten()
    return entropy(flat)


def conditional_entropy_XgivenY(joint_XY: np.ndarray) -> float:
    """H(X|Y) where joint_XY[x, y] = P(X=x, Y=y).
    
    Uses H(X|Y) = H(X,Y) - H(Y).
    """
    H_XY = joint_entropy_from_table(joint_XY)
    # Marginal of Y
    p_Y = joint_XY.sum(axis=0)
    H_Y = entropy(p_Y)
    return H_XY - H_Y


def mutual_information(joint_XY: np.ndarray) -> float:
    """I(X;Y) from joint table."""
    p_X = joint_XY.sum(axis=1)
    p_Y = joint_XY.sum(axis=0)
    H_X = entropy(p_X)
    H_Y = entropy(p_Y)
    H_XY = joint_entropy_from_table(joint_XY)
    return H_X + H_Y - H_XY


def conditional_mutual_information(joint_XYZ: np.ndarray) -> float:
    """I(X;Y|Z) from a 3D joint table joint_XYZ[x,y,z] = P(X=x,Y=y,Z=z).
    
    Uses I(X;Y|Z) = H(X,Z) + H(Y,Z) - H(X,Y,Z) - H(Z).
    """
    # Marginals
    p_XZ = joint_XYZ.sum(axis=1)  # sum over Y
    p_YZ = joint_XYZ.sum(axis=0)  # sum over X
    p_Z = joint_XYZ.sum(axis=(0, 1))  # sum over X,Y
    
    H_XZ = joint_entropy_from_table(p_XZ)
    H_YZ = joint_entropy_from_table(p_YZ)
    H_XYZ = joint_entropy_from_table(joint_XYZ)
    H_Z = entropy(p_Z)
    
    return H_XZ + H_YZ - H_XYZ - H_Z


def interaction_information(joint_XYZ: np.ndarray) -> float:
    """I(X;Y;Z) = I(X;Y) - I(X;Y|Z).
    
    Note: can be negative! This is important for condensation —
    negative interaction information is what prevents perfect condensation
    in some cases.
    """
    # I(X;Y)
    p_XY = joint_XYZ.sum(axis=2)
    I_XY = mutual_information(p_XY)
    # I(X;Y|Z)
    I_XY_Z = conditional_mutual_information(joint_XYZ)
    return I_XY - I_XY_Z


# =============================================================================
# 3. JOINT DISTRIBUTION REPRESENTATION
# =============================================================================

@dataclass
class JointDistribution:
    """A joint distribution over discrete random variables.
    
    The distribution is stored as a dictionary mapping tuples of outcomes
    to probabilities. Each variable is identified by an index in I.
    
    Attributes:
        I: The index set (e.g., {0, 1, 2}).
        table: Dict mapping outcome-tuples to probabilities.
               Key format: tuple of (var_index, outcome) pairs, sorted by var_index.
    """
    I: set
    _probs: Dict[tuple, float] = field(default_factory=dict)
    
    def __post_init__(self):
        self._sorted_I = sorted(self.I)
    
    def set_prob(self, assignment: Dict[int, int], prob: float):
        """Set P(X_{i_1}=v_1, ..., X_{i_n}=v_n) = prob."""
        key = tuple(assignment[i] for i in self._sorted_I)
        self._probs[key] = prob
    
    def get_prob(self, assignment: Dict[int, int]) -> float:
        key = tuple(assignment[i] for i in self._sorted_I)
        return self._probs.get(key, 0.0)
    
    def outcomes(self, var_idx: int) -> set:
        """Get the set of possible outcomes for variable var_idx."""
        pos = self._sorted_I.index(var_idx)
        return {k[pos] for k in self._probs if self._probs[k] > 0}
    
    def marginal_entropy(self, subset: frozenset) -> float:
        """H(X_A) for A = subset."""
        if not subset:
            return 0.0
        positions = [self._sorted_I.index(i) for i in sorted(subset)]
        marginal = defaultdict(float)
        for key, prob in self._probs.items():
            mkey = tuple(key[p] for p in positions)
            marginal[mkey] += prob
        probs = np.array(list(marginal.values()))
        return entropy(probs)
    
    def total_prob(self) -> float:
        return sum(self._probs.values())
    
    def validate(self):
        total = self.total_prob()
        assert abs(total - 1.0) < 1e-10, f"Probabilities sum to {total}, not 1.0"


# =============================================================================
# 4. LATENT VARIABLE MODEL
# =============================================================================

@dataclass
class LatentVariableModel:
    """A latent variable model for a random variable model.
    
    Following Definition 3.2: For a random variable model (Ω, (X_i)_{i∈I}),
    a latent variable model consists of:
      - Latent variables (Y_A)_{A ∈ P⁺(I)}, indexed by non-empty subsets of I
      - Each X_i is a (deterministic) function of (Y_A : i ∈ A)
    
    For discrete finite distributions, we represent this as a joint distribution
    over all variables (both X_i and Y_A), where the functional constraints
    are encoded in the support of the distribution.
    
    Implementation: We store the full joint distribution as a dict mapping
    complete assignments (for all X_i and Y_A) to probabilities.
    """
    I: set  # Index set for observed variables
    
    # For each non-empty subset A of I, the set of possible values for Y_A
    latent_ranges: Dict[frozenset, list] = field(default_factory=dict)
    
    # The full joint distribution over all variables
    # Key: dict mapping variable names to values
    #   - observed vars: ("X", i) -> value
    #   - latent vars: ("Y", A) -> value  (A is a frozenset)
    # We store as a list of (assignment_dict, probability) pairs
    _joint: List[Tuple[dict, float]] = field(default_factory=list)
    
    def __post_init__(self):
        self._P_plus_I = powerset_nonempty(self.I)
        # Initialize trivial latent ranges if not provided
        for A in self._P_plus_I:
            if A not in self.latent_ranges:
                self.latent_ranges[A] = [0]  # Constant/trivial
    
    def add_atom(self, x_vals: Dict[int, int], y_vals: Dict[frozenset, int], prob: float):
        """Add a probability atom to the joint distribution.
        
        Args:
            x_vals: {i: value} for each observed variable X_i
            y_vals: {A: value} for each latent variable Y_A
            prob: probability of this joint assignment
        """
        assignment = {}
        for i, v in x_vals.items():
            assignment[("X", i)] = v
        for A, v in y_vals.items():
            assignment[("Y", A)] = v
        self._joint.append((assignment, prob))
    
    def _get_joint_table_for_vars(self, var_names: list) -> Tuple[np.ndarray, list]:
        """Build a joint probability table for a subset of variables.
        
        Returns:
            (table, outcome_lists) where table[i1, i2, ...] = P(V1=o1, V2=o2, ...)
            and outcome_lists[k] is the list of outcomes for variable k.
        """
        # Collect all outcomes for each variable
        outcomes_per_var = []
        for vname in var_names:
            outcomes = sorted(set(a[vname] for a, p in self._joint if vname in a and p > 0))
            if not outcomes:
                outcomes = [0]
            outcomes_per_var.append(outcomes)
        
        # Build lookup indices
        outcome_to_idx = []
        for outcomes in outcomes_per_var:
            outcome_to_idx.append({v: i for i, v in enumerate(outcomes)})
        
        shape = tuple(len(o) for o in outcomes_per_var)
        table = np.zeros(shape)
        
        for assignment, prob in self._joint:
            if prob <= 0:
                continue
            try:
                idx = tuple(outcome_to_idx[k][assignment[vname]] 
                           for k, vname in enumerate(var_names))
                table[idx] += prob
            except KeyError:
                continue
        
        return table, outcomes_per_var
    
    def H_latent(self, A: frozenset) -> float:
        """H(Y_A) — entropy of a single latent variable."""
        table, _ = self._get_joint_table_for_vars([("Y", A)])
        return entropy(table.flatten())
    
    def H_latent_given_latents(self, A: frozenset, given: List[frozenset]) -> float:
        """H(Y_A | Y_{B1}, Y_{B2}, ...) — conditional entropy of Y_A given other latents.
        
        Uses H(Y_A | Y_given) = H(Y_A, Y_given) - H(Y_given).
        """
        if not given:
            return self.H_latent(A)
        
        all_vars = [("Y", A)] + [("Y", B) for B in given]
        joint_table, _ = self._get_joint_table_for_vars(all_vars)
        H_joint = joint_entropy_from_table(joint_table)
        
        given_vars = [("Y", B) for B in given]
        given_table, _ = self._get_joint_table_for_vars(given_vars)
        H_given = joint_entropy_from_table(given_table)
        
        return max(0.0, H_joint - H_given)  # Clip numerical errors
    
    def H_observed(self, A: frozenset) -> float:
        """H(X_A) — joint entropy of observed variables in A."""
        if not A:
            return 0.0
        obs_vars = [("X", i) for i in sorted(A)]
        table, _ = self._get_joint_table_for_vars(obs_vars)
        return joint_entropy_from_table(table)
    
    def H_latents_given_observed(self, latent_indices: List[frozenset], 
                                  obs_subset: frozenset) -> float:
        """H(Y_{B1}, Y_{B2}, ... | X_A) — for reconstruction score."""
        latent_vars = [("Y", B) for B in latent_indices]
        obs_vars = [("X", i) for i in sorted(obs_subset)]
        
        all_vars = latent_vars + obs_vars
        H_all = joint_entropy_from_table(self._get_joint_table_for_vars(all_vars)[0])
        H_obs = joint_entropy_from_table(self._get_joint_table_for_vars(obs_vars)[0])
        
        return max(0.0, H_all - H_obs)
    
    # -----------------------------------------------------------------
    # SCORING FUNCTIONS (Definition 3.3)
    # -----------------------------------------------------------------
    
    def simple_score(self, A: frozenset) -> float:
        """σ_L(A) = Σ_{B ∩ A ≠ ∅} H(Y_B)
        
        This is the "naive" retrieval cost: sum of entropies of all latents
        that contribute to any variable in A. It assumes each latent is
        encoded independently.
        """
        score = 0.0
        for B in self._P_plus_I:
            if B & A:  # B intersects A
                score += self.H_latent(B)
        return score
    
    def conditioned_score(self, A: frozenset) -> float:
        """χ_L(A) = Σ_{B ∩ A ≠ ∅} H(Y_B | Y_{⊋B})
        
        This is the "smart" retrieval cost: each latent is encoded
        *conditionally* on its strict supersets (which are always retrieved
        when it is). This is the central score of condensation theory.
        
        Intuition: if Y_{12} is always retrieved together with Y_{123},
        we can use Y_{123} to help encode Y_{12}, reducing the cost.
        """
        score = 0.0
        for B in self._P_plus_I:
            if B & A:
                # Y_{⊋B}: all strict supersets of B
                strict_supersets = [C for C in self._P_plus_I if B < C]
                score += self.H_latent_given_latents(B, strict_supersets)
        return score
    
    def reconstruction_score(self, A: frozenset) -> float:
        """ρ_L(A) = H(Y_{⊇A} | X_A)
        
        How much "extra" information is in the latents beyond what's needed
        to reconstruct X_A. In a perfect condensation, the latents contributing
        to A carry exactly the information in X_A, so ρ = 0 for singletons.
        """
        latent_indices = [B for B in self._P_plus_I if A <= B]
        return self.H_latents_given_observed(latent_indices, A)
    
    def is_perfect_condensation(self, tol: float = 1e-6) -> Tuple[bool, dict]:
        """Check if this is a perfect condensation (Definition 4.3).
        
        Perfect condensation: χ_L(A) = H(X_A) for all A ⊆ I.
        
        Returns:
            (is_perfect, details_dict) where details_dict maps each A
            to (chi_score, H_XA, gap).
        """
        details = {}
        is_perfect = True
        for A in self._P_plus_I:
            chi = self.conditioned_score(A)
            H_XA = self.H_observed(A)
            gap = chi - H_XA
            details[A] = {"chi": chi, "H_XA": H_XA, "gap": gap}
            if gap > tol:
                is_perfect = False
        return is_perfect, details
    
    def is_simply_perfect(self, tol: float = 1e-6) -> Tuple[bool, dict]:
        """Check if this is a simply-perfect condensation.
        
        Simply-perfect: σ_L(A) = H(X_A) for all A ⊆ I.
        This implies perfect condensation AND joint independence of all latents.
        """
        details = {}
        is_perfect = True
        for A in self._P_plus_I:
            sigma = self.simple_score(A)
            H_XA = self.H_observed(A)
            gap = sigma - H_XA
            details[A] = {"sigma": sigma, "H_XA": H_XA, "gap": gap}
            if gap > tol:
                is_perfect = False
        return is_perfect, details
    
    def print_score_report(self):
        """Print a comprehensive report of all scores."""
        print("=" * 70)
        print("CONDENSATION SCORE REPORT")
        print("=" * 70)
        print(f"Index set I = {self.I}")
        print(f"Number of latent variables: {len(self._P_plus_I)}")
        print()
        
        # Latent variable entropies
        print("--- Latent Variable Entropies ---")
        for A in sorted(self._P_plus_I, key=lambda x: (len(x), sorted(x))):
            h = self.H_latent(A)
            if h > 1e-10:
                print(f"  H(Y_{set(A)}) = {h:.4f}")
        print()
        
        # Scores for each subset
        print("--- Scores for each subset A ---")
        print(f"{'A':<20} {'H(X_A)':<10} {'σ(A)':<10} {'χ(A)':<10} {'ρ(A)':<10} {'χ-H gap':<10}")
        print("-" * 70)
        for A in sorted(self._P_plus_I, key=lambda x: (len(x), sorted(x))):
            H_XA = self.H_observed(A)
            sigma = self.simple_score(A)
            chi = self.conditioned_score(A)
            rho = self.reconstruction_score(A)
            gap = chi - H_XA
            print(f"  {str(set(A)):<18} {H_XA:<10.4f} {sigma:<10.4f} {chi:<10.4f} {rho:<10.4f} {gap:<10.4f}")
        
        print()
        is_perf, _ = self.is_perfect_condensation()
        is_sp, _ = self.is_simply_perfect()
        print(f"Perfect condensation:         {is_perf}")
        print(f"Simply-perfect condensation:  {is_sp}")
        print("=" * 70)


# =============================================================================
# 5. EXAMPLE BUILDERS
# =============================================================================

def build_independent_sources_example() -> LatentVariableModel:
    """Example 4.4 from the paper: Independent sources → simply-perfect condensation.
    
    Setup: 3 observed variables, each is a deterministic function of the
    latent variables that "contribute" to it. The latents are jointly independent.
    
    Specifically, we construct:
      - Y_{123} ~ Bernoulli(0.5) — "global" latent (contributes to all)
      - Y_{12}  ~ Bernoulli(0.5) — shared between X_1 and X_2
      - Y_{13}  ~ Bernoulli(0.5) — shared between X_1 and X_3
      - Y_{23}  ~ Bernoulli(0.5) — shared between X_2 and X_3
      - Y_{1}, Y_{2}, Y_{3} ~ Bernoulli(0.5) — private noise
      - All independent
      
      - X_i = (Y_A : i ∈ A)  (the tuple of all contributing latents)
    
    By Theorem 4.9, this is automatically a simply-perfect condensation.
    """
    I = {1, 2, 3}
    P_plus_I = powerset_nonempty(I)
    
    lvm = LatentVariableModel(I=I)
    
    # Set latent ranges: each Y_A is binary
    for A in P_plus_I:
        lvm.latent_ranges[A] = [0, 1]
    
    # Build joint distribution: all 2^7 = 128 combinations of latent values,
    # each equally likely (since all latents are independent Bernoulli(0.5))
    n_latents = len(P_plus_I)  # 7
    
    sorted_subsets = sorted(P_plus_I, key=lambda x: (len(x), sorted(x)))
    
    for bits in range(2**n_latents):
        y_vals = {}
        for k, A in enumerate(sorted_subsets):
            y_vals[A] = (bits >> k) & 1
        
        # X_i = tuple of (Y_A values for all A containing i)
        x_vals = {}
        for i in I:
            contributing = tuple(y_vals[A] for A in sorted_subsets if i in A)
            # Encode as a single integer for simplicity
            x_vals[i] = sum(v * (2**k) for k, v in enumerate(contributing))
        
        prob = 1.0 / (2**n_latents)
        lvm.add_atom(x_vals, y_vals, prob)
    
    return lvm


def build_biased_coins_example(n_coins: int = 3, n_bias_buckets: int = 4) -> LatentVariableModel:
    """Example 5.1 from the paper: Biased coins with unknown bias.
    
    Setup:
      - L ~ Uniform over {1/K, 2/K, ..., K/K} (discretized bias)
      - X_i | L ~ Bernoulli(L), conditionally independent given L
    
    The "right" condensation:
      - Y_{1,...,n} = b(L) (the bias, possibly bucketed)
      - Y_{i} = X_i (private noise / the individual flip)
      - All other Y_A = constant (trivial)
    
    This is an *approximate* condensation — not exactly perfect because
    a single coin flip doesn't fully determine the bias. The conditioned-
    score gap *worsens* as n_bias_buckets increases (the global latent
    carries more entropy than any single X_i can determine, so χ({i})
    grows while H(X_i) stays fixed). The gap improves as n_coins increases
    relative to bucket count.
    
    Args:
        n_coins: Number of coins (size of index set I)
        n_bias_buckets: Number of discrete bias values
    """
    I = set(range(1, n_coins + 1))
    P_plus_I = powerset_nonempty(I)
    full_set = frozenset(I)
    
    lvm = LatentVariableModel(I=I)
    
    # Bias values: 1/K, 2/K, ..., K/K
    K = n_bias_buckets
    bias_values = [(k + 0.5) / K for k in range(K)]  # midpoints of buckets
    
    # Set up latent ranges
    for A in P_plus_I:
        if A == full_set:
            lvm.latent_ranges[A] = list(range(K))  # bias bucket index
        elif len(A) == 1:
            lvm.latent_ranges[A] = [0, 1]  # coin flip
        else:
            lvm.latent_ranges[A] = [0]  # trivial / constant
    
    # Build joint distribution
    # For each bias bucket b and each coin outcome sequence (x_1, ..., x_n):
    # P(L=b, X_1=x_1, ..., X_n=x_n) = (1/K) * Π_i bias^x_i * (1-bias)^(1-x_i)
    
    for b_idx, bias in enumerate(bias_values):
        for coin_bits in range(2**n_coins):
            x_vals = {}
            y_vals = {}
            prob = 1.0 / K
            
            for i in I:
                xi = (coin_bits >> (i - 1)) & 1
                x_vals[i] = xi
                prob *= bias**xi * (1 - bias)**(1 - xi)
            
            # Latent assignments
            y_vals[full_set] = b_idx
            for i in I:
                y_vals[frozenset({i})] = x_vals[i]
            # All other latents are trivial
            for A in P_plus_I:
                if A != full_set and len(A) != 1:
                    y_vals[A] = 0
            
            lvm.add_atom(x_vals, y_vals, prob)
    
    return lvm


def build_two_source_example() -> LatentVariableModel:
    """A minimal example with two independent sources affecting overlapping observations.
    
    Setup:
      - L_a, L_b are independent latent sources (binary)
      - X_1 depends on L_a only
      - X_2 depends on both L_a and L_b  
      - X_3 depends on L_b only
    
    Natural condensation:
      - Y_{1,2} = L_a (contributes to X_1, X_2)
      - Y_{2,3} = L_b (contributes to X_2, X_3)
      - Y_{i} = noise for X_i
      - Y_{1,2,3} = trivial (no global shared info beyond L_a, L_b)
    
    This has a clean structure: two independent sources, each affecting
    a contiguous pair of observations.
    """
    I = {1, 2, 3}
    P_plus_I = powerset_nonempty(I)
    
    lvm = LatentVariableModel(I=I)
    
    # L_a, L_b ~ Bernoulli(0.5), independent
    # X_1 = L_a  (deterministic)
    # X_2 = (L_a, L_b)  (knows both)
    # X_3 = L_b  (deterministic)
    
    # We'll encode:
    # Y_{1,2} = L_a     (shared info between X_1 and X_2)
    # Y_{2,3} = L_b     (shared info between X_2 and X_3)
    # Y_{1} = 0, Y_{2} = 0, Y_{3} = 0  (no private noise in this example)
    # Y_{1,3} = 0       (no direct shared info between X_1 and X_3)
    # Y_{1,2,3} = 0     (no global info)
    
    for la in [0, 1]:
        for lb in [0, 1]:
            x_vals = {1: la, 2: la * 2 + lb, 3: lb}
            y_vals = {
                frozenset({1}): 0,       # trivial
                frozenset({2}): 0,       # trivial
                frozenset({3}): 0,       # trivial
                frozenset({1, 2}): la,   # L_a
                frozenset({1, 3}): 0,    # trivial
                frozenset({2, 3}): lb,   # L_b
                frozenset({1, 2, 3}): 0, # trivial
            }
            prob = 0.25  # uniform over (L_a, L_b)
            lvm.add_atom(x_vals, y_vals, prob)
    
    # Update ranges
    lvm.latent_ranges[frozenset({1, 2})] = [0, 1]
    lvm.latent_ranges[frozenset({2, 3})] = [0, 1]
    
    return lvm


def build_hierarchical_tuple_lvm(assignment: str = "oracle",
                                  kG: int = 2, kS: int = 2, kE: int = 2
                                  ) -> LatentVariableModel:
    """Hierarchical tuple model: 4 observations, 2 blocks, simply-perfect oracle.

    Generative process (all sources independent, uniform):
        G   ~ Unif{0..kG-1}                global, affects all
        S_b ~ Unif{0..kS-1}  for b in 0,1  block-level, affects {0,1} or {2,3}
        e_i ~ Unif{0..kE-1}  for i in 0..3 per-dimension noise

        X_i = G * (kS*kE) + S_{block(i)} * kE + e_i

    so G, S, e are the base-(kG,kS,kE) "digits" of X_i, each recoverable
    from X_i alone. The oracle LVM (Y_I=G, Y_block=S_b, Y_{i}=e_i) is
    therefore simply-perfect by Theorem 4.9.

    The `assignment` argument selects how latents are placed on the lattice:
        "oracle"        Y_I=G, Y_{0,1}=S0, Y_{2,3}=S1, Y_{i}=e_i.
                        Simply-perfect; gap = 0 everywhere.
        "global_low"    G duplicated into the two block latents:
                        Y_{0,1}=(G,S0), Y_{2,3}=(G,S1), Y_{i}=e_i, Y_I trivial.
                        Gap = log(kG) at any A spanning both blocks.
        "global_bottom" G pushed into singletons:
                        Y_{0,1}=S0, Y_{2,3}=S1, Y_{i}=(G,e_i), Y_I trivial.
                        Gap = (|A|-1)·log(kG) at within-block subsets.
        "block_high"    Block latents merged into the global:
                        Y_I=(G,S0,S1), Y_{i}=e_i, pair latents trivial.
                        Gap = log(kS) at every A that misses a block.
        "flat"          Everything in Y_I (autoregressive / pure compression):
                        Y_I=(G,S0,S1,e0..e3), rest trivial.
                        Gap = H(X_I) - H(X_A) at every A ≠ I.
    """
    I = {0, 1, 2, 3}
    full = frozenset(I)
    P_plus_I = powerset_nonempty(I)

    lvm = LatentVariableModel(I=I)

    def encode(g, s, e):
        return g * (kS * kE) + s * kE + e

    n_atoms = kG * kS * kS * kE**4
    prob = 1.0 / n_atoms

    for g in range(kG):
        for s0 in range(kS):
            for s1 in range(kS):
                s_of = {0: s0, 1: s0, 2: s1, 3: s1}
                for e0 in range(kE):
                    for e1 in range(kE):
                        for e2 in range(kE):
                            for e3 in range(kE):
                                e_of = {0: e0, 1: e1, 2: e2, 3: e3}
                                x_vals = {i: encode(g, s_of[i], e_of[i]) for i in I}

                                y_vals = {A: 0 for A in P_plus_I}
                                if assignment == "oracle":
                                    y_vals[full] = g
                                    y_vals[frozenset({0, 1})] = s0
                                    y_vals[frozenset({2, 3})] = s1
                                    for i in I:
                                        y_vals[frozenset({i})] = e_of[i]
                                elif assignment == "global_low":
                                    y_vals[frozenset({0, 1})] = g * kS + s0
                                    y_vals[frozenset({2, 3})] = g * kS + s1
                                    for i in I:
                                        y_vals[frozenset({i})] = e_of[i]
                                elif assignment == "global_bottom":
                                    y_vals[frozenset({0, 1})] = s0
                                    y_vals[frozenset({2, 3})] = s1
                                    for i in I:
                                        y_vals[frozenset({i})] = g * kE + e_of[i]
                                elif assignment == "block_high":
                                    y_vals[full] = (g * kS + s0) * kS + s1
                                    for i in I:
                                        y_vals[frozenset({i})] = e_of[i]
                                elif assignment == "flat":
                                    key = g
                                    for v in (s0, s1, e0, e1, e2, e3):
                                        key = key * max(kS, kE) + v
                                    y_vals[full] = key
                                else:
                                    raise ValueError(f"unknown assignment {assignment!r}")

                                lvm.add_atom(x_vals, y_vals, prob)
    return lvm


def run_hierarchical_comparison(kG: int = 2, kS: int = 2, kE: int = 2):
    """Build the hierarchical tuple model under several latent assignments
    and print the conditioned-score gap χ(A) − H(X_A) for representative A.
    """
    I = {0, 1, 2, 3}
    variants = ["oracle", "global_low", "global_bottom", "block_high", "flat"]
    subsets = [frozenset({0}),
               frozenset({0, 1}),
               frozenset({0, 2}),
               frozenset({0, 1, 2}),
               frozenset(I)]

    print()
    print("╔" + "═" * 78 + "╗")
    print("║" + f" HIERARCHICAL TUPLE MODEL  (kG={kG}, kS={kS}, kE={kE}) ".center(78) + "║")
    print("║" + " gap = χ(A) − H(X_A), in nats; 0 ⇔ perfect at that A ".center(78) + "║")
    print("╚" + "═" * 78 + "╝")

    header = f"  {'assignment':<14}" + "".join(f"{str(set(A)):>14}" for A in subsets) + f"{'avg gap':>10}"
    print(header)
    print("  " + "─" * (len(header) - 2))

    lvms = {}
    for name in variants:
        lvm = build_hierarchical_tuple_lvm(name, kG, kS, kE)
        lvms[name] = lvm
        gaps = {A: lvm.conditioned_score(A) - lvm.H_observed(A) for A in subsets}
        all_gaps = [lvm.conditioned_score(A) - lvm.H_observed(A)
                    for A in powerset_nonempty(I)]
        avg = sum(all_gaps) / len(all_gaps)
        row = f"  {name:<14}" + "".join(f"{gaps[A]:>14.4f}" for A in subsets) + f"{avg:>10.4f}"
        print(row)

    is_sp, _ = lvms["oracle"].is_simply_perfect()
    print()
    print(f"  oracle simply-perfect: {is_sp}")
    print(f"  log(kG)={np.log(kG):.4f}  log(kS)={np.log(kS):.4f}  log(kE)={np.log(kE):.4f}")
    print()
    return lvms


def build_bad_autoregressive_example() -> LatentVariableModel:
    """Construct an autoregressive model — typically BAD condensation.
    
    The autoregressive approach: encode X_1 first, then X_2 given X_1,
    then X_3 given X_1,X_2. This is great for compression but terrible
    for answering questions about subsets.
    
    Here we use the same underlying distribution as build_two_source_example()
    but organize the latents autoregressively (all info in Y_{1,2,3}).
    """
    I = {1, 2, 3}
    P_plus_I = powerset_nonempty(I)
    
    lvm = LatentVariableModel(I=I)
    
    # Same distribution as two_source: X_1=L_a, X_2=(L_a,L_b), X_3=L_b
    # But now Y_{1,2,3} = (L_a, L_b) carries ALL the info
    # All other latents are trivial
    
    lvm.latent_ranges[frozenset({1, 2, 3})] = [0, 1, 2, 3]  # encodes (L_a, L_b) pair
    
    for la in [0, 1]:
        for lb in [0, 1]:
            x_vals = {1: la, 2: la * 2 + lb, 3: lb}
            y_vals = {}
            for A in P_plus_I:
                if A == frozenset({1, 2, 3}):
                    y_vals[A] = la * 2 + lb
                else:
                    y_vals[A] = 0
            prob = 0.25
            lvm.add_atom(x_vals, y_vals, prob)
    
    return lvm


# =============================================================================
# 6. MAIN: RUN EXAMPLES
# =============================================================================

def main():
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " CONDENSATION: WORKED EXAMPLES ".center(68) + "║")
    print("║" + " Implementation of Eisenstat (2025) ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    print()
    
    # ----- Example 1: Independent Sources (Simply-Perfect) -----
    print()
    print("▸ EXAMPLE 1: Independent Sources (Example 4.4 from paper)")
    print("  All latents are independent Bernoulli(0.5).")
    print("  X_i = (Y_A : i ∈ A). Should be SIMPLY-PERFECT.")
    print()
    
    lvm1 = build_independent_sources_example()
    lvm1.print_score_report()
    
    # ----- Example 2: Two Independent Sources -----
    print()
    print()
    print("▸ EXAMPLE 2: Two Independent Sources")
    print("  L_a, L_b independent. X_1=L_a, X_2=(L_a,L_b), X_3=L_b.")
    print("  Y_{1,2}=L_a, Y_{2,3}=L_b, rest trivial.")
    print("  Should be a PERFECT (and simply-perfect) condensation.")
    print()
    
    lvm2 = build_two_source_example()
    lvm2.print_score_report()
    
    # ----- Example 3: Bad Autoregressive Organization -----
    print()
    print()
    print("▸ EXAMPLE 3: Autoregressive Organization (Same Data, Bad Condensation)")
    print("  Same distribution as Example 2, but all info stuffed into Y_{1,2,3}.")
    print("  This is the 'compress everything together' approach — BAD scores")
    print("  for small subsets.")
    print()
    
    lvm3 = build_bad_autoregressive_example()
    lvm3.print_score_report()
    
    # ----- Compare Examples 2 and 3 -----
    print()
    print()
    print("▸ COMPARISON: Good vs Bad Organization")
    print("-" * 50)
    print("  For the subset A = {2} (asking about X_2 only):")
    print(f"    Good condensation χ({{2}}) = {lvm2.conditioned_score(frozenset({2})):.4f}")
    print(f"    Bad condensation  χ({{2}}) = {lvm3.conditioned_score(frozenset({2})):.4f}")
    print(f"    Optimal (= H(X_2))        = {lvm2.H_observed(frozenset({2})):.4f}")
    print()
    print("  The good condensation retrieves only the relevant latents.")
    print("  The bad one retrieves Y_{1,2,3} which contains ALL info,")
    print("  wasting retrieval cost on irrelevant bits.")
    
    # ----- Example 4: Biased Coins (Approximate) -----
    print()
    print()
    print("▸ EXAMPLE 4: Biased Coins (Example 5.1 from paper)")
    print("  This is an APPROXIMATE condensation — not exactly perfect.")
    print("  Y_{1,2,3} = discretized bias, Y_{i} = coin flip.")
    print()
    
    for K in [4, 8]:
        print(f"  --- With {K} bias buckets ---")
        lvm4 = build_biased_coins_example(n_coins=3, n_bias_buckets=K)
        lvm4.print_score_report()
        print()
    
    # ----- Key Theoretical Points -----
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " KEY TAKEAWAYS ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    print("""
    1. PERFECT CONDENSATION (Theorem 4.9, condition B):
       χ(A) = H(X_A) for all A ⟺
         (a) Each Y_A is a function of any single X_i with i ∈ A
         (b) The latents satisfy the ordered Markov condition
       
    2. SIMPLY-PERFECT (Theorem 4.9, condition A):
       σ(A) = H(X_A) for all A ⟺
         (a) Same as above, PLUS
         (b) All latents are jointly independent
       
    3. COMPARISON THEOREM (Theorem 4.15):
       If L1 and L2 are both perfect condensations of M, then
       (after amalgamation) Y_A is a function of Z_{⊇A} and vice versa.
       → Different "good" organizations of the same data must agree
         on what the meaningful latent variables are!
    
    4. WHY AUTOREGRESSIVE IS BAD:
       Compression (autoregressive) stuffs all info into one latent.
       Score for small subsets = H(everything), far above H(subset).
       Condensation forces info to be *locally relevant* — each
       latent contributes only to the questions it's relevant for.
    
    5. WHEN PERFECT CONDENSATION IS IMPOSSIBLE:
       When interaction information I(X;Y;Z) is negative, you can't
       always achieve perfect scores. The biased-coins example shows
       this: a single flip doesn't fully determine the bias.
    """)


if __name__ == "__main__":
    main()
