"""Linear function approximation algorithms for policy evaluation and control.

Implements linear v and q-value function approximation, prediction with semi-gradient TD(0), control with 
semi-gradient Sarsa(0) and feature construction with Fourier basis functions. 

The algorithms do not require discrete state spaces. Callers have to provide a
``state_features(state, env)`` function that converts states to state feature vectors ``x(s)``.

Example: For an environment where the state is a set of numbers, e.g., a x- and y-coordinate. The leading 1 is the intercept.
    ```Python
    def state_features(s, env):
        return np.concatenate([np.array([1]), np.array(s)])
    ```

Approximation calculations raise ``FloatingPointError`` on NumPy overflow or
invalid operations. Check the step size and feature values if this occurs.
"""

import numpy as np
from itertools import product
import warnings
from tqdm import tqdm

import gymnasium as gym

from gym_classics2.utils import get_rng, random_argmax
from gym_classics2.algorithms.policy import random_policy, make_multidiscrete_policy
from gym_classics2.algorithms.schedules import Schedule, ConstantSchedule
from gym_classics2.envs.abstract.base_env import BaseEnv as GymClassicsBaseEnv

@np.errstate(over="raise", invalid="raise")
def state_action_features(s, a, env, state_features):
    """Construct the state-action feature vector ``x(s, a)``.

    The state feature vector is expected to have the form
    ``[1, x1, ..., xd]``, with a leading intercept. The returned vector keeps
    one s   hared intercept and has a separate block of the remaining state
    features for each action. Only the intercept and the weights for ``a`` are
    selected; all other elements are set to zero.

    Args:
        s: State to represent.
        a: Integer ID of the action to represent.
        env: Environment providing the discrete action space.
        state_features: Callable that returns ``[1, x1, ..., xd]`` for
            ``(s, env)``.

    Returns:
        Block-coded NumPy feature vector for the state-action pair ``(s, a)``.
    """
    def active_weights(a, sf_len):
        return [0] + list(range(a*sf_len+1, a*sf_len+sf_len+1))

    s = state_features(s, env)
    x = np.zeros(1+len(s)*env.action_space.n)
    x[active_weights(a, len(s)-1)] = s
    return x

@np.errstate(over="raise", invalid="raise")
def v_hat(s, w, env, state_features):
    """Compute the linear state-value approximation ``v_hat(s, w)``.

    Approximates the state value as ``w^T x(s)``, the weighted sum of the components in the
    state feature vector ``x(s)``. The weight and feature vectors must have the
    same length.

    Args:
        s: State to evaluate.
        w: Weight vector of the linear approximator.
        env: Environment containing the state.
        state_features: Callable returning the feature vector ``x(s)`` for
            ``(s, env)``.

    Returns:
        Scalar estimate of the expected return from ``s``.
    """
    return np.dot(w, state_features(s, env))

@np.errstate(over="raise", invalid="raise")
def q_hat(s, a, w, env, state_features):
    """Compute the linear action-value approximation ``q_hat(s, a, w)``.

    Estimates the q-value as ``w^T x(s, a)`` using the block-coded state-action
    features produced by `state_action_features()`. The weight vector must
    have the same length as that feature vector.

    Args:
        s: State to evaluate.
        a: Integer ID of the action to evaluate.
        w: Weight vector of the linear approximator.
        env: Environment providing the discrete action space.
        state_features: Callable returning a state feature vector with a
            leading intercept for ``(s, env)``.

    Returns:
        Scalar estimate of the expected return from taking ``a`` in ``s``.

    Example:
        ``q_hat()`` scores one action at a time. Use a loop to get the
        q-values of all actions in a state and the greedy action.

        ```python
        q_values = np.array([q_hat(s, a, w, env, state_features)
                             for a in range(env.action_space.n)])
        a_greedy = np.argmax(q_values)
        ```
    """
    x = state_action_features(s, a, env, state_features)
    return np.dot(w, x)

@np.errstate(over="raise", invalid="raise")
def epsilon_greedy_action_w(
    s, w, env, state_features, epsilon=0, rng=None
):
    """Select an epsilon-greedy action from an approximate action-values function.

    Args:
        s: Current state.
        w: Weight vector for the action-value approximator.
        env: Environment providing the discrete action space.
        state_features: Callable converting ``(state, env)`` to a feature vector.
        epsilon: Probability of selecting a uniformly random action.
        rng: NumPy generator or integer seed.

    Returns:
        Selected integer action ID.
    """
    
    rng = get_rng(rng)

    if epsilon > 0 and rng.random() < epsilon:
        return rng.integers(env.action_space.n)
    
    return random_argmax(
        [
            q_hat(s, a, w, env, state_features)
            for a in range(env.action_space.n)
        ],
        rng=rng,
    )


@np.errstate(over="raise", invalid="raise")
def MSVE(V, V_true, weight=None):
    """Calculate the weighted mean squared value error.

    Args:
        V: Estimated value for each state.
        V_true: Reference value for each state.
        weight: Weight for each state, typically its stationary visitation
            probability. If omitted, use unit weights.

    Returns:
        Weighted sum of squared value errors.
    """
    if weight is None:
        weight = np.ones(len(V))
    
    return np.sum(weight * (V - V_true)**2)

@np.errstate(over="raise", invalid="raise")
def semi_gradient_TD0(
    env,
    state_features,
    policy,
    n,
    alpha,
    discount,
    max_episode_length=1000,
    verbose=False,
):
    """Estimate state values with semi-gradient TD(0).

    This function runs TD(0) learning with function approximation over multiple
    episodes generated from a given policy and environment. Updates are performed
    using the semi-gradient of the value function approximation.

    Args:
        env: Episodic Gymnasium environment used to generate experience.
        state_features: Callable converting ``(state, env)`` to a feature vector.
        policy: Deterministic policy indexed by state. For multidiscrete
            gym-classics environments, a policy array in state-ID order is
            converted to a dictionary indexed by coordinate states.
        n: Number of training episodes.
        alpha: Step size or schedule.
        discount: Discount factor in ``[0, 1]``.
        max_episode_length: Maximum number of steps per episode.
        verbose: Whether to print step-by-step diagnostics.

    Returns:
        Learned weight vector for the approximate value function.
    """
    assert discount >= 0 and discount <= 1, "Discount must be in [0,1]"
    assert n > 0, "Number of episodes must be positive"
    assert max_episode_length > 0, "Max episode length must be positive"
    
    if isinstance(env.observation_space, gym.spaces.Discrete):
        warnings.warn("The environment has a discrete state space. Consider using a tabular method instead of function approximation.")

    if isinstance(env.observation_space, gym.spaces.MultiDiscrete):
        policy = make_multidiscrete_policy(policy, env)
    
    if not isinstance(alpha, Schedule):
        alpha = ConstantSchedule(alpha)

    state, _ = env.reset()
    w = np.zeros(len(state_features(state, env)))  # Initialize weights (intercept + x and y)

    for episode in tqdm(range(n), desc="Semi-Gradient TD(0)", disable=verbose):
        state, _ = env.reset()
        done = False

        i = 0
        while not done and i < max_episode_length:
            action = policy[state]  # follow policy
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Semi-gradient TD(0) update
            # Note: v_hat(terminal, w) needs to be 0
            if terminated:
                w += alpha(episode) * (reward - v_hat(state, w, env, state_features)) * state_features(state, env)
            else: 
                w += alpha(episode) * (reward + discount * v_hat(next_state, w, env, state_features) - v_hat(state, w, env, state_features)) * state_features(state, env)
             
            if verbose:
                print (f"Episode {episode+1}, Step {i+1}: S={state}, A={action}, R={reward}, S'={next_state}, w={w}")

            state = next_state
            i += 1

    return w


@np.errstate(over="raise", invalid="raise")
def semi_gradient_Sarsa0(env, state_features, n, epsilon, alpha, discount, w=None,
                          max_episode_length=1000, verbose=False,
                          history=False, rng=None):
    """Run semi-gradient Sarsa(0) with function approximation for control.

    Implements the **semi-gradient Sarsa(0)** algorithm for estimating the optimal
    action-value function q_*(s, a) using a differentiable function approximator
    q̂(s, a, w). Actions are selected according to an ε-greedy policy derived
    from the current action-value estimate.

    Episodes are truncated after `max_episode_length` time steps.

    Args:
        env: Episodic environment used to generate experience.
        state_features: Callable converting ``(state, env)`` to a feature vector.
        n: Number of training episodes.
        epsilon: Exploration rate or schedule for the epsilon-greedy policy.
        alpha: Step size or schedule.
        discount: Discount factor in ``[0, 1]``.
        w: Initial action-value weight vector. If omitted, initialize it to zeros.
        max_episode_length: Maximum number of steps per episode.
        verbose: Whether to print step-by-step diagnostics.
        history: Whether to return weights, returns, and episode lengths collected
            during training.
        rng: NumPy generator or integer seed for exploration and tie-breaking.

    Returns:
        Learned weight vector. If ``history`` is true, returns ``(w, history)``.

    Raises:
        FloatingPointError: A NumPy operation overflows or is invalid during
            training. Try a smaller step size and check the feature values.
    """
    
    assert discount >= 0 and discount <= 1, "Discount must be in [0,1]"
    assert n > 0, "Number of episodes must be positive"
    assert max_episode_length > 0, "Max episode length must be positive"

    rng = get_rng(rng)

    if isinstance(env.observation_space, gym.spaces.Discrete):
        warnings.warn("The environment has a discrete state space. Consider using a tabular method instead of function approximation.")

    if not isinstance(alpha, Schedule):
        alpha = ConstantSchedule(alpha)
    if not isinstance(epsilon, Schedule):
        epsilon = ConstantSchedule(epsilon)

    if w is None:
        state, _ = env.reset()
        w = np.zeros(len(state_action_features(state, 0, env, state_features)))

    if history:
        ws = []
        ws.append(w.copy())
        returns = []
        ep_lens = []
    
    for episode in tqdm(range(n), desc="Semi-Gradient SARSA(0)", disable=verbose):
        state, _ = env.reset()
        action = epsilon_greedy_action_w(
            state, w, env, state_features, epsilon(episode), rng=rng
        )
        done = False

        i = 0
        if history:
            G = 0
        while not done and i < max_episode_length:
            

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            x = state_action_features(state, action, env, state_features)
            
            if terminated:
                next_action = None
                w += alpha(episode) * (reward - q_hat(state, action, w, env, state_features)) * x
                
            else:
                next_action = epsilon_greedy_action_w(
                    next_state, w, env, state_features, epsilon(episode), rng=rng
                )
                w += alpha(episode) * (reward + discount * q_hat(next_state, next_action, w, env, state_features) - q_hat(state, action, w, env, state_features)) * x

            if verbose:
                print (f"Episode {episode+1}, Step {i+1}: S={state}, A={action}, R={reward}, S'={next_state}, w={w}")

            state = next_state
            action = next_action
            i += 1
            
            if history:
                G += reward * (discount ** (i-1))
            
        if history:
            ws.append(w.copy())
            returns.append(G)
            ep_lens.append(i)

    if history:
        return w, {'ws': ws, 'returns': returns, 'ep_lens': ep_lens}
    
    return w  


@np.errstate(over="raise", invalid="raise")
def semi_gradient_QLearning(env, state_features, n, epsilon, alpha, discount, w=None,
                            max_episode_length=1000, verbose=False,
                            history=False, rng=None):
    """Run semi-gradient Q-Learning with function approximation for control.

    Implements the **semi-gradient Q-Learning** algorithm for estimating the
    optimal action-value function q_*(s, a) using a differentiable function
    approximator q̂(s, a, w). It is an off-policy method: actions are selected
    according to an ε-greedy policy derived from the current action-value
    estimate, but the update target uses the maximum action value in the next
    state.

    Episodes are truncated after `max_episode_length` time steps.

    Args:
        env: Episodic environment used to generate experience.
        state_features: Callable converting ``(state, env)`` to a feature vector.
        n: Number of training episodes.
        epsilon: Exploration rate or schedule for the epsilon-greedy policy.
        alpha: Step size or schedule.
        discount: Discount factor in ``[0, 1]``.
        w: Initial action-value weight vector. If omitted, initialize it to zeros.
        max_episode_length: Maximum number of steps per episode.
        verbose: Whether to print step-by-step diagnostics.
        history: Whether to return weights, returns, and episode lengths collected
            during training.
        rng: NumPy generator or integer seed for exploration and tie-breaking.

    Returns:
        Learned weight vector. If ``history`` is true, returns ``(w, history)``.

    Raises:
        FloatingPointError: A NumPy operation overflows or is invalid during
            training. Try a smaller step size and check the feature values.
    """

    assert discount >= 0 and discount <= 1, "Discount must be in [0,1]"
    assert n > 0, "Number of episodes must be positive"
    assert max_episode_length > 0, "Max episode length must be positive"

    rng = get_rng(rng)

    if isinstance(env.observation_space, gym.spaces.Discrete):
        warnings.warn("The environment has a discrete state space. Consider using a tabular method instead of function approximation.")

    if not isinstance(alpha, Schedule):
        alpha = ConstantSchedule(alpha)
    if not isinstance(epsilon, Schedule):
        epsilon = ConstantSchedule(epsilon)

    if w is None:
        state, _ = env.reset()
        w = np.zeros(len(state_action_features(state, 0, env, state_features)))

    if history:
        ws = []
        ws.append(w.copy())
        returns = []
        ep_lens = []

    for episode in tqdm(range(n), desc="Semi-Gradient Q-Learning", disable=verbose):
        state, _ = env.reset()
        done = False

        i = 0
        if history:
            G = 0
        while not done and i < max_episode_length:
            action = epsilon_greedy_action_w(
                state, w, env, state_features, epsilon(episode), rng=rng
            )
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            x = state_action_features(state, action, env, state_features)

            target = reward
            if not terminated:
                # the difference to Sarsa is the max over the next actions
                target = reward + discount * max(
                    q_hat(next_state, a, w, env, state_features)
                    for a in range(env.action_space.n)
                )

            w += alpha(episode) * (target - q_hat(state, action, w, env, state_features)) * x

            if verbose:
                print (f"Episode {episode+1}, Step {i+1}: S={state}, A={action}, R={reward}, S'={next_state}, w={w}")

            state = next_state
            i += 1

            if history:
                G += reward * (discount ** (i-1))

        if history:
            ws.append(w.copy())
            returns.append(G)
            ep_lens.append(i)

    if history:
        return w, {'ws': ws, 'returns': returns, 'ep_lens': ep_lens}

    return w


@np.errstate(over="raise", invalid="raise")
def semi_gradient_DoubleQLearning(env, state_features, n, epsilon, alpha, discount, w=None,
                                  max_episode_length=1000, verbose=False,
                                  history=False, rng=None):
    """Run semi-gradient Double Q-Learning with function approximation for control.

    Implements **semi-gradient Double Q-Learning** for estimating the optimal
    action-value function q_*(s, a) using a linear approximator q̂(s, a, w).
    Two weight vectors, w1 and w2, are learned. At each step one of them,
    chosen with probability 0.5, is updated using the other to evaluate the
    action it considers best in the next state, which avoids the maximization
    bias of Q-Learning. Actions are selected according to an ε-greedy policy
    derived from w1 + w2.

    Episodes are truncated after `max_episode_length` time steps.

    Args:
        env: Episodic environment used to generate experience.
        state_features: Callable converting ``(state, env)`` to a feature vector.
        n: Number of training episodes.
        epsilon: Exploration rate or schedule for the epsilon-greedy policy.
        alpha: Step size or schedule.
        discount: Discount factor in ``[0, 1]``.
        w: Initial action-value weight vector used to initialize both w1 and w2.
            If omitted, initialize them to zeros.
        max_episode_length: Maximum number of steps per episode.
        verbose: Whether to print step-by-step diagnostics.
        history: Whether to return weights, returns, and episode lengths collected
            during training.
        rng: NumPy generator or integer seed for exploration and tie-breaking.

    Returns:
        Learned weight vector, the average of w1 and w2. If ``history`` is true,
        returns ``(w, history)``.

    Raises:
        FloatingPointError: A NumPy operation overflows or is invalid during
            training. Try a smaller step size and check the feature values.
    """

    assert discount >= 0 and discount <= 1, "Discount must be in [0,1]"
    assert n > 0, "Number of episodes must be positive"
    assert max_episode_length > 0, "Max episode length must be positive"

    rng = get_rng(rng)

    if isinstance(env.observation_space, gym.spaces.Discrete):
        warnings.warn("The environment has a discrete state space. Consider using a tabular method instead of function approximation.")

    if not isinstance(alpha, Schedule):
        alpha = ConstantSchedule(alpha)
    if not isinstance(epsilon, Schedule):
        epsilon = ConstantSchedule(epsilon)

    if w is None:
        state, _ = env.reset()
        w = np.zeros(len(state_action_features(state, 0, env, state_features)))

    w1 = w.astype(float)
    w2 = w1.copy()

    if history:
        ws = []
        ws.append((w1 + w2) / 2)
        returns = []
        ep_lens = []

    for episode in tqdm(range(n), desc="Semi-Gradient Double Q-Learning", disable=verbose):
        state, _ = env.reset()
        done = False

        i = 0
        if history:
            G = 0
        while not done and i < max_episode_length:
            action = epsilon_greedy_action_w(
                state, w1 + w2, env, state_features, epsilon(episode), rng=rng
            )
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            x = state_action_features(state, action, env, state_features)

            # randomly choose which estimate to update
            if rng.random() < 0.5:
                w_update, w_eval = w1, w2
            else:
                w_update, w_eval = w2, w1

            target = reward
            if not terminated:
                # select the best action with w_update and evaluate it with w_eval
                q_next = np.array([q_hat(next_state, a, w_update, env, state_features)
                                   for a in range(env.action_space.n)])
                best_action = random_argmax(q_next, rng=rng)
                target = reward + discount * q_hat(next_state, best_action, w_eval, env, state_features)

            w_update += alpha(episode) * (target - q_hat(state, action, w_update, env, state_features)) * x

            if verbose:
                print (f"Episode {episode+1}, Step {i+1}: S={state}, A={action}, R={reward}, S'={next_state}, w={(w1 + w2) / 2}")

            state = next_state
            i += 1

            if history:
                G += reward * (discount ** (i-1))

        if history:
            ws.append((w1 + w2) / 2)
            returns.append(G)
            ep_lens.append(i)

    w = (w1 + w2) / 2

    if history:
        return w, {'ws': ws, 'returns': returns, 'ep_lens': ep_lens}

    return w


# product from itertools is the cartesian product
def create_fourier_basis_coefs(dim, order): 
    """Create Fourier basis coefficient vectors.

    Args:
        dim: Number of state-feature dimensions.
        order: Maximum coefficient in each dimension.

    Returns:
        Array containing the Cartesian product of coefficients from zero through
        ``order`` in each dimension.
    """
    return np.array(list(product(range(order+1), repeat=dim)))
    
@np.errstate(over="raise", invalid="raise")
def transformation_fourier_basis(min, max, order):
    """Create a Fourier basis feature transformation.

    Args:
        min: Minimum state value in each dimension.
        max: Maximum state value in each dimension.
        order: Maximum Fourier coefficient in each dimension.

    Returns:
        Callable that normalizes a state to the unit hypercube and returns its
        Fourier basis features.

    Example:
        ```python
        transform = transformation_fourier_basis([0, 0], [1, 1], order=3)

        def state_features(state, env):
            return transform(state)
        ```
    """
    
    min = np.array(min)
    max = np.array(max)
    coefs = create_fourier_basis_coefs(len(min), order)
    
    @np.errstate(over="raise", invalid="raise")
    def fourier_basis(s):
        # normalize state to [0,1]
        s = np.array(s)
        assert s.shape == min.shape, "State dimension does not match Fourier basis dimension"
        
        norm_s = (s - min) / (max - min)
        return np.cos(np.pi * np.dot(coefs, norm_s))
    
    return fourier_basis
