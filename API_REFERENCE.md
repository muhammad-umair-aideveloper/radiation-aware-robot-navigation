# API Reference

This document is automatically generated from the docstrings and signatures of core library modules.
Public core functions and classes without a docstring: 0.

## Table of Contents

- [src.environment](#srcenvironment)
- [src.planners](#srcplanners)
- [src.estimators](#srcestimators)
- [src.online_sim](#srconline_sim)
- [src.measurement_patterns](#srcmeasurement_patterns)
- [src.survey](#srcsurvey)
- [src.shielding](#srcshielding)
- [src.geiger_model](#srcgeiger_model)
- [src.radiation_physics](#srcradiation_physics)
- [src.dp_reference](#srcdp_reference)
- [src.layouts](#srclayouts)
- [src.sensors](#srcsensors)
- [src.metrics](#srcmetrics)
- [src.reward_config](#srcreward_config)
- [src.nn](#srcnn)
- [src.dqn_agent](#srcdqn_agent)
- [src.sensor_env](#srcsensor_env)
- [src.sensor_pairs](#srcsensor_pairs)

## src.environment
*Grid world environment with radiation hotspots and obstacle walls.*

### `RadiationEnv`

```python
class RadiationEnv(start: 'Tuple[int, int]' = (2, 2), goal: 'Tuple[int, int]' = (47, 47), max_steps: 'int' = 300, walls: 'Optional[np.ndarray]' = None, sources: 'Optional[List[Tuple[Tuple[int, int], float]]]' = None, radiation: 'Optional[np.ndarray]' = None) -> 'None'
```

2D grid world environment for radiation-aware navigation.

### `compute_radiation_field`

```python
def compute_radiation_field(shape: 'Tuple[int, int]' = (50, 50), sources: 'Optional[List[Tuple[Tuple[int, int], float]]]' = None) -> 'np.ndarray'
```

Vectorized calculation of static radiation intensity across the grid.

### `create_wall_mask`

```python
def create_wall_mask(shape: 'Tuple[int, int]' = (50, 50)) -> 'np.ndarray'
```

Build a boolean mask of walls (True = wall, False = free).

## src.planners
*A* search planners and Tabular Q-Learning agent for radiation-aware navigation.*

### `QLearningAgent`

```python
class QLearningAgent(alpha: 'float' = 0.15, gamma: 'float' = 0.98, eps_start: 'float' = 1.0, eps_min: 'float' = 0.02, episodes: 'int' = 50000, max_steps: 'int' = 300, env: 'Optional[RadiationEnv]' = None, lambda_rad: 'float' = 2.5) -> 'None'
```

Tabular Q-Learning agent with precomputed transition tables for fast training.

### `astar_search`

```python
def astar_search(start: 'Tuple[int, int]', goal: 'Tuple[int, int]' = (47, 47), mode: 'str' = 'shortest', env: 'Optional[RadiationEnv]' = None, lambda_rad: 'float' = 2.5) -> 'Tuple[Optional[List[Tuple[int, int]]], float, float, int]'
```

A* search on the 8-connected grid.

### `octile_distance`

```python
def octile_distance(r1: 'int', c1: 'int', r2: 'int', c2: 'int') -> 'float'
```

Admissible octile distance heuristic on an 8-connected grid.

## src.estimators
*NumPy-only radiation-field estimators from noisy point measurements.*

### `idw`

```python
def idw(cells: 'np.ndarray', values: 'np.ndarray', free_mask: 'np.ndarray', power: 'float' = 2.0, eps: 'float' = 0.5) -> 'np.ndarray'
```

Estimate a field with inverse-distance weighting.

### `kernel_regression`

```python
def kernel_regression(cells: 'np.ndarray', values: 'np.ndarray', free_mask: 'np.ndarray', bandwidths: 'Sequence[float]' = (1, 2, 3, 4, 6, 8, 12)) -> 'Tuple[np.ndarray, float]'
```

Estimate a field and select bandwidth by leave-one-out error.

### `parametric_sources`

```python
def parametric_sources(cells: 'np.ndarray', values: 'np.ndarray', free_mask: 'np.ndarray', k: 'int' = 3, softening: 'float' = 2.0, refine_passes: 'int' = 5) -> 'Tuple[np.ndarray, list[Tuple[int, int, float]]]'
```

Fit k inverse-square point sources to measured intensities.

### `parametric_sources_shielded`

```python
def parametric_sources_shielded(cells: 'np.ndarray', values: 'np.ndarray', free_mask: 'np.ndarray', atten: 'np.ndarray', k: 'int' = 3, softening: 'float' = 2.0, refine_passes: 'int' = 5) -> 'Tuple[np.ndarray, list[Tuple[int, int, float]]]'
```

Like parametric_sources, but every source is attenuated by the known walls (atten matrix).

## src.online_sim
*Online measure-estimate-replan simulation utilities.*

### `estimate_field`

```python
def estimate_field(readings: 'Dict[Tuple[int, int], List[float]]', free_mask: 'np.ndarray', estimator: 'str') -> 'np.ndarray'
```

Estimate a nonnegative radiation field from pooled readings.

### `inflate_unknown`

```python
def inflate_unknown(est: 'np.ndarray', readings: 'Dict[Tuple[int, int], List[float]]', free_mask: 'np.ndarray', beta: 'float', radius: 'int' = 4) -> 'np.ndarray'
```

Inflate estimates in free cells far from measured cells.

### `run_online_episode`

```python
def run_online_episode(true_field: 'np.ndarray', free_mask: 'np.ndarray', start: 'Tuple[int, int]', goal: 'Tuple[int, int]', estimator: 'str', pattern: 'str', dwell: 'float', seed: 'int', replan_every: 'int' = 3, lam: 'float' = 2.5, max_steps: 'int' = 300, control: 'str | None' = None, noise_free: 'bool' = False, inflate_beta: 'float' = 0.0, inflate_radius: 'int' = 4, survey_budget: 'int' = 0) -> 'Dict[str, object]'
```

Run one noisy online measurement and replanning episode.

## src.measurement_patterns
*Measurement-cell patterns for online radiation sensing.*

### `pattern_cells`

```python
def pattern_cells(cell: 'Tuple[int, int]', free_mask: 'np.ndarray', pattern: 'str') -> 'np.ndarray'
```

Return free cells covered by a named measurement pattern.

## src.survey
*Survey waypoint selection for the S12 online navigation study.*

### `reachable_free_cells`

```python
def reachable_free_cells(start: 'GridCell', free_mask: 'np.ndarray') -> 'set[GridCell]'
```

Return free cells reachable from start using 8-connected movement.

### `survey_waypoints`

```python
def survey_waypoints(start: 'GridCell', free_mask: 'np.ndarray', spacing: 'int' = 12) -> 'list[GridCell]'
```

Select and visit coarse-grid waypoints reachable from start.

## src.shielding

### `attenuation_matrix`

```python
def attenuation_matrix(wall, mu, samples=120)
```

Return atten[p, c] = exp(-mu * wall_length(p -> c)) for all flat cell pairs.

### `shielded_field`

```python
def shielded_field(sources, wall, atten, softening=2.0)
```

Radiation field with wall shielding. sources = [(row, col, intensity), ...].

## src.geiger_model
*Simple noisy Geiger-count measurement model.*

### `counts_to_intensity`

```python
def counts_to_intensity(counts: 'np.ndarray', dwell: 'float') -> 'np.ndarray'
```

Convert Geiger counts into intensity estimates.

### `sample_measurement_cells`

```python
def sample_measurement_cells(free_mask: 'np.ndarray', n: 'int', seed: 'int') -> 'np.ndarray'
```

Sample distinct free cells as ``(row, col)`` pairs.

### `simulate_counts`

```python
def simulate_counts(field: 'np.ndarray', cells: 'np.ndarray', dwell: 'float', seed: 'int') -> 'np.ndarray'
```

Draw Poisson counts with means equal to dwell times intensity.

## src.radiation_physics
*Radiation physics module: inverse-square law intensity and dose accumulation.*

### `PointSource`

```python
class PointSource(position: 'Tuple[int, int]', intensity: 'float') -> None
```

A single radiation point source on the grid.

### `point_source_intensity`

```python
def point_source_intensity(robot_pos: 'Tuple[float, float]', source: 'PointSource', epsilon: 'float' = 2.0) -> 'float'
```

Return the radiation intensity at *robot_pos* from one point source.

### `step_dose`

```python
def step_dose(new_cell: 'Tuple[int, int]', step_length: 'float', intensity_field: 'np.ndarray') -> 'float'
```

Radiation dose absorbed in one navigation step.

### `total_intensity`

```python
def total_intensity(robot_pos: 'Tuple[float, float]', sources: 'Sequence[PointSource]', epsilon: 'float' = 2.0) -> 'float'
```

Return superimposed intensity from all point sources at *robot_pos*.

### `trajectory_dose`

```python
def trajectory_dose(path: 'List[Tuple[int, int]]', intensity_field: 'np.ndarray') -> 'float'
```

Cumulative dose absorbed along an entire path.

### `vectorized_intensity_field`

```python
def vectorized_intensity_field(shape: 'Tuple[int, int]', sources: 'Sequence[PointSource]', epsilon: 'float' = 2.0) -> 'np.ndarray'
```

Compute the full-grid intensity field in a single vectorized pass.

## src.dp_reference
*Exact Dynamic Programming / Dijkstra reference solver for radiation-aware grid navigation.*

### `dijkstra_search`

```python
def dijkstra_search(start: 'Tuple[int, int]', goal: 'Tuple[int, int]' = (47, 47), lambda_rad: 'float' = 2.5, env: 'Optional[RadiationEnv]' = None) -> 'Tuple[Optional[List[Tuple[int, int]]], float, float, float, int]'
```

Exact Dijkstra shortest path search on the 8-connected grid.

## src.layouts
*Seeded procedural layout generator with connectivity and physical validation.*

### `Layout`

```python
class Layout(seed: 'int', shape: 'Tuple[int, int]', walls: 'np.ndarray', wall_fraction: 'float', sources: 'List[Tuple[Tuple[int, int], float]]', start: 'Tuple[int, int]', goal: 'Tuple[int, int]') -> None
```

Specification of a procedural grid environment layout.

### `check_connectivity`

```python
def check_connectivity(walls: 'np.ndarray', start: 'Tuple[int, int]' = (2, 2), goal: 'Tuple[int, int]' = (47, 47)) -> 'bool'
```

Verify that start and goal are free and all free cells form a connected component.

### `generate_random_layout`

```python
def generate_random_layout(seed: 'int', shape: 'Tuple[int, int]' = (50, 50), start: 'Tuple[int, int]' = (2, 2), goal: 'Tuple[int, int]' = (47, 47), min_wall_frac: 'float' = 0.1, max_wall_frac: 'float' = 0.25, num_sources: 'int' = 3, min_i0: 'float' = 120.0, max_i0: 'float' = 200.0, max_attempts: 'int' = 1000) -> 'Layout'
```

Deterministically generate a valid procedural layout for a given seed.

## src.sensors
*Sensor simulation: 16-ray planar LiDAR and local 3x3 Geiger counter array.*

### `compute_geiger_readings`

```python
def compute_geiger_readings(robot_pos: 'Tuple[int, int]', walls: 'np.ndarray', radiation: 'np.ndarray', shape: 'Tuple[int, int]' = (50, 50)) -> 'np.ndarray'
```

Sample radiation intensity at the robot's cell and its 8 Moore neighbors (3x3).

### `compute_goal_features`

```python
def compute_goal_features(robot_pos: 'Tuple[int, int]', goal_pos: 'Tuple[int, int]', shape: 'Tuple[int, int]' = (50, 50)) -> 'np.ndarray'
```

Compute relative goal direction and normalized Euclidean distance.

### `compute_lidar_distances`

```python
def compute_lidar_distances(robot_pos: 'Tuple[int, int]', walls: 'np.ndarray', shape: 'Tuple[int, int]' = (50, 50), max_range: 'float' = 15.0) -> 'np.ndarray'
```

Cast 16 planar LiDAR beams and return normalized distances in [0, 1].

### `get_sensor_observation`

```python
def get_sensor_observation(robot_pos: 'Tuple[int, int]', goal_pos: 'Tuple[int, int]', walls: 'np.ndarray', radiation: 'np.ndarray', shape: 'Tuple[int, int]' = (50, 50)) -> 'np.ndarray'
```

Return the complete 28-dimensional egocentric observation vector.

## src.metrics
*Trajectory safety and Pareto metrics evaluator.*

### `EpisodeResult`

```python
class EpisodeResult(start: 'Tuple[int, int]', goal: 'Tuple[int, int]', outcome: 'str', path: 'List[Tuple[int, int]]', total_dose: 'float', peak_step_dose: 'float', path_length: 'float', optimal_length: 'Optional[float]') -> None
```

Result record for one evaluation episode.

### `ParetoMetrics`

```python
class ParetoMetrics(n_episodes: 'int', n_success: 'int', n_collision: 'int', n_timeout: 'int', mean_total_dose: 'float', std_total_dose: 'float', peak_instantaneous_dose: 'float', mean_path_efficiency: 'float', std_path_efficiency: 'float') -> None
```

Aggregated research metrics over a set of evaluation episodes.

### `aggregate_metrics`

```python
def aggregate_metrics(results: 'Sequence[EpisodeResult]') -> 'ParetoMetrics'
```

Aggregate per-episode results into research Pareto metrics.

### `compute_episode_result`

```python
def compute_episode_result(path: 'List[Tuple[int, int]]', outcome: 'str', intensity_field: 'np.ndarray', walls: 'np.ndarray', actions: 'List[Tuple[int, int]]', action_lengths: 'List[float]', start: 'Tuple[int, int]', goal: 'Tuple[int, int]') -> 'EpisodeResult'
```

Compute per-episode metrics from a completed rollout path.

## src.reward_config
*Multi-objective reward shaping configuration.*

### `RewardConfig`

```python
class RewardConfig(R_goal: 'float' = 1000.0, R_collision: 'float' = -1000.0, alpha: 'float' = 1.0, lambda_rad: 'float' = 2.5) -> None
```

Typed, immutable reward weight configuration.

## src.nn
*NumPy-only neural network implementation: Multi-Layer Perceptron (MLP) with Adam optimizer and Huber loss.*

### `AdamOptimizer`

```python
class AdamOptimizer(params: 'List[np.ndarray]', lr: 'float' = 0.001, beta1: 'float' = 0.9, beta2: 'float' = 0.999, eps: 'float' = 1e-08) -> 'None'
```

Adam optimizer for NumPy parameter arrays.

### `MLP`

```python
class MLP(layer_sizes: 'Sequence[int]' = (28, 64, 64, 8), seed: 'Optional[int]' = 42, dtype: 'type' = <class 'numpy.float32'>) -> 'None'
```

Multi-Layer Perceptron with ReLU activations and linear output.

### `compute_huber_loss_and_grad`

```python
def compute_huber_loss_and_grad(q_pred: 'np.ndarray', actions: 'np.ndarray', targets: 'np.ndarray', delta: 'float' = 1.0) -> 'Tuple[float, np.ndarray]'
```

Compute Huber loss and gradient w.r.t q_pred for selected action indices.

## src.dqn_agent
*NumPy Deep Q-Network (DQN) agent with experience replay, target network, and epsilon schedule.*

### `DQNAgent`

```python
class DQNAgent(obs_dim: 'int' = 28, num_actions: 'int' = 8, hidden_sizes: 'Tuple[int, ...]' = (64, 64), learning_rate: 'float' = 0.001, gamma: 'float' = 0.99, buffer_capacity: 'int' = 50000, batch_size: 'int' = 64, update_frequency: 'int' = 4, target_update_frequency: 'int' = 1000, huber_delta: 'float' = 1.0, seed: 'int' = 42) -> 'None'
```

DQN Agent using NumPy MLP, target network, and Huber loss.

### `ReplayBuffer`

```python
class ReplayBuffer(capacity: 'int' = 50000, obs_dim: 'int' = 28) -> 'None'
```

Preallocated circular FIFO replay buffer for efficient transition sampling.

### `compute_epsilon`

```python
def compute_epsilon(step: 'int', total_steps: 'int', start_eps: 'float' = 1.0, end_eps: 'float' = 0.05, decay_fraction: 'float' = 0.6) -> 'float'
```

Compute geometric epsilon decay over the first decay_fraction of total steps.

## src.sensor_env
*Sensor-based navigation environment with LiDAR, Geiger perception, and potential-based shaping.*

### `FrameStack`

```python
class FrameStack(env: 'SensorNavigationEnv', k: 'int' = 4) -> 'None'
```

Observation frame-stacking wrapper for SensorNavigationEnv.

### `SensorNavigationEnv`

```python
class SensorNavigationEnv(base_env: 'Optional[RadiationEnv]' = None, lambda_rad: 'float' = 2.5, shaping: 'bool' = True, gamma: 'float' = 0.99, max_steps: 'int' = 300, scale_reward: 'bool' = True, num_stack: 'int' = 1) -> 'None'
```

2D navigation environment using egocentric sensor observations and relative goal guidance.

## src.sensor_pairs
*Generation and serialization of seeded training goal pools, held-out goal pools, and evaluation pairs.*

### `dist_euclidean`

```python
def dist_euclidean(a: 'Tuple[int, int]', b: 'Tuple[int, int]') -> 'float'
```

Compute the 2D Euclidean distance between two grid coordinates.

### `generate_and_save_s6_pairs`

```python
def generate_and_save_s6_pairs(filepath: 'Path' = WindowsPath('D:/JINR Scholarship Projects/radiation-aware-robot-navigation/results/sensor_pairs_s6.json'), env: 'Optional[RadiationEnv]' = None, seed: 'int' = 1001) -> 'Dict[str, Any]'
```

Generate and serialize S6 pair sets to disk.

### `generate_goal_pools_and_eval_pairs`

```python
def generate_goal_pools_and_eval_pairs(env: 'RadiationEnv', seed: 'int' = 42, num_train: 'int' = 30, num_held_out: 'int' = 20, starts_per_goal: 'int' = 5, min_dist: 'float' = 20.0, max_intensity: 'float' = 0.05) -> 'Dict[str, Any]'
```

Sample disjoint training and held-out goal pools, and generate fixed evaluation pairs (S5).

### `generate_s6_pairs`

```python
def generate_s6_pairs(env: 'Optional[RadiationEnv]' = None, seed: 'int' = 1001, min_separation: 'float' = 5.0, min_dist: 'float' = 20.0, starts_per_goal: 'int' = 5, max_intensity: 'float' = 0.05) -> 'Dict[str, Any]'
```

Generate S6 goal pools (150-train), validation, test, and diagnostic pair sets.

### `get_low_radiation_cells`

```python
def get_low_radiation_cells(env: 'RadiationEnv', max_intensity: 'float' = 0.05, exclude_cell: 'Tuple[int, int]' = (47, 47)) -> 'List[Tuple[int, int]]'
```

Return free cells with low radiation intensity, strictly excluding the canonical goal.

### `load_pair_set`

```python
def load_pair_set(set_name: 'str') -> 'List[Dict[str, Any]]'
```

Convenience helper to return a list of 100 evaluation pairs by set name.

### `load_sensor_pairs`

```python
def load_sensor_pairs(set_name: 'str' = 'heldout', filepath: 'Optional[Path]' = None) -> 'Dict[str, Any]'
```

Load pre-generated sensor pairs JSON.

### `min_dist_to_set`

```python
def min_dist_to_set(pt: 'Tuple[int, int]', pt_set: 'List[Tuple[int, int]]') -> 'float'
```

Compute the minimum Euclidean distance from a point to a collection of points.

### `save_sensor_pairs`

```python
def save_sensor_pairs(filepath: 'Path' = WindowsPath('D:/JINR Scholarship Projects/radiation-aware-robot-navigation/results/sensor_pairs.json'), env: 'RadiationEnv | None' = None, seed: 'int' = 42) -> 'Dict[str, Any]'
```

Generate and write sensor pairs JSON (S5).
