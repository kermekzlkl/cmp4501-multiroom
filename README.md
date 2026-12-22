# Learning to Navigate MiniGrid MultiRoom
CMP4501 Introduction to Artificial Intelligence and Expert Systems — Fall 2026

## Abstract

We investigate how tabular Q-learning, linear approximate Q-learning, and Deep Q-Networks learn navigation in procedurally generated two-, four-, and six-room MiniGrid environments. All agents receive the same local categorical observation and four navigation actions. We compare reward shaping, epsilon-greedy schedules, direct learning, zero-shot generalization and sequential curriculum training in five-seed experiments. Under matched 5,000-episode target budgets, direct linear and DQN achieve 73.8% and 74.6% mean success on four rooms, and 26.4% and 45.2% on six rooms respectively. Linear curriculum achieves 28.6% on six rooms, but requires additional pretraining. N4 curriculum retains 100% success on tested N2 layouts; after N6 adaptation it falls to 65.6% on a matched test set, indicating task-specific forgetting. These results illustrate the value and limitations of nonlinear function approximation, reward shaping and transfer under partial observability.

## Environment and problem formulation

The task is to reach the green goal through procedurally generated connected rooms and closed doors. Each episode starts with a generated layout and the agent's initial position and orientation. The environment is MiniGrid 3.3.0 with Gymnasium 1.4.0.

![Example layouts of the two-, four- and six-room environments](results/environment.png)

The red triangle denotes the agent, the green tile denotes the goal, and colored squares indicate doors. The illustration shows the complete map; agents receive only their local view.

| Environment | Rooms | Episode step limit |
|---|---:|---:|
| `MiniGrid-MultiRoom-N2-S4-v0` | 2 | 40 |
| `MiniGrid-MultiRoom-N4-S5-v1` | 4 | 80 |
| `MiniGrid-MultiRoom-N6-v0` | 6 | 120 |

The underlying MDP is $(\mathcal S,\mathcal A,P,R,\gamma)$. A full state $s_t$ contains the room layout, agent position and orientation, door states and elapsed steps. A transition $P(s_{t+1}\mid s_t,a_t)$ is determined by the selected action given the full state; initial layouts are randomized at reset. The default action space contains left, right, forward, pickup, drop, toggle and done. We restrict every compared policy to left, right, forward and toggle because navigation and door activation suffice for MultiRoom. The agent observes an egocentric $7\times7\times3$ object/color/state grid. Our encoding ignores door colors, distinguishes closed/open doors and uses the $7\times7$ categorical grid $o_t$; global coordinates, orientation and mission text are not policy inputs. Since different full states can give the same local view, the learning problem is partially observable and our agents use reactive approximate state representations.

The original reward is $r_{t+1}=1-0.9t'/T$ on entering the goal, where $t'$ is the step count after the action and $T$ is the episode step limit, and zero otherwise. Success terminates the episode; reaching the step limit truncates it. We maximize discounted return $G_t=\sum_{k\ge0}\gamma^k r_{t+k+1}$ with $\gamma=0.99$ during learning. Evaluation reports the undiscounted original return and success rate.

## Methods

### Tabular Q-learning

Each distinct encoded local observation and action has an independent estimated value $Q(o,a)$. The update is

$$Q(o_t,a_t)\leftarrow Q(o_t,a_t)+\alpha\delta_t$$

$$\delta_t=r_{t+1}+\gamma(1-d_t)\max_{a'}Q(o_{t+1},a')-Q(o_t,a_t),$$

where $\alpha$ is the learning rate, $d_t=1$ when the episode ends (termination or truncation), and the target uses the greedy next-action value. This is the off-policy TD control method covered in Lecture 08.

### Linear approximate Q-learning

Let $\phi(o)$ concatenate a constant bias and one-hot categories for each of the 49 cells. We normalize this vector to unit Euclidean norm. Each action has a weight vector $w_a$, and the estimated return is

$$Q(o,a)=w_a^\top\phi(o).$$

The same TD error updates the selected action's weights by

$$w_{a_t}\leftarrow w_{a_t}+\alpha\delta_t\phi(o_t).$$

Shared feature weights can transfer information between local observations with similar object positions, as described in Lecture 09. A reactive policy may still fail when the same local observation requires different actions depending on earlier rooms.

### Deep Q-Network (DQN)

The third agent replaces the linear value function with a multilayer perceptron $Q_\theta(o,a)$ using the same normalized one-hot input as the linear agent. Two hidden layers of 64 units with ReLU activations produce four action values. The replay buffer stores up to 20,000 transitions; uniform batches of 64 transitions are sampled every four environment steps after 500 transitions. A separate target network $Q_{\bar\theta}$ is synchronized every 1,000 environment steps. The TD target for a sampled transition is

$$y=r'+\gamma(1-d)\max_{a'}Q_{\bar\theta}(o',a').$$

We minimize the mean Huber loss between $Q_\theta(o,a)$ and $y$ using Adam (learning rate $0.001$) and gradient-norm clipping at 10. Experience replay and the fixed target reduce correlation between updates and fluctuations in the learning target. The same four actions, shaped training rewards, epsilon-greedy exploration and original evaluation reward apply to all agents. DQN has its own optimizer learning rate, since it uses gradient updates to a neural network rather than a tabular or linear TD step.

### Training reward and exploration

The optional shaped reward is

$$r'_{t+1}=r_{t+1}-0.01+0.025\mathbf 1\{\text{new cell}\}+0.1\mathbf 1\{\text{first opening of a door}\}.$$

Novel cells and opened doors are tracked within each episode. Bonuses encourage navigation and door exploration while the step penalty discourages wasting steps. This design uses simulator information only to compute the training reward; the policy sees the local grid. The bonuses are heuristic and can change the optimal policy, so every evaluation uses the original environment reward.

During training, a random action is chosen with probability $\varepsilon_k=\max(0.05,\varepsilon_0 d^{k-1})$ at episode $k$; otherwise the policy takes an action with maximum estimated value, breaking ties randomly. The initial experiments used $\varepsilon_0=1$ and decay $d=0.998$, followed by tuning with $d=0.9993$. Evaluation uses $\varepsilon=0$.

### Curriculum learning and zero-shot transfer

The trained linear model has the same feature and action dimensions across room counts. A curriculum run initializes its weights from the validation-selected model of the previous environment with the corresponding training seed, then continues training in the harder environment. A direct learning run begins with zero weights under the same target-environment training budget. A zero-shot test uses pretrained weights without any target-environment learning. This separates immediate generalization from the effect of pretraining on subsequent learning. The curriculum incurs the additional cost of its previous stage, so target-environment learning curves compare adaptation efficiency rather than total training cost.

## Random baseline

Install the dependencies in your Python environment, then run:

```bash
python baseline.py --env MiniGrid-MultiRoom-N2-S4-v0 --episodes 30 --seed 0
```

The baseline reports success rate, mean episode return and mean episode length.
Use `MiniGrid-MultiRoom-N4-S5-v1` or `MiniGrid-MultiRoom-N6-v0` to evaluate harder environments.

## Pilot training

Both agents receive the local 7x7 observation, with object types and open/closed doors encoded while ignoring door colors. They use four navigation actions (left, right, forward, toggle). Tabular Q-learning learns a separate value per encoded observation and action; linear approximate Q-learning shares weights across observations using one-hot object-position features.

```bash
python train.py --agent tabular --episodes 2000 --seed 0 --shaping --output runs/pilot-tabular
python train.py --agent linear --episodes 2000 --seed 0 --shaping --output runs/pilot-linear
```

The optional training reward adds a 0.025 bonus for a newly visited cell and 0.1 for first opening each door, with a 0.01 step penalty. Evaluation reports the original environment reward. The pilot uses 100 independent layouts for periodic evaluation; it is a single-seed preliminary result, not a final comparison.

## Initial five-seed comparison (two-room environment)

Run the experiment and generate figures:

```bash
python experiment.py --episodes 2000 --workers 3 --output results/new-comparison
python plot_results.py --results results/new-comparison
```

Five training seeds (0–4), 100 fixed validation layouts, and a separate set of 100 test seeds were used. The random reference uses the same four actions as both learning agents. Training layout seeds are below one billion, validation seeds start at one billion, and test seeds start at two billion. These are distinct random seeds; procedurally generated layouts may still coincide.

| Method | Test success (%) | Mean return | Mean episode length |
|---|---:|---:|---:|
| Random | 6.2 ± 0.7 | 0.030 ± 0.004 | 38.95 ± 0.14 |
| Tabular Q-learning + shaping | 55.6 ± 8.8 | 0.472 ± 0.072 | 21.47 ± 2.79 |
| Linear approximate Q-learning + shaping | 60.8 ± 25.4 | 0.504 ± 0.206 | 20.32 ± 8.05 |
| Linear approximate Q-learning, original reward | 33.8 ± 17.1 | 0.277 ± 0.127 | 29.20 ± 4.87 |

Values are means ± population standard deviations across the five training seeds. Linear Q-learning with shaping achieved a slightly higher mean success rate than tabular Q-learning with shaping, but it also had substantially greater variability between seeds. The initial comparison does not establish a reliable advantage for linear approximation. Adding shaping improved its mean success rate by 27 percentage points under these settings.

![Learning curves](results/n2-comparison/learning_curves.png)

![Test success](results/n2-comparison/test_success.png)

### Training recordings

The following clips show the same validation layout for the linear shaped agent (training seed 0):

- [Before training](results/n2-comparison/videos/linear-episode-0.mp4), 40 steps, no goal reached.
- [Episode 1000](results/n2-comparison/videos/linear-episode-1000.mp4), 40 steps, no goal reached.
- [Episode 2000](results/n2-comparison/videos/linear-episode-2000.mp4), goal reached in 7 steps, return 0.8425.

For subsequent experiments, `experiment.py` records all three stages for the first training seed of each condition automatically (requires FFmpeg). It also preserves the implementation source files, run configuration, model checkpoints, metrics and video manifests in a new experiment directory. Use `--record-videos` with `train.py` for a single run. Videos from the initial comparison were generated immediately after training from the saved checkpoints.

Evaluate an existing model and generate a clip:

```bash
python evaluate.py --model results/n2-comparison/linear-shaped/seed-0/model.npz --episodes 100 --video demo.mp4
```

### N2 hyperparameter tuning

A follow-up used 5000 training episodes, learning rate 0.05 and epsilon decay 0.9993, with unchanged shaping and features. The five final models were evaluated on a fresh set of 100 test seeds from 3,000,000,000 onwards. Success rates were 91%, 100%, 78%, 70% and 57% (79.2 ± 15.2%); the preliminary stability goal of at least 80% on average and 70% for each seed was not met. See [fresh test runs](results/n2-linear-tuning/fresh_test.csv). Multiple hyperparameters changed together, so their individual effects cannot be isolated from this tuning experiment.

New runs preserve a checkpoint at every validation interval and keep a separate model selected by validation success rate, breaking ties with mean return. The test set is not used to select a checkpoint. Recording also captures each new best validation checkpoint for the representative training seed.

### Validation-selected checkpoint result

```bash
python experiment.py --conditions linear-shaped --episodes 5000 --alpha 0.05 --epsilon-decay 0.9993 --select-best --test-seed-base 3500000000 --workers 3 --output results/new-selected
```

Using the same five training seeds and tuned parameters, we selected each checkpoint based on validation performance and evaluated it on a new 100-seed test set (3,500,000,000–3,500,000,099).

| Training seed | Selected episode | Last checkpoint success | Selected checkpoint success |
|---:|---:|---:|---:|
| 0 | 5000 | 77% | 77% |
| 1 | 4000 | 100% | 100% |
| 2 | 3500 | 84% | 84% |
| 3 | 2000 | 66% | 84% |
| 4 | 4000 | 73% | 92% |
| Mean ± std | | 80.0 ± 11.6% | 87.4 ± 7.9% |

The selected models meet the internal two-room stability target (mean ≥80%, each seed ≥70%). This is a follow-up to the tuning experiment; the original 2000-episode comparison remains the equal-budget method comparison. To compare the methods under the tuned settings, both methods must receive the same evaluation and checkpoint selection protocol.

[Selected checkpoint learning curves](results/n2-linear-selected/learning_curves.png) · [Raw test results](results/n2-linear-selected/test_runs.csv) · [Recording manifest](results/n2-linear-selected/linear-shaped/seed-0/video_manifest.csv)

## Transfer to larger rooms

Zero-shot diagnostic testing used the five selected N2 models (100 target layouts per model, test seeds starting at 3,600,000,000). In N4 the success rates were 3%, 5%, 6%, 7% and 2% (4.6 ± 1.9%); in N6 all five models scored 0%. This indicates that high N2 performance alone does not establish generalization to larger rooms.

A representative N4 failure (N2 training seed 0, layout seed 1,000,000,000, policy seed 12345) showed the agent opening a door at step 7, then repeatedly rotating between two orientations at one cell. It used 38 left turns, 36 right turns, five forward moves and one toggle in its 80-step timeout. Seventy pre-action poses were split equally between the two orientations of the same cell. This is consistent with the limitation of a reactive observation-only policy; it is evidence of a specific failure mode, not proof of its unique cause.

### Four-room curriculum comparison

```bash
python experiment.py --env MiniGrid-MultiRoom-N4-S5-v1 --conditions linear-shaped linear-transfer tabular-shaped --transfer-source results/n2-linear-selected/linear-shaped --episodes 5000 --alpha 0.05 --epsilon-decay 0.9993 --eval-every 500 --select-best --test-seed-base 3600000000 --workers 5 --output results/new-n4
python plot_results.py --results results/new-n4
```

Each trained condition uses five independent seeds and the same 5,000 target-environment episodes, reward shaping, learning rate, epsilon schedule, validation procedure and 100 test seeds. The pretrained models are paired with target training seeds; their N2 pretraining is an additional cost. Both the final and validation-selected checkpoints are stored.

| Method | Test success (%) | Mean return | Mean episode length |
|---|---:|---:|---:|
| Random agent | 0.0 ± 0.0 | 0.000 ± 0.000 | 80.00 ± 0.00 |
| N2 linear (zero-shot) | 4.6 ± 1.9 | 0.036 ± 0.015 | 77.17 ± 1.13 |
| Direct tabular Q | 58.4 ± 4.9 | 0.438 ± 0.039 | 46.30 ± 3.03 |
| Direct linear Q | 73.8 ± 8.3 | 0.560 ± 0.067 | 36.78 ± 5.19 |
| Direct DQN | 74.6 ± 11.5 | 0.580 ± 0.090 | 35.09 ± 6.98 |
| Curriculum linear Q (N2 → N4) | 64.2 ± 7.5 | 0.489 ± 0.053 | 42.23 ± 4.07 |

The direct linear method outperformed the tabular method and the original curriculum setting on mean test success. The later DQN extension used the same episode budget, shaping, exploration, validation and test seeds with its own Adam learning rate; its 74.6% mean is close to the linear method's 73.8% and comes with higher seed variability. The curriculum method scored 9.6 percentage points below direct linear learning despite its additional pretraining. Normalized area under the validation success curve was 0.197 for direct linear learning and 0.205 for curriculum learning. These results suggest no clear target-environment learning advantage under this particular transfer schedule. They motivate testing fine-tuning schedules rather than assuming positive transfer.

![N4 learning curves](results/n4-curriculum/learning_curves.png)

![N4 test results](results/n4-curriculum/test_success.png)

[Direct linear videos](results/n4-curriculum/linear-shaped/seed-0/video_manifest.csv) · [Curriculum videos](results/n4-curriculum/linear-transfer/seed-0/video_manifest.csv) · [Tabular videos](results/n4-curriculum/tabular-shaped/seed-0/video_manifest.csv) · [Raw test runs](results/n4-curriculum/test_runs.csv)

### Fine-tuning ablation

To test transfer-specific hyperparameters, we compared reduced initial exploration ($\varepsilon_0=0.5$ instead of 1.0) and reduced learning rate ($\alpha=0.025$ instead of 0.05) separately. All other settings are identical. The reduced-exploration run was interrupted before 5,000 episodes, but all seeds had saved checkpoints at episode 4,000, so we compare validation-selected models at or before the common 4,000-episode budget on the same test set.

| Transfer setting | Test success (%) |
|---|---:|
| Original ($\alpha=0.05$, $\varepsilon_0=1.0$) | 56.6 ± 10.9 |
| Lower initial exploration ($\varepsilon_0=0.5$) | 57.8 ± 8.8 |
| Lower learning rate ($\alpha=0.025$) | 54.2 ± 12.9 |

![N4 fine-tuning comparison](results/n4-finetune-exploration/finetune_comparison.png)

Reducing initial exploration produced a small improvement, whereas halving the learning rate did not improve performance at this budget. These exploratory comparisons do not demonstrate a robust transfer benefit; a final model selected using these results requires a fresh held-out test. [Matched exploration results](results/n4-finetune-exploration/matched-4000-test.csv) · [Lower learning-rate results](results/n4-finetune-alpha/test_runs.csv).

For long experiments, `experiment.py --resume` can continue with saved Q parameters, both random-generator states, the validation selection and video metadata. An interruption/resumption test produced bit-identical model arrays and evaluation metrics compared with uninterrupted training for both agent types. Prior experiments that predate full-state checkpointing preserve their partial artifacts instead of pretending they can be resumed exactly.

An additional zero-shot check from both five-seed N4 linear model families to N6 (test seeds 3,700,000,000 onwards) yielded zero successes in all ten runs, with all episodes reaching the 120-step limit. See [N6 zero-shot diagnostic](results/n6-zero-shot/test_runs.csv). This does not measure N6 performance after training.

## Backward transfer and retention

We tested the selected N4 direct, curriculum and fine-tuned models on 100 fresh N2 layout seeds (3,800,000,000–3,800,000,099), without further updates. Every condition uses five training seeds and the same evaluation layouts. For curriculum variants, this tests retention of the earlier task after adaptation; for direct N4 models it tests backward generalization to an easier environment.

| Model | N2 success (%) | Mean N2 return | Mean N2 steps |
|---|---:|---:|---:|
| N2 linear before transfer | 90.8 ± 5.6 | 0.754 ± 0.049 | 10.54 ± 1.93 |
| N4 direct linear | 96.8 ± 6.4 | 0.803 ± 0.056 | 8.61 ± 2.21 |
| N2 → N4 curriculum | 100.0 ± 0.0 | 0.831 ± 0.006 | 7.51 ± 0.27 |
| N4 direct tabular | 88.8 ± 4.5 | 0.708 ± 0.032 | 12.47 ± 1.25 |
| N4 transfer, lower learning rate | 100.0 ± 0.0 | 0.828 ± 0.000 | 7.63 ± 0.01 |
| N4 transfer, lower initial epsilon | 100.0 ± 0.0 | 0.828 ± 0.002 | 7.64 ± 0.10 |

All three curriculum variants achieved 100% on these N2 seeds (500 successful evaluation episodes per condition). The original N2 models achieved 90.8% on exactly the same layouts. This is evidence of positive backward transfer and retained performance on the tested distribution, even though fine-tuning did not beat direct training on N4. The direct N4 policies also transferred strongly to N2. We cannot infer universal absence of forgetting from this finite test.

![Backward transfer and retention](results/n4-to-n2/retention.png)

Reproduce using the preserved model manifest:

```bash
python cross_evaluate.py --manifest results/n4-to-n2/models.json --env MiniGrid-MultiRoom-N2-S4-v0 --test-seed-base 3800000000 --output results/new-retention
```

[Raw retention results](results/n4-to-n2/test_runs.csv) · [Summary](results/n4-to-n2/summary.csv)

## Three-agent N2 comparison (DQN extension)

DQN completed five independent 2,000-episode training runs with Adam learning rate 0.001 and the same shaping and epsilon schedule as the initial tabular and linear comparison. The final and validation-selected checkpoints of the three algorithms were evaluated on the same new 100 test seeds, 3,950,000,000–3,950,000,099. To compare checkpoint selection fairly, the shared saved checkpoints at episodes 0, 1000 and 2000 were used for each method, with validation success and mean return as the selection criteria.

| Algorithm | Final checkpoint success (%) | Common-milestone selected success (%) |
|---|---:|---:|
| Tabular Q | 63.8 ± 7.2 | 63.8 ± 7.2 |
| Linear approximate Q | 65.2 ± 25.1 | 77.6 ± 16.5 |
| DQN | 57.4 ± 21.6 | 74.6 ± 10.1 |

DQN's selected models among all saved 500-episode validation checkpoints scored 79.8 ± 10.5% on the same test set. This is reported separately because the earlier two agents had fewer saved checkpoints. The nonlinear model exhibits substantial training variation; the final checkpoint alone can understate performance. Neither the neural network nor curriculum is assumed superior solely because it is more complex.

![Three-agent N2 comparison](results/n2-three-agents-common-selection/comparison.png)

[Final model data](results/n2-three-agents/test_runs.csv) · [Common selection data](results/n2-three-agents-common-selection/test_runs.csv)

## Six-room experiment: direct and curriculum learning

All three trained conditions completed five independent 5,000-episode target-environment runs with the same learning rate (0.05), epsilon decay (0.9993), reward shaping, four actions and validation-based checkpoint selection. Curriculum models started from the corresponding N2→N4 selected checkpoints. Their cumulative experiment budget is 15,000 training episodes (5,000 in each of N2, N4 and N6); direct models use 5,000 N6 episodes. The original target reward was measured on 100 test seeds from 3,900,000,000.

```bash
python experiment.py --env MiniGrid-MultiRoom-N6-v0 --conditions linear-shaped linear-transfer tabular-shaped --transfer-source results/n4-curriculum/linear-transfer --episodes 5000 --alpha 0.05 --epsilon-decay 0.9993 --eval-every 500 --select-best --test-seed-base 3900000000 --workers 5 --output results/new-n6
```

| Method | N6 success (%) | Mean return | Mean step count |
|---|---:|---:|---:|
| Random | 0.0 ± 0.0 | 0.000 ± 0.000 | 120.00 ± 0.00 |
| N4 curriculum (zero-shot) | 0.0 ± 0.0 | 0.000 ± 0.000 | 120.00 ± 0.00 |
| Direct tabular Q | 2.4 ± 1.0 | 0.011 ± 0.005 | 118.84 ± 0.51 |
| Direct linear Q | 26.4 ± 4.8 | 0.143 ± 0.022 | 104.44 ± 2.32 |
| Direct DQN | 45.2 ± 15.3 | 0.276 ± 0.090 | 89.26 ± 9.96 |
| N2 → N4 → N6 curriculum | 28.6 ± 10.8 | 0.160 ± 0.056 | 102.43 ± 6.05 |

Curriculum learning achieved a slightly higher mean success rate than direct linear learning, but variability was substantial and its total pretraining cost was larger. The six-room DQN extension used the matched 5,000 target episodes, shaping, exploration and validation/test protocol, with its own Adam learning rate, and attained a higher mean success rate of 45.2%. The six-room task remains challenging for these reactive local policies. The results are evidence of a modest mean improvement at equal N6 adaptation budgets, not a decisive overall efficiency advantage.

![Six-room learning curves](results/n6-curriculum/learning_curves.png)

![Six-room test comparison](results/n6-curriculum/test_success.png)

[Raw N6 results](results/n6-curriculum/test_runs.csv) · [Curriculum video manifest](results/n6-curriculum/linear-transfer/seed-0/video_manifest.csv)

### N6 shortest-path progress reward ablation

We tested whether additional goal-directed shaping improves the five pretrained N6 DQN agents. Both fine-tuning conditions start from the same corresponding validation-selected 5,000-episode DQN weights, with freshly initialized replay buffers and optimizers, and receive 2,000 additional N6 training episodes (7,000 total). Both use Adam with learning rate 0.0003, initial epsilon 0.5, decay 0.9993 and the original step, novelty and door shaping. The treatment additionally receives $0.05(d(s_t)-d(s_{t+1}))$, where $d$ is the shortest grid path to the goal computed by breadth-first search with doors treated as traversable. The distance uses privileged layout information only during training. Evaluation uses the original environment reward, local observations and 100 fresh test layouts per seed starting at 4,100,000,000. Validation checkpoint selection includes the pretrained starting model (episode 0) and every 250 additional episodes.

```bash
python experiment.py --env MiniGrid-MultiRoom-N6-v0 --conditions dqn-transfer dqn-transfer-progress --transfer-source results/n6-dqn/dqn-shaped --episodes 2000 --dqn-alpha 0.0003 --epsilon-start 0.5 --epsilon-decay 0.9993 --progress-bonus 0.05 --eval-every 250 --select-best --test-seed-base 4100000000 --workers 5 --output results/new-n6-progress
python plot_results.py --results results/new-n6-progress
```

| Condition | Selected test success (%) | Final test success (%) | Selected mean return |
|---|---:|---:|---:|
| Pretrained DQN | 41.0 ± 13.1 | 41.0 ± 13.1 | 0.249 ± 0.078 |
| Standard DQN fine-tuning | 44.0 ± 10.8 | 28.8 ± 4.7 | 0.266 ± 0.065 |
| DQN fine-tuning + progress bonus | 41.0 ± 13.1 | 0.0 ± 0.0 | 0.249 ± 0.078 |

The standard fine-tuning condition selected later checkpoints for two of five seeds (episodes 1,250 and 1,500), giving a modest 3-point mean improvement over the pretrained policies. All five progress-bonus runs selected episode 0, so their selected test scores are identical to the pretrained scores. Every final progress-bonus policy timed out on all 100 test layouts. Under these settings, the additional reward damaged performance, and retaining the pretrained checkpoint prevented that regression in the selected results. The experiment does not establish the cause of the collapse or generalize to other bonus strengths, learning rates or replay initialization strategies. The progress bonus is a heuristic reward modification without a claim of policy invariance.

![N6 fine-tuning validation curves](results/n6-progress-finetune/learning_curves.png)

![N6 fine-tuning selected test performance](results/n6-progress-finetune/test_success.png)

[Raw test results](results/n6-progress-finetune/test_runs.csv) · [Experiment configuration](results/n6-progress-finetune/experiment.json) · [Control video manifest](results/n6-progress-finetune/dqn-transfer/seed-0/video_manifest.csv) · [Progress-bonus video manifest](results/n6-progress-finetune/dqn-transfer-progress/seed-0/video_manifest.csv)

### Backward transfer after N6 training

All five selected N6 agents from each family were evaluated without updates on the same 100 new N2 and N4 layout seeds (4,000,000,000 onwards). The matching N4 curriculum checkpoints were reevaluated on this identical test set to measure retention before and after adaptation.

| Model | N2 success (%) | N4 success (%) |
|---|---:|---:|
| N4 curriculum before N6 training | 100.0 ± 0.0 | 51.6 ± 5.3 |
| N6 direct linear | 80.8 ± 3.1 | 47.6 ± 5.9 |
| N6 full curriculum | 65.6 ± 11.7 | 57.4 ± 5.8 |
| N6 direct tabular | 47.8 ± 6.7 | 17.8 ± 2.7 |

The curriculum lost 34.4 percentage points of N2 performance after adaptation to N6, while its mean N4 success increased by 5.8 percentage points on the same held-out layouts. This is evidence of task-specific forgetting of the oldest task in the curriculum and demonstrates why evaluation must include earlier environments. The observed N4→N6 increase does not indicate that all previously learned behavior was retained.

[Before-N6 test results](results/n4-before-n6/test_runs.csv) · [Backward transfer results](results/n6-backward-transfer/test_runs.csv)

## Reproducibility and compute

Install Python dependencies and FFmpeg, then use the experiment commands above from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Training and inference use CPU on the project workstation. The recorded environment uses Python 3.12, MiniGrid 3.3.0, Gymnasium 1.4.0, Matplotlib 3.8.4 and PyTorch 2.12.1 (local CUDA-enabled build, DQN execution on CPU). Each experiment retains its original configuration, source snapshot, seed list, learning curves, selected/final inference weights and video manifests. Interrupted runs preserve their artifacts. DQN replay and optimizer training-state snapshots remain local (excluded from the Git repository), while published inference models allow the reported evaluations to be repeated and the training commands allow fresh runs under the recorded settings. Exact interrupted DQN training continuation requires the local training-state files.

## References

1. Sutton, R. S., and Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press.
2. Watkins, C. J. C. H., and Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 279–292.
3. Ng, A. Y., Harada, D., and Russell, S. (1999). Policy invariance under reward transformations: theory and application to reward shaping. Proceedings of ICML, 278–287.
4. CMP4501 course lecture slides, Fall 2026. Lecture 06–09 (Markov Decision Processes, Reinforcement Learning I and II).
5. MiniGrid and Gymnasium source distributions (package versions above), used for environment behavior and reward definitions.

## Team contributions and AI use declaration

Team member names, student numbers and individual contributions are pending confirmation by the group. AI assistance used: ChatGPT/Codex for discussing and implementing the learning methods, experiment tooling, verification, analysis and drafting the README, with GitHub Copilot assisting in source and report reviews. The group must review the actual code, results and report, verify the accuracy, and complete its own signed or otherwise required declaration according to the course rules before submission.

## Consolidated results and sample efficiency

The DQN N6 experiment and all traditional-agent runs completed five seeds. The two-room matched comparison uses 2,000 episodes, and four-/six-room direct comparisons use 5,000 episodes. The separate tuned N2 model family uses 5,000 episodes. The complete common-seed matrix evaluates each selected model family without learning in every room-count environment on the same 100 test seeds starting at 4,000,000,000; it includes differently trained model families and is a transfer matrix rather than an equal-budget algorithm comparison. N6 DQN achieved 77.0 ± 16.7% on N2, 66.6 ± 11.9% on N4, and 39.0 ± 9.6% on N6 in this fresh common-seed matrix.

![All five-seed learning curves](results/final-analysis/all-learning-curves.png)

![Cross-environment transfer matrix](results/final-analysis/cross-room-matrix.png)

The following threshold measures the first logged validation checkpoint reaching 50% success, rather than claiming convergence. A method that never reaches the threshold is reported as such; episode means include only seeds that reached it.

| Environment | Method | Seeds reaching 50% | First episode (mean ± std) |
|---|---|---:|---:|
| N2 | Tabular | 3/5 | 1833 ± 236 |
| N2 | Linear | 5/5 | 1400 ± 200 |
| N2 | DQN | 5/5 | 700 ± 245 |
| N4 | Tabular | 5/5 | 4600 ± 583 |
| N4 | Linear | 5/5 | 3800 ± 872 |
| N4 | Curriculum | 4/5 | 3875 ± 740 |
| N4 | DQN | 5/5 | 3400 ± 490 |
| N6 | Tabular / linear / curriculum | 0/5 each | — |
| N6 | DQN | 1/5 | 4000 |

DQN reached the validation threshold earlier on N2 and N4 under these settings. Its superiority is most apparent on N6, where the linear and tabular methods fail to reach 50% validation success within the fixed budget. These are checkpoint-based sample-efficiency indicators expressed in episodes, not exact convergence times or wall-clock training times. Curriculum's additional pretraining and DQN's replay/gradient computation should be considered before asserting overall compute efficiency.

[Common-seed matrix data](results/final-analysis/cross-room-summary.csv) · [Threshold data](results/final-analysis/threshold-50.csv) · [N6 DQN test runs](results/n6-dqn/test_runs.csv)

## Conclusion

Reward shaping helps exploration in the sparse-reward MultiRoom environment, and shared features enable learning across local observations. The direct DQN achieves the highest measured average success on N6, although variability across seeds remains high and none of the studied policies reliably solve every six-room layout. Curriculum learning preserves or improves N2 performance after N4 training, but adapting to N6 can cause forgetting of the earliest task; lower learning rate or initial epsilon alone did not resolve the transfer problem in N4. The main limitation is the reactive local representation: repeated observations can require different actions in different rooms or after different histories. The additional N6 shortest-path progress reward ablation showed that a goal-directed reward modification can harm fine-tuning under the tested settings. Memory-augmented representations and alternative fine-tuning settings are meaningful follow-up experiments.

[Local project presentation page](index.html) includes figures and videos. The latest submission announcement designates this README as the report; GitHub Pages publishing, if required, is a separate repository setting.
