# Learning to Navigate MiniGrid MultiRoom

CMP4501 Introduction to Artificial Intelligence and Expert Systems · Fall 2026 · Group 21

[Project website and videos](https://kermekzlkl.github.io/cmp4501-multiroom/) · [Website source](index.html) · [Detailed experiments and reproducibility appendix](EXPERIMENTS.md) · [GitHub repository](https://github.com/kermekzlkl/cmp4501-multiroom)

## Abstract

This project investigates navigation in MiniGrid MultiRoom, where an agent must open doors and reach a goal using a partial local observation. We compare tabular Q-learning, linear approximate Q-learning and Deep Q-Networks (DQN) on procedurally generated two-, four- and six-room environments. The main experiments use five independent training seeds with shared validation and test protocols within each environment. At a matched 5,000-episode budget, DQN achieves 74.6% mean success on four rooms and 45.2% on six rooms, while direct linear Q-learning achieves 73.8% and 26.4%, respectively. We investigate reward shaping, curriculum learning, checkpoint selection and fine-tuning, including unsuccessful trials. A separate inference experiment applies observation-based action masking and stagnation-triggered exploration to identical saved models across all three learning algorithms. On fresh layouts, the strongest two-room linear policy achieves 94.8% success, while DQN reaches 93.4% on four rooms and 86.4% on six rooms. These results demonstrate the importance of both learned value functions and history-aware action selection in partially observable navigation.

## Introduction

MultiRoom requires sequential navigation through unfamiliar connected rooms under a strict step limit. Sparse goal rewards, procedurally generated layouts and locally similar room observations create an exploration challenge. Our research asks how value-function representation affects navigation as the room count increases, whether progressive curriculum training improves transfer, and which design choices reduce failure modes.

We compare three value-based learning algorithms covered by the course material, analyze their learning curves and held-out results, then study controlled modifications to reward, training and inference. The main algorithm comparison and the additional policy interventions use documented evaluation protocols.

## Environment and problem

### Environment description

The task is to reach the green goal through procedurally generated connected rooms and closed doors. Each episode starts with a generated layout and the agent's initial position and orientation. The environment is MiniGrid 3.3.0 with Gymnasium 1.4.0.

![Example layouts of the two-, four- and six-room environments](results/environment.png)

The red triangle denotes the agent, the green tile denotes the goal, and colored squares indicate doors. The illustration shows the complete map; agents receive only their local view.

| Environment | Rooms | Episode step limit |
|---|---:|---:|
| `MiniGrid-MultiRoom-N2-S4-v0` | 2 | 40 |
| `MiniGrid-MultiRoom-N4-S5-v1` | 4 | 80 |
| `MiniGrid-MultiRoom-N6-v0` | 6 | 120 |

### MDP and state representation

The underlying MDP is $(\mathcal S,\mathcal A,P,R,\gamma)$. A full state $s_t$ contains the room layout, agent position and orientation, door states and elapsed steps. A transition $P(s_{t+1}\mid s_t,a_t)$ is determined by the selected action given the full state; initial layouts are randomized at reset. The default action space contains left, right, forward, pickup, drop, toggle and done. We restrict every compared policy to left, right, forward and toggle because navigation and door activation suffice for MultiRoom. The agent observes an egocentric $7\times7\times3$ object/color/state grid. Our encoding ignores door colors, distinguishes closed/open doors and uses the $7\times7$ categorical grid $o_t$; global coordinates, orientation and mission text are not policy inputs. Since different full states can give the same local view, the learning problem is partially observable and our agents use reactive approximate state representations.

The original reward is $r_{t+1}=1-0.9t'/T$ on entering the goal, where $t'$ is the step count after the action and $T$ is the episode step limit, and zero otherwise. Success terminates the episode; reaching the step limit truncates it. We maximize discounted return $G_t=\sum_{k\ge0}\gamma^k r_{t+k+1}$ with $\gamma=0.99$ during learning. Evaluation reports the undiscounted original return and success rate.

## Method

### Tabular Q-learning

Each distinct encoded local observation and action has an independent estimated value $Q(o,a)$. The update is

$$Q(o_t,a_t)\leftarrow Q(o_t,a_t)+\alpha\delta_t$$

$$\delta_t=r_{t+1}+\gamma(1-d_t)\max_{a'}Q(o_{t+1},a')-Q(o_t,a_t),$$

where $\alpha$ is the learning rate, $d_t=1$ when the episode ends (termination or truncation), and the target uses the greedy next-action value. This is the off-policy TD control method covered in Lecture 08. We chose it as the simplest baseline among the learned methods: it assumes no similarity between observations, so it shows how far pure memorization of local views can go.

### Linear approximate Q-learning

Let $\phi(o)$ concatenate a constant bias and one-hot categories for each of the 49 cells. We normalize this vector to unit Euclidean norm. Each action has a weight vector $w_a$, and the estimated return is

$$Q(o,a)=w_a^\top\phi(o).$$

The same TD error updates the selected action's weights by

$$w_{a_t}\leftarrow w_{a_t}+\alpha\delta_t\phi(o_t).$$

Shared feature weights can transfer information between local observations with similar object positions, as described in Lecture 09. A reactive policy may still fail when the same local observation requires different actions depending on earlier rooms.

### Deep Q-Network (DQN)

The third agent replaces the linear value function with a multilayer perceptron $Q_\theta(o,a)$ using the same normalized one-hot input as the linear agent. Two hidden layers of 64 units with ReLU activations produce four action values. The replay buffer stores up to 20,000 transitions; uniform batches of 64 transitions are sampled every four environment steps after 500 transitions. A separate target network $Q_{\bar\theta}$ is synchronized every 1,000 environment steps. The TD target for a sampled transition is

$$y=r'+\gamma(1-d)\max_{a'}Q_{\bar\theta}(o',a').$$

We minimize the mean Huber loss between $Q_\theta(o,a)$ and $y$ using Adam (learning rate $0.001$) and gradient-norm clipping at 10. Experience replay and the fixed target reduce correlation between updates and fluctuations in the learning target. We chose DQN to test whether a nonlinear value function can capture combinations of visible cells that a linear model cannot. The same four actions, shaped training rewards, epsilon-greedy exploration and original evaluation reward apply to all agents. DQN has its own optimizer learning rate, since it uses gradient updates to a neural network rather than a tabular or linear TD step.

### Curriculum learning and zero-shot transfer

The trained linear model has the same feature and action dimensions across room counts. A curriculum run initializes its weights from the validation-selected model of the previous environment with the corresponding training seed, then continues training in the harder environment. A direct learning run begins with zero weights under the same target-environment training budget. A zero-shot test uses pretrained weights without any target-environment learning. This separates immediate generalization from the effect of pretraining on subsequent learning. The curriculum incurs the additional cost of its previous stage, so target-environment learning curves compare adaptation efficiency rather than total training cost.

## Reward and penalty design

The optional shaped reward is

$$r'_{t+1}=r_{t+1}-0.01+0.025\mathbf 1\{\text{new cell}\}+0.1\mathbf 1\{\text{first opening of a door}\}.$$

Novel cells and opened doors are tracked within each episode. Bonuses encourage navigation and door exploration while the step penalty discourages wasting steps. This design uses simulator information only to compute the training reward; the policy sees the local grid. The bonuses are heuristic and can change the optimal policy, so every evaluation uses the original environment reward.

An additional N6 fine-tuning experiment used a shortest-path progress bonus $0.05(D(s_t)-D(s_{t+1}))$, where $D$ is the distance to the goal in the simulator map. This rewards movement toward the goal and penalizes movement away from it. The experiment did not improve the selected pretrained model (see the design-choice results below).

## Exploration

During training, a random action is chosen with probability $\varepsilon_k=\max(0.05,\varepsilon_0 d^{k-1})$ at episode $k$; otherwise the policy takes an action with maximum estimated value, breaking ties randomly. The initial experiments used $\varepsilon_0=1$ and decay $d=0.998$, followed by tuning with $d=0.9993$. Ordinary evaluation uses $\varepsilon=0$. The later inference intervention is evaluated separately.

The initial policy explores exclusively through random actions. At episode 1,000 in the N2 schedule, epsilon is approximately 0.135, and by episode 2,000 it has reached the minimum of 0.05. The slower N4/N6 schedule retains approximately 0.497 at episode 1,000 and reaches the minimum by episode 5,000. At inference, the optional stagnation intervention temporarily reintroduces exploration with epsilon 0.5 after six steps without discovering a new cell.

## Experiments and comparisons

We compare the random baseline and three learning algorithms, original and shaped training rewards, direct learning and curriculum transfer, and the effect of action masking and history-triggered exploration on fixed trained models. Learning curves show validation performance during training, and held-out evaluations measure final generalization.

### Training configuration

| Hyperparameter | N2 main comparison | N4 / N6 main comparison |
|---|---:|---:|
| Training episodes per seed | 2,000 | 5,000 |
| Training seeds | 0–4 | 0–4 |
| Tabular / linear learning rate | 0.1 | 0.05 |
| DQN Adam learning rate | 0.001 | 0.001 |
| Discount factor | 0.99 | 0.99 |
| Initial / minimum epsilon | 1.0 / 0.05 | 1.0 / 0.05 |
| Epsilon decay per episode | 0.998 | 0.9993 |
| Common checkpoint selection interval | 1,000 | 500 |
| Validation / test episodes per seed | 100 / 100 | 100 / 100 |

The longer schedule and smaller tabular/linear learning rate were chosen from the N2 stability-tuning experiments. DQN uses its own optimizer learning rate. The additional tuned N2 linear model has 5,000 episodes, alpha 0.05 and decay 0.9993. Every experiment stores its exact configuration and model checkpoints. Three-seed exploratory training pilots are identified in the design-choice analysis.

The DQN architecture and replay settings (two layers of 64 units, buffer of 20,000, batch of 64, 500 warm-up transitions, one update every 4 steps, target synchronization every 1,000 steps, Adam learning rate 0.001) are conventional small-network values that we fixed for the main comparison. We did not run a hyperparameter sweep over them, so the DQN results may not reflect the best achievable configuration. The discount factor 0.99 keeps the delayed goal reward significant over episodes of up to 120 steps.

### Evaluation protocol

Training layout seeds are below one billion in the main runs. Validation uses 100 fixed layouts beginning at 1,000,000,000. Checkpoint selection maximizes validation success, breaking ties by mean return. For the matched N2 comparison, all three methods share checkpoint choices at episodes 0, 1,000 and 2,000. The ordinary learned policies use greedy action selection with random tie-breaking; the inference interventions use a separately documented protocol. All metrics use the original environment reward.

| Evaluation set | First test-layout seed |
|---|---:|
| N2 main comparison | 3,950,000,000 |
| N4 main comparison | 3,600,000,000 |
| N6 main comparison | 3,900,000,000 |
| Matched policy intervention confirmation | 4,500,000,000 |
| Further N6 robustness test | 4,700,000,000 |

Success rate is the fraction of episodes reaching the goal. Mean return is the mean undiscounted environment reward, and episode length counts executed actions. Results use mean ± population standard deviation across independent training seeds. Random agents provide a baseline. First validation checkpoint reaching 50% success serves as an episode-based sample-efficiency indicator.

Training ran on the project workstation CPU using Python 3.12, MiniGrid 3.3.0, Gymnasium 1.4.0 and PyTorch 2.12.1. The N6 seed-0 DQN run spanned approximately 18 minutes from its configuration file to its final evaluation CSV, including evaluation and recording; parallel runs vary in elapsed time. These timestamps provide an approximate run duration rather than a controlled compute benchmark.

## Results

### Main algorithm comparison

Mean success rate (%) on each environment's main held-out test set.

| Method | N2 (2,000 episodes) | N4 (5,000 episodes) | N6 (5,000 episodes) |
|---|---:|---:|---:|
| Tabular Q-learning | 63.8 ± 7.2 | 58.4 ± 4.9 | 2.4 ± 1.0 |
| Linear approximate Q-learning | **77.6 ± 16.5** | 73.8 ± 8.3 | 26.4 ± 4.8 |
| Deep Q-Network | 74.6 ± 10.1 | **74.6 ± 11.5** | **45.2 ± 15.3** |
| Linear curriculum | — | 64.2 ± 7.5 | 28.6 ± 10.8 |
| Random (four actions) | 5.6 ± 1.4 | 0.0 ± 0.0 | 0.0 ± 0.0 |

Mean undiscounted return (original reward) on the same test sets:

| Method | N2 | N4 | N6 |
|---|---:|---:|---:|
| Tabular Q-learning | 0.542 ± 0.059 | 0.438 ± 0.039 | 0.011 ± 0.005 |
| Linear approximate Q-learning | **0.637 ± 0.137** | 0.560 ± 0.067 | 0.143 ± 0.022 |
| Deep Q-Network | 0.636 ± 0.082 | **0.580 ± 0.090** | **0.276 ± 0.090** |
| Linear curriculum | — | 0.489 ± 0.053 | 0.160 ± 0.056 |
| Random (four actions) | 0.022 ± 0.008 | 0.000 ± 0.000 | 0.000 ± 0.000 |

The random baseline uses five policy seeds on the same test layouts (`python random_baseline.py`). The linear curriculum receives additional pretraining (10,000 cumulative episodes on N4 and 15,000 on N6), so its comparison measures equal target-environment training budget.

![Main learning curves across the room counts](results/final-analysis/all-learning-curves.png)

DQN reached 50% validation success in an average of 700 episodes in N2, compared with 1,400 for linear Q-learning and 1,833 for the three tabular seeds that reached the threshold. In N4, DQN and linear Q-learning reached it at 3,400 and 3,800 episodes on average, respectively. On N6, one DQN seed reached the threshold; the tabular and linear families did not. The measured DQN advantage is clearest on N6, although variation across seeds remains substantial.

[Detailed N2 comparison](EXPERIMENTS.md#three-agent-n2-comparison-dqn-extension) · [N4 experiments](EXPERIMENTS.md#four-room-curriculum-comparison) · [N6 experiments](EXPERIMENTS.md#six-room-experiment-direct-and-curriculum-learning) · [Sample-efficiency data](results/final-analysis/threshold-50.csv)

### Inference interventions on matched test layouts

A diagnostic showed that failed N6 policies often stopped discovering new cells. We use two observation-based interventions:

- **Action masking:** turns are always available, forward is allowed into empty cells, open doors and goals, and toggle is available for closed doors. This incorporates navigation knowledge, including excluding unnecessary door closing.
- **Stagnation-triggered exploration:** if six consecutive steps discover no new cell, temporarily select a random allowable action with probability 0.5. The visit map is estimated from local observations, heading and action history. Discovery restores greedy action selection.

The following table compares the same saved main-comparison checkpoints with three inference settings. No further learning occurs. All three algorithms use identical test-layout seeds beginning at 4,500,000,000, with 100 layouts per training seed and policy RNG seed 12345.

| Environment | Algorithm | Original | Mask only | Mask + exploration |
|---|---|---:|---:|---:|
| N2 | Tabular | 55.8 ± 7.8 | 69.0 ± 9.2 | 83.4 ± 6.0 |
| N2 | Linear | 72.4 ± 18.9 | 89.4 ± 9.2 | **94.8 ± 4.3** |
| N2 | DQN | 71.6 ± 15.1 | 78.6 ± 13.8 | 86.6 ± 9.0 |
| N4 | Tabular | 57.8 ± 4.6 | 85.6 ± 4.4 | 91.6 ± 4.0 |
| N4 | Linear | 72.0 ± 12.2 | 84.8 ± 12.6 | 92.0 ± 6.6 |
| N4 | DQN | 73.6 ± 10.8 | 85.0 ± 5.8 | **93.4 ± 4.6** |
| N6 | Tabular | 4.6 ± 1.5 | 11.2 ± 3.0 | 16.8 ± 5.6 |
| N6 | Linear | 26.0 ± 5.2 | 42.4 ± 13.7 | 57.6 ± 14.2 |
| N6 | DQN | 45.2 ± 12.6 | 70.8 ± 10.7 | **86.4 ± 9.0** |

![DQN policy intervention comparison](results/rescue-analysis/comparison.png)

N4 DQN achieved at least 89% success for every seed; N6 DQN achieved 80%, 94%, 91%, 95% and 72%. A separate N6 test with fresh layouts and policy RNG seed 67890 reached 88.6 ± 6.5%. A zero-Q policy using the mask achieved 0% on the 100 N6 confirmation layouts (one policy RNG seed). These results support the benefit of combining learned value estimates with local navigation knowledge and episodic exploration. The separate original-policy column provides the appropriate comparison for the learning algorithms themselves.

[Full intervention experiments](EXPERIMENTS.md#stagnation-triggered-exploration-at-inference) · [All-algorithm raw N2](results/n2-traditional-rescue-confirmation/summary.csv) · [N4](results/n4-traditional-rescue-confirmation/summary.csv) · [N6](results/n6-traditional-rescue-confirmation/summary.csv) · [DQN confirmation data](results/rescue-analysis/summary.csv)

### Final metrics for the best evaluated configurations

All three configurations below use action masking and stagnation-triggered exploration. Each score summarizes five training seeds and 100 held-out episodes per seed on the matched confirmation layouts. Mean return uses the original reward, and mean steps includes unsuccessful episodes.

| Environment | Agent | Success rate (%) | Mean return | Mean steps |
|---|---|---:|---:|---:|
| N2 | Linear Q-learning | 94.8 ± 4.3 | 0.758 ± 0.061 | 10.52 ± 2.51 |
| N4 | DQN | 93.4 ± 4.6 | 0.698 ± 0.040 | 26.26 ± 3.16 |
| N6 | DQN | 86.4 ± 9.0 | 0.485 ± 0.067 | 66.83 ± 7.77 |

## Videos

The website groups the training stages by room count and includes matched intervention examples. The selected videos illustrate individual trajectories and do not estimate average performance.

### Learning stages on the same N2 layout

| Early · Episode 0 | Middle · Episode 1,000 | Final · Episode 2,000 |
|---|---|---|
| [![Early linear policy rollout](results/readme-previews/n2-linear-early.gif)](https://kermekzlkl.github.io/cmp4501-multiroom/results/n2-comparison/videos/linear-episode-0.mp4) | [![Middle linear policy rollout](results/readme-previews/n2-linear-middle.gif)](https://kermekzlkl.github.io/cmp4501-multiroom/results/n2-comparison/videos/linear-episode-1000.mp4) | [![Final linear policy rollout](results/readme-previews/n2-linear.gif)](https://kermekzlkl.github.io/cmp4501-multiroom/results/n2-comparison/videos/linear-episode-2000.mp4) |
| Timeout | Timeout | Goal in 7 steps |

### Learning stages of DQN on four rooms

| Early · Episode 0 | Middle · Episode 2,500 | Final · Episode 5,000 |
|---|---|---|
| [![N4 DQN early](results/readme-previews/n4-dqn-early.gif)](https://kermekzlkl.github.io/cmp4501-multiroom/results/n4-dqn/dqn-shaped/seed-0/videos/episode-0.mp4) | [![N4 DQN middle](results/readme-previews/n4-dqn-middle.gif)](https://kermekzlkl.github.io/cmp4501-multiroom/results/n4-dqn/dqn-shaped/seed-0/videos/episode-2500.mp4) | [![N4 DQN final](results/readme-previews/n4-dqn-final.gif)](https://kermekzlkl.github.io/cmp4501-multiroom/results/n4-dqn/dqn-shaped/seed-0/videos/episode-5000.mp4) |
| Timeout | Goal in 20 steps | Goal in 22 steps |

### Learning stages of DQN on six rooms

All three clips time out on this deliberately difficult validation layout; average performance is given in the results tables.

| Early · Episode 0 | Middle · Episode 2,500 | Final · Episode 5,000 |
|---|---|---|
| [![N6 DQN early](results/readme-previews/n6-dqn-early.gif)](https://kermekzlkl.github.io/cmp4501-multiroom/results/n6-dqn/dqn-shaped/seed-0/videos/episode-0.mp4) | [![N6 DQN middle](results/readme-previews/n6-dqn-middle.gif)](https://kermekzlkl.github.io/cmp4501-multiroom/results/n6-dqn/dqn-shaped/seed-0/videos/episode-2500.mp4) | [![N6 DQN final](results/readme-previews/n6-dqn-final.gif)](https://kermekzlkl.github.io/cmp4501-multiroom/results/n6-dqn/dqn-shaped/seed-0/videos/episode-5000.mp4) |
| Timeout | Timeout | Timeout |

### Original and improved policies on matched layouts

All rollouts use the same saved checkpoint for each algorithm, training seed 0, layout seed 4,500,000,000 within each environment and policy RNG seed 12345. The improved policy uses action masking and stagnation-triggered exploration (six steps, epsilon 0.5). The chosen examples illustrate individual trajectories; the five-seed results above quantify average performance.

| Environment | Algorithm | Original policy (MP4) | Masking + rescue |
|---|---|---|---|
| N2 | Tabular Q-learning | [Goal in 7 steps](results/matched-rollout-comparison/n2-tabular-original.mp4) | Goal in 7 steps |
| N2 | Linear approximate Q-learning | [Goal in 11 steps](results/matched-rollout-comparison/n2-linear-original.mp4) | Goal in 11 steps |
| N2 | DQN | [Timeout at 40 steps](results/matched-rollout-comparison/n2-dqn-original.mp4) | Goal in 19 steps |
| N4 | Tabular Q-learning | [Timeout at 80 steps](results/matched-rollout-comparison/n4-tabular-original.mp4) | Goal in 26 steps |
| N4 | Linear approximate Q-learning | [Goal in 23 steps](results/matched-rollout-comparison/n4-linear-original.mp4) | Goal in 23 steps |
| N4 | DQN | [Goal in 23 steps](results/matched-rollout-comparison/n4-dqn-original.mp4) | Goal in 23 steps |
| N6 | Tabular Q-learning | [Timeout at 120 steps](results/matched-rollout-comparison/n6-tabular-original.mp4) | Timeout at 120 steps |
| N6 | Linear approximate Q-learning | [Goal in 50 steps](results/matched-rollout-comparison/n6-linear-original.mp4) | Goal in 50 steps |
| N6 | DQN | [Goal in 44 steps](results/matched-rollout-comparison/n6-dqn-original.mp4) | Goal in 44 steps |

The interventions rescue the N2 DQN and N4 tabular trajectories on these layouts. On N6, the tabular policy reaches the step limit even with both interventions, while the linear and DQN policies reach the goal.

[Full matched-rollout manifest](results/matched-rollout-comparison/manifest.csv) · [Watch both original and improved policies in the video gallery](https://kermekzlkl.github.io/cmp4501-multiroom/#matched-rollouts).

### Side-by-side original and improved recordings

#### N2 — 2 rooms

| Original policy | Masking + rescue |
|---|---|
| **Tabular Q-learning** · Goal in 7 steps<br><video src="https://github.com/user-attachments/assets/cc90bb97-323e-4deb-9ec9-582d03e3131d" controls width="320"></video> | **Tabular Q-learning** · Goal in 7 steps<br><video src="https://github.com/user-attachments/assets/e4c7dc91-f455-4ced-923a-fc506ea95f3b" controls width="320"></video> |
| **Linear approximate Q-learning** · Goal in 11 steps<br><video src="https://github.com/user-attachments/assets/ad8c0694-7388-4752-9641-001869238089" controls width="320"></video> | **Linear approximate Q-learning** · Goal in 11 steps<br><video src="https://github.com/user-attachments/assets/eb3eddc3-283d-412b-bf32-28451bfc4345" controls width="320"></video> |
| **DQN** · Timeout at 40 steps<br><video src="https://github.com/user-attachments/assets/aadda194-3ca6-46eb-b8c7-90209e22701f" controls width="320"></video> | **DQN** · Goal in 19 steps<br><video src="https://github.com/user-attachments/assets/12f767a3-8c62-493d-bf9a-d2fca5250ac8" controls width="320"></video> |

#### N4 — 4 rooms

| Original policy | Masking + rescue |
|---|---|
| **Tabular Q-learning** · Timeout at 80 steps<br><video src="https://github.com/user-attachments/assets/6f1dd837-68dc-4d0e-83e7-965da6eabed5" controls width="320"></video> | **Tabular Q-learning** · Goal in 26 steps<br><video src="https://github.com/user-attachments/assets/7e1934d7-e599-4932-9622-c313acba451f" controls width="320"></video> |
| **Linear approximate Q-learning** · Goal in 23 steps<br><video src="https://github.com/user-attachments/assets/28676663-409e-4e09-8a2a-ac0791671ec1" controls width="320"></video> | **Linear approximate Q-learning** · Goal in 23 steps<br><video src="https://github.com/user-attachments/assets/122e8666-0419-4174-b31b-ff7fcd865949" controls width="320"></video> |
| **DQN** · Goal in 23 steps<br><video src="https://github.com/user-attachments/assets/59c31362-4082-486f-aed8-184c28fb3dde" controls width="320"></video> | **DQN** · Goal in 23 steps<br><video src="https://github.com/user-attachments/assets/ca5aae7d-f5cd-40e5-8d70-919f6940aa38" controls width="320"></video> |

#### N6 — 6 rooms

| Original policy | Masking + rescue |
|---|---|
| **Tabular Q-learning** · Timeout at 120 steps<br><video src="https://github.com/user-attachments/assets/796652b7-35c8-4fec-b32b-789aa4ff5914" controls width="320"></video> | **Tabular Q-learning** · Timeout at 120 steps<br><video src="https://github.com/user-attachments/assets/24913f98-2b0c-435a-b8d6-1f3d1dde8f12" controls width="320"></video> |
| **Linear approximate Q-learning** · Goal in 50 steps<br><video src="https://github.com/user-attachments/assets/35cfa11b-4b6e-4910-bae9-ffd3e1157ab1" controls width="320"></video> | **Linear approximate Q-learning** · Goal in 50 steps<br><video src="https://github.com/user-attachments/assets/18cdca9e-05c0-478b-98ad-037a1eca499d" controls width="320"></video> |
| **DQN** · Goal in 44 steps<br><video src="https://github.com/user-attachments/assets/f27906e6-7506-423c-89d5-eaba6fa7a70b" controls width="320"></video> | **DQN** · Goal in 44 steps<br><video src="https://github.com/user-attachments/assets/06571f95-7611-41cf-bd1d-54a8d5eafee3" controls width="320"></video> |

### Additional training and inference recordings

| Example | Outcome | Video |
|---|---|---|
| N2 linear, early / middle / final | Timeout / timeout / goal in 7 steps | [Early](results/n2-comparison/videos/linear-episode-0.mp4) · [Middle](results/n2-comparison/videos/linear-episode-1000.mp4) · [Final](results/n2-comparison/videos/linear-episode-2000.mp4) |
| N4 DQN, early / middle / final | Timeout / goal in 20 / goal in 22 | [Early](results/n4-dqn/dqn-shaped/seed-0/videos/episode-0.mp4) · [Middle](results/n4-dqn/dqn-shaped/seed-0/videos/episode-2500.mp4) · [Final](results/n4-dqn/dqn-shaped/seed-0/videos/episode-5000.mp4) |
| N6 DQN, early / middle / final | Three timeouts on the selected difficult validation layout | [Early](results/n6-dqn/dqn-shaped/seed-0/videos/episode-0.mp4) · [Middle](results/n6-dqn/dqn-shaped/seed-0/videos/episode-2500.mp4) · [Final](results/n6-dqn/dqn-shaped/seed-0/videos/episode-5000.mp4) |
| N6 masking, identical layout and weights | Timeout / goal in 58 steps | [Original](results/n6-mask-confirmation/videos/original.mp4) · [Masked](results/n6-mask-confirmation/videos/masked.mp4) |
| N6 rescue, identical layout and weights | Timeout / timeout / goal in 60 steps | [Original](results/n6-rescue-confirmation/videos/original.mp4) · [Masked](results/n6-rescue-confirmation/videos/masked.mp4) · [Rescue](results/n6-rescue-confirmation/videos/rescue.mp4) |
| N4 all algorithms with the same inference rules | Goal in 26 / 23 / 23 steps on the same layout | [Tabular](results/n4-traditional-rescue-confirmation/videos/tabular.mp4) · [Linear](results/n4-traditional-rescue-confirmation/videos/linear.mp4) · [DQN](results/n4-traditional-rescue-confirmation/videos/dqn.mp4) |

[Open the full video gallery](https://kermekzlkl.github.io/cmp4501-multiroom/#videos).

## Analysis of design choices

The experiments below compare individual design choices where possible; the N2 tuning pilot changes several parameters jointly and therefore measures their combined effect. All values are mean success percentages. Full evaluation settings, trial results, figures and commands appear in the linked appendix sections.

| Experiment | Key finding | Supporting details |
|---|---|---|
| N2 reward shaping (5 seeds) | Linear original reward 33.8%; shaped 60.8% | [Reward comparison](EXPERIMENTS.md#initial-five-seed-comparison-two-room-environment) |
| N2 tuning and selection (5 seeds) | Final 80.0%; validation-selected 87.4% | [Tuning](EXPERIMENTS.md#validation-selected-checkpoint-result) |
| N4 curriculum (5 seeds) | Direct linear 73.8%; curriculum 64.2% | [Curriculum](EXPERIMENTS.md#four-room-curriculum-comparison) |
| N4 transfer hyperparameters (5 seeds) | At matching 4,000 episodes: original 56.6%; lower initial epsilon 57.8%; lower LR 54.2% | [Fine-tuning ablation](EXPERIMENTS.md#fine-tuning-ablation) |
| N6 progress bonus (5 seeds) | Pretrained 41.0%; selected progress 41.0%; final progress 0% | [Progress ablation](EXPERIMENTS.md#n6-shortest-path-progress-reward-ablation) |
| N6 visit-memory DQN (3 seeds) | Selected and final 0%; final + mask/rescue 21.7% | [Memory pilot](EXPERIMENTS.md#episodic-visit-memory-dqn-pilot) |
| N6 masked DQN from scratch (3 seeds) | Selected 34.7%; final 14.0%; earlier masked reference 69.0% on matching maps | [Masked training](EXPERIMENTS.md#training-with-action-masking-from-scratch) |
| N6 masked fine-tuning (3 seeds) | Pretrained 70.7%; final weights-only 49.3%; final full-state 58.7%. All selected starting model | [Full-state comparison](EXPERIMENTS.md#fine-tuning-with-retained-training-state) |

Reward shaping improved N2 exploration in the matched comparison. Extra training and checkpoint selection improved stability, but additional fine-tuning and the tested memory representation did not reliably improve N6. The successful inference interventions are documented alongside these negative results to distinguish the effects of the learned model, action constraints and history-based exploration.

![N2 reward-shaping comparison on held-out layouts](results/n2-comparison/test_success.png)

## Discussion

### Generalization and retention

Zero-shot N2→N4 transfer achieved only 4.6% mean success, and N2→N6 transfer achieved 0%. The curriculum increased N2 retention after N4 adaptation, achieving 100% on the fresh tested N2 layouts. On the same later evaluation layouts, N6 adaptation reduced N2 success to 65.6% while increasing N4 performance from 51.6% to 57.4%. These results indicate task-specific forgetting, alongside transfer to easier or previously learned layouts.

![Cross-environment transfer matrix](results/final-analysis/cross-room-matrix.png)

### Why the methods differ

The explanation below is our interpretation of the results; we did not run experiments that isolate these causes.

- **Tabular Q-learning does not generalize.** Each distinct 7×7 view has its own row, and an unseen view gives four equal values, so the agent acts randomly. The saved tables grow from about 270 observations on N2 to about 11,000 on N4 and 30,000 on N6. With the training budget unchanged between N4 and N6, many views are probably visited too few times to learn reliable values, which is consistent with 2.4% success on N6.
- **Linear Q-learning shares experience across views.** Its weights (four actions × 638 features) are reused whenever the same object appears in the same cell, so it needs far fewer visits per situation. This is enough on N2 and N4, where it performs close to DQN given the variation across seeds. It cannot represent interactions between cells, such as the combination of a wall layout and a door position.
- **DQN can represent those interactions.** The hidden layers combine cells, and replay reuses rare successful transitions. This is a plausible reason for its advantage on N6 (45.2% against 26.4%), where goals are reached rarely. It has more parameters and still varies considerably between seeds.
- **All three are reactive.** None of them remembers earlier observations, so identical views in different places receive identical values. This limits every method as the number of rooms grows.

### Failure modes and limitations

One N4 zero-shot rollout repeated left and right turns at the same cell until timeout. The N6 diagnostic found that among 172 unsuccessful episodes, the longest consecutive no-new-cell streak averaged 91.4 steps. Partial observations can require different actions with different visit histories; shared linear features and nonlinear approximation alone cannot fully resolve the ambiguity. The local action mask reduces nonproductive actions, and temporary exploration can escape repeated states.

The main comparisons use five training seeds, while later training pilots use three. Generated layout seeds are disjoint across the declared training and held-out evaluation ranges, although layouts can coincide. Curriculum runs use additional pretraining, reward shaping uses simulator information during training, and the inference interventions incorporate problem-specific navigation knowledge. The results therefore apply to the evaluated configurations and finite test distributions. Future work could investigate stronger history representations, recurrent policies and exploration schedules with controlled compute budgets.

## Conclusion

Across MiniGrid MultiRoom difficulty levels, linear Q-learning achieved the strongest ordinary N2 result and DQN achieved the strongest ordinary N4 and N6 results. Direct DQN reached 45.2% on N6 within a 5,000-episode budget, while additional training pilots showed limited benefit. Observation-based action masking and history-triggered exploration improved the existing policies on matched held-out layouts, reaching 94.8% for N2 linear Q-learning, 93.4% for N4 DQN and 86.4% for N6 DQN. The independent N6 robustness check reached 88.6%. The experiments quantify the combined contributions of learned value estimation and domain-informed inference under partial observability.

## How to run

```bash
git clone https://github.com/kermekzlkl/cmp4501-multiroom.git
cd cmp4501-multiroom
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

FFmpeg is required for recording videos. Run from the repository root:

```bash
# Train a linear agent on N2 and record early, middle and final rollouts.
python train.py --agent linear --env MiniGrid-MultiRoom-N2-S4-v0 --episodes 2000 --seed 0 --alpha 0.1 --epsilon-decay 0.998 --eval-every 1000 --shaping --record-videos --output results/new-n2-linear

# Evaluate the model selected on validation layouts.
python evaluate.py --model results/new-n2-linear/best-model.npz --env MiniGrid-MultiRoom-N2-S4-v0 --episodes 100 --test-seed-base 3950000000
```

```bash
# Reproduce the N6 direct DQN training run.
python experiment.py --env MiniGrid-MultiRoom-N6-v0 --conditions dqn-shaped --episodes 5000 --epsilon-decay 0.9993 --eval-every 500 --select-best --test-seed-base 3900000000 --workers 5 --output results/new-n6-dqn

# Evaluate the saved N6 model with the inference interventions.
python evaluate.py --model results/n6-dqn/dqn-shaped/seed-0/best-model.npz --env MiniGrid-MultiRoom-N6-v0 --test-seed-base 4500000000 --action-mask --rescue-after 6 --rescue-epsilon 0.5
```

The [experiment appendix](EXPERIMENTS.md) provides the remaining reproducible commands, model/video manifests, raw metrics and detailed ablations. Inference model weights are published with the experiment artifacts; exact interrupted DQN continuation requires the local replay and optimizer snapshots.

## References

1. Sutton, R. S., and Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press.
2. Watkins, C. J. C. H., and Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 279–292.
3. Ng, A. Y., Harada, D., and Russell, S. (1999). Policy invariance under reward transformations: theory and application to reward shaping. Proceedings of ICML, 278–287.
4. CMP4501 course lecture slides, Fall 2026. Lecture 06–09 (Markov Decision Processes, Reinforcement Learning I and II).
5. MiniGrid and Gymnasium source distributions (package versions above), used for environment behavior and reward definitions.
6. Huang, S., and Ontañón, S. (2020). *A Closer Look at Invalid Action Masking in Policy Gradient Algorithms*. [arXiv:2006.14171](https://arxiv.org/abs/2006.14171).

## Team contributions

| Group member | Student number | Contribution |
|---|---|---|
| Kerem Kızılkale | 2201463 | Project planning, repository and development environment setup, environment analysis and MDP formulation, report preparation and editing. |
| Berk Olçay | 2262158 | Review of learning methods and experimental results, literature and course material review, code testing, and report proofreading. |
| Mustafa Kemal Aktaş | 2368557 | Implementation of the three learning agents and training and evaluation pipeline, experiment execution and analysis, website development and video preparation. |

## AI use declaration

| Item | Declaration |
|---|---|
| AI tools used | ChatGPT / Codex, GitHub Copilot and Claude (Anthropic) |
| Purpose of use | **ChatGPT / Codex and GitHub Copilot** — Assistance with method discussions and code implementation carried out collaboratively by the group, as well as experiment tooling, verification, data analysis, code and report review, report drafting, and website development. <br> **Claude** — Support for group-led project planning, review of code and reported results, and drafting and editing the LaTeX report and README, including result tables, analysis text, and plot updates, based on the group's experimental results. All AI-generated contributions were reviewed and refined by the group. |
| Review and responsibility | We declare that the AI use described above accurately reflects the assistance used in this project. As a group, we accept responsibility for reviewing and validating the submitted code, experimental results and report, making any necessary revisions, and ensuring the accuracy and academic integrity of the submitted work. |
| Students' full names | Kerem Kızılkale, Berk Olçay, Mustafa Kemal Aktaş |
| Planned submission date | 25 December 2026 |
