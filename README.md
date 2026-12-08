# Chebyshev vs. Neural Policies for Underactuated Balancing

**Student:** 황세원 (Se Won Hwang), 120260531 (individual project)  ·  **GitHub:** https://github.com/sewonhwang0/rl-balance  ·  **Course:** Reinforcement Learning, Sogang University, Fall 2026

This project studies two balancing problems built from scratch in MuJoCo, a **wheeled inverted
pendulum** (planar Segway) and a **rola-bola** (a board resting freely on a rolling cylinder,
with a rider on top). On both, five self-implemented RL algorithms are compared with two policy
classes: a standard MLP and the **Chebyshev polynomial policy** of Huber et al. (ICML 2026).
A discrete-time LQR controller serves as the classical baseline.

**Research questions**

1. Does the advantage of Chebyshev policies reported for PPO/ARS on Mountain Car and Pendulum
   carry over to **off-policy** methods (SAC, TD3, DDPG)? The original paper tests SAC only on
   Mountain Car (its App. C.8, best of 20 agents); TD3, DDPG and the other tasks are not tested.
2. How do learned policies compare with LQR beyond the linear regime, measured by
   **region of attraction (ROA)** and **push recovery**?
3. Near the equilibrium, do learned policies *rediscover* the LQR gain? We compare the policy
   Jacobian `Dπ(o*)` with the LQR gain and check the closed-loop spectrum of `A + B·Dπ·C`.
4. How does the answer change when the state dimension grows from 4 (wheeled) to 8 (rola-bola)?
   At 8 dimensions the tensor basis `(d+1)^n` is too large, so we use a total-degree basis
   `C(n+d, d)`.

---

## 1. Installation

```bash
pip install -r requirements.txt     # mujoco, gymnasium, torch, numpy, scipy, pandas, matplotlib
```

All code runs on CPU. A GPU gives no speed-up for these small networks.

## 2. Quick start

```bash
# single run
python -m rlbalance.train --env wheeled --algo sac --policy cheb --degree 4 --steps 100000 --seed 0

# main experiment grid (resumable; finished runs are skipped)
python run_experiments.py --envs wheeled --algos sac td3 ddpg ppo ars \
       --policies mlp cheb --seeds 0 1 2 3 4 --steps 100000 --n_jobs 4

# analysis (ROA grids, push recovery, linearisation) + figures/tables
python analyze.py --results results --n_jobs 4
python plot.py --results results
```

On Kaggle (12 h limit per run), the work is split across notebooks. Runs and analyses are
cached and merged with `restore_results.py`. From Stage 7 on, a notebook keeps only `results.zip` in
its output (an output folder with more than a thousand files did not finish saving);
`restore_results.py` unpacks such zips automatically:

| notebook | content | inputs |
|---|---|---|
| `kaggle_notebook.ipynb` | Stage 1: main comparison, wheeled (5 algos × 2 policies × 5 seeds) | code dataset |
| `kaggle_stage2_wheeled.ipynb` | ARS noise and PPO hyper-parameter fairness checks, degree sweep, training-distribution sweep | code dataset + Stage 1 output |
| `kaggle_stage3_rolabola.ipynb` | rola-bola, SAC/PPO × MLP/Chebyshev (total degree) × 3 seeds | code dataset |
| `kaggle_stage4_td3_ablation.ipynb` | TD3 → DDPG ablation: remove twin critic / delayed update / target smoothing one at a time, MLP vs Chebyshev | code dataset + Stage 1 output |
| `kaggle_stage5_families_ladder.ipynb` | (A) polynomial-family ablation; (B) dimension ladder on InvertedPendulum (4-D), InvertedDoublePendulum (9-D), Hopper (11-D) | code dataset + Stage 1 output |
| `kaggle_stage6_certify.ipynb` | diagnose → fix → certify: retrain SAC with a stronger position penalty, then SOS certification | code dataset + Stage 1 output |
| `kaggle_stage7_more_seeds.ipynb` | seeds 3-4 for the `posfix` runs and InvertedPendulum, longer-budget check, full-policy certification | code dataset + Stage 1, 5, 6 output |
| `kaggle_stage8_classic_control.ipynb` | the paper's tasks: Pendulum swing-up and MountainCarContinuous, SAC/TD3/PPO/ARS, degree sweep | code dataset |
| `kaggle_stage9_fairness_stability.ipynb` | parameter-matched 2×22 MLP actor (wheeled); InvertedPendulum collapses: smaller actor learning rate, degree 2 | code dataset (+ Stage 7 output) |
| `kaggle_stage10_rolabola_variants.ipynb` | rola-bola with Chebyshev degree 2 and 3, and degree 4 with twice the budget | code dataset + Stage 3 output |
| `kaggle_stage11_paper_repro.ipynb` | reproduction of the paper with its own setup (SB3 + RL Zoo hyperparameters, paper degrees and evaluation), plus size-matched MLPs, 10 seeds | code dataset |
| `kaggle_stage12_mcar_ladder.ipynb` | Mountain Car with lower engine power (harder exploration), Chebyshev d3/d1 vs MLPs, SAC and PPO | code dataset |
| `kaggle_stage13_pendulum_sparse.ipynb` | sparse-reward Pendulum, Chebyshev d5/d1 vs MLPs, SAC and PPO | code dataset |
| `kaggle_final_merge.ipynb` | merge everything, recompute the full-policy certificates in one environment, final figures and tables | all of the above |

## 3. Repository layout

```
rlbalance/
  envs/base.py              planar MuJoCo env base class (full state = [qpos, qvel])
  envs/wheeled_pendulum.py  wheeled inverted pendulum (MJCF + gymnasium API)
  envs/rolabola.py          rola-bola (board on a free capsule roller, rider with ankle torque)
  policies.py               MLP / Chebyshev (tensor & total-degree) / linear feature maps, actors, critics
  algos.py                  SAC, TD3, DDPG, PPO, ARS (implemented from scratch in PyTorch)
  lqr.py                    finite-difference linearisation + discrete LQR baseline
  evaluate.py               returns, ROA grid, push recovery, Jacobian / eigenvalue analysis
  train.py                  train one agent -> results/<run>/{config.json, log.csv, final.json, model.pt}
run_experiments.py          parallel grid / sweeps
record_video.py             side-view GIF/MP4 of a trained run or the LQR (optional pushes)
restore_results.py          merge results of several Kaggle notebooks
tests/                      fast unit tests: test_rlbalance.py, test_certify_full.py (python -m pytest -q tests)
analyze.py                  post-hoc analysis of all runs (+ LQR)
prune.py                    coefficient pruning + distillation of Chebyshev policies into sparse formulas
certify.py                  SOS-certified region of attraction (wheeled pendulum), LQR vs learned policies
certify_full.py             SOS certificate for the full policy (exact tanh, Taylor part + vanishing remainder)
check_linear_certs.py       tests the linearised certificates against the unmodified policy
rlbalance/sos.py            minimal sum-of-squares toolkit (Gram matrices, S-procedure) on cvxpy
plot.py                     figures and tables (mean ± 95% CI, IQM)
```

## 4. Environments

| | Wheeled inverted pendulum | Rola-bola |
|---|---|---|
| DoF (qpos) | 4: axle x, z, pole pitch θ, wheel angle | 7: roller (x, z, ψ), board (x, z, α), ankle |
| Contacts | wheel–floor | roller–floor, board–roller (board is **not** attached) |
| Observation | θ, θ̇, x, ẋ (4-D, normalised) | α, α̇, β, β̇, s, ṡ, x_r, ẋ_r (8-D, normalised) |
| Action | wheel motor torque, \|τ\| ≤ 4 N·m | ankle torque, \|τ\| ≤ 10 N·m |
| Termination | \|θ\| > 1 rad or \|x\| > 2 m | board touches floor (\|α\| > 0.33), rider falls (\|β\| > 0.8), board slides off (\|s\| > 0.3) |
| Episode | 500 steps at 100 Hz (5 s) | same |

**Reward (default `dense`).** 1 (alive bonus) minus quadratic penalties on angle, position,
velocity, and control energy. Two variants are available for the reward ablation:
`--set reward_type=alive` (survival only) and `reward_type=noenergy` (no control penalty).

**Robustness options.** `--set obs_noise=0.01` adds Gaussian observation noise.
`--set domain_rand=0.3` trains with masses and frictions randomised by ±30%; evaluation always
uses the nominal model.

## 5. Policy classes

* **MLP**: 2×256 ReLU (PPO: 2×64, the SB3 default).
* **Chebyshev**: `μ(s) = Σ_α w_α T_α(s)` with `T_α(s) = Π_i T_{α_i}(s_i)` on `[-1,1]^n`.
  * `basis=tensor`: `max α_i ≤ d`, giving `(d+1)^n` terms (the paper's definition).
  * `basis=total`: `Σ α_i ≤ d`, giving `C(n+d,d)` terms (used for rola-bola).
  * σ(s) is a separate low-degree (≤ 2) polynomial. Coefficients start in ±1e-3, as in the paper.
  * SAC/TD3 apply `tanh` to the polynomial; PPO and ARS clip the action.
* **Linear**: `a = W s + b`. This is the ARS linear-policy baseline (Mania et al. 2018).
* **Other polynomial families** (`--family`, basis ablation): `legendre` and `monomial` (the power basis xᵏ)
  span the same space as Chebyshev but are conditioned differently. `cosine` is cos(kπ(x+1)/2). Chebyshev is
  the same cosine basis written in the variable arccos x, i.e. on Chebyshev-spaced rather than uniform
  points.
* **Standard tasks for the dimension ladder** (`rlbalance/envs/gym_wrapper.py`): `invpend`,
  `invdpend`, `hopper`. Observations are mapped smoothly to (−1, 1) by o' = tanh((o−m)/s), with a fixed
  per-dimension centre m and scale s. For n > 6, `run_experiments.py` uses the total-degree basis automatically.

* **Classic-control tasks** (`rlbalance/envs/gym_wrapper.py`): `pendulum` (Pendulum-v1 swing-up) and
  `mcar` (MountainCarContinuous-v0), the tasks of the Chebyshev-policy paper. Their observation spaces
  are bounded, so observations are mapped linearly onto [-1, 1]. On the pendulum the observation is
  (cos θ, sin θ, θ̇), so a polynomial policy is a trigonometric polynomial in θ.
* **Parameter-matched MLP** (`--set actor_hidden=22`): a 2×22 MLP actor has 662 parameters, close to the
  642 of the degree-4 Chebyshev actor. Only the actor shrinks; the critics keep 2×256.

The off-policy critics are always MLPs, so the comparison isolates the effect of the *actor* class.

| policy | wheeled (n=4) | rola-bola (n=8) |
|---|---|---|
| MLP 2×256 actor | ≈ 68k params | ≈ 69k |
| Chebyshev tensor d=4 | 625 + σ | 390 625 (impractical) |
| Chebyshev total d=4 | 70 + σ | 495 + σ |

## 6. Algorithms (all self-implemented)

| algo | type | notes |
|---|---|---|
| SAC | off-policy, stochastic, max-entropy | twin Q, automatic temperature (`alpha=auto` or fixed) |
| TD3 | off-policy, deterministic | twin Q, delayed policy update, target smoothing |
| DDPG | off-policy, deterministic | TD3 without its three changes; serves as an ablation of TD3 |
| PPO | on-policy | clipped objective, GAE(λ=0.95), 2048-step rollouts |
| ARS | derivative-free | V1-t, 16 directions, top-8 |
| LQR | model-based baseline | DARE on the finite-difference linearisation; uses the full simulator state |

**LQR implementation notes.** Wheel and roller angles are cyclic coordinates. MuJoCo friction
has no positional spring, so these angles are uncontrollable integrators and are removed from
the LQR state. The contact-penetration coordinates (z, ż) are not fed back.

### The rolling invariant of the rola-bola

The linearised rola-bola has an eigenvalue λ = 1 whose left eigenvector ℓ satisfies ℓB ≈ 0
(|ℓB| ≈ 5·10⁻⁷). No feedback can move this mode. Numerically,

```
ℓ ∝ x_b − 2.000 x_r − 0.0119 α
```

This is the integral of the two no-slip contacts. Rolling on the floor gives a roller-top
velocity of 2ẋ_r. The board's contact point moves at ẋ_b − h·α̇, where h = 0.012 m is the board's
half thickness. Equating the two:

```
ẋ_b − h α̇ = 2 ẋ_r    ⇒    x_b − 2 x_r − h α = const.
```

The numerical coefficient −0.0119 matches h = 0.012 m. Physically, the rider cannot move the
contact point on the board. The same structure was found independently in a second,
differently parameterised rola-bola model (h = 0.015 m, coefficient −0.015).

Consequences (`rlbalance/lqr.py`):

* The LQR factors the invariant out, z = Tx = [z₀; z_r]. The Riccati equation is solved on the
  controllable part, and z_r is regulated to the best equilibrium reachable for the current z₀,
  found by solving a KKT system for the feed-forward. In *this* model the regularised plain
  design already performed the same (success 100%, ROA 0.041 both ways, initial board offsets
  up to ±8 cm). The factored version is kept because it makes the Riccati problem well-posed
  without relying on regularisation.
* **Local stability of learned policies must exclude the invariant.** Its eigenvalue is 1 under
  *any* feedback, so the raw spectral radius of A + B·Dπ·C is always ≥ 1 on the rola-bola. We
  report ρ on the controllable part (`controllable_rho`; `rho_full` keeps the raw value).

## 7. Experimental protocol

* Every method gets the same budget of **environment steps**, and is evaluated every 5k steps
  over 10 deterministic episodes from fixed seeds. The final evaluation uses 50 episodes.
* Main results use **5 seeds**. Tables report the mean, the 95% CI (t-distribution), and the IQM.
* Metrics:
  * return
  * success rate (survived and upright at the end)
  * smoothness: mean |Δu|, which measures chattering
  * control energy: mean u²
  * ROA area: fraction of an initial-condition grid that recovers
  * maximum recoverable push: binary search on a 0.1 s horizontal impulse
  * spectral radius ρ of the linearised closed loop on the controllable part (ρ < 1 means locally stable)
  * success under Gaussian sensor noise σ ∈ {0.005, 0.02, 0.05} (normalised observation units).
    No retraining is needed. The LQR receives the same noise on the observed coordinates
    (mapped to the state with C⁺); unobserved states stay exact.
  * cosine similarity between `Dπ(o*)` and the LQR gain

### Suggested experiment list

```bash
# E1 main comparison (wheeled)
python run_experiments.py --envs wheeled --algos sac td3 ddpg ppo ars --policies mlp cheb --steps 100000
# E2 ARS with the linear policy (reference from Mania et al.)
python run_experiments.py --envs wheeled --algos ars --policies linear --steps 100000
# E3 Chebyshev degree sweep
python run_experiments.py --envs wheeled --algos sac ppo --policies cheb --sweep degree=2,3,4,5,6 --seeds 0 1 2 --tag deg
# E4 rola-bola (total-degree basis is chosen automatically)
python run_experiments.py --envs rolabola --algos sac td3 ppo --policies mlp cheb --steps 300000
# E5 hyper-parameter ablation: SAC temperature
python run_experiments.py --envs wheeled --algos sac --policies mlp cheb --sweep alpha=auto,0.05,0.2 --seeds 0 1 2 --tag alpha
# E6 reward ablation
python run_experiments.py --envs wheeled --algos sac --policies mlp cheb --sweep reward_type=alive,noenergy --seeds 0 1 2 --tag rew
# E7 robustness: domain randomisation (then compare ROA / push on the nominal model)
python run_experiments.py --envs rolabola --algos sac --policies mlp cheb --set domain_rand=0.3 --tag dr --steps 300000
# E9 why does the Chebyshev actor fail with DDPG? remove one TD3 component at a time
python run_experiments.py --envs wheeled --algos td3 --policies cheb mlp --seeds 0 1 2 --set twin=false --tag abl-notwin
python run_experiments.py --envs wheeled --algos td3 --policies cheb mlp --seeds 0 1 2 --set policy_delay=1 --tag abl-nodelay
python run_experiments.py --envs wheeled --algos td3 --policies cheb mlp --seeds 0 1 2 --set target_noise=0.0 --tag abl-nosmooth
# E10 is it Chebyshev, or any polynomial? same space, different conditioning
python run_experiments.py --envs wheeled --algos sac --policies cheb --sweep family=legendre,monomial,cosine --seeds 0 1 2 --tag fam
# E11 dimension ladder: where does the polynomial advantage end?
python run_experiments.py --envs invpend --algos sac --policies mlp cheb --seeds 0 1 2 --steps 50000
python run_experiments.py --envs invdpend hopper --algos sac --policies mlp cheb --seeds 0 1 2 --steps 200000
# E12 the paper's tasks: swing-up (nonlinear policy needed) and Mountain Car (exploration)
python run_experiments.py --envs pendulum --algos sac td3 --policies mlp cheb --steps 30000
python run_experiments.py --envs pendulum --algos sac --policies cheb --sweep degree=1,2,3 --seeds 0 1 2 --steps 30000 --tag deg
python run_experiments.py --envs mcar --algos ars --policies mlp cheb linear --steps 400000 --set noise=0.3
# E13 is it the polynomial or the size? MLP actor with the same number of parameters
python run_experiments.py --envs wheeled --algos sac --policies mlp --set actor_hidden=22 --tag small
# E14 InvertedPendulum collapses of the Chebyshev actor: smaller actor step, lower degree
python run_experiments.py --envs invpend --algos sac --policies cheb --steps 50000 --sweep actor_lr=0.0001 --tag alr
python run_experiments.py --envs invpend --algos sac --policies cheb --steps 50000 --sweep degree=2 --tag deg
# E15 rola-bola failure of the Chebyshev actor: degree and budget
python run_experiments.py --envs rolabola --algos sac --policies cheb --sweep degree=2,3 --seeds 0 1 2 --steps 300000 --tag deg
python run_experiments.py --envs rolabola --algos sac --policies cheb --seeds 0 1 2 --steps 600000 --tag long600k
# E8 training-distribution effect on the ROA: wider initial states during training
python run_experiments.py --envs wheeled --algos sac td3 --policies mlp cheb --sweep init_range=0.15,0.5,0.9 --seeds 0 1 2 --tag init
```

> Early observation (1 seed, 30k steps, wheeled): SAC+Chebyshev and SAC+MLP both balance, and
> the Chebyshev policy is about 100× smoother (mean |Δu| 0.002 vs 0.165). Both learned ROAs are
> narrow bands around the training distribution (initial |θ| ≤ 0.15), much smaller than the LQR
> ROA. E8 tests whether this comes from the training distribution.

### Reading the learned controller as a formula (`prune.py`)

Two complementary analyses run on every trained Chebyshev policy (no retraining needed):

1. **Magnitude pruning.** Keep the k largest coefficients |w_α|. This is a fair importance score
   because |T_α| ≤ 1 on [−1, 1]ⁿ. We then measure how much return survives.
2. **Distillation into a sparse low-degree law.** On states visited by the trained policy, the
   mean μ(s) is fitted by monomials of total degree ≤ 3 using sequentially thresholded least
   squares (SINDy). We report the sparsest law that keeps ≥ 95% of the return, and compare its
   linear coefficients with the LQR gain.

> Pilot result (1 seed, 30k steps, wheeled pendulum, SAC + Chebyshev, 625 coefficients). Pruning by
> magnitude keeps 96% of the return with 8 terms, but those terms are high-order cross terms that
> are hard to read. The distilled law has **2 terms**, `μ = 10.0·θ̂ + 4.5·θ̂̇` (normalised obs), and
> reaches 101% of the full return with 100% success. The learned policy is effectively a **PD
> controller on the pitch that ignores the cart position**, whereas LQR also feeds back x and ẋ.
> This explains why the linearised closed loop of the learned policies has ρ slightly above 1: the
> position mode drifts slowly, which is harmless within a 5 s episode.
>
> The same distillation applied to the **MLP** policy (fair comparison) also gives a linear law
> (4 terms, 97% of the return). Its fit is much noisier, though: R² = 0.39 vs 0.69, and it
> succeeds only 60% of the time. The sign of its ẋ term is also opposite to LQR. So both policy
> classes learn an essentially linear stabiliser. The Chebyshev policy is the one that *is* close
> to its simple law, while the MLP adds high-frequency components on top of it, which is
> consistent with its chattering. Magnitude pruning can mislead: ARS-Chebyshev needs all 625
> coefficients under pruning, yet the function it represents distils to a single linear term
> (99% of the return).

### Certified stability of learned polynomial policies (`certify.py`)

A polynomial policy makes the closed loop polynomial, so stability can be **proved** on a region
with sum-of-squares (SOS) programming instead of only sampled. The present certificate uses each
policy's *linearisation* at its closed-loop equilibrium, so it applies to MLP policies as well;
certifying the full (higher-order) policy is where the polynomial form is genuinely required.

1. **Model.** A control-affine polynomial model is identified from MuJoCo data in normalised
   coordinates. f₀ is odd (degrees 1 and 3) and g is even (degrees 0 and 2). These parities follow
   from the system's mirror symmetry and pin the equilibrium exactly. Fit: R² ≈ 0.994.
2. **Policy.** The learned policy's exact linearisation at its closed-loop equilibrium is used,
   with tanh(μ) ≈ μ − μ³/3 and |μ| ≤ 0.6 enforced. For LQR, its gain in observation coordinates is
   used, with |a| ≤ 1 enforced. Learned policies have a small bias, so we certify around their own
   equilibrium.
3. **Certificate.** V = yᵀPy comes from the linearised Lyapunov equation. The largest level c
   with −V̇ − ε|y|² − λ(c − V) ∈ SOS and m² − μ² − λ'(c − V) ∈ SOS is found by bisection
   (S-procedure). Then {V ≤ c} is a certified region of attraction **of the identified model**.
4. **Validation.** From 200 points on the boundary {V = c}, we simulate in MuJoCo both the
   certified law and the original policy.

**Final results** (wheeled pendulum, all trained seeds; `results/figures/certify_wheeled.{png,md,csv}`):

| controller | seeds certified | median certified \|θ\| | note |
|---|---|---|---|
| LQR | 1/1 | 15.0° | 100% MuJoCo recovery from the boundary |
| SAC + Chebyshev, default reward | 3/5 | 2.5° | 2 seeds: unstable slow (cart-drift) mode |
| SAC + Chebyshev, **posfix** reward | **5/5** | 2.6° | all certified; original policy 100% from boundary |
| SAC + MLP, default reward | 3/5 | 4.6° | 1 seed certified as a linear law but the original policy fails from the boundary (0%) |
| SAC + MLP, posfix reward | 3/5 | 4.5° | 2 seeds: unstable slow mode |
| TD3 + Chebyshev | 1/5 | 3.0° | linearisation unstable in 4/5 |
| TD3 + MLP | 0/5 | — | linearisation unstable in 5/5 |

> Findings.
> 1. **Certificate failures are mostly invisible in the return.** Uncertified SAC policies balance
>    in every 5 s evaluation, yet their linearised closed loop has a slow unstable mode
>    (Re λ ≈ +0.15 to +0.3): they do not regulate the cart position.
> 2. **Diagnose → fix → certify.** A 10× stronger position penalty with 10 s episodes made every SAC +
>    Chebyshev seed certifiable (5/5) and stabilised the linearisation (median max Re λ ≈ −0.92).
>    For MLP the same fix gave 3/5. With n = 5 this difference is not statistically significant
>    (Fisher exact test, p ≈ 0.44).
> 3. **TD3 policies balance without a stable linearisation.** Their gains are large and the tanh
>    saturates, so the controller behaves like a bang-bang / limit-cycle law near the equilibrium
>    (Re λ up to +230 for one seed). A linearisation-based certificate is the wrong tool for them;
>    this is consistent with TD3's rougher actions (smoothness 0.014–0.059 vs 0.002–0.009 for SAC).
> 4. **All learned certified regions are 3–6× smaller than LQR's**, although the empirical MuJoCo ROA
>    is much larger than every certified ellipse. The certificate is conservative, and learned
>    policies are equilibrium-biased (x* ≠ 0).
>
> Lesson. A sparse distillation judged by "95% of the return" in the weakly penalised env drops
> the small position terms that decide stability. Use the training env, or the exact Jacobian of the
> **pre-tanh** mean (an earlier version took the post-tanh Jacobian and applied tanh twice; fixed).

### Certifying the *full* learned policy (`certify_full.py`)

`certify.py` certifies the policy's **linearisation** with tanh replaced by its cubic Taylor
polynomial, around the equilibrium of the linear law. `check_linear_certs.py` tests those
certificates against the unmodified policy (identified model, exact tanh, every term of the
policy). In **14 of 15** certified controllers, V fails to decrease somewhere inside the "certified"
ellipsoid, often right next to its centre. The full policy's equilibrium differs from the linear
law's, and the higher-order terms matter. Linearised certificates therefore **do not certify the
deployed policy**.

`certify_full.py` certifies the policy itself, rigorously (up to the identified model and
floating-point SDP):

* the closed-loop equilibrium of the *full* policy is found first, and everything is shifted to it;
* tanh is handled exactly: a sector bound plus a Taylor model with Lagrange remainder
  (|tanh⁽³⁾| ≤ 2);
* the policy enters as `w = p_k(y) + N(y)`. `p_k` is its exact Taylor polynomial of order k, and
  |N(y)| ≤ Σᵢ qᵢ yᵢ² is a **remainder bound that vanishes at the equilibrium** (a uniform bound
  cannot certify anything, because it allows drift at y = 0);
* **Chebyshev policies:** q and the output range come from derivative ranges computed in the
  Chebyshev basis (exact univariate ranges of T_k^(d), interval arithmetic). The power-basis
  coefficient bound is also computed and the smaller one is used; both are rigorous. k = 2 puts
  the exact quadratic part into the SOS program;
* **MLP policies (ReLU):** only k = 1 exists (piecewise linear). q comes from a rigorous interval
  enclosure of the Jacobian over the box (gain-uncertainty cone, Cauchy–Schwarz);
* S-procedure on the ellipsoid, all variables normalised. Bisection on the level, with every bound
  recomputed at each level. Validation: the original policy is simulated in MuJoCo from 200 points
  on the certified boundary.

| controller (wheeled, SAC/TD3) | certified seeds | median certified \|pitch\| |
|---|---|---|
| SAC Chebyshev d4, posfix, k = 2 | **5/5** | **0.85°** |
| SAC Chebyshev d4, posfix, k = 1 | 5/5 | 0.63° |
| SAC Chebyshev d4, default, k = 2 | 3/5 | 0.74° |
| SAC MLP, posfix (k = 1) | 4/5 | 0.03° |
| SAC MLP, default (k = 1) | 1/5 | ≈ 0.001° |
| TD3 Chebyshev d4, k = 2 / TD3 MLP | 2/5 / 1/5 | 0.17° / 0.01° |
| degree sweep (SAC Chebyshev, k = 2): d2 / d3 / d6 | 0/3 / 2/3 / 3/3 | – / 0.57° / 0.64° |
| LQR (linear law, no tanh) | 1/1 | 15° |

Every certified controller recovered from 100% of the boundary points in MuJoCo. For SAC Chebyshev
posfix s0, sampling shows that V keeps decreasing up to about 1.6–2.7°. The rigorous 0.8° is
therefore conservative by a factor of about 2–3 in angle.

**How to read the Chebyshev vs MLP gap (≈ 20× in angle at k = 1).** Within the *same* framework and
with the *same kind* of rigorous bound (interval arithmetic), the polynomial policy is far easier
to certify, for three reasons. Its derivatives can be enclosed in its own basis. Its exact
low-order terms can enter the SOS program (k = 2 adds about 35%). Its remainder vanishes smoothly
at the equilibrium. A ReLU MLP crosses activation kinks within ~10⁻⁷ of its equilibrium, and the
interval Jacobian through 256 units then blows up. This is a statement about this certification
method, **not** a proof that MLPs cannot be certified: dedicated neural-network verifiers
(CROWN/α-CROWN, MILP over activation patterns) give tighter MLP bounds and were not used here.

```bash
python certify_full.py --results results          # ≈ 25 min for the 35 wheeled SAC/TD3 runs
python check_linear_certs.py --results results
python -c "import plot; plot.plot_certify_full('results', 'results/figures')"
```

### Known caveats (worth discussing in the report)

* **ARS exploration scales with the parameter count.** ARS perturbs parameters with a fixed
  noise ν. A Chebyshev tensor policy has 625 features, so the same ν produces a much larger
  perturbation in action space than a 5-parameter linear policy. With the default ν = 0.03,
  ARS-Chebyshev solves the wheeled pendulum in about 50k steps while ARS-linear does not.
  Tune ν separately per policy class (`--sweep noise=0.03,0.1,0.3`) before drawing conclusions.
* **The LQR uses the full simulator state; the RL agents only see the observation.** For the
  wheeled pendulum the observation contains every relevant state. For the rola-bola it does too,
  except the contact penetrations, which are irrelevant.
* **Rola-bola is about 2× slower per step than the wheeled pendulum** because of its two
  contact pairs. Budget the Kaggle time accordingly.

### Videos

```bash
MUJOCO_GL=egl python record_video.py --env wheeled --run results/wheeled_sac_cheb-d4-tensor_s0 --push 20 --out videos/wheeled_sac_cheb.gif
MUJOCO_GL=egl python record_video.py --env rolabola --lqr --out videos/rolabola_lqr.gif
```

On macOS, leave out `MUJOCO_GL=egl`. An orange bar at the top of the frame marks a push.

## 8. Results

All numbers below come from `results/figures/final_*.md`, `results/analysis/summary.csv` and
`results/figures/certify_full_summary.md`. Returns are mean ± 95% CI over seeds. Episodes are
500 steps (maximum return ≈ 500) except for the `posfix` runs, which use 1000 steps.

### 8.1 Summary

1. **Same return with 100× fewer parameters (4-D), but this is a size effect.** On the wheeled
   pendulum, SAC with a degree-4 Chebyshev actor (642 parameters) matches SAC with a 2×256 MLP
   actor (67 586 parameters): 497.1 ± 3.4 vs 497.3 ± 3.3, with about 4× smoother actions. A 2×22
   MLP actor with 662 parameters does the same (498.7 ± 0.6, same smoothness, Section 8.8). The
   task needs few parameters; it does not need polynomials.
2. **The advantage does not carry over to every algorithm.** The polynomial actor works with SAC
   and ARS, is sensitive to the learning rate with PPO, and is worse than the MLP with DDPG.
3. **Stability can be proved for the full policy, and this too is a size effect.** The SAC
   Chebyshev policy is certified on a region about 20× larger than the 2×256 MLP (5/5 seeds,
   median |pitch| 0.85° vs 4/5 seeds, 0.03°, `posfix` reward). A 2×22 MLP is certified on
   regions of the same size as the Chebyshev actor (Section 8.8). Both distil to a two- or
   three-term linear law.
4. **The polynomial actor does not hold position on the 8-D rola-bola.** SAC + Chebyshev never
   meets the success criterion, for degree 2, 3 and 4 and with twice the budget, while SAC + MLP
   succeeds in 61% of episodes. It does not fall: it balances for the full episode and drifts.
5. **No learned policy reaches the LQR.** The best learned region of attraction belongs to
   PPO + MLP (0.64 of the grid vs 0.67 for the LQR). SAC and TD3 policies stay between 0.26 and 0.45.
6. **The off-policy result holds on the Pendulum swing-up.** SAC and TD3 with the Chebyshev actor
   match the MLP (−130.2 vs −129.4 and −131.0 vs −130.6). The Mountain Car and PPO results of
   Section 8.7 used our shared default hyperparameters, not the tuned ones of the paper; they are
   re-run with the paper's setup in Section 8.10.

### 8.2 Main comparison (wheeled pendulum, 100k steps, 5 seeds)

| method | actor params | return | success | smoothness (mean abs Δu) | ROA area | max push | locally stable seeds |
|---|---:|---:|---:|---:|---:|---:|---:|
| LQR (baseline) | 7 | 499.5 | 1.00 | 0.001 | 0.670 | 99.7 | 1/1 |
| PPO / MLP | 4 546 | 499.2 ± 0.2 | 1.00 | 0.001 | 0.639 | 94.7 | 5/5 |
| SAC / MLP | 67 586 | 497.3 ± 3.3 | 1.00 | 0.009 | 0.376 | 50.7 | 2/5 |
| SAC / Chebyshev d4 | 642 | 497.1 ± 3.4 | 1.00 | 0.002 | 0.400 | 58.3 | 3/5 |
| ARS / Chebyshev d4 | 626 | 497.0 ± 5.4 | 1.00 | 0.002 | 0.185 | 25.3 | 5/5 |
| DDPG / MLP | 67 329 | 486.4 ± 20.5 | 0.96 | 0.069 | 0.331 | 44.5 | 2/5 |
| PPO / Chebyshev d4 | 642 | 478.9 ± 18.2 | 0.72 | 0.001 | 0.111 | 18.5 | 0/5 |
| TD3 / MLP | 67 329 | 473.5 ± 37.4 | 0.85 | 0.059 | 0.312 | 39.6 | 0/5 |
| TD3 / Chebyshev d4 | 626 | 468.1 ± 63.9 | 0.86 | 0.014 | 0.302 | 37.8 | 1/5 |
| DDPG / Chebyshev d4 | 626 | 382.3 ± 173.4 | 0.56 | 0.139 | 0.269 | 38.9 | 2/5 |
| ARS / linear | 5 | 50.0 ± 7.3 | 0.00 | 0.003 | 0.000 | 0.0 | 0/5 |
| ARS / MLP | 1 249 | 48.6 ± 8.0 | 0.00 | 0.002 | 0.000 | 0.0 | 0/5 |

"Locally stable" means ρ(A + B·Dπ·C) < 1 at the equilibrium. Return, success and smoothness are
from the final 50-episode evaluation; ROA, push and stability are from `analyze.py`.
Figures: `curves_wheeled.png`, `roa_wheeled.png`, `roa_area_wheeled.png`, `eig_wheeled.png`.

**RQ1 (off-policy methods).** The Chebyshev actor transfers to SAC without loss. With TD3 it is
on par with the MLP (both are unreliable: success 0.85–0.86). With DDPG it is clearly worse.
Among the methods tested by Huber et al., ARS + Chebyshev is strong here, but PPO + Chebyshev
needs a smaller learning rate: success rises from 0.72 to 1.00 at lr = 1e-3 (3 seeds).
ARS solves the task only with the Chebyshev features; the linear and MLP policies fail for every
noise level tried (ν = 0.03, 0.1, 0.3).

**RQ2 (beyond the linear regime).** The policies that balance recover from pushes of 18–95 against 99.7
for the LQR. The policy class matters less than the algorithm: PPO + MLP is close to the LQR,
while SAC gives 50.7 (MLP) and 58.3 (Chebyshev).

**RQ3 (do they rediscover the LQR gain?).** The direction of the gain is recovered (cosine
similarity 0.96 for SAC + Chebyshev and 0.95 for SAC + MLP), but the position feedback is too
weak: only 3/5 and 2/5 seeds are locally stable. TD3 gains are far from the LQR (0.34 for the
MLP).

### 8.3 Ablations (wheeled pendulum, 3 seeds each; `posfix` 5 seeds)

| question | result | figure |
|---|---|---|
| Degree | d = 2, 3, 4, 6 give 494.0, 496.7, 497.1, 496.5. Degree 2 (98 parameters) is already enough | `sweep_deg_wheeled.png` |
| Is it Chebyshev, or any polynomial? | Legendre 491.9, monomial 494.4, cosine 495.2, Chebyshev 497.1. No measurable difference at d = 4 | `families_wheeled.png` |
| Which TD3 component matters? | Removing the delay or the target smoothing does not hurt either actor. Removing the twin critic gives 362 ± 560 (Chebyshev) and 472 ± 84 (MLP), which is inconclusive with 3 seeds | `ablation_td3_wheeled.png` |
| Wider initial states in training | ROA changes little: Chebyshev 0.40 → 0.45 → 0.40 and MLP 0.38 → 0.45 → 0.45 for ranges 0.15, 0.5, 0.9 | `sweep_init_wheeled.png` |
| Stronger position penalty (`posfix`) | All Chebyshev seeds become locally stable (5/5, cosine similarity to LQR 0.996); the MLP reaches 3/5. The Chebyshev policies' empirical ROA shrinks from 0.40 to 0.26 and their maximum push from 58 to 32, while the MLP's ROA stays at 0.43 | `sweep_posfix_wheeled.png` |
| Sensor noise | Success stays ≥ 0.99 up to σ = 0.05 for SAC with both actors | `noise_wheeled.png` |

### 8.4 Dimension ladder (SAC, 3 seeds, 5 for InvertedPendulum; RQ4)

| task | obs dim | Chebyshev params | Chebyshev return | MLP return | Chebyshev / MLP |
|---|---:|---:|---:|---:|---:|
| InvertedPendulum | 4 | 642 | 873 ± 352 | 1000 ± 0 | 0.87 |
| Wheeled pendulum | 4 | 642 | 497.1 ± 3.4 | 497.3 ± 3.3 | 1.00 |
| Rola-bola | 8 | 542 | 363.1 ± 3.4 | 427.2 ± 121.0 | 0.85 |
| InvertedDoublePendulum | 9 | 772 | 9359.6 ± 0.7 | 9359.7 ± 0.5 | 1.00 |
| Hopper | 11 | 4 335 | 486 ± 191 | 577 ± 397 | 0.84 |

* **Rola-bola.** SAC + Chebyshev has success 0.00 in all three seeds; SAC + MLP has 0.61. PPO
  fails with both actors. The LQR succeeds in every episode. Dimension alone does not explain
  this, because the 9-D InvertedDoublePendulum is solved equally well by both actors. Neither do
  degree or budget (`kaggle_stage10`, 3 seeds each): d = 2 gives 233 ± 264, d = 3 gives 348 ± 72,
  and d = 4 trained for 600k steps gives 364 ± 10, all with success 0.00. The d = 3 and d = 4
  policies do not fall (episode length 500) and recover from larger pushes than the MLP (33 vs
  15); they end outside the position box of the success criterion. All nine d ≥ 3 runs converge
  to nearly the same spectral radius (ρ ≈ 1.027): a controller that balances and lets the
  position drift, the same defect as on the wheeled pendulum before `posfix`. Whether a stronger
  position penalty repairs it here was not tested.
* **InvertedPendulum.** The Chebyshev actor learns as fast as the MLP (first evaluation at 1000
  after 10k-15k steps for both) but does not stay there. Four of five seeds end at 1000 after 50k
  steps; seed 1 had reached 1000 and then collapsed to 365 at the final evaluation. Continuing the
  same runs to 100k steps (`long100k`) ends at 1000 for all five seeds, but the collapses do not
  disappear: 6 of 92 evaluations after the first success fall below 950 (4 of them in seed 1),
  against 0 of 40 for the MLP. The final return of the Chebyshev actor therefore depends on when
  training stops. Figure: `sweep_long100k_invpend.png`; per-seed table:
  `results/analysis/invpend_seed_check.csv`.
  Two remedies were tested at 50k steps with 5 seeds (`kaggle_stage9`). Degree 2 (98 parameters)
  removes the collapses: 0 of 30 evaluations after the first success fall below 950, against 3 of
  42 for degree 4, and all five seeds end at 1000; it reaches 1000 later (20k-35k steps instead of
  10k-15k). A 3× smaller actor learning rate does not remove them (2 of 43, both in seed 1). The
  collapses therefore come with the higher-degree terms rather than with the step size.
* **Hopper.** Neither actor solves the task in 200k steps (success 0.00), so this row says
  nothing about the policy class.

Figures: `ladder_sac.png`, `curves_rolabola.png`, `roa_rolabola.png`.

### 8.5 Reading the controller as a formula

Sparse distillation of the SAC policies on the wheeled pendulum gives a linear law with 2.7
terms on average for the Chebyshev actor (98.9% of the return, success 1.00) and 2.8 terms for the
MLP (98.5%, success 1.00). Both classes learn an essentially linear stabiliser. On the rola-bola
the Chebyshev policy cannot be pruned at all (495 of 495 terms are needed for 95% of the
return). Formulas: `results/analysis/prune_formulas.md`; figure: `prune.png`.

### 8.6 Certified stability

| controller | linearised certificate | full-policy certificate | median certified \|pitch\| |
|---|---|---|---:|
| LQR | 1/1 | 1/1 | 15° |
| SAC Chebyshev d4, posfix (k = 2) | 5/5 | **5/5** | **0.85°** |
| SAC Chebyshev d4, default (k = 2) | 3/5 | 3/5 | 0.74° |
| SAC Chebyshev d6 (k = 2) | – | 3/3 | 0.64° |
| SAC Chebyshev d3 (k = 2) | – | 2/3 | 0.57° |
| SAC Chebyshev d2 (k = 2) | – | 0/3 | – |
| SAC MLP, posfix (k = 1) | 3/5 | 4/5 | 0.03° |
| SAC MLP, default (k = 1) | 3/5 | 1/5 | 0.001° |
| TD3 Chebyshev d4 (k = 2) | 1/5 | 2/5 | 0.17° |
| TD3 MLP (k = 1) | 0/5 | 1/5 | 0.01° |

* **Linearised certificates do not hold for the deployed policy.** `check_linear_certs.py` finds
  a point where V fails to decrease inside the "certified" ellipsoid for 14 of 15 controllers.
  The 2.5°–4.6° regions of `certify.py` are therefore not reported as results.
* **Full-policy certificates.** Every certified controller recovers from 100% of 200 boundary
  points in MuJoCo. Under the same interval-arithmetic method the Chebyshev policy is certified
  on a region about 20× larger in angle than the MLP (k = 1: 0.63° vs 0.03°). The gap holds seed
  by seed: the smallest Chebyshev region (0.33°) is larger than the largest MLP region (0.06°).
  This gap is between a small and a large actor, not between polynomial and network: see
  Section 8.8.
* **Degree 2 cannot be certified** (0/3) although it reaches the same return: its closed loop
  has no asymptotically stable equilibrium near the origin.

Figures: `certify_wheeled.png`, `certify_full.png`.

### 8.7 The paper's tasks: Pendulum swing-up and Mountain Car

Pendulum-v1 (30k steps for SAC/TD3, 500k for PPO, 1M for ARS; 5 seeds; return of a solved task ≈ −130):

| method | actor params | return | success |
|---|---:|---:|---:|
| SAC / MLP | 67 330 | −129.4 ± 0.7 | 1.00 |
| SAC / Chebyshev d4 | 137 | −130.2 ± 1.7 | 1.00 |
| TD3 / MLP | 67 073 | −130.6 ± 1.6 | 1.00 |
| TD3 / Chebyshev d4 | 126 | −131.0 ± 1.4 | 1.00 |
| PPO / MLP | 4 482 | −136.4 ± 7.0 | 1.00 |
| ARS / Chebyshev d4 | 126 | −238.3 ± 62.0 | 0.99 |
| PPO / Chebyshev d4 | 137 | −704.2 ± 181.5 | 0.11 |
| ARS / linear | 4 | −938.0 ± 18.2 | 0.23 |
| ARS / MLP | 1 217 | −986.9 ± 96.0 | 0.14 |

* With SAC and TD3 the polynomial actor equals the MLP with about 500× fewer parameters.
* The pattern of the wheeled pendulum repeats: PPO + Chebyshev fails at the default learning rate
  while PPO + MLP works, and ARS works only with the Chebyshev features.
* Degree sweep (SAC, 3 seeds): d = 1, 2, 3, 4 give −181 ± 27, −148 ± 12, −133 ± 3, −130 ± 2, all
  with success 1.00. A law that is linear in (cos θ, sin θ, θ̇) followed by tanh already swings
  up; the higher degrees buy efficiency. Distilling the d = 4 policies needs degree 3 and about
  20 terms to keep 95% of the return, so unlike the balancing tasks the learned law is not linear.

MountainCarContinuous-v0 (return of a solved task ≈ 95):

| method | actor params | return | success |
|---|---:|---:|---:|
| ARS / Chebyshev d4, ν = 0.3 | 26 | 95.2 ± 0.1 | 1.00 |
| ARS / linear, ν = 0.3 | 3 | 91.7 ± 1.8 | 0.94 |
| ARS / MLP, ν = 0.3 | 1 185 | 4.8 ± 14.6 | 0.08 |
| ARS / Chebyshev d4, ν = 0.03 | 26 | −0.1 ± 0.1 | 0.00 |
| SAC, TD3, PPO (both actors, 3 seeds) | – | ≈ 0 | 0.00 |

* With our shared default hyperparameters SAC, TD3 and PPO stay at the "do nothing" optimum with
  either actor, and so does ARS with its default noise. **This is a tuning artifact, not a property
  of the methods:** with the RL Baselines3 Zoo hyperparameters used by the paper, PPO and SAC solve
  the task with both actors (Section 8.10).
* The solved Chebyshev policy distils to a single linear term, and the 3-parameter linear policy
  almost solves the task. Mountain Car does not show that polynomial features are needed.

Figures: `curves_pendulum.png`, `sweep_deg_pendulum.png`, `curves_mcar.png`.

### 8.8 Is it the polynomial, or the size? (wheeled pendulum, SAC, 5 seeds)

| actor | params | return | smoothness | ROA area | max push | locally stable |
|---|---:|---:|---:|---:|---:|---:|
| MLP 2×256 | 67 586 | 497.3 ± 3.3 | 0.009 | 0.376 | 50.7 | 2/5 |
| Chebyshev d4 | 642 | 497.1 ± 3.4 | 0.002 | 0.400 | 58.3 | 3/5 |
| MLP 2×22 (`small`) | 662 | 498.7 ± 0.6 | 0.002 | 0.385 | 50.7 | 4/5 |

The parameter-matched MLP is as good and as smooth as the Chebyshev actor. Smoothness and
parameter count are therefore properties of a small actor, not of the polynomial form.

The same holds for certification. Full-policy certificates, default reward, 5 seeds each, all
computed in one environment:

| actor | params | certified | certified \|pitch\| per seed | median |
|---|---:|---:|---|---:|
| Chebyshev d4 (k = 2) | 642 | 3/5 | 0.78°, 0.74°, 0.03° | 0.74° |
| Chebyshev d4 (k = 1) | 642 | 3/5 | 0.29°, 0.46°, 0.04° | 0.29° |
| MLP 2×22 (k = 1) | 662 | 4/5 | 0.06°, 1.16°, 0.67°, 0.56° | 0.62° |
| MLP 2×256 (k = 1) | 67 586 | 1/5 | < 0.01° | < 0.01° |

The small MLP is certified on regions of the same size as the Chebyshev actor, and larger than
the Chebyshev actor under the same first-order treatment (k = 1). Every certified controller
recovers from all 200 boundary points in MuJoCo. The 20× gap of Section 8.6 is a gap between a
small actor and a large one: interval bounds on a 2×22 network are tight, those on a 2×256
network are not. The polynomial form adds one thing, the option of k = 2, which brings the
Chebyshev actor from 0.29° to 0.74°, level with the small MLP. A `posfix` run of the small MLP
was not trained, so the 0.85° of Section 8.6 has no size-matched counterpart yet.

### 8.10 Reproduction with the paper's own setup (`repro_paper.py`)

Sections 8.2-8.8 use our own implementations with one shared set of hyperparameters. The paper
uses Stable-Baselines3 with the tuned RL Baselines3 Zoo hyperparameters, so some of the
differences from the paper may be ours. `repro_paper.py` re-runs Mountain Car and Pendulum the
way the paper does:

| | paper (Huber et al. 2026) | Sections 8.2-8.8 | `repro_paper.py` |
|---|---|---|---|
| library | SB3, sb3-contrib | own implementation | SB3, sb3-contrib |
| hyperparameters | RL Zoo, per task | shared defaults | RL Zoo, per task |
| degree (Mountain Car / Pendulum PPO / Pendulum ARS) | 3 / 5 / 6 | 4 / 4 / 4 | 3 / 5 / 6 |
| PPO critic | Chebyshev | MLP | Chebyshev (linear in the features) |
| evaluation | 100 start positions / 50×50 start grid | random resets | 100 start positions / 50×50 start grid |
| MLP baseline | pretrained RL Zoo agents | trained here | trained here, RL Zoo settings |
| size-matched MLP | PPO on Mountain Car only | SAC on wheeled pendulum | all three algorithms, both tasks |
| seeds reported | best of 20 for some tables | mean of 3-5 | mean of 10 **and** best of 10 |

Single-seed checks (seed 0) agree with the paper: PPO + Chebyshev d5 on Pendulum gives −160.1
(paper −162.8), ARS + Chebyshev d3 on Mountain Car 97.7 (paper 98.7), SAC + Chebyshev d3 on
Mountain Car 94.9 (paper, best of 20: 98.2).

**Results** (`kaggle_stage11_paper_repro.ipynb`, 10 seeds per row; mean ± 95% CI, best and worst
seed; "solved" = seeds whose mean return over the evaluation grid is above 90 (Mountain Car) or
above −200 (Pendulum); p = Mann-Whitney test, Chebyshev vs the size-matched MLP):

| task | algo | actor | params | mean ± CI | best | worst | solved | p |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Mountain Car | PPO | Chebyshev d3 | 17 | 71.5 ± 31.1 | 97.3 | −37.4 | 8/10 | |
| | | MLP 4 | 17 | 37.9 ± 30.1 | 97.0 | −23.1 | 2/10 | 0.08 |
| | | MLP (RL Zoo) | 4 417 | 33.2 ± 37.5 | 93.5 | −54.3 | 3/10 | |
| Mountain Car | SAC | Chebyshev d3 | 17 | 94.7 ± 0.1 | 94.9 | 94.4 | 10/10 | |
| | | MLP 4 | 17 | 11.9 ± 45.1 | 89.5 | −92.8 | 0/10 | < 0.001 |
| | | MLP (RL Zoo) | 4 417 | 94.6 ± 0.4 | 95.9 | 93.3 | 10/10 | |
| Mountain Car | ARS | Chebyshev d3 | 16 | 76.7 ± 27.4 | 98.4 | −10.8 | 8/10 | |
| | | MLP 4 | 17 | 97.4 ± 0.6 | 98.5 | 95.2 | 10/10 | 1.0 |
| | | MLP (RL Zoo) | 65 | 96.6 ± 0.3 | 97.4 | 95.8 | 10/10 | |
| Pendulum | PPO | Chebyshev d5 | 217 | −182.6 ± 14.2 | −163.9 | −239.2 | 8/10 | |
| | | MLP 12×12 | 217 | −176.3 ± 3.9 | −166.6 | −187.9 | 10/10 | 0.97 |
| | | MLP (RL Zoo) | 4 481 | −180.6 ± 6.2 | −172.2 | −201.1 | 9/10 | |
| Pendulum | SAC | Chebyshev d5 | 217 | −152.5 ± 0.7 | −150.6 | −155.1 | 10/10 | |
| | | MLP 12×12 | 217 | −150.6 ± 0.5 | −149.2 | −151.5 | 10/10 | 0.001 |
| | | MLP (RL Zoo) | 67 073 | −148.3 ± 1.4 | −146.1 | −153.3 | 10/10 | |
| Pendulum | ARS | Chebyshev d6 | 343 | −596.9 ± 100.6 | −328.6 | −810.5 | 0/10 | |
| | | MLP 16×16 | 353 | −802.1 ± 206.2 | −234.7 | −1190.8 | 0/10 | 0.16 |
| | | MLP 16 (RL Zoo) | 81 | −818.1 ± 144.9 | −328.7 | −1097.2 | 0/10 | |

* **The paper's numbers are reproduced at the level of the best seed.** Chebyshev, best seed vs
  paper: Mountain Car ARS 98.4 vs 98.7, PPO 97.3 vs 98.1; Pendulum PPO −163.9 vs −162.8. The MLP
  baselines also match: Mountain Car PPO 93.5 vs 93.9, SAC 94.6 vs 94.6. Not reproduced: SAC +
  Chebyshev on Mountain Car (94.9 vs 98.2) and every ARS run on Pendulum (best −329 vs −151 for
  Chebyshev, −235 vs −218 for the MLP); the paper does not report its ARS settings.
* **Means tell a different story than best seeds.** Two of ten Chebyshev seeds fail on Mountain
  Car with ARS and with PPO, so the mean regret of the Chebyshev policy is not 4× smaller.
* **Where the polynomial form helps.** On Mountain Car with gradient-based methods: with SAC the
  17-parameter MLP fails in every seed while the 17-parameter Chebyshev policy solves every seed;
  with PPO the Chebyshev policy solves 8 of 10 seeds against 2 of 10 (p = 0.08).
* **Where it does not.** On Mountain Car with ARS the 17-parameter MLP is as good and more
  reliable (10/10 vs 8/10). On Pendulum with PPO and SAC the size-matched MLP is as good or
  slightly better. On Pendulum with ARS no actor solves the task in our runs.
* The paper reports that small MLPs fail on Mountain Car with PPO (its App. C.3). In our runs a
  4-unit MLP is unreliable there (2/10) but its best seed equals the best Chebyshev seed.


### 8.11 Harder exploration: Mountain Car ladder and sparse-reward Pendulum

Two experiments test the explanation of Section 8.10 ("the polynomial form helps where exploration
is hard"):

* `kaggle_stage12_mcar_ladder.ipynb`: Mountain Car with engine power 15, 10, 7 and 5 × 1e-4 (the
  paper's task at 15). SAC and PPO; Chebyshev d3, Chebyshev d1 (linear in the observation), a
  17-parameter MLP and the RL Zoo MLP; equal budgets for all actors; 10 seeds.
* `kaggle_stage13_pendulum_sparse.ipynb`: Pendulum with reward +1 only near the top
  (cos θ > 0.5 or > 0.9), same dynamics as Pendulum-v1. Same actors (Chebyshev d5 and d1, 12×12 MLP,
  RL Zoo MLP), SAC and PPO, 10 seeds.

Both notebooks hit the 12 h Kaggle limit; the results below are parsed from their logs. All SAC
runs of Stage 12 finished (160/160), PPO only partly; Stage 13 finished the SAC runs except 8 of
the RL Zoo MLP at c = 0.9, and no PPO run. "Solved" = success rate ≥ 0.9 on the evaluation grid;
mean return in brackets.

**Stage 12, Mountain Car, SAC** (engine power × 1e-4; lower = harder exploration):

| actor | params | power 15 (paper) | 10 | 7 | 5 |
|---|---:|---|---|---|---|
| Chebyshev d3 | 17 | 10/10 (94.6) | 10/10 (90.9) | 10/10 (85.7) | 0/10 (7.1) |
| Chebyshev d1 | 5 | 10/10 (93.6) | 10/10 (89.4) | 7/10 (62.2) | 0/10 (−0.1) |
| MLP 4 | 17 | 5/10 (34.3) | 8/10 (62.7) | 3/10 (23.6) | 0/10 (0.0) |
| MLP (RL Zoo) | 4 417 | 10/10 (94.1) | 10/10 (89.4) | 10/10 (87.5) | 1/10 (8.0) |

**Stage 12, Mountain Car, PPO** (partial; every actor 70k steps):

| actor | power 15 | power 10 |
|---|---|---|
| Chebyshev d3 | 6/10 (56.2) | 7/10 (58.6) |
| Chebyshev d1 | 2/10 (11.8) | 0/10 (−15.8) |
| MLP 4 | 5/10 (39.4) | 4/8 (45.3) |
| MLP (RL Zoo) | 8/10 (51.4) | – |

**Stage 13, sparse-reward Pendulum, SAC:**

| actor | params | cos θ > 0.5 | cos θ > 0.9 |
|---|---:|---|---|
| Chebyshev d5 | 217 | 10/10 (179.6) | 10/10 (176.2) |
| Chebyshev d1 | 9 | 10/10 (173.5) | 6/10 (140.1) |
| MLP 12×12 | 217 | 9/10 (179.9) | 10/10 (177.6) |
| MLP (RL Zoo) | 67 073 | 10/10 (180.3) | 2/2 (177.8) |

* **With SAC the Chebyshev policy beats a 17-parameter MLP on Mountain Car at every solvable
  level, and matches the 4 417-parameter MLP.** This supports the paper's claim for SAC.
* **The advantage does not grow with exploration difficulty.** The 17-parameter MLP already fails
  half of its seeds at the default power, and at power 5 every actor fails. On the sparse
  Pendulum, a harder exploration problem with the same dynamics, the size-matched MLP is as good as
  the Chebyshev policy. The Mountain Car advantage is therefore not an exploration effect; it is
  better explained by the difficulty of optimising a 4-unit MLP, which the 217-parameter MLP of
  the Pendulum tasks does not have.
* **The PPO advantage of Section 8.10 came from the budget.** There the RL Zoo MLPs ran for 20k
  steps and the Chebyshev policy for 70k (as in the paper). With 70k steps for every actor,
  Chebyshev d3 solves 6/10 seeds against 5/10 for the 17-parameter MLP and 8/10 for the RL Zoo MLP.
* **The polynomial degree matters somewhat.** Chebyshev d1 (linear in the observation) matches
  d3 on the easy levels but falls behind at power 7 (7/10), on the sparse Pendulum at c = 0.9
  (6/10) and with PPO.

### 8.9 Limitations

* The count of certified seeds (5/5 vs 4/5) does not separate the two actors; the evidence for the
  Chebyshev actor is the size of the certified region. Several ablations still use 3 seeds, and
  the twin-critic ablation is inconclusive.
* The certificates of seeds 0-2 and of seeds 3-4 were computed in two different environments
  (cached vs Kaggle). For individual seeds the linearised certificates changed by up to about 50% in
  angle when `certify.py` was re-run (for example 4.5° to 2.4° for SAC MLP seed 2), so the final numbers should come from one clean run.
* The certificates are for the identified polynomial model (R² ≈ 0.994), not for MuJoCo itself.
  The MuJoCo boundary test is a check, not a proof.
* The certified regions are small: 0.85° against 15° for the LQR, and far smaller than the
  empirical ROA. Sampling suggests the bound is conservative by a factor of 2–3 in angle.
* The MLP was certified with interval arithmetic only. Dedicated verifiers (α-CROWN, MILP) would
  give tighter bounds, so the 20× gap is a statement about this method.
* The `posfix` reward makes the Chebyshev policy certifiable but reduces its empirical ROA.
* On InvertedPendulum the Chebyshev actor shows intermittent collapses during training that the
  MLP does not (Section 8.4). Degree 2 removes them, at the cost of slower learning; the mechanism
  is not identified.
* Stages 12 and 13 stopped at the Kaggle time limit: PPO results are partial and the sparse
  Pendulum has no PPO results.
* In the paper's own setup (Section 8.10) the Chebyshev policy is clearly better than a
  size-matched MLP in one case only (SAC on Mountain Car), and its best-seed results, but not its
  means, match the paper. 10 seeds per configuration; several differences are not significant.
* The comparison with the 2×22 MLP removes parameter count, smoothness and the size of the
  certified region as advantages of the polynomial actor on this task. It was made with the
  default reward and 5 seeds only.
* Hopper is under-trained. The rola-bola failure of the polynomial actor is not explained by
  degree or budget; the position-drift explanation is a hypothesis.

## 9. Trained models

All trained models are attached to the GitHub release
**https://github.com/sewonhwang0/rl-balance/releases/tag/v1.0**:

| file | contents |
|---|---|
| `rl-balance-models.zip` (23 MB) | `results/`: 293 runs of Sections 8.2-8.9 (one folder per run with `model.pt`, `config.json`, `log.csv`, `final.json`), plus `analysis/` and `figures/` and the per-stage `analysis_stage8-10/`, `figures_stage8-10/` |
| `rl-balance-paper-repro-models.zip` (100 MB) | `paper/results_paper/`: 180 Stable-Baselines3 models of the paper reproduction (Section 8.10, `model.zip` + `result.json` per run), and the logs of Stages 12-13 (Section 8.11) |

To use them, unzip `rl-balance-models.zip` in the repository root (it creates `results/`), then
e.g. `python analyze.py --results results` or

```python
from rlbalance.train import load_agent
agent, cfg = load_agent("results/wheeled_sac_cheb-d4-tensor_s0")
```

A Stable-Baselines3 model loads with `stable_baselines3.SAC.load("paper/results_paper/<run>/model.zip")`
(PPO, or `sb3_contrib.ARS`, as the run name says).

## References

* S. Huber, H. Unger, G. Schäfer, J. Rehrl. *Chebyshev Policies and the Mountain Car Problem:
  Reinforcement Learning for Low-Dimensional Control Tasks.* ICML 2026. arXiv:2605.22305
* T. Haarnoja et al. *Soft Actor-Critic Algorithms and Applications.* 2018
* S. Fujimoto, H. van Hoof, D. Meger. *Addressing Function Approximation Error in Actor-Critic Methods.* ICML 2018
* T. Lillicrap et al. *Continuous control with deep reinforcement learning.* ICLR 2016
* J. Schulman et al. *Proximal Policy Optimization Algorithms.* 2017
* H. Mania, A. Guy, B. Recht. *Simple random search provides a competitive approach to RL.* NeurIPS 2018
* E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012
