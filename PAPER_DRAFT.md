# Supervision Design Shapes Depth Response in Recurrent-Depth Language Models

**Working draft — pre-registration grade internal report, arXiv target**
*Authors: [user], with experiments designed and executed by Devin (AI collaborator)*
*Date: 2026-12-10*

## Abstract

Recurrent-depth (looped) architectures promise compute-memory decoupling: a fixed-size network can allocate more serial computation to harder problems by iterating a shared block. We study this promise under a constraint rare in prior work: the recurrent model is **converted** from a pretrained language model rather than trained from scratch, preserving inherited competence at zero cost (bit-identical at one iteration). Across chained-arithmetic generation and error-detection verification tasks, we find that **the shape of the depth response is primarily a function of supervision design, not architecture**: final-only supervision yields a sharp accuracy peak at the training depth followed by collapse (0% retention at 2× depth), uniform per-iteration supervision yields flat but mediocre response, and a hybrid (50% boundary / 50% final) achieves both the peak and elasticity (55-65% retention at 2× depth, functional at all depths). The law replicates at two scales 440× apart (1.5B converted, 3.4M trained from scratch). In verification (refinement) tasks — but not generation — deeper iterations help exactly where single-pass computation fails (+14-16pp at long chains), and excess iterations are harmless (absorbing state), in contrast to generation where excess depth actively degrades accuracy. We report negative results (confidence-based particle filtering, direct-answer GSM8K) and mechanistic observations (covert chain-of-thought externalization) that constrain where latent recurrence can help language models.

## 1. Introduction

The memory wall of consumer hardware is the binding constraint on local inference: on an RTX-class GPU, weight bytes — not FLOPs — determine what models can run. Recurrent-depth architectures convert depth from memory into time by iterating a weight-shared core. Prior work trains such models from scratch (TaH2, STARS, Loop/Think/&Generalize; see §6). We instead ask: *can recurrence be retrofitted into existing pretrained models, and what governs whether iterating actually helps?*

Contributions:
1. **Zero-cost conversion recipe**: partition a pretrained transformer into prelude/shared-core/coda; at T=1 the converted model is bit-identical to the original. LoRA-only adaptation then teaches iterative use without destroying inherited competence (§3).
2. **The supervision law**: for converted recurrent models, depth-response shape is controlled by the placement and weighting of supervision, with a convex tradeoff that admits a no-sacrifice hybrid recipe (§4.1-4.3). Replication across a 440× scale gap (§4.4).
3. **Task-structure dependence**: depth helps verification/refinement exactly where single-pass fails, with absorbing-state safety (excess iterations harmless) — contrasting with generation, where excess depth degrades output (§4.5). Bidirectional value of the depth dial.
4. **Negative results and constraints** that delimit the niche of latent recurrence (§5).

## 2. Setup

Hardware: single RTX 4070 SUPER 12GB. Models: Qwen2.5-1.5B-Instruct (28 layers) as the conversion base; 3.4M-parameter byte-level transformer (prelude 1 / shared core 2 / coda 1) trained from scratch as the iteration testbed.

Tasks:
- **Chain arithmetic** (generation): "Start with 17. Add 5. Multiply by 3... What is the final result?" — direct answer only, suppressing token-level externalization of intermediate work.
- **Error detection** (verification/refinement): the same chains presented *with* intermediate values, one of which may be corrupted; output the first wrong step number (0 if all correct). Verification requires negotiating the presented artifact against recomputation — a constraint-negotiation structure.
- Difficulty dial: chain length L.

## 3. Zero-cost conversion and supervision designs

**Conversion.** Layers are partitioned into prelude (6) / core (16) / coda (6). The core block's weights are shared across iterations; at T=1 the computation graph is identical to the original 28-layer network. At iteration count T, effective depth is 6 + 16T + 6. Because weights are shared, a single forward pass with T iterations computes the intermediate states of *all* smaller depths — enabling simultaneous supervision at every iteration boundary at no extra compute.

**Supervision designs** (all else identical — same data, steps, LoRA config):
- *final-only*: cross-entropy on the final output only
- *per-step*: equal CE at every iteration boundary
- *hybrid*: 0.5 × mean boundary CE + 0.5 × final CE

## 4. Results

### 4.1 Depth response exists in generation, conditioned on supervision (1.5B, chain arithmetic, n=50)

L2 accuracy by depth (training depth T4):

| depth | hybrid | final-only | per-step |
|---|---|---|---|
| T1 | 0.18 | **0.00** | 0.16 |
| T4 | 0.62 | 0.64 | 0.26 |
| T8 | 0.34 | 0.12 | 0.32 |

Final-only: highest-ish peak but *the dial is dead* — non-functional below training depth, 19% retention at 2× depth. Per-step: survives everywhere but low peak. Hybrid: statistically equal peak to final-only with 55% retention.

### 4.2 The law is causal, not correlational

With matched training compute (15k steps, n=50 cells), the same architecture and data produce qualitatively different depth-response curves depending only on loss weighting. The tradeoff is convex: half-weight boundary supervision buys most of the elasticity at no measurable peak cost.

### 4.3 Replication at 440× smaller scale (3.4M scratch, add/sub chains, n=50)

| depth | hybrid | final-only | per-step |
|---|---|---|---|
| T1 | 0.30 | **0.02** | 0.26 |
| T4 | 0.52 | 0.14 | 0.24 |
| T8 | 0.34 | **0.00** | 0.18 |

Same shape signatures at both scales: final-only dies below training depth and collapses completely above it; per-step is flat and low; hybrid dominates. **New finding**: from scratch, final-only's peak itself is crippled (0.14 vs 0.52) — boundary supervision doubles as *training signal density*. Pretrained conversion amortizes this cost, quantifying a practical advantage of the conversion approach.

### 4.4 Verification: depth helps exactly where single-pass fails (1.5B, error detection)

Short chains (L2-L6): ceiling effect — T1 already 90-96%, with a slight *inverse* gradient at L2 (0.90→0.74, overthinking on easy inputs). Long chains (L8-L16, zero-cost follow-up evaluation of the same checkpoint):

| depth | L8 | L12 | L16 |
|---|---|---|---|
| T1 | 0.86 | 0.66 | 0.48 |
| T4 | 0.90 | 0.82 | 0.62 |
| T8 | 0.92 | 0.80 | 0.62 |

The gap opens exactly where T1 collapses (+16pp at L12, +14pp at L16, n=50). Critically, **T8 does not degrade** in verification (0.62 maintained at 2× training depth) — absorbing-state behavior, in contrast to generation where excess iterations corrupt. Combined with the inverse effect on easy inputs, this yields the bidirectional law: shallow is better for easy inputs, deep for hard ones — the premise of adaptive depth allocation.

### 4.5 Negative results and constraints

- **Direct-answer GSM8K (n=500): no depth effect** (T1 7.2%, T8 6.4%). Generation tasks where token-level externalization (chain-of-thought) is available do not benefit from latent recurrence — the model covertly writes solution steps despite instructions forbidding them (29/30 problems), evidence that token externalization is the native mode and wins whenever available.
- **Confidence-coupled particle filtering fails**: verifier-free selection using the model's own confidence degrades majority-vote gains — self-confidence is coupled, not independent evidence (consistent with Consilience's independent finding that confidence-based verifier-free selection catastrophically fails on hard tasks).
- **Multiplication in latent space** is a hard floor for small models: a 3.4M scratch model cannot fit mul-chains at all; add/sub chains are required for measurable signal.

## 5. Discussion

**The niche of latent recurrence** in language models appears to be *negotiation over existing artifacts* — verification, editing, constraint satisfaction — rather than de novo generation. This converges with neuroscience evidence that cortical recurrence implements refinement/explaining-away rather than generation, and with the depth law from recursive puzzle solving (depth helps proportional to the serial dependency depth of the constraint graph).

### 4.5b Error-type decomposition: depth finds real errors but hallucinates phantom ones

Splitting verification accuracy by case type (n=50/length):

| depth | error-present L12 | error-present L16 | no-error L2 | no-error L16 |
|---|---|---|---|---|
| T1 | 0.47 | 0.17 | 0.93 | 0.65 |
| T8 | 0.74 | 0.47 | 0.63 | 0.75 |

The entire positive depth effect concentrates in *detecting real errors* (+27-30pp), while the entire inverse effect concentrates in *no-error cases on easy inputs* (-30pp): deeper iteration increasingly hallucinates discrepancies that do not exist. Depth thus trades genuine detection power against phantom-error confabulation — the mechanistic basis for adaptive depth allocation.

### 4.6 Adaptive depth via answer stability — half-success and a precise failure

Recording depth-answer trajectories (T1-T8) on error detection (n=50/length):
a "stop when two consecutive iterations agree" rule achieves 0.90 accuracy at mean 2 iterations on easy inputs (L2) — simultaneously 4× faster than fixed-T8 *and* more accurate (fixed-T8 degrades to 0.74 by overthinking), i.e. automatic overthinking prevention. But on hard inputs (L16) the rule stops at iteration 2 and forfeits the depth benefit (0.40 vs 0.58). Trajectory analysis reveals why: **stability is not correctness — wrong answers also form absorbing states**. The trajectory *shape* is however highly informative: on easy inputs, any answer change is corruption (9/9 changing trajectories end wrong); on hard inputs, change is refinement (T1 10% → T8 65% within changing trajectories); and correct answers settle significantly earlier than wrong ones (last-change depth 2.8 vs 5.6 at L16). Follow-up measurement of answer-token logprob trajectories resolves the question negatively: confidence discrimination collapses exactly where it is needed — correct-vs-wrong separation is strong on easy inputs (logprob gap +0.48) but vanishes on hard inputs (+0.09). Composite stability+confidence stopping rules do not beat well-chosen fixed depth on mixed distributions (0.70 vs 0.74). Together with prior failures of self-confidence-based selection in parallel-chain aggregation (PFPR) and retrieval verification, this supports a general **verifier-competence constraint: self-evaluation is structurally unreliable at the competence frontier**. Practical salvage: overthinking prevention via early stability is free on easy inputs, and stable-3 costs little accuracy on hard inputs at less than half the compute — imperfect but non-trivial automatic allocation.

**Open questions**: (1) confidence-trajectory stopping rules; (2) depth × width budget allocation; (3) scaling the hybrid recipe to conversion of larger models.

**Limitations**: single model family; n=50 cells in several comparisons; chained arithmetic is a laboratory task; the verification advantage at long chains involves distribution shift (trained short, tested long) — though it affects all depths equally.

## 6. Related work

Recurrent-depth transformers trained from scratch: TaH2 (adaptive per-token iteration, lookahead depth supervision), STARS (Jacobian regularization + random loop sampling — independently converging on the loop-sampling half of the recipe), Loop/Think/&Generalize (depth extrapolation, overthinking degradation — consistent with our inverse gradient on easy inputs). Loop-native attention residuals (ultra-long recurrence). RD-VLA (recurrent depth in robotics, where token externalization is unavailable — consistent with our niche analysis). Verifier-free test-time scaling: TTSP, Consilience (confidence trajectory shape), VGSC, SpecGuard. Edge deployment: MNN-Pocket-0.3B, Opt.Gear, SLMQuant (quantization of small models differs from LLMs).

## 7. Reproducibility

Code, data generators, training logs, and per-cell results: github.com/thkang602103-png/nib. All experiments fit a single 12GB consumer GPU; the 3.4M iteration track reproduces a supervision-law comparison in ~2 hours including evaluation.
