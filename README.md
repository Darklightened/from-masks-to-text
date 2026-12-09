# From Masks to Text

Woojin Kim · Topics in System Software · Fall 2026

[Open the website](https://darklightened.github.io/from-masks-to-text/)

From Masks to Text is a browser-based demonstration of masked diffusion for a four-sentence language. It uses this known distribution to compare token predictions before and after a word is revealed.

| Sentence | Probability |
| --- | ---: |
| `The cat eats fish` | 45% |
| `The cat eats tuna` | 15% |
| `The dog eats kibble` | 30% |
| `The dog eats treats` | 10% |

Each word is one token. To calculate an exact prediction, the site keeps the sentences consistent with the visible words and renormalizes their probabilities. With `The [MASK] eats [MASK]`, the chance of `fish` is 45%. With `cat` visible, it rises to $0.45/(0.45+0.15)=0.75$.

## Experiments

### Forward

Choose a sentence and move the time slider. A token is replaced by `[MASK]` when its uniform random threshold falls below the mask probability $m(t)$. The slider keeps the four thresholds fixed until you select **Resample masks**, so a masked position stays masked as time increases. At $t=0.5$, the expected mask count is $4m(0.5)$, which is 2 under the linear schedule and 1 under the quadratic schedule. [Austin et al., §3](https://arxiv.org/abs/2107.03006)

### Training

Send a masked sentence to **Training** and select a position to compare the learned probabilities with the exact conditional distribution. The predictor stores one softmax for each masked context and position. It updates the logits with AdaGrad using the weighted cross-entropy over masked positions.

$$
\ell_\theta(x_0,x_t,t)=\frac{m'(t)}{m(t)}
  \sum_{i:\,x_t^i=\mathrm{MASK}} -\log p_\theta(x_0^i\mid x_t,i).
$$

Random training uses $m(t)=t$ and draws $t$ uniformly, giving a weight of $1/t$. The weight for an imported quadratic example is $2/t$. The expected-loss plot integrates the linear-schedule objective over all four sentences and their mask patterns. With the default example and seed, training on that example once and then on 250 random examples reduces the plotted loss from 2.079 to 1.574 nats. [Sahoo et al., §3.4–3.5](https://arxiv.org/html/2406.07524) · [Nie et al., Eq. 3](https://arxiv.org/html/2502.09992#S2.SS1)

### Reverse

Use **Step** to follow a trajectory from four masks toward a complete sentence. With the linear schedule, a position masked at time $t$ becomes visible at time $s<t$ with probability $1-s/t$. In **Exact joint**, all positions selected for a step take their words from the same conditional draw. In **Learned marginals**, the model draws selected words independently from their per-position predictions. **Ordered reveal** lets you set an order and the number of tokens revealed per step. It stops if a batch leaves no compatible source sentence. The reveal map records each word's first appearance, and the plot shows the mean entropy over remaining masked positions. [Sahoo et al., §3.2.2](https://arxiv.org/html/2406.07524) · [Nie et al., §2.4](https://arxiv.org/html/2502.09992#S2.SS4) · [Kim et al., token ordering](https://proceedings.mlr.press/v267/kim25ah.html)

### Ordering

Open **Ordering** to compare which of the two masks in `The [MASK] eats [MASK]` is filled first. Subject-first and food-first use fixed orders. Confidence-first chooses the position with the largest probability assigned to any candidate word. Information-first chooses the position that minimizes the expected entropy of the remaining mask. It computes that expectation by weighting each possible first word's remaining entropy by the word's predicted probability.

With the exact predictor, the subject has higher top-word probability (60% versus 45%). Revealing the subject leaves **0.811 bits** of expected food entropy, since either animal has two possible foods with probabilities 75% and 25%. Revealing the food determines the animal, leaving **0 bits**. All four sequential policies produce the same exact final joint in this example by the chain rule. Select **Training Lab model** to see how approximate conditionals can change the result. Each panel reports total variation from the source joint, or half the sum of the absolute probability differences, and the mass assigned to pairs absent from the corpus.

This example isolates the effect of a single reveal on the remaining uncertainty. Yang et al. propose a sampler that weighs downstream uncertainty against the uncertainty of the current action. Huang et al. found that uncertainty-based policies can favor boundary positions and frequent, low-information tokens on their reasoning and planning tasks. In a November preprint, Berrayana et al. found that an attention-based dependency heuristic often reduced to left-to-right decoding in matched one-token-at-a-time experiments on LLaDA and Dream. The four-sentence experiment tracks probability changes on a known distribution. The papers evaluate larger models and tasks. [Yang et al., ICML 2026](https://proceedings.mlr.press/v306/yang26bx.html) · [Huang et al., ACL 2026](https://aclanthology.org/2026.acl-long.311/) · [Berrayana et al., November 2026 preprint](https://arxiv.org/html/2611.33823v2)

### Recorded model runs

Open **Recorded generation** from the Ordering section. **Step** and **Play** show the recorded reveal events, and the scatterplot maps each output position to the step when it became visible. Click a token position to inspect it. The grid includes every recorded position and prints token text for a short excerpt.

- In Makarov et al.’s NLD-3B example, GSM8K test item 28 and block 1, one token is already supplied. The other 31 commit over steps 0–8. The word `miles` commits at step 0 before the digits to its left, and eight positions commit together at step 7. [Figure 1](https://arxiv.org/pdf/2611.20693v1#page=2) · [Authors’ trace data](https://github.com/rmakarovv/fast-at-the-frontier/blob/main/paper/block_cands.json)
- In the LLaDA authors’ log, each of the 64 recorded steps reveals a single position. Position 27 is first and position 1 appears at step 37. The experiment extracts the first visible frame of each position directly from the saved log. [Pinned LLaDA log](https://github.com/ML-GSAI/LLaDA/blob/57a3a4f96eccf7736415e528e481d32a4f94f7a8/visualization/sample_process.txt)

These traces show when positions become visible for the recorded prompts and samplers. A batch reveals multiple positions in one recorded step, with no separate order within that step. Candidate predictions at still-masked positions are outside the scope of these replays.

### Compare

In **Compare**, reveal the subject to see the conditional food probabilities. Then use **Run comparison** to draw 1,000 subject and food pairs with each sampler. Sequential sampling draws the food conditioned on the subject and reproduces the original joint distribution. Independent parallel sampling draws both words from their marginals under the same masked context. The probability of a compatible pair is $0.60^2+0.40^2=0.52$, so **48%** of independent pairs fall outside the four-sentence distribution. The simulated percentage varies by seed.

## Run locally

Run this command from the source directory to start a static file server.

```sh
python -m http.server 8000
```

Open [localhost:8000](http://localhost:8000/). All training and sampling run in the browser. `engine.mjs` contains the corpus, predictor, and samplers. `ordering.mjs` enumerates the two-step trajectories. `traces.mjs` stores the published trace data, and `trace-player.mjs` renders the replay and scatterplot. `main.mjs` connects the calculations to the interface, and `scene.mjs` draws the opening illustration.

## References

- Austin et al. (2021). [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006).
- Sahoo et al. (2024). [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524).
- Nie et al. (2025). [Large Language Diffusion Models](https://arxiv.org/html/2502.09992).
- Kim et al. (2025). [Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions](https://proceedings.mlr.press/v267/kim25ah.html).
- Yang et al. (2026). [Improving Sampling for Masked Diffusion Models via Information Gain](https://proceedings.mlr.press/v306/yang26bx.html).
- Huang et al. (2026). [Empirical Analysis of Decoding Biases in Masked Diffusion Models](https://aclanthology.org/2026.acl-long.311/).
- Berrayana et al. (2026). [Pitfalls of Dependency-Ready Decoding for Masked Diffusion Language Models](https://arxiv.org/abs/2611.33823).
- Yao (2026). [Decoding in Order-Agnostic Language Models: Chain-Rule Deviation and Uniform Spreading](https://arxiv.org/abs/2606.00997).
- Cai and Li (2026). [Confidence-Based Decoding is Provably Efficient for Diffusion Language Models under Random Ordering](https://arxiv.org/abs/2603.22248).
