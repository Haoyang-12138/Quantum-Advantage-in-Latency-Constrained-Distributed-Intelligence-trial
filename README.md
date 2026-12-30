# Quantum advantage in latency-constrained distributed intelligence

**Six-round feasibility trial · CPU only · no paid services.** Can two controllers with the same delayed information make better joint decisions with pre-distributed entanglement than with any classical shared randomness and local memory? The target is a decision made before the next message arrives. No faster-than-light signalling is assumed.

## Trial record

Read the highest numbered completed report in [rounds/](rounds/) for the current decision. Each report closes one round. The earlier exploratory calculation is a calibration only. A terminal verdict ends the trial, including a positive verdict. No automatic extension.

| Round | Deliverable | Decision question |
|---|---|---|
| [R1](rounds/R1.md) | Literature and reproducible calibration | Does a delayed independent input model reduce to biased CHSH? |
| R2 | Independent check with causal histories, select one task | Does stale information, prediction or a simple classical policy remove the proposed effect? |
| R3 | Specify a small task with a physical cost and temporal coupling | Can current routing affect future costs? Freeze assumptions and objective before optimizing quantum strategies. |
| R4 | Exact classical optimization or certified upper bound, feasible quantum policy | Can the latter exceed the former with identical observations and deadlines? |
| R5 | Stress test the strongest result | Does it survive perturbations of workloads, visibility, heralded availability and timing? Count pairs consumed. |
| R6 | Reproduction and adversarial review | GO, PIVOT or STOP, with the strongest surviving claim and first failure case. |

## Decision rules

- **GO for follow-up** requires a reproducible separation beyond numerical uncertainty against a certified classical bound in a motivated task, or a substantive, checked new analytic result. Identify closest prior work and residual doubt. Reward, latency and entanglement use are separate metrics.
- **PIVOT** ends this trial if the only defensible result addresses another question. **STOP** if the effect reduces to known games with no new insight, depends on unfair information or artificial scoring, or lacks a credible test within budget. Check for early exit after R2 and R4. An inconclusive search is not a no-go theorem.
- No GPU rental, external model API, hardware purchases, paid CI or private datasets. Each round adds a report and the code/data needed for reproducibility. State exactly what was run, assumptions, failure modes, and next decision. No changes to earlier results without an explicit erratum.

## Reproduce the calibration

Run `python3 calibration.py` with Python 3.10+ (standard library only). The output is deterministic. It measures game score, not AI throughput. The research question remains open for genuinely coupled decisions.
