# Post-trade exception handling at 20% review capacity

Technical report · FinOps-R

The locked FinOps-R study asks whether a more elaborate routing policy reduces harm after manual review. TradeOps-Sim supplies the cases and outcomes. The study separates the model decision from tests of whether a workflow can resume safely.

## Model comparison

C1 uses histogram gradient boosting. C3 adds a train-fitted domain representation. C5 combines ensemble evidence, reference features, action evidence, calibration and review allocation. The primary test compares C5 with C1 on entity-disjoint cases at the same 20% simulated manual capacity. Harm after routing is the decision endpoint. Macro-F1 measures classification before the full consequence of a routing error is known.

| Candidate | Macro-F1 | Residual harm per 1,000 |
| --- | ---: | ---: |
| C1 | 0.96310 | 74.75 |
| C3 | 0.96558 | 68.22 |
| C5 | 0.96449 | 136.93 |

In the 12,000-case reference study, C5 improved macro-F1 by 0.00139 over C1 yet incurred 62.18 more harm units per 1,000. The paired interval for C1 minus C5 was [−0.09271, −0.03547] per case. Under stress, C5 required 36.30% manual intervention and harm rose to 362.71 per 1,000 versus 141.45 for C1. C3's macro-F1 difference had a cluster-bootstrap interval of [−0.00189, 0.00717].

## Qualification and replay

Stage 5 binds the fixed model record to nine Stage 4 orchestration scenarios. The latter recorded zero duplicate simulation effects and zero external executions. Check the model run identity and the orchestration record separately before reconciling their dispositions. Integrated qualification passed, model promotion remained on hold and the archived release decision awaited external CI. C1 remains the reference. The software checks cannot turn the adverse harm comparison into a model improvement.

## Source record

- [Project documentation at 07de57e2a](https://github.com/ReviveCoding/FinOps-R/blob/07de57e2a6d3fbae3b04c4f0483b21651943dc14/README.md)
- [artifacts/qualification/integrated_stage5_v1r1/INTEGRATED_QUALIFICATION_REPORT.md](https://github.com/ReviveCoding/FinOps-R/blob/07de57e2a6d3fbae3b04c4f0483b21651943dc14/artifacts/qualification/integrated_stage5_v1r1/INTEGRATED_QUALIFICATION_REPORT.md)
- [docs/INTEGRATED_QUALIFICATION_STAGE5.md](https://github.com/ReviveCoding/FinOps-R/blob/07de57e2a6d3fbae3b04c4f0483b21651943dc14/docs/INTEGRATED_QUALIFICATION_STAGE5.md)
- [artifacts/qualification/integrated_stage5_v1r1/integrated_qualification_decision.json](https://github.com/ReviveCoding/FinOps-R/blob/07de57e2a6d3fbae3b04c4f0483b21651943dc14/artifacts/qualification/integrated_stage5_v1r1/integrated_qualification_decision.json)
