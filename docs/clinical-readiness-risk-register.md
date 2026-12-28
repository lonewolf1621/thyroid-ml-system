# Clinical-readiness risk register (research demo)

**Intended use:** portfolio research demo on synthetic/demo data; education and
model-evaluation discussion. **Out of scope:** hospital/live clinical use,
diagnosis, treatment, referral decisions, real patient data. No medical-device
claim, regulatory clearance, or clinical validation is made.

| Risk | Mitigation in demo | Residual gap |
|---|---|---|
| Non-ultrasound/composite/annotated image gets confident label | Heuristic image-quality/OOD flags, `cannot_assess` assessment, warnings | Heuristic is not a validated OOD detector |
| Score near threshold treated as definite | 0.40–0.60 uncertain/abstain band (tabular + image) | Band is a safety prompt, not calibrated |
| Uncalibrated probabilities read as personal risk | Capped display, explicit uncalibrated wording, calibration in tabular card | Image calibration not established |
| Lab unit/transcription errors | Plausibility warnings (extreme TSH, FTI vs TT4×T4U, age<18, pregnancy) | Cannot verify assay/units |
| Historical tabular separability overclaimed | CV + TSH ablation in tabular model card | No prospective/external clinical validation |
| Grad-CAM read as lesion outline | Caption: sanity check, not segmentation/diagnosis | Explanation fidelity not clinically validated |
| Privacy | Synthetic-only notice, in-memory uploads, no lab values in logs | Hosting logs may persist until restart |
| Subgroup harm | Limitations stated | Age/sex subgroup audit still needed |

Next research steps: validated OOD detector, image calibration, subgroup and
external error analysis, accessibility pass, prospective silent evaluation only
under proper ethics/governance — not hospital deployment.
