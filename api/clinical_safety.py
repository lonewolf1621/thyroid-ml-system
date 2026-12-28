"""Clinical-readiness safety helpers: uncertainty, abstention, data quality.

Research demo only. These heuristics do not make the system a medical device
and must not be presented as clinical validation.
"""
from PIL import Image
import numpy as np

UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.40, 0.60

def uncertainty(probability: float) -> dict:
    p=float(probability); uncertain=UNCERTAIN_LOW <= p <= UNCERTAIN_HIGH
    return {"uncertain": uncertain, "band":[UNCERTAIN_LOW,UNCERTAIN_HIGH],
      "message": ("Uncertain — score is near the decision threshold; abstain / seek qualified review in any real setting." if uncertain else "Score is outside the uncertain band; still an uncalibrated demo score, not a diagnosis.")}

def tabular_quality(data) -> list[str]:
    w=[]
    if data.TSH>100: w.append("TSH is extremely high; verify units/assay and transcription.")
    if data.TSH==0: w.append("TSH is zero; verify units/assay and transcription.")
    if data.FTI and data.TT4 and data.T4U:
        expected=data.TT4*data.T4U
        if expected and abs(data.FTI-expected)/expected>0.35:
            w.append("FTI is inconsistent with TT4 x T4U by >35%; verify lab values/units.")
    if data.age<18: w.append("Age under 18: historical training data may not represent paediatric patients.")
    if data.pregnant=="t": w.append("Pregnancy flagged: reference intervals differ; demo is not validated in pregnancy.")
    return w

def image_quality(image: Image.Image) -> dict:
    """Heuristic OOD/quality flags; not a validated OOD detector."""
    w,h=image.size; arr=np.asarray(image.convert("RGB"),dtype=np.float32)
    gray=arr.mean(axis=2); saturation=(arr.max(axis=2)-arr.min(axis=2)).mean()
    aspect=max(w,h)/max(1,min(w,h)); flags=[]
    if aspect>=2.2: flags.append("very_wide_or_tall_possible_composite")
    if saturation>35: flags.append("strong_colour_unlike_grayscale_ultrasound")
    if gray.std()<12: flags.append("very_low_contrast")
    if min(w,h)<64: flags.append("very_small_image")
    # horizontal panel seams: rows much brighter/darker than neighbours
    rowmean=gray.mean(axis=1); seams=int((np.abs(np.diff(rowmean))>45).sum())
    if seams>=2: flags.append("possible_multi_panel_composite")
    score=min(1.0, 0.34*len(flags))
    return {"flags":flags,"ood_heuristic_score":round(score,3),
      "cannot_assess": len(flags)>=2,
      "note":"Heuristic quality/OOD check only; not validated. Clean single grayscale ultrasound without overlays is the intended demo input."}
