from PIL import Image
from api.clinical_safety import uncertainty, image_quality, tabular_quality
from api.main import PatientData

def test_uncertain_band():
    assert uncertainty(0.5)["uncertain"] and not uncertainty(0.9)["uncertain"]
def test_composite_colour_cannot_assess():
    img=Image.new("RGB",(800,200),(255,0,0))
    q=image_quality(img); assert q["cannot_assess"] and q["flags"]
def test_clean_gray_not_cannot_assess():
    import numpy as np
    a=np.random.default_rng(1).integers(0,255,(224,224),dtype=np.uint8)
    q=image_quality(Image.fromarray(a).convert("RGB")); assert not q["cannot_assess"]
def test_tabular_quality():
    d=PatientData(age=10,sex="F",TSH=200,T3=1,TT4=100,T4U=1,FTI=10,pregnant="t")
    assert len(tabular_quality(d))>=3
