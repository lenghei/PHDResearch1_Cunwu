"""Format the recorded numerical degradation recipes for figures."""
import json

def label(value):
    p=json.loads(value) if isinstance(value,str) else value
    items=[]
    for k,v in p.items():
        if k=="Normal":continue
        if k.startswith("Gauss"):s=f"Gaussian σ={v['sigma']:g}"
        elif k.startswith("JPEG"):s=f"JPEG Q{v['quality']}"
        elif k.startswith("Motion"):s=f"Motion k={v['kernel']}"
        elif k.startswith("Defocus"):s=f"Defocus r={v['radius']}"
        elif k.startswith("Downscale"):s=f"Downscale ×{v['factor']:g}"
        elif k.startswith("Shot"):s=f"Shot photons={v['photons']}"
        elif k.startswith("Haze"):s=f"Haze β={v['beta']:g}, A={v['airlight']}"
        elif k.startswith(("Overexposed","Underexposed")) or k=="LowLight":
            s=f"{'Overexp.' if k.startswith('Over') else 'Underexp.' if k.startswith('Under') else 'Low light'} g={v['gain']:g}, b={v['bias']:+g}"
        elif k=="Rain":s=f"Rain ({v.get('streaks',200)} streaks)"
        elif k=="RollingShutter":s=f"Rolling shutter ({v['max_shift_fraction']:g}, {v['waves']} waves)"
        else:s=k
        items.append(s)
    return " + ".join(items) if items else "Normal"
