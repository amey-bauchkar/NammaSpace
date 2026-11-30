"""Accept or reject a repaired region. A false accept is worse than a false reject, so every test must pass."""
import numpy as np

MIN_VIEWS = 8                 # fewer check photos than this cannot support a decision
MIN_GAIN = 0.01               # mean LPIPS drop; shortcut: fixed margin, replace with measured run-to-run noise
MIN_SHARE_BETTER = 0.75
MAX_VIEW_LOSS = 0.03
MAX_PSNR_DROP = 0.2


def decide(before, after):
    """before / after: per check photo {"lpips": .., "psnr": ..} of the same photos in the same order."""
    if len(before) != len(after):
        raise ValueError("before and after must cover the same photos")
    if len(before) < MIN_VIEWS:
        return {"accept": False, "reasons": [f"only {len(before)} check photos (needs {MIN_VIEWS})"]}
    gain = np.array([b["lpips"] - a["lpips"] for b, a in zip(before, after)])
    psnr = float(np.mean([a["psnr"] - b["psnr"] for b, a in zip(before, after)]))
    if not (np.isfinite(gain).all() and np.isfinite(psnr)):
        return {"accept": False, "reasons": ["non-finite score"]}
    mean, share, worst = float(gain.mean()), float((gain > 0).mean()), float(-gain.min())
    reasons = []
    if mean < MIN_GAIN:
        reasons.append(f"mean LPIPS gain {mean:.4f} < {MIN_GAIN}")
    if share < MIN_SHARE_BETTER:
        reasons.append(f"only {share:.0%} of check photos improved")
    if worst > MAX_VIEW_LOSS:
        reasons.append(f"one photo got worse by {worst:.4f} LPIPS")
    if psnr < -MAX_PSNR_DROP:
        reasons.append(f"mean PSNR fell {-psnr:.2f} dB")
    return {"accept": not reasons, "reasons": reasons, "lpips_gain": round(mean, 4), "share_better": round(share, 3),
            "worst_view_loss": round(worst, 4), "psnr_change": round(psnr, 3), "views": len(gain)}
