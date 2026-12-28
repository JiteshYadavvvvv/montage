import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720

def grabcut_foreground(bgr, pr_fg_mask=None, fg_seed_mask=None, bg_seed_mask=None, iters=5):
    h, w = bgr.shape[:2]
    scale = 0.5
    small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    if pr_fg_mask is not None:
        pf = cv2.resize(pr_fg_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        mask[pf] = cv2.GC_PR_FGD
    if fg_seed_mask is not None:
        fs = cv2.resize(fg_seed_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        mask[fs] = cv2.GC_FGD
    if bg_seed_mask is not None:
        bs = cv2.resize(bg_seed_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        mask[bs] = cv2.GC_BGD

    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, None, bgdModel, fgdModel, iters, cv2.GC_INIT_WITH_MASK)
    fg_small = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg_small = cv2.morphologyEx(fg_small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    fg_small = cv2.morphologyEx(fg_small, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    fg = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    fg = cv2.GaussianBlur(fg, (5, 5), 1.0)
    return fg

def moody_grade(bgr, shadow_tint=(18, 8, 0), contrast=1.14, sat=0.92, gamma=0.95):
    img = bgr.astype(np.float32) / 255.0
    img = np.power(np.clip(img, 1e-5, 1.0), 1.0 / gamma)
    # S-curve contrast
    img = np.clip((img - 0.5) * contrast + 0.5, 0.0, 1.0)
    # Desaturate slightly & add cool teal shadows
    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat, 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    # Shadow tint (BGR)
    lum = img.mean(axis=2, keepdims=True)
    shadow_w = np.clip(1.0 - lum * 1.8, 0.0, 1.0)
    tint = np.array(shadow_tint, dtype=np.float32).reshape(1, 1, 3) / 255.0
    img = np.clip(img + shadow_w * tint, 0.0, 1.0)
    # Soft vignette
    Y, X = np.ogrid[:bgr.shape[0], :bgr.shape[1]]
    nx = (X - bgr.shape[1] / 2) / (bgr.shape[1] / 2)
    ny = (Y - bgr.shape[0] / 2) / (bgr.shape[0] / 2)
    vig = 1.0 - 0.35 * np.clip(nx**2 + ny**2, 0.0, 1.4)
    img = np.clip(img * vig[..., None], 0.0, 1.0)
    return (img * 255).astype(np.uint8)

def draw_hero_text(bg_bgr, fg_alpha, top_word, main_word, y_offset=55, stretch_y=1.32, font_size=220):
    graded = moody_grade(bg_bgr)
    pil_bg = Image.fromarray(cv2.cvtColor(graded, cv2.COLOR_BGR2RGB)).convert('RGBA')
    txt_layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    
    font_main = ImageFont.truetype('/System/Library/Fonts/Supplemental/Didot.ttc', font_size, index=2)
    tmp = Image.new('RGBA', (W, 380), (0, 0, 0, 0))
    dtmp = ImageDraw.Draw(tmp)
    bbox = dtmp.textbbox((0, 0), main_word, font=font_main)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    # Subtle dark drop shadow behind crimson text for readability
    dtmp.text(((W - tw) // 2 - bbox[0] + 3, 40 - bbox[1] + 3), main_word, font=font_main, fill=(20, 0, 0, 110))
    dtmp.text(((W - tw) // 2 - bbox[0], 40 - bbox[1]), main_word, font=font_main, fill=(215, 22, 18, 245))
    new_h = int(380 * stretch_y)
    tmp_stretched = tmp.resize((W, new_h), Image.Resampling.LANCZOS)
    paste_y = (H - new_h) // 2 + y_offset
    txt_layer.paste(tmp_stretched, (0, paste_y), tmp_stretched)
    
    font_script = ImageFont.truetype('/System/Library/Fonts/Supplemental/SnellRoundhand.ttc', 92, index=1)
    d = ImageDraw.Draw(txt_layer)
    d.text((135, 58), top_word, font=font_script, fill=(248, 248, 248, 240))

    with_text = Image.alpha_composite(pil_bg, txt_layer)
    comp_np = np.array(with_text.convert('RGB')).astype(np.float32)
    orig_np = cv2.cvtColor(graded, cv2.COLOR_BGR2RGB).astype(np.float32)
    a = fg_alpha[..., None]
    out_rgb = orig_np * a + comp_np * (1.0 - a)
    return cv2.cvtColor(np.clip(out_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

# 1. DhXmuMTKHPO @ 0.5s (y=656:1264!)
cap = cv2.VideoCapture('clips/DhXmuMTKHPO.mp4')
cap.set(cv2.CAP_PROP_POS_MSEC, 500)
_, f1 = cap.read()
cap.release()
f1 = cv2.resize(f1[656:1264, 0:1080], (W, H))
gray1 = f1.mean(axis=2)
yy1, xx1 = np.mgrid[:H, :W]
fg_seed1 = (xx1 > 760) & (gray1 < 130)
pr_fg1 = (xx1 > 680) & (gray1 < 165)
bg_seed1 = (xx1 < 640) | ((gray1 > 195) & (yy1 < 550))
a1 = grabcut_foreground(f1, pr_fg1, fg_seed1, bg_seed1, iters=6)
res1 = draw_hero_text(f1, a1, "Kya", "Umar", y_offset=70, stretch_y=1.35, font_size=225)

# 2. Dg7eEU3TBZQ @ 6.2s
cap = cv2.VideoCapture('clips/Dg7eEU3TBZQ.mp4')
cap.set(cv2.CAP_PROP_POS_MSEC, 6200)
_, f2 = cap.read()
cap.release()
f2 = cv2.resize(f2[650:650+608, 0:1080], (W, H))
gray2 = f2.mean(axis=2)
yy2, xx2 = np.mgrid[:H, :W]
# Only hands/gloves/dash in lower area
fg_seed2 = (gray2 < 52) & (yy2 > 340)
pr_fg2 = (gray2 < 95) & (yy2 > 300)
bg_seed2 = (yy2 < 270) | ((gray2 > 135) & (yy2 < 610)) | ((xx2 > 450) & (xx2 < 830) & (yy2 < 580))
a2 = grabcut_foreground(f2, pr_fg2, fg_seed2, bg_seed2, iters=6)
res2 = draw_hero_text(f2, a2, "Kya", "Shama", y_offset=50, stretch_y=1.32, font_size=215)

# 3. Dg43fJHzsGz @ 11.2s
cap = cv2.VideoCapture('clips/Dg43fJHzsGz.mp4')
cap.set(cv2.CAP_PROP_POS_MSEC, 11200)
_, f3 = cap.read()
cap.release()
f3 = cv2.resize(f3[1080:1080+810, 0:1440], (W, H))
# Clean inpaint sky text across wider ROI
roi = f3[30:190, 200:850]
hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
txt_mask_roi = ((hsv_roi[:,:,2] > 180) & (hsv_roi[:,:,1] < 100)).astype(np.uint8) * 255
txt_mask_roi = cv2.dilate(txt_mask_roi, np.ones((7,7), np.uint8))
full_inpaint = np.zeros((H, W), dtype=np.uint8)
full_inpaint[30:190, 200:850] = txt_mask_roi
f3 = cv2.inpaint(f3, full_inpaint, 7, cv2.INPAINT_TELEA)

gray3 = f3.mean(axis=2)
yy3, xx3 = np.mgrid[:H, :W]
fg_seed3 = (gray3 < 42) & (yy3 > 140) & (xx3 > 200) & (xx3 < 1100)
pr_fg3 = (gray3 < 75) & (yy3 > 140) & (xx3 > 200) & (xx3 < 1100)
bg_seed3 = (yy3 < 130) | (gray3 > 110) | (xx3 < 160) | (xx3 > 1150)
a3 = grabcut_foreground(f3, pr_fg3, fg_seed3, bg_seed3, iters=6)
res3 = draw_hero_text(f3, a3, "Kya", "Zamana", y_offset=55, stretch_y=1.32, font_size=210)

preview = np.vstack([
    cv2.resize(res1, (960, 540)),
    cv2.resize(res2, (960, 540)),
    cv2.resize(res3, (960, 540)),
])
cv2.imwrite('work/mask_preview.jpg', preview)
print('Updated work/mask_preview.jpg')
