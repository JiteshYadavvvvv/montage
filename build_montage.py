#!/usr/bin/env python3
"""
Cinematic 1080p60 Motorcycle Montage Builder
Replicates & upgrades the viral depth-masked typography + beat-synced speed-ramp style.
"""
import os
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_W, OUT_H = 1920, 1080
FPS = 60
TOTAL_DUR = 14.42
TOTAL_FRAMES = int(round(TOTAL_DUR * FPS))

FONT_SERIF = "/System/Library/Fonts/Supplemental/Didot.ttc"
FONT_SCRIPT = "/System/Library/Fonts/Supplemental/SnellRoundhand.ttc"


def ease_out_cubic(t: float) -> float:
    t = np.clip(t, 0.0, 1.0)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class ClipReader:
    def __init__(self, path: str, crop_rect=None):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.crop_rect = crop_rect  # (x1, y1, x2, y2)
        self._cache_idx = -1
        self._cache_frame = None

    def get_at_sec(self, sec: float) -> np.ndarray:
        idx = int(np.clip(round(sec * self.fps), 0, max(0, self.frame_count - 1)))
        if idx != self._cache_idx:
            if idx != self._cache_idx + 1:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = self.cap.read()
            if not ok or frame is None:
                if self._cache_frame is not None:
                    return self._cache_frame
                return np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)
            if self.crop_rect is not None:
                x1, y1, x2, y2 = self.crop_rect
                frame = frame[y1:y2, x1:x2]
            self._cache_idx = idx
            self._cache_frame = frame
        return self._cache_frame

    def close(self):
        self.cap.release()


def zoom_pan(frame: np.ndarray, zoom: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    h, w = frame.shape[:2]
    if abs(zoom - 1.0) < 1e-4 and abs(dx) < 0.5 and abs(dy) < 0.5:
        if (w, h) == (OUT_W, OUT_H):
            return frame
        return cv2.resize(frame, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
    M = np.float32([
        [zoom, 0, (1 - zoom) * w / 2.0 + dx],
        [0, zoom, (1 - zoom) * h / 2.0 + dy],
    ])
    warped = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if (w, h) != (OUT_W, OUT_H):
        warped = cv2.resize(warped, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
    return warped


def cinematic_grade(bgr: np.ndarray, style: str = "moody", flash: float = 0.0) -> np.ndarray:
    img = bgr.astype(np.float32) / 255.0
    if style == "sunset":
        # Rich contrast, warm highlights, cool deep shadows
        img = np.power(np.clip(img, 1e-5, 1.0), 1.05)
        img = np.clip((img - 0.48) * 1.16 + 0.48, 0.0, 1.0)
        img[:, :, 0] = np.clip(img[:, :, 0] * 0.96 + 0.02 * (1.0 - img.mean(axis=2)), 0.0, 1.0)
        img[:, :, 2] = np.clip(img[:, :, 2] * 1.05, 0.0, 1.0)
    elif style == "tunnel":
        # Deep cyber-noir teal/amber contrast
        img = np.power(np.clip(img, 1e-5, 1.0), 1.20)
        img = np.clip((img - 0.48) * 1.32 + 0.42, 0.0, 1.0)
        lum = img.mean(axis=2, keepdims=True)
        shadow = np.clip(1.0 - lum * 1.9, 0.0, 1.0)
        img[:, :, 0] = np.clip(img[:, :, 0] + shadow[:, :, 0] * 0.09, 0.0, 1.0)
        img[:, :, 1] = np.clip(img[:, :, 1] + shadow[:, :, 0] * 0.03, 0.0, 1.0)
    else:  # moody mountain
        img = np.power(np.clip(img, 1e-5, 1.0), 1.06)
        img = np.clip((img - 0.50) * 1.18 + 0.48, 0.0, 1.0)
        hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 0.90, 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
        lum = img.mean(axis=2, keepdims=True)
        shadow = np.clip(1.0 - lum * 2.0, 0.0, 1.0)
        img[:, :, 0] = np.clip(img[:, :, 0] + shadow[:, :, 0] * 0.06, 0.0, 1.0)
        img[:, :, 1] = np.clip(img[:, :, 1] + shadow[:, :, 0] * 0.025, 0.0, 1.0)

    # Subtle highlight halation glow
    bright = np.clip((img - 0.72) / 0.28, 0.0, 1.0)
    if bright.max() > 0.02:
        glow = cv2.GaussianBlur(bright, (0, 0), sigmaX=18, sigmaY=18)
        img = np.clip(img + glow * 0.22, 0.0, 1.0)

    if flash > 0.0:
        img = np.clip(img + flash, 0.0, 1.0)

    return (img * 255).astype(np.uint8)


def build_vignette(w: int, h: int, strength: float = 0.38) -> np.ndarray:
    Y, X = np.ogrid[:h, :w]
    nx = (X - w / 2.0) / (w / 2.0)
    ny = (Y - h / 2.0) / (h / 2.0)
    vig = 1.0 - strength * np.clip(nx ** 2 + ny ** 2, 0.0, 1.45)
    return np.clip(vig, 0.25, 1.0).astype(np.float32)[..., None]


VIGNETTE = build_vignette(OUT_W, OUT_H, 0.36)


def grabcut_mask(bgr: np.ndarray, pr_fg, fg_seed, bg_seed, keep_largest=False, close_k=7) -> np.ndarray:
    h, w = bgr.shape[:2]
    sw, sh = 480, 270
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    for src, val in [(pr_fg, cv2.GC_PR_FGD), (fg_seed, cv2.GC_FGD), (bg_seed, cv2.GC_BGD)]:
        if src is not None:
            m = cv2.resize(src.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
            mask[m] = val

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    fg_s = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg_s = cv2.morphologyEx(fg_s, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
    fg_s = cv2.morphologyEx(fg_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    if keep_largest:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(fg_s)
        if num > 1:
            # Keep largest non-background component
            areas = stats[1:, cv2.CC_STAT_AREA]
            best = 1 + int(np.argmax(areas))
            fg_s = np.where(labels == best, 255, 0).astype(np.uint8)

    fg = cv2.resize(fg_s, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    fg = cv2.GaussianBlur(fg, (7, 7), 1.4)
    return fg


def inpaint_sky_text(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    # ROI scaled to current resolution (text sits in upper-left-center blue sky)
    y1, y2 = int(0.04 * h), int(0.27 * h)
    x1, x2 = int(0.15 * w), int(0.68 * w)
    roi = bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    txt = ((hsv[:, :, 2] > 175) & (hsv[:, :, 1] < 105)).astype(np.uint8) * 255
    txt = cv2.dilate(txt, np.ones((7, 7), np.uint8))
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1:y2, x1:x2] = txt
    return cv2.inpaint(bgr, mask, 7, cv2.INPAINT_TELEA)


def render_typography_layer(top_word: str, main_word: str, scale: float, alpha_main: float, alpha_top: float, x_shift: int = 0, y_shift: int = 75) -> np.ndarray:
    """Returns RGBA uint8 array (OUT_H, OUT_W, 4) with kinetic serif + script typography."""
    layer = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))

    if alpha_main > 0.01:
        f_main = ImageFont.truetype(FONT_SERIF, 325, index=2)
        tmp = Image.new("RGBA", (OUT_W, 560), (0, 0, 0, 0))
        d = ImageDraw.Draw(tmp)
        bbox = d.textbbox((0, 0), main_word, font=f_main)
        tw = bbox[2] - bbox[0]
        tx = (OUT_W - tw) // 2 - bbox[0] + x_shift
        ty = 65 - bbox[1]
        a_sh = int(125 * alpha_main)
        a_fg = int(245 * alpha_main)
        d.text((tx + 5, ty + 6), main_word, font=f_main, fill=(10, 0, 0, a_sh))
        d.text((tx, ty), main_word, font=f_main, fill=(220, 22, 18, a_fg))

        new_w = max(1, int(round(OUT_W * scale)))
        new_h = max(1, int(round(560 * 1.34 * scale)))
        stretched = tmp.resize((new_w, new_h), Image.Resampling.LANCZOS)
        px = (OUT_W - new_w) // 2
        py = (OUT_H - new_h) // 2 + y_shift
        layer.paste(stretched, (px, py), stretched)

    if alpha_top > 0.01:
        f_top = ImageFont.truetype(FONT_SCRIPT, 138, index=1)
        d2 = ImageDraw.Draw(layer)
        a_t = int(248 * alpha_top)
        for ox, oy in [(-2, -2), (2, 2), (0, 4)]:
            d2.text((195 + ox, 84 + oy), top_word, font=f_top, fill=(0, 0, 0, int(115 * alpha_top)))
        d2.text((195, 84), top_word, font=f_top, fill=(252, 252, 252, a_t))

    return np.array(layer)


def composite_behind_subject(graded_bgr: np.ndarray, txt_rgba: np.ndarray, fg_alpha: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(graded_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    t_rgb = txt_rgba[:, :, :3].astype(np.float32)
    t_a = (txt_rgba[:, :, 3:4].astype(np.float32) / 255.0)
    # Text sits over background, occluded by foreground mask
    eff_a = t_a * (1.0 - fg_alpha[..., None])
    out_rgb = t_rgb * eff_a + rgb * (1.0 - eff_a)
    return cv2.cvtColor(np.clip(out_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def main():
    os.makedirs("output", exist_ok=True)
    os.makedirs("work", exist_ok=True)

    # Open clips with clean 16:9 letterbox crops (strips all burned-in bars/captions!)
    c_helmet = ClipReader("clips/DhXmuMTKHPO.mp4", crop_rect=(0, 656, 1080, 1264))
    c_spiti = ClipReader("clips/Dg7eEU3TBZQ.mp4", crop_rect=(0, 650, 1080, 1258))
    c_tunnel = ClipReader("clips/DhIE37gTRlz.mp4", crop_rect=(0, 970, 1440, 1780))
    c_arms = ClipReader("clips/Dg43fJHzsGz.mp4", crop_rect=(0, 1210, 1440, 2020))
    c_river = ClipReader("clips/DhNd6u-zTcO.mp4", crop_rect=(0, 756, 1080, 1364))

    # Precompute smooth foreground masks on a sparse grid (every 4 frames -> fast & flicker-free!)
    print("Rendering 1080p60 montage frames...")
    raw_video = "work/montage_video_only.mp4"
    writer = cv2.VideoWriter(raw_video, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OUT_W, OUT_H))

    rng = np.random.default_rng(42)
    mask_cache = {}

    def get_helmet_mask(frame_bgr, key):
        if key not in mask_cache:
            gray = frame_bgr.mean(axis=2)
            yy, xx = np.mgrid[:OUT_H, :OUT_W]
            fg_s = (xx > 1130) & (gray < 125)
            pr_f = (xx > 1010) & (gray < 165)
            bg_s = (xx < 960) | ((gray > 195) & (yy < 820))
            mask_cache[key] = grabcut_mask(frame_bgr, pr_f, fg_s, bg_s, keep_largest=True, close_k=11)
        return mask_cache[key]

    def get_hands_mask(frame_bgr, key):
        if key not in mask_cache:
            gray = frame_bgr.mean(axis=2)
            yy, xx = np.mgrid[:OUT_H, :OUT_W]
            fg_s = (gray < 52) & (yy > 510)
            pr_f = (gray < 95) & (yy > 450)
            bg_s = (yy < 405) | ((gray > 135) & (yy < 915)) | ((xx > 675) & (xx < 1245) & (yy < 870))
            mask_cache[key] = grabcut_mask(frame_bgr, pr_f, fg_s, bg_s, keep_largest=False, close_k=15)
        return mask_cache[key]

    def get_arms_mask(frame_bgr, key):
        if key not in mask_cache:
            gray = frame_bgr.mean(axis=2)
            yy, xx = np.mgrid[:OUT_H, :OUT_W]
            # Keep rider jacket/helmet/arms strictly centered; keep mountain shadow on left as BG
            fg_s = (gray < 40) & (yy > 110) & (xx > 390) & (xx < 1600)
            pr_f = (gray < 65) & (yy > 100) & (xx > 380) & (xx < 1620)
            bg_s = (yy < 90) | (gray > 98) | (xx < 340) | (xx > 1680) | ((xx < 560) & (yy < 420) & (gray > 48))
            mask_cache[key] = grabcut_mask(frame_bgr, pr_f, fg_s, bg_s, keep_largest=True, close_k=9)
        return mask_cache[key]

    prev_frame = None
    for fi in range(TOTAL_FRAMES):
        t = fi / FPS

        # Determine active act, source time, zoom/shake, grade, and optional depth-masked text
        if t < 1.15:
            # Act 1: "Kya Umar" - Golden sunset helmet profile
            u = t / 1.15
            src_t = 0.05 + u * 0.95
            f = zoom_pan(c_helmet.get_at_sec(src_t), zoom=1.0 + 0.05 * ease_in_out(u))
            graded = cinematic_grade(f, "sunset")
            fg = get_helmet_mask(f, ("helmet", fi // 4))
            txt = render_typography_layer(
                "Kya", "Umar",
                scale=0.90 + 0.12 * ease_out_cubic(max(0.0, (t - 0.15) / 0.85)),
                alpha_main=ease_out_cubic(max(0.0, (t - 0.12) / 0.25)),
                alpha_top=ease_out_cubic(min(1.0, t / 0.22)),
                x_shift=-95, y_shift=95,
            )
            out = composite_behind_subject(graded, txt, fg)

        elif t < 2.00:
            # Act 2: Beat Hit 1 - Swooping into Atal Tunnel
            u = (t - 1.15) / 0.85
            src_t = 5.40 + (u ** 1.15) * 2.00
            shake = max(0.0, 1.0 - (t - 1.15) / 0.22)
            dx = shake * 14.0 * np.sin(fi * 2.1)
            dy = shake * 10.0 * np.cos(fi * 2.7)
            f = zoom_pan(c_tunnel.get_at_sec(src_t), zoom=1.06 + 0.10 * u, dx=dx, dy=dy)
            out = cinematic_grade(f, "tunnel", flash=0.18 * shake)

        elif t < 3.15:
            # Act 3: "Kya Shama" - Spiti hands off the handlebars
            u = (t - 2.00) / 1.15
            src_t = 5.95 + u * 0.90
            f = zoom_pan(c_spiti.get_at_sec(src_t), zoom=1.02 + 0.04 * ease_in_out(u))
            graded = cinematic_grade(f, "moody")
            fg = get_hands_mask(f, ("hands", fi // 4))
            txt = render_typography_layer(
                "Kya", "Shama",
                scale=0.90 + 0.12 * ease_out_cubic(max(0.0, (t - 2.15) / 0.85)),
                alpha_main=ease_out_cubic(max(0.0, (t - 2.12) / 0.25)),
                alpha_top=ease_out_cubic(min(1.0, (t - 2.00) / 0.20)),
                x_shift=0, y_shift=75,
            )
            out = composite_behind_subject(graded, txt, fg)

        elif t < 4.00:
            # Act 4: Beat Hit 2 - Turquoise river speed ramp
            u = (t - 3.15) / 0.85
            src_t = 8.20 + (u ** 0.85) * 2.90
            shake = max(0.0, 1.0 - (t - 3.15) / 0.22)
            dx = shake * 14.0 * np.sin(fi * 2.3)
            dy = shake * 10.0 * np.cos(fi * 2.9)
            f = zoom_pan(c_river.get_at_sec(src_t), zoom=1.04 + 0.08 * u, dx=dx, dy=dy)
            out = cinematic_grade(f, "moody", flash=0.16 * shake)

        elif t < 6.80:
            # Act 5: "Kya Zamana" - Hero arms-wide Spiti mountain slow-mo (cropped cleanly below sky text!)
            u = (t - 4.00) / 2.80
            src_t = 10.70 + u * 1.40
            f = zoom_pan(c_arms.get_at_sec(src_t), zoom=1.01 + 0.08 * ease_in_out(u))
            graded = cinematic_grade(f, "moody")
            fg = get_arms_mask(f, ("arms", fi // 4))
            txt = render_typography_layer(
                "Kya", "Zamana",
                scale=0.88 + 0.14 * ease_out_cubic(max(0.0, (t - 4.20) / 2.20)),
                alpha_main=ease_out_cubic(max(0.0, (t - 4.18) / 0.35)),
                alpha_top=ease_out_cubic(min(1.0, (t - 4.00) / 0.28)),
                x_shift=0, y_shift=45,
            )
            out = composite_behind_subject(graded, txt, fg)

        elif t < 8.25:
            # Act 6a: "Haaan..." Drop into glowing dark Atal Tunnel
            u = (t - 6.80) / 1.45
            src_t = 6.80 + (u ** 1.1) * 2.60
            # Peak drop impact right at 7.00s!
            drop_shake = max(0.0, 1.0 - abs(t - 7.00) / 0.25) if t >= 6.95 else 0.0
            dx = drop_shake * 18.0 * np.sin(fi * 2.5)
            dy = drop_shake * 14.0 * np.cos(fi * 3.1)
            f = zoom_pan(c_tunnel.get_at_sec(src_t), zoom=1.05 + 0.12 * u, dx=dx, dy=dy)
            out = cinematic_grade(f, "tunnel", flash=0.22 * drop_shake)

        elif t < 9.95:
            # Act 6b: High-speed highway blast
            u = (t - 8.25) / 1.70
            src_t = 7.60 + u * 4.20
            hit = max(0.0, 1.0 - (t - 8.25) / 0.18)
            f = zoom_pan(c_helmet.get_at_sec(src_t), zoom=1.03 + 0.09 * u)
            out = cinematic_grade(f, "moody", flash=0.14 * hit)

        elif t < 11.80:
            # Act 6c: Speed-ramped turquoise river cliffside carve
            u = (t - 9.95) / 1.85
            # Fast start, easing into the 11.80s climax
            ramp = ease_out_cubic(u)
            src_t = 18.50 + ramp * 6.00
            hit = max(0.0, 1.0 - (t - 9.95) / 0.18)
            f = zoom_pan(c_river.get_at_sec(src_t), zoom=1.02 + 0.06 * u)
            out = cinematic_grade(f, "moody", flash=0.12 * hit)

        elif t < 13.20:
            # Act 7a: "Ek Haseena Thi..." - Golden autumn valley wide rush
            u = (t - 11.80) / 1.40
            src_t = 13.20 + u * 3.10
            hit = max(0.0, 1.0 - (t - 11.80) / 0.20)
            f = zoom_pan(c_spiti.get_at_sec(src_t), zoom=1.02 + 0.07 * ease_in_out(u))
            out = cinematic_grade(f, "sunset", flash=0.15 * hit)

        else:
            # Act 7b: Final sunset helmet hero close-up + smooth fade to black
            u = (t - 13.20) / (TOTAL_DUR - 13.20)
            src_t = 0.25 + u * 0.70
            f = zoom_pan(c_helmet.get_at_sec(src_t), zoom=1.05 + 0.06 * ease_in_out(u))
            out = cinematic_grade(f, "sunset")
            if t > 13.90:
                fade = max(0.0, 1.0 - (t - 13.90) / (TOTAL_DUR - 13.90))
                out = (out.astype(np.float32) * fade).astype(np.uint8)

        # Subtle motion blend on high-speed Acts 2, 4, 6a-c (skip right at cut frames)
        cut_times = [1.15, 2.00, 3.15, 4.00, 6.80, 8.25, 9.95, 11.80, 13.20]
        is_cut = any(0.0 <= (t - ct) < (2.0 / FPS) for ct in cut_times)
        if prev_frame is not None and not is_cut and (1.15 <= t < 2.00 or 3.15 <= t < 4.00 or 6.80 <= t < 11.80):
            out = cv2.addWeighted(out, 0.85, prev_frame, 0.15, 0)
        prev_frame = out.copy()

        # Apply vignette + subtle 35mm film grain
        out_f = out.astype(np.float32) * VIGNETTE
        grain = rng.normal(0.0, 2.8, (OUT_H // 2, OUT_W // 2, 1)).astype(np.float32)
        grain = cv2.resize(grain, (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST)[..., None]
        out_final = np.clip(out_f + grain, 0, 255).astype(np.uint8)
        writer.write(out_final)

        if fi % 120 == 0:
            print(f"  frame {fi}/{TOTAL_FRAMES} ({t:.2f}s)")

    writer.release()
    for c in [c_helmet, c_spiti, c_tunnel, c_arms, c_river]:
        c.close()

    # Master audio from inspo & mux with H.264 high-quality encode
    out_path = "output/raosahab_ammy_montage.mp4"
    print("Encoding final 1080p60 H.264 + mastered audio...")
    cmd = [
        "ffmpeg", "-y",
        "-i", raw_video,
        "-i", "work/inspo_audio.wav",
        "-filter_complex",
        "[1:a]highpass=f=30,equalizer=f=65:width_type=h:width=60:g=3.2,"
        "equalizer=f=3200:width_type=h:width=1800:g=1.4,"
        "acompressor=threshold=-16dB:ratio=2.4:attack=15:release=150,"
        "afade=t=out:st=13.85:d=0.55[aout]",
        "-map", "0:v:0",
        "-map", "[aout]",
        "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        "-shortest",
        out_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"Done! Rendered {out_path}")


if __name__ == "__main__":
    main()
