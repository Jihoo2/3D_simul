"""영상 위에 한글 쓰기. OpenCV 글꼴은 한글을 못 그려서 PIL로 글자 그림을 만들어(캐시) 붙인다. 한글 글꼴이 없으면 영어로 쓴다."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = ("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
         "/mnt/c/Windows/Fonts/malgunbd.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc", "C:/Windows/Fonts/malgunbd.ttf")


@lru_cache(maxsize=None)
def font(size):
    path = next((f for f in FONTS if Path(f).exists()), None)
    return ImageFont.truetype(path, size) if path else None


@lru_cache(maxsize=512)
def text_image(text, size, color, outline):
    """(글자 그림 BGR, 불투명도 0~1)"""
    box = font(size).getbbox(text, stroke_width=outline)
    img = Image.new("RGBA", (box[2] - box[0] + 2, box[3] - box[1] + 2), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((1 - box[0], 1 - box[1]), text, font=font(size), fill=(*color[::-1], 255), stroke_width=outline, stroke_fill=(0, 0, 0, 255))
    a = np.asarray(img)
    return a[..., 2::-1].astype(np.float32), a[..., 3:].astype(np.float32) / 255


def put(frame, korean, english, org, size, color, outline=2):
    """org = 글자의 왼쪽 아래. 화면 밖으로 나가는 부분은 자른다."""
    if font(size) is None:
        scale = size / 30
        if outline:
            cv2.putText(frame, english, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
        cv2.putText(frame, english, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
        return
    img, alpha = text_image(korean, size, tuple(color), outline)
    h, w = img.shape[:2]
    x, y = max(0, min(int(org[0]), frame.shape[1] - w)), max(0, int(org[1]) - h)
    part = frame[y:y + h, x:x + w]
    img, alpha = img[:part.shape[0], :part.shape[1]], alpha[:part.shape[0], :part.shape[1]]
    part[:] = (part * (1 - alpha) + img * alpha).astype(np.uint8)
