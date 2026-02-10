import argparse
from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO



def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def clamp_box_xyxy(x1, y1, x2, y2, W, H):
    x1 = clamp(float(x1), 0, W - 1)
    y1 = clamp(float(y1), 0, H - 1)
    x2 = clamp(float(x2), 0, W - 1)
    y2 = clamp(float(y2), 0, H - 1)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def box_center_xy(box):
    x1, y1, x2, y2 = box
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def box_wh(box):
    x1, y1, x2, y2 = box
    return (max(0.0, x2 - x1), max(0.0, y2 - y1))


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def inside_roi_xy(cx, cy, W, H, top_crop, bottom_crop, side_crop):
    x_min = side_crop * W
    x_max = (1.0 - side_crop) * W
    y_min = top_crop * H
    y_max = (1.0 - bottom_crop) * H
    return (x_min <= cx <= x_max) and (y_min <= cy <= y_max)


def expand_box_xyxy(box, pad_frac, W, H):
    x1, y1, x2, y2 = box
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    x1 = clamp(x1 - pad_frac * w, 0, W - 1)
    y1 = clamp(y1 - pad_frac * h, 0, H - 1)
    x2 = clamp(x2 + pad_frac * w, 0, W - 1)
    y2 = clamp(y2 + pad_frac * h, 0, H - 1)
    return [x1, y1, x2, y2]


def inter_area_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    return iw * ih


def dist_point_to_box(p, box):
    x, y = p
    x1, y1, x2, y2 = box
    dx = 0.0
    if x < x1:
        dx = x1 - x
    elif x > x2:
        dx = x - x2
    dy = 0.0
    if y < y1:
        dy = y1 - y
    elif y > y2:
        dy = y - y2
    return float(np.hypot(dx, dy))



def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-6
    return inter / union


def nms_xyxy(dets, iou_thresh=0.5):
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: d["conf"], reverse=True)
    keep = []
    for d in dets:
        ok = True
        for k in keep:
            if iou_xyxy(d["xyxy"], k["xyxy"]) >= iou_thresh:
                ok = False
                break
        if ok:
            keep.append(d)
    return keep



def detect_ball_tiled(model: YOLO, frame_bgr, conf=0.55, tile_size=448, overlap=0.35, scale=2.0):
    H, W = frame_bgr.shape[:2]
    base = frame_bgr
    Hb, Wb = base.shape[:2]

    step = int(tile_size * (1.0 - overlap))
    step = max(64, step)

    dets = []
    s = float(scale)

    for y0 in range(0, Hb, step):
        for x0 in range(0, Wb, step):
            x1 = x0
            y1 = y0
            x2 = min(x0 + tile_size, Wb)
            y2 = min(y0 + tile_size, Hb)

            if (x2 - x1) < 80 or (y2 - y1) < 80:
                continue

            tile = base[y1:y2, x1:x2]

            if s != 1.0:
                tile_in = cv2.resize(
                    tile,
                    (max(2, int(tile.shape[1] * s)), max(2, int(tile.shape[0] * s))),
                    interpolation=cv2.INTER_LINEAR,
                )
            else:
                tile_in = tile

            results = model(tile_in, verbose=False, conf=float(conf))
            if not results:
                continue

            r0 = results[0]
            if r0.boxes is None or len(r0.boxes) == 0:
                continue

            xyxy = r0.boxes.xyxy.cpu().numpy()
            confs = r0.boxes.conf.cpu().numpy()

            for (bx1, by1, bx2, by2), c in zip(xyxy, confs):
                c = float(c)
                if c < float(conf):
                    continue

                if s != 1.0:
                    bx1, by1, bx2, by2 = bx1 / s, by1 / s, bx2 / s, by2 / s

                bx1 += x1
                bx2 += x1
                by1 += y1
                by2 += y1

                box = clamp_box_xyxy(bx1, by1, bx2, by2, W, H)
                dets.append({"xyxy": box, "conf": c})

    return dets


def filter_ball_dets(dets, W, H, min_area_frac=0.00001, max_area_frac=0.003, max_aspect=1.8):
    out = []
    frame_area = float(W * H)
    for d in dets:
        w, h = box_wh(d["xyxy"])
        if w <= 1 or h <= 1:
            continue
        a_frac = (w * h) / frame_area
        if a_frac < float(min_area_frac) or a_frac > float(max_area_frac):
            continue
        aspect = max(w / (h + 1e-6), h / (w + 1e-6))
        if aspect > float(max_aspect):
            continue
        out.append(d)
    return out


@dataclass
class BallTrack:
    xy: tuple | None = None
    prev_xy: tuple | None = None
    speed: float | None = None
    prev_speed: float | None = None
    box: list | None = None
    conf: float = 0.0
    missed: int = 0
    still_frames: int = 0


def pick_ball_by_tracking(track: BallTrack, dets, max_jump_px=160):
    if not dets:
        return None
    if track.xy is None:
        return dets[0]

    best = None
    best_score = None
    for d in dets:
        cxy = box_center_xy(d["xyxy"])
        dxy = dist(cxy, track.xy)
        if dxy > float(max_jump_px):
            continue
        score = float(d["conf"]) - 0.0025 * dxy
        if best_score is None or score > best_score:
            best_score = score
            best = d
    return best


def update_ball_track(track: BallTrack, chosen, still_px=2.0, still_frames_thresh=12, smooth=0.6):
    if chosen is None:
        track.missed += 1
        return

    cxy = box_center_xy(chosen["xyxy"])

    if track.xy is not None:
        mv = dist(cxy, track.xy)
        if mv <= float(still_px):
            track.still_frames += 1
        else:
            track.still_frames = 0
    else:
        track.still_frames = 0

    if track.still_frames >= int(still_frames_thresh):
        track.missed += 1
        return

    track.prev_xy = track.xy
    track.prev_speed = track.speed

    if track.xy is None:
        new_xy = cxy
    else:
        new_xy = (
            smooth * track.xy[0] + (1.0 - smooth) * cxy[0],
            smooth * track.xy[1] + (1.0 - smooth) * cxy[1],
        )

    track.xy = new_xy
    track.box = chosen["xyxy"]
    track.conf = float(chosen["conf"])
    track.missed = 0

    if track.prev_xy is not None:
        track.speed = dist(track.xy, track.prev_xy)
    else:
        track.speed = None



COCO_SKELETON = [
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 6),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (0, 1), (0, 2),
    (1, 3), (2, 4),
]


def draw_pose(img, kpts_xy, kpts_conf, kpt_thr=0.2):
    for a, b in COCO_SKELETON:
        if kpts_conf[a] >= kpt_thr and kpts_conf[b] >= kpt_thr:
            xa, ya = kpts_xy[a]
            xb, yb = kpts_xy[b]
            cv2.line(img, (int(xa), int(ya)), (int(xb), int(yb)), (0, 255, 255), 2)

    for i in range(len(kpts_conf)):
        if kpts_conf[i] >= kpt_thr:
            x, y = kpts_xy[i]
            cv2.circle(img, (int(x), int(y)), 3, (0, 0, 255), -1)


def best_hand_distance_to_ball(kxy, kcf, ball_xy, kpt_min=0.10):
    candidates = [
        (9, "LW"), (10, "RW"),
        (7, "LE"), (8, "RE"),
        (5, "LS"), (6, "RS"),
    ]
    best = None
    best_lbl = ""
    for idx, lbl in candidates:
        if float(kcf[idx]) >= float(kpt_min):
            d = dist((float(kxy[idx, 0]), float(kxy[idx, 1])), ball_xy)
            if best is None or d < best:
                best = d
                best_lbl = lbl
    return best, best_lbl



def kpt_ok(kcf, idx, thr):
    return float(kcf[idx]) >= float(thr)

#check if hands are above hands

def hands_above_head(kxy, kcf, kpt_thr=0.20, head_ref="eyes", margin_px=0):
    """
    True se ALMENO UNO tra i polsi (9,10) è sopra la testa (naso o occhi).
    In immagini: y più piccolo => più in alto.
    """
    head_y = None

   
    if head_ref == "eyes":
        ys = []
        if kpt_ok(kcf, 1, kpt_thr):
            ys.append(float(kxy[1, 1]))  
        if kpt_ok(kcf, 2, kpt_thr):
            ys.append(float(kxy[2, 1]))  
        if len(ys) > 0:
            head_y = min(ys)

    if head_y is None:
        ys = []
        if kpt_ok(kcf, 3, kpt_thr):
            ys.append(float(kxy[3, 1]))  
        if kpt_ok(kcf, 4, kpt_thr):
            ys.append(float(kxy[4, 1]))  
        if len(ys) > 0:
            head_y = min(ys)

    if head_y is None:
        if not kpt_ok(kcf, 0, kpt_thr):  
            return False, None
        head_y = float(kxy[0, 1])

    thr_y = head_y - float(margin_px)

    ok_lw = False
    ok_rw = False

    if kpt_ok(kcf, 9, kpt_thr):
        lw_y = float(kxy[9, 1])
        ok_lw = (lw_y < thr_y)

    if kpt_ok(kcf, 10, kpt_thr):
        rw_y = float(kxy[10, 1])
        ok_rw = (rw_y < thr_y)

    ok = ok_lw or ok_rw
    return ok, head_y


#check if ball is above hands

def ball_above_hands(ball_xy, kxy, kcf, kpt_thr=0.20, margin_px=0):
    """
    True se la palla è sopra (y più piccolo) della mano più alta (polsi).
    """
    if ball_xy is None:
        return False, None
    if not (kpt_ok(kcf, 9, kpt_thr) and kpt_ok(kcf, 10, kpt_thr)):
        return False, None

    by = float(ball_xy[1])
    lw_y = float(kxy[9, 1])
    rw_y = float(kxy[10, 1])
    hands_y = min(lw_y, rw_y)  # mano più alta
    ok = by < hands_y - float(margin_px)
    return ok, hands_y



HUD_GREEN = (120, 255, 120)  
HUD_SHADOW = (0, 0, 0)


def put_text_readable(img, text, org, scale=0.7, thickness=2):
    x, y = org
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, HUD_SHADOW, thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, HUD_GREEN, thickness, cv2.LINE_AA)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="output.mp4")

 
    ap.add_argument("--ball_model", default="best.pt")
    ap.add_argument("--conf_ball", type=float, default=0.3)
    ap.add_argument("--tile", type=int, default=448)
    ap.add_argument("--overlap", type=float, default=0.40)
    ap.add_argument("--scale", type=float, default=2.5)
    ap.add_argument("--min_area", type=float, default=0.000008)
    ap.add_argument("--max_area", type=float, default=0.0025)
    ap.add_argument("--max_aspect", type=float, default=1.8)
    ap.add_argument("--nms_iou", type=float, default=0.5)
    ap.add_argument("--ball_max_jump", type=float, default=220)
    ap.add_argument("--ball_missed_max", type=int, default=25)
    ap.add_argument("--ball_still_px", type=float, default=2.0)
    ap.add_argument("--ball_still_frames", type=int, default=12)
    ap.add_argument("--ball_smooth", type=float, default=0.6)

    
    ap.add_argument("--ball_flight_speed", type=float, default=5.0, help="px/frame: sopra => palla in volo")
    ap.add_argument("--ball_speed_decay", type=float, default=0.78, help="se speed scende sotto prev*decay => possibile catch")
    ap.add_argument("--post_release_lock", type=int, default=15, help="frame di lock dopo release (anti reacquire background)")

    
    ap.add_argument("--pose_model", default="yolov8s-pose.pt")
    ap.add_argument("--conf_person", type=float, default=0.25)
    ap.add_argument("--iou_person", type=float, default=0.6)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--tracker", default="bytetrack.yaml")

   
    ap.add_argument("--persist", action="store_true", default=True)
    ap.add_argument("--no-persist", dest="persist", action="store_false")

    
    ap.add_argument("--use_roi_players", action="store_true", default=True)
    ap.add_argument("--no-use_roi_players", dest="use_roi_players", action="store_false")

    ap.add_argument("--top_crop", type=float, default=0.20)
    ap.add_argument("--bottom_crop", type=float, default=0.22)
    ap.add_argument("--side_crop", type=float, default=0.10)

    
    ap.add_argument("--handler_pad", type=float, default=0.08)
    ap.add_argument("--min_ball_inter_area", type=float, default=1.0)
    ap.add_argument("--fallback_max_dist", type=float, default=230.0)

    
    ap.add_argument("--hold_dist", type=float, default=85.0)
    ap.add_argument("--hold_frames", type=int, default=6)
    ap.add_argument("--release_frames", type=int, default=4)

    
    ap.add_argument("--fast_hold_dist", type=float, default=65.0)
    ap.add_argument("--fast_hold_frames", type=int, default=2)

   
    ap.add_argument("--owner_missing_max", type=int, default=8)

    
    ap.add_argument("--switch_frames", type=int, default=2)
    ap.add_argument("--switch_margin", type=float, default=20.0)

   
    ap.add_argument("--kpt_min_for_hand", type=float, default=0.10)
    ap.add_argument("--kpt_thr", type=float, default=0.20)

    
    ap.add_argument("--draw_all_players", action="store_true", default=True)
    ap.add_argument("--no-draw_all_players", dest="draw_all_players", action="store_false")

    ap.add_argument("--draw_all_skeletons", action="store_true", default=False)

    ap.add_argument("--draw_owner_pose", action="store_true", default=True)
    ap.add_argument("--no-draw_owner_pose", dest="draw_owner_pose", action="store_false")

    
    ap.add_argument("--shot_kpt_thr", type=float, default=0.20)
    ap.add_argument("--shot_hand_margin", type=float, default=12.0)
    ap.add_argument("--shot_ball_margin", type=float, default=6.0)
    ap.add_argument("--flash_frames", type=int, default=8)
    ap.add_argument("--flash_alpha", type=float, default=0.35)

    
    ap.add_argument("--shot_up_frames", type=int, default=2,
                    help="frame consecutivi in cui by deve diminuire dopo release")
    ap.add_argument("--shot_up_eps", type=float, default=0.5,
                    help="delta minimo (px) per considerare by in salita (diminuzione)")

    args = ap.parse_args()

    ball_model = YOLO(args.ball_model)
    pose_model = YOLO(args.pose_model)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    ball = BallTrack()

    owner_state = "FREE"
    current_owner_id = None
    current_owner_box = None
    current_owner_kxy = None
    current_owner_kcf = None

    hold_cnt = 0
    fast_cnt = 0
    rel_cnt = 0
    owner_missing = 0
    switch_cnt = 0
    free_lock = 0

    last_reason = ""
    last_cand_id = None
    last_cand_d = np.nan
    last_cand_src = ""

    
    last_owner_pose_kxy = None
    last_owner_pose_kcf = None
    last_owner_pose_id = None
    shot_locked_until_new_owner = False
    flash_left = 0
    last_shot_frame = None

    
    release_active = False
    shot_up_cnt = 0
    prev_by_for_up = None  

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        annotated = frame.copy()

        if free_lock > 0:
            free_lock -= 1

        if flash_left > 0:
            flash_left -= 1

        if args.use_roi_players:
            rx1 = int(args.side_crop * W)
            rx2 = int((1.0 - args.side_crop) * W)
            ry1 = int(args.top_crop * H)
            ry2 = int((1.0 - args.bottom_crop) * H)
            cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (255, 255, 0), 2)

        #ball detection

        dets = detect_ball_tiled(
            ball_model, frame,
            conf=args.conf_ball,
            tile_size=args.tile,
            overlap=args.overlap,
            scale=args.scale,
        )
        dets = filter_ball_dets(dets, W, H, args.min_area, args.max_area, args.max_aspect)
        dets = nms_xyxy(dets, iou_thresh=args.nms_iou)
        dets.sort(key=lambda d: d["conf"], reverse=True)

        chosen = pick_ball_by_tracking(ball, dets, max_jump_px=args.ball_max_jump)
        update_ball_track(
            ball, chosen,
            still_px=args.ball_still_px,
            still_frames_thresh=int(args.ball_still_frames),
            smooth=args.ball_smooth
        )

        if ball.missed > int(args.ball_missed_max):
            ball.xy = None
            ball.prev_xy = None
            ball.speed = None
            ball.prev_speed = None
            ball.box = None
            ball.conf = 0.0
            ball.missed = 0
            ball.still_frames = 0

        if ball.xy is not None and ball.box is not None:
            bx1, by1, bx2, by2 = map(int, ball.box)
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 200, 255), 2)

        
        in_flight = False
        speed = ball.speed
        if speed is not None and speed > float(args.ball_flight_speed):
            in_flight = True

        speed_drop = False
        if ball.prev_speed is not None and speed is not None:
            if speed < float(ball.prev_speed) * float(args.ball_speed_decay):
                speed_drop = True

        allow_acquire = (not in_flight) or speed_drop

        #players detection + pose estimation + tracking
        
        players = []
        results = pose_model.track(
            source=frame,
            conf=float(args.conf_person),
            iou=float(args.iou_person),
            imgsz=int(args.imgsz),
            tracker=args.tracker,
            persist=bool(args.persist),
            verbose=False,
        )

        if results:
            r = results[0]
            if r.boxes is not None and len(r.boxes) > 0 and r.keypoints is not None:
                boxes = r.boxes.xyxy.cpu().numpy().astype(float)
                confs = r.boxes.conf.cpu().numpy().astype(float)
                if getattr(r.boxes, "id", None) is not None:
                    ids = r.boxes.id.cpu().numpy().astype(int)
                else:
                    ids = np.arange(len(boxes), dtype=int)
                kxy = r.keypoints.xy.cpu().numpy().astype(float)
                kcf = r.keypoints.conf.cpu().numpy().astype(float)

                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes[i]
                    box = clamp_box_xyxy(x1, y1, x2, y2, W, H)
                    cx, cy = box_center_xy(box)
                    if args.use_roi_players and not inside_roi_xy(cx, cy, W, H, args.top_crop, args.bottom_crop, args.side_crop):
                        continue
                    players.append({
                        "id": int(ids[i]),
                        "box": box,
                        "conf": float(confs[i]),
                        "kxy": kxy[i],
                        "kcf": kcf[i],
                    })

        players_by_id = {p["id"]: p for p in players}

        if args.draw_all_players:
            for p in players:
                x1, y1, x2, y2 = map(int, p["box"])
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                if args.draw_all_skeletons:
                    draw_pose(annotated, p["kxy"], p["kcf"], kpt_thr=float(args.kpt_thr))

        
        if owner_state == "HOLD" and current_owner_id is not None:
            if current_owner_id in players_by_id:
                p = players_by_id[current_owner_id]
                current_owner_box = p["box"]
                current_owner_kxy = p["kxy"]
                current_owner_kcf = p["kcf"]
                owner_missing = 0
            else:
                owner_missing += 1
                if owner_missing >= int(args.owner_missing_max):
                    owner_state = "FREE"
                    current_owner_id = None
                    current_owner_box = None
                    current_owner_kxy = None
                    current_owner_kcf = None
                    hold_cnt = fast_cnt = rel_cnt = switch_cnt = 0
                    last_reason = "owner_missing_release"
                    free_lock = int(args.post_release_lock)

        #candidate selection
        cand = None
        cand_hand_d = None
        cand_hand_src = ""
        last_cand_id = None

        if ball.xy is not None and ball.box is not None and players:
            b_box = ball.box

            inters = []
            for p in players:
                p_box_exp = expand_box_xyxy(p["box"], args.handler_pad, W, H)
                ia = inter_area_xyxy(b_box, p_box_exp)
                if ia >= float(args.min_ball_inter_area):
                    inters.append((ia, p))
            inters.sort(key=lambda t: t[0], reverse=True)

            if inters:
                pool = [p for _, p in inters[:6]]
            else:
                best = None
                best_d = None
                for p in players:
                    d = dist_point_to_box(ball.xy, p["box"])
                    if best_d is None or d < best_d:
                        best_d = d
                        best = p
                if best is not None and best_d is not None and best_d <= float(args.fallback_max_dist):
                    pool = [best]
                else:
                    pool = []

            if pool:
                best_p = None
                best_d = None
                best_src = ""
                for p in pool:
                    d, src = best_hand_distance_to_ball(
                        p["kxy"], p["kcf"], ball.xy, kpt_min=float(args.kpt_min_for_hand)
                    )
                    if d is None:
                        continue
                    if best_d is None or d < best_d:
                        best_d = d
                        best_p = p
                        best_src = src
                if best_p is not None:
                    cand = best_p
                    cand_hand_d = float(best_d)
                    cand_hand_src = best_src
                    last_cand_id = best_p["id"]

        last_cand_d = cand_hand_d if cand_hand_d is not None else np.nan
        last_cand_src = cand_hand_src

        
        good = (cand is not None and cand_hand_d is not None)

        prev_owner_state = owner_state  

        if owner_state == "FREE":
            if free_lock == 0 and allow_acquire and good and cand_hand_d <= float(args.hold_dist):
                hold_cnt += 1
            else:
                hold_cnt = 0

            if free_lock == 0 and allow_acquire and good and cand_hand_d <= float(args.fast_hold_dist):
                fast_cnt += 1
            else:
                fast_cnt = 0

            if (hold_cnt >= int(args.hold_frames)) or (fast_cnt >= int(args.fast_hold_frames)):
                owner_state = "HOLD"
                current_owner_id = cand["id"]
                current_owner_box = cand["box"]
                current_owner_kxy = cand["kxy"]
                current_owner_kcf = cand["kcf"]
                rel_cnt = 0
                switch_cnt = 0
                last_reason = "acquired_hold" if hold_cnt >= int(args.hold_frames) else "acquired_fast"

        else:
            same_owner_close = (good and current_owner_id == cand["id"] and cand_hand_d <= float(args.hold_dist))
            if same_owner_close:
                rel_cnt = 0
            else:
                rel_cnt += 1

            if rel_cnt >= int(args.release_frames):
                owner_state = "FREE"
                current_owner_id = None
                current_owner_box = None
                current_owner_kxy = None
                current_owner_kcf = None
                hold_cnt = fast_cnt = rel_cnt = switch_cnt = 0
                last_reason = "released_ball_free"
                free_lock = int(args.post_release_lock)

            if owner_state == "HOLD" and (not in_flight) and good and current_owner_id is not None and cand["id"] != current_owner_id:
                owner_d = None
                if current_owner_kxy is not None and current_owner_kcf is not None and ball.xy is not None:
                    od, _ = best_hand_distance_to_ball(
                        current_owner_kxy, current_owner_kcf, ball.xy, kpt_min=float(args.kpt_min_for_hand)
                    )
                    owner_d = od

                if owner_d is not None and cand_hand_d + float(args.switch_margin) < float(owner_d):
                    switch_cnt += 1
                    if switch_cnt >= int(args.switch_frames):
                        current_owner_id = cand["id"]
                        current_owner_box = cand["box"]
                        current_owner_kxy = cand["kxy"]
                        current_owner_kcf = cand["kcf"]
                        switch_cnt = 0
                        last_reason = "switched_owner_better_hand"
                else:
                    switch_cnt = 0

        
        # SHOT DETECTION
        

        # each frame saves last pose of last owner
        if owner_state == "HOLD" and current_owner_kxy is not None and current_owner_kcf is not None and current_owner_id is not None:
            last_owner_pose_kxy = current_owner_kxy.copy()
            last_owner_pose_kcf = current_owner_kcf.copy()
            last_owner_pose_id = int(current_owner_id)

        
        if prev_owner_state != "HOLD" and owner_state == "HOLD":
            shot_locked_until_new_owner = False
            release_active = False
            shot_up_cnt = 0
            prev_by_for_up = None

        
        if prev_owner_state == "HOLD" and owner_state == "FREE":
            release_active = True
            shot_up_cnt = 0
            prev_by_for_up = float(ball.xy[1]) if (ball.xy is not None) else None

        
        if release_active:
            
            if (ball.xy is None) or (not in_flight):
                release_active = False
                shot_up_cnt = 0
                prev_by_for_up = None
            else:
                cur_by = float(ball.xy[1])
                if prev_by_for_up is not None:
                    if cur_by < prev_by_for_up - float(args.shot_up_eps):
                        shot_up_cnt += 1
                    if cur_by > prev_by_for_up - float(args.shot_up_eps):
                        shot_up_cnt = 0
                prev_by_for_up = cur_by

        
        shot_flag = 0
        if (
            (not shot_locked_until_new_owner)
            and (owner_state == "FREE")
            and in_flight
            and (shot_up_cnt >= int(args.shot_up_frames))
            and (last_owner_pose_kxy is not None)
            and (last_owner_pose_kcf is not None)
            and (ball.xy is not None)
        ):
            ok_hands, _ = hands_above_head(
                last_owner_pose_kxy,
                last_owner_pose_kcf,
                kpt_thr=float(args.shot_kpt_thr),
                head_ref="eyes",
                margin_px=float(args.shot_hand_margin),
            )
            if ok_hands:
                ok_ball, _ = ball_above_hands(
                    ball.xy,
                    last_owner_pose_kxy,
                    last_owner_pose_kcf,
                    kpt_thr=float(args.shot_kpt_thr),
                    margin_px=float(args.shot_ball_margin),
                )
                if ok_ball:
                    shot_flag = 1
                    last_shot_frame = frame_idx
                    flash_left = int(args.flash_frames)
                    shot_locked_until_new_owner = True
                    last_reason = "shot_detected"
                    release_active = False
                    shot_up_cnt = 0
                    prev_by_for_up = None

        
        if owner_state == "HOLD" and current_owner_id is not None and current_owner_box is not None:
            x1, y1, x2, y2 = map(int, current_owner_box)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.putText(
                annotated,
                f"OWNER {current_owner_id} {last_reason}",
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 255), 2, cv2.LINE_AA
            )
            if args.draw_owner_pose and current_owner_kxy is not None and current_owner_kcf is not None:
                draw_pose(annotated, current_owner_kxy, current_owner_kcf, kpt_thr=float(args.kpt_thr))

        put_text_readable(
            annotated,
            f"speed={speed if speed is not None else 'nan'}  in_flight={int(in_flight)}  allow_acq={int(allow_acquire)}  "
            f"lock={free_lock}  shot_lock={int(shot_locked_until_new_owner)}  "
            f"last_pose_id={last_owner_pose_id if last_owner_pose_id is not None else 'nan'}  "
            f"up_cnt={shot_up_cnt}/{int(args.shot_up_frames)}",
            (10, 28),
            scale=0.75,
            thickness=2,
        )
        if last_shot_frame is not None and (frame_idx - last_shot_frame) < 60:
            put_text_readable(
                annotated,
                f"SHOT @ frame {last_shot_frame}",
                (10, 56),
                scale=0.85,
                thickness=2,
            )

        
        if flash_left > 0:
            overlay = annotated.copy()
            overlay[:] = (0, 255, 0)
            alpha = float(args.flash_alpha)
            annotated = cv2.addWeighted(overlay, alpha, annotated, 1.0 - alpha, 0)

        out.write(annotated)

        if frame_idx % 60 == 0:
            print(
                f"Frame {frame_idx} | state={owner_state} owner={current_owner_id} "
                f"in_flight={in_flight} speed={speed} shot_lock={shot_locked_until_new_owner} "
                f"release_active={release_active} up_cnt={shot_up_cnt} "
                f"cand={last_cand_id} cand_d={last_cand_d} cand_src={last_cand_src} shot={shot_flag}"
            )

    cap.release()
    out.release()
    print(f"Saved as: {args.output}")


if __name__ == "__main__":
    main()

