#!/usr/bin/env python3
from pathlib import Path
import re
import os
import json
import time
import argparse
from dataclasses import dataclass
import numpy as np
import cv2

import insightface
from insightface.app import FaceAnalysis


# ---------- small helpers ----------
def file_stat(path: str):
    st = os.stat(path)
    return {"size_bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def now_utc_iso():
    # simple ISO-ish string without extra deps
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------- minimal Face wrapper for target ----------
@dataclass
class ManualTargetFace:
    kps: np.ndarray  # shape (5,2), float32

# ---------- main UI tool ----------
KPS_LABELS = [
    "1: Left eye",
    "2: Right eye",
    "3: Nose",
    "4: Left mouth",
    "5: Right mouth",
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, help="Target image (PNG/JPG) to be swapped")
    parser.add_argument("--source", required=True, help="Source face image (PNG/JPG) used as identity")
    args = parser.parse_args()
    
    # Init face detector for source embedding
    face_detector = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
        root="./license_plate_anon/models/insightface/",
    )
    face_detector.prepare(ctx_id=0, det_size=(640, 640))

    # Load swapper (uses InsightFace model_zoo)
    swapper = insightface.model_zoo.get_model("./license_plate_anon/models/inswapper_128.onnx")
    
    def load_job(target_path: str, source_path: str):
      # --- output naming (your current logic) ---
      tpath = Path(target_path)
      
      allowed_parent_dirs = {"rgb_anon", "rgb_anon_manual"}
      if tpath.parent.name not in allowed_parent_dirs:
          raise ValueError(
              f"Target must be inside one of {sorted(allowed_parent_dirs)}. "
              f"Got parent dir '{tpath.parent.name}' for target={target_path}"
          )
      
      rgb_anon_dir = tpath.parent                 # .../rgb_records/rgb_anon
      rgb_records_dir = rgb_anon_dir.parent       # .../rgb_records
      if rgb_records_dir.name != "rgb_records":
          raise ValueError(
              f"Target must be under .../rgb_records/{tpath.parent.name}/. "
              f"Got rgb_records_dir={rgb_records_dir}"
          )
  
      manual_png_dir = rgb_records_dir / "rgb_anon_manual"
      manual_png_dir.mkdir(parents=True, exist_ok=True)
      out_png = str(manual_png_dir / tpath.name)
  
      out_json = str(rgb_records_dir / "manual_faceswap_log.json")

  
      # --- load images ---
      target_img = cv2.imread(target_path)
      if target_img is None:
          raise ValueError(f"Could not read target: {target_path}")
  
      source_img = cv2.imread(source_path)
      if source_img is None:
          raise ValueError(f"Could not read source: {source_path}")
  
      # --- detect source face once per job ---
      src_faces = face_detector.get(source_img)
      if not src_faces:
          raise RuntimeError("No face detected in the provided source image.")
      src_faces = sorted(
          src_faces,
          key=lambda f: float((f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1])),
          reverse=True,
      )
      source_face = src_faces[0]
  
      return target_img, source_img, source_face, out_png, out_json

    target_img = None
    source_img = None
    source_face = None
    out_png = None
    out_json = None

    view = None
    points = None
    undo_stack = None
    active_idx = 0
    dirty = False   # track unsaved changes

    # load job
    target_img, source_img, source_face, out_png, out_json = load_job(args.target, args.source)

    # UI state
    win = "manual_inswapper_target"
    win_src = "source_face"
    win_hud = "hud"
    cv2.namedWindow(win_hud, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_hud, 700, 240)  # adjust as you like
    # Optional: put it somewhere predictable
    # cv2.moveWindow(win_hud, 20, 20)
    scale_ui = 1  # change to 1 or 2
    canvas_h, canvas_w = target_img.shape[:2]
    canvas_w *= scale_ui
    canvas_h *= scale_ui
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, canvas_w, canvas_h)
    cv2.namedWindow(win_src, cv2.WINDOW_NORMAL)
    cv2.imshow(win_src, source_img)

    #view = ZoomPanView(target_img)
    points = [None] * 5
    undo_stack = []
    active_idx = 0
    dirty = False
    
    def next_frame_path(target_path: str) -> str:
        p = Path(target_path)
        m = re.search(r"^(.*?)(\d+)$", p.stem)
        if not m:
            raise ValueError(f"Target filename must end with digits before extension. Got: {p.name}")
    
        prefix, digits = m.groups()
        next_num = int(digits) + 1
        next_stem = f"{prefix}{next_num:0{len(digits)}d}"
        return str(p.with_name(next_stem + p.suffix))
        
    def prev_frame_path(target_path: str) -> str:
        p = Path(target_path)
        m = re.search(r"^(.*?)(\d+)$", p.stem)
        if not m:
            raise ValueError(f"Target filename must end with digits before extension. Got: {p.name}")
    
        prefix, digits = m.groups()
        prev_num = int(digits) - 1
        if prev_num < 0:
            raise ValueError(f"Previous frame would be negative for: {p.name}")
    
        prev_stem = f"{prefix}{prev_num:0{len(digits)}d}"
        return str(p.with_name(prev_stem + p.suffix))

    def input_prefill(prompt: str, prefill: str) -> str:
        """
        Prompt with an editable prefilled default (if readline is available).
        Fallback: show default in brackets and accept empty as default.
        """
        try:
            import readline  # usually available on Linux
            def hook():
                readline.insert_text(prefill)
                readline.redisplay()
            readline.set_pre_input_hook(hook)
            try:
                return input(prompt)
            finally:
                readline.set_pre_input_hook()
        except Exception:
            # Fallback: user can press Enter to accept default, or type a new value
            s = input(f"{prompt}[{prefill}] ").strip()
            return s if s != "" else prefill

    def recompute_dirty():
        nonlocal dirty
        dirty = any(p is not None for p in points)

    def nearest_point(ix, iy, max_dist_px=15.0):
        best_i = None
        best_d = 1e9
        for i, p in enumerate(points):
            if p is None:
                continue
            dx = p[0] - ix
            dy = p[1] - iy
            d = (dx*dx + dy*dy) ** 0.5
            if d < best_d:
                best_d = d
                best_i = i
        if best_i is not None and best_d <= max_dist_px:
            return best_i
        return None

    def draw_plus_3x3(img, x, y, color):
        # pixels: (x, y-1), (x-1, y), (x, y), (x+1, y), (x, y+1)
        h, w = img.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            img[y, x] = color
        if y - 1 >= 0:
            img[y - 1, x] = color
        if y + 1 < h:
            img[y + 1, x] = color
        if x - 1 >= 0:
            img[y, x - 1] = color
        if x + 1 < w:
            img[y, x + 1] = color

    def draw_overlay(canvas, _):
        for i, p in enumerate(points):
            if p is None:
                continue
            x, y = int(round(p[0])), int(round(p[1]))
            draw_plus_3x3(canvas, x, y, (0, 255, 255))
            cv2.putText(canvas, str(i + 1), (x + 4, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)


    def render_hud():
        hud_w = 700 
        hud_h = 120
        hud = np.zeros((hud_h, hud_w, 3), dtype=np.uint8)

        line1 = f"Active kps: {active_idx + 1} ({KPS_LABELS[active_idx]}) | Mouse left-click set point"
        line2 = "Mousewheel up/down zoom in/out | ctrl+arrows pan zoom"
        line3 = "u undo | p preview | s save | n next | + next frame same source | q/esc quit"

        cv2.putText(hud, line1, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        cv2.putText(hud, line2, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        cv2.putText(hud, line3, (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

        cv2.imshow(win_hud, hud)

    def upsert_swap_log(out_json_path: str, target_path: str, kps, source_path: str, out_png_path: str):
        tgt = {"image_path": target_path, "file_stat": file_stat(target_path)}
        src = {"image_path": source_path, "file_stat": file_stat(source_path)}

        new_entry = {
            "created_utc": now_utc_iso(),
            "target": tgt,
            "kps5_xy": kps.tolist(),
            "kps_order": "LEYE, REYE, NOSE, LMOUTH, RMOUTH",
            "source": src,
            "output": {"image_path": str(Path(out_png_path).resolve())},
        }

        data = None
        if os.path.exists(out_json_path):
            with open(out_json_path, "r") as f:
                data = json.load(f)

        if not isinstance(data, dict) or "swaps" not in data:
            data = {
                "version": "manual-inswapper-2.0",
                "swaps": [],
            }

        swaps = data.get("swaps", [])
        if not isinstance(swaps, list):
          swaps = []
        # Replace if same source (same path + same file stat), else append
        replaced = False
        for i, e in enumerate(swaps):
            if e.get("source") == src and e.get("target") == tgt:
                swaps[i] = new_entry
                replaced = True
                break
        if not replaced:
            swaps.append(new_entry)

        data["swaps"] = swaps

        with open(out_json_path, "w") as f:
            json.dump(data, f, indent=2)

    def save_current():
        nonlocal dirty
        if any(p is None for p in points):
            print("Cannot save: need all 5 keypoints.")
            return False

        kps = np.array(points, dtype=np.float32)
        target_face = ManualTargetFace(kps=kps)
        out = swapper.get(target_img.copy(), target_face, source_face, paste_back=True)

        cv2.imwrite(str(out_png), out)
        cv2.imshow(preview_win, out)

        upsert_swap_log(out_json, args.target, kps, args.source, out_png)

        print(f"Saved: {out_png}")
        print(f"Saved: {out_json}")
        dirty = False
        return True

    def refresh():
        canvas = target_img.copy()
        draw_overlay(canvas, None)  # ignore v
        cv2.imshow(win, canvas)
        render_hud()

    def on_mouse(event, x, y, flags, userdata):
        nonlocal active_idx, dirty

        if event == cv2.EVENT_LBUTTONDOWN:
            ix = float(np.clip(x, 0, target_img.shape[1] - 1))
            iy = float(np.clip(y, 0, target_img.shape[0] - 1))

            old = points[active_idx]
            new = (ix, iy)
            points[active_idx] = new
            undo_stack.append((active_idx, old, new))

            active_idx = min(active_idx + 1, 4)
            dirty = any(p is not None for p in points)
            refresh()

    cv2.setMouseCallback(win, on_mouse)

    # First draw
    refresh()

    preview_win = "preview"
    cv2.namedWindow(preview_win, cv2.WINDOW_NORMAL)
    cv2.imshow(preview_win, target_img)
    cv2.waitKey(1)

    while True:
        key = cv2.waitKey(20) & 0xFF  # event loop
        if key == 255:
            continue

        if key==27:  #ESC
            if dirty:
                ans = input("Unsaved changes. Save before quit? [y]es / [n]o / [c]ancel: ").strip().lower()
                if ans.startswith("c") or ans == "":
                    refresh()
                    continue
                if ans.startswith("y"):
                    if not save_current():
                        refresh()
                        continue
            break

        elif key == ord("u"):
            if undo_stack:
                idx, old, new = undo_stack.pop()
                points[idx] = old
                active_idx = idx
                recompute_dirty()
                refresh()

        elif key == ord("p"):
            if any(p is None for p in points):
                print("Need all 5 keypoints before preview.")
                continue
            kps = np.array(points, dtype=np.float32)
            target_face = ManualTargetFace(kps=kps)
            out = swapper.get(target_img.copy(), target_face, source_face, paste_back=True)
            cv2.imshow(preview_win, out)
            print("Preview updated.")

        elif key == ord("s"):
            save_current()

        elif key == ord("n"):
            # optional: confirm if unsaved edits exist
            if dirty:
                ans = input("Unsaved changes. Save before next? [y]es / [n]o / [c]ancel: ").strip().lower()
                if ans.startswith("c") or ans == "":
                    refresh()
                    continue
                if ans.startswith("y"):
                    if not save_current():
                        refresh()
                        continue
                if ans.startswith("n"):
                    dirty = False 

            # load new job from terminal input
            loaded = False
            while True:
                new_target = input_prefill("Enter new target path (blank to cancel): ", args.target).strip()
                if new_target == "":
                    break

                new_source = input_prefill("Enter new source path (blank to cancel): ", args.source).strip()
                if new_source == "":
                    break

                try:
                    target_img, source_img, source_face, out_png, out_json = load_job(new_target, new_source)
                    args.target = new_target
                    args.source = new_source
                    loaded = True
                    break
                except Exception as e:
                    print(f"Failed to load new job: {e}")
                    print("Please enter target/source paths again.\n")

            if not loaded:
                refresh()
                continue

            # ---- UI reset for new job (this must run only on success) ----
            cv2.imshow(win_src, source_img)

            points = [None] * 5
            undo_stack = []
            active_idx = 0
            dirty = False 

            cv2.imshow(preview_win, target_img)

            refresh()
            print("Loaded new job.")
            cv2.waitKey(1)

        elif key == ord("+") or key == ord("="):
            if dirty:
                ans = input("Unsaved changes. Save before next frame? [y]es / [n]o / [c]ancel: ").strip().lower()
                if ans.startswith("c") or ans == "":
                    refresh()
                    continue
                if ans.startswith("y"):
                    if not save_current():
                        refresh()
                        continue
                if ans.startswith("n"):
                    dirty = False
        
            try:
                new_target = next_frame_path(args.target)
                new_source = args.source
        
                target_img, source_img, source_face, out_png, out_json = load_job(new_target, new_source)
                args.target = new_target
                args.source = new_source
            except Exception as e:
                print(f"Failed to load next frame job: {e}")
                refresh()
                continue
        
            cv2.imshow(win_src, source_img)
        
            points = [None] * 5
            undo_stack = []
            active_idx = 0
            dirty = False
        
            cv2.imshow(preview_win, target_img)
        
            refresh()
            print(f"Loaded next frame: {args.target}")
            cv2.waitKey(1)
            
        elif key == ord("-") or key == ord("_"):
            if dirty:
                ans = input("Unsaved changes. Save before previous frame? [y]es / [n]o / [c]ancel: ").strip().lower()
                if ans.startswith("c") or ans == "":
                    refresh()
                    continue
                if ans.startswith("y"):
                    if not save_current():
                        refresh()
                        continue
                if ans.startswith("n"):
                    dirty = False

            try:
                new_target = prev_frame_path(args.target)
                new_source = args.source

                target_img, source_img, source_face, out_png, out_json = load_job(new_target, new_source)
                args.target = new_target
                args.source = new_source
            except Exception as e:
                print(f"Failed to load previous frame job: {e}")
                refresh()
                continue

            cv2.imshow(win_src, source_img)

            points = [None] * 5
            undo_stack = []
            active_idx = 0
            dirty = False

            cv2.imshow(preview_win, target_img)

            refresh()
            print(f"Loaded previous frame: {args.target}")
            cv2.waitKey(1)


    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
