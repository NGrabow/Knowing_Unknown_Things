from pathlib import Path
import re
import json
import argparse
import numpy as np
import cv2



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, help="Target image in .../<clip_name>/rgb_records/rgb_anon_manual/<filename>")
    args = parser.parse_args()
    
    def blur_polygon(image_bgr, points, blur_radius=31):
        out = image_bgr.copy()
        if blur_radius % 2 == 0:
            blur_radius += 1
    
        blurred = cv2.GaussianBlur(out, (blur_radius, blur_radius), 0)
    
        poly = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
        mask = np.zeros(out.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 255)
    
        out[mask == 255] = blurred[mask == 255]
        return out
    
    def load_target(target_path: str):
        tpath = Path(target_path)
    
        if tpath.parent.name != "rgb_anon_manual":
            raise ValueError(
                f"Target must be inside .../rgb_records/rgb_anon_manual/. Got {tpath.parent}"
            )
    
        rgb_records_dir = tpath.parent.parent
        if rgb_records_dir.name != "rgb_records":
            raise ValueError(
                f"Target must be under .../rgb_records/rgb_anon_manual/. Got {tpath}"
            )
    
        out_png = tpath
        track_json_path = rgb_records_dir / "plate_track_re.json"
    
        target_img = cv2.imread(str(tpath))
        if target_img is None:
            raise ValueError(f"Could not read target: {tpath}")
    
        return target_img, tpath, out_png, track_json_path
    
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

    def draw_plus_3x3(img, x, y, color):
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
            
    def refresh():
        vis = target_img.copy()
        for p in points:
            if p is None:
                continue
            x, y = int(round(p[0])), int(round(p[1]))
            draw_plus_3x3(vis, x, y, (0, 255, 255))
        cv2.imshow(win, vis)
    
    def on_mouse(event, x, y, flags, userdata):
        nonlocal active_idx,points
        if event == cv2.EVENT_LBUTTONDOWN:
            if active_idx>3:
                return
            # click_point=(x,y)
            # place active point (no dragging)
            old = points[active_idx]
            # new = (ix, iy)
            new=(x,y)
            points[active_idx] = new
            undo_stack.append((active_idx, old, new))
            # advance to next point index (simple + predictable)
            # active_idx = min(active_idx + 1, 3)
            active_idx+=1
            refresh()
            

    target_img, tpath, out_png, track_json_path = load_target(args.target)

    # UI state
    win = "manual_license_plate"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.imshow(win, target_img)

    points = [None] * 4
    undo_stack = []      # list of (idx, old_value, new_value)

    active_idx = 0

    cv2.setMouseCallback(win, on_mouse)
    refresh()

    preview_win = "preview"
    cv2.namedWindow(preview_win, cv2.WINDOW_NORMAL)
    cv2.imshow(preview_win, target_img)

    while True:
    
        key = cv2.waitKey(20) & 0xFF  # event loop [web:347]
        # if key == 255:
        #     continue

        if key==27:  # ESC
            break


        if key == ord("u"):
            if undo_stack:
                idx, old, new = undo_stack.pop()
                points[idx] = old
                active_idx = idx
                refresh()

        if key == ord("p"):
            if any(p is None for p in points):
                print("Need all 4 keypoints before preview.")
                continue
            pre=blur_polygon(target_img,points)
            cv2.imshow(preview_win, pre)
            print("Preview updated.")

        if key == ord("s"):
            if any(p is None for p in points):
                print("Need all 4 keypoints before save.")
                continue
                
            poly = [list(map(int, p)) for p in points]  # [[x,y],...]
            out = blur_polygon(target_img, poly, blur_radius=31)
        
            ok = cv2.imwrite(str(out_png), out)
            if not ok:
                print(f"Failed to write: {out_png}")
                continue
            print(f"Saved PNG: {out_png}")
        
            try:
                with open(track_json_path, "r") as f:
                    track_dict = json.load(f)
        
                entry = track_dict["result"].setdefault(tpath.name, {})
                entry.setdefault("manual_add_polygon", []).append(poly)
        
                with open(track_json_path, "w") as f:
                    json.dump(track_dict, f, indent=2)
        
                print(f"Updated JSON: {track_json_path}")
            except Exception as e:
                print(e)
        
            target_img = out
            points = [None] * 4
            undo_stack = []
            active_idx = 0
            refresh()
            cv2.imshow(preview_win, target_img)
            
        if key == ord("+") or key == ord("="):
            try:
                new_target = next_frame_path(str(tpath))
                target_img, tpath, out_png, track_json_path = load_target(new_target)
                args.target = new_target

                points = [None] * 4
                undo_stack = []
                active_idx = 0

                refresh()
                cv2.imshow(preview_win, target_img)
                print(f"Loaded next frame: {args.target}")
                cv2.waitKey(1)
            except Exception as e:
                print(f"Failed to load next frame job: {e}")
                refresh()
                
        if key == ord("-") or key == ord("_"):
            try:
                new_target = prev_frame_path(str(tpath))
                target_img, tpath, out_png, track_json_path = load_target(new_target)
                args.target = new_target

                points = [None] * 4
                undo_stack = []
                active_idx = 0

                refresh()
                cv2.imshow(preview_win, target_img)
                print(f"Loaded previous frame: {args.target}")
                cv2.waitKey(1)
            except Exception as e:
                print(f"Failed to load previous frame job: {e}")
                refresh()


    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
