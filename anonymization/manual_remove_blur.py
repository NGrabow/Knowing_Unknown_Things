from pathlib import Path
import re
import json
import argparse
import numpy as np
import cv2



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, help="Target image .../<clip_name>/rgb_records/rgb_anon_manual/<filename>")
    args = parser.parse_args()
    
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
    
        ori_path = rgb_records_dir / "rgb" / tpath.name
        track_json_path = rgb_records_dir / "plate_track_re.json"
        out_png = tpath
    
        target_img = cv2.imread(str(tpath))
        if target_img is None:
            raise ValueError(f"Could not read target: {tpath}")
        
        ori_img = cv2.imread(str(ori_path))
        if ori_img is None:
            raise ValueError(f"Could not read original image: {ori_path}")
    
        return target_img, ori_img, tpath, ori_path, out_png, track_json_path

    def remove_blur(target_bgr, ori_bgr, polygon):
        out = target_bgr.copy()
        poly = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
    
        mask = np.zeros(target_bgr.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 255)
    
        out[mask == 255] = ori_bgr[mask == 255]
        return out

    def point_in_region(x, y, region):
        contour = np.array(region, dtype=np.int32).reshape((-1, 1, 2))
        return cv2.pointPolygonTest(contour, (float(x), float(y)), False)
        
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
        if point is not None:
            x, y = int(round(point[0])), int(round(point[1]))
            draw_plus_3x3(vis, x, y, (0, 255, 255))
        cv2.imshow(win, vis)
        
    def on_mouse(event, x, y, flags, userdata):
        nonlocal target_bbox,point
        if event == cv2.EVENT_LBUTTONDOWN:
            target_bbox=None
            point=(x,y)
            with open(track_json_path, "r") as f:
                track_dict = json.load(f)
            entry = track_dict.get("result", {}).get(tpath.name)
            polys = entry.get("auto_polygon", []) if entry else []
            for bbox in polys:
                if point_in_region(x,y,bbox)>=0:
                    target_bbox=bbox
                    print(f'found matched polygon {bbox} for clicked point')
                    break
            if target_bbox is None:
                print(f'no matched bbox for clicked point')
            refresh()
            

    target_img, ori_img, tpath, ori_path, out_png, track_json_path = load_target(args.target)

    # UI state
    win = "manual_license_plate_remove"
    preview_win = "preview"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)    
    cv2.namedWindow(preview_win, cv2.WINDOW_NORMAL)
    cv2.imshow(preview_win, target_img)

    target_bbox=None
    point=None
    
    cv2.setMouseCallback(win, on_mouse)
    refresh()

    while True:

        key = cv2.waitKey(20) & 0xFF  # event loop [web:347]

        if key==27:  # ESC
            break

        if key == ord("p"):
            if target_bbox is None:
                print('need click on point in a wrongly blurred region')
                continue
            out=remove_blur(target_img,ori_img,target_bbox)
            cv2.imshow(preview_win, out)
            print("Preview updated.")

        if key == ord("s"):
            if target_bbox is None:
                print('need click on point in a wrongly blurred region')
                continue
            out=remove_blur(target_img,ori_img,target_bbox)
            ok=cv2.imwrite(str(out_png), out)
            if not ok:
                print(f"Failed to write: {out_png}")
                continue
            print(f"Saved PNG: {out_png}")

            try:
                with open(track_json_path, "r") as f:
                    track_dict = json.load(f)
        
                entry = track_dict["result"].setdefault(tpath.name, {})
                auto = entry.get("auto_polygon", [])
                entry["auto_polygon"] = [p for p in auto if p != target_bbox]
                entry.setdefault("remove_polygon", []).append(target_bbox)
        
                with open(track_json_path, "w") as f:
                    json.dump(track_dict, f, indent=2)
        
                print(f"Updated JSON: {track_json_path}")
            except Exception as e:
                print(e)
                
            target_img = out
            target_bbox = None
            point = None
            refresh()
            cv2.imshow(preview_win, target_img)
            
        if key == ord("+") or key == ord("="):
            try:
                new_target = next_frame_path(str(tpath))
                target_img, ori_img, tpath, ori_path, out_png, track_json_path = load_target(new_target)
                args.target = new_target

                target_bbox = None
                point = None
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
                target_img, ori_img, tpath, ori_path, out_png, track_json_path = load_target(new_target)
                args.target = new_target

                target_bbox = None
                point = None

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
