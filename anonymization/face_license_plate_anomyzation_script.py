import os
import sys
import json
import argparse
from pathlib import Path
import shutil

import cv2
import numpy as np
import pandas as pd

from ultralytics import YOLO
import insightface
from insightface.app import FaceAnalysis

sys.path.append("path/to/sam3")
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # 0 = all, 1 = INFO, 2 = WARNING, 3 = ERROR

# Configuration: directory paths and model paths

INPUT_ROOT = Path("path/to/data")

YOLO_MODEL_PATH = "./path/to/models/yolo26x.pt"
TRACKER_CFG = "./path/to/configs/botsort_reid_on_newthre_0.5.yaml"

INSIGHTFACE_ROOT = "./path/to/models/insightface/"
INSWAPPER_PATH = "./path/to/models/inswapper_128.onnx"

FACE_LIB_DIR = Path("./path/to/data/face_library/")
FACE_LIB_EMB_CSV = "./path/to/data/face_library_embeddings_normed.csv"

SAM_PROMPT = "license plate"
PLATE_BLUR_KSIZE = 31  

# Model initialization
pedestrian_detector = YOLO(YOLO_MODEL_PATH)

face_detector = FaceAnalysis(
    name='buffalo_l',
    allowed_modules=['detection', 'recognition'],
    root=str(INSIGHTFACE_ROOT),
)
face_detector.prepare(ctx_id=0, det_size=(640, 640))

swapper = insightface.model_zoo.get_model(INSWAPPER_PATH)

sam3_model = build_sam3_image_model()
sam3_processor = Sam3Processor(sam3_model)

'''generate face_library_embeddings_normed.csv'''
# try:
#     lib_csv_path = 'path/to/anonymization/data/face_library_picks.csv'
#     emb_csv_path = 'path/to/anonymization/data/face_library_embeddings_normed.csv'

#     library_emb_df = pd.read_csv(lib_csv_path)
#     library_emb_df['filename'] = library_emb_df['filename'].astype(str).str.zfill(6)
#     lib_filenames = library_emb_df['filename'].tolist()
#     library_path = 'path/to/anonymization/data/face_library/'

#     emb_data = []
#     for i, fname in enumerate(lib_filenames):
#         img_path = os.path.join(library_path, f'{fname}.jpg')
#         img = cv2.imread(img_path)
#         if img is None:
#             raise ValueError(f"Could not read image: {img_path}")

#         faces = face_detector.get(img)
#         if len(faces) < 1:
#             raise ValueError(f"No face detected in {img_path}")
#         if len(faces) > 1:
#             print(f"Warning: Multiple faces in {img_path}, using largest")
#             faces = sorted(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)

#         emb = faces[0].normed_embedding.astype(np.float32)  # normalized embedding
#         emb_data.append([fname] + emb.tolist())

#         if (i + 1) % 10 == 0:
#             print(f"Processed {i+1}/{len(lib_filenames)}")

#     columns = ['filename'] + [f'emb_{i}' for i in range(512)]
#     pd.DataFrame(emb_data, columns=columns).to_csv(emb_csv_path, index=False)
#     print(f"Saved: {emb_csv_path}")
# except Exception as e:
#     print(e)
# Face library embeddings load

library_emb_df = pd.read_csv(FACE_LIB_EMB_CSV, dtype={"filename": str})
emb_cols = [c for c in library_emb_df.columns if c.startswith('emb_')]
lib_emb_norm = {row['filename']: row[emb_cols].values.astype(np.float32)
                for _, row in library_emb_df.iterrows()}

print(f"Loaded {len(lib_emb_norm)} embeddings into lib_emb_norm dict")

# Pedestrian anonymization functions
def find_emb_match(lib_dict_norm, target_emb_norm, topn):
  t = target_emb_norm.astype(np.float32)  # already normalized
  sims = [[filename, float(np.dot(e, t))] for filename, e in lib_dict_norm.items()]
  df = pd.DataFrame(sims, columns=["filename", "cosine_sim"])
  return df.sort_values("cosine_sim", ascending=False).head(topn)

source_cache = {}

def get_source_face(face_id: str):
  if face_id in source_cache:
    return source_cache[face_id]

  src_path = FACE_LIB_DIR / f"{int(face_id):06d}.jpg"
  src_img = cv2.imread(str(src_path))
  if src_img is None:
    return None

  src_faces = face_detector.get(src_img)
  if not src_faces:
    return None

  source_cache[face_id] = src_faces[0]
  return source_cache[face_id]

def face_area(face):
  x1, y1, x2, y2 = face.bbox
  return max(0.0, x2 - x1) * max(0.0, y2 - y1)

def pick_largest_face(faces):
  return max(faces, key=face_area)

# License plate anonymization helper
def blur_license_plates_bgr(frame_bgr: np.ndarray, blur_ksize: int = 31, prompt: str = "license plate"):
  frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
  pil_img = Image.fromarray(frame_rgb)

  state = sam3_processor.set_image(pil_img)
  output = sam3_processor.set_text_prompt(state=state, prompt=prompt)
    
  masks = output.get("masks", None)
  if masks is None:
    return frame_bgr, []

  # tensor-safe empty check + iterator
  if hasattr(masks, "numel"):
    if masks.numel() == 0:
      return frame_bgr, []
    if masks.ndim == 4:
    # handle both (N,1,H,W) and (1,N,H,W)
      if masks.shape[0] == 1:
        masks_iter = masks[0]      # (N, H, W) or (N, 1, H, W)
      else:
        masks_iter = masks         # (N, 1, H, W)
    elif masks.ndim == 3:
      masks_iter = masks             # (N, H, W)
    else:
      raise ValueError(f"Unexpected masks shape: {tuple(masks.shape)}")
  else:
    if len(masks) == 0:
      return frame_bgr, []
    masks_iter = masks

  blur_ksize = int(blur_ksize)
  if blur_ksize % 2 == 0:
    blur_ksize += 1

  blurred = cv2.GaussianBlur(frame_bgr, (blur_ksize, blur_ksize), 0)
  out = frame_bgr.copy()

  polygons = []
  for m in masks_iter:
    if hasattr(m, "detach"):
      mask = m.detach().cpu().numpy()
    else:
      mask = np.asarray(m)

    mask = np.squeeze(mask).astype(bool)
    
    if mask.ndim != 2:
      continue

    # blur this instance
    out[mask] = blurred[mask]

    # polygons for ALL connected components
    mask_uint8 = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
      cnt = cnt.squeeze()
      if cnt.ndim == 2 and cnt.shape[0] >= 3:
        polygons.append(cnt.tolist())

  return out, polygons


# Main pipeline (PNG sequences)
def process_clip(clip_dir: Path):
    clip_name = clip_dir.name
    rgb_records_dir = clip_dir / "rgb_records"
    rgb_dir = rgb_records_dir / "rgb"    
    print(f"\n=== Processing clip: {clip_name} ===")
  
    # Input pattern
    source_pattern = rgb_dir / "rgb_%06d.png"
    first_png = rgb_dir / "rgb_000000.png"
    if not first_png.exists():
        print(f"Skip {clip_name}: missing {first_png}")
        return

    # Output dirs
    out_clean_dir = rgb_records_dir / "rgb_anon"
    out_vis_dir   = rgb_records_dir / "rgb_anon_vis"
    out_clean_dir.mkdir(parents=True, exist_ok=True)
    out_vis_dir.mkdir(parents=True, exist_ok=True)

    # JSON paths (two files in same clip output dir)
    face_json_path  = rgb_records_dir / "face_track_re.json"
    plate_json_path = rgb_records_dir / "plate_track_re.json"

    cap = cv2.VideoCapture(str(source_pattern))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open PNG sequence pattern: {source_pattern}")

    used_faces = set()
    track_to_face = {}

    face_track_re = {"frame": {}}

    plate_track_re = {
        "img_directory": str(rgb_dir),
        "result": {}
    }    

    frame_idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        filename = f"rgb_{frame_idx:06d}.png"

        face_track_re["frame"][frame_idx] = []

        # Start from original frame
        out_png_frame = frame.copy()  # clean anonymized
        vis = out_png_frame.copy()    # anonymized + overlays

        # -------- Face anonymization (pedestrians) --------
        results = pedestrian_detector.track(
            frame,
            tracker=TRACKER_CFG,
            persist=True,
            verbose=False
        )

        n_faces_detected = 0

        if results:
            r = results[0]
            boxes = r.boxes
            if boxes is not None and boxes.xyxy is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                cls = boxes.cls.cpu().numpy()
                ids = boxes.id
                ids = ids.int().cpu().numpy().tolist() if ids is not None else [None] * len(xyxy)

                for box, c, tid in zip(xyxy, cls, ids):
                    if int(c) != 0 or tid is None:
                        continue

                    x1, y1, x2, y2 = map(int, box)
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue

                    faces = face_detector.get(crop)
                    if faces:
                        n_faces_detected += 1

                    best_face = pick_largest_face(faces) if faces else None
                    assigned_face = track_to_face.get(tid)

                    if best_face is not None and assigned_face is None:
                        emb = best_face.normed_embedding
                        best = find_emb_match(lib_emb_norm, emb, topn=len(lib_emb_norm))

                        face_id = None
                        for _, row in best.iterrows():
                            cand = str(int(row["filename"]))
                            if cand not in used_faces:
                                face_id = cand
                                break
                        if face_id is None:
                            face_id = str(int(best.iloc[0]["filename"]))

                        track_to_face[tid] = face_id
                        used_faces.add(face_id)
                        assigned_face = face_id

                    # log EXACTLY like your auto face pipeline
                    face_track_re["frame"][frame_idx].append({
                        "track_id": tid,
                        "bbox": [x1, y1, x2, y2],
                        "face_detected": bool(faces),
                        "assigned_face": assigned_face,
                        "face_bbox": (
                            (best_face.bbox.astype(float) + np.array([x1, y1, x1, y1])).tolist()
                            if best_face is not None else None
                        ),
                    })

                    # apply swap
                    if best_face is not None and assigned_face is not None:
                        source_face = get_source_face(assigned_face)
                        if source_face is not None:
                            swapped_crop = swapper.get(crop, best_face, source_face, paste_back=True)
                            out_png_frame[y1:y2, x1:x2] = swapped_crop
                            vis[y1:y2, x1:x2] = swapped_crop

                    # overlays (vis only)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"ID:{tid}"
                    if tid in track_to_face:
                        label += f" Face:{track_to_face[tid]}"
                    cv2.putText(vis, label, (x1, max(y1 - 5, 0)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

        # -------- License plate blurring (apply to BOTH outputs) --------
        out_png_frame, plate_polys = blur_license_plates_bgr(out_png_frame, blur_ksize=PLATE_BLUR_KSIZE, prompt=SAM_PROMPT)
        vis, _ = blur_license_plates_bgr(vis, blur_ksize=PLATE_BLUR_KSIZE, prompt=SAM_PROMPT)

        # plate JSON: filename-keyed (for manual license plate tool)
        plate_track_re["result"].setdefault(filename, {})
        plate_track_re["result"][filename]["auto_polygon"] = plate_polys

        # draw plate polygons on vis
        for poly in plate_polys:
            if not poly or len(poly) < 3:
                continue
            pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=True, color=(0, 0, 255), thickness=2)

        # frame index overlay (vis only)
        h, w = vis.shape[:2]
        cv2.putText(vis, f"Frame: {frame_idx}", (w - 260, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # write PNGs
        cv2.imwrite(str(out_clean_dir / filename), out_png_frame, [cv2.IMWRITE_PNG_COMPRESSION, 0])
        cv2.imwrite(str(out_vis_dir / filename), vis, [cv2.IMWRITE_PNG_COMPRESSION, 0])

        print(f"{clip_name}: processed frame {frame_idx} | faces: {n_faces_detected} | plates: {len(plate_polys)}")

    cap.release()
    src_dir = rgb_records_dir / "rgb_anon"
    dst_dir = rgb_records_dir / "rgb_anon_manual"
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)

    # Write JSONs
    face_job = {"clip": clip_name, "cfg": os.path.basename(TRACKER_CFG), "result": face_track_re}
    with open(face_json_path, "w") as f:
        json.dump(face_job, f, indent=2)

    with open(plate_json_path, "w") as f:
        json.dump(plate_track_re, f, indent=2)
        
    out_manual_dir = rgb_records_dir / "rgb_anon_manual"

    print(f"Saved PNGs: {out_clean_dir}, {out_vis_dir} and manual baseline copy: {out_manual_dir}")
    print(f"Saved face JSON: {face_json_path}")
    print(f"Saved plate JSON: {plate_json_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("clip_dir", type=Path,
                        help="Path to a clip dir containing rgb_records/rgb/rgb_%06d.png")
    args = parser.parse_args()

    clip_dir = args.clip_dir
    if not clip_dir.is_dir():
        raise NotADirectoryError(clip_dir)

    process_clip(clip_dir)

if __name__ == "__main__":
    main()
