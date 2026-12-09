'''
Source: https://pyimagesearch.com/2026/03/02/sam-3-for-video-concept-aware-segmentation-and-object-tracking/
'''

import cv2
import torch
import numpy as np
import gradio as gr
from PIL import Image
from accelerate import Accelerator
from transformers.video_utils import load_video
from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor
import os


def extract_first_frame(video_path):
    """Extract first frame from video for point selection"""
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if ret:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return None



def track_objects(video_path, points_list):
   """Track multiple objects through video based on clicked points"""
   if video_path is None:
       return None, "Please upload a video first"
   if not points_list or len(points_list) == 0:
       return None, "Please click on at least one object in the first frame"
   try:
       # Load video
       video_frames, _ = load_video(video_path)
       # Initialize session
       inference_session = processor.init_video_session(
           video=video_frames,
           inference_device=device,
           dtype=torch.bfloat16,
       )
       # Prepare points for all objects
       obj_ids = list(range(1, len(points_list) + 1))
       input_points = [[[[int(x), int(y)]] for x, y in points_list]]
       input_labels = [[[1] for _ in points_list]]  # All are foreground points
       # Add all objects to inference session
       processor.add_inputs_to_inference_session(
           inference_session=inference_session,
           frame_idx=0,
           obj_ids=obj_ids,
           input_points=input_points,
           input_labels=input_labels,
       )
       # First, segment objects on the first frame
       outputs = model(
           inference_session=inference_session,
           frame_idx=0,
       )
       first_frame_masks = processor.post_process_masks(
           [outputs.pred_masks],
           original_sizes=[[inference_session.video_height, inference_session.video_width]],
           binarize=False
       )[0]
       # Initialize video segments with first frame
       video_segments = {0: {
           obj_id: first_frame_masks[i]
           for i, obj_id in enumerate(inference_session.obj_ids)
       }}
       # Propagate through video
       for sam3_tracker_video_output in model.propagate_in_video_iterator(inference_session):
           video_res_masks = processor.post_process_masks(
               [sam3_tracker_video_output.pred_masks],
               original_sizes=[[inference_session.video_height, inference_session.video_width]],
               binarize=False
           )[0]
           video_segments[sam3_tracker_video_output.frame_idx] = {
               obj_id: video_res_masks[i]
               for i, obj_id in enumerate(inference_session.obj_ids)
           }
       # Create output video with masks
       output_path = "/tmp/output_tracked.mp4"
       fourcc = cv2.VideoWriter_fourcc(*'mp4v')
       height, width = video_frames[0].shape[:2]
       out = cv2.VideoWriter(output_path, fourcc, 30.0, (width, height))
       for idx in range(len(video_frames)):
           frame = video_frames[idx].copy().astype(np.uint8)
           if idx in video_segments:
               # Create overlay for all objects
               overlay_vid = frame.copy().astype(np.float32)

               vlt_seg = cv2.imread(os.path.join(VLTSEG_PATH, f'rgb_{(idx+STARTING_FRAME):06d}.png'))[:,:,0]
               #overlay = np.zeros(np.shape(vlt_seg), dtype=np.uint8)
               overlay = vlt_seg.copy().astype(np.float32)
               overlay = overlay.astype(np.float32)
               if INSTANCE is True:
                    if INSTANCE_PATH is None:
                     overlay_inst = np.zeros(np.shape(frame), dtype=np.uint8)
                    else:
                        inst = cv2.imread(os.path.join(INSTANCE_PATH, f'rgb_{(idx+STARTING_FRAME):06d}.png'))[:,:,0]
                        overlay_inst = inst.copy().astype(np.float32)
                    overlay_inst = overlay_inst.astype(np.float32)
               for obj_idx, (obj_id, masks) in enumerate(video_segments[idx].items()):
                   # Convert mask to float32 first, then to boolean
                   mask = masks[0].float().cpu().numpy() > 0.0
                   # Use different color for each object
                   color = COLORS_CLASSES[obj_idx % len(COLORS_CLASSES)]
                   overlay[mask] = np.array(color, dtype=np.float32)
                   color_vid = COLORS[obj_idx % len(COLORS)]
                   overlay_vid[mask] = np.array(color_vid, dtype=np.float32)
                   if INSTANCE is True:
                       color_inst = INSTANCES[obj_idx % len(INSTANCES)]
                       overlay_inst[mask] = np.array(color_inst, dtype=np.float32)

               # Blend overlay with original frame
               frame = cv2.addWeighted(frame.astype(np.float32), 0.6, overlay_vid, 0.4, 0).astype(np.uint8)
            # Uncommend the next line if you do not want to segment and only instance 
           cv2.imwrite(os.path.join(SAVE_PATH,f'rgb_{(idx+STARTING_FRAME):06d}.png'), overlay)
           out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
           if INSTANCE is True:
               cv2.imwrite(os.path.join(SAVE_PATH_INSTANCE, f'rgb_{(idx+STARTING_FRAME):06d}.png'), overlay_inst)
       #out.release()
       status = f"✅ Successfully tracked {len(points_list)} object(s) through {len(video_segments)} frames"
       return output_path, status
   except Exception as e:
       import traceback
       return None, f"❌ Error: {str(e)}\n{traceback.format_exc()}"

COLORS = [
       [0,255, 0],    # Green
   [ 255,0, 0],    # Red

   [0, 0, 255],    # Blue
   [255, 255, 0],  # Yellow
   [255, 0, 255],  # Magenta
   [0, 255, 255],  # Cyan
   [255, 128, 0],  # Orange
   [128, 0, 255],  # Purple
]

COLORS_CLASSES = [
    # 35,  # ood
    #26,  # car
    #30,
    #17,
#    25,
#    33,
# 11,
# 35,
# 35
35
]

INSTANCE = True
if INSTANCE is True:
    INSTANCE_PATH = 'path/to/instances'
    SAVE_PATH_INSTANCE = 'path/to/save/changed_instances'
    os.makedirs(SAVE_PATH_INSTANCE, exist_ok=True)
    INSTANCES = [1]
STARTING_FRAME=0
VLTSEG_PATH = 'path/to/sam3_labels'
device = Accelerator().device
model = Sam3TrackerVideoModel.from_pretrained("facebook/sam3").to(device, dtype=torch.bfloat16)
processor = Sam3TrackerVideoProcessor.from_pretrained("facebook/sam3")
SAVE_PATH = 'path/to/save/changed_sam3_labels'
os.makedirs(SAVE_PATH, exist_ok=True)
## Create Gradio interface with blocks for better control
with gr.Blocks(title="SAM3 Multi-Object Video Tracker") as demo:
   gr.Markdown("# 🎯 SAM3 Multi-Object Video Tracker")
   gr.Markdown("Upload a video and click on multiple objects in the first frame to track them. Each object gets a different color!")
   with gr.Row():
       with gr.Column():
           video_input = gr.Video(label="Upload Video")
           first_frame = gr.Image(label="Click on objects to track (multiple clicks supported)", type="numpy")
           with gr.Row():
               clear_points_btn = gr.Button("Clear Points", variant="secondary")
               track_btn = gr.Button("Track Objects", variant="primary")
           points_display = gr.Textbox(label="Selected Points", interactive=False, lines=5)
       with gr.Column():
           video_output = gr.Video(label="Tracked Video")
           status_output = gr.Textbox(label="Status")
           gr.Markdown("""
           ### Color Legend:
           - 🔴 Red - Object 1
           - 🟢 Green - Object 2
           - 🔵 Blue - Object 3
           - 🟡 Yellow - Object 4
           - 🩷 Magenta - Object 5
           - 🩵 Cyan - Object 6
           - 🟠 Orange - Object 7
           - 🟣 Purple - Object 8
           """)
   # Store clicked points and original frame
   clicked_points = gr.State([])
   original_frame = gr.State(None)

   # Extract first frame when video is uploaded
   def on_video_upload(video):
       if video:
           frame = extract_first_frame(video)
           return frame, frame, [], "Upload complete. Click on objects you want to track."
       return None, None, [], ""
   video_input.change(
       on_video_upload,
       inputs=[video_input],
       outputs=[first_frame, original_frame, clicked_points, status_output]
   )
   # Handle click on first frame
   def on_click(img, orig_frame, points, evt: gr.SelectData):
       if orig_frame is None:
           return img, points, "Please upload a video first"
       x, y = evt.index[0], evt.index[1]
       # Add point to list
       points.append((x, y))
       # Draw all points on the image
       img_copy = orig_frame.copy()
       for i, (px, py) in enumerate(points):
           color = COLORS[i % len(COLORS)]
           cv2.circle(img_copy, (px, py), 4, tuple(color), -1)
           cv2.circle(img_copy, (px, py), 5, (255, 255, 255), 2)
           # Add number label
           cv2.putText(img_copy, str(i+1), (px+15, py+5),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, tuple(color), 2)
       points_text = "\n".join([f"Object {i+1}: ({x}, {y})" for i, (x, y) in enumerate(points)])
       return img_copy, points, points_text
   first_frame.select(
       on_click,
       inputs=[first_frame, original_frame, clicked_points],
       outputs=[first_frame, clicked_points, points_display]
   )
   # Clear points button
   def clear_points(orig_frame):
       return orig_frame, [], ""
   clear_points_btn.click(
       clear_points,
       inputs=[original_frame],
       outputs=[first_frame, clicked_points, points_display]
   )
   # Track button
   track_btn.click(
       track_objects,
       inputs=[video_input, clicked_points],
       outputs=[video_output, status_output]
   )
# Launch
demo.launch(debug=True, server_name = "0.0.0.0", server_port=7860)
