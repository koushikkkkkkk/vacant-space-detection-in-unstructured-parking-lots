import cv2
import numpy as np
import random
import math
from ultralytics import YOLO

def extract_real_cars_and_bg(img_path, model_path="best.pt"):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError("Could not read background image")
        
    model = YOLO(model_path)
    results = model(img, conf=0.15, iou=0.45, retina_masks=True)
    
    bg_img = img.copy()
    inpaint_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    car_sprites = []
    
    if results and len(results) > 0:
        result = results[0]
        if result.masks is not None and result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            
            for i, segment in enumerate(result.masks.xy):
                if len(segment) == 0:
                    continue
                
                # Draw high-res mask for this specific car
                mask_binary = np.zeros(img.shape[:2], dtype=np.uint8)
                poly_pts = np.array(segment, np.int32)
                cv2.fillPoly(mask_binary, [poly_pts], 255)
                
                # Add to total inpaint mask so we can erase all cars from background
                inpaint_mask = cv2.bitwise_or(inpaint_mask, mask_binary)
                
                # Extract crop
                x1, y1, x2, y2 = map(int, boxes[i][:4])
                # add small padding
                pad = 10
                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(img.shape[1], x2 + pad)
                y2 = min(img.shape[0], y2 + pad)
                
                crop_bgr = img[y1:y2, x1:x2].copy()
                crop_mask = mask_binary[y1:y2, x1:x2]
                
                # Get the orientation of this car using minAreaRect on its mask contour
                contours, _ = cv2.findContours(crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if len(contours) == 0:
                    continue
                cnt = max(contours, key=cv2.contourArea)
                rect = cv2.minAreaRect(cnt)
                (_, _), (w, h), angle = rect
                
                # Normalize angle so the car is pointing generally "forward"
                # This is tricky because minAreaRect doesn't know head from tail, but it gives a length axis
                if w < h:
                    base_angle = angle - 90
                else:
                    base_angle = angle
                
                # Convert BGR car crop to RGBA (transparent background)
                crop_rgba = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
                crop_rgba[:, :, 3] = crop_mask # Apply the YOLO segmentation mask as the alpha channel
                
                # Store the sprite, its center offset relative to the crop, and its base angle
                cx = crop_rgba.shape[1] / 2
                cy = crop_rgba.shape[0] / 2
                
                car_sprites.append({
                    "rgba": crop_rgba,
                    "cx": cx,
                    "cy": cy,
                    "base_angle": base_angle,
                    "length": max(w, h),
                    "width": min(w, h)
                })
                
    # Inpaint background to digitally erase the original cars and leave a clean dirt lot
    kernel = np.ones((11, 11), np.uint8)
    inpaint_mask_dilated = cv2.dilate(inpaint_mask, kernel, iterations=1)
    clean_bg = cv2.inpaint(bg_img, inpaint_mask_dilated, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    
    return clean_bg, car_sprites

def overlay_transparent(bg_img, sprite, x, y, angle_deg, scale=1.0):
    """
    Rotates and overlays an RGBA sprite onto the BGR background at center (x, y)
    """
    sprite_h, sprite_w = sprite.shape[:2]
    
    # 1. Rotate sprite
    center = (sprite_w // 2, sprite_h // 2)
    M = cv2.getRotationMatrix2D(center, angle_deg, scale)
    
    # Calculate bounding box for rotated image so it doesn't get clipped
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    nW = int((sprite_h * sin) + (sprite_w * cos))
    nH = int((sprite_h * cos) + (sprite_w * sin))
    M[0, 2] += (nW / 2) - center[0]
    M[1, 2] += (nH / 2) - center[1]
    
    rotated_sprite = cv2.warpAffine(sprite, M, (nW, nH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))
    
    # 2. Map coordinates to background
    x_start = int(x - nW / 2)
    y_start = int(y - nH / 2)
    x_end = x_start + nW
    y_end = y_start + nH
    
    # Handle bounds checking
    bg_h, bg_w = bg_img.shape[:2]
    
    if x_start >= bg_w or y_start >= bg_h or x_end <= 0 or y_end <= 0:
        return bg_img
        
    start_x = max(0, x_start)
    start_y = max(0, y_start)
    end_x = min(bg_w, x_end)
    end_y = min(bg_h, y_end)
    
    sprite_start_x = start_x - x_start
    sprite_start_y = start_y - y_start
    sprite_end_x = sprite_start_x + (end_x - start_x)
    sprite_end_y = sprite_start_y + (end_y - start_y)
    
    # 3. Blend overlay
    sprite_crop = rotated_sprite[sprite_start_y:sprite_end_y, sprite_start_x:sprite_end_x]
    bg_crop = bg_img[start_y:end_y, start_x:end_x]
    
    alpha_channel = sprite_crop[:, :, 3] / 255.0
    alpha_rgb = np.dstack((alpha_channel, alpha_channel, alpha_channel))
    
    blended = alpha_rgb * sprite_crop[:, :, :3] + (1 - alpha_rgb) * bg_crop
    bg_img[start_y:end_y, start_x:end_x] = blended
    return bg_img

def generate_video(bg_path, out_path, duration_sec=60, fps=30):
    print("Extracting real vehicles and cleaning background (this takes a moment)...")
    clean_bg_original, car_sprites = extract_real_cars_and_bg(bg_path, "best.pt")
    
    if not car_sprites:
        print("Error: Could not extract any real vehicles from the image using YOLO.")
        return
        
    print(f"Successfully extracted {len(car_sprites)} photorealistic vehicle sprites.")
    
    # Resize background to 1024 width standard
    h, w = clean_bg_original.shape[:2]
    new_w = 1024
    new_h = int(h * (new_w/w))
    new_w = new_w if new_w % 2 == 0 else new_w + 1
    new_h = new_h if new_h % 2 == 0 else new_h + 1
    clean_bg = cv2.resize(clean_bg_original, (new_w, new_h))
    
    # Scale sprite sizes down to match the new background resolution
    scale_factor = new_w / w
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (new_w, new_h))

    total_frames = duration_sec * fps
    
    # Realistic parking spots for unstructured test.png (cx, cy, target_angle)
    # Target angle: matching the orientation they would naturally park
    spots = [
        (new_w * 0.82, new_h * 0.35, -45),
        (new_w * 0.85, new_h * 0.45, -50),
        (new_w * 0.88, new_h * 0.55, -60),
        (new_w * 0.90, new_h * 0.65, -70),
        (new_w * 0.15, new_h * 0.55, 10),
        (new_w * 0.15, new_h * 0.65, 5),
        (new_w * 0.15, new_h * 0.75, 0),
        (new_w * 0.80, new_h * 0.85, -40)
    ]
    
    spot_status = [None] * len(spots)
    
    entry_point = (new_w * 0.4, -100)
    exit_point = (new_w * 0.3, new_h + 100)
    
    class Car:
        def __init__(self, id, start_frame):
            self.id = id
            self.start_frame = start_frame
            self.state = "incoming"
            self.spot_idx = -1
            
            # Select a random REAL car sprite
            self.sprite_info = random.choice(car_sprites)
            
            self.pos = (entry_point[0] + random.randint(-20, 20), entry_point[1])
            self.angle = 90
            self.t_parked_start = 0
            self.park_duration = random.randint(fps * 5, fps * 18)
            
            # Find an empty spot
            empty_spots = [i for i, v in enumerate(spot_status) if v is None]
            if empty_spots:
                self.spot_idx = random.choice(empty_spots)
                spot_status[self.spot_idx] = self.id
                
        def update(self, frame_idx):
            if self.state == "done":
                return
                
            if self.spot_idx == -1:
                target = exit_point
                target_state = "done"
            else:
                spot = spots[self.spot_idx]
                if self.state == "incoming":
                    target = (spot[0], spot[1])
                    target_state = "parked"
                elif self.state == "outgoing":
                    target = exit_point
                    target_state = "done"
                
            if self.state in ["incoming", "outgoing"]:
                dx = target[0] - self.pos[0]
                dy = target[1] - self.pos[1]
                dist = math.hypot(dx, dy)
                speed = 4.0
                
                if dist < speed:
                    self.pos = target
                    if self.state == "incoming":
                        self.state = "parked"
                        self.t_parked_start = frame_idx
                        # Snap to exact parking angle
                        self.angle = spot[2]
                    else:
                        self.state = "done"
                        if self.spot_idx != -1:
                            spot_status[self.spot_idx] = None
                else:
                    self.pos = (self.pos[0] + (dx/dist)*speed, self.pos[1] + (dy/dist)*speed)
                    # Point car towards movement vector
                    target_angle = math.degrees(math.atan2(dy, dx))
                    self.angle = target_angle
                    
            elif self.state == "parked":
                if frame_idx - self.t_parked_start > self.park_duration:
                    self.state = "outgoing"

    cars = []
    next_spawn_frame = fps * 1

    for f in range(total_frames):
        frame = clean_bg.copy()
        
        if f >= next_spawn_frame:
            if None in spot_status:
                cars.append(Car(len(cars), f))
                next_spawn_frame = f + random.randint(fps * 2, fps * 5)
            else:
                next_spawn_frame = f + fps
                
        # Draw all active cars using their real sprites
        active_count = 0
        for c in cars:
            if c.start_frame <= f and c.state != "done":
                c.update(f)
                if c.state != "done":
                    active_count += 1
                    # Render the photorealistic sprite rotated appropriately
                    # cv2.getRotationMatrix2D rotates anti-clockwise, so negative target angle
                    # We subtract the sprite's base angle so it points forward towards movement vector
                    render_angle = c.angle - c.sprite_info["base_angle"]
                    
                    frame = overlay_transparent(
                        frame, 
                        c.sprite_info["rgba"], 
                        c.pos[0], 
                        c.pos[1], 
                        render_angle, 
                        scale=scale_factor
                    )
                    
        cv2.putText(frame, f"Simulation Time: {f/fps:.1f}s / {duration_sec}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"Real Vehicles Validated: {active_count}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        out.write(frame)
        
        if f % (fps * 10) == 0:
            print(f"Rendered {f}/{total_frames} frames...")

    out.release()
    print(f"Successfully generated photorealistic simulation at {out_path}!")

if __name__ == "__main__":
    generate_video("test.png", "parking_simulation.mp4")
