import base64
import io
import os
from typing import Optional
import numpy as np
import pandas as pd
from PIL import Image
from mcp.server.fastmcp import FastMCP
import sys
import contextlib
from typing import List, Tuple
import asyncio
import anthropic

# Optional libs
#try:
#    import mediapipe as mp  # not used after this change
#    MEDIAPIPE_AVAILABLE = True
#except Exception as _e:
#    print(f"Warning: mediapipe not available: {_e}", file=sys.stderr)
#    MEDIAPIPE_AVAILABLE = False

try:
    from ultralytics import YOLO  # for object detection
    ULTRALYTICS_AVAILABLE = True
except Exception as _e:
    print(f"Warning: ultralytics not available: {_e}", file=sys.stderr)
    ULTRALYTICS_AVAILABLE = False

# Try to import OpenCV (used for detection and smile heuristics)
try:
    import cv2
    OPENCV_AVAILABLE = True
except Exception as _e:
    print(f"Warning: OpenCV not available: {_e}", file=sys.stderr)
    OPENCV_AVAILABLE = False

# Try to import face_recognition
try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError as e:
    print(f"Warning: face_recognition not available: {e}", file=sys.stderr)
    print("Face recognition features will use simple fallbacks", file=sys.stderr)
    FACE_RECOGNITION_AVAILABLE = False


# Initialize the FastMCP server
mcp = FastMCP("Face Recognition Server")

# Create artificial database similar to VideoKYC notebook
def create_face_database():
    """Create face database with real embeddings from VideoKYC notebook"""
    db_data = {
    "id": [1, 2, 3],
    "name": ["Elina Maliarsky", "Leia Organa", "Elina Maliarsky"],
    "path": ["data/db/me_fear.png", "data/db/leia_organa.jpeg", "data/db/me_happy.png"]#,
    #"inventory": [
    #    ["milk", "beer", "wine", "tomatoes", "bread", "cheese", "coffee", "pasta", "olive oil", "protein bars"],
    #    ["ration packs", "water", "energy bars", "medicinal supplies", "caf", "fruit", "protein bars"],
    #    ["milk", "beer", "wine", "tomatoes", "bread", "cheese", "coffee", "pasta", "olive oil", "protein bars"]
    #]
    }
    
    df = pd.DataFrame(db_data)
    #print(df)
    
    if FACE_RECOGNITION_AVAILABLE:
        # Use face_recognition library to create real embeddings
        try:
            df["encoding"] = df.apply(lambda r: face_recognition.face_encodings(face_recognition.load_image_file(r["path"]))[0] if os.path.exists(r["path"]) else np.random.rand(128), axis=1)
        except Exception as e:
            print(f"Warning: Could not load real face encodings: {e}", file=sys.stderr)
            print("Using dummy embeddings instead", file=sys.stderr)
            df["encoding"] = [np.random.rand(128) for _ in range(len(df))]
    else:
        # Fallback to dummy embeddings
        print("Warning: Using dummy face encodings (face_recognition not available)", file=sys.stderr)
        df["encoding"] = [np.random.rand(128) for _ in range(len(df))]
    
    return df

# Global database
face_database = create_face_database()


def _decode_base64_image(image_b64: str) -> Optional[np.ndarray]:
    try:
        if image_b64.startswith("data:image"):
            image_b64 = image_b64.split(",", 1)[1]
        image_bytes = base64.b64decode(image_b64)
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return np.array(pil)
    except Exception as e:
        print(f"Error decoding base64 image: {e}", file=sys.stderr)
        return None

def load_image_from_input(image_path: str) -> Optional[np.ndarray]:
    """Load an image from a filesystem path or base64 data URL; returns RGB np.ndarray."""
    if not image_path:
        return None
    is_base64 = image_path.startswith("data:image") or (len(image_path) > 100 and not image_path.lower().endswith((".png",".jpg",".jpeg",".bmp",".tiff")))
    if is_base64:
        return _decode_base64_image(image_path)
    if os.path.exists(image_path):
        try:
            pil = Image.open(image_path).convert("RGB")
            return np.array(pil)
        except Exception as e:
            print(f"Error loading image from path {image_path}: {e}", file=sys.stderr)
            return None
    print(f"Image not found: {image_path}", file=sys.stderr)
    return None

def load_frames_from_base64_list(frames_b64: list[str]) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for item in frames_b64:
        arr = _decode_base64_image(item)
        if arr is not None:
            frames.append(arr)
    return frames

def extract_face_from_image(image_data: bytes) -> Optional[np.ndarray]:
    """Extract face from image bytes and return face encoding"""
    try:
        # Convert bytes to PIL Image
        image = Image.open(io.BytesIO(image_data))
        
        # Convert PIL to numpy array (RGB format)
        image_array = np.array(image)
        
        if FACE_RECOGNITION_AVAILABLE:
            # Use face_recognition library
            face_locations = face_recognition.face_locations(image_array)
            
            if not face_locations:
                return None
                
            face_encodings = face_recognition.face_encodings(image_array, face_locations)
            
            if not face_encodings:
                return None
                
            return face_encodings[0]
        else:
            # Fallback: return dummy encoding for demo purposes
            print("Warning: Using dummy face encoding (face_recognition not available)", file=sys.stderr)
            return np.random.rand(128)
        
    except Exception as e:
        print(f"Error extracting face: {e}", file=sys.stderr)
        return None

def extract_face_from_file(image_path: str) -> Optional[np.ndarray]:
    """Extract face from image file path and return face encoding"""
    try:
        if FACE_RECOGNITION_AVAILABLE:
            # Use face_recognition library
            image_array = face_recognition.load_image_file(image_path)
            
            face_locations = face_recognition.face_locations(image_array)
            
            if not face_locations:
                return None
                
            face_encodings = face_recognition.face_encodings(image_array, face_locations)
            
            if not face_encodings:
                return None
                
            return face_encodings[0]
        else:
            # Fallback: return dummy encoding for demo purposes
            print("Warning: Using dummy face encoding (face_recognition not available)", file=sys.stderr)
            return np.random.rand(128)
        
    except Exception as e:
        print(f"Error extracting face from file {image_path}: {e}", file=sys.stderr)
        return None

def compare_faces(face_encoding: np.ndarray, database_df: pd.DataFrame, threshold: float = 0.6) -> Optional[dict]:
    """Compare face encoding against database and return best match if found"""
    try:
        # Get all encodings from database
        database_encodings = [encoding for encoding in database_df["encoding"]]
        
        if not database_encodings:
            return None
        
        if FACE_RECOGNITION_AVAILABLE:
            # Use face_recognition library for comparison
            face_distances = face_recognition.face_distance(database_encodings, face_encoding)
        else:
            # Fallback: use simple Euclidean distance
            print("Warning: Using simple distance calculation (face_recognition not available)", file=sys.stderr)
            face_distances = np.array([
                np.linalg.norm(face_encoding - db_encoding) 
                for db_encoding in database_encodings
            ])
        
        # Filter distances below threshold
        valid_matches = face_distances < threshold
        
        if not np.any(valid_matches):
            return None
            
        # Get the best match (lowest distance)
        best_match_idx = np.argmin(face_distances)
        best_distance = face_distances[best_match_idx]
        
        # Get the corresponding row from database
        match_row = database_df.iloc[best_match_idx]
        
        return {
            "name": match_row["name"],
            "id": match_row["id"]#,
            #"inventory": match_row["inventory"]#,
            #"distance": float(best_distance),
            #"confidence": float(1 - best_distance)  # Convert distance to confidence
        }
        
    except Exception as e:
        print(f"Error comparing faces: {e}", file=sys.stderr)
        return None

@mcp.tool()
async def face_recognizer(
    image_path: str, 
    bounding_box: dict = None,
    threshold: float = 0.6
) -> str:
    """
    Primary tool for face recognition. Recognizes faces in images by comparing against a database of known faces.
    
    Args:
        image_path: Path to image file (PNG, JPG, etc.) or base64 encoded image data
        bounding_box: Optional dict with format {'x': float, 'y': float, 'w': float, 'h': float}
        threshold: Face recognition threshold (0.0-1.0, lower is more strict)
    
    Returns:
        String with face recognition results
    """
    
    def process_face_region(face_img):
        """Helper function to process a single face region"""
        buf = io.BytesIO()
        Image.fromarray(face_img).save(buf, format="PNG")
        face_encoding = extract_face_from_image(buf.getvalue()) if FACE_RECOGNITION_AVAILABLE else np.random.rand(128)
        
        if face_encoding is None:
            return "No face detected in the provided image"
        
        # Compare against database
        match_result = compare_faces(face_encoding, face_database, threshold)
        
        if match_result is None:
            return f"No matching face found in database (threshold: {threshold})"
        
        result_text = f"""Face Recognition Result:
Name: {match_result['name']}
ID: {match_result['id']}
"""
        
        return result_text
    
    try:
        # Load image
        img = load_image_from_input(image_path)
        if img is None:
            return "Could not load image"
        
        if bounding_box:
            # Process specific bounding box
            x, y, w, h = int(bounding_box['x']), int(bounding_box['y']), int(bounding_box['w']), int(bounding_box['h'])
            face_crop = img[y:y+h, x:x+w]
            return process_face_region(face_crop)
        else:
            # Process entire image
            return process_face_region(img)
        
    except Exception as e:
        return f"Error processing face recognition: {str(e)}"

# -------- New Tools --------

_yolo_model = None

def get_yolo_model():
    global _yolo_model
    if _yolo_model is None and ULTRALYTICS_AVAILABLE:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                _yolo_model = YOLO("yolov8n.pt")
        except Exception as e:
            print(f"Error loading YOLO model: {e}", file=sys.stderr)
            _yolo_model = None
    return _yolo_model

@mcp.tool()
async def face_detector(image_path: str, min_confidence: float = 0.25) -> dict:
    """Detect faces without MediaPipe (OpenCV Haar cascade). Returns list of bboxes and scores."""
    if not OPENCV_AVAILABLE:
        return {"error": "opencv not installed"}
    img = load_image_from_input(image_path)
    if img is None:
        return {"error": "Could not load image"}
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    cascade_path = getattr(cv2, 'data', None)
    if cascade_path is None:
        return {"error": "cv2.data not available"}
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        return {"error": "failed to load haarcascade_frontalface_default.xml"}
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    results_list = []
    for (x, y, bw, bh) in faces:
        results_list.append({"score": 1.0, "bbox": {"x": float(x), "y": float(y), "w": float(bw), "h": float(bh)}})
    return {"faces": results_list}

@mcp.tool()
async def object_detector(image_path: str, min_confidence: float = 0.25) -> dict:
    """Detect objects using Ultralytics YOLOv8; returns list of boxes, class names, and scores."""
    model = get_yolo_model()
    if model is None:
        return {"error": "ultralytics not installed or model failed to load"}
    img = load_image_from_input(image_path)
    if img is None:
        return {"error": "Could not load image"}
    try:
        # YOLO expects BGR; convert
        bgr = img[:, :, ::-1]
        results = model.predict(source=bgr, verbose=False)
        out = []
        names = model.names
        for r in results:
            if r.boxes is None:
                continue
            for b in r.boxes:
                conf = float(b.conf[0]) if b.conf is not None else 0.0
                if conf < min_confidence:
                    continue
                cls_id = int(b.cls[0]) if b.cls is not None else -1
                xyxy = b.xyxy[0].tolist()
                out.append({
                    "label": names.get(cls_id, str(cls_id)),
                    "confidence": conf,
                    "box": {"x1": xyxy[0], "y1": xyxy[1], "x2": xyxy[2], "y2": xyxy[3]},
                })
        return {"objects": out}
    except Exception as e:
        return {"error": f"YOLO inference error: {e}"}

@mcp.tool()
async def smile_detector(image_path: str) -> dict:
    """Detect smile without MediaPipe using OpenCV Haar cascade on mouth region and a width ratio heuristic."""
    if not OPENCV_AVAILABLE:
        return {"error": "opencv not installed"}
    img = load_image_from_input(image_path)
    if img is None:
        return {"error": "Could not load image"}
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
    if face_cascade.empty() or smile_cascade.empty():
        return {"error": "failed to load haar cascades"}
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return {"smile": False, "score": 0.0}
    # use the largest face
    faces = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)
    (x, y, w, h) = faces[0]
    face_roi = gray[y:y+h, x:x+w]
    smiles = smile_cascade.detectMultiScale(face_roi, scaleFactor=1.7, minNeighbors=22, minSize=(15, 15))
    # Heuristic score: if any smile is detected, compute ratio of width to face width
    if len(smiles) > 0:
        sx, sy, sw, sh = max(smiles, key=lambda r: r[2])
        ratio = float(sw) / float(max(w, 1))
        smiled = ratio >= 0.25  # cascades are noisy; lower threshold
        return {"smile": bool(smiled), "score": ratio}
    return {"smile": False, "score": 0.0}

def _load_frames_from_video(video_path: str, max_frames: int = 120, stride: int = 1) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    if not OPENCV_AVAILABLE:
        print("OpenCV not available for video decoding", file=sys.stderr)
        return frames
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}", file=sys.stderr)
        return frames
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open video: {video_path}", file=sys.stderr)
        return frames
    idx = 0
    try:
        while len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % max(1, stride) == 0:
                rgb = bgr[:, :, ::-1]
                frames.append(rgb)
            idx += 1
    finally:
        cap.release()
    return frames

@mcp.tool()
async def llm_face_recognizer(image_path: str, bounding_box: dict = None, threshold: float = 0.6) -> str:
    """
    Recognize faces in images using Claude Vision API to identify who the person is.
    
    Args:
        image_path: Path to image file (PNG, JPG, etc.) or base64 encoded image data
        bounding_box: Optional dict with format {'x': float, 'y': float, 'w': float, 'h': float}
        threshold: Face recognition threshold (0.0-1.0, lower is more strict)
    
    Returns:
        String with face recognition results from Claude Vision
    """
    try:
        # Load image
        img = load_image_from_input(image_path)
        if img is None:
            return "Could not load image"
        
        # Crop to bounding box if provided
        if bounding_box:
            x, y, w, h = int(bounding_box['x']), int(bounding_box['y']), int(bounding_box['w']), int(bounding_box['h'])
            img = img[y:y+h, x:x+w]
        
        # Convert image to base64 for Claude
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        
        # Initialize Claude client
        client = anthropic.Anthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY")  # Make sure to set this environment variable
        )




        prompt = """You are a character and person recognition assistant. Analyze the provided image and identify any characters or people present.

## Instructions

1. If the image contains a recognizable fictional character in any form, identify them by their character name
2. If the image contains a real person who is a public figure, identify them by name
3. If the image contains an unrecognizable or generic character/animal, describe what it is (e.g., "a cat", "a dog", "a person")
4. If the image contains an unknown person who is not a public figure, simply state "a person" or "unknown person"
5. If it is totally unrecognizable, identify as "unknown entity"

## Return Format

Return your response ONLY as a JSON object in this exact format: `{"name": "character or person name here"}`

## Examples

- If you see Garfield: `{"name": "Garfield"}`
- If you see James Bond: `{"name": "James Bond"}`
- If you see an arbitrary/unknown cat: `{"name": "a cat"}`
- If you see an unrecognizable person: `{"name": "a person"}`
- If you see unknown ghost: `{"name": "unknown entity"}`
- If you see something totally unrecognizable: `{"name": "unknown entity"}`


## Important

Provide ONLY the JSON output, no additional text or explanation."""
        
        # Call Claude Vision API
        message = client.messages.create(
            model="claude-sonnet-4-20250514",  # or claude-3-opus-20240229
            max_tokens=1024,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": img_b64
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ]
        )
        
        identification = message.content[0].text
        
        result_text = f"""{identification}"""
        
        return result_text
        
    except Exception as e:
        return f"Error in Claude vision face recognition: {str(e)}" 

@mcp.tool()
async def motion_detector(frames: list[str] | None = None, video_path: str | None = None, diff_threshold: float = 10.0) -> dict:
    """Detect motion from a list of base64 frames or a video file path.
    Returns average change percent and per-frame change. diff_threshold is percent (0-100).
    """
    arrs: list[np.ndarray] = []
    # Prefer frames if provided
    if frames and isinstance(frames, list) and len(frames) > 0:
        arrs = load_frames_from_base64_list(frames)
    elif video_path:
        arrs = _load_frames_from_video(video_path)
    else:
        return {"error": "provide either frames (list of base64 images) or video_path"}
    if len(arrs) < 2:
        return {"error": "need at least 2 frames after loading"}
    diffs = []
    for i in range(1, len(arrs)):
        a = arrs[i-1]
        b = arrs[i]
        # convert to grayscale
        a_g = np.dot(a[...,:3],[0.299,0.587,0.114]).astype(np.float32)
        b_g = np.dot(b[...,:3],[0.299,0.587,0.114]).astype(np.float32)
        # resize to min shape
        h = min(a_g.shape[0], b_g.shape[0])
        w = min(a_g.shape[1], b_g.shape[1])
        a_c = a_g[:h,:w]
        b_c = b_g[:h,:w]
        diff = np.abs(a_c - b_c)
        pct = float((diff > 25).mean() * 100.0)  # percent of pixels with noticeable change
        diffs.append(pct)
    avg = float(np.mean(diffs))
    motion = avg >= diff_threshold
    return {"motion": bool(motion), "avg_change_pct": avg, "frame_change_pct": diffs}

def draw_detections_on_image(image_path: str, face_boxes: list = None, object_boxes: list = None, output_path: str = "detected_output.jpg") -> str:
    """
    Draw bounding boxes around pre-detected faces and objects on an image.
    
    Args:
        image_path: Path to input image
        face_boxes: List of face bounding boxes [{"bbox": {"x": x, "y": y, "w": w, "h": h}, "score": score}, ...]
        object_boxes: List of object bounding boxes [{"box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}, "label": label, "confidence": conf}, ...]
        output_path: Path to save the output image
    
    Returns:
        Path to the output image with visualizations
    """
    if not OPENCV_AVAILABLE:
        return "Error: OpenCV not available"
    
    img = load_image_from_input(image_path)
    if img is None:
        return "Error: Could not load image"
    
    # Convert RGB to BGR for OpenCV
    bgr_img = img[:, :, ::-1].copy()
    
    # Draw face bounding boxes in green
    if face_boxes:
        for face in face_boxes:
            bbox = face.get("bbox", {})
            x, y, w, h = int(bbox.get("x", 0)), int(bbox.get("y", 0)), int(bbox.get("w", 0)), int(bbox.get("h", 0))
            score = face.get("score", 1.0)
            cv2.rectangle(bgr_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(bgr_img, f"Face: {score:.2f}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Draw object bounding boxes in red
    if object_boxes:
        for obj in object_boxes:
            box = obj.get("box", {})
            x1, y1, x2, y2 = int(box.get("x1", 0)), int(box.get("y1", 0)), int(box.get("x2", 0)), int(box.get("y2", 0))
            label = obj.get("label", "Object")
            confidence = obj.get("confidence", 0.0)
            cv2.rectangle(bgr_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(bgr_img, f"{label}: {confidence:.2f}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    # Save the result
    try:
        cv2.imwrite(output_path, bgr_img)
        print(f"Detection visualization saved to: {output_path}")
    except Exception as e:
        return f"Error saving image: {e}"

async def main():
    input_img = "me1.jpg"
    input_path = f"data/db/{input_img}"
    
    b64 = base64.b64encode(open(input_path, "rb").read()).decode("utf-8")
    #b64 = 'image:/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAHuAMgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD3+iiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigA'
    #print(b64)
    #result = face_recognizer(b64, threshold=0.6)
    result = face_detector(b64)
    print(result)
    
    # Draw bounding boxes on the image
    if result and 'faces' in result:
        for face in result['faces']:
            output_path = f"data/db/detected/{input_img}"
            draw_detections_on_image(
                image_path= input_path,
                face_boxes=result['faces'],
                output_path=output_path
            )
            print(result['faces'][0]['bbox'])
            result = face_recognizer(b64, result['faces'][0]['bbox'], threshold=0.6)
            print(result)


if __name__ == "__main__":
    #
    from dotenv import load_dotenv
    load_dotenv()
    mcp.run(transport = "stdio")

    #asyncio.run(main())
