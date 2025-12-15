import argparse
import cv2
import numpy as np
import tensorflow as tf
import time
import threading
import socket
import os
import requests
import tempfile
from typing import Tuple, List, Optional
from collections import deque, defaultdict
from flask import Flask, Response, render_template
from picamera2 import Picamera2
from queue import Queue

output_frame = None
lock = threading.Lock()
app = Flask(__name__)
frame_queue = Queue(maxsize=1)
result_queue = Queue(maxsize=1)

EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16)
]
BOT_TOKEN = "8236340777:AAGJ7gXa5nOlGdlcEjSiEehy_t2-ko7zKZA"
CHAT_ID = "-1003041381187"
API_URL = f"https://api.telegram.org/bot{BOT_TOKEN}"
MIN_INTERVAL_SEC = 30.0

def get_ip_address():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip

def letterbox(img, size):
    h, w = img.shape[:2]; scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    return cv2.copyMakeBorder(resized, top, size - nh - top, left, size - nw - left, cv2.BORDER_CONSTANT), scale, left, top

def preprocess(frame, in_dtype, size):
    letterboxed, scale, pad_l, pad_t = letterbox(frame, size)
    inp = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB).astype(in_dtype)
    if in_dtype == np.float32: inp /= 255.0
    inp = inp[None, ...]; return inp, scale, pad_l, pad_t

def draw_person(frame, kps, bbox, score, pid, status_msg, kp_thr):
    x1, y1, x2, y2 = bbox
    color = (0, 255, 0)
    if "FALL" in status_msg or "OBSERVING" in status_msg: color = (0, 0, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"P{pid}:{score:.2f}"
    cv2.putText(frame, label, (x1, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(frame, status_msg, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    pts = {i: (int(x), int(y)) for i, (y, x, s) in enumerate(kps) if s >= kp_thr}
    for a, b in EDGES:
        if a in pts and b in pts: cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)

class FallDetectorAdvanced:
    def __init__(self, accel_threshold: float = 100.0, velocity_threshold: float = 80.0, impact_threshold: float = 50.0, ratio_threshold: float = 1.35, angle_threshold: float = 65.0, kp_confidence_threshold: float = 0.3, sequence_duration: float = 0.8):
        self.accel_threshold = accel_threshold; self.velocity_threshold = velocity_threshold; self.impact_threshold = impact_threshold
        self.ratio_threshold = ratio_threshold; self.angle_threshold = angle_threshold; self.kp_confidence_threshold = kp_confidence_threshold
        self.sequence_duration = sequence_duration; self.torso_history = defaultdict(lambda: deque(maxlen=20))
        self.fall_candidate_timestamp = defaultdict(float); self.seq_state = defaultdict(lambda: {"stage": 0, "stage_times": []})
        self.BODY_PARTS = {"머리": [0,1,2,3,4], "어깨": [5,6], "고관절": [11,12]}; self.SAFE_ORDER = ["고관절", "어깨", "머리"]
    @staticmethod
    def _mean_valid(kps, idxs, kp_thr):
        pts = [kps[i][:2] for i in idxs if kps[i][2] >= kp_thr]; return np.mean(np.array(pts), axis=0) if pts else None
    def _determine_impact_part(self, kps_norm: np.ndarray) -> str:
        lowest_part, max_y = "Unknown", -1.0
        for part_name, idxs in self.BODY_PARTS.items():
            part_center = self._mean_valid(kps_norm, idxs, self.kp_confidence_threshold)
            if part_center is not None and part_center[0] > max_y: max_y, lowest_part = part_center[0], part_name
        return lowest_part
    def _reset_seq(self, pid: int): self.seq_state[pid] = {"stage": 0, "stage_times": []}
    def _advance_safe_stage(self, pid: int, lowest_part: str, now_t: float):
        state = self.seq_state[pid]
        expected = self.SAFE_ORDER[state["stage"]] if state["stage"] < 3 else None
        if lowest_part == expected: state["stage_times"].append(now_t); state["stage"] += 1
    def _is_safe_sequence_done(self, pid: int) -> bool: return self.seq_state[pid]["stage"] >= 3
    def _check_down_pose(self, kps_norm, bbox_orig) -> Tuple[bool, str]:
        x1, y1, x2, y2 = bbox_orig; w, h = abs(x2 - x1), abs(y2 - y1)
        if h > 0 and (w / h) > self.ratio_threshold: return True, "BBox Ratio"
        shoulder = self._mean_valid(kps_norm, [5, 6], self.kp_confidence_threshold)
        hip = self._mean_valid(kps_norm, [11, 12], self.kp_confidence_threshold)
        if shoulder is not None and hip is not None:
            dy, dx = hip[0] - shoulder[0], hip[1] - shoulder[1]
            if np.degrees(np.arctan2(abs(dx), abs(dy))) > self.angle_threshold: return True, "Torso Angle"
        return False, "Normal Pose"
    def check_initial_fall(self, pid: int, kps_norm: np.ndarray, bbox_orig: List[int], t: float, frame_h: int) -> Tuple[bool, str, str]:
        torso = self._mean_valid(kps_norm, [5, 6, 11, 12], self.kp_confidence_threshold)
        if torso is None: return False, "Torso not detected", ""
        cy_px, velo_px, accel_px = torso[0] * frame_h, 0.0, 0.0
        if len(self.torso_history[pid]) > 1:
            prev_t, prev_y, _ = self.torso_history[pid][-1]; dt = t - prev_t
            if dt > 0: velo_px = (cy_px - prev_y) / dt
        self.torso_history[pid].append((t, cy_px, velo_px))
        if len(self.torso_history[pid]) > 2:
            prev_t, _, prev_velo = self.torso_history[pid][-2]; dt = t - prev_t
            if dt > 0: accel_px = (velo_px - prev_velo) / dt
        status = f"Normal. V:{velo_px:.0f}, A:{accel_px:.0f}"
        if (accel_px > self.accel_threshold and velo_px > self.velocity_threshold and self.fall_candidate_timestamp[pid] == 0):
            self.fall_candidate_timestamp[pid] = t; self._reset_seq(pid)
            status = f"Candidate start! V:{velo_px:.0f}, A:{accel_px:.0f}"
        if self.fall_candidate_timestamp[pid] > 0:
            lowest_part = self._determine_impact_part(kps_norm)
            if lowest_part != "Unknown": self._advance_safe_stage(pid, lowest_part, t)
            elapsed = t - self.fall_candidate_timestamp[pid]
            if elapsed < self.sequence_duration:
                status = f"Checking... ({self.SAFE_ORDER[min(self.seq_state[pid]['stage'], 2)]})"
            else:
                safe_done = self._is_safe_sequence_done(pid)
                is_impact = abs(velo_px) < self.impact_threshold
                is_down, pose_type = self._check_down_pose(kps_norm, bbox_orig)
                self.fall_candidate_timestamp[pid] = 0
                if not safe_done and is_impact and is_down: return True, f"FALL ({pose_type})", self._determine_impact_part(kps_norm)
                status = "Recovered" if not safe_done else "Lying (Normal)"
        return False, status, ""

class AlertManager:
    def __init__(self, pre_buffer_size: int, post_duration_sec: float, fps: float):
        self.pre_buffer = deque(maxlen=pre_buffer_size)
        self.post_duration_frames = int(post_duration_sec * fps)
        self.last_sent_ts = 0.0
        self.is_sending = False
    def add_frame(self, frame: np.ndarray):
        self.pre_buffer.append(frame)
    def _save_clip(self, pre_frames: List[np.ndarray], post_frames: List[np.ndarray], fps: float) -> str:
        if not pre_frames and not post_frames: return ""
        h, w = (pre_frames or post_frames)[0].shape[:2]
        try:
            tmp_fd, tmp_path = tempfile.mkstemp(suffix=".mp4", prefix="fall_"); os.close(tmp_fd)
            vw = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not vw.isOpened(): return ""
            for f in pre_frames: vw.write(f)
            for f in post_frames: vw.write(f)
            vw.release(); return tmp_path
        except Exception as e:
            print(f"[ClipSave] 클립 저장 실패: {e}"); return ""
    def _send_alert_task(self, alert_level: int, impact_part_info: str, frame_capture_func):
        self.is_sending = True
        try:
            if alert_level == 3:
                self._tg_send_message("🚨 [위험] 사용자가 계속 쓰러져 있습니다! 확인이 필요합니다. 🚨")
            else:
                post_frames = [f for _ in range(self.post_duration_frames) if (f := frame_capture_func()) is not None]
                clip_path = self._save_clip(list(self.pre_buffer), post_frames, 30.0)
                if clip_path:
                    msg = (f"⚠️ [주의] 사용자가 쓰러져 있습니다. ⚠️\n\n- 최종 충격 부위 (추정): {impact_part_info or '알 수 없음'}" if alert_level == 2 else f"낙상을 감지했습니다!\n- 충격 부위 (추정): {impact_part_info or '알 수 없음'}\n")
                    self._tg_send_message(msg)
                    self._tg_send_video(clip_path, caption="낙상 감지")
                    try: os.remove(clip_path)
                    except Exception as e: print(f"[ClipSave] 임시 파일 삭제 실패: {e}")
            self.last_sent_ts = time.time()
        finally:
            self.is_sending = False
    def trigger_alert(self, alert_level: int, impact_part_info: str, frame_capture_func):
        now = time.time()
        cooldown = MIN_INTERVAL_SEC if alert_level < 3 else 10.0
        if not self.is_sending and (now - self.last_sent_ts >= cooldown):
            alert_thread = threading.Thread(target=self._send_alert_task, args=(alert_level, impact_part_info, frame_capture_func))
            alert_thread.start()
    def _tg_send_message(self, text: str):
        try: requests.post(f"{API_URL}/sendMessage", data={"chat_id": CHAT_ID, "text": text}, timeout=10)
        except Exception: pass
    def _tg_send_video(self, video_path: str, caption: str = ""):
        try:
            with open(video_path, "rb") as f:
                requests.post(f"{API_URL}/sendVideo", data={"chat_id": CHAT_ID, "caption": caption}, files={"video": f}, timeout=180)
        except Exception: pass

class CameraThread(threading.Thread):
    def __init__(self, picam2):
        super().__init__()
        self.picam2 = picam2
        self.stopped = threading.Event()

    def run(self):
        while not self.stopped.is_set():
            frame = self.picam2.capture_array()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            if not frame_queue.full():
                frame_queue.put(frame)

    def stop(self):
        self.stopped.set()

class InferenceThread(threading.Thread):
    def __init__(self, interpreter, args, picam2):
        super().__init__()
        self.interpreter = interpreter
        self.args = args
        self.picam2 = picam2
        self.stopped = threading.Event()
        self.detector = FallDetectorAdvanced(kp_confidence_threshold=args.kp)
        self.alert_manager = AlertManager(pre_buffer_size=int(args.pre * 30.0), post_duration_sec=args.post, fps=30.0)

        self.is_in_observation = defaultdict(bool)
        self.observation_start_time = defaultdict(float)
        self.is_in_persistent_fall = defaultdict(bool)
        self.recovery_timer_start = defaultdict(float)
        self.last_known_impact_part = defaultdict(str)
        self.last_known_fall_type = defaultdict(str)
        self.last_repeating_alert_time = defaultdict(float)

    def run(self):
        in_det, out_det = self.interpreter.get_input_details()[0], self.interpreter.get_output_details()[0]

        while not self.stopped.is_set():
            try:
                frame = frame_queue.get(timeout=1)
            except Exception:
                continue

            self.alert_manager.add_frame(frame.copy())
            h, w = frame.shape[:2]
            timestamp = time.time()

            inp, scale, pad_l, pad_t = preprocess(frame, in_det["dtype"], self.args.size)
            self.interpreter.set_tensor(in_det["index"], inp)
            self.interpreter.invoke()
            out = self.interpreter.get_tensor(out_det["index"])[0]

            persons = [p for p in out if p[55] >= self.args.person]
            for pid, p_data in enumerate(persons):
                kps_norm = p_data[:51].reshape(17, 3); bbox_norm = p_data[51:55]
                bbox_orig = [int((bbox_norm[1]*self.args.size-pad_l)/scale), int((bbox_norm[0]*self.args.size-pad_t)/scale), int((bbox_norm[3]*self.args.size-pad_l)/scale), int((bbox_norm[2]*self.args.size-pad_t)/scale)]
                kps_orig = np.zeros_like(kps_norm)
                kps_orig[:, 0] = (kps_norm[:, 0] * self.args.size - pad_t) / scale; kps_orig[:, 1] = (kps_norm[:, 1] * self.args.size - pad_l) / scale; kps_orig[:, 2] = kps_norm[:, 2]

                is_down_now, pose_type_now = self.detector._check_down_pose(kps_norm, bbox_orig)
                status_msg = ""

                if self.is_in_persistent_fall[pid]:
                    if not is_down_now:
                        if self.recovery_timer_start[pid] == 0: self.recovery_timer_start[pid] = timestamp
                        elif timestamp - self.recovery_timer_start[pid] > 5.0:
                            self.is_in_persistent_fall[pid] = False; self.recovery_timer_start[pid] = 0; self.last_repeating_alert_time[pid] = 0; status_msg = "Recovered"
                            self.alert_manager._tg_send_message("사용자가 낙상에서 회복했습니다.")
                        else: status_msg = "FALL (Recovering?)"
                    else:
                        self.recovery_timer_start[pid] = 0
                        status_msg = "FALL"
                        if timestamp - self.last_repeating_alert_time[pid] > 60.0:
                            self.alert_manager.trigger_alert(3, "", lambda: cv2.cvtColor(self.picam2.capture_array(), cv2.COLOR_RGB2BGR)); self.last_repeating_alert_time[pid] = timestamp
                elif self.is_in_observation[pid]:
                    elapsed = timestamp - self.observation_start_time[pid]
                    if not is_down_now:
                        if self.recovery_timer_start[pid] == 0: self.recovery_timer_start[pid] = timestamp
                        elif timestamp - self.recovery_timer_start[pid] > 5.0:
                            self.is_in_observation[pid], self.recovery_timer_start[pid] = False, 0
                            self.alert_manager._tg_send_message("사용자가 낙상에서 회복했습니다.")
                    else: self.recovery_timer_start[pid] = 0
                    remaining_time = 180 - elapsed; status_msg = f"OBSERVING ({int(remaining_time)}s left)"
                    if self.is_in_observation[pid] and elapsed > 180.0:
                        self.is_in_observation[pid] = False
                        if is_down_now:
                            self.is_in_persistent_fall[pid] = True; self.last_known_fall_type[pid] = pose_type_now; self.last_repeating_alert_time[pid] = timestamp
                            self.alert_manager.trigger_alert(2, self.last_known_impact_part[pid], lambda: cv2.cvtColor(self.picam2.capture_array(), cv2.COLOR_RGB2BGR))
                else:
                    is_initial_fall, status_msg, impact_part = self.detector.check_initial_fall(pid, kps_norm, bbox_orig, timestamp, h)
                    if is_initial_fall:
                        status_msg = "FALL"
                        self.is_in_observation[pid] = True; self.observation_start_time[pid] = timestamp; self.last_known_impact_part[pid] = impact_part
                        self.alert_manager.trigger_alert(1, impact_part, lambda: cv2.cvtColor(self.picam2.capture_array(), cv2.COLOR_RGB2BGR))

                draw_person(frame, kps_orig, bbox_orig, p_data[55], pid, status_msg, self.args.kp)

            if not result_queue.full():
                result_queue.put(frame)

    def stop(self):
        self.stopped.set()

def generate_frames():
    global output_frame
    while True:
        with lock:
            if output_frame is None: time.sleep(0.01); continue
            (flag, encoded_image) = cv2.imencode(".jpg", output_frame)
            if not flag: continue
        yield(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + bytearray(encoded_image) + b'\r\n')

@app.route("/")
def index():
    current_ip = get_ip_address()
    return render_template('index.html', ip_address=current_ip)

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model", type=str, default="model/multipose.tflite", help="MoveNet TFLite 모델 경로")
    ap.add_argument("--size", type=int, default=256, help="모델 입력 이미지 크기")
    ap.add_argument("--kp", type=float, default=0.3, help="키포인트 신뢰도 임계값")
    ap.add_argument("--person", type=float, default=0.3, help="사람 신뢰도 임계값")
    ap.add_argument("--pre", type=float, default=10, help="낙상 이전 녹화 시간(초)")
    ap.add_argument("--post", type=float, default=5, help="낙상 이후 녹화 시간(초)")
    args = ap.parse_args()

    interpreter = tf.lite.Interpreter(model_path=str(args.model), num_threads=4)
    try:
        input_details = interpreter.get_input_details()
        interpreter.resize_tensor_input(input_details[0]['index'], (1, args.size, args.size, 3))
    except Exception as e:
        print(f"ERROR: 모델 입력 크기 재설정 실패: {e}"); exit()
    interpreter.allocate_tensors()

    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration(main={"size": (640, 480)}))
    picam2.start()
    print("INFO: 라즈베리파이 카메라를 사용합니다.")

    host_ip = get_ip_address()
    print("="*50); print(f" * 웹 스트리밍 서버 시작: http://{host_ip}:8080"); print("="*50)
    flask_thread = threading.Thread(target=app.run, kwargs={'host':'0.0.0.0', 'port': 8080, 'debug': False})
    flask_thread.daemon = True
    flask_thread.start()

    camera_thread = CameraThread(picam2)
    inference_thread = InferenceThread(interpreter, args, picam2)
    camera_thread.start()
    inference_thread.start()

    try:
        while True:
            processed_frame = result_queue.get()
            with lock:
                output_frame = processed_frame.copy()

            cv2.imshow("Fall Detection Streaming", processed_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except (KeyboardInterrupt, SystemExit):
        print("\n프로그램 종료 중...")
    finally:
        camera_thread.stop()
        inference_thread.stop()
        camera_thread.join()
        inference_thread.join()
        picam2.stop()
        cv2.destroyAllWindows()