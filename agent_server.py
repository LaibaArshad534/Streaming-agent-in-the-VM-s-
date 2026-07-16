import asyncio, json, cv2, numpy as np, mss, pyautogui
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame
from aiohttp import web
import threading
import queue

# =============================================
# SETUP
# =============================================
sct = mss.mss()
mon = sct.monitors[1]
W, H = mon["width"], mon["height"]

# Disable ALL pyautogui delays for instant input response
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

print(f"[agent_server] Screen resolution: {W}x{H}")

# =============================================
# INPUT QUEUE
# Single dedicated thread processes all input
# — no thread-per-event overhead, no delays
# =============================================
input_queue = queue.Queue()

def input_worker():
    """
    Single thread that processes ALL mouse and keyboard events.
    Using a queue means zero thread creation overhead per event.
    """
    while True:
        try:
            d = input_queue.get(timeout=1)
            _handle_input(d)
        except queue.Empty:
            continue
        except Exception:
            pass

def _handle_input(d):
    try:
        if d["type"] == "mouse":
            # Use the ACTUAL screen resolution (W, H) for coordinate mapping
            # The browser sends normalized coords (0.0 to 1.0)
            x = int(d["x"] * W)
            y = int(d["y"] * H)
            act = d.get("act", "")
            btn = d.get("btn", "left")

            pyautogui.moveTo(x, y, _pause=False)

            if act == "down":
                pyautogui.mouseDown(button=btn, _pause=False)
            elif act == "up":
                pyautogui.mouseUp(button=btn, _pause=False)
            elif act == "dblclick":
                pyautogui.doubleClick(x, y, _pause=False)
            elif act == "scroll":
                delta = int(d.get("delta", 0))
                pyautogui.scroll(-delta, x=x, y=y, _pause=False)

        elif d["type"] == "key":
            raw = d.get("k", "")
            act = d.get("act", "")
            k   = map_key(raw)
            if not k:
                return
            if act == "down":
                pyautogui.keyDown(k, _pause=False)
            elif act == "up":
                pyautogui.keyUp(k, _pause=False)

    except Exception:
        pass


# =============================================
# FULL KEY MAPPING
# =============================================
KEY_MAP = {
    "control":      "ctrl",
    "alt":          "alt",
    "shift":        "shift",
    "meta":         "win",
    "os":           "win",
    "arrowleft":    "left",
    "arrowright":   "right",
    "arrowup":      "up",
    "arrowdown":    "down",
    "home":         "home",
    "end":          "end",
    "pageup":       "pageup",
    "pagedown":     "pagedown",
    "enter":        "enter",
    "backspace":    "backspace",
    "delete":       "delete",
    "tab":          "tab",
    "escape":       "esc",
    "insert":       "insert",
    "capslock":     "capslock",
    "numlock":      "numlock",
    "scrolllock":   "scrolllock",
    "f1":  "f1",  "f2":  "f2",  "f3":  "f3",  "f4":  "f4",
    "f5":  "f5",  "f6":  "f6",  "f7":  "f7",  "f8":  "f8",
    "f9":  "f9",  "f10": "f10", "f11": "f11", "f12": "f12",
    " ":            "space",
    "printscreen":  "printscreen",
    "pause":        "pause",
}

def map_key(raw_key):
    return KEY_MAP.get(raw_key.lower(), raw_key.lower())


# =============================================
# HIGH QUALITY VIDEO STREAM TRACK
# =============================================
class HighQualityStreamTrack(VideoStreamTrack):

    _FPS = 30

    async def recv(self):
        pts, time_base = await self.next_timestamp()

        # Capture screen at full native resolution
        img   = np.array(sct.grab(mon))
        frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        # Sharpen — no blur, preserves crispness
        kernel = np.array([[ 0, -1,  0],
                           [-1,  5, -1],
                           [ 0, -1,  0]], dtype=np.float32)
        frame = cv2.filter2D(frame, -1, kernel)

        vf           = VideoFrame.from_ndarray(frame, format="bgr24")
        vf.pts       = pts
        vf.time_base = time_base
        return vf


# =============================================
# WebRTC OFFER HANDLER
# =============================================
async def handle_offer(request):
    headers = {
        "Access-Control-Allow-Origin":  "*",
        "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
    }

    if request.method == "OPTIONS":
        return web.Response(status=200, headers=headers)

    params = await request.json()
    pc     = RTCPeerConnection()

    pc.addTrack(HighQualityStreamTrack())

    @pc.on("datachannel")
    def on_datachannel(channel):
        @channel.on("message")
        def on_message(msg):
            try:
                d = json.loads(msg)
                input_queue.put_nowait(d)   # non-blocking, instant#store event in queue instantly for fast processing  
            except Exception:
                pass

    await pc.setRemoteDescription(
        RTCSessionDescription(sdp=params["sdp"], type=params["type"])
    )
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return web.json_response(
        {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type},
        headers=headers,
    )


# =============================================
# APP
# =============================================
app = web.Application()
app.router.add_post("/offer",    handle_offer)
app.router.add_options("/offer", handle_offer)

if __name__ == "__main__":
    # Start the single input worker thread
    t = threading.Thread(target=input_worker, daemon=True)
    t.start()

    print(f"[agent_server] Starting on 0.0.0.0:8765  |  Screen: {W}x{H}  |  Target FPS: {HighQualityStreamTrack._FPS}")
    web.run_app(app, host="0.0.0.0", port=8765),