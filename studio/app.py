"""나만의 AI 스튜디오 서버.

ComfyUI를 자식 프로세스로 실행하고, 한국어 웹 화면과 생성 API를 제공한다.
표준 라이브러리만 사용하며 이 PC(127.0.0.1)에서만 접속할 수 있다.
"""
import argparse
import json
import mimetypes
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORTABLE = ROOT / "ComfyUI_windows_portable"
STUDIO_PORT = 8189
COMFY_PORT = 8188
COMFY_URL = f"http://127.0.0.1:{COMFY_PORT}"
OUTPUT_SUBDIR = "studio"
MAX_BODY = 64 * 1024
MAX_SEED = 2**48
MEDIA_NAME = re.compile(r"^[\w\-]+\.(png|mp4)$", re.ASCII)

IMAGE_SIZES = {
    "3:4": (896, 1152),
    "9:16": (768, 1344),
    "1:1": (1024, 1024),
    "4:3": (1152, 896),
    "16:9": (1344, 768),
}
VIDEO_SIZES = {
    ("fast", "landscape"): (832, 480),
    ("fast", "portrait"): (480, 832),
    ("high", "landscape"): (1280, 704),
    ("high", "portrait"): (704, 1280),
}
VIDEO_FPS = 24
# Wan 2.2는 프레임 수가 4의 배수 + 1 이어야 한다.
VIDEO_FRAMES = {2: 49, 3: 73, 5: 121}

# "일상" 스타일: 영화 같은 조명/보정을 피하고 폰으로 찍은 느낌을 유도한다.
DAILY_IMAGE = (
    "Casual everyday snapshot taken on an ordinary smartphone. Natural available light, "
    "unposed candid moment, realistic skin texture with pores and small imperfections, "
    "true-to-life colors, deep focus, slightly imperfect framing, ordinary lived-in surroundings."
)
DAILY_VIDEO = (
    "Ordinary handheld smartphone video of everyday life. Natural available light, "
    "slight hand shake, realistic natural movement, true-to-life colors, deep focus."
)
# Wan 공식 템플릿의 품질용 네거티브 프롬프트
VIDEO_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)
DAILY_NEGATIVE = "cinematic lighting, film color grading, bokeh, 3D render, CGI, cartoon, plastic skin"


class UserError(Exception):
    """사용자에게 그대로 보여줄 수 있는 입력/실행 오류."""


def node(class_type, **inputs):
    """ComfyUI API 형식의 노드 하나를 만든다."""
    return {"class_type": class_type, "inputs": inputs}


def build_image_workflow(prompt, size, seed):
    """Z-Image Turbo 사진 생성 워크플로를 만든다."""
    width, height = size
    return {
        "unet": node("UNETLoader", unet_name="z_image_turbo_int8_convrot.safetensors", weight_dtype="default"),
        "clip": node("CLIPLoader", clip_name="qwen_3_4b_fp8_mixed.safetensors", type="lumina2", device="default"),
        "vae": node("VAELoader", vae_name="ae.safetensors"),
        "shift": node("ModelSamplingAuraFlow", model=["unet", 0], shift=3.0),
        "pos": node("CLIPTextEncode", clip=["clip", 0], text=prompt),
        "neg": node("ConditioningZeroOut", conditioning=["pos", 0]),
        "latent": node("EmptySD3LatentImage", width=width, height=height, batch_size=1),
        "sample": node(
            "KSampler", model=["shift", 0], positive=["pos", 0], negative=["neg", 0],
            latent_image=["latent", 0], seed=seed, steps=8, cfg=1.0,
            sampler_name="res_multistep", scheduler="simple", denoise=1.0,
        ),
        "decode": node("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "save": node("SaveImage", images=["decode", 0], filename_prefix=f"{OUTPUT_SUBDIR}/photo"),
    }


def build_video_workflow(prompt, negative, size, frames, seed, source=None):
    """Wan 2.2 5B 영상 생성 워크플로를 만든다.

    source에 갤러리 사진 파일명을 주면 그 사진을 첫 프레임으로 사용한다.
    """
    width, height = size
    workflow = {
        "unet": node("UNETLoader", unet_name="wan2.2_ti2v_5B_fp16.safetensors", weight_dtype="default"),
        "clip": node("CLIPLoader", clip_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan", device="default"),
        "vae": node("VAELoader", vae_name="wan2.2_vae.safetensors"),
        "shift": node("ModelSamplingSD3", model=["unet", 0], shift=8.0),
        "pos": node("CLIPTextEncode", clip=["clip", 0], text=prompt),
        "neg": node("CLIPTextEncode", clip=["clip", 0], text=negative),
        "latent": node(
            "Wan22ImageToVideoLatent", vae=["vae", 0], width=width, height=height,
            length=frames, batch_size=1,
        ),
        "sample": node(
            "KSampler", model=["shift", 0], positive=["pos", 0], negative=["neg", 0],
            latent_image=["latent", 0], seed=seed, steps=20, cfg=5.0,
            sampler_name="uni_pc", scheduler="simple", denoise=1.0,
        ),
        # 8GB VRAM에서 메모리 부족을 피하기 위해 영상은 타일 단위로 디코딩한다.
        "decode": node(
            "VAEDecodeTiled", samples=["sample", 0], vae=["vae", 0],
            tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8,
        ),
        "video": node("CreateVideo", images=["decode", 0], fps=float(VIDEO_FPS)),
        "save": node(
            "SaveVideo", video=["video", 0], filename_prefix=f"{OUTPUT_SUBDIR}/video",
            format="auto", codec="auto",
        ),
    }
    if source:
        workflow["source"] = node("LoadImage", image=f"{OUTPUT_SUBDIR}/{source} [output]")
        workflow["latent"]["inputs"]["start_image"] = ["source", 0]
    return workflow


def comfy_request(path, payload=None, timeout=30):
    """ComfyUI API를 호출하고 JSON 응답을 돌려준다. 본문이 없으면 None."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(COMFY_URL + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:1500]
        raise UserError(f"ComfyUI가 요청을 거부했습니다: {detail}") from error
    except OSError as error:
        raise UserError("AI 엔진에 연결할 수 없습니다. 아직 시작 중이거나 종료되었습니다.") from error
    return json.loads(body) if body.strip() else None


def choose(mapping, key, label):
    """허용된 선택지에서 값을 찾고, 없으면 UserError를 낸다."""
    try:
        return mapping[key]
    except (KeyError, TypeError):
        raise UserError(f"{label} 값이 올바르지 않습니다.") from None


def to_int(value, label, low, high):
    """정수로 변환하고 범위를 검사한다."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise UserError(f"{label}은(는) 숫자여야 합니다.") from None
    if not low <= number <= high:
        raise UserError(f"{label}은(는) {low}~{high} 사이여야 합니다.")
    return number


class Studio:
    """생성 요청, 상태 조회, 갤러리를 담당한다."""

    def __init__(self, output_dir):
        """output_dir: 결과 파일이 저장되는 폴더."""
        self.output_dir = output_dir

    def media_path(self, name):
        """갤러리 파일명을 검증해 실제 경로를 돌려준다. 없으면 None."""
        if not isinstance(name, str) or not MEDIA_NAME.match(name):
            return None
        path = self.output_dir / name
        return path if path.is_file() else None

    def generate(self, body):
        """요청 본문으로 작업을 등록하고 작업 목록(id, seed)을 돌려준다."""
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise UserError("프롬프트를 입력해 주세요.")
        prompt = prompt.strip()
        daily = body.get("style", "daily") == "daily"
        seed = body.get("seed")
        seed = random.randrange(MAX_SEED) if seed in (None, "") else to_int(seed, "시드", 0, MAX_SEED)

        kind = body.get("kind")
        if kind == "image":
            size = choose(IMAGE_SIZES, body.get("ratio"), "비율")
            count = to_int(body.get("count", 1), "장수", 1, 4)
            text = f"{prompt}\n\n{DAILY_IMAGE}" if daily else prompt
            jobs = [(seed + i, build_image_workflow(text, size, seed + i)) for i in range(count)]
        elif kind == "video":
            size = choose(VIDEO_SIZES, (body.get("quality"), body.get("orientation")), "화질/방향")
            frames = choose(VIDEO_FRAMES, to_int(body.get("seconds"), "길이", 1, 5), "길이")
            source = body.get("source") or None
            if source and (not self.media_path(source) or not source.endswith(".png")):
                raise UserError("시작 사진을 갤러리에서 찾을 수 없습니다.")
            text = f"{prompt}\n\n{DAILY_VIDEO}" if daily else prompt
            negative = f"{VIDEO_NEGATIVE}, {DAILY_NEGATIVE}" if daily else VIDEO_NEGATIVE
            jobs = [(seed, build_video_workflow(text, negative, size, frames, seed, source))]
        else:
            raise UserError("생성 종류가 올바르지 않습니다.")

        result = []
        for job_seed, workflow in jobs:
            response = comfy_request("/prompt", {"prompt": workflow, "client_id": "my-ai-studio"})
            result.append({"id": response["prompt_id"], "seed": job_seed})
        return {"jobs": result}

    def status(self, job_id):
        """작업 상태(waiting/running/done/error/cancelled)를 돌려준다."""
        # 대기열을 먼저 본다. 반대 순서면 조회 사이에 끝난 작업을 놓칠 수 있다.
        queue = comfy_request("/queue")
        for state, key in (("running", "queue_running"), ("waiting", "queue_pending")):
            if any(item[1] == job_id for item in queue.get(key, [])):
                return {"state": state}
        entry = (comfy_request(f"/history/{urllib.parse.quote(job_id, safe='')}") or {}).get(job_id)
        if entry is None:
            return {"state": "cancelled"}
        for name, detail in (entry.get("status") or {}).get("messages", []):
            if name == "execution_interrupted":
                return {"state": "cancelled"}
            if name == "execution_error":
                return {"state": "error", "message": self.explain(detail)}
        files = [
            item["filename"]
            for output in entry.get("outputs", {}).values()
            for item in output.get("images", [])
            if item.get("subfolder") == OUTPUT_SUBDIR
        ]
        return {"state": "done", "files": files}

    @staticmethod
    def explain(detail):
        """ComfyUI 실행 오류를 사용자용 문장으로 바꾼다."""
        message = str(detail.get("exception_message", "")).strip()
        if "OutOfMemory" in str(detail.get("exception_type", "")) or "out of memory" in message.lower():
            return "GPU 메모리가 부족합니다. 게임/브라우저를 닫거나 화질·길이를 낮춰 주세요."
        return message or "알 수 없는 오류입니다. 검은 창의 로그를 확인해 주세요."

    @staticmethod
    def cancel():
        """대기 중인 작업을 비우고 실행 중인 작업을 중단한다."""
        comfy_request("/queue", {"clear": True})
        comfy_request("/interrupt", {})
        return {"ok": True}

    def gallery(self):
        """최근 결과 파일 100개를 최신순으로 돌려준다."""
        if not self.output_dir.is_dir():
            return {"files": []}
        files = [p for p in self.output_dir.iterdir() if MEDIA_NAME.match(p.name)]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return {"files": [p.name for p in files[:100]]}

    @staticmethod
    def health():
        """AI 엔진 준비 여부와 GPU 이름을 돌려준다."""
        try:
            stats = comfy_request("/system_stats", timeout=3)
        except UserError:
            return {"ready": False}
        devices = stats.get("devices") or [{}]
        return {"ready": True, "device": devices[0].get("name", "")}


class Handler(BaseHTTPRequestHandler):
    """웹 화면과 API 요청을 처리한다."""

    studio = None
    allowed_hosts = {f"127.0.0.1:{STUDIO_PORT}", f"localhost:{STUDIO_PORT}"}

    def log_message(self, *args):
        """폴링 로그로 콘솔이 넘치지 않도록 접근 로그를 끈다."""

    def send_json(self, data, code=200):
        """JSON 응답을 보낸다."""
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path, content_type):
        """파일을 보낸다. 영상 탐색을 위해 단일 Range 요청을 지원한다."""
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        match = re.match(r"^bytes=(\d+)-(\d*)$", self.headers.get("Range", ""))
        if match:
            first = int(match[1])
            last = min(int(match[2]), size - 1) if match[2] else size - 1
            if first <= last:
                start, end, code = first, last, 206
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as file:
            file.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = file.read(min(1 << 20, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def dispatch(self, action):
        """공통 보안 검사와 예외 처리를 적용해 요청을 실행한다."""
        try:
            # 외부 사이트가 DNS 리바인딩으로 접근하는 것을 막는다.
            if self.headers.get("Host") not in self.allowed_hosts:
                self.send_json({"error": "허용되지 않은 접근입니다."}, 403)
                return
            action()
        except UserError as error:
            self.send_json({"error": str(error)}, 400)
        except (ConnectionError, TimeoutError):
            pass  # 브라우저가 먼저 연결을 끊은 경우

    def do_GET(self):
        """GET 요청을 처리한다."""
        self.dispatch(self.handle_get)

    def do_POST(self):
        """POST 요청을 처리한다."""
        self.dispatch(self.handle_post)

    def handle_get(self):
        """화면, 상태, 갤러리, 결과 파일을 제공한다."""
        url = urllib.parse.urlsplit(self.path)
        if url.path == "/":
            self.send_file(Path(__file__).with_name("index.html"), "text/html; charset=utf-8")
        elif url.path == "/api/health":
            self.send_json(self.studio.health())
        elif url.path == "/api/gallery":
            self.send_json(self.studio.gallery())
        elif url.path == "/api/status":
            job_id = urllib.parse.parse_qs(url.query).get("id", [""])[0]
            if not job_id:
                raise UserError("작업 번호가 없습니다.")
            self.send_json(self.studio.status(job_id))
        elif url.path.startswith("/media/"):
            path = self.studio.media_path(url.path[len("/media/"):])
            if path:
                self.send_file(path, mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            else:
                self.send_json({"error": "파일이 없습니다."}, 404)
        else:
            self.send_json({"error": "없는 주소입니다."}, 404)

    def handle_post(self):
        """생성과 취소 요청을 처리한다."""
        # JSON만 허용하면 다른 사이트의 단순 폼 요청이 차단된다.
        if self.headers.get_content_type() != "application/json":
            raise UserError("JSON 요청만 허용합니다.")
        length = to_int(self.headers.get("Content-Length"), "요청 크기", 0, MAX_BODY)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            raise UserError("요청 형식이 올바르지 않습니다.") from None
        if not isinstance(body, dict):
            raise UserError("요청 형식이 올바르지 않습니다.")
        if self.path == "/api/generate":
            self.send_json(self.studio.generate(body))
        elif self.path == "/api/cancel":
            self.send_json(self.studio.cancel())
        else:
            self.send_json({"error": "없는 주소입니다."}, 404)


def watch_engine(engine, server):
    """AI 엔진이 예기치 않게 종료되면 웹 서버도 함께 종료한다."""
    engine.wait()
    print(f"\n[알림] AI 엔진이 종료되었습니다 (코드 {engine.returncode}).")
    server.shutdown()


def open_when_ready(url):
    """AI 엔진이 준비되면 브라우저를 연다."""
    while not Studio.health()["ready"]:
        time.sleep(1)
    print(f"\n준비 완료: {url}  (종료하려면 이 창에서 Ctrl+C)")
    webbrowser.open(url)


def main():
    """옵션을 읽고 AI 엔진과 웹 서버를 실행한다."""
    parser = argparse.ArgumentParser(description="나만의 AI 스튜디오")
    parser.add_argument("--comfy-dir", type=Path, default=PORTABLE / "ComfyUI")
    parser.add_argument("--python", default=str(PORTABLE / "python_embeded" / "python.exe"))
    parser.add_argument("--cpu", action="store_true", help="GPU 없이 실행(점검용)")
    parser.add_argument("--no-browser", action="store_true", help="브라우저를 자동으로 열지 않음")
    args = parser.parse_args()

    if not (args.comfy_dir / "main.py").is_file() or not shutil.which(args.python):
        sys.exit("ComfyUI가 없습니다. install.bat을 먼저 실행해 주세요.")
    if Studio.health()["ready"]:
        sys.exit(f"{COMFY_PORT} 포트에서 ComfyUI가 이미 실행 중입니다. 종료한 뒤 다시 실행해 주세요.")

    Handler.studio = Studio(args.comfy_dir / "output" / OUTPUT_SUBDIR)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", STUDIO_PORT), Handler)
    except OSError:
        sys.exit(f"{STUDIO_PORT} 포트를 사용할 수 없습니다. 이미 실행 중인지 확인해 주세요.")

    command = [
        args.python, "-s", str(args.comfy_dir / "main.py"),
        "--listen", "127.0.0.1", "--port", str(COMFY_PORT),
        "--disable-auto-launch", "--disable-api-nodes",
    ]
    if args.cpu:
        command.append("--cpu")
    engine = subprocess.Popen(command, cwd=args.comfy_dir)
    threading.Thread(target=watch_engine, args=(engine, server), daemon=True).start()
    if not args.no_browser:
        url = f"http://127.0.0.1:{STUDIO_PORT}"
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n종료합니다.")
    finally:
        server.server_close()
        if engine.poll() is None:
            engine.terminate()


if __name__ == "__main__":
    main()
