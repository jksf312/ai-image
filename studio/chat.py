"""대화 기능: llama.cpp 서버로 Qwen3.5-9B를 실행하고 답변을 글자 단위로 전달한다."""
import http.client
import json
import os
import secrets
import socket
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "engine_chat" / "llama-server.exe"
MODEL_NAME = "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive"
MODEL = ROOT / "models" / MODEL_NAME / f"{MODEL_NAME}-Q4_K_M.gguf"
LOG = ROOT / "chat.log"

CONTEXT_TOKENS = 8192
MAX_ANSWER_TOKENS = 1500
# 한국어는 대략 한 글자가 한 토큰 이하라서, 답변 몫을 남기고 대화 내용을 이 길이로 제한한다.
MAX_HISTORY_CHARS = 6000
START_TIMEOUT = 300
# 이 시간 동안 대화가 없으면 엔진이 모델을 메모리에서 내린다. 다음 질문 때 자동으로 다시 올린다.
IDLE_SECONDS = 600

SYSTEM_PROMPTS = {
    "chat": (
        "당신은 사용자의 PC에서 실행되는 도우미입니다. 사용자가 쓴 언어로 간결하게 답하세요. "
        "마크다운 기호 없이 일반 글로 쓰세요. 확실하지 않으면 모른다고 말하세요. "
        "인터넷 검색은 할 수 없습니다. "
        "특별히 길게 써 달라고 하지 않으면 다섯 문장 안으로 답하고, 목록은 다섯 개를 넘기지 마세요."
    ),
    "prompt": (
        "당신은 사진 생성 AI의 프롬프트 편집자입니다. 사용자가 준 장면을 한국어 2~4문장으로 구체적으로 다시 쓰세요. "
        "사용자가 말한 인물, 물건, 장소, 행동은 바꾸거나 빼지 마세요. "
        "빠진 정보만 채우세요: 인물의 나이대와 옷차림, 하고 있는 행동, 장소와 주변 물건, 시간대와 빛. "
        "눈에 보이는 것만 쓰고 감정 해설이나 비유는 쓰지 마세요. 설명 없이 완성된 프롬프트만 출력하세요."
    ),
    "video": (
        "당신은 영상 생성 AI의 프롬프트 편집자입니다. 사용자가 준 장면을 한국어 2~3문장으로 구체적으로 다시 쓰세요. "
        "사용자가 말한 인물, 물건, 장소, 행동은 바꾸거나 빼지 마세요. "
        "몇 초짜리 영상이므로 한 가지 동작이 어떻게 이어지는지를 중심으로 쓰고, 배경의 작은 움직임을 하나만 더하세요. "
        "눈에 보이는 것만 쓰세요. 설명 없이 완성된 프롬프트만 출력하세요."
    ),
}


class ChatError(Exception):
    """사용자에게 그대로 보여줄 수 있는 대화 오류."""


def installed():
    """대화 엔진과 모델 파일이 모두 있는지 확인한다."""
    return ENGINE.is_file() and MODEL.is_file()


def build_messages(history, mode):
    """대화 기록을 검사하고, 오래된 내용을 잘라 모델에 보낼 메시지 목록을 만든다."""
    if not isinstance(mode, str) or mode not in SYSTEM_PROMPTS:
        raise ChatError("대화 종류가 올바르지 않습니다.")
    if not isinstance(history, list) or not history:
        raise ChatError("내용을 입력해 주세요.")
    for index, item in enumerate(history):
        # 마지막이 user이고 user와 assistant가 번갈아 나와야 한다.
        role = "user" if (len(history) - index) % 2 else "assistant"
        if not isinstance(item, dict) or item.get("role") != role or not isinstance(item.get("content"), str):
            raise ChatError("대화 형식이 올바르지 않습니다.")
    if not history[-1]["content"].strip():
        raise ChatError("내용을 입력해 주세요.")
    if len(history[-1]["content"]) > MAX_HISTORY_CHARS:
        raise ChatError(f"한 번에 {MAX_HISTORY_CHARS}자까지 보낼 수 있습니다.")

    start, total = len(history) - 1, len(history[-1]["content"])
    # 질문과 답변을 한 쌍으로 묶어 최근 것부터 넣는다.
    while start >= 2:
        total += len(history[start - 1]["content"]) + len(history[start - 2]["content"])
        if total > MAX_HISTORY_CHARS:
            break
        start -= 2
    messages = [{"role": item["role"], "content": item["content"]} for item in history[start:]]
    return [{"role": "system", "content": SYSTEM_PROMPTS[mode]}, *messages]


class Chat:
    """대화 엔진의 실행과 종료, 답변 생성을 담당한다."""

    def __init__(self):
        """엔진은 첫 질문을 받을 때 실행한다."""
        # 사진과 대화 모델을 함께 올릴 메모리가 없어, 이 잠금을 가진 쪽만 엔진을 쓴다.
        self.lock = threading.Lock()
        self.process = None
        self.port = None
        self.key = None
        self.connection = None
        self.stopped = False

    def is_running(self):
        """대화 엔진이 켜져 있는지 확인한다."""
        return self.process is not None and self.process.poll() is None

    def unload(self):
        """대화 엔진을 종료해 메모리를 비운다."""
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.process = None

    def start(self):
        """대화 엔진이 꺼져 있으면 실행하고 준비될 때까지 기다린다."""
        if self.is_running():
            return
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        # 다른 프로그램이나 웹사이트가 엔진을 직접 쓰지 못하도록 실행할 때마다 새 키를 쓴다.
        self.key = secrets.token_hex(16)
        command = [
            str(ENGINE), "--model", str(MODEL), "--host", "127.0.0.1", "--port", str(self.port),
            "--ctx-size", str(CONTEXT_TOKENS), "--parallel", "1", "--cache-ram", "0",
            "--reasoning", "off", "--no-ui", "--no-slots", "--cors-origins", "localhost",
            "--sleep-idle-seconds", str(IDLE_SECONDS),
        ]
        with LOG.open("wb") as log:
            self.process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "LLAMA_API_KEY": self.key},
            )
        deadline = time.time() + START_TIMEOUT
        while not self.stopped:
            if self.process.poll() is not None:
                raise ChatError(f"대화 엔진이 시작되지 않았습니다(코드 {self.process.returncode}). chat.log 파일을 확인해 주세요.")
            if time.time() > deadline:
                self.unload()
                raise ChatError("대화 모델을 불러오는 데 너무 오래 걸립니다. 다른 프로그램을 닫고 다시 시도해 주세요.")
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                connection.request("GET", "/health")
                if connection.getresponse().status == 200:
                    return
            except (OSError, http.client.HTTPException):
                pass  # 아직 준비되지 않음
            finally:
                connection.close()
            time.sleep(0.5)
        # 모델을 불러오는 도중에 중지한 경우
        self.unload()

    def answer(self, messages, send):
        """답변을 만들며 조각마다 send({"text": ...})를 부른다. lock을 가진 상태에서 호출한다."""
        send({"state": "loading"})
        self.start()
        if self.stopped:
            return
        send({"state": "thinking"})
        self.connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=START_TIMEOUT)
        try:
            for choice in self.stream(messages):
                text = (choice.get("delta") or {}).get("content")
                if text:
                    send({"text": text})
                if choice.get("finish_reason") == "length":
                    send({"cut": True})
        finally:
            self.connection.close()
            self.connection = None

    def stream(self, messages):
        """엔진에 요청을 보내고 응답 조각을 하나씩 돌려준다."""
        body = {
            "messages": messages, "stream": True, "max_tokens": MAX_ANSWER_TOKENS,
            # 온도를 높이면 다른 나라 글자가 섞이고, 낮추면 같은 내용을 끝없이 반복하기 쉽다.
            "temperature": 0.5, "top_p": 0.8, "top_k": 20, "min_p": 0.05,
            # 최근 1024토큰에 나온 말을 덜 쓰게 해 반복을 막는다.
            "presence_penalty": 1.0, "repeat_last_n": 1024,
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"}
        try:
            self.connection.request("POST", "/v1/chat/completions", json.dumps(body), headers)
            response = self.connection.getresponse()
            if response.status != 200:
                detail = response.read(1000).decode("utf-8", "replace")
                raise ChatError(f"대화 엔진 오류: {detail}")
            lines = iter(response.readline, b"")
        except (OSError, http.client.HTTPException) as error:
            if self.stopped:
                return
            raise ChatError("대화 엔진과 연결이 끊어졌습니다. 다시 시도해 주세요.") from error
        while True:
            try:
                line = next(lines, b"")
            except (OSError, http.client.HTTPException) as error:
                if self.stopped:
                    return
                raise ChatError("답변 도중 대화 엔진과 연결이 끊어졌습니다. 다시 시도해 주세요.") from error
            if self.stopped or not line or line.strip() == b"data: [DONE]":
                return
            if line.startswith(b"data: "):
                data = json.loads(line[6:])
                if "error" in data:
                    raise ChatError(f"대화 엔진 오류: {data['error'].get('message', '')}")
                yield from data.get("choices", [])

    def stop(self):
        """만들고 있는 답변을 멈춘다. 모델은 메모리에 그대로 둔다."""
        self.stopped = True
        connection = self.connection
        if connection is not None and connection.sock is not None:
            try:
                connection.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # 이미 끝난 연결
        return {"ok": True}
