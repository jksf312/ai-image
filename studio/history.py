"""사진, 영상 생성에 쓴 프롬프트를 이 PC의 파일에 기록한다."""
import json
import threading
import time
import uuid
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "prompts.jsonl"
MAX_SHOWN = 100


class History:
    """한 줄에 JSON 하나씩 저장하는 프롬프트 기록."""

    def __init__(self, path=PATH):
        """path: 기록 파일 위치."""
        self.path = path
        self.lock = threading.Lock()

    def add(self, entry):
        """기록 하나를 파일 끝에 추가한다. 저장에 실패해도 생성은 계속되어야 하므로 알리기만 한다."""
        line = json.dumps({"id": uuid.uuid4().hex, "time": int(time.time()), **entry}, ensure_ascii=False)
        try:
            with self.lock, self.path.open("a", encoding="utf-8") as file:
                file.write(line + "\n")
        except OSError as error:
            print(f"프롬프트 기록을 저장하지 못했습니다: {error}")

    def read(self):
        """모든 기록을 오래된 순으로 돌려준다. 손상된 줄은 건너뛴다."""
        if not self.path.is_file():
            return []
        entries = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict) and "id" in entry:
                entries.append(entry)
        return entries

    def recent(self):
        """최근 기록을 최신순으로 돌려준다."""
        with self.lock:
            return {"prompts": self.read()[:-MAX_SHOWN - 1:-1]}

    def delete(self, entry_id):
        """기록 하나를 지운다."""
        with self.lock:
            kept = [entry for entry in self.read() if entry["id"] != entry_id]
            # 도중에 끊겨도 기록을 잃지 않도록 새 파일을 다 쓴 뒤 바꾼다.
            temp = self.path.with_suffix(".tmp")
            temp.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in kept), encoding="utf-8")
            temp.replace(self.path)
        return {"ok": True}

    def clear(self):
        """모든 기록을 지운다."""
        with self.lock:
            self.path.unlink(missing_ok=True)
        return {"ok": True}
