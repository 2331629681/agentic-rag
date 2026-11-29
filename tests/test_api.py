import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rag.agent.nodes import parse_json  # noqa: E402
from agentic_rag.api import sse  # noqa: E402


def test_sse_frame():
    frame = sse("token", {"text": "line1\nline2"})
    head, data, blank = frame.split("\n", 2)
    assert head == "event: token"
    assert json.loads(data.removeprefix("data: ")) == {"text": "line1\nline2"}  # 换行被 JSON 转义，不破坏帧
    assert blank == "\n"


def test_parse_json_tolerates_wrapping():
    assert parse_json('```json\n{"type": "bridge"}\n```', {}) == {"type": "bridge"}
    assert parse_json("no json here", {"x": 1}) == {"x": 1}
