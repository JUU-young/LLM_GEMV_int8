#!/usr/bin/env python3
"""
chat_app.py — PYNQ-Z2 위 SmolLM2 + FPGA 회로 대화 화면 서버

같은 폴더에 필요한 것: chat_app.py, chat.html, hwrun.py, runq_smol.c, gemv.bit, gemv.hwh,
                      tokenizer_smol.bin, 모델 파일(.bin)

    python3 chat_app.py            # 회로 사용 (Jupyter 터미널처럼 root 로)
    python3 chat_app.py --cpu      # CPU 단독 (비교용)

접속: http://<보드 IP>:8000

모델을 한 번만 올려 두고(hwrun.py 의 대화 서버 모드) 요청마다 새로 들어온 글만 처리한다.
"""
import argparse
import codecs
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time

from flask import Flask, Response, request, send_from_directory

import hwrun

HERE = os.path.dirname(os.path.abspath(__file__))
CTRL = re.compile(rb"\x1e([^\x1f]*)\x1f")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=None, help="모델 .bin (기본: Instruct 파일이 있으면 그것, 없으면 base)")
ap.add_argument("--tok", default="tokenizer_smol.bin")
ap.add_argument("--src", default="runq_smol.c")
ap.add_argument("--mode", choices=["chat", "complete"], default=None,
                help="chat: 질문-답변(Instruct 모델용) / complete: 이어쓰기(base 모델용)")
ap.add_argument("--cpu", action="store_true", help="회로 없이 CPU 단독으로 실행")
ap.add_argument("--bit", default="gemv.bit")
ap.add_argument("--fclk", type=float, default=100.0)
ap.add_argument("--system", default="", help="chat 모드의 시스템 지시문 (길수록 첫 응답이 늦어짐)")
ap.add_argument("--port", type=int, default=8000)
A = ap.parse_args()

if A.model is None:
    A.model = next((f for f in ("smollm2_135m_instruct_q80.bin", "smollm2_135m_q80.bin")
                    if os.path.exists(os.path.join(HERE, f))), "smollm2_135m_q80.bin")
if A.mode is None:
    A.mode = "chat" if "instruct" in A.model.lower() else "complete"


class Worker:
    """hwrun 대화 서버 프로세스 하나를 붙잡고 있는다."""

    def __init__(self):
        self.proc = None
        self.info = dict(ready=False, error="", hw=False, mats=0, mb=0.0, cap=0)
        self.lock = threading.Lock()         # 한 번에 요청 하나
        self.buf = b""
        self.errlog = []
        self.turns = 0                       # 이번 대화에서 끝난 턴 수 (0 이면 새 대화)
        self.need_reset = True
        threading.Thread(target=self._start, daemon=True).start()

    def _start(self):
        try:
            exe, lib = hwrun.build(os.path.join(HERE, A.src))
            tail = [A.model, "-z", A.tok, "-t", "0.2"]
            if A.cpu:
                cmd = [exe] + tail
            else:
                cmd = [sys.executable, os.path.join(HERE, "hwrun.py"), "run", "--lib", lib, "--backend", "fpga",
                       "--bit", A.bit, "--fclk", str(A.fclk), "--"] + tail
            self.proc = subprocess.Popen(cmd, cwd=HERE, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, bufsize=0, env=dict(os.environ, RUNQ_SERVE="1"))
            threading.Thread(target=self._drain_err, daemon=True).start()
            kind, msg = self._next()
            while kind == "text":            # 준비 신호 전의 출력은 무시
                kind, msg = self._next()
            if kind != "R":
                raise RuntimeError("추론 프로세스가 준비 신호 없이 끝남\n" + "\n".join(self.errlog[-12:]))
            kv = dict(x.split("=") for x in msg.split())
            self.info.update(ready=True, hw=kv["hw"] == "1", mats=int(kv["mats"]), mb=float(kv["mb"]),
                             cap=int(kv["cap"]))
            print(f"[chat] 준비 완료: {A.model} / {'회로 사용 ' + kv['mats'] + '개 행렬' if kv['hw'] == '1' else 'CPU 단독'}",
                  flush=True)
        except Exception as ex:              # noqa: BLE001
            self.info["error"] = str(ex)
            print(f"[chat] 시작 실패: {ex}", flush=True)

    def _drain_err(self):
        for line in self.proc.stderr:
            s = line.decode("utf-8", "replace").rstrip()
            self.errlog.append(s)
            del self.errlog[:-200]
            print("  | " + s, flush=True)

    def _next(self):
        """stdout 에서 다음 조각을 꺼낸다: ("text", bytes) 또는 (제어 종류 글자, 내용) 또는 ("eof", "")"""
        while True:
            i = self.buf.find(b"\x1e")
            if i > 0:
                out, self.buf = self.buf[:i], self.buf[i:]
                return "text", out
            if i == 0:
                m = CTRL.match(self.buf)
                if m:
                    self.buf = self.buf[m.end():]
                    body = m.group(1).decode("ascii", "replace")
                    return body[:1], body[2:]
            elif self.buf:
                out, self.buf = self.buf, b""
                return "text", out
            chunk = os.read(self.proc.stdout.fileno(), 4096)
            if not chunk:
                return "eof", ""
            self.buf += chunk

    def stop(self):
        if self.proc and self.proc.poll() is None and self.lock.locked():
            self.proc.send_signal(signal.SIGUSR1)

    def run(self, text, reset, steps, temp, pen, q):
        """요청 하나를 끝까지 처리하며 q 에 이벤트를 넣는다. (lock 을 쥔 채 별도 스레드에서 실행)"""
        try:
            b = text.encode("utf-8")
            self.proc.stdin.write(f"{steps} {temp} {pen} {1 if reset else 0} {len(b)}\n".encode() + b)
            self.proc.stdin.flush()
            dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
            while True:
                kind, msg = self._next()
                if kind == "text":
                    s = dec.decode(msg)
                    if s:
                        q.put({"t": "tok", "d": s})
                elif kind == "P":
                    i, n = msg.split()
                    q.put({"t": "read", "i": int(i), "n": int(n)})
                elif kind == "E":
                    kv = {k: float(v) for k, v in (x.split("=") for x in msg.split())}
                    gen, ms = kv["gen"], kv["ms"]
                    self.turns += 1
                    # 입력을 읽다가 멈췄거나 문맥이 찼으면 다음 요청은 새 대화로
                    self.need_reset = bool(kv["full"]) or (kv["stop"] == 1 and gen == 0)
                    q.put({"t": "done", "gen": int(gen), "inp": int(kv["in"]), "in_ms": kv["in_ms"], "ms": ms,
                           "tps": (gen / ms * 1000) if ms > 0 and gen > 0 else 0, "pos": int(kv["pos"]),
                           "cap": int(kv["cap"]), "full": bool(kv["full"]), "stop": bool(kv["stop"])})
                    return
                else:
                    self.info.update(ready=False, error="추론 프로세스가 종료됨\n" + "\n".join(self.errlog[-8:]))
                    q.put({"t": "error", "d": self.info["error"]})
                    return
        except Exception as ex:              # noqa: BLE001
            q.put({"t": "error", "d": str(ex)})
        finally:
            q.put(None)
            self.lock.release()


def chat_text(msg, first):
    """SmolLM2-Instruct 의 ChatML 형식. 이어지는 턴은 앞 답변을 닫는 <|im_end|> 부터 시작한다."""
    head = ""
    if first:
        if A.system:
            head = f"<|im_start|>system\n{A.system}<|im_end|>\n"
    else:
        head = "<|im_end|>\n"
    return f"{head}<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n"


app = Flask(__name__)
W = Worker()


@app.route("/")
def index():
    return send_from_directory(HERE, "chat.html")


@app.route("/api/info")
def info():
    return dict(W.info, model=A.model, mode=A.mode, busy=W.lock.locked(), turns=W.turns)


@app.route("/api/stop", methods=["POST"])
def stop():
    W.stop()
    return {"ok": True}


@app.route("/api/reset", methods=["POST"])
def reset():
    W.need_reset = True
    W.turns = 0
    return {"ok": True}


@app.route("/api/chat", methods=["POST"])
def chat():
    d = request.get_json(force=True)
    msg = (d.get("message") or "").strip()[:2000]
    steps = max(1, min(int(d.get("max_tokens", 150)), 600))
    temp = max(0.0, min(float(d.get("temperature", 0.2)), 1.5))
    pen = max(1.0, min(float(d.get("penalty", 1.1)), 2.0))

    def line(o):
        return json.dumps(o, ensure_ascii=False) + "\n"

    def stream():
        if not W.info["ready"]:
            yield line({"t": "error", "d": W.info["error"] or "모델을 올리는 중입니다. 잠시 후 다시 보내 주세요."})
            return
        if not msg:
            yield line({"t": "error", "d": "내용이 비어 있습니다."})
            return
        if not W.lock.acquire(blocking=False):
            yield line({"t": "error", "d": "이전 답변을 아직 만들고 있습니다."})
            return
        reset_now = W.need_reset or A.mode == "complete"
        if reset_now:
            W.turns = 0
        text = chat_text(msg, W.turns == 0) if A.mode == "chat" else msg
        q = queue.Queue()
        threading.Thread(target=W.run, args=(text, reset_now, steps, temp, pen, q), daemon=True).start()
        try:
            while True:
                ev = q.get()
                if ev is None:
                    break
                yield line(ev)
        except GeneratorExit:                # 브라우저가 연결을 끊음 → 생성 중단 (run 스레드가 끝까지 비운다)
            W.stop()
            raise

    return Response(stream(), mimetype="application/x-ndjson",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    print(f"[chat] 모델 {A.model} / 모드 {A.mode} / {'CPU 단독' if A.cpu else '회로 사용'} / 포트 {A.port}", flush=True)
    app.run(host="0.0.0.0", port=A.port, threaded=True)
