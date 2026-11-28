#!/usr/bin/env python3
"""
fpga_infer.py — int8 LLM 추론을 FPGA GEMV 가속기(int8_gemv_axi)에 연결하는 실행기

runq.c 와 같은 계산(Q8_0, 그룹 단위 스케일)을 파이썬으로 옮기고, 행렬곱의
"정수 곱-누산" 부분만 백엔드로 분리했다.
    --backend cpu  : 정수 부분합을 numpy 로 계산 (기준/검증용)
    --backend fpga : 정수 부분합을 회로에서 계산 (PYNQ 보드 전용)
두 백엔드는 같은 정수를 내야 하므로, 같은 프롬프트에서 생성 토큰이 완전히 같아야 한다.
→ 이것이 "회로가 추론에 올바르게 연결됐다"의 판정 기준이다.

예 (보드, stories15M):
    python3 fpga_infer.py --bin stories15M_q80.bin --tok tokenizer.bin --tok-type sp \
        --backend cpu  -n 30 -i "Once upon a time"
    python3 fpga_infer.py --bin stories15M_q80.bin --tok tokenizer.bin --tok-type sp \
        --backend fpga --bit gemv.bit -n 30 -i "Once upon a time"

SmolLM2:  --tok tokenizer_smol.bin --tok-type bpe --theta 100000
"""
import argparse
import struct
import sys
import time

import numpy as np

F32 = np.float32


# ============================================================ 모델(.bin) 로더
class QT:
    """양자화 텐서: q=int8 (R,C), s=float32 (R, C/GS)"""
    def __init__(self, q, s):
        self.q, self.s = q, s


def load_model(path, seq_cap):
    data = np.memmap(path, dtype=np.uint8, mode="r")
    magic, ver = struct.unpack_from("Ii", data, 0)
    assert magic == 0x616B3432 and ver == 2, "llama2.c v2(.bin) 포맷이 아님"
    dim, hid, L, nh, nkv, vocab, msl = struct.unpack_from("iiiiiii", data, 8)
    shared = struct.unpack_from("B", data, 36)[0]
    gs = struct.unpack_from("i", data, 37)[0]
    off = [256]

    def fp(n):
        a = np.frombuffer(data, F32, n, off[0]).copy()
        off[0] += 4 * n
        return a

    def qt(r, c):
        q = np.frombuffer(data, np.int8, r * c, off[0]).reshape(r, c)
        off[0] += r * c
        s = np.frombuffer(data, F32, r * c // gs, off[0]).reshape(r, c // gs).copy()
        off[0] += 4 * (r * c // gs)
        return QT(q, s)

    head = dim // nh
    kvd = nkv * head
    m = dict(dim=dim, hid=hid, L=L, nh=nh, nkv=nkv, vocab=vocab, gs=gs,
             head=head, kvd=kvd, seq=min(msl, seq_cap))
    m["att"] = [fp(dim) for _ in range(L)]
    m["ffn"] = [fp(dim) for _ in range(L)]
    m["fin"] = fp(dim)
    m["tok"] = qt(vocab, dim)
    for name, (r, c) in [("wq", (dim, dim)), ("wk", (kvd, dim)), ("wv", (kvd, dim)),
                         ("wo", (dim, dim)), ("w1", (hid, dim)), ("w2", (dim, hid)),
                         ("w3", (hid, dim))]:
        m[name] = [qt(r, c) for _ in range(L)]
    m["wcls"] = m["tok"] if shared else qt(vocab, dim)
    assert off[0] == len(data), "파일 크기 불일치"
    return m


# ================================================================ 토크나이저
class Tokenizer:
    def __init__(self, path, vocab, kind):
        self.kind = kind
        raw = open(path, "rb").read()
        off = 4
        self.pieces, self.scores = [], []
        for _ in range(vocab):
            sc, ln = struct.unpack_from("fi", raw, off)
            off += 8
            self.pieces.append(raw[off:off + ln])
            self.scores.append(sc)
            off += ln
        self.lookup = {}
        for i, p in enumerate(self.pieces):
            self.lookup.setdefault(p, i)

    def _merge(self, toks):
        while True:
            best, bid, bidx = -1e10, -1, -1
            for j in range(len(toks) - 1):
                t = self.lookup.get(self.pieces[toks[j]] + self.pieces[toks[j + 1]])
                if t is not None and self.scores[t] > best:
                    best, bid, bidx = self.scores[t], t, j
            if bidx == -1:
                return toks
            toks[bidx:bidx + 2] = [bid]

    def encode(self, text):
        return self._enc_sp(text) if self.kind == "sp" else self._enc_bpe(text)

    def _enc_sp(self, text):          # llama2.c runq.c 의 encode (BOS=1 + dummy prefix)
        toks = [1]
        if text:
            toks.append(self.lookup[b" "])
        for ch in text:
            b = ch.encode("utf-8")
            t = self.lookup.get(b)
            toks += [t] if t is not None else [x + 3 for x in b]
        return self._merge(toks)

    @staticmethod
    def _cls(c):
        if c in b" \t\n\r\v\f":
            return 0
        if c >= 0x80 or 65 <= c <= 90 or 97 <= c <= 122:
            return 1
        return 2 if 48 <= c <= 57 else 3

    def _pre_len(self, s, i):
        n_all = len(s)
        g = lambda k: s[i + k] if i + k < n_all else 0
        if s[i] == 0x27:
            if g(1) != 0 and g(1) in b"stmd":
                return 2
            if (g(1), g(2)) in ((0x72, 0x65), (0x76, 0x65), (0x6C, 0x6C)):
                return 3
        lead = 1 if (s[i] == 0x20 and g(1) != 0 and self._cls(g(1)) != 0) else 0
        k = self._cls(g(lead))
        n = lead if k != 0 else 0
        while i + n < n_all and self._cls(s[i + n]) == k:
            n += 1
        if k == 0 and i + n < n_all and n > 1:
            return n - 1
        return n

    def _enc_bpe(self, text):         # runq_smol.c 의 encode (byte-level BPE)
        s, out, i = text.encode("utf-8"), [], 0
        while i < len(s):
            if s[i:i + 2] == b"<|":
                q = s.find(b"|>", i + 2)
                if q != -1 and q - i < 40 and s[i:q + 2] in self.lookup:
                    out.append(self.lookup[s[i:q + 2]])
                    i = q + 2
                    continue
            n = max(1, self._pre_len(s, i))
            for k in range(1, n):
                if s[i + k:i + k + 2] == b"<|":
                    n = k
                    break
            out += self._merge([self.lookup[bytes([b])] for b in s[i:i + n] if bytes([b]) in self.lookup])
            i += n
        return out or [0]

    def decode(self, prev, tok):
        p = self.pieces[tok]
        if self.kind == "sp":
            if prev == 1 and p[:1] == b" ":
                p = p[1:]
            if len(p) == 6 and p[:3] == b"<0x" and p[5:] == b">":
                p = bytes([int(p[3:5], 16)])
        return p


# ==================================================== 백엔드: 정수 부분합 계산
class CpuBackend:
    """parts[r,g] = Σ_j W[r, g*GS+j] * x[g*GS+j]  (int32) — numpy 기준 구현"""
    name = "cpu"

    def __init__(self, gs):
        self.gs = gs
        self.t_hw = 0.0

    def register(self, key, W):
        pass

    def partials(self, key, W, xq):
        t0 = time.time()
        R, C = W.shape
        G = C // self.gs
        x32 = xq.astype(F32)
        out = np.empty((R, G), np.int32)
        for g in range(G):                       # 그룹 합 ≤ 64·127² < 2^24 → float32 로 정확
            sl = slice(g * self.gs, (g + 1) * self.gs)
            out[:, g] = (W[:, sl].astype(F32) @ x32[sl]).astype(np.int32)
        self.t_hw += time.time() - t0
        return out

    def report(self):
        return ""


R_CTRL, R_STATUS, R_ROWS, R_COLS, R_GROUP, R_MODE, R_ERR, R_CYC, R_VER = \
    0x00, 0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x20, 0x2C
XBUF = 0x1000


class FpgaBackend:
    """int8_gemv_axi 회로로 부분합 계산. ip/dma/allocate 를 주입받으므로 가짜 회로로도 시험 가능."""
    name = "fpga"

    def __init__(self, ip, dma, allocate, gs, min_mac=0, max_bytes=None):
        self.ip, self.dma, self.alloc, self.gs = ip, dma, allocate, gs
        self.min_mac = min_mac
        ver = ip.read(R_VER)
        assert ver == 0x00010000, f"회로 버전 레지스터 불일치(0x{ver:08x}) — IP 이름/주소 확인"
        self.max_bytes = max_bytes or getattr(dma, "buffer_max_size", 1 << 14)
        self.xarr = ip.mmio.array                 # 레지스터 영역의 uint32 뷰
        assert self.xarr.nbytes >= XBUF + 2048, "S_AXI 주소 범위가 8KB 미만 — Vivado 주소 할당 확인"
        self.bufs, self.cpu = {}, CpuBackend(gs)
        self.obuf, self.last = None, {}
        self.t_x = self.t_hw = self.t_copy = 0.0
        self.cycles = self.calls = self.cpu_calls = 0
        ip.write(R_CTRL, 2)                       # soft reset
        ip.write(R_MODE, 0)

    def register(self, key, W):
        R, C = W.shape
        if R * C < self.min_mac or key in self.bufs:
            return
        buf = self.alloc(shape=(R * C,), dtype=np.int8)   # DMA 가 읽을 연속 메모리
        buf[:] = W.reshape(-1)
        if hasattr(buf, "flush"):
            buf.flush()
        self.bufs[key] = buf
        need = R * (C // self.gs)
        if self.obuf is None or self.obuf.size < need:
            self.obuf = self.alloc(shape=(need,), dtype=np.int32)

    def _reg(self, off, val):
        if self.last.get(off) != val:             # 값이 바뀔 때만 기록
            self.ip.write(off, int(val))
            self.last[off] = val

    def partials(self, key, W, xq):
        if key not in self.bufs:                  # 작은 행렬은 CPU 에서 (min_mac 정책)
            self.cpu_calls += 1
            return self.cpu.partials(key, W, xq)
        R, C = W.shape
        G = C // self.gs
        buf, ip, dma = self.bufs[key], self.ip, self.dma

        t0 = time.time()
        self.xarr[XBUF // 4: XBUF // 4 + C // 4] = np.ascontiguousarray(xq).view(np.uint32)
        t1 = time.time()
        self.t_x += t1 - t0

        out = np.empty((R, G), np.int32)
        rows_per = max(1, min(R, 32000, self.max_bytes // C))   # 회로의 행 수 한도 32000
        for r0 in range(0, R, rows_per):
            rn = min(rows_per, R - r0)
            self._reg(R_ROWS, rn)
            self._reg(R_COLS, C)
            self._reg(R_GROUP, self.gs)
            dma.recvchannel.transfer(self.obuf, nbytes=rn * G * 4)
            ip.write(R_CTRL, 1)                   # start
            dma.sendchannel.transfer(buf, start=r0 * C, nbytes=rn * C)
            dma.sendchannel.wait()
            dma.recvchannel.wait()
            while not (ip.read(R_STATUS) & 2):    # done
                pass
            err = ip.read(R_ERR)
            if err:
                raise RuntimeError(f"회로 ERRORS=0x{err:x} (bit0 설정값, bit1 tlast, bit2 tkeep)")
            self.cycles += ip.read(R_CYC)
            t2 = time.time()
            if hasattr(self.obuf, "invalidate"):
                self.obuf.invalidate()
            out[r0:r0 + rn] = np.asarray(self.obuf[:rn * G]).reshape(rn, G)
            self.t_copy += time.time() - t2
            self.t_hw += t2 - t1
            t1 = time.time()
        self.calls += 1
        return out

    def report(self):
        return (f"  회로 호출 {self.calls}회 (CPU 처리 {self.cpu_calls}회), 회로 사이클 합 {self.cycles}\n"
                f"  x 적재 {self.t_x:.3f}s / 회로+DMA {self.t_hw:.3f}s / 결과 복사 {self.t_copy:.3f}s"
                f" / CPU 처리분 {self.cpu.t_hw:.3f}s")


# ======================================================== forward (runq.c 와 동일)
def seqsum(a, axis=-1):
    """C 의 순차 덧셈과 같은 순서로 더한다 (numpy.sum 은 순서가 달라 반올림이 달라짐)"""
    return np.take(np.cumsum(a, axis=axis, dtype=F32), -1, axis=axis)


def rmsnorm(x, w):
    ss = F32(seqsum(x * x)) / F32(x.size)
    ss = F32(1.0) / np.sqrt(ss + F32(1e-5), dtype=F32)
    return w * (ss * x)


def quantize(x, gs):
    g = x.reshape(-1, gs)
    scale = (np.abs(g).max(1) / F32(127.0)).astype(F32)
    safe = np.where(scale > 0, scale, F32(1))
    v = (g / safe[:, None]).astype(np.float64)
    q = np.where(v >= 0, np.floor(v + 0.5), np.ceil(v - 0.5))      # C round(): 0.5 는 0 에서 멀리
    return q.astype(np.int8).reshape(-1), scale


class Runner:
    def __init__(self, m, backend, theta):
        self.m, self.be = m, backend
        self.kc = np.zeros((m["L"], m["seq"], m["kvd"]), F32)
        self.vc = np.zeros((m["L"], m["seq"], m["kvd"]), F32)
        hd = (np.arange(0, m["dim"], 2) % m["head"]).astype(F32)
        self.freq = (F32(1.0) / np.power(F32(theta), hd / F32(m["head"]), dtype=F32)).astype(F32)
        self.t_mm = self.t_q = 0.0
        for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
            for l in range(m["L"]):
                backend.register((name, l), m[name][l].q)
        backend.register(("wcls", 0), m["wcls"].q)

    def matmul(self, key, w, x):
        """x(float) → 양자화 → 정수 부분합(백엔드) → 스케일 복원. runq.c matmul 과 같은 순서."""
        t0 = time.time()
        xq, xs = x
        parts = self.be.partials(key, w.q, xq)
        acc = np.zeros(w.q.shape[0], F32)
        for g in range(parts.shape[1]):
            acc += (parts[:, g].astype(F32) * w.s[:, g]) * xs[g]
        self.t_mm += time.time() - t0
        return acc

    def q(self, x):
        t0 = time.time()
        r = quantize(x, self.m["gs"])
        self.t_q += time.time() - t0
        return r

    def forward(self, token, pos):
        m = self.m
        dim, head, kvd, nh = m["dim"], m["head"], m["kvd"], m["nh"]
        kv_mul = nh // m["nkv"]
        gs = m["gs"]
        x = m["tok"].q[token].astype(F32) * np.repeat(m["tok"].s[token], gs)
        ang = (F32(pos) * self.freq).astype(F32)
        fcr, fci = np.cos(ang, dtype=F32), np.sin(ang, dtype=F32)
        for l in range(m["L"]):
            xq = self.q(rmsnorm(x, m["att"][l]))
            q = self.matmul(("wq", l), m["wq"][l], xq)
            k = self.matmul(("wk", l), m["wk"][l], xq)
            v = self.matmul(("wv", l), m["wv"][l], xq)
            for vec, n in ((q, dim), (k, kvd)):                    # RoPE
                v0, v1 = vec[0:n:2].copy(), vec[1:n:2].copy()
                c, s = fcr[:n // 2], fci[:n // 2]
                vec[0:n:2] = v0 * c - v1 * s
                vec[1:n:2] = v0 * s + v1 * c
            self.kc[l, pos], self.vc[l, pos] = k, v
            xb = np.empty(dim, F32)
            for h in range(nh):
                kh = h // kv_mul
                ks = self.kc[l, :pos + 1, kh * head:(kh + 1) * head]
                att = seqsum(ks * q[h * head:(h + 1) * head], axis=1) / np.sqrt(F32(head), dtype=F32)
                att = np.exp(att - att.max(), dtype=F32)
                att = att / seqsum(att)
                vs = self.vc[l, :pos + 1, kh * head:(kh + 1) * head]
                xb[h * head:(h + 1) * head] = seqsum(att[:, None] * vs, axis=0)
            x = x + self.matmul(("wo", l), m["wo"][l], self.q(xb))
            xq = self.q(rmsnorm(x, m["ffn"][l]))
            hb = self.matmul(("w1", l), m["w1"][l], xq)
            hb2 = self.matmul(("w3", l), m["w3"][l], xq)
            hb = hb * (F32(1.0) / (F32(1.0) + np.exp(-hb, dtype=F32))) * hb2
            x = x + self.matmul(("w2", l), m["w2"][l], self.q(hb))
        return self.matmul(("wcls", 0), m["wcls"], self.q(rmsnorm(x, m["fin"])))


# ======================================================================== main
def make_backend(args, gs):
    if args.backend == "cpu":
        return CpuBackend(gs)
    from pynq import Overlay, allocate
    ol = Overlay(args.bit)
    ip = getattr(ol, args.ip) if args.ip else next(
        getattr(ol, n) for n in ol.ip_dict if "gemv" in n.lower())
    dma = getattr(ol, args.dma) if args.dma else next(
        getattr(ol, n) for n in ol.ip_dict if "dma" in n.lower())
    return FpgaBackend(ip, dma, allocate, gs, min_mac=args.min_mac)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--tok-type", choices=["sp", "bpe"], default="sp",
                    help="sp: TinyStories(tokenizer.bin) / bpe: SmolLM2(tokenizer_smol.bin)")
    ap.add_argument("--backend", choices=["cpu", "fpga"], default="cpu")
    ap.add_argument("--bit", default="gemv.bit")
    ap.add_argument("--ip", default=None, help="블록 디자인의 가속기 인스턴스 이름 (기본: 이름에 gemv 포함된 것)")
    ap.add_argument("--dma", default=None, help="DMA 인스턴스 이름 (기본: 이름에 dma 포함된 것)")
    ap.add_argument("--min-mac", type=int, default=0,
                    help="행×열이 이 값보다 작은 행렬은 CPU 에서 계산 (예: 1000000 → logits 만 회로)")
    ap.add_argument("--theta", type=float, default=10000.0, help="RoPE theta (SmolLM2: 100000)")
    ap.add_argument("--seq-cap", type=int, default=1024)
    ap.add_argument("-n", type=int, default=30)
    ap.add_argument("-t", type=float, default=0.0, help="temperature (0 = greedy)")
    ap.add_argument("-i", default="")
    ap.add_argument("--dump-ids", action="store_true", help="생성 토큰 ID 를 stderr 로 출력 (백엔드 비교용)")
    args = ap.parse_args()

    m = load_model(args.bin, args.seq_cap)
    tk = Tokenizer(args.tok, m["vocab"], args.tok_type)
    be = make_backend(args, m["gs"])
    run = Runner(m, be, args.theta)
    eos = (1,) if args.tok_type == "sp" else (0, 2)
    rng = np.random.default_rng(0)

    ids = tk.encode(args.i)
    out_ids = list(ids)
    if args.tok_type == "bpe" and args.i:
        sys.stdout.buffer.write(tk.decode(-1, ids[0]))
    token, pos, t_start, n_gen = ids[0], 0, None, 0
    while pos < min(args.n, m["seq"]):
        logits = run.forward(token, pos)
        if pos < len(ids) - 1:
            nxt = ids[pos + 1]
        elif args.t == 0:
            nxt = int(np.argmax(logits))
        else:
            p = np.exp((logits - logits.max()) / args.t)
            nxt = int(rng.choice(len(p), p=p / p.sum()))
        pos += 1
        if pos >= len(ids) and nxt in eos:
            break
        if pos >= len(ids):
            out_ids.append(nxt)
        sys.stdout.buffer.write(tk.decode(token, nxt))
        sys.stdout.flush()
        token = nxt
        if t_start is None:
            t_start = time.time()
        else:
            n_gen += 1
    print()
    el = time.time() - (t_start or time.time())
    if n_gen:
        print(f"[{be.name}] {n_gen / el:.3f} tok/s  (토큰당 {el / n_gen * 1000:.0f} ms)", file=sys.stderr)
    print(f"  행렬곱 전체 {run.t_mm:.3f}s (이 중 정수 부분합 {be.t_hw:.3f}s) / 양자화 {run.t_q:.3f}s",
          file=sys.stderr)
    if be.report():
        print(be.report(), file=sys.stderr)
    if args.dump_ids:
        print("[ids]", " ".join(map(str, out_ids)), file=sys.stderr)


if __name__ == "__main__":
    main()
