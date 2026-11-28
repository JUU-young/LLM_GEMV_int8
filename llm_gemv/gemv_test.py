#!/usr/bin/env python3
"""
gemv_test.py — int8 GEMV 가속기(int8_gemv_axi) 보드 검증 스크립트

PYNQ-Z2의 Jupyter 또는 터미널에서 실행:
    sudo python3 gemv_test.py          (또는 노트북에 셀 단위로 복사)

전제 (Vivado 블록 디자인):
  - int8_gemv_axi 의 S_AXI  ← Zynq GP0 (주소 8KB 할당)
  - S_AXIS_W ← AXI DMA MM2S,  M_AXIS_Y → AXI DMA S2MM
  - AXI DMA 설정: 스트림 데이터폭 32비트,
    "Width of Buffer Length Register" = 26  ★(기본 14면 16KB 초과 전송 불가)
  - 비트스트림/hwh 이름은 아래 BITFILE 수정
"""
import time
import numpy as np
from pynq import Overlay, allocate

BITFILE = "gemv.bit"          # ← 실제 .bit 이름으로 수정
IP_NAME = "gemv_0"   # ← 블록 디자인 인스턴스 이름으로 수정
DMA_NAME = "axi_dma_0"

# ---- 레지스터 맵 (int8_gemv_axi.v 기준) ------------------------------------
R_CTRL, R_STATUS, R_ROWS, R_COLS = 0x00, 0x04, 0x08, 0x0C
R_GROUP, R_MODE, R_ERRORS, R_IRQEN = 0x10, 0x14, 0x18, 0x1C
R_CYCLES, R_INW, R_OUTW, R_VER = 0x20, 0x24, 0x28, 0x2C
XBUF_BASE = 0x1000            # x 벡터 버퍼 (2048바이트 창)

CTRL_START, CTRL_RESET, CTRL_CLEAR = 1, 2, 4
ST_BUSY, ST_DONE, ST_ERR = 1, 2, 4


class GemvAccel:
    def __init__(self, overlay):
        self.ip = getattr(overlay, IP_NAME)
        self.dma = getattr(overlay, DMA_NAME)
        ver = self.ip.read(R_VER)
        print(f"[init] IP version = 0x{ver:08x}")
        assert ver == 0x00010000, "버전 레지스터 불일치 — 주소 매핑 확인"
        self.max_bytes = self.dma.sendchannel._mmio and \
            getattr(self.dma, "buffer_max_size", 1 << 26)
        print(f"[init] DMA 최대 전송 = {self.max_bytes} bytes")
        self.soft_reset()

    # ---- 저수준 ----
    def soft_reset(self):
        self.ip.write(R_CTRL, CTRL_RESET)
        time.sleep(0.001)

    def _wait_idle(self):
        for _ in range(1000):
            if not (self.ip.read(R_STATUS) & ST_BUSY):
                return
            time.sleep(0.001)
        raise TimeoutError("코어가 busy에서 빠져나오지 않음")

    def load_x(self, x_int8):
        """x 벡터(int8 배열)를 0x1000 창에 기록. busy 중 기록은 SLVERR!"""
        self._wait_idle()
        n = len(x_int8)
        pad = (-n) % 4
        xb = np.concatenate([x_int8, np.zeros(pad, np.int8)]).astype(np.int8)
        words = xb.view(np.uint32)
        for i, w in enumerate(words):          # 512워드 이하라 루프로 충분
            self.ip.write(XBUF_BASE + 4 * i, int(w))

    def _run_job(self, wbuf, obuf, rows, cols, group):
        self.ip.write(R_ROWS, rows)
        self.ip.write(R_COLS, cols)
        self.ip.write(R_GROUP, group)
        self.ip.write(R_MODE, 0)               # 비인터리브 (int8만 스트림)
        self.dma.recvchannel.transfer(obuf)    # S2MM 먼저 무장
        self.ip.write(R_CTRL, CTRL_START)
        self.dma.sendchannel.transfer(wbuf)
        self.dma.sendchannel.wait()
        self.dma.recvchannel.wait()
        for _ in range(1000):
            if self.ip.read(R_STATUS) & ST_DONE:
                break
            time.sleep(0.001)
        else:
            raise TimeoutError("done 대기 시간 초과")
        err = self.ip.read(R_ERRORS)
        if err:
            raise RuntimeError(f"코어 ERRORS=0x{err:x} "
                               "(bit0:cfg, bit1:tlast, bit2:tkeep)")
        return self.ip.read(R_CYCLES)

    # ---- 공개 API ----
    def gemv_partials(self, Wq, x, group=64):
        """Wq(int8 R×C) × x(int8 C) → 그룹별 int32 부분합 (R×G).
        큰 행렬은 DMA 한도에 맞춰 행 블록으로 나눠 실행."""
        R, C = Wq.shape
        assert C % 4 == 0 and 1 <= C <= 2048 and group in (32, 64)
        G = -(-C // group)
        self.load_x(x)

        chunk = max(1, min(R, self.max_bytes // C))
        out = np.empty((R, G), np.int32)
        total_cycles = 0
        r0 = 0
        while r0 < R:
            r1 = min(R, r0 + chunk)
            wbuf = allocate(shape=((r1 - r0) * C,), dtype=np.int8)
            obuf = allocate(shape=((r1 - r0) * G,), dtype=np.int32)
            wbuf[:] = Wq[r0:r1].reshape(-1)
            total_cycles += self._run_job(wbuf, obuf, r1 - r0, C, group)
            out[r0:r1] = np.array(obuf).reshape(r1 - r0, G)
            wbuf.freebuffer(); obuf.freebuffer()
            r0 = r1
        return out, total_cycles


# ---- 골든 모델 --------------------------------------------------------------
def golden_partials(Wq, x, group):
    R, C = Wq.shape
    G = -(-C // group)
    W32, x32 = Wq.astype(np.int32), x.astype(np.int32)
    parts = np.zeros((R, G), np.int32)
    for g in range(G):
        s = slice(g * group, min(C, (g + 1) * group))
        parts[:, g] = W32[:, s] @ x32[s]
    return parts


# ---- 테스트 -----------------------------------------------------------------
def check(name, acc, R, C, group, rng):
    Wq = rng.integers(-127, 128, (R, C), dtype=np.int8)
    x = rng.integers(-127, 128, C, dtype=np.int8)
    t0 = time.time()
    got, cyc = acc.gemv_partials(Wq, x, group)
    dt = time.time() - t0
    ok = np.array_equal(got, golden_partials(Wq, x, group))
    macs = R * C
    eff = macs / cyc if cyc else 0
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: R={R} C={C} GS={group}  "
          f"{dt*1e3:.1f}ms  cycles={cyc}  {eff:.2f} MAC/cycle")
    return ok


if __name__ == "__main__":
    print("비트스트림 로드 중...")
    ol = Overlay(BITFILE)
    acc = GemvAccel(ol)
    rng = np.random.default_rng(0)

    ok = True
    ok &= check("스모크(작은 행렬)", acc, 8, 64, 64, rng)
    ok &= check("800K wq 치수", acc, 64, 64, 64, rng)
    ok &= check("800K logits", acc, 4096, 64, 64, rng)
    ok &= check("15M wq 치수(GS32)", acc, 288, 288, 32, rng)
    ok &= check("15M FFN w1", acc, 768, 288, 32, rng)
    ok &= check("15M FFN w2", acc, 288, 768, 32, rng)
    ok &= check("15M logits(대형)", acc, 32000, 288, 32, rng)

    print("\n*** 전체 PASS ***" if ok else "\n*** FAIL 있음 — 위 로그 확인 ***")
    print("참고: MAC/cycle 이론치 4.0 — 크게 낮으면 DMA가 병목")
