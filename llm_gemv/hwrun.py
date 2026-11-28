#!/usr/bin/env python3
"""
hwrun.py — C 추론기(runq.c / runq_smol.c)에 (1) 층별 타이머와 (2) FPGA GEMV 회로 연결을 넣고,
           (3) 반복 측정과 (4) CPU-회로 결과 일치 검사를 한 번에 돌린다.

보드에서 (Jupyter 터미널, root):
    python3 hwrun.py bench 15m        # stories15M : cpu / hw-logits / hw-all
    python3 hwrun.py bench smol       # SmolLM2    : cpu / hw-logits
    python3 hwrun.py bench smol --modes cpu,hw-all   # (선택) 연속 메모리에 들어가는 만큼 전부 회로로

동작 방식
  - build : 원본 C 파일을 패치해 <이름>_hw.c 를 만들고 두 가지로 컴파일한다.
              <이름>_t        : 타이머만 있는 CPU 단독 실행 파일 (기준선)
              lib<이름>_hw.so : 같은 코드의 공유 라이브러리 (회로 연결용)
  - run   : 파이썬은 비트스트림 적재와 연속 메모리(CMA) 할당만 하고, 토큰 생성 루프는 전부 C 에서 돈다.
            회로를 쓰는 행렬곱은 C 가 레지스터(/dev/mem 매핑)를 직접 써서 DMA 와 회로를 구동한다.
  - bench : 프롬프트 5개 x N토큰을 모드별로 돌려 속도(평균/최소/최대)와 출력 일치를 표로 낸다.
"""
import argparse
import ctypes
import os
import re
import statistics
import subprocess
import sys

# ============================================================================
# 1. C 패치
# ============================================================================
C_BLOCK = r'''
// ============================================================================
// [hwrun] 층별 타이머 + FPGA GEMV 회로 연결
//   matmul()      : 등록된 가중치면 회로로, 아니면 matmul_cpu() 로 보낸다. 시간은 양쪽 다 잰다.
//   rt_hw_config(): 파이썬(run)이 레지스터 주소와 메모리 할당 콜백을 넘겨준다. 호출 안 하면 CPU 단독.
typedef void* (*rt_alloc_fn)(int nbytes, uint32_t* phys);   // 연속 메모리 할당 (가상주소 반환, 물리주소는 *phys)
typedef void  (*rt_sync_fn)(int index, int mode);           // mode 0: flush(CPU→메모리), 1: invalidate(메모리→CPU)
typedef void  (*rt_hook_fn)(void);                          // PC 모의 시험용 (보드에서는 NULL)

typedef struct {
    const int8_t* key;           // 원본 가중치 포인터 (w->q)
    int rows, cols;
    uint32_t in_phys, out_phys;  // DMA 가 읽을 가중치 / 쓸 결과의 물리주소
    int32_t* out;                // 결과(그룹별 int32 부분합) 버퍼
    int out_idx;
} RtEnt;
#define RT_MAX_ENT 512
static RtEnt rt_ent[RT_MAX_ENT];
static int rt_n_ent = 0, rt_n_alloc = 0, rt_full = 0;
static volatile uint32_t *rt_regs = NULL, *rt_dma = NULL;
static rt_alloc_fn rt_alloc = NULL;
static rt_sync_fn rt_sync = NULL;
static rt_hook_fn rt_hook = NULL;
static long long rt_min_mac = 0, rt_max_bytes = 1 << 14, rt_bytes_reg = 0;
static uint32_t rt_sh_rows = 0xffffffffu, rt_sh_cols = 0xffffffffu;
static uint32_t rt_xsh[512];
static uint8_t rt_xsh_ok[512];

// 통계 (첫 forward 는 제외: 원본의 tok/s 계산과 같은 기준)
static int rt_is_cls = 0, rt_cls_hw = 0;
static long rt_fwd_seen = 0, rt_fwd_calls = 0, rt_hw_calls = 0, rt_cpu_calls = 0;
static double rt_t_fwd = 0, rt_t_cls = 0, rt_t_oth = 0, rt_t_x = 0, rt_t_wait = 0, rt_t_sync = 0, rt_t_rest = 0;
static unsigned long long rt_cycles = 0;
static int rt_ids[8192], rt_n_ids = 0;

static double rt_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

void rt_hw_config(void* regs, void* dma, rt_alloc_fn a, rt_sync_fn s, rt_hook_fn h,
                  long long min_mac, long long max_bytes) {
    rt_regs = (volatile uint32_t*)regs; rt_dma = (volatile uint32_t*)dma;
    rt_alloc = a; rt_sync = s; rt_hook = h;
    rt_min_mac = min_mac; rt_max_bytes = max_bytes;
}

static void rt_die(const char* what) {
    fflush(stdout);
    fprintf(stderr, "\n[hwrun] 회로 오류: %s\n", what);
    if (rt_regs && rt_dma) {
        fprintf(stderr, "  STATUS=0x%x ERRORS=0x%x ROWS=%u COLS=%u GROUP=%u IN_WORDS=%u OUT_WORDS=%u\n",
                rt_regs[0x04/4], rt_regs[0x18/4], rt_regs[0x08/4], rt_regs[0x0c/4], rt_regs[0x10/4],
                rt_regs[0x24/4], rt_regs[0x28/4]);
        fprintf(stderr, "  DMA MM2S_SR=0x%x S2MM_SR=0x%x\n", rt_dma[0x04/4], rt_dma[0x34/4]);
    }
    exit(2);
}

static void rt_wait(volatile uint32_t* p, uint32_t mask, const char* what) {
    unsigned long it = 0;
    double t0 = 0;
    while (!(*p & mask)) {
        if ((++it & 0x3ff) == 0) {
            double now = rt_now();
            if (t0 == 0) t0 = now;
            else if (now - t0 > 5.0) rt_die(what);
        }
    }
}

static void rt_add(QuantizedTensor* w, int rows, int cols) {
    long long mac = (long long)rows * cols;
    if (rt_full || mac < rt_min_mac || rt_n_ent >= RT_MAX_ENT) return;
    if (cols % GS != 0 || cols > 2048) return;
    for (int i = 0; i < rt_n_ent; i++) if (rt_ent[i].key == w->q) return;
    uint32_t in_phys = 0, out_phys = 0;
    int in_idx = rt_n_alloc;
    int8_t* in = (int8_t*)rt_alloc((int)mac, &in_phys);
    if (!in) { rt_full = 1; fprintf(stderr, "[hwrun] 연속 메모리 부족: 이후 행렬은 CPU 에서 계산\n"); return; }
    rt_n_alloc++;
    memcpy(in, w->q, (size_t)mac);
    rt_sync(in_idx, 0);                                   // 가중치는 한 번만 flush (이후 변하지 않음)
    int out_idx = rt_n_alloc;
    int32_t* out = (int32_t*)rt_alloc(rows * (cols / GS) * 4, &out_phys);
    if (!out) { rt_full = 1; fprintf(stderr, "[hwrun] 연속 메모리 부족: 이후 행렬은 CPU 에서 계산\n"); return; }
    rt_n_alloc++;
    RtEnt* e = &rt_ent[rt_n_ent++];
    e->key = w->q; e->rows = rows; e->cols = cols;
    e->in_phys = in_phys; e->out_phys = out_phys; e->out = out; e->out_idx = out_idx;
    rt_bytes_reg += mac;
}

void rt_register_all(Transformer* t) {
    if (!rt_regs) return;
    Config* p = &t->config;
    TransformerWeights* w = &t->weights;
    if (GS != 32 && GS != 64) {
        fprintf(stderr, "[hwrun] GS=%d 는 회로가 지원하지 않음 → CPU 단독으로 실행\n", GS);
        rt_regs = NULL;
        return;
    }
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    rt_regs[0x10/4] = (uint32_t)GS;
    rt_dma[0x00/4] |= 1; rt_dma[0x30/4] |= 1;             // DMA 두 채널 run
    rt_add(w->wcls, p->vocab_size, p->dim);               // 큰 것부터 (메모리가 모자라면 작은 것이 CPU 로)
    for (int l = 0; l < p->n_layers; l++) {
        rt_add(w->w1 + l, p->hidden_dim, p->dim);
        rt_add(w->w3 + l, p->hidden_dim, p->dim);
        rt_add(w->w2 + l, p->dim, p->hidden_dim);
        rt_add(w->wq + l, p->dim, p->dim);
        rt_add(w->wo + l, p->dim, p->dim);
        rt_add(w->wk + l, kv_dim, p->dim);
        rt_add(w->wv + l, kv_dim, p->dim);
    }
    fprintf(stderr, "[hwrun] 회로에 등록: 행렬 %d개, %.1f MB (min_mac=%lld)\n",
            rt_n_ent, rt_bytes_reg / 1048576.0, rt_min_mac);
}

static void rt_hw_matmul(float* xout, QuantizedTensor* x, QuantizedTensor* w, int n, int d, RtEnt* e) {
    double t0 = rt_now();
    // 1) x 를 회로의 x 버퍼(0x1000~)에 적재. 직전 값과 다른 워드만 쓴다.
    for (int i = 0; i < n / 4; i++) {
        uint32_t word;
        memcpy(&word, x->q + 4 * i, 4);
        if (!rt_xsh_ok[i] || rt_xsh[i] != word) {
            rt_regs[0x1000/4 + i] = word;
            rt_xsh[i] = word; rt_xsh_ok[i] = 1;
        }
    }
    if (rt_sh_cols != (uint32_t)n) { rt_regs[0x0c/4] = (uint32_t)n; rt_sh_cols = (uint32_t)n; }
    double t1 = rt_now();

    // 2) 행 묶음 단위로: 수신 무장 → start → 가중치 송신 → done 대기
    int G = n / GS;
    long long rows_per = rt_max_bytes / n;
    if (rows_per > 32000) rows_per = 32000;               // 회로의 ROWS 한도
    if (rows_per > d) rows_per = d;
    if (rows_per < 1) rows_per = 1;
    for (int r0 = 0; r0 < d; r0 += (int)rows_per) {
        int rn = (d - r0 < rows_per) ? (d - r0) : (int)rows_per;
        if (rt_sh_rows != (uint32_t)rn) { rt_regs[0x08/4] = (uint32_t)rn; rt_sh_rows = (uint32_t)rn; }
        rt_dma[0x48/4] = e->out_phys + (uint32_t)r0 * G * 4;      // S2MM 목적지
        rt_dma[0x58/4] = (uint32_t)rn * G * 4;                    // S2MM 길이 → 수신 시작
        rt_regs[0x00/4] = 1;                                      // CTRL.start
        rt_dma[0x18/4] = e->in_phys + (uint32_t)r0 * n;           // MM2S 원본
        rt_dma[0x28/4] = (uint32_t)rn * n;                        // MM2S 길이 → 송신 시작
        if (rt_hook) rt_hook();
        rt_wait(&rt_regs[0x04/4], 2, "done 이 5초 안에 오지 않음");
        rt_wait(&rt_dma[0x34/4], 2, "S2MM(결과 수신) DMA 가 끝나지 않음");
        rt_wait(&rt_dma[0x04/4], 2, "MM2S(가중치 송신) DMA 가 끝나지 않음");
        if ((rt_dma[0x04/4] | rt_dma[0x34/4]) & 0x70) rt_die("DMA 오류 비트");
        if (rt_regs[0x18/4]) rt_die("회로 ERRORS 레지스터가 0 이 아님");
        rt_cycles += rt_regs[0x20/4];
    }
    double t2 = rt_now();
    rt_sync(e->out_idx, 1);                               // DMA 가 쓴 결과를 CPU 가 새로 읽도록
    double t3 = rt_now();

    // 3) 스케일 복원: matmul_cpu 와 같은 식, 같은 순서
    const int32_t* out = e->out;
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        int in = i * n;
        for (int g = 0; g < G; g++) {
            val += ((float) out[i * G + g]) * w->s[(in + g * GS) / GS] * x->s[g];
        }
        xout[i] = val;
    }
    double t4 = rt_now();
    rt_t_x += t1 - t0; rt_t_wait += t2 - t1; rt_t_sync += t3 - t2; rt_t_rest += t4 - t3;
}

void matmul(float* xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {
    double t0 = rt_now();
    RtEnt* e = NULL;
    if (rt_regs) {
        for (int i = 0; i < rt_n_ent; i++) if (rt_ent[i].key == w->q) { e = &rt_ent[i]; break; }
    }
    if (e) { rt_hw_matmul(xout, x, w, n, d, e); rt_hw_calls++; }
    else   { matmul_cpu(xout, x, w, n, d); rt_cpu_calls++; }
    double dt = rt_now() - t0;
    if (rt_is_cls) { rt_t_cls += dt; rt_cls_hw = (e != NULL); } else { rt_t_oth += dt; }
}

float* forward(Transformer* transformer, int token, int pos);
float* forward_timed(Transformer* transformer, int token, int pos) {
    double t0 = rt_now();
    float* r = forward(transformer, token, pos);
    double dt = rt_now() - t0;
    if (rt_fwd_seen++ == 0) {
        rt_t_cls = rt_t_oth = rt_t_x = rt_t_wait = rt_t_sync = rt_t_rest = 0;
        rt_hw_calls = rt_cpu_calls = 0; rt_cycles = 0;
    } else { rt_t_fwd += dt; rt_fwd_calls++; }
    return r;
}

void rt_log_id(int id) { if (rt_n_ids < 8192) rt_ids[rt_n_ids++] = id; }

void rt_report(void) {
    fflush(stdout);
    if (rt_fwd_calls > 0) {
        double k = 1000.0 / rt_fwd_calls;
        fprintf(stderr, "[hwrun] 토큰당 %.2f ms = logits 행렬곱 %.2f ms (%s) + 그 외 행렬곱 %.2f ms + 나머지 %.2f ms  [%ld토큰 평균]\n",
                rt_t_fwd * k, rt_t_cls * k, rt_cls_hw ? "회로" : "CPU", rt_t_oth * k,
                (rt_t_fwd - rt_t_cls - rt_t_oth) * k, rt_fwd_calls);
        if (rt_hw_calls > 0)
            fprintf(stderr, "[hwrun] 회로 호출 토큰당 %.1f회: x 적재 %.2f ms / 회로+DMA 대기 %.2f ms (순수 사이클 %.2f ms) / 캐시 동기화 %.2f ms / 스케일 복원 %.2f ms\n",
                    (double)rt_hw_calls / rt_fwd_calls, rt_t_x * k, rt_t_wait * k,
                    rt_cycles * 1e-5 / rt_fwd_calls, rt_t_sync * k, rt_t_rest * k);
        fprintf(stderr, "RT_STATS toks=%ld fwd_ms=%.4f cls_ms=%.4f oth_ms=%.4f cls_hw=%d hw_calls=%ld cpu_calls=%ld cycles=%llu x_ms=%.4f wait_ms=%.4f sync_ms=%.4f rest_ms=%.4f reg_mats=%d reg_mb=%.2f\n",
                rt_fwd_calls, rt_t_fwd * k, rt_t_cls * k, rt_t_oth * k, rt_cls_hw, rt_hw_calls, rt_cpu_calls,
                rt_cycles, rt_t_x * k, rt_t_wait * k, rt_t_sync * k, rt_t_rest * k, rt_n_ent, rt_bytes_reg / 1048576.0);
    }
    if (getenv("RUNQ_DUMP_IDS")) {
        fprintf(stderr, "RT_IDS");
        for (int i = 0; i < rt_n_ids; i++) fprintf(stderr, " %d", rt_ids[i]);
        fprintf(stderr, "\n");
    }
}
// ============================================================================

'''

C_SERVE = r'''
// ============================================================================
// [hwrun] 대화 서버 모드 (환경변수 RUNQ_SERVE=1)
//   모델과 회로를 한 번만 올려 두고 stdin 으로 요청을 계속 받는다. KV 캐시를 유지하므로
//   이어지는 대화는 새로 들어온 글만 처리한다.
//   요청:  "<최대 생성 토큰> <temperature> <반복 벌점> <reset 0|1> <글 바이트 수>\n" + 글
//   응답(stdout): 생성 글자, 그 사이에 제어 메시지  \x1e ... \x1f
//       \x1eP i n\x1f                   입력 토큰 n개 중 i개 처리함
//       \x1eE gen=.. ms=.. pos=.. cap=.. full=.. stop=..\x1f   한 요청 끝
#include <signal.h>
#ifdef EOS_ID
#define RT_IS_EOS(t) ((t) == EOS_ID || (t) == EOS_ID2)
#define RT_BOS(reset) 0
#else
#define RT_IS_EOS(t) ((t) == 1)
#define RT_BOS(reset) (reset)
#endif
static volatile sig_atomic_t rt_stop = 0;
static void rt_on_stop(int sig) { (void)sig; rt_stop = 1; }

void rt_serve(Transformer* tr, Tokenizer* tk, Sampler* sp) {
    int cap = tr->config.seq_len, vocab = tr->config.vocab_size;
    int* hist = (int*)calloc(cap + 1, sizeof(int));
    int pos = 0;
    char hdr[160];
    signal(SIGUSR1, rt_on_stop);
    printf("\x1eR cap=%d hw=%d mats=%d mb=%.1f\x1f", cap, rt_regs ? 1 : 0, rt_n_ent, rt_bytes_reg / 1048576.0);
    fflush(stdout);
    while (fgets(hdr, sizeof(hdr), stdin)) {
        int steps = 0, reset = 0, nbytes = 0;
        float temp = 0.0f, pen = 1.0f;
        if (sscanf(hdr, "%d %f %f %d %d", &steps, &temp, &pen, &reset, &nbytes) != 5 || nbytes < 0) continue;
        char* text = (char*)malloc(nbytes + 1);
        if (fread(text, 1, nbytes, stdin) != (size_t)nbytes) { free(text); break; }
        text[nbytes] = 0;
        if (reset) pos = 0;
        rt_stop = 0;
        sp->temperature = temp;
        int n = 0, gen = 0, full = 0;
        int* toks = (int*)malloc((nbytes + 3) * sizeof(int));
        if (nbytes > 0) encode(tk, text, RT_BOS(pos == 0), 0, toks, &n);
        double t0 = rt_now();
        float* logits = NULL;
        for (int i = 0; i < n && !rt_stop; i++) {            // 1) 새로 들어온 글을 읽는다
            if (pos >= cap) { full = 1; break; }
            hist[pos] = toks[i];
            logits = forward_timed(tr, toks[i], pos++);
            printf("\x1eP %d %d\x1f", i + 1, n); fflush(stdout);
        }
        double t1 = rt_now();
        while (logits && !full && !rt_stop && gen < steps) {  // 2) 이어서 생성한다
            if (pen > 1.0f) {                                 // 최근에 나온 토큰이 반복되지 않게
                int from = pos > 64 ? pos - 64 : 0;
                for (int i = from; i < pos; i++) {
                    int t = hist[i];
                    if (t >= 0 && t < vocab) {
                        if (logits[t] > 0) logits[t] /= pen; else logits[t] *= pen;
                        hist[i] = -1 - t;                     // 같은 토큰에 두 번 적용하지 않도록 표시
                    }
                }
                for (int i = from; i < pos; i++) if (hist[i] < 0) hist[i] = -1 - hist[i];
            }
            int next = sample(sp, logits);
            if (RT_IS_EOS(next)) break;
            if (pos >= cap) { full = 1; break; }
            safe_printf(decode(tk, hist[pos > 0 ? pos - 1 : 0], next)); fflush(stdout);
            hist[pos] = next;
            logits = forward_timed(tr, next, pos++);
            gen++;
        }
        double t2 = rt_now();
        printf("\x1e" "E gen=%d in=%d in_ms=%.0f ms=%.0f pos=%d cap=%d full=%d stop=%d\x1f",
               gen, n, (t1 - t0) * 1000, (t2 - t1) * 1000, pos, cap, full, rt_stop ? 1 : 0);
        fflush(stdout);
        free(toks); free(text);
    }
    free(hist);
}
// ============================================================================

'''


def _sub1(src, old, new, count=1):
    assert src.count(old) >= count, f"패치 지점을 찾지 못함: {old!r}"
    return src.replace(old, new, count)


def patch_source(src):
    """runq.c / runq_smol.c 공통 패치. 원본 계산 코드는 건드리지 않고 이름만 바꿔 감싼다."""
    assert "rt_hw_config" not in src, "이미 패치된 파일"
    src = _sub1(src, "void matmul(float* xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {",
                "void matmul_cpu(float* xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {")
    src = _sub1(src, "float* forward(Transformer* transformer, int token, int pos) {",
                C_BLOCK + "float* forward(Transformer* transformer, int token, int pos) {")
    src = _sub1(src, "matmul(s->logits, &s->xq, w->wcls, dim, p->vocab_size);",
                "rt_is_cls = 1; matmul(s->logits, &s->xq, w->wcls, dim, p->vocab_size); rt_is_cls = 0;")
    n = src.count("float* logits = forward(transformer, token, pos);")
    assert n >= 1
    src = src.replace("float* logits = forward(transformer, token, pos);",
                      "float* logits = forward_timed(transformer, token, pos);")
    src = _sub1(src, "        token = next;\n", "        token = next; rt_log_id(next);\n")   # generate() 안의 첫 번째
    src = _sub1(src, "build_transformer(&transformer, checkpoint_path);\n",
                "build_transformer(&transformer, checkpoint_path);\n    rt_register_all(&transformer);\n")
    src = _sub1(src, "    free_sampler(&sampler);\n", "    rt_report();\n    free_sampler(&sampler);\n")
    src = _sub1(src, "void error_usage() {", C_SERVE + "void error_usage() {")
    src = _sub1(src, "        generate(&transformer, &tokenizer, &sampler, prompt, steps);\n",
                "        if (getenv(\"RUNQ_SERVE\")) rt_serve(&transformer, &tokenizer, &sampler);\n"
                "        else generate(&transformer, &tokenizer, &sampler, prompt, steps);\n")
    return src


def names(csrc):
    stem = os.path.splitext(os.path.basename(csrc))[0]
    d = os.path.dirname(os.path.abspath(csrc))
    return (os.path.join(d, stem + "_hw.c"), os.path.join(d, stem + "_t"),
            os.path.join(d, "lib" + stem + "_hw.so"))


def build(csrc, force=False):
    out_c, exe, lib = names(csrc)
    newest = max(os.path.getmtime(csrc), os.path.getmtime(os.path.abspath(__file__)))
    if not force and all(os.path.exists(p) and os.path.getmtime(p) >= newest for p in (out_c, exe, lib)):
        return exe, lib
    print(f"[build] {csrc} → {os.path.basename(out_c)} 패치 후 컴파일 (보드에서는 1~2분)", flush=True)
    with open(csrc, encoding="utf-8") as f:
        patched = patch_source(f.read())
    with open(out_c, "w", encoding="utf-8") as f:
        f.write(patched)
    subprocess.check_call(["gcc", "-O3", "-o", exe, out_c, "-lm"])
    subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", "-Dmain=runq_main", "-o", lib, out_c, "-lm"])
    print(f"[build] 완료: {os.path.basename(exe)}, {os.path.basename(lib)}", flush=True)
    return exe, lib


# ============================================================================
# 2. 실행 (회로 연결)
# ============================================================================
ALLOC_T = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32))
SYNC_T = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int)
HOOK_T = ctypes.CFUNCTYPE(None)


def run_lib(lib_path, argv, hw=None):
    """lib 의 runq_main(argv) 를 호출한다. hw 가 있으면 먼저 회로 연결을 설정한다.
    hw = dict(regs=주소, dma=주소, allocate=함수(shape, dtype), max_bytes=정수, min_mac=정수, hook=함수|None)"""
    import numpy as np
    lib = ctypes.CDLL(os.path.abspath(lib_path))
    keep = []                                             # 버퍼와 콜백이 GC 되지 않게 붙잡아 둔다
    if hw is not None:
        bufs = []

        def _alloc(nbytes, phys_p):
            try:
                b = hw["allocate"](shape=(nbytes,), dtype=np.uint8)
            except Exception as ex:                       # CMA 부족 등
                print(f"[hwrun] allocate({nbytes}) 실패: {ex}", file=sys.stderr)
                return 0
            bufs.append(b)
            pa = getattr(b, "physical_address", None)
            if pa is None:
                pa = getattr(b, "device_address")
            phys_p[0] = pa
            return b.ctypes.data

        def _sync(index, mode):
            b = bufs[index]
            fn = getattr(b, "invalidate" if mode else "flush", None)
            if fn is not None:
                fn()

        cbs = [ALLOC_T(_alloc), SYNC_T(_sync), HOOK_T(hw["hook"]) if hw.get("hook") else HOOK_T(0)]
        keep += [bufs, cbs]
        lib.rt_hw_config.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ALLOC_T, SYNC_T, HOOK_T,
                                     ctypes.c_longlong, ctypes.c_longlong]
        lib.rt_hw_config.restype = None
        lib.rt_hw_config(hw["regs"], hw["dma"], cbs[0], cbs[1], cbs[2],
                         int(hw.get("min_mac", 0)), int(hw["max_bytes"]))
    args = [b"runq"] + [a.encode("utf-8") for a in argv]
    arr = (ctypes.c_char_p * (len(args) + 1))(*args, None)
    sys.stdout.flush()
    rc = lib.runq_main(len(args), arr)
    ctypes.CDLL(None).fflush(None)
    return rc, keep


def open_fpga(bit, ip_name=None, dma_name=None, fclk=0.0):
    from pynq import Overlay, allocate, Clocks
    ol = Overlay(bit)
    before = Clocks.fclk0_mhz
    if fclk > 0:
        Clocks.fclk0_mhz = fclk
    print(f"[hwrun] PL 클럭 fclk0: 적재 직후 {before:.2f} MHz → 사용 {Clocks.fclk0_mhz:.2f} MHz", file=sys.stderr)
    print(f"RT_FCLK {Clocks.fclk0_mhz:.4f}", file=sys.stderr)
    ip = getattr(ol, ip_name) if ip_name else next(getattr(ol, n) for n in ol.ip_dict if "gemv" in n.lower())
    dma = getattr(ol, dma_name) if dma_name else next(getattr(ol, n) for n in ol.ip_dict if "dma" in n.lower())
    ver = ip.read(0x2C)
    assert ver == 0x00010000, f"회로 버전 레지스터 불일치 (0x{ver:08x})"
    assert ip.mmio.array.nbytes >= 0x1800, "가속기 주소 범위가 8KB 미만"
    ip.write(0x00, 2)                                     # soft reset
    ip.write(0x14, 0)                                     # MODE = 0
    return dict(regs=ip.mmio.array.ctypes.data, dma=dma.mmio.array.ctypes.data, allocate=allocate,
                max_bytes=getattr(dma, "buffer_max_size", 1 << 14), _keep=(ol, ip, dma))


def cmd_run(a):
    hw = None
    if a.backend == "fpga":
        hw = open_fpga(a.bit, a.ip, a.dma, a.fclk)
        hw["min_mac"] = a.min_mac
    rc, _keep = run_lib(a.lib, a.rest, hw)
    sys.exit(rc)


# ============================================================================
# 3. 반복 측정 + 일치 검사
# ============================================================================
PRESETS = {
    "15m": dict(modes="cpu,hw-logits,hw-all", src="runq.c", bin="stories15M_q80.bin", tok="tokenizer.bin", n=50, logits_mac=1000000,
                prompts=["Once upon a time", "One day, a little girl named Lily",
                         "The big brown dog", "Tom and his mom went to the park",
                         "There was a tiny bird who"]),
    "smol": dict(modes="cpu,hw-logits", src="runq_smol.c", bin="smollm2_135m_q80.bin", tok="tokenizer_smol.bin", n=50,
                 logits_mac=20000000,
                 prompts=["Gravity is", "The capital of France is", "Once upon a time, there was",
                          "Water boils at", "The main purpose of a computer is"]),
}


def one_run(mode, P, exe, lib, prompt, n, a):
    tail = [P["bin"], "-z", P["tok"], "-t", "0", "-n", str(n), "-i", prompt]
    if mode == "cpu":
        cmd = [exe] + tail
    else:
        mac = P["logits_mac"] if mode == "hw-logits" else 0
        cmd = [sys.executable, os.path.abspath(__file__), "run", "--lib", lib, "--backend", "fpga",
               "--bit", a.bit, "--fclk", str(a.fclk), "--min-mac", str(mac), "--"] + tail
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       env=dict(os.environ, RUNQ_DUMP_IDS="1"))
    err = r.stderr.decode("utf-8", "replace")
    if r.returncode != 0:
        raise RuntimeError(f"{mode} 실행 실패 (코드 {r.returncode})\n{err[-1500:]}")
    m = re.search(r"achieved tok/s: ([\d.]+)", err)
    st = re.search(r"RT_STATS (.*)", err)
    ids = re.search(r"RT_IDS(.*)", err)
    stats = {k: float(v) for k, v in (kv.split("=") for kv in st.group(1).split())} if st else {}
    fc = re.search(r"RT_FCLK ([\d.]+)", err)
    stats["fclk"] = float(fc.group(1)) if fc else 0.0
    return dict(toks=float(m.group(1)) if m else float("nan"), stats=stats,
                ids=ids.group(1).split() if ids else [], text=r.stdout, err=err)


def cmd_bench(a):
    P = dict(PRESETS[a.model])
    for k in ("src", "bin", "tok"):
        assert os.path.exists(P[k]), f"{P[k]} 파일이 이 폴더에 없음"
    exe, lib = build(P["src"])
    n = a.n or P["n"]
    prompts = P["prompts"][:a.runs]
    modes = (a.modes or P["modes"]).split(",")
    log = open(f"bench_{a.model}.txt", "w", encoding="utf-8")

    def say(s=""):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    say(f"=== {a.model}: {P['bin']} / 프롬프트 {len(prompts)}개 x {n}토큰 / greedy(-t 0) ===")
    res = {}
    for mode in modes:
        res[mode] = []
        for i, pr in enumerate(prompts):
            try:
                r = one_run(mode, P, exe, lib, pr, n, a)
            except RuntimeError as ex:
                say(f"[{mode}] 중단: {ex}")
                res[mode] = None
                break
            res[mode].append(r)
            s = r["stats"]
            say(f"[{mode:9s}] {i + 1}/{len(prompts)}  {r['toks']:7.3f} tok/s  토큰당 {s.get('fwd_ms', 0):8.2f} ms "
                f"(logits {s.get('cls_ms', 0):7.2f} / 그외 행렬곱 {s.get('oth_ms', 0):7.2f})  생성 {len(r['ids'])}토큰")
            for line in r["err"].splitlines():
                if line.startswith("[hwrun]"):
                    log.write("    " + line + "\n")

    say()
    say("--- 속도 (프롬프트별 1회, 평균과 범위) ---")
    say(f"{'모드':10s} {'tok/s 평균':>10s} {'최소':>8s} {'최대':>8s} {'표준편차':>8s} {'토큰당ms':>9s} "
        f"{'logits':>8s} {'그외곱':>8s} {'나머지':>7s} {'배속':>6s}")
    base = None
    for mode in modes:
        rs = res.get(mode)
        if not rs:
            continue
        v = [r["toks"] for r in rs]
        mean = statistics.mean(v)
        sd = statistics.stdev(v) if len(v) > 1 else 0.0
        g = lambda k: statistics.mean(r["stats"].get(k, 0.0) for r in rs)
        if base is None:
            base = mean
        say(f"{mode:10s} {mean:10.3f} {min(v):8.3f} {max(v):8.3f} {sd:8.3f} {g('fwd_ms'):9.2f} "
            f"{g('cls_ms'):8.2f} {g('oth_ms'):8.2f} {g('fwd_ms') - g('cls_ms') - g('oth_ms'):7.2f} {mean / base:6.2f}")
    for mode in modes:
        rs = res.get(mode)
        if rs and rs[0]["stats"].get("hw_calls", 0) > 0:
            g = lambda k: statistics.mean(r["stats"].get(k, 0.0) for r in rs)
            s0 = rs[0]["stats"]
            say(f"  {mode}: 회로 등록 {int(s0['reg_mats'])}개 {s0['reg_mb']:.1f}MB, 토큰당 회로 호출 "
                f"{g('hw_calls') / g('toks'):.1f}회, x 적재 {g('x_ms'):.2f} / 회로+DMA 대기 {g('wait_ms'):.2f} "
                f"(순수 사이클 {g('cycles') / g('toks') * 1e-5:.2f}) / 캐시 동기화 {g('sync_ms'):.2f} / "
                f"스케일 복원 {g('rest_ms'):.2f} ms")
            say(f"  {mode}: PL 클럭 설정값 {s0['fclk']:.1f} MHz, 실측(사이클 수 / 대기 시간) "
                f"{g('cycles') / g('toks') / max(g('wait_ms'), 1e-9) / 1000:.1f} MHz")

    if res.get("cpu"):
        say()
        say("--- 결과 일치 (CPU 단독 대비, 토큰 ID 비교) ---")
        for mode in modes:
            rs = res.get(mode)
            if mode == "cpu" or not rs:
                continue
            same = sum(1 for c, h in zip(res["cpu"], rs) if c["ids"] == h["ids"] and c["text"] == h["text"])
            tok = sum(len(c["ids"]) for c in res["cpu"][:len(rs)])
            say(f"{mode:10s} 프롬프트 {same}/{len(rs)} 일치 (비교한 토큰 {tok}개)")
            for c, h, pr in zip(res["cpu"], rs, prompts):
                if c["ids"] != h["ids"]:
                    k = next((j for j, (x, y) in enumerate(zip(c["ids"], h["ids"])) if x != y),
                             min(len(c["ids"]), len(h["ids"])))
                    say(f"    불일치: \"{pr}\" 의 {k}번째 토큰부터")
    say()
    say("--- 생성 예 (cpu, 첫 프롬프트) ---")
    if res.get("cpu"):
        say(res["cpu"][0]["text"].decode("utf-8", "replace").strip())
    say(f"\n(전체 기록: bench_{a.model}.txt)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="C 파일 패치 + 컴파일")
    b.add_argument("src")
    r = sub.add_parser("run", help="공유 라이브러리로 실행 (-- 뒤는 runq 인자 그대로)")
    r.add_argument("--lib", required=True)
    r.add_argument("--backend", choices=["cpu", "fpga"], default="fpga")
    r.add_argument("--bit", default="gemv.bit")
    r.add_argument("--ip", default=None)
    r.add_argument("--dma", default=None)
    r.add_argument("--fclk", type=float, default=0.0, help="PL 클럭을 이 값(MHz)으로 설정 (0 = 그대로)")
    r.add_argument("--min-mac", type=int, default=0, help="행x열이 이 값 이상인 행렬만 회로로 (0 = 전부)")
    r.add_argument("rest", nargs=argparse.REMAINDER)
    c = sub.add_parser("bench", help="반복 측정 + 일치 검사")
    c.add_argument("model", choices=sorted(PRESETS))
    c.add_argument("--modes", default=None, help="쉼표로 구분: cpu,hw-logits,hw-all")
    c.add_argument("--runs", type=int, default=5, help="프롬프트 수 (최대 5)")
    c.add_argument("-n", type=int, default=0, help="프롬프트당 토큰 수 (기본 50)")
    c.add_argument("--bit", default="gemv.bit")
    c.add_argument("--fclk", type=float, default=0.0, help="PL 클럭을 이 값(MHz)으로 설정 (0 = 그대로)")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.src, force=True)
    elif a.cmd == "run":
        if a.rest and a.rest[0] == "--":
            a.rest = a.rest[1:]
        cmd_run(a)
    else:
        cmd_bench(a)


if __name__ == "__main__":
    main()
