#!/usr/bin/env python3
"""
make_tokenizer_bin.py — HF byte-level BPE 토크나이저(tokenizer.json) →
                        runq_smol 용 tokenizer.bin 변환 + 정확도 자가검증

사용:
    python make_tokenizer_bin.py --hf ./SmolLM2-135M --out tokenizer_smol.bin --check

출력 포맷 (llama2.c tokenizer.bin 과 동일):
    int32 max_token_length, 이후 토큰 ID 순서대로 [float32 score][int32 len][bytes]
  - bytes : 토큰의 "원시 바이트" (GPT-2 식 Ġ 같은 표시 문자를 실제 바이트로 복원)
  - score : -(BPE merge 순위). runq 의 "score 가장 높은 쌍부터 병합" = BPE 병합 순서
            merge 로 만들어지지 않는 토큰(기본 바이트, 특수 토큰)은 -3e10 (병합 대상 제외)

--check : runq_smol.c 의 인코더를 파이썬으로 똑같이 옮긴 것과 HF 토크나이저의 결과를
          여러 문장에서 비교해 일치율을 보고한다 (tokenizers 라이브러리 필요).
"""
import argparse
import json
import os
import struct

NO_MERGE = -3e10


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def load(tok_json):
    tj = json.load(open(tok_json, encoding="utf-8"))
    model = tj["model"]
    assert model["type"] == "BPE", f"BPE 가 아님: {model['type']}"
    vocab = model["vocab"]
    merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in model["merges"]]
    added = {a["id"]: a["content"] for a in tj.get("added_tokens", [])}
    info = {k: (tj.get(k) or {}).get("type") for k in ("normalizer", "pre_tokenizer", "post_processor", "decoder")}
    pre = tj.get("pre_tokenizer") or {}
    if pre.get("type") == "Sequence":
        info["pre_tokenizer"] = "Sequence[" + ",".join(p.get("type", "?") for p in pre.get("pretokenizers", [])) + "]"
    return vocab, merges, added, info


def build_table(vocab, merges, added, vocab_size):
    dec = {c: b for b, c in bytes_to_unicode().items()}
    id2str = {i: s for s, i in vocab.items()}
    for i, s in added.items():
        id2str.setdefault(i, s)
    rank = {}
    for r, (a, b) in enumerate(merges):
        i = vocab.get(a + b)
        if i is not None and i not in rank:
            rank[i] = r
    raws, scores = [], []
    for i in range(vocab_size):
        s = id2str.get(i)
        if s is None:
            raw = f"<|unused{i}|>".encode()
        elif i in added:
            raw = s.encode("utf-8")
        else:
            try:
                raw = bytes(dec[ch] for ch in s)
            except KeyError:
                raw = s.encode("utf-8")
        if len(raw) == 0 or b"\0" in raw:      # C 문자열로 표현 불가 → 자리표시자
            raw = f"<|raw{i}|>".encode()
        raws.append(raw)
        scores.append(float(-rank[i]) if (i in rank and i not in added) else NO_MERGE)
    return raws, scores


def write_bin(path, raws, scores):
    with open(path, "wb") as f:
        f.write(struct.pack("I", max(len(r) for r in raws)))
        for r, s in zip(raws, scores):
            f.write(struct.pack("fI", s, len(r)))
            f.write(r)


# ---------------------------------------------- runq_smol.c 인코더의 파이썬 포트
def _cls(c):
    if c in b" \t\n\r\v\f":
        return 0
    if c >= 0x80 or (65 <= c <= 90) or (97 <= c <= 122):
        return 1
    if 48 <= c <= 57:
        return 2
    return 3


def _pretoken_len(s, i):
    n_all = len(s)
    c = s[i]
    g = lambda k: s[i + k] if i + k < n_all else 0
    if c == 0x27:
        if g(1) in b"stmd" and g(1) != 0:
            return 2
        if (g(1), g(2)) in ((0x72, 0x65), (0x76, 0x65), (0x6C, 0x6C)):
            return 3
    lead = 1 if (c == 0x20 and g(1) != 0 and _cls(g(1)) != 0) else 0
    k = _cls(g(lead))
    if k != 0:
        n = lead
        while i + n < n_all and _cls(s[i + n]) == k:
            n += 1
        return n
    n = 0
    while i + n < n_all and _cls(s[i + n]) == 0:
        n += 1
    if i + n < n_all and n > 1:
        return n - 1
    return n


def c_style_encode(text, raws, scores, lookup):
    s = text.encode("utf-8")
    out = []
    i = 0
    while i < len(s):
        if s[i:i + 2] == b"<|":
            q = s.find(b"|>", i + 2)
            if q != -1 and (q - i) < 40:
                tid = lookup.get(s[i:q + 2])
                if tid is not None:
                    out.append(tid)
                    i = q + 2
                    continue
        n = max(1, _pretoken_len(s, i))
        for k in range(1, n):
            if s[i + k:i + k + 2] == b"<|":
                n = k
                break
        toks = [lookup[bytes([b])] for b in s[i:i + n] if bytes([b]) in lookup]
        while True:
            best, bid, bidx = -1e10, -1, -1
            for j in range(len(toks) - 1):
                tid = lookup.get(raws[toks[j]] + raws[toks[j + 1]])
                if tid is not None and scores[tid] > best:
                    best, bid, bidx = scores[tid], tid, j
            if bidx == -1:
                break
            toks[bidx:bidx + 2] = [bid]
        out += toks
        i += n
    return out


CHECK_TEXTS = [
    "Gravity is",
    "Hello, world! This is a test of the tokenizer.",
    "The quick brown fox jumps over the lazy dog.",
    "What is the capital of France? It's Paris, isn't it?",
    "In 2024, the model had 135 million parameters (approx. 1.35e8).",
    "def add(a, b):\n    return a + b\n\nprint(add(2, 3))",
    "Line one.\n\nLine two after a blank line.  Two spaces here.",
    "<|im_start|>user\nWhat is gravity?<|im_end|>\n<|im_start|>assistant\n",
    "Email me at someone@example.com or visit https://example.org/page?id=42.",
    "She said: \"I'll be there at 5:30pm; don't wait!\"",
    "FPGA accelerators use DSP48 slices for int8 x int8 multiply-accumulate.",
    "Once upon a time, there was a little girl named Lily.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True, help="tokenizer.json 이 있는 모델 폴더")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab-size", type=int, default=None, help="기본: config.json 의 vocab_size")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    tok_json = os.path.join(args.hf, "tokenizer.json")
    vocab, merges, added, info = load(tok_json)
    vs = args.vocab_size
    if vs is None:
        cfg = os.path.join(args.hf, "config.json")
        vs = json.load(open(cfg))["vocab_size"] if os.path.exists(cfg) else max(max(vocab.values()), max(added or {0: 0})) + 1
    print(f"[tokenizer] vocab {len(vocab)}, merges {len(merges)}, added {len(added)}, 출력 vocab_size {vs}")
    print(f"[tokenizer] 구성: {info}")
    if info.get("normalizer"):
        print("  ⚠ normalizer 가 있음 — runq 는 정규화를 하지 않으므로 --check 결과를 꼭 확인")
    if "ByteLevel" not in str(info.get("pre_tokenizer")):
        print("  ⚠ pre_tokenizer 가 ByteLevel 이 아님 — --check 결과를 꼭 확인")
    print(f"[special] {dict(sorted(added.items())[:8])}")

    raws, scores = build_table(vocab, merges, added, vs)
    write_bin(args.out, raws, scores)
    print(f"[out] {args.out} ({os.path.getsize(args.out)/1024:.1f} KB), max_token_length {max(len(r) for r in raws)}")

    if args.check:
        from tokenizers import Tokenizer
        hf = Tokenizer.from_file(tok_json)
        lookup = {}
        for i, r in enumerate(raws):
            lookup.setdefault(r, i)
        ok = 0
        for t in CHECK_TEXTS:
            ref = hf.encode(t, add_special_tokens=False).ids
            got = c_style_encode(t, raws, scores, lookup)
            same = ref == got
            ok += same
            print(f"  [{'일치' if same else '불일치'}] {t[:50]!r}")
            if not same:
                print(f"      HF  : {ref}\n      runq: {got}")
        print(f"\n[check] {ok}/{len(CHECK_TEXTS)} 문장 일치")
        # 디코드 왕복 확인
        t = CHECK_TEXTS[1]
        ids = c_style_encode(t, raws, scores, lookup)
        back = b"".join(raws[i] for i in ids).decode("utf-8", "replace")
        print(f"[check] 디코드 왕복: {'OK' if back == t else '불일치'}")


if __name__ == "__main__":
    main()
