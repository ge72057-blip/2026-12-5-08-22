#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
zui_speech 真实运行检测（云编译里自动跑，也可以在电脑上手动跑）。

做的事：加载编译出来的库 -> 核对版本 -> 用 sherpa-onnx 官方的 paraformer-zh-2023-09-14 模型识别测试音频
        -> 用 vits-melo-tts-zh_en 合成中文、英文 -> 把合成的中文再识别回文字，确认"声音是能听懂的"。
任何一项不过，退出码为 1，云编译这一步就会变红。

用法：python smoke_test.py --lib <zui_speech.dll 或 libzui_speech.so 的路径> --work <模型下载/解压的目录> --report <报告输出路径>
"""
import argparse
import array
import ctypes as C
import math
import os
import sys
import tarfile
import time
import urllib.request
import wave

REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
ASR_TAR = REL + "/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2"
VAD_URL = REL + "/asr-models/silero_vad.onnx"
TTS_TAR = REL + "/tts-models/vits-melo-tts-zh_en.tar.bz2"

EXPECT_ABI = 1
EXPECT_SHERPA = "2.0.2"


class Report:
    def __init__(self):
        self.lines = []   # (级别, 文字)
        self.failed = []

    def info(self, text):
        print(text, flush=True)
        self.lines.append(("info", text))

    def check(self, name, ok, detail=""):
        mark = "✅" if ok else "❌"
        text = f"{mark} {name}" + (f"  —  {detail}" if detail else "")
        print(text, flush=True)
        self.lines.append(("ok" if ok else "fail", text))
        if not ok:
            self.failed.append(name)
        return ok

    def write(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("ZUI 语音原生库 · 运行检测报告\n")
            f.write("=" * 60 + "\n")
            for _, t in self.lines:
                f.write(t + "\n")
            f.write("=" * 60 + "\n")
            f.write("结论：" + ("全部通过，可以使用" if not self.failed else "未通过：" + "、".join(self.failed)) + "\n")


def download(url, dest, rep):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        rep.info(f"   已有缓存 {os.path.basename(dest)}")
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last = None
    for attempt in range(1, 4):
        try:
            t = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "zui-smoke-test"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest + ".part", "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            os.replace(dest + ".part", dest)
            rep.info(f"   下载 {os.path.basename(dest)} {os.path.getsize(dest) / 1e6:.0f} MB，用时 {time.time() - t:.0f}s")
            return
        except Exception as e:  # noqa
            last = e
            time.sleep(3 * attempt)
    raise RuntimeError(f"下载失败 {url}: {last}")


def extract(tar_path, out_dir, expect_dir, rep):
    if os.path.isdir(os.path.join(out_dir, expect_dir)):
        return
    with tarfile.open(tar_path, "r:bz2") as t:
        try:
            t.extractall(out_dir, filter="data")
        except TypeError:   # 旧版 Python 没有 filter 参数
            t.extractall(out_dir)
    rep.info(f"   解压 {os.path.basename(tar_path)}")


def peak_mem_mb():
    try:
        if sys.platform == "win32":
            from ctypes import wintypes

            class PMC(C.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", C.c_size_t), ("WorkingSetSize", C.c_size_t),
                            ("QuotaPeakPagedPoolUsage", C.c_size_t), ("QuotaPagedPoolUsage", C.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", C.c_size_t), ("QuotaNonPagedPoolUsage", C.c_size_t),
                            ("PagefileUsage", C.c_size_t), ("PeakPagefileUsage", C.c_size_t)]
            pmc = PMC()
            pmc.cb = C.sizeof(PMC)
            h = C.windll.kernel32.GetCurrentProcess()
            C.windll.psapi.GetProcessMemoryInfo(h, C.byref(pmc), pmc.cb)
            return pmc.PeakWorkingSetSize / 1e6
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:  # noqa
        return None


def read_wav16k(path):
    w = wave.open(path, "rb")
    assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "测试音频格式不是 16k 单声道 16bit"
    a = array.array("h")
    a.frombytes(w.readframes(w.getnframes()))
    return [v / 32768.0 for v in a]


def resample_to_16k(x, sr):
    if sr == 16000:
        return x
    step = sr / 16000.0
    n = int(len(x) / step)
    out = []
    for i in range(n):
        p = i * step
        i0 = int(p)
        fr = p - i0
        i1 = min(i0 + 1, len(x) - 1)
        out.append(x[i0] * (1 - fr) + x[i1] * fr)
    return out


class Lib:
    def __init__(self, path):
        L = C.CDLL(path)
        self.L = L
        P = C.POINTER
        L.zui_speech_abi.restype = C.c_int
        L.zui_speech_sherpa_version.restype = C.c_char_p
        L.zui_free.argtypes = [C.c_void_p]
        L.zui_asr_create.restype = C.c_void_p
        L.zui_asr_create.argtypes = [C.c_char_p] * 4 + [C.c_int, C.c_float, C.c_float, C.c_float, C.c_float, C.c_char_p, C.c_int]
        L.zui_asr_destroy.argtypes = [C.c_void_p]
        L.zui_asr_accept.argtypes = [C.c_void_p, P(C.c_float), C.c_int]
        L.zui_asr_is_speaking.argtypes = [C.c_void_p]
        L.zui_asr_peek_len.argtypes = [C.c_void_p]
        L.zui_asr_poll.argtypes = [C.c_void_p, C.c_char_p, C.c_int, P(C.c_float), P(C.c_float)]
        L.zui_asr_flush.argtypes = [C.c_void_p]
        L.zui_asr_reset.argtypes = [C.c_void_p]
        L.zui_tts_create.restype = C.c_void_p
        L.zui_tts_create.argtypes = [C.c_char_p, C.c_char_p, C.c_int]
        L.zui_tts_destroy.argtypes = [C.c_void_p]
        L.zui_tts_sample_rate.argtypes = [C.c_void_p]
        L.zui_tts_num_speakers.argtypes = [C.c_void_p]
        L.zui_tts_generate.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_float, P(P(C.c_float)), P(C.c_int)]

    def transcribe(self, h, x, chunk=1600):
        L = self.L
        L.zui_asr_reset(h)
        out = []
        speaking = False

        def drain():
            s, d = C.c_float(), C.c_float()
            while True:
                n = L.zui_asr_peek_len(h)
                if n == 0:
                    break
                buf = C.create_string_buffer(n)
                r = L.zui_asr_poll(h, buf, n, C.byref(s), C.byref(d))
                assert r == n - 1, "poll 返回的长度不对"
                out.append(buf.value.decode("utf-8"))

        for i in range(0, len(x), chunk):
            seg = x[i:i + chunk]
            arr = (C.c_float * len(seg))(*seg)
            L.zui_asr_accept(h, arr, len(seg))
            speaking = speaking or bool(L.zui_asr_is_speaking(h))
            drain()
        L.zui_asr_flush(h)
        drain()
        return out, speaking


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()

    rep = Report()
    size = f"{os.path.getsize(a.lib) / 1e6:.1f} MB" if os.path.exists(a.lib) else "文件不存在"
    rep.info(f"系统：{sys.platform}  Python {sys.version.split()[0]}  库：{os.path.basename(a.lib)} ({size})")
    try:
        run(a, rep)
    except Exception as e:  # noqa
        import traceback
        rep.check("检测过程没有意外中断", False, f"{type(e).__name__}: {e}")
        traceback.print_exc()
    rep.write(a.report)
    print("\n结论：" + ("全部通过，可以使用" if not rep.failed else "未通过：" + "、".join(rep.failed)))
    return 0 if not rep.failed else 1


def run(a, rep):
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)

    # ---------- 1. 加载与版本 ----------
    t = time.time()
    lib = Lib(os.path.abspath(a.lib))
    L = lib.L
    rep.check("库能被加载", True, f"{time.time() - t:.2f}s")
    abi = L.zui_speech_abi()
    ver = L.zui_speech_sherpa_version().decode()
    rep.check(f"封装接口版本 = {EXPECT_ABI}", abi == EXPECT_ABI, f"实际 {abi}")
    rep.check(f"sherpa-onnx 版本 = {EXPECT_SHERPA}", ver == EXPECT_SHERPA, f"实际 {ver}")

    # ---------- 2. 准备模型 ----------
    rep.info("\n准备模型文件（官方发布页）：")
    asr_tar = os.path.join(work, "paraformer.tar.bz2")
    vad = os.path.join(work, "silero_vad.onnx")
    tts_tar = os.path.join(work, "melo.tar.bz2")
    download(ASR_TAR, asr_tar, rep)
    download(VAD_URL, vad, rep)
    download(TTS_TAR, tts_tar, rep)
    extract(asr_tar, work, "sherpa-onnx-paraformer-zh-2023-09-14", rep)
    extract(tts_tar, work, "vits-melo-tts-zh_en", rep)
    ad = os.path.join(work, "sherpa-onnx-paraformer-zh-2023-09-14")
    md = os.path.join(work, "vits-melo-tts-zh_en")

    # ---------- 3. 语音转文字 ----------
    rep.info("\n语音转文字（paraformer-zh-2023-09-14 int8 + silero VAD）：")
    err = C.create_string_buffer(512)
    bad = L.zui_asr_create(b"/nope/model.onnx", os.path.join(ad, "tokens.txt").encode(), vad.encode(), None, 1, 0, 0, 0, 0, err, 512)
    rep.check("模型路径错误时安全返回空（不崩）", not bad and len(err.value) > 0, err.value.decode("utf-8", "replace")[:40])

    t = time.time()
    h = L.zui_asr_create(os.path.join(ad, "model.int8.onnx").encode(), os.path.join(ad, "tokens.txt").encode(), vad.encode(), None, 1, 0, 0, 0, 0, err, 512)
    if not rep.check("识别器创建成功", bool(h), f"{time.time() - t:.2f}s" if h else err.value.decode("utf-8", "replace")):
        return

    expect = {"0.wav": ["介绍", "研究"], "1.wav": ["金融"], "2.wav": ["金融"]}
    texts = {}
    asr_audio = asr_time = 0.0
    saw_speaking = False
    for name, words in expect.items():
        x = read_wav16k(os.path.join(ad, "test_wavs", name))
        t = time.time()
        out, sp = lib.transcribe(h, x)
        asr_time += time.time() - t
        asr_audio += len(x) / 16000
        saw_speaking = saw_speaking or sp
        joined = "".join(out)
        texts[name] = out
        rep.check(f"识别 {name}", all(w in joined for w in words), " | ".join(out))
    rep.check("能检测到“正在说话”", saw_speaking)
    rep.info(f"   识别速度：音频 {asr_audio:.1f}s，用时 {asr_time:.2f}s，实时率 {asr_time / asr_audio:.2f}（越小越快，<1 表示比说话还快）")

    x0 = read_wav16k(os.path.join(ad, "test_wavs", "0.wav"))
    out_small, _ = lib.transcribe(h, x0, chunk=77)
    rep.check("送入音频的块大小不影响结果", out_small == texts["0.wav"])

    # ---------- 4. 文字转语音 ----------
    rep.info("\n文字转语音（vits-melo-tts-zh_en，中英双语）：")
    cfg = "\n".join([
        "kind=vits",
        f"model={os.path.join(md, 'model.onnx')}",
        f"lexicon={os.path.join(md, 'lexicon.txt')}",
        f"tokens={os.path.join(md, 'tokens.txt')}",
        f"dict_dir={os.path.join(md, 'dict')}",
        "rule_fsts=" + ",".join(os.path.join(md, f) for f in ("date.fst", "number.fst", "phone.fst", "new_heteronym.fst")),
        "num_threads=1",
    ]) + "\n"
    bad_t = L.zui_tts_create(b"kind=foo", err, 512)
    rep.check("配置错误时安全返回空（不崩）", not bad_t and len(err.value) > 0, err.value.decode("utf-8", "replace")[:40])

    t = time.time()
    th = L.zui_tts_create(cfg.encode("utf-8"), err, 512)
    if not rep.check("合成器创建成功", bool(th), f"{time.time() - t:.1f}s" if th else err.value.decode("utf-8", "replace")):
        L.zui_asr_destroy(h)
        return
    sr = L.zui_tts_sample_rate(th)
    rep.check("采样率合理", 16000 <= sr <= 48000, f"{sr} Hz，说话人数 {L.zui_tts_num_speakers(th)}")

    def gen(text):
        p = C.POINTER(C.c_float)()
        n = C.c_int()
        t0 = time.time()
        rc = L.zui_tts_generate(th, text.encode("utf-8"), 0, 1.0, C.byref(p), C.byref(n))
        dt = time.time() - t0
        if rc != 0 or not p or n.value <= 0:
            return None, dt
        samples = C.cast(p, C.POINTER(C.c_float))[:n.value]
        L.zui_free(p)
        return samples, dt

    zh_text = "你好，今天天气不错，我们来测试一下语音合成。"
    zh, dt = gen(zh_text)
    ok = zh is not None
    if ok:
        dur = len(zh) / sr
        peak = max(abs(v) for v in zh)
        finite = all(math.isfinite(v) for v in zh[::50])
        rep.check("合成中文", 1.0 <= dur <= 30.0 and 0.02 <= peak <= 1.5 and finite,
                  f"时长 {dur:.2f}s，峰值 {peak:.2f}，用时 {dt:.2f}s，实时率 {dt / dur:.2f}")
        back, _ = lib.transcribe(h, resample_to_16k([0.0] * 8000 + zh + [0.0] * 8000, sr))
        joined = "".join(back)
        rep.check("合成的中文能被识别回来（声音可懂）", "天气" in joined, joined)
    else:
        rep.check("合成中文", False, "合成失败")

    en, dt = gen("Hello, this is a speech synthesis test.")
    rep.check("合成英文", en is not None and len(en) / sr >= 1.0, f"时长 {len(en) / sr:.2f}s，用时 {dt:.2f}s" if en else "合成失败")

    mem = peak_mem_mb()
    if mem:
        rep.info(f"\n进程内存峰值（识别模型 + 合成模型同时加载）：{mem:.0f} MB")
    L.zui_tts_destroy(th)
    L.zui_asr_destroy(h)
    rep.check("释放资源没有崩溃", True)
    rep.info("\n未覆盖：itn_zh_number.fst（数字规整）这里没有该文件，没测；安卓真机运行不在云端检测范围内。")


if __name__ == "__main__":
    sys.exit(main())
