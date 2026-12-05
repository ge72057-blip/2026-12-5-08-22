/*
 * zui_speech：目非（ZUI）自用的"语音转文字 / 文字转语音"原生封装层。
 *
 * 目的：把 sherpa-onnx v2.0.2 的 C 接口再包一层"只用基础类型"的接口，
 *   1) C# 那边只需要传 字符串 / 整数 / 小数 / 浮点数组，不用手写 sherpa 那些巨大的结构体
 *      （结构体字节布局只要差一点就会闪退，把它们留在 C 里，由编译器按 2.0.2 的头文件保证正确）；
 *   2) 两端共用同一套接口：电脑端 zui_speech.dll，安卓端 libzui_speech.so；
 *   3) 版本号锁死 2.0.2：编译时用的就是 v2.0.2 标签的头文件和源码。
 *
 * 线程规则：同一个句柄（识别器 / 合成器）同一时刻只能被一个线程使用，C# 那边已经加锁；
 *           不同句柄之间互不影响。
 * 字符串规则：所有字符串都是 UTF-8，以 '\0' 结尾。
 * 返回值规则：创建函数失败返回 NULL，并把原因写进 err；其余函数见各自说明。
 */
#ifndef ZUI_SPEECH_H_
#define ZUI_SPEECH_H_

#include <stdint.h>

#if defined(_WIN32)
#define ZUI_API __declspec(dllexport)
#else
#define ZUI_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* 封装层自己的接口版本。C# 那边会核对，不一致就拒绝使用，避免"库和代码不是一套"。 */
#define ZUI_SPEECH_ABI_VERSION 1

ZUI_API int32_t zui_speech_abi(void);
/* 底层 sherpa-onnx 的版本号字符串（应为 "2.0.2"）。返回的指针不用释放。 */
ZUI_API const char *zui_speech_sherpa_version(void);

/* 释放本库返回给调用方的内存（目前只有 zui_tts_generate 的采样数组）。 */
ZUI_API void zui_free(void *p);

/* ===================== 语音转文字（VAD 切句 + 非流式 Paraformer）===================== */

/*
 * 创建识别器。
 *   model        模型文件，例如 model.int8.onnx
 *   tokens       词表，例如 tokens.txt
 *   vad_model    silero_vad.onnx
 *   itn_fst      数字规整规则（itn_zh_number.fst），不需要时传 NULL 或 ""
 *   num_threads  识别用线程数（演示程序用 1）
 *   vad_*        切句参数。演示程序的值：threshold 0.5、min_silence 0.25、min_speech 0.25、max_speech 5.0
 *                传 0 或负数表示"用演示程序的值"。
 * 输入音频固定：16000 Hz、单声道、float，范围 [-1, 1]。
 */
ZUI_API void *zui_asr_create(const char *model, const char *tokens,
                             const char *vad_model, const char *itn_fst,
                             int32_t num_threads, float vad_threshold,
                             float vad_min_silence, float vad_min_speech,
                             float vad_max_speech, char *err, int32_t err_len);
ZUI_API void zui_asr_destroy(void *h);

/* 送入一段音频（任意长度）。内部按 512 个采样一窗喂给 VAD；每切出一句就立刻识别，
 * 所以这个调用可能耗时（一句话通常几十到几百毫秒），请放在后台线程。成功返回 0。 */
ZUI_API int32_t zui_asr_accept(void *h, const float *samples, int32_t n);

/* 当前是否检测到有人在说话（用来在界面上亮"正在听"）。 */
ZUI_API int32_t zui_asr_is_speaking(void *h);

/* 取走一条识别结果。
 *   返回 >=0：文字的字节数（UTF-8，已写入 buf，并以 '\0' 结尾），同时写出 start_sec / dur_sec；
 *   返回 -1：暂时没有结果；
 *   返回 -2：buf 太小（这条结果不会被取走；用 zui_asr_peek_len 查到需要的大小，换够大的 buf 再取）。 */
ZUI_API int32_t zui_asr_poll(void *h, char *buf, int32_t buf_len,
                             float *start_sec, float *dur_sec);
/* 下一条结果需要的 buf 大小（含结尾 '\0'）；没有结果返回 0。 */
ZUI_API int32_t zui_asr_peek_len(void *h);

/* 说完了：把 VAD 里还没吐出来的最后一句也识别掉。之后再用 poll 取结果。 */
ZUI_API int32_t zui_asr_flush(void *h);

/* 清空 VAD 状态和待取结果，准备重新开始一段。 */
ZUI_API void zui_asr_reset(void *h);

/* ===================== 文字转语音（离线合成）===================== */

/*
 * 创建合成器。config 是多行文本，每行 "键=值"（值里不能有换行），键如下：
 *   kind            必填：vits | matcha | kokoro
 *   num_threads     线程数，默认 1
 *   rule_fsts       文本规整规则文件（可多个，英文逗号分隔），可选
 *   rule_fars       可选
 *   max_num_sentences  每次生成的句数，默认 1
 *   ---- kind=vits ----
 *   model  lexicon  tokens  data_dir  dict_dir
 *   noise_scale(0.667)  noise_scale_w(0.8)  length_scale(1.0)
 *   ---- kind=matcha ----
 *   acoustic_model  vocoder  lexicon  tokens  data_dir  dict_dir
 *   noise_scale(0.667)  length_scale(1.0)
 *   ---- kind=kokoro ----
 *   model  voices  tokens  data_dir  dict_dir  lexicon  lang   length_scale(1.0)
 * 没写的路径视为空。
 */
ZUI_API void *zui_tts_create(const char *config, char *err, int32_t err_len);
ZUI_API void zui_tts_destroy(void *h);
ZUI_API int32_t zui_tts_sample_rate(void *h);
ZUI_API int32_t zui_tts_num_speakers(void *h);

/* 合成一段文字。成功返回 0，并给出采样数组（单声道 float，[-1,1]）和个数；
 * 采样数组由本库分配，用完必须交给 zui_free。失败返回非 0。 */
ZUI_API int32_t zui_tts_generate(void *h, const char *text, int32_t speaker_id,
                                 float speed, float **out_samples, int32_t *out_n);

#ifdef __cplusplus
}
#endif

#endif /* ZUI_SPEECH_H_ */
