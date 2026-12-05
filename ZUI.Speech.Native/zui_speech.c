/*
 * zui_speech.c —— 见 zui_speech.h。
 * 纯 C 编写；链接的 sherpa-onnx 必须是 v2.0.2（头文件里的结构体布局由编译器保证与之一致）。
 */
#include "zui_speech.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sherpa-onnx/c-api/c-api.h"

/* ----------------------------- 小工具 ----------------------------- */

static void set_err(char *err, int32_t err_len, const char *msg) {
  if (err && err_len > 0) {
    snprintf(err, (size_t)err_len, "%s", msg ? msg : "");
  }
}

static const char *or_empty(const char *s) { return s ? s : ""; }

static char *dup_str(const char *s, size_t n) {
  char *p = (char *)malloc(n + 1);
  if (!p) return NULL;
  memcpy(p, s, n);
  p[n] = '\0';
  return p;
}

/* 去掉首尾空白（空格、制表、换行），原地处理，返回新起点和长度。 */
static const char *trim(const char *s, size_t *len) {
  size_t n = strlen(s);
  while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\r' || s[n - 1] == '\n')) --n;
  while (n > 0 && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) { ++s; --n; }
  *len = n;
  return s;
}

int32_t zui_speech_abi(void) { return ZUI_SPEECH_ABI_VERSION; }

const char *zui_speech_sherpa_version(void) { return SherpaOnnxGetVersionStr(); }

void zui_free(void *p) { free(p); }

/* ============================ 语音转文字 ============================ */

#define ASR_WINDOW 512 /* silero VAD 每次吃 512 个采样（16k 下 32 毫秒） */
#define ASR_RATE 16000

typedef struct {
  char *text;
  float start;
  float dur;
} AsrItem;

typedef struct {
  const SherpaOnnxOfflineRecognizer *rec;
  const SherpaOnnxVoiceActivityDetector *vad;
  float carry[ASR_WINDOW]; /* 不足一窗的尾巴，留到下次凑够 */
  int32_t carry_n;
  AsrItem *q; /* 待取结果队列（环形用 head + count） */
  int32_t q_cap;
  int32_t q_head;
  int32_t q_count;
} Asr;

static int asr_push(Asr *a, const char *text, size_t n, float start, float dur) {
  if (a->q_count == a->q_cap) {
    int32_t cap = a->q_cap ? a->q_cap * 2 : 8;
    AsrItem *nq = (AsrItem *)malloc(sizeof(AsrItem) * (size_t)cap);
    if (!nq) return -1;
    for (int32_t i = 0; i < a->q_count; ++i) {
      nq[i] = a->q[(a->q_head + i) % a->q_cap];
    }
    free(a->q);
    a->q = nq;
    a->q_cap = cap;
    a->q_head = 0;
  }
  char *copy = dup_str(text, n);
  if (!copy) return -1;
  AsrItem *it = &a->q[(a->q_head + a->q_count) % a->q_cap];
  it->text = copy;
  it->start = start;
  it->dur = dur;
  a->q_count++;
  return 0;
}

static void asr_clear_queue(Asr *a) {
  for (int32_t i = 0; i < a->q_count; ++i) {
    free(a->q[(a->q_head + i) % a->q_cap].text);
  }
  a->q_head = 0;
  a->q_count = 0;
}

/* 把 VAD 里已经切好的整句取出来逐句识别。 */
static void asr_drain(Asr *a) {
  while (!SherpaOnnxVoiceActivityDetectorEmpty(a->vad)) {
    const SherpaOnnxSpeechSegment *seg = SherpaOnnxVoiceActivityDetectorFront(a->vad);
    if (seg) {
      if (seg->n > 0) {
        const SherpaOnnxOfflineStream *st = SherpaOnnxCreateOfflineStream(a->rec);
        if (st) {
          SherpaOnnxAcceptWaveformOffline(st, ASR_RATE, seg->samples, seg->n);
          SherpaOnnxDecodeOfflineStream(a->rec, st);
          const SherpaOnnxOfflineRecognizerResult *r = SherpaOnnxGetOfflineStreamResult(st);
          if (r && r->text) {
            size_t len = 0;
            const char *t = trim(r->text, &len);
            if (len > 0) {
              asr_push(a, t, len, (float)((double)seg->start / ASR_RATE),
                       (float)((double)seg->n / ASR_RATE));
            }
          }
          if (r) SherpaOnnxDestroyOfflineRecognizerResult(r);
          SherpaOnnxDestroyOfflineStream(st);
        }
      }
      SherpaOnnxDestroySpeechSegment(seg);
    }
    SherpaOnnxVoiceActivityDetectorPop(a->vad);
  }
}

static void asr_feed_window(Asr *a, const float *p) {
  SherpaOnnxVoiceActivityDetectorAcceptWaveform(a->vad, p, ASR_WINDOW);
  asr_drain(a);
}

void *zui_asr_create(const char *model, const char *tokens, const char *vad_model,
                     const char *itn_fst, int32_t num_threads, float vad_threshold,
                     float vad_min_silence, float vad_min_speech, float vad_max_speech,
                     char *err, int32_t err_len) {
  if (!model || !model[0] || !tokens || !tokens[0] || !vad_model || !vad_model[0]) {
    set_err(err, err_len, "model / tokens / vad_model 不能为空");
    return NULL;
  }
  if (num_threads <= 0) num_threads = 1;
  if (vad_threshold <= 0) vad_threshold = 0.5f;
  if (vad_min_silence <= 0) vad_min_silence = 0.25f;
  if (vad_min_speech <= 0) vad_min_speech = 0.25f;
  if (vad_max_speech <= 0) vad_max_speech = 5.0f;

  Asr *a = (Asr *)calloc(1, sizeof(Asr));
  if (!a) {
    set_err(err, err_len, "内存不足");
    return NULL;
  }

  SherpaOnnxOfflineRecognizerConfig rc;
  memset(&rc, 0, sizeof(rc));
  rc.feat_config.sample_rate = ASR_RATE;
  rc.feat_config.feature_dim = 80;
  rc.model_config.paraformer.model = model;
  rc.model_config.tokens = tokens;
  rc.model_config.num_threads = num_threads;
  rc.model_config.debug = 0;
  rc.model_config.provider = "cpu";
  rc.model_config.model_type = "paraformer";
  rc.decoding_method = "greedy_search";
  rc.max_active_paths = 4;
  rc.rule_fsts = (itn_fst && itn_fst[0]) ? itn_fst : NULL;

  a->rec = SherpaOnnxCreateOfflineRecognizer(&rc);
  if (!a->rec) {
    set_err(err, err_len, "识别模型无法加载，请检查 model / tokens / itn 文件的路径和内容（详细原因见引擎日志）");
    free(a);
    return NULL;
  }

  SherpaOnnxVadModelConfig vc;
  memset(&vc, 0, sizeof(vc));
  vc.silero_vad.model = vad_model;
  vc.silero_vad.threshold = vad_threshold;
  vc.silero_vad.min_silence_duration = vad_min_silence;
  vc.silero_vad.min_speech_duration = vad_min_speech;
  vc.silero_vad.max_speech_duration = vad_max_speech;
  vc.silero_vad.window_size = ASR_WINDOW;
  vc.sample_rate = ASR_RATE;
  vc.num_threads = 1;
  vc.provider = "cpu";
  vc.debug = 0;

  a->vad = SherpaOnnxCreateVoiceActivityDetector(&vc, 60.0f);
  if (!a->vad) {
    set_err(err, err_len, "静音检测模型无法加载，请检查 silero_vad.onnx 的路径和内容");
    SherpaOnnxDestroyOfflineRecognizer(a->rec);
    free(a);
    return NULL;
  }
  return a;
}

void zui_asr_destroy(void *h) {
  Asr *a = (Asr *)h;
  if (!a) return;
  asr_clear_queue(a);
  free(a->q);
  if (a->vad) SherpaOnnxDestroyVoiceActivityDetector(a->vad);
  if (a->rec) SherpaOnnxDestroyOfflineRecognizer(a->rec);
  free(a);
}

int32_t zui_asr_accept(void *h, const float *samples, int32_t n) {
  Asr *a = (Asr *)h;
  if (!a || !samples || n < 0) return -1;
  int32_t i = 0;
  if (a->carry_n > 0) {
    int32_t need = ASR_WINDOW - a->carry_n;
    int32_t take = n < need ? n : need;
    memcpy(a->carry + a->carry_n, samples, sizeof(float) * (size_t)take);
    a->carry_n += take;
    i += take;
    if (a->carry_n < ASR_WINDOW) return 0;
    asr_feed_window(a, a->carry);
    a->carry_n = 0;
  }
  while (n - i >= ASR_WINDOW) {
    asr_feed_window(a, samples + i);
    i += ASR_WINDOW;
  }
  if (i < n) {
    memcpy(a->carry, samples + i, sizeof(float) * (size_t)(n - i));
    a->carry_n = n - i;
  }
  return 0;
}

int32_t zui_asr_is_speaking(void *h) {
  Asr *a = (Asr *)h;
  if (!a) return 0;
  return SherpaOnnxVoiceActivityDetectorDetected(a->vad) ? 1 : 0;
}

int32_t zui_asr_peek_len(void *h) {
  Asr *a = (Asr *)h;
  if (!a || a->q_count == 0) return 0;
  return (int32_t)strlen(a->q[a->q_head].text) + 1;
}

int32_t zui_asr_poll(void *h, char *buf, int32_t buf_len, float *start_sec, float *dur_sec) {
  Asr *a = (Asr *)h;
  if (!a || a->q_count == 0) return -1;
  AsrItem *it = &a->q[a->q_head];
  int32_t len = (int32_t)strlen(it->text);
  if (!buf || buf_len < len + 1) return -2;
  memcpy(buf, it->text, (size_t)len + 1);
  if (start_sec) *start_sec = it->start;
  if (dur_sec) *dur_sec = it->dur;
  free(it->text);
  it->text = NULL;
  a->q_head = (a->q_head + 1) % a->q_cap;
  a->q_count--;
  return len;
}

int32_t zui_asr_flush(void *h) {
  Asr *a = (Asr *)h;
  if (!a) return -1;
  SherpaOnnxVoiceActivityDetectorFlush(a->vad);
  asr_drain(a);
  a->carry_n = 0;
  return 0;
}

void zui_asr_reset(void *h) {
  Asr *a = (Asr *)h;
  if (!a) return;
  asr_clear_queue(a);
  a->carry_n = 0;
  SherpaOnnxVoiceActivityDetectorReset(a->vad);
}

/* ============================ 文字转语音 ============================ */

typedef struct {
  const SherpaOnnxOfflineTts *tts;
} Tts;

#define MAX_KV 32

typedef struct {
  char *buf; /* config 的可修改副本，下面的指针都指向它里面 */
  const char *k[MAX_KV];
  const char *v[MAX_KV];
  int n;
} Kv;

static void kv_parse(Kv *kv, const char *config) {
  memset(kv, 0, sizeof(*kv));
  kv->buf = dup_str(config, strlen(config));
  if (!kv->buf) return;
  char *p = kv->buf;
  while (*p && kv->n < MAX_KV) {
    char *line = p;
    char *nl = line;
    while (*nl && *nl != '\n') ++nl;
    char saved = *nl;
    *nl = '\0';
    char *eq = strchr(line, '=');
    if (eq) {
      *eq = '\0';
      char *key = line;
      char *val = eq + 1;
      /* 去键值首尾空白与 \r */
      size_t kl = 0, vl = 0;
      const char *kt = trim(key, &kl);
      const char *vt = trim(val, &vl);
      char *kend = (char *)kt + kl;
      char *vend = (char *)vt + vl;
      *kend = '\0';
      *vend = '\0';
      if (kl > 0) {
        kv->k[kv->n] = kt;
        kv->v[kv->n] = vt;
        kv->n++;
      }
    }
    if (saved == '\0') break;
    p = nl + 1;
  }
}

static const char *kv_get(const Kv *kv, const char *key) {
  for (int i = 0; i < kv->n; ++i) {
    if (strcmp(kv->k[i], key) == 0) return kv->v[i];
  }
  return NULL;
}

static const char *kv_str(const Kv *kv, const char *key) {
  const char *v = kv_get(kv, key);
  return v ? v : "";
}

static float kv_float(const Kv *kv, const char *key, float def) {
  const char *v = kv_get(kv, key);
  if (!v || !v[0]) return def;
  return (float)atof(v);
}

static int kv_int(const Kv *kv, const char *key, int def) {
  const char *v = kv_get(kv, key);
  if (!v || !v[0]) return def;
  return atoi(v);
}

void *zui_tts_create(const char *config, char *err, int32_t err_len) {
  if (!config || !config[0]) {
    set_err(err, err_len, "config 为空");
    return NULL;
  }
  Kv kv;
  kv_parse(&kv, config);
  if (!kv.buf) {
    set_err(err, err_len, "内存不足");
    return NULL;
  }

  const char *kind = kv_str(&kv, "kind");
  SherpaOnnxOfflineTtsConfig tc;
  memset(&tc, 0, sizeof(tc));
  tc.model.num_threads = kv_int(&kv, "num_threads", 1);
  if (tc.model.num_threads <= 0) tc.model.num_threads = 1;
  tc.model.debug = 0;
  tc.model.provider = "cpu";
  tc.rule_fsts = kv_str(&kv, "rule_fsts");
  tc.rule_fars = kv_str(&kv, "rule_fars");
  tc.max_num_sentences = kv_int(&kv, "max_num_sentences", 1);
  tc.silence_scale = 0.2f;

  if (strcmp(kind, "vits") == 0) {
    tc.model.vits.model = kv_str(&kv, "model");
    tc.model.vits.lexicon = kv_str(&kv, "lexicon");
    tc.model.vits.tokens = kv_str(&kv, "tokens");
    tc.model.vits.data_dir = kv_str(&kv, "data_dir");
    tc.model.vits.dict_dir = kv_str(&kv, "dict_dir");
    tc.model.vits.noise_scale = kv_float(&kv, "noise_scale", 0.667f);
    tc.model.vits.noise_scale_w = kv_float(&kv, "noise_scale_w", 0.8f);
    tc.model.vits.length_scale = kv_float(&kv, "length_scale", 1.0f);
  } else if (strcmp(kind, "matcha") == 0) {
    tc.model.matcha.acoustic_model = kv_str(&kv, "acoustic_model");
    tc.model.matcha.vocoder = kv_str(&kv, "vocoder");
    tc.model.matcha.lexicon = kv_str(&kv, "lexicon");
    tc.model.matcha.tokens = kv_str(&kv, "tokens");
    tc.model.matcha.data_dir = kv_str(&kv, "data_dir");
    tc.model.matcha.dict_dir = kv_str(&kv, "dict_dir");
    tc.model.matcha.noise_scale = kv_float(&kv, "noise_scale", 0.667f);
    tc.model.matcha.length_scale = kv_float(&kv, "length_scale", 1.0f);
  } else if (strcmp(kind, "kokoro") == 0) {
    tc.model.kokoro.model = kv_str(&kv, "model");
    tc.model.kokoro.voices = kv_str(&kv, "voices");
    tc.model.kokoro.tokens = kv_str(&kv, "tokens");
    tc.model.kokoro.data_dir = kv_str(&kv, "data_dir");
    tc.model.kokoro.dict_dir = kv_str(&kv, "dict_dir");
    tc.model.kokoro.lexicon = kv_str(&kv, "lexicon");
    tc.model.kokoro.lang = kv_str(&kv, "lang");
    tc.model.kokoro.length_scale = kv_float(&kv, "length_scale", 1.0f);
  } else {
    set_err(err, err_len, "kind 必须是 vits / matcha / kokoro");
    free(kv.buf);
    return NULL;
  }

  Tts *t = (Tts *)calloc(1, sizeof(Tts));
  if (!t) {
    set_err(err, err_len, "内存不足");
    free(kv.buf);
    return NULL;
  }
  t->tts = SherpaOnnxCreateOfflineTts(&tc);
  free(kv.buf); /* 配置只在创建时用，之后不再需要 */
  if (!t->tts) {
    set_err(err, err_len, "声音模型无法加载，请检查模型文件路径，以及配置是否与模型类型对应（kind、lexicon、tokens 等）");
    free(t);
    return NULL;
  }
  return t;
}

void zui_tts_destroy(void *h) {
  Tts *t = (Tts *)h;
  if (!t) return;
  if (t->tts) SherpaOnnxDestroyOfflineTts(t->tts);
  free(t);
}

int32_t zui_tts_sample_rate(void *h) {
  Tts *t = (Tts *)h;
  return t ? SherpaOnnxOfflineTtsSampleRate(t->tts) : 0;
}

int32_t zui_tts_num_speakers(void *h) {
  Tts *t = (Tts *)h;
  return t ? SherpaOnnxOfflineTtsNumSpeakers(t->tts) : 0;
}

int32_t zui_tts_generate(void *h, const char *text, int32_t speaker_id, float speed,
                         float **out_samples, int32_t *out_n) {
  Tts *t = (Tts *)h;
  if (out_samples) *out_samples = NULL;
  if (out_n) *out_n = 0;
  if (!t || !text || !out_samples || !out_n) return -1;
  if (speed <= 0) speed = 1.0f;

  SherpaOnnxGenerationConfig gc;
  memset(&gc, 0, sizeof(gc));
  gc.silence_scale = 0.2f;
  gc.speed = speed;
  gc.sid = speaker_id;

  const SherpaOnnxGeneratedAudio *audio =
      SherpaOnnxOfflineTtsGenerateWithConfig(t->tts, text, &gc, NULL, NULL);
  if (!audio) return -2;
  int32_t rc = 0;
  if (audio->n > 0 && audio->samples) {
    float *copy = (float *)malloc(sizeof(float) * (size_t)audio->n);
    if (copy) {
      memcpy(copy, audio->samples, sizeof(float) * (size_t)audio->n);
      *out_samples = copy;
      *out_n = audio->n;
    } else {
      rc = -3;
    }
  }
  SherpaOnnxDestroyOfflineTtsGeneratedAudio(audio);
  return rc;
}
