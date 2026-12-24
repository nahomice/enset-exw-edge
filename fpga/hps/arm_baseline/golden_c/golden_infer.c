/* golden_infer.c -- Plain C99 integer reference of TileCNN (S5 ARM baseline).
 *
 * Reads the exact S0 exported .mem files from fpga/sim/vectors/ (weight-agnostic:
 * no hard-coded weights, biases, multipliers, shifts, or zero points).
 * Matches exw.golden.GoldenModel bit-for-bit (double rounding for conv/depthwise,
 * exact round-half-away div-36 for 6x6 avg pool, single rounding for final FC).
 *
 * Build on PC (MinGW / Linux gcc):
 *   gcc -O2 -Wall -Wextra -std=c99 -o golden_infer golden_infer.c
 *
 * Verify against S0 golden tiles (from repo root):
 *   ./fpga/hps/arm_baseline/golden_c/golden_infer fpga/sim/vectors fpga/sim/out/golden/inputs.bin fpga/sim/out/golden/logits.bin 263
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TILE_BYTES (96 * 96 * 3)
#define MAX_ACT    (48 * 48 * 32) /* 73,728 bytes (L02 output) */
#define N_LAYERS   12

typedef enum {
  OP_CONV3X3 = 0,
  OP_DW3X3   = 1,
  OP_CONV1X1 = 2,
  OP_AVGPOOL = 3,
  OP_RESHAPE = 4,
  OP_FC      = 5
} op_kind_t;

typedef struct {
  const char *id;
  op_kind_t   op;
  int         in_h, in_w, in_c;
  int         out_h, out_w, out_c;
  int         stride;
  int         pad_top, pad_left;
  int32_t     zp_in, zp_out, clamp_lo, clamp_hi;
  int8_t     *w;
  int32_t    *b;
  int32_t    *mult;
  int32_t    *shift;
} layer_t;

static int64_t srdhm(int64_t a, int64_t m) {
  int64_t ab = a * m;
  int64_t nudge = (ab >= 0) ? (1LL << 30) : (1LL - (1LL << 30));
  int64_t num = ab + nudge;
  int64_t mag = (num < 0) ? -num : num;
  int64_t res = (num < 0) ? -(mag >> 31) : (mag >> 31);
  if (res > 2147483647LL)  res = 2147483647LL;
  if (res < -2147483648LL) res = -2147483648LL;
  return res;
}

static int64_t rdbpot(int64_t x, int64_t exp) {
  if (exp <= 0) return x;
  int64_t mask = (1LL << exp) - 1;
  int64_t rem = x & mask;
  int64_t thr = (mask >> 1) + ((x < 0) ? 1 : 0);
  return (x >> exp) + ((rem > thr) ? 1 : 0);
}

static int8_t requant_one(int64_t acc, int32_t mult, int32_t shift,
                          int single_round, int32_t zp_out,
                          int32_t clamp_lo, int32_t clamp_hi) {
  int64_t scaled;
  if (single_round) {
    int64_t total = 31 - (int64_t)shift;
    int64_t prod = acc * (int64_t)mult;
    int64_t mag = (prod < 0) ? -prod : prod;
    int64_t r = (mag + (1LL << (total - 1))) >> total;
    scaled = (prod >= 0) ? r : -r;
  } else {
    int64_t left  = (shift > 0) ? shift : 0;
    int64_t right = (shift < 0) ? -shift : 0;
    int64_t x = acc << left;
    if (x > 2147483647LL)  x = 2147483647LL;
    if (x < -2147483648LL) x = -2147483648LL;
    scaled = rdbpot(srdhm(x, (int64_t)mult), right);
  }
  int64_t v = scaled + zp_out;
  if (v < clamp_lo) v = clamp_lo;
  if (v > clamp_hi) v = clamp_hi;
  return (int8_t)v;
}

static int read_mem_i8(const char *dir, const char *id, const char *kind, int count, int8_t **out) {
  char path[512];
  snprintf(path, sizeof(path), "%s/%s_%s.mem", dir, kind, id);
  FILE *f = fopen(path, "r");
  if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", path); return -1; }
  int8_t *buf = (int8_t *)malloc((size_t)count);
  if (!buf) { fclose(f); return -1; }
  for (int i = 0; i < count; i++) {
    unsigned int v;
    if (fscanf(f, "%x", &v) != 1) {
      fprintf(stderr, "FATAL: short read in %s at %d\n", path, i);
      free(buf); fclose(f); return -1;
    }
    buf[i] = (int8_t)(v & 0xFFu);
  }
  fclose(f);
  *out = buf;
  return 0;
}

static int read_mem_i32(const char *dir, const char *id, const char *kind, int count, int32_t **out) {
  char path[512];
  snprintf(path, sizeof(path), "%s/%s_%s.mem", dir, kind, id);
  FILE *f = fopen(path, "r");
  if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", path); return -1; }
  int32_t *buf = (int32_t *)malloc((size_t)count * sizeof(int32_t));
  if (!buf) { fclose(f); return -1; }
  for (int i = 0; i < count; i++) {
    unsigned int v;
    if (fscanf(f, "%x", &v) != 1) {
      fprintf(stderr, "FATAL: short read in %s at %d\n", path, i);
      free(buf); fclose(f); return -1;
    }
    buf[i] = (int32_t)v;
  }
  fclose(f);
  *out = buf;
  return 0;
}

static int load_model(const char *vec_dir, layer_t L[N_LAYERS]) {
  static const layer_t spec[N_LAYERS] = {
    {"L00", OP_CONV3X3, 96, 96,   3, 48, 48,  16, 2, 0, 0, 0,0,0,0, NULL,NULL,NULL,NULL},
    {"L01", OP_DW3X3,   48, 48,  16, 48, 48,  16, 1, 1, 1, 0,0,0,0, NULL,NULL,NULL,NULL},
    {"L02", OP_CONV1X1, 48, 48,  16, 48, 48,  32, 1, 0, 0, 0,0,0,0, NULL,NULL,NULL,NULL},
    {"L03", OP_DW3X3,   48, 48,  32, 24, 24,  32, 2, 0, 0, 0,0,0,0, NULL,NULL,NULL,NULL},
    {"L04", OP_CONV1X1, 24, 24,  32, 24, 24,  64, 1, 0, 0, 0,0,0,0, NULL,NULL,NULL,NULL},
    {"L05", OP_DW3X3,   24, 24,  64, 12, 12,  64, 2, 0, 0, 0,0,0,0, NULL,NULL,NULL,NULL},
    {"L06", OP_CONV1X1, 12, 12,  64, 12, 12, 128, 1, 0, 0, 0,0,0,0, NULL,NULL,NULL,NULL},
    {"L07", OP_DW3X3,   12, 12, 128,  6,  6, 128, 2, 0, 0, 0,0,0,0, NULL,NULL,NULL,NULL},
    {"L08", OP_CONV1X1,  6,  6, 128,  6,  6, 256, 1, 0, 0, 0,0,0,0, NULL,NULL,NULL,NULL},
    {"L09", OP_AVGPOOL,  6,  6, 256,  1,  1, 256, 6, 0, 0, 0,0,0,0, NULL,NULL,NULL,NULL},
    {"L10", OP_RESHAPE,  1,  1, 256,  1,  1, 256, 1, 0, 0, 0,0,0,0, NULL,NULL,NULL,NULL},
    {"L11", OP_FC,       1,  1, 256,  1,  1,   3, 1, 0, 0, 0,0,0,0, NULL,NULL,NULL,NULL},
  };
  memcpy(L, spec, sizeof(spec));
  for (int i = 0; i < N_LAYERS; i++) {
    int32_t *cfg = NULL;
    if (read_mem_i32(vec_dir, L[i].id, "config", 4, &cfg) != 0) return -1;
    L[i].zp_in    = cfg[0];
    L[i].zp_out   = cfg[1];
    L[i].clamp_lo = cfg[2];
    L[i].clamp_hi = cfg[3];
    free(cfg);
    if (L[i].op == OP_AVGPOOL || L[i].op == OP_RESHAPE) continue;
    int w_cnt = (L[i].op == OP_CONV3X3) ? (L[i].out_c * 9 * L[i].in_c)
              : (L[i].op == OP_DW3X3)   ? (9 * L[i].out_c)
              :                           (L[i].out_c * L[i].in_c);
    if (read_mem_i8 (vec_dir, L[i].id, "weights", w_cnt, &L[i].w) != 0) return -1;
    if (read_mem_i32(vec_dir, L[i].id, "bias",    L[i].out_c, &L[i].b) != 0) return -1;
    if (read_mem_i32(vec_dir, L[i].id, "mult",    L[i].out_c, &L[i].mult) != 0) return -1;
    if (read_mem_i32(vec_dir, L[i].id, "shift",   L[i].out_c, &L[i].shift) != 0) return -1;
  }
  return 0;
}

static void run_tile(const layer_t L[N_LAYERS], const int8_t *tile, int8_t out_logits[3],
                     int8_t *buf_a, int8_t *buf_b) {
  memcpy(buf_a, tile, TILE_BYTES);
  const int8_t *src = buf_a;
  int8_t *dst = buf_b;

  for (int li = 0; li < N_LAYERS; li++) {
    const layer_t *ly = &L[li];
    if (ly->op == OP_RESHAPE) continue;

    if (ly->op == OP_CONV3X3) {
      for (int ho = 0; ho < ly->out_h; ho++) {
        for (int wo = 0; wo < ly->out_w; wo++) {
          for (int oc = 0; oc < ly->out_c; oc++) {
            int64_t acc = ly->b[oc];
            const int8_t *wo_ptr = ly->w + (oc * 9 * ly->in_c);
            for (int kh = 0; kh < 3; kh++) {
              int iy = ho * ly->stride + kh - ly->pad_top;
              for (int kw = 0; kw < 3; kw++) {
                int ix = wo * ly->stride + kw - ly->pad_left;
                if (iy < 0 || iy >= ly->in_h || ix < 0 || ix >= ly->in_w) continue;
                const int8_t *in_ptr = src + (iy * ly->in_w + ix) * ly->in_c;
                const int8_t *wt_ptr = wo_ptr + (kh * 3 + kw) * ly->in_c;
                for (int ic = 0; ic < ly->in_c; ic++)
                  acc += ((int64_t)in_ptr[ic] - ly->zp_in) * (int64_t)wt_ptr[ic];
              }
            }
            dst[(ho * ly->out_w + wo) * ly->out_c + oc] =
              requant_one(acc, ly->mult[oc], ly->shift[oc], 0, ly->zp_out, ly->clamp_lo, ly->clamp_hi);
          }
        }
      }
    } else if (ly->op == OP_DW3X3) {
      for (int ho = 0; ho < ly->out_h; ho++) {
        for (int wo = 0; wo < ly->out_w; wo++) {
          for (int c = 0; c < ly->out_c; c++) {
            int64_t acc = ly->b[c];
            for (int kh = 0; kh < 3; kh++) {
              int iy = ho * ly->stride + kh - ly->pad_top;
              for (int kw = 0; kw < 3; kw++) {
                int ix = wo * ly->stride + kw - ly->pad_left;
                if (iy < 0 || iy >= ly->in_h || ix < 0 || ix >= ly->in_w) continue;
                int8_t xv = src[(iy * ly->in_w + ix) * ly->in_c + c];
                int8_t wv = ly->w[(kh * 3 + kw) * ly->out_c + c];
                acc += ((int64_t)xv - ly->zp_in) * (int64_t)wv;
              }
            }
            dst[(ho * ly->out_w + wo) * ly->out_c + c] =
              requant_one(acc, ly->mult[c], ly->shift[c], 0, ly->zp_out, ly->clamp_lo, ly->clamp_hi);
          }
        }
      }
    } else if (ly->op == OP_CONV1X1) {
      for (int ho = 0; ho < ly->out_h; ho++) {
        for (int wo = 0; wo < ly->out_w; wo++) {
          const int8_t *in_ptr = src + (ho * ly->in_w + wo) * ly->in_c;
          for (int oc = 0; oc < ly->out_c; oc++) {
            int64_t acc = ly->b[oc];
            const int8_t *wt_ptr = ly->w + oc * ly->in_c;
            for (int ic = 0; ic < ly->in_c; ic++)
              acc += ((int64_t)in_ptr[ic] - ly->zp_in) * (int64_t)wt_ptr[ic];
            dst[(ho * ly->out_w + wo) * ly->out_c + oc] =
              requant_one(acc, ly->mult[oc], ly->shift[oc], 0, ly->zp_out, ly->clamp_lo, ly->clamp_hi);
          }
        }
      }
    } else if (ly->op == OP_AVGPOOL) {
      int n = ly->in_h * ly->in_w;
      for (int c = 0; c < ly->out_c; c++) {
        int64_t acc = 0;
        for (int p = 0; p < n; p++) acc += (int64_t)src[p * ly->in_c + c];
        int64_t q = (acc > 0) ? ((acc + n / 2) / n) : -((-acc + n / 2) / n);
        if (q < -128) q = -128;
        if (q >  127) q =  127;
        dst[c] = (int8_t)q;
      }
    } else if (ly->op == OP_FC) {
      for (int oc = 0; oc < ly->out_c; oc++) {
        int64_t acc = ly->b[oc];
        const int8_t *wt_ptr = ly->w + oc * ly->in_c;
        for (int ic = 0; ic < ly->in_c; ic++)
          acc += ((int64_t)src[ic] - ly->zp_in) * (int64_t)wt_ptr[ic];
        out_logits[oc] =
          requant_one(acc, ly->mult[oc], ly->shift[oc], 1, ly->zp_out, ly->clamp_lo, ly->clamp_hi);
      }
      return;
    }

    const int8_t *tmp = src;
    src = dst;
    dst = (int8_t *)tmp;
  }
}

static int argmax3(const int8_t v[3]) {
  if (v[0] >= v[1] && v[0] >= v[2]) return 0;
  if (v[1] >= v[0] && v[1] >= v[2]) return 1;
  return 2;
}

int main(int argc, char **argv) {
  if (argc < 5) {
    fprintf(stderr, "usage: %s <vec_dir> <inputs.bin> <logits.bin> <n_tiles>\n", argv[0]);
    return 1;
  }
  const char *vec_dir = argv[1];
  const char *in_path = argv[2];
  const char *lg_path = argv[3];
  int n_tiles = atoi(argv[4]);
  if (n_tiles <= 0) { fprintf(stderr, "FATAL: n_tiles must be > 0\n"); return 1; }

  layer_t L[N_LAYERS];
  if (load_model(vec_dir, L) != 0) return 1;

  FILE *fi = fopen(in_path, "rb");
  FILE *fl = fopen(lg_path, "rb");
  if (!fi || !fl) { fprintf(stderr, "FATAL: cannot open input/logits binary files\n"); return 1; }

  int8_t *tile = (int8_t *)malloc(TILE_BYTES);
  int8_t *buf_a = (int8_t *)malloc(MAX_ACT);
  int8_t *buf_b = (int8_t *)malloc(MAX_ACT);
  int8_t exp[3], got[3];
  int mismatches = 0, cls_disagree = 0;

  for (int t = 0; t < n_tiles; t++) {
    if (fread(tile, 1, TILE_BYTES, fi) != TILE_BYTES || fread(exp, 1, 3, fl) != 3) {
      fprintf(stderr, "FATAL: short read at tile %d\n", t);
      return 1;
    }
    run_tile(L, tile, got, buf_a, buf_b);
    if (got[0] != exp[0] || got[1] != exp[1] || got[2] != exp[2]) {
      mismatches++;
      if (mismatches <= 10)
        fprintf(stderr, "MISMATCH tile_%03d: c=[%d,%d,%d] golden=[%d,%d,%d]\n",
                t, got[0], got[1], got[2], exp[0], exp[1], exp[2]);
    }
    if (argmax3(got) != argmax3(exp)) cls_disagree++;
  }

  fclose(fi); fclose(fl);
  free(tile); free(buf_a); free(buf_b);
  for (int i = 0; i < N_LAYERS; i++) {
    free(L[i].w); free(L[i].b); free(L[i].mult); free(L[i].shift);
  }

  if (mismatches || cls_disagree) {
    printf("golden_infer: FAIL (%d tiles, %d mismatches, %d class disagreements)\n",
           n_tiles, mismatches, cls_disagree);
    return 1;
  }
  printf("golden_infer: PASS (%d tiles, 0 mismatches, 0 class disagreements)\n", n_tiles);
  return 0;
}
