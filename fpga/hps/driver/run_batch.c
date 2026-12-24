/* run_batch.c -- Host program for the DE1-SoC HPS (ARM Linux) lightweight bridge.
 * STATUS: UNTESTED ON HARDWARE (pending Platform Designer HPS system and Gate G4 bring-up).
 *
 * Build on DE1-SoC ARM Linux:
 *   gcc -O2 -Wall -Wextra -o run_batch run_batch.c
 *
 * Usage:
 *   ./run_batch <inputs.bin> <n_tiles> <tile_phys_addr_hex> <out_phys_addr_hex> [golden_logits.bin] [f_clk_mhz]
 *
 * inputs.bin format: n_tiles * 27,648 signed int8 bytes (HWC, pixel - 128), matching
 * fpga/docs/interface_spec.md. Output buffer holds 4 bytes per tile (3 signed int8 logits + 0).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "fpga_regs.h"

#define TILE_BYTES  (96 * 96 * 3)
#define OUT_STRIDE  4
#define BRIDGE_SPAN 4096u
#define POLL_LIMIT  200000000u

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

static inline void reg_write(volatile uint32_t *base, uint32_t off, uint32_t val) {
  base[off >> 2] = val;
}
static inline uint32_t reg_read(volatile uint32_t *base, uint32_t off) {
  return base[off >> 2];
}
#endif

int main(int argc, char **argv) {
  if (argc < 5) {
    fprintf(stderr, "usage: %s <inputs.bin> <n_tiles> <tile_phys_hex> <out_phys_hex> [golden_logits.bin] [f_clk_mhz]\n", argv[0]);
    return 1;
  }
  const char *in_path = argv[1];
  uint32_t n_tiles = (uint32_t)strtoul(argv[2], NULL, 10);
  uint32_t tile_phys = (uint32_t)strtoul(argv[3], NULL, 16);
  uint32_t out_phys  = (uint32_t)strtoul(argv[4], NULL, 16);
  const char *gold_path = (argc > 5) ? argv[5] : NULL;
  double f_clk_mhz = (argc > 6) ? atof(argv[6]) : 50.0;
  if (n_tiles == 0 || f_clk_mhz <= 0.0) {
    fprintf(stderr, "FATAL: invalid n_tiles or f_clk_mhz\n");
    return 1;
  }
  (void)in_path; (void)tile_phys; (void)out_phys; (void)gold_path;

#ifndef __linux__
  fprintf(stderr, "run_batch: UNTESTED ON HARDWARE; Linux /dev/mem mmap required on DE1-SoC HPS (tile=%d B, n=%u)\n",
          TILE_BYTES, n_tiles);
  return 2;
#else
  int fd = open("/dev/mem", O_RDWR | O_SYNC);
  if (fd < 0) { perror("open(/dev/mem)"); return 1; }

  void *lwh2f = mmap(NULL, BRIDGE_SPAN, PROT_READ | PROT_WRITE, MAP_SHARED, fd, EXW_LWH2F_BASE);
  if (lwh2f == MAP_FAILED) { perror("mmap(lwh2f)"); close(fd); return 1; }
  volatile uint32_t *regs = (volatile uint32_t *)lwh2f;

  size_t in_bytes  = (size_t)n_tiles * TILE_BYTES;
  size_t out_bytes = (size_t)n_tiles * OUT_STRIDE;
  void *in_buf  = mmap(NULL, in_bytes,  PROT_READ | PROT_WRITE, MAP_SHARED, fd, tile_phys);
  void *out_buf = mmap(NULL, out_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, out_phys);
  if (in_buf == MAP_FAILED || out_buf == MAP_FAILED) {
    perror("mmap(ddr3 reserved buffer)");
    if (in_buf != MAP_FAILED)  munmap(in_buf, in_bytes);
    if (out_buf != MAP_FAILED) munmap(out_buf, out_bytes);
    munmap(lwh2f, BRIDGE_SPAN);
    close(fd);
    return 1;
  }

  FILE *fi = fopen(in_path, "rb");
  if (!fi || fread(in_buf, 1, in_bytes, fi) != in_bytes) {
    fprintf(stderr, "FATAL: failed reading %zu bytes from %s\n", in_bytes, in_path);
    if (fi) fclose(fi);
    munmap(in_buf, in_bytes); munmap(out_buf, out_bytes); munmap(lwh2f, BRIDGE_SPAN); close(fd);
    return 1;
  }
  fclose(fi);

  reg_write(regs, EXW_REG_CTRL, EXW_CTRL_SOFT_RESET);
  reg_write(regs, EXW_REG_TILE_ADDR, tile_phys);
  reg_write(regs, EXW_REG_N_TILES, n_tiles);
  reg_write(regs, EXW_REG_OUT_ADDR, out_phys);
  reg_write(regs, EXW_REG_CTRL, EXW_CTRL_START);

  uint32_t status = 0;
  uint32_t polls = 0;
  while (polls < POLL_LIMIT) {
    status = reg_read(regs, EXW_REG_STATUS);
    if (status & (EXW_STATUS_DONE | EXW_STATUS_ERROR)) break;
    polls++;
  }
  if ((status & EXW_STATUS_ERROR) || !(status & EXW_STATUS_DONE)) {
    fprintf(stderr, "FATAL: status=0x%08x polls=%u\n", status, polls);
    munmap(in_buf, in_bytes); munmap(out_buf, out_bytes); munmap(lwh2f, BRIDGE_SPAN); close(fd);
    return 1;
  }

  uint32_t cycles = reg_read(regs, EXW_REG_CYCLES);
  double ms_per_tile = ((double)cycles / (f_clk_mhz * 1000.0)) / (double)n_tiles;
  printf("run_batch: n=%u cycles=%u f_clk=%.2f MHz ms_per_tile=%.4f\n",
         n_tiles, cycles, f_clk_mhz, ms_per_tile);

  int mismatches = 0;
  if (gold_path) {
    FILE *fg = fopen(gold_path, "rb");
    if (!fg) { perror("fopen(golden_logits)"); return 1; }
    const int8_t *got = (const int8_t *)out_buf;
    for (uint32_t t = 0; t < n_tiles; t++) {
      int8_t exp[3];
      if (fread(exp, 1, 3, fg) != 3) { fprintf(stderr, "FATAL: short golden read\n"); fclose(fg); return 1; }
      if (got[t * OUT_STRIDE + 0] != exp[0] ||
          got[t * OUT_STRIDE + 1] != exp[1] ||
          got[t * OUT_STRIDE + 2] != exp[2]) {
        mismatches++;
        if (mismatches <= 10)
          fprintf(stderr, "MISMATCH tile_%03u: fpga=[%d,%d,%d] golden=[%d,%d,%d]\n",
                  t, got[t * OUT_STRIDE + 0], got[t * OUT_STRIDE + 1], got[t * OUT_STRIDE + 2],
                  exp[0], exp[1], exp[2]);
      }
    }
    fclose(fg);
    printf("run_batch: %s (%u tiles, %d mismatches)\n",
           mismatches ? "FAIL" : "PASS", n_tiles, mismatches);
  }

  munmap(in_buf, in_bytes);
  munmap(out_buf, out_bytes);
  munmap(lwh2f, BRIDGE_SPAN);
  close(fd);
  return mismatches ? 1 : 0;
#endif
}
