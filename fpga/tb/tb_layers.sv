`timescale 1ns/1ps
// S3 standalone per-layer self-checking testbench for conv_engine (L00..L08, L11) and avgpool_fc (L09).
// Verifies every output byte against fpga/sim/out/golden/tile_<NNN>_L<nn>.mem (bit-exact).
// Usage from fpga/sim:
//   vsim -c work.tb_layers +TILE=000 -onfinish stop -do "run -all; quit -f"
module tb_layers;
  localparam int P      = 8;
  localparam int DATA_W = 8;
  localparam int ACC_W  = 32;
  localparam int ADDR_W = 17;
  localparam int W_AW   = 13;
  localparam int C_AW   = 10;
  localparam int G_AW   = 7;

  logic clk = 1'b0;
  logic rst_n = 1'b0;
  always #5 clk = ~clk;

  // Parameter ROMs (loaded from S0-derived packed ROMs under out/roms_p8)
  logic signed [DATA_W-1:0] w_mem [0:P-1][0:6019];
  logic signed [ACC_W-1:0]  b_mem [0:P-1][0:92];
  logic signed [ACC_W-1:0]  m_mem [0:743];
  logic signed [DATA_W-1:0] s_mem [0:743];
  logic [31:0]              cfg_mem [0:11];

  // Unified test SRAM for input (max 73,728 B) and output (max 73,728 B)
  logic [7:0] in_bytes  [0:73727];
  logic [7:0] exp_bytes [0:73727];
  logic [7:0] out_bytes [0:73727];
  logic       out_seen  [0:73727];

  // conv_engine signals
  logic                          ce_start, ce_busy, ce_done;
  logic [1:0]                    ce_mode, ce_stride;
  logic [8:0]                    ce_in_h, ce_in_w, ce_out_h, ce_out_w, ce_in_ch, ce_out_ch;
  logic [2:0]                    ce_pad_top, ce_pad_left;
  logic signed [DATA_W-1:0]      ce_zp_in, ce_zp_out, ce_clamp_lo, ce_clamp_hi;
  logic [W_AW-1:0]               ce_w_base, ce_w_rd_addr;
  logic [G_AW-1:0]               ce_g_base, ce_g_rd_addr;
  logic [C_AW-1:0]               ce_ch_base, ce_ch_rd_addr;
  logic                          ce_ch_rd_en;
  logic                          ce_in_rd_en;
  logic [ADDR_W-1:0]             ce_in_rd_word_addr;
  logic [P*DATA_W-1:0]           ce_in_rd_word;
  logic signed [DATA_W-1:0]      ce_w_rd_data [P];
  logic signed [ACC_W-1:0]       ce_bias_rd_data [P];
  logic signed [ACC_W-1:0]       ce_mult_rd_data;
  logic signed [DATA_W-1:0]      ce_shift_rd_data;
  logic                          ce_out_valid, ce_out_ready;
  logic [ADDR_W-1:0]             ce_out_addr;
  logic signed [DATA_W-1:0]      ce_out_data;

  // Synchronous 1-cycle read models matching M10K inference
  integer li;
  always_ff @(posedge clk) begin
    if (ce_in_rd_en) begin
      for (li = 0; li < P; li++) begin
        int ba;
        ba = (ce_in_rd_word_addr << 3) + li;
        ce_in_rd_word[li*DATA_W +: DATA_W] <= (ba < 73728) ? in_bytes[ba] : 8'h00;
      end
    end
    for (li = 0; li < P; li++) begin
      ce_w_rd_data[li]    <= w_mem[li][ce_w_rd_addr];
      ce_bias_rd_data[li] <= b_mem[li][ce_g_rd_addr];
    end
    if (ce_ch_rd_en) begin
      ce_mult_rd_data  <= m_mem[ce_ch_rd_addr];
      ce_shift_rd_data <= s_mem[ce_ch_rd_addr];
    end
  end

  conv_engine #(
    .P(P), .DATA_W(DATA_W), .ACC_W(ACC_W), .ADDR_W(ADDR_W),
    .W_AW(W_AW), .C_AW(C_AW), .G_AW(G_AW)
  ) u_conv (
    .clk(clk), .rst_n(rst_n), .start(ce_start),
    .mode(ce_mode), .in_h(ce_in_h), .in_w(ce_in_w), .out_h(ce_out_h), .out_w(ce_out_w),
    .in_ch(ce_in_ch), .out_ch(ce_out_ch), .stride(ce_stride),
    .pad_top(ce_pad_top), .pad_left(ce_pad_left),
    .zp_in(ce_zp_in), .zp_out(ce_zp_out), .clamp_lo(ce_clamp_lo), .clamp_hi(ce_clamp_hi),
    .w_base(ce_w_base), .g_base(ce_g_base), .ch_base(ce_ch_base),
    .in_rd_en(ce_in_rd_en), .in_rd_word_addr(ce_in_rd_word_addr), .in_rd_word(ce_in_rd_word),
    .w_rd_addr(ce_w_rd_addr), .w_rd_data(ce_w_rd_data),
    .g_rd_addr(ce_g_rd_addr), .bias_rd_data(ce_bias_rd_data),
    .ch_rd_en(ce_ch_rd_en), .ch_rd_addr(ce_ch_rd_addr),
    .mult_rd_data(ce_mult_rd_data), .shift_rd_data(ce_shift_rd_data),
    .out_valid(ce_out_valid), .out_ready(ce_out_ready),
    .out_addr(ce_out_addr), .out_data(ce_out_data),
    .busy(ce_busy), .done(ce_done)
  );

  // avgpool_fc signals
  logic                     ap_start, ap_busy, ap_done;
  logic [8:0]               ap_in_h, ap_in_w, ap_ch;
  logic                     ap_in_rd_en;
  logic [ADDR_W-1:0]        ap_in_rd_addr;
  logic signed [DATA_W-1:0] ap_in_rd_data;
  logic                     ap_out_valid, ap_out_ready;
  logic [ADDR_W-1:0]        ap_out_addr;
  logic signed [DATA_W-1:0] ap_out_data;

  always_ff @(posedge clk) begin
    if (ap_in_rd_en)
      ap_in_rd_data <= (ap_in_rd_addr < 73728) ? $signed(in_bytes[ap_in_rd_addr]) : 8'sd0;
  end

  avgpool_fc #(.DATA_W(DATA_W), .ACC_W(ACC_W), .ADDR_W(ADDR_W)) u_pool (
    .clk(clk), .rst_n(rst_n), .start(ap_start),
    .in_h(ap_in_h), .in_w(ap_in_w), .ch(ap_ch),
    .in_rd_en(ap_in_rd_en), .in_rd_addr(ap_in_rd_addr), .in_rd_data(ap_in_rd_data),
    .out_valid(ap_out_valid), .out_ready(ap_out_ready),
    .out_addr(ap_out_addr), .out_data(ap_out_data),
    .busy(ap_busy), .done(ap_done)
  );

  task automatic fail_stop(input string msg);
    begin
      $display("tb_layers FAIL: %s", msg);
      $fatal(1, "tb_layers FAIL: %s", msg);
    end
  endtask

  task automatic load_hex_bytes(input string path, input int n_bytes, output logic [7:0] dst [0:73727]);
    int fd, k, r;
    int unsigned v;
    begin
      fd = $fopen(path, "r");
      if (fd == 0) fail_stop($sformatf("cannot open '%s'", path));
      for (k = 0; k < n_bytes; k++) begin
        r = $fscanf(fd, "%h\n", v);
        if (r != 1) fail_stop($sformatf("short read in '%s' at byte %0d", path, k));
        dst[k] = v[7:0];
      end
      $fclose(fd);
    end
  endtask

  task automatic load_roms();
    int lane;
    logic [7:0]  tmp_w [0:6019];
    logic [31:0] tmp_b [0:92];
    logic [31:0] tmp_m [0:743];
    logic [7:0]  tmp_s [0:743];
    begin
      for (lane = 0; lane < P; lane++) begin
        $readmemh($sformatf("out/roms_p8/w_lane%0d.mem", lane), tmp_w);
        $readmemh($sformatf("out/roms_p8/b_lane%0d.mem", lane), tmp_b);
        for (int i = 0; i < 6020; i++) w_mem[lane][i] = $signed(tmp_w[i]);
        for (int i = 0; i < 93;   i++) b_mem[lane][i] = $signed(tmp_b[i]);
      end
      $readmemh("out/roms_p8/mult.mem", tmp_m);
      $readmemh("out/roms_p8/shift_i8.mem", tmp_s);
      $readmemh("out/roms_p8/layer_cfg.mem", cfg_mem);
      for (int i = 0; i < 744; i++) begin
        m_mem[i] = $signed(tmp_m[i]);
        s_mem[i] = $signed(tmp_s[i]);
      end
    end
  endtask

  task automatic reset_dut();
    begin
      rst_n = 1'b0;
      ce_start = 1'b0;
      ap_start = 1'b0;
      ce_out_ready = 1'b1;
      ap_out_ready = 1'b1;
      repeat (3) @(posedge clk);
      @(negedge clk);
      rst_n = 1'b1;
    end
  endtask

  int total_checks = 0;
  int total_layers = 0;
  int total_mismatches = 0;

  task automatic run_conv_layer(
    input int lid, input string tile_id, input string in_name, input string out_name,
    input int mode, input int ih, input int iw, input int oh, input int ow,
    input int ci, input int co, input int stride, input int pt, input int pl,
    input int wb, input int gb, input int cb, input bit stress_stall
  );
    int in_n, out_n, cyc, out_cnt, mm, bad_idx;
    logic [31:0] cw;
    begin
      in_n  = ih * iw * ci;
      out_n = oh * ow * co;
      load_hex_bytes($sformatf("out/golden/%s_%s.mem", tile_id, in_name), in_n, in_bytes);
      load_hex_bytes($sformatf("out/golden/%s_%s.mem", tile_id, out_name), out_n, exp_bytes);
      for (int i = 0; i < out_n; i++) begin
        out_bytes[i] = 8'hxx;
        out_seen[i]  = 1'b0;
      end
      cw = cfg_mem[lid];
      reset_dut();
      @(negedge clk);
      ce_mode     = mode[1:0];
      ce_in_h     = ih[8:0];
      ce_in_w     = iw[8:0];
      ce_out_h    = oh[8:0];
      ce_out_w    = ow[8:0];
      ce_in_ch    = ci[8:0];
      ce_out_ch   = co[8:0];
      ce_stride   = stride[1:0];
      ce_pad_top  = pt[2:0];
      ce_pad_left = pl[2:0];
      ce_zp_in    = $signed(cw[31:24]);
      ce_zp_out   = $signed(cw[23:16]);
      ce_clamp_lo = $signed(cw[15:8]);
      ce_clamp_hi = $signed(cw[7:0]);
      ce_w_base   = wb[W_AW-1:0];
      ce_g_base   = gb[G_AW-1:0];
      ce_ch_base  = cb[C_AW-1:0];
      ce_start    = 1'b1;
      @(posedge clk);
      @(negedge clk);
      ce_start    = 1'b0;

      cyc = 0;
      out_cnt = 0;
      while (!ce_done) begin
        cyc++;
        if (cyc > 2_000_000) fail_stop($sformatf("%s/%s timeout", tile_id, out_name));
        ce_out_ready = stress_stall ? ((cyc % 11) != 0) : 1'b1;
        @(posedge clk);
        if (ce_out_valid && ce_out_ready) begin
          if (ce_out_addr >= out_n)
            fail_stop($sformatf("%s/%s out_addr %0d >= %0d", tile_id, out_name, ce_out_addr, out_n));
          if (out_seen[ce_out_addr])
            fail_stop($sformatf("%s/%s duplicate write addr %0d", tile_id, out_name, ce_out_addr));
          out_seen[ce_out_addr]  = 1'b1;
          out_bytes[ce_out_addr] = ce_out_data;
          out_cnt++;
        end
        @(negedge clk);
      end

      if (out_cnt != out_n)
        fail_stop($sformatf("%s/%s wrote %0d bytes != expected %0d", tile_id, out_name, out_cnt, out_n));
      mm = 0; bad_idx = -1;
      for (int i = 0; i < out_n; i++) begin
        if (out_bytes[i] !== exp_bytes[i]) begin
          if (bad_idx < 0) bad_idx = i;
          mm++;
        end
      end
      total_checks += out_n;
      total_layers++;
      total_mismatches += mm;
      if (mm != 0)
        fail_stop($sformatf("%s/%s %0d mismatches (first at %0d: rtl=%0d golden=%0d)",
                            tile_id, out_name, mm, bad_idx, $signed(out_bytes[bad_idx]), $signed(exp_bytes[bad_idx])));
      $display("  %s/%s: PASS (%0d bytes, %0d cyc, stall=%0d, 0 mismatches)",
               tile_id, out_name, out_n, cyc, stress_stall);
    end
  endtask

  task automatic run_pool_layer(input string tile_id, input bit stress_stall);
    int in_n, out_n, cyc, out_cnt, mm, bad_idx;
    begin
      in_n = 6 * 6 * 256;
      out_n = 256;
      load_hex_bytes($sformatf("out/golden/%s_L08.mem", tile_id), in_n, in_bytes);
      load_hex_bytes($sformatf("out/golden/%s_L09.mem", tile_id), out_n, exp_bytes);
      for (int i = 0; i < out_n; i++) begin
        out_bytes[i] = 8'hxx;
        out_seen[i]  = 1'b0;
      end
      reset_dut();
      @(negedge clk);
      ap_in_h = 9'd6; ap_in_w = 9'd6; ap_ch = 9'd256;
      ap_start = 1'b1;
      @(posedge clk);
      @(negedge clk);
      ap_start = 1'b0;

      cyc = 0; out_cnt = 0;
      while (!ap_done) begin
        cyc++;
        if (cyc > 200_000) fail_stop($sformatf("%s/L09 timeout", tile_id));
        ap_out_ready = stress_stall ? ((cyc % 5) != 0) : 1'b1;
        @(posedge clk);
        if (ap_out_valid && ap_out_ready) begin
          if (ap_out_addr >= out_n)
            fail_stop($sformatf("%s/L09 out_addr %0d >= %0d", tile_id, ap_out_addr, out_n));
          if (out_seen[ap_out_addr])
            fail_stop($sformatf("%s/L09 duplicate addr %0d", tile_id, ap_out_addr));
          out_seen[ap_out_addr]  = 1'b1;
          out_bytes[ap_out_addr] = ap_out_data;
          out_cnt++;
        end
        @(negedge clk);
      end
      if (out_cnt != out_n)
        fail_stop($sformatf("%s/L09 wrote %0d != %0d", tile_id, out_cnt, out_n));
      mm = 0; bad_idx = -1;
      for (int i = 0; i < out_n; i++) begin
        if (out_bytes[i] !== exp_bytes[i]) begin
          if (bad_idx < 0) bad_idx = i;
          mm++;
        end
      end
      total_checks += out_n;
      total_layers++;
      total_mismatches += mm;
      if (mm != 0)
        fail_stop($sformatf("%s/L09 %0d mismatches (first at %0d: rtl=%0d golden=%0d)",
                            tile_id, mm, bad_idx, $signed(out_bytes[bad_idx]), $signed(exp_bytes[bad_idx])));
      $display("  %s/L09: PASS (%0d bytes, %0d cyc, stall=%0d, 0 mismatches)",
               tile_id, out_n, cyc, stress_stall);
    end
  endtask

  string tile_arg = "000";
  int    stall_arg = 1;
  initial begin
    string tid;
    void'($value$plusargs("TILE=%s", tile_arg));
    void'($value$plusargs("STALL=%d", stall_arg));
    tid = $sformatf("tile_%s", tile_arg);
    load_roms();
    $display("tb_layers: checking all 11 compute layers on %s (stall=%0d)", tid, stall_arg);
    //                      id  tile  in       out    mode ih  iw  oh  ow  ci   co   s pt pl   wb   gb   cb
    run_conv_layer( 0, tid, "input", "L00", 0, 96, 96, 48, 48,   3,  16, 2, 0, 0,    0,  0,   0, stall_arg != 0);
    run_conv_layer( 1, tid, "L00",   "L01", 2, 48, 48, 48, 48,  16,  16, 1, 1, 1,   54,  2,  16, stall_arg != 0);
    run_conv_layer( 2, tid, "L01",   "L02", 1, 48, 48, 48, 48,  16,  32, 1, 0, 0,   72,  4,  32, stall_arg != 0);
    run_conv_layer( 3, tid, "L02",   "L03", 2, 48, 48, 24, 24,  32,  32, 2, 0, 0,  136,  8,  64, stall_arg != 0);
    run_conv_layer( 4, tid, "L03",   "L04", 1, 24, 24, 24, 24,  32,  64, 1, 0, 0,  172, 12,  96, stall_arg != 0);
    run_conv_layer( 5, tid, "L04",   "L05", 2, 24, 24, 12, 12,  64,  64, 2, 0, 0,  428, 20, 160, stall_arg != 0);
    run_conv_layer( 6, tid, "L05",   "L06", 1, 12, 12, 12, 12,  64, 128, 1, 0, 0,  500, 28, 224, stall_arg != 0);
    run_conv_layer( 7, tid, "L06",   "L07", 2, 12, 12,  6,  6, 128, 128, 2, 0, 0, 1524, 44, 352, stall_arg != 0);
    run_conv_layer( 8, tid, "L07",   "L08", 1,  6,  6,  6,  6, 128, 256, 1, 0, 0, 1668, 60, 480, stall_arg != 0);
    run_pool_layer(tid, stall_arg != 0);
    run_conv_layer(11, tid, "L10",   "L11", 3,  1,  1,  1,  1, 256,   3, 1, 0, 0, 5764, 92, 736, stall_arg != 0);
    $display("tb_layers: PASS (%s: %0d layers, %0d output bytes, %0d mismatches)",
             tid, total_layers, total_checks, total_mismatches);
    $finish;
  end
endmodule
