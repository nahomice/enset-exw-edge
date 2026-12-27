`timescale 1ns/1ps
// S4 end-to-end self-checking testbench for tilecnn_top.sv (Option A, P=8).
// Streams tiles from out/golden/tile_<NNN>_input.mem, checks final 3 int8 logits and
// argmax decision against out/golden/tile_<NNN>_logits.mem, and reports RTL simulation cycles.
//
// Usage from fpga/sim:
//   vsim -c work.tb_tilecnn_top +TILES=0,258,259,260,261,262 -onfinish stop -do "run -all; quit -f"
//   or +RANGE=0:262 to run a contiguous inclusive tile range.
module tb_tilecnn_top;
  localparam int TILE_B = 96 * 96 * 3; // 27,648 bytes

  logic              clk = 1'b0;
  logic              rst_n = 1'b0;
  logic              start = 1'b0;
  logic              in_valid = 1'b0;
  logic              in_ready;
  logic signed [7:0] in_data = '0;
  logic              busy, done;
  logic signed [7:0] logits [3];
  logic [31:0]       cycles;

  tilecnn_top #(.P(8), .DATA_W(8), .ACC_W(32), .ROM_DIR("out/roms_p8")) dut (
    .clk(clk), .rst_n(rst_n), .start(start),
    .in_valid(in_valid), .in_ready(in_ready), .in_data(in_data),
    .busy(busy), .done(done), .logits(logits), .cycles(cycles)
  );

  always #5 clk = ~clk;

  logic [7:0] tile_mem [0:TILE_B-1];
  logic [7:0] exp_mem  [0:2];

  function automatic int argmax3(input logic signed [7:0] v0, input logic signed [7:0] v1, input logic signed [7:0] v2);
    begin
      if (v0 >= v1 && v0 >= v2)      argmax3 = 0;
      else if (v1 >= v0 && v1 >= v2) argmax3 = 1;
      else                           argmax3 = 2;
    end
  endfunction

  task automatic fail_stop(input string msg);
    begin
      $display("tb_tilecnn_top FAIL: %s", msg);
      $fatal(1, "tb_tilecnn_top FAIL: %s", msg);
    end
  endtask

  task automatic load_hex(input string path, input int n_bytes, output logic [7:0] dst []);
    int fd, k, r;
    int unsigned v;
    begin
      fd = $fopen(path, "r");
      if (fd == 0) fail_stop($sformatf("cannot open '%s'", path));
      for (k = 0; k < n_bytes; k++) begin
        r = $fscanf(fd, "%h\n", v);
        if (r != 1) fail_stop($sformatf("short read in '%s' at %0d", path, k));
        dst[k] = v[7:0];
      end
      $fclose(fd);
    end
  endtask

  int tile_list[$];
  int mismatches = 0;
  int cls_disagree = 0;
  int checked = 0;
  longint unsigned cyc_sum = 0;
  logic [31:0] cyc_min = 32'hffff_ffff;
  logic [31:0] cyc_max = 32'd0;

  function automatic string fmt3(input int n);
    return $sformatf("%0d%0d%0d", (n / 100) % 10, (n / 10) % 10, n % 10);
  endfunction

  task automatic run_tile(input int tid);
    string id_s, in_path, exp_path;
    int fd, k, r, wait_cyc, pred, gold;
    int unsigned v;
    logic signed [7:0] e0, e1, e2;
    begin
      id_s     = fmt3(tid);
      in_path  = {"out/golden/tile_", id_s, "_input.mem"};
      exp_path = {"out/golden/tile_", id_s, "_logits.mem"};

      fd = $fopen(in_path, "r");
      if (fd == 0) fail_stop($sformatf("cannot open '%s'", in_path));
      for (k = 0; k < TILE_B; k++) begin
        r = $fscanf(fd, "%h\n", v);
        if (r != 1) fail_stop($sformatf("short read in '%s' at %0d", in_path, k));
        tile_mem[k] = v[7:0];
      end
      $fclose(fd);

      fd = $fopen(exp_path, "r");
      if (fd == 0) fail_stop($sformatf("cannot open '%s'", exp_path));
      for (k = 0; k < 3; k++) begin
        r = $fscanf(fd, "%h\n", v);
        if (r != 1) fail_stop($sformatf("short read in '%s' at %0d", exp_path, k));
        exp_mem[k] = v[7:0];
      end
      $fclose(fd);

      @(negedge clk);
      start = 1'b1;
      @(posedge clk);
      @(negedge clk);
      start = 1'b0;

      // Stream 27,648 input bytes using valid/ready handshake
      for (k = 0; k < TILE_B; k++) begin
        in_valid = 1'b1;
        in_data  = $signed(tile_mem[k]);
        do begin
          @(posedge clk);
        end while (!in_ready);
        @(negedge clk);
      end
      in_valid = 1'b0;

      wait_cyc = 0;
      while (!done) begin
        wait_cyc++;
        if (wait_cyc > 3_000_000)
          fail_stop($sformatf("tile_%03d timed out waiting for done", tid));
        @(posedge clk);
      end

      e0 = $signed(exp_mem[0]);
      e1 = $signed(exp_mem[1]);
      e2 = $signed(exp_mem[2]);
      pred = argmax3(logits[0], logits[1], logits[2]);
      gold = argmax3(e0, e1, e2);
      checked++;
      cyc_sum += cycles;
      if (cycles < cyc_min) cyc_min = cycles;
      if (cycles > cyc_max) cyc_max = cycles;

      if (logits[0] !== e0 || logits[1] !== e1 || logits[2] !== e2) begin
        mismatches++;
        $display("MISMATCH tile_%s: rtl=[%0d,%0d,%0d] golden=[%0d,%0d,%0d] cycles=%0d",
                 id_s, logits[0], logits[1], logits[2], e0, e1, e2, cycles);
      end
      if (pred !== gold)
        cls_disagree++;
      $display("  tile_%s: rtl=[%0d,%0d,%0d] golden=[%0d,%0d,%0d] cls=%0d/%0d rtl_sim_cycles=%0d",
               id_s, logits[0], logits[1], logits[2], e0, e1, e2, pred, gold, cycles);
    end
  endtask

  task automatic parse_tiles_arg(input string s);
    int i, val;
    bit in_num;
    begin
      val = 0; in_num = 1'b0;
      for (i = 0; i < s.len(); i++) begin
        if (s[i] >= "0" && s[i] <= "9") begin
          val = val * 10 + (s[i] - "0");
          in_num = 1'b1;
        end else if (s[i] == "," && in_num) begin
          tile_list.push_back(val);
          val = 0; in_num = 1'b0;
        end else begin
          fail_stop($sformatf("invalid +TILES='%s'", s));
        end
      end
      if (in_num) tile_list.push_back(val);
    end
  endtask

  initial begin
    string tiles_str, range_str;
    int r_lo, r_hi;
    if ($value$plusargs("TILES=%s", tiles_str)) begin
      parse_tiles_arg(tiles_str);
    end else if ($value$plusargs("RANGE=%s", range_str)) begin
      if ($sscanf(range_str, "%d:%d", r_lo, r_hi) != 2 || r_lo < 0 || r_hi < r_lo)
        fail_stop($sformatf("invalid +RANGE='%s'", range_str));
      for (int t = r_lo; t <= r_hi; t++) tile_list.push_back(t);
    end else begin
      // Default: 1 synthetic + all 5 corner tiles
      tile_list = '{0, 258, 259, 260, 261, 262};
    end

    if (tile_list.size() == 0) fail_stop("No tiles selected");
    rst_n = 1'b0;
    repeat (4) @(posedge clk);
    @(negedge clk);
    rst_n = 1'b1;

    foreach (tile_list[i]) run_tile(tile_list[i]);

    if (mismatches != 0 || cls_disagree != 0)
      fail_stop($sformatf("%0d logit mismatches, %0d class disagreements across %0d tiles",
                          mismatches, cls_disagree, checked));

    $display("tb_tilecnn_top: PASS (%0d tiles, 0 mismatches, 0 class disagreements; RTL simulation cycles min=%0d max=%0d avg=%0d)",
             checked, cyc_min, cyc_max, cyc_sum / checked);
    $finish;
  end
endmodule
